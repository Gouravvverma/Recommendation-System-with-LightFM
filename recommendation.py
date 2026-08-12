import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
from utils import get_logger

logger = get_logger("recommendation")

# --- Model Definitions (Defined here to ensure stable pickle namespace) ---

# 1. Popularity-based Recommender
class PopularityRecommender:
    def __init__(self, m_quantile: float = 0.1):
        self.m_quantile = m_quantile
        self.movie_scores = None
        
    def fit(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame):
        """Fits Popularity model using IMDB weighted rating formula."""
        stats = ratings_df.groupby("movie_idx")["rating"].agg(["count", "mean"])
        all_indices = pd.DataFrame({"movie_idx": range(len(movies_df))})
        stats = pd.merge(all_indices, stats, on="movie_idx", how="left").fillna(0)
        
        v = stats["count"].values
        R = stats["mean"].values
        C = ratings_df["rating"].mean()
        
        non_zero_counts = v[v > 0]
        m = np.percentile(non_zero_counts, self.m_quantile * 100) if len(non_zero_counts) > 0 else 1.0
        
        weighted_scores = (v / (v + m)) * R + (m / (v + m)) * C
        self.movie_scores = weighted_scores
        logger.info(f"Fitted Popularity recommender with m={m:.2f}, global mean C={C:.2f}")
        return self
        
    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        return self.movie_scores[item_ids]


# 2. Collaborative Filtering Recommender (SVD)
class SVDCollaborativeFilter:
    def __init__(self, n_components: int = 15, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.svd = None
        self.U_sigma = None
        self.VT = None
        
    def fit(self, interaction_matrix: sp.coo_matrix):
        """Fits SVD on user-item interaction matrix."""
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        csr_matrix = interaction_matrix.tocsr()
        self.U_sigma = self.svd.fit_transform(csr_matrix)
        self.VT = self.svd.components_
        logger.info(f"Fitted SVD model with {self.n_components} components.")
        return self
        
    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        u_vectors = self.U_sigma[user_ids]
        i_vectors = self.VT[:, item_ids].T
        scores = (u_vectors * i_vectors).sum(axis=1)
        return scores


# 3. Content-Based Filtering Recommender
class ContentBasedFilter:
    def __init__(self):
        self.movie_features = None  
        self.user_profiles = None   
        
    def fit(self, interaction_matrix: sp.coo_matrix, genres_matrix: sp.csr_matrix):
        """Fits Content-Based filter by computing user profile vectors from item genres."""
        genres_dense = genres_matrix.toarray()
        csr_matrix = interaction_matrix.tocsr()
        user_profiles = csr_matrix @ genres_dense
        
        u_norms = np.linalg.norm(user_profiles, axis=1, keepdims=True)
        u_norms[u_norms == 0] = 1.0
        self.user_profiles = user_profiles / u_norms
        
        i_norms = np.linalg.norm(genres_dense, axis=1, keepdims=True)
        i_norms[i_norms == 0] = 1.0
        self.movie_features = genres_dense / i_norms
        
        logger.info(f"Fitted Content-based recommender.")
        return self
        
    def predict(self, user_ids: np.ndarray, item_ids: np.ndarray) -> np.ndarray:
        u_vecs = self.user_profiles[user_ids]
        i_vecs = self.movie_features[item_ids]
        scores = (u_vecs * i_vecs).sum(axis=1)
        return scores


# --- Serving Engine ---

class RecommendationEngine:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        
        # Load preprocessing pipeline
        from preprocessing import RecommendationDataPipeline
        self.pipeline = RecommendationDataPipeline.load_pipeline(models_dir)
        
        # Load preprocessed datasets
        self.ratings_df = pd.read_pickle(os.path.join(models_dir, "ratings_clean.pkl"))
        self.movies_df = pd.read_pickle(os.path.join(models_dir, "movies_clean.pkl"))
        
        # Load sparse matrices
        self.train_interactions = joblib.load(os.path.join(models_dir, "train_interactions.pkl"))
        self.genres_matrix = joblib.load(os.path.join(models_dir, "genres_matrix.pkl"))
        self.hybrid_item_features = joblib.load(os.path.join(models_dir, "hybrid_item_features.pkl"))
        
        # Load models
        self.popularity_model = joblib.load(os.path.join(models_dir, "popularity_model.pkl"))
        self.svd_model = joblib.load(os.path.join(models_dir, "svd_model.pkl"))
        self.content_model = joblib.load(os.path.join(models_dir, "content_model.pkl"))
        self.hybrid_model = joblib.load(os.path.join(models_dir, "hybrid_model.pkl"))
        
        # Combine train & test interactions to know all movies rated by a user
        self.all_interactions = self.train_interactions.tocsr()
        test_inter = joblib.load(os.path.join(models_dir, "test_interactions.pkl")).tocsr()
        self.all_interactions = self.all_interactions + test_inter

    def get_user_rated_movies(self, user_idx: int) -> list:
        """Returns the list of movie indices rated by the user."""
        return list(self.all_interactions.getrow(user_idx).indices)

    def get_recommendations(self, user_id: int, model_name: str, top_n: int = 10) -> pd.DataFrame:
        """
        Generates Top-N recommendations for a user, excluding movies they already rated.
        Returns a DataFrame with columns: movie_idx, movieId, title, genres, score, reason.
        """
        if user_id not in self.pipeline.user_to_idx:
            logger.warning(f"User ID {user_id} not found. Falling back to Popularity model.")
            user_idx = None
            model_name = "Popularity"
        else:
            user_idx = self.pipeline.user_to_idx[user_id]
            
        num_items = self.pipeline.num_items
        all_item_indices = np.arange(num_items)
        
        # 1. Generate scores using selected model
        if model_name == "Popularity" or user_idx is None:
            scores = self.popularity_model.predict(None, all_item_indices)
        elif model_name == "Collaborative (SVD)":
            user_indices = np.full(num_items, user_idx)
            scores = self.svd_model.predict(user_indices, all_item_indices)
        elif model_name == "Content-Based":
            user_indices = np.full(num_items, user_idx)
            scores = self.content_model.predict(user_indices, all_item_indices)
        elif model_name == "Hybrid (LightFM)":
            user_indices = np.full(num_items, user_idx)
            scores = self.hybrid_model.predict(
                user_indices,
                all_item_indices,
                user_features=None,
                item_features=self.hybrid_item_features
            )
        else:
            raise ValueError(f"Unknown model name: {model_name}")
            
        # 2. Filter out already rated movies
        if user_idx is not None:
            rated_movies = self.get_user_rated_movies(user_idx)
            scores[rated_movies] = -np.inf
            
        # 3. Get top-N items
        top_indices = np.argsort(scores)[::-1][:top_n]
        top_scores = scores[top_indices]
        
        # 4. Construct recommendations DataFrame
        recommendations = []
        for rank, (idx, score) in enumerate(zip(top_indices, top_scores)):
            if score == -np.inf:
                continue
            movie_row = self.movies_df[self.movies_df["movie_idx"] == idx].iloc[0]
            
            reason = self.generate_reason(user_idx, idx, model_name, movie_row["genres"])
            
            recommendations.append({
                "Rank": rank + 1,
                "movie_idx": idx,
                "movieId": movie_row["movieId"],
                "title": movie_row["title"],
                "genres": movie_row["genres"],
                "score": float(score),
                "reason": reason
            })
            
        return pd.DataFrame(recommendations)

    def generate_reason(self, user_idx: int, movie_idx: int, model_name: str, movie_genres: str) -> str:
        """Generates a text explanation for the recommendation."""
        if user_idx is None or model_name == "Popularity":
            return "Recommended because it is currently trending and highly rated by users on the platform."
            
        if model_name == "Collaborative (SVD)":
            return "Recommended based on similar viewing patterns of other users with tastes like yours."
            
        # For Content and Hybrid, check genre matches
        user_ratings = self.ratings_df[self.ratings_df["user_idx"] == user_idx]
        if len(user_ratings) == 0:
            return "Recommended based on its general features matching your profile."
            
        user_movies = pd.merge(user_ratings, self.movies_df, on="movie_idx")
        genres_expanded = user_movies["genres"].str.split("|").explode()
        top_genres = genres_expanded.value_counts().index[:3].tolist()
        
        movie_genres_list = movie_genres.split("|")
        matching = [g for g in movie_genres_list if g in top_genres]
        
        if matching:
            return f"Recommended because you have rated many {', '.join(matching)} movies highly."
        else:
            return f"Recommended because it is highly rated in the {movie_genres_list[0]} genre, which aligns with your preferences."

    def get_similar_items(self, movie_idx: int, model_name: str, top_n: int = 5) -> pd.DataFrame:
        """
        Computes similar items to a target item.
        Uses latent embeddings for SVD and Hybrid, and genre vectors for Content-Based.
        """
        num_items = self.pipeline.num_items
        
        if model_name == "Collaborative (SVD)":
            embeddings = self.svd_model.VT.T  
        elif model_name == "Hybrid (LightFM)":
            _, embeddings = self.hybrid_model.get_item_representations(self.hybrid_item_features)
        else:
            embeddings = self.genres_matrix.toarray()
            
        target_vector = embeddings[movie_idx].reshape(1, -1)
        similarities = cosine_similarity(target_vector, embeddings).flatten()
        
        similarities[movie_idx] = -np.inf  
        top_indices = np.argsort(similarities)[::-1][:top_n]
        top_sims = similarities[top_indices]
        
        similar_movies = []
        for idx, sim in zip(top_indices, top_sims):
            movie_row = self.movies_df[self.movies_df["movie_idx"] == idx].iloc[0]
            similar_movies.append({
                "movie_idx": idx,
                "movieId": movie_row["movieId"],
                "title": movie_row["title"],
                "genres": movie_row["genres"],
                "similarity": float(sim)
            })
            
        return pd.DataFrame(similar_movies)
