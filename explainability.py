import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from utils import get_logger

logger = get_logger("explainability")

class ExplainabilityEngine:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        
        # Load pipeline
        from preprocessing import RecommendationDataPipeline
        self.pipeline = RecommendationDataPipeline.load_pipeline(models_dir)
        
        # Load datasets
        self.ratings_df = pd.read_pickle(os.path.join(models_dir, "ratings_clean.pkl"))
        self.movies_df = pd.read_pickle(os.path.join(models_dir, "movies_clean.pkl"))
        
        # Load models
        self.svd_model = joblib.load(os.path.join(models_dir, "svd_model.pkl"))
        self.content_model = joblib.load(os.path.join(models_dir, "content_model.pkl"))
        self.hybrid_model = joblib.load(os.path.join(models_dir, "hybrid_model.pkl"))
        
        # Load interactions
        self.train_interactions = joblib.load(os.path.join(models_dir, "train_interactions.pkl"))

    def get_similar_users(self, user_idx: int, model_name: str, top_n: int = 5) -> pd.DataFrame:
        """
        Calculates similar users to a target user.
        Uses latent user embeddings for SVD and Hybrid models.
        """
        num_users = self.pipeline.num_users
        
        if model_name == "Collaborative (SVD)":
            embeddings = self.svd_model.U_sigma  # Shape: (num_users, components)
        elif model_name == "Hybrid (LightFM)":
            _, embeddings = self.hybrid_model.get_user_representations()  # Shape: (num_users, components)
        else:
            # Fallback to user profiles for Content-Based
            embeddings = self.content_model.user_profiles
            
        target_vector = embeddings[user_idx].reshape(1, -1)
        similarities = cosine_similarity(target_vector, embeddings).flatten()
        
        # Exclude self
        similarities[user_idx] = -np.inf
        top_indices = np.argsort(similarities)[::-1][:top_n]
        top_sims = similarities[top_indices]
        
        similar_users = []
        for idx, sim in zip(top_indices, top_sims):
            u_id = self.pipeline.idx_to_user[idx]
            
            # Count common movies rated
            target_rated = set(self.train_interactions.getrow(user_idx).indices)
            peer_rated = set(self.train_interactions.getrow(idx).indices)
            common_ratings = len(target_rated.intersection(peer_rated))
            
            similar_users.append({
                "user_idx": idx,
                "userId": u_id,
                "similarity": float(sim),
                "common_movies_rated": common_ratings
            })
            
        return pd.DataFrame(similar_users)

    def get_genre_contributions(self, user_idx: int) -> pd.DataFrame:
        """
        Extracts how much each genre contributes to the user's taste profile.
        Returns a DataFrame sorted by contribution weight.
        """
        user_profile = self.content_model.user_profiles[user_idx]
        genres = self.pipeline.genres_list
        
        contributions = []
        for genre, val in zip(genres, user_profile):
            if val > 0:
                contributions.append({
                    "Genre": genre,
                    "Weight": float(val)
                })
                
        df = pd.DataFrame(contributions)
        if len(df) > 0:
            df = df.sort_values(by="Weight", ascending=False).reset_index(drop=True)
            # Standardize to percentage
            df["Contribution %"] = (df["Weight"] / df["Weight"].sum() * 100).round(1)
        return df

    def calculate_confidence(self, scores: np.ndarray) -> np.ndarray:
        """
        Maps raw prediction scores to a human-interpretable confidence percentage (0-100%).
        Uses a sigmoid transformation tuned to typical recommendation score ranges.
        """
        # Min-max scale scores first to normalize them
        valid_scores = scores[scores != -np.inf]
        if len(valid_scores) == 0:
            return np.zeros_like(scores)
            
        s_min = valid_scores.min()
        s_max = valid_scores.max()
        
        if s_max == s_min:
            return np.full_like(scores, 50.0)
            
        scaled = (scores - s_min) / (s_max - s_min)
        
        # Apply sigmoid to create a premium curve where top choices are in the 80-99% range
        # mapping 0-1 scale to 50%-99% confidence range
        confidence = 50.0 + 49.0 * (1 / (1 + np.exp(-5 * (scaled - 0.2))))
        
        # Set -inf elements to 0
        confidence[scores == -np.inf] = 0.0
        return np.round(confidence, 1)
