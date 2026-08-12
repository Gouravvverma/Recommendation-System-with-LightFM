import os
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
from utils import get_logger

logger = get_logger("preprocessing")

class RecommendationDataPipeline:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.user_to_idx = {}
        self.idx_to_user = {}
        self.movie_to_idx = {}
        self.idx_to_movie = {}
        
        self.num_users = 0
        self.num_items = 0
        
        self.genres_list = []
        self.mlb = None
        
    def load_raw_data(self):
        """Loads ratings.csv and movies.csv from the extracted folder."""
        ratings_path = os.path.join(self.data_dir, "ratings.csv")
        movies_path = os.path.join(self.data_dir, "movies.csv")
        
        if not os.path.exists(ratings_path) or not os.path.exists(movies_path):
            raise FileNotFoundError(f"Ratings or Movies CSV file not found in {self.data_dir}")
            
        ratings_df = pd.read_csv(ratings_path)
        movies_df = pd.read_csv(movies_path)
        
        logger.info(f"Loaded {len(ratings_df)} ratings and {len(movies_df)} movies.")
        return ratings_df, movies_df

    def clean_and_encode(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame):
        """Removes duplicates, handles missing values, and encodes IDs sequentially."""
        # 1. Clean ratings
        ratings_df = ratings_df.drop_duplicates(subset=["userId", "movieId"])
        ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"])
        
        # 2. Clean movies
        movies_df = movies_df.drop_duplicates(subset=["movieId"])
        movies_df = movies_df.dropna(subset=["movieId", "title"])
        movies_df["genres"] = movies_df["genres"].fillna("(no genres listed)")
        
        # 3. Filter ratings to only include movies that exist in movies_df
        ratings_df = ratings_df[ratings_df["movieId"].isin(movies_df["movieId"])]
        
        # 4. Fit encoders
        unique_users = sorted(ratings_df["userId"].unique())
        self.user_to_idx = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.idx_to_user = {idx: user_id for user_id, idx in self.user_to_idx.items()}
        self.num_users = len(unique_users)
        
        unique_movies = sorted(movies_df["movieId"].unique())
        self.movie_to_idx = {movie_id: idx for idx, movie_id in enumerate(unique_movies)}
        self.idx_to_movie = {idx: movie_id for movie_id, idx in self.movie_to_idx.items()}
        self.num_items = len(unique_movies)
        
        # Add encoded IDs to DataFrames
        ratings_df["user_idx"] = ratings_df["userId"].map(self.user_to_idx)
        ratings_df["movie_idx"] = ratings_df["movieId"].map(self.movie_to_idx)
        movies_df["movie_idx"] = movies_df["movieId"].map(self.movie_to_idx)
        
        logger.info(f"Encoded {self.num_users} users and {self.num_items} items.")
        return ratings_df, movies_df

    def split_data(self, ratings_df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
        """Splits ratings into train and test sets."""
        train_df, test_df = train_test_split(
            ratings_df, test_size=test_size, random_state=random_state, stratify=ratings_df["user_idx"]
        )
        logger.info(f"Split data into train size {len(train_df)} and test size {len(test_df)}.")
        return train_df, test_df

    def build_interaction_matrix(self, ratings_df: pd.DataFrame, threshold: float = 0.0) -> sp.coo_matrix:
        """
        Builds user-item interaction matrix.
        If threshold > 0, returns binary interactions (explicit ratings >= threshold).
        Else, returns explicit rating scores.
        """
        # Exclude ratings below threshold if we want binary interactions
        if threshold > 0.0:
            df = ratings_df[ratings_df["rating"] >= threshold].copy()
            data = np.ones(len(df), dtype=np.float32)
        else:
            df = ratings_df.copy()
            data = df["rating"].values.astype(np.float32)
            
        rows = df["user_idx"].values
        cols = df["movie_idx"].values
        
        interaction_matrix = sp.coo_matrix(
            (data, (rows, cols)), shape=(self.num_users, self.num_items)
        )
        return interaction_matrix

    def build_item_features(self, movies_df: pd.DataFrame, include_identity: bool = True) -> sp.csr_matrix:
        """
        Builds the item feature matrix based on movie genres.
        Optionally appends the item identity matrix to construct hybrid features.
        """
        # Split pipe-separated genres
        genres_series = movies_df["genres"].apply(lambda x: x.split("|"))
        
        self.mlb = MultiLabelBinarizer()
        genres_encoded = self.mlb.fit_transform(genres_series)
        self.genres_list = list(self.mlb.classes_)
        
        genres_sparse = sp.csr_matrix(genres_encoded, dtype=np.float32)
        
        if include_identity:
            # Stack item identity matrix and genre features horizontally
            identity = sp.identity(self.num_items, format="csr", dtype=np.float32)
            item_features = sp.hstack([identity, genres_sparse], format="csr")
        else:
            item_features = genres_sparse
            
        logger.info(f"Created item features matrix with shape {item_features.shape}")
        return item_features

    def build_user_features(self, include_identity: bool = True) -> sp.csr_matrix:
        """
        Builds user features. For MovieLens small, this is simply the identity matrix.
        """
        user_features = sp.identity(self.num_users, format="csr", dtype=np.float32)
        logger.info(f"Created user features matrix with shape {user_features.shape}")
        return user_features

    def save_pipeline(self, save_dir: str = "models"):
        """Saves mappings and estimators to disk."""
        os.makedirs(save_dir, exist_ok=True)
        pipeline_data = {
            "user_to_idx": self.user_to_idx,
            "idx_to_user": self.idx_to_user,
            "movie_to_idx": self.movie_to_idx,
            "idx_to_movie": self.idx_to_movie,
            "num_users": self.num_users,
            "num_items": self.num_items,
            "genres_list": self.genres_list,
            "mlb": self.mlb
        }
        pipeline_path = os.path.join(save_dir, "data_pipeline.pkl")
        joblib.dump(pipeline_data, pipeline_path)
        logger.info(f"Saved preprocessing pipeline to {pipeline_path}")

    @classmethod
    def load_pipeline(cls, save_dir: str = "models"):
        """Loads mapping and estimators from disk."""
        pipeline_path = os.path.join(save_dir, "data_pipeline.pkl")
        if not os.path.exists(pipeline_path):
            raise FileNotFoundError(f"Pipeline file {pipeline_path} not found.")
            
        pipeline_data = joblib.load(pipeline_path)
        pipeline = cls("")
        pipeline.user_to_idx = pipeline_data["user_to_idx"]
        pipeline.idx_to_user = pipeline_data["idx_to_user"]
        pipeline.movie_to_idx = pipeline_data["movie_to_idx"]
        pipeline.idx_to_movie = pipeline_data["idx_to_movie"]
        pipeline.num_users = pipeline_data["num_users"]
        pipeline.num_items = pipeline_data["num_items"]
        pipeline.genres_list = pipeline_data["genres_list"]
        pipeline.mlb = pipeline_data["mlb"]
        
        logger.info(f"Loaded preprocessing pipeline from {pipeline_path}")
        return pipeline
