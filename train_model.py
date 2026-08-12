import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
import joblib

from utils import get_logger, download_movielens_dataset
from preprocessing import RecommendationDataPipeline
from lightfm_model import LightFM

logger = get_logger("train_model")

from recommendation import PopularityRecommender, SVDCollaborativeFilter, ContentBasedFilter


def evaluate_model(model, train_interactions, test_interactions, pipeline, item_features=None, k=10):
    """
    Evaluates recommender performance on test interactions.
    Computes Precision@K, Recall@K, and AUC score.
    """
    num_users = pipeline.num_users
    num_items = pipeline.num_items
    
    # Pre-score all user-item pairs to make evaluation fast
    if isinstance(model, PopularityRecommender):
        # Movie scores are independent of user
        scores = np.tile(model.movie_scores, (num_users, 1))
    elif isinstance(model, SVDCollaborativeFilter):
        scores = model.U_sigma @ model.VT
    elif isinstance(model, ContentBasedFilter):
        scores = model.user_profiles @ model.movie_features.T
    elif isinstance(model, LightFM):
        user_biases, user_embeddings = model.get_user_representations()
        item_biases, item_embeddings = model.get_item_representations(item_features)
        scores = user_embeddings @ item_embeddings.T + user_biases[:, np.newaxis] + item_biases[np.newaxis, :]
    else:
        raise TypeError("Unknown model type")
        
    # Group test ratings and training ratings by user for fast lookup
    train_csr = train_interactions.tocsr()
    test_csr = test_interactions.tocsr()
    
    precisions = []
    recalls = []
    aucs = []
    
    for u in range(num_users):
        # Training items: exclude from test evaluation candidates
        train_items = train_csr.getrow(u).indices
        
        # Test items with rating >= 3.5 are positive, others ignored or treated as negative
        user_test_ratings = test_csr.getrow(u)
        test_pos_items = user_test_ratings.indices[user_test_ratings.data >= 3.5]
        
        if len(test_pos_items) == 0:
            continue
            
        # Get predictions for all items, setting train items to -inf
        u_scores = scores[u].copy()
        u_scores[train_items] = -np.inf
        
        # Precision@K / Recall@K
        top_k = np.argsort(u_scores)[::-1][:k]
        rec_k_set = set(top_k)
        test_pos_set = set(test_pos_items)
        hits = len(rec_k_set.intersection(test_pos_set))
        
        precision = hits / k
        recall = hits / len(test_pos_set)
        
        precisions.append(precision)
        recalls.append(recall)
        
        # AUC Score
        candidates_mask = np.ones(num_items, dtype=bool)
        candidates_mask[train_items] = False
        
        candidate_scores = u_scores[candidates_mask]
        candidate_indices = np.where(candidates_mask)[0]
        labels = np.array([1 if idx in test_pos_set else 0 for idx in candidate_indices])
        
        if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
            aucs.append(0.5)
        else:
            auc = roc_auc_score(labels, candidate_scores)
            aucs.append(auc)
            
    return np.mean(precisions), np.mean(recalls), np.mean(aucs)


def train_and_save_all(epochs: int = 15, no_components: int = 10, learning_rate: float = 0.05):
    """Downloads dataset, trains all four recommenders, compares metrics, and saves models."""
    logger.info("Initializing model training pipeline...")
    
    # 1. Download dataset
    dataset_dir = download_movielens_dataset()
    
    # 2. Preprocess data
    pipeline = RecommendationDataPipeline(dataset_dir)
    ratings_df, movies_df = pipeline.load_raw_data()
    ratings_clean, movies_clean = pipeline.clean_and_encode(ratings_df, movies_df)
    
    train_df, test_df = pipeline.split_data(ratings_clean, test_size=0.2)
    
    train_interactions = pipeline.build_interaction_matrix(train_df, threshold=0.0)
    test_interactions = pipeline.build_interaction_matrix(test_df, threshold=0.0)
    
    # Prepare features
    # Genres-only features for Content-Based model
    genres_matrix = pipeline.build_item_features(movies_clean, include_identity=False)
    # Identity + Genres features for Hybrid model (LightFM)
    hybrid_item_features = pipeline.build_item_features(movies_clean, include_identity=True)
    
    # Save Preprocessing Pipeline
    pipeline.save_pipeline("models")
    
    # 3. Train all models
    logger.info("--- Training Models ---")
    
    # Popularity Recommender
    pop_model = PopularityRecommender()
    pop_model.fit(train_df, movies_clean)
    
    # Collaborative Filtering (SVD)
    svd_model = SVDCollaborativeFilter(n_components=no_components)
    svd_model.fit(train_interactions)
    
    # Content-Based Recommender
    content_model = ContentBasedFilter()
    content_model.fit(train_interactions, genres_matrix)
    
    # Hybrid Recommender (LightFM Fallback)
    hybrid_model = LightFM(
        no_components=no_components,
        loss="bpr",
        learning_rate=learning_rate,
        item_alpha=1e-6,
        user_alpha=1e-6,
        random_state=42
    )
    hybrid_model.fit(
        train_interactions,
        user_features=None,
        item_features=hybrid_item_features,
        epochs=epochs,
        verbose=True
    )
    
    # 4. Evaluate models
    logger.info("--- Evaluating Models ---")
    metrics = {}
    
    k = 10
    
    # Evaluate Popularity
    p_pop, r_pop, a_pop = evaluate_model(pop_model, train_interactions, test_interactions, pipeline, k=k)
    metrics["Popularity"] = {"Precision@10": p_pop, "Recall@10": r_pop, "AUC": a_pop}
    logger.info(f"Popularity: Precision@10={p_pop:.4f}, Recall@10={r_pop:.4f}, AUC={a_pop:.4f}")
    
    # Evaluate SVD
    p_svd, r_svd, a_svd = evaluate_model(svd_model, train_interactions, test_interactions, pipeline, k=k)
    metrics["Collaborative (SVD)"] = {"Precision@10": p_svd, "Recall@10": r_svd, "AUC": a_svd}
    logger.info(f"SVD: Precision@10={p_svd:.4f}, Recall@10={r_svd:.4f}, AUC={a_svd:.4f}")
    
    # Evaluate Content-Based
    p_cnt, r_cnt, a_cnt = evaluate_model(content_model, train_interactions, test_interactions, pipeline, genres_matrix, k=k)
    metrics["Content-Based"] = {"Precision@10": p_cnt, "Recall@10": r_cnt, "AUC": a_cnt}
    logger.info(f"Content-Based: Precision@10={p_cnt:.4f}, Recall@10={r_cnt:.4f}, AUC={a_cnt:.4f}")
    
    # Evaluate Hybrid (LightFM)
    p_hyb, r_hyb, a_hyb = evaluate_model(hybrid_model, train_interactions, test_interactions, pipeline, hybrid_item_features, k=k)
    metrics["Hybrid (LightFM)"] = {"Precision@10": p_hyb, "Recall@10": r_hyb, "AUC": a_hyb}
    logger.info(f"Hybrid: Precision@10={p_hyb:.4f}, Recall@10={r_hyb:.4f}, AUC={a_hyb:.4f}")
    
    # 5. Save models and metrics
    logger.info("Saving trained models and metrics comparison to disk...")
    os.makedirs("models", exist_ok=True)
    joblib.dump(pop_model, "models/popularity_model.pkl")
    joblib.dump(svd_model, "models/svd_model.pkl")
    joblib.dump(content_model, "models/content_model.pkl")
    joblib.dump(hybrid_model, "models/hybrid_model.pkl")
    joblib.dump(metrics, "models/metrics_comparison.pkl")
    
    # Save the datasets for easy load in the Streamlit app
    ratings_clean.to_pickle("models/ratings_clean.pkl")
    movies_clean.to_pickle("models/movies_clean.pkl")
    
    # Save sparse matrices for explainability/history lookup
    joblib.dump(train_interactions, "models/train_interactions.pkl")
    joblib.dump(test_interactions, "models/test_interactions.pkl")
    joblib.dump(genres_matrix, "models/genres_matrix.pkl")
    joblib.dump(hybrid_item_features, "models/hybrid_item_features.pkl")
    
    logger.info("Successfully trained, evaluated, and saved all models and assets!")

if __name__ == "__main__":
    train_and_save_all()
