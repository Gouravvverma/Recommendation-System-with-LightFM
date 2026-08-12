import os
import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.optim as optim
from utils import get_logger

logger = get_logger("lightfm_model")

def scipy_csr_to_pytorch_sparse(matrix: sp.csr_matrix) -> torch.Tensor:
    """Converts a SciPy CSR/COO sparse matrix into a PyTorch sparse COO FloatTensor."""
    coo = matrix.tocoo()
    values = coo.data
    indices = np.vstack((coo.row, coo.col))
    i = torch.LongTensor(indices)
    v = torch.FloatTensor(values)
    shape = coo.shape
    return torch.sparse_coo_tensor(i, v, torch.Size(shape))

class HybridMFModel(nn.Module):
    def __init__(self, num_user_features: int, num_item_features: int, no_components: int = 10):
        super().__init__()
        # Embedding weights for user and item features
        self.user_embeddings = nn.Embedding(num_user_features, no_components)
        self.item_embeddings = nn.Embedding(num_item_features, no_components)
        
        # Bias weights for user and item features
        self.user_biases = nn.Embedding(num_user_features, 1)
        self.item_biases = nn.Embedding(num_item_features, 1)
        
        # Initialize parameters
        nn.init.normal_(self.user_embeddings.weight, std=0.01)
        nn.init.normal_(self.item_embeddings.weight, std=0.01)
        nn.init.zeros_(self.user_biases.weight)
        nn.init.zeros_(self.item_biases.weight)
        
    def forward(self, user_feats_sparse: torch.Tensor, item_feats_sparse: torch.Tensor):
        # user_feats_sparse: sparse tensor of shape (B, U_F)
        # item_feats_sparse: sparse tensor of shape (B, I_F)
        
        # Project user features into user latent space
        user_rep = torch.sparse.mm(user_feats_sparse, self.user_embeddings.weight)  # (B, d)
        user_bias = torch.sparse.mm(user_feats_sparse, self.user_biases.weight).squeeze(1)  # (B,)
        
        # Project item features into item latent space
        item_rep = torch.sparse.mm(item_feats_sparse, self.item_embeddings.weight)  # (B, d)
        item_bias = torch.sparse.mm(item_feats_sparse, self.item_biases.weight).squeeze(1)  # (B,)
        
        # Dot product prediction
        scores = (user_rep * item_rep).sum(dim=1) + user_bias + item_bias
        return scores, user_rep, item_rep

class LightFM:
    """
    Custom PyTorch implementation of the Hybrid Matrix Factorization model (LightFM)
    supporting both user/item content features and collaborative filtering.
    Optimized with PyTorch sparse matrix operations for extremely fast training.
    """
    def __init__(
        self,
        no_components: int = 10,
        loss: str = 'bpr',
        learning_rate: float = 0.05,
        item_alpha: float = 1e-6,
        user_alpha: float = 1e-6,
        random_state: int = None
    ):
        self.no_components = no_components
        self.loss = loss
        self.learning_rate = learning_rate
        self.item_alpha = item_alpha
        self.user_alpha = user_alpha
        self.random_state = random_state
        
        if random_state is not None:
            torch.manual_seed(random_state)
            np.random.seed(random_state)
            
        self.model = None
        self.num_user_features = 0
        self.num_item_features = 0

    def fit(
        self,
        interactions: sp.coo_matrix,
        user_features: sp.csr_matrix = None,
        item_features: sp.csr_matrix = None,
        sample_weight: sp.coo_matrix = None,
        epochs: int = 10,
        num_threads: int = 1,
        verbose: bool = False
    ):
        """
        Fits the hybrid model using positive interactions and BPR pairwise ranking loss.
        """
        # Convert interactions to SciPy COO matrix if it isn't already
        if not isinstance(interactions, sp.coo_matrix):
            interactions = interactions.tocoo()
            
        num_users, num_items = interactions.shape
        
        # Precompute user rated items as sets for fast O(1) negative sampling
        interactions_csr = interactions.tocsr()
        user_rated_items = [set(interactions_csr.getrow(u).indices) for u in range(num_users)]
        
        # Set up fallback identity features if none provided
        if user_features is None:
            user_features = sp.identity(num_users, format="csr", dtype=np.float32)
        if item_features is None:
            item_features = sp.identity(num_items, format="csr", dtype=np.float32)
            
        self.num_user_features = user_features.shape[1]
        self.num_item_features = item_features.shape[1]
        
        logger.info(f"Training Custom Sparse Hybrid model. Users: {num_users}, Items: {num_items}, "
                    f"User Features: {self.num_user_features}, Item Features: {self.num_item_features}")
        
        self.model = HybridMFModel(self.num_user_features, self.num_item_features, self.no_components)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        
        # Filter for positive interactions
        pos_users = interactions.row
        pos_items = interactions.col
        num_samples = len(pos_users)
        
        # Batch size
        batch_size = min(1024, num_samples)
        
        for epoch in range(epochs):
            self.model.train()
            shuffled_idx = np.random.permutation(num_samples)
            shuffled_users = pos_users[shuffled_idx]
            shuffled_items = pos_items[shuffled_idx]
            
            epoch_loss = 0.0
            
            for start_idx in range(0, num_samples, batch_size):
                end_idx = min(start_idx + batch_size, num_samples)
                u_batch = shuffled_users[start_idx:end_idx]
                i_batch = shuffled_items[start_idx:end_idx]
                
                # Sample negative items (movies not rated by the user)
                j_batch = []
                for u in u_batch:
                    rated = user_rated_items[u]
                    neg = np.random.randint(0, num_items)
                    while neg in rated:
                        neg = np.random.randint(0, num_items)
                    j_batch.append(neg)
                j_batch = np.array(j_batch)
                
                # Slice Scipy CSR slices for batch users and items
                u_feats_sparse = scipy_csr_to_pytorch_sparse(user_features[u_batch])
                i_feats_sparse = scipy_csr_to_pytorch_sparse(item_features[i_batch])
                j_feats_sparse = scipy_csr_to_pytorch_sparse(item_features[j_batch])
                
                optimizer.zero_grad()
                
                # Forward pass using sparse tensors
                pos_scores, u_rep, i_rep = self.model(u_feats_sparse, i_feats_sparse)
                neg_scores, _, j_rep = self.model(u_feats_sparse, j_feats_sparse)
                
                # BPR Loss (negative log sigmoid of difference)
                loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-15).mean()
                
                # L2 Regularization (weight decay)
                l2_reg = 0.0
                if self.user_alpha > 0:
                    l2_reg += self.user_alpha * (u_rep.pow(2).sum() + self.model.user_biases.weight.pow(2).sum())
                if self.item_alpha > 0:
                    l2_reg += self.item_alpha * (i_rep.pow(2).sum() + j_rep.pow(2).sum() + self.model.item_biases.weight.pow(2).sum())
                    
                loss = loss + l2_reg
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item() * (end_idx - start_idx)
                
            if verbose and (epoch % max(1, epochs // 5) == 0 or epoch == epochs - 1):
                logger.info(f"Epoch {epoch + 1}/{epochs} - BPR Loss: {epoch_loss / num_samples:.4f}")
                
        return self

    def predict(
        self,
        user_ids: np.ndarray,
        item_ids: np.ndarray,
        user_features: sp.csr_matrix = None,
        item_features: sp.csr_matrix = None
    ) -> np.ndarray:
        """
        Predicts scores for user-item pairs.
        """
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
            
        # Default identity features if not provided
        if user_features is None:
            user_features = sp.identity(self.model.user_embeddings.weight.shape[0], format="csr", dtype=np.float32)
        if item_features is None:
            item_features = sp.identity(self.model.item_embeddings.weight.shape[0], format="csr", dtype=np.float32)
            
        self.model.eval()
        with torch.no_grad():
            u_feats = user_features[user_ids]
            i_feats = item_features[item_ids]
            
            u_feats_sparse = scipy_csr_to_pytorch_sparse(u_feats)
            i_feats_sparse = scipy_csr_to_pytorch_sparse(i_feats)
            
            scores, _, _ = self.model(u_feats_sparse, i_feats_sparse)
            return scores.numpy()

    def get_user_representations(self, user_features: sp.csr_matrix = None):
        """
        Returns biases and latent representations for all users.
        """
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        if user_features is None:
            user_features = sp.identity(self.model.user_embeddings.weight.shape[0], format="csr", dtype=np.float32)
            
        self.model.eval()
        with torch.no_grad():
            u_feats_sparse = scipy_csr_to_pytorch_sparse(user_features)
            user_rep = torch.sparse.mm(u_feats_sparse, self.model.user_embeddings.weight)
            user_bias = torch.sparse.mm(u_feats_sparse, self.model.user_biases.weight).squeeze(1)
            return user_bias.numpy(), user_rep.numpy()

    def get_item_representations(self, item_features: sp.csr_matrix = None):
        """
        Returns biases and latent representations for all items.
        """
        if self.model is None:
            raise ValueError("Model is not fitted yet.")
        if item_features is None:
            item_features = sp.identity(self.model.item_embeddings.weight.shape[0], format="csr", dtype=np.float32)
            
        self.model.eval()
        with torch.no_grad():
            i_feats_sparse = scipy_csr_to_pytorch_sparse(item_features)
            item_rep = torch.sparse.mm(i_feats_sparse, self.model.item_embeddings.weight)
            item_bias = torch.sparse.mm(i_feats_sparse, self.model.item_biases.weight).squeeze(1)
            return item_bias.numpy(), item_rep.numpy()
