"""
Collaborative Filtering using Matrix Factorization (SVD / ALS).
Supports user-user and item-item similarity.
"""
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict, Optional
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity
import logging

logger = logging.getLogger(__name__)


class CollaborativeFilteringModel:
    """
    Matrix Factorization based Collaborative Filtering.
    Uses TruncatedSVD (implicit ALS-like decomposition) on
    a user-item interaction matrix.
    """

    def __init__(self, n_factors: int = 128, n_iterations: int = 20):
        self.n_factors = n_factors
        self.n_iterations = n_iterations
        self.svd = TruncatedSVD(n_components=n_factors, n_iter=n_iterations, random_state=42)
        self.user_factors: Optional[np.ndarray] = None
        self.item_factors: Optional[np.ndarray] = None
        self.user_index: Dict[str, int] = {}
        self.item_index: Dict[str, int] = {}
        self.reverse_user_index: Dict[int, str] = {}
        self.reverse_item_index: Dict[int, str] = {}
        self.interaction_matrix: Optional[csr_matrix] = None
        self.is_fitted = False

    def _build_interaction_matrix(
        self,
        interactions: List[Dict],
    ) -> Tuple[csr_matrix, Dict, Dict]:
        """
        Build a sparse user-item interaction matrix.

        interactions: list of dicts with keys user_id, item_id, weight
        weight = implicit signal (view=1, click=2, like=3, purchase=5, watch=completion%)
        """
        users = sorted(set(i["user_id"] for i in interactions))
        items = sorted(set(i["item_id"] for i in interactions))

        self.user_index = {u: idx for idx, u in enumerate(users)}
        self.item_index = {i: idx for idx, i in enumerate(items)}
        self.reverse_user_index = {v: k for k, v in self.user_index.items()}
        self.reverse_item_index = {v: k for k, v in self.item_index.items()}

        rows, cols, data = [], [], []
        for inter in interactions:
            r = self.user_index.get(inter["user_id"])
            c = self.item_index.get(inter["item_id"])
            if r is not None and c is not None:
                rows.append(r)
                cols.append(c)
                data.append(inter["weight"])

        matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(len(users), len(items)),
            dtype=np.float32,
        )
        return matrix

    def fit(self, interactions: List[Dict]) -> None:
        """
        Train the model on interaction data.

        interactions: [{"user_id": str, "item_id": str, "weight": float}, ...]
        """
        if not interactions:
            logger.warning("No interactions to train on")
            return

        logger.info(f"Training CF model on {len(interactions)} interactions")
        self.interaction_matrix = self._build_interaction_matrix(interactions)

        n_components = min(
            self.n_factors,
            self.interaction_matrix.shape[0] - 1,
            self.interaction_matrix.shape[1] - 1,
        )
        if n_components < 1:
            logger.warning("Interaction matrix too small to decompose")
            return
        self.svd = TruncatedSVD(n_components=n_components, n_iter=self.n_iterations, random_state=42)
        self.user_factors = self.svd.fit_transform(self.interaction_matrix)
        self.item_factors = self.svd.components_.T

        self.is_fitted = True
        logger.info(
            f"CF model trained: {len(self.user_index)} users, "
            f"{len(self.item_index)} items, {self.n_factors} factors"
        )

    def recommend_for_user(
        self,
        user_id: str,
        top_k: int = 10,
        exclude_seen: bool = True,
    ) -> List[Tuple[str, float]]:
        """Return (item_id, score) tuples ranked by predicted preference."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        user_idx = self.user_index.get(user_id)
        if user_idx is None:
            logger.warning(f"Unknown user {user_id}, returning empty recommendations")
            return []

        user_vec = self.user_factors[user_idx]
        scores = self.item_factors @ user_vec

        if exclude_seen:
            seen_cols = self.interaction_matrix[user_idx].nonzero()[1]
            scores[seen_cols] = -np.inf

        top_indices = np.argsort(-scores)[:top_k]
        return [
            (self.reverse_item_index[i], float(scores[i]))
            for i in top_indices
            if scores[i] > -np.inf
        ]

    def similar_users(self, user_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Find users most similar to the given user."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        user_idx = self.user_index.get(user_id)
        if user_idx is None:
            return []

        user_vec = self.user_factors[user_idx].reshape(1, -1)
        similarities = cosine_similarity(user_vec, self.user_factors)[0]
        similarities[user_idx] = -1

        top_indices = np.argsort(-similarities)[:top_k]
        return [(self.reverse_user_index[i], float(similarities[i])) for i in top_indices]

    def similar_items(self, item_id: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Find items most similar to the given item."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        item_idx = self.item_index.get(item_id)
        if item_idx is None:
            return []

        item_vec = self.item_factors[item_idx].reshape(1, -1)
        similarities = cosine_similarity(item_vec, self.item_factors)[0]
        similarities[item_idx] = -1

        top_indices = np.argsort(-similarities)[:top_k]
        return [(self.reverse_item_index[i], float(similarities[i])) for i in top_indices]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "cf_model.pkl"), "wb") as f:
            pickle.dump(self, f)
        logger.info(f"CF model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "CollaborativeFilteringModel":
        model_path = os.path.join(path, "cf_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model found at {model_path}")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"CF model loaded from {path}")
        return model
