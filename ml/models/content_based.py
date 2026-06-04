"""
Content-Based Filtering using TF-IDF and semantic embeddings.
Generates item embeddings from title, description, tags, and metadata.
"""
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
import logging

logger = logging.getLogger(__name__)


class ContentBasedModel:
    """
    Content-based recommender using TF-IDF item representations.
    Can be combined with dense embeddings from a sentence transformer.
    """

    def __init__(self, max_features: int = 5000):
        self.max_features = max_features
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.item_matrix: Optional[np.ndarray] = None
        self.item_ids: List[str] = []
        self.item_index: Dict[str, int] = {}
        self.user_profiles: Dict[str, np.ndarray] = {}
        self.is_fitted = False

    def _build_item_text(self, item: Dict) -> str:
        """Concatenate item fields into a single text document."""
        parts = [
            item.get("title", ""),
            item.get("description", "") or "",
            " ".join(item.get("tags", [])),
            item.get("category", ""),
        ]
        metadata = item.get("metadata", {})
        for k, v in metadata.items():
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, list):
                parts.extend(str(x) for x in v)
        return " ".join(filter(None, parts))

    def fit(self, items: List[Dict]) -> None:
        """
        Fit the content model on items.

        items: [{"item_id": str, "title": str, "description": str,
                 "tags": List[str], "category": str, "metadata": dict}, ...]
        """
        if not items:
            logger.warning("No items to fit content model")
            return

        logger.info(f"Fitting content model on {len(items)} items")

        self.item_ids = [item["item_id"] for item in items]
        self.item_index = {iid: idx for idx, iid in enumerate(self.item_ids)}

        texts = [self._build_item_text(item) for item in items]
        tfidf_matrix = self.tfidf.fit_transform(texts)
        self.item_matrix = normalize(tfidf_matrix.toarray(), norm="l2")

        self.is_fitted = True
        logger.info(f"Content model fitted: {len(self.item_ids)} items, vocab={self.max_features}")

    def build_user_profile(
        self,
        user_id: str,
        liked_item_ids: List[str],
        weights: Optional[List[float]] = None,
    ) -> np.ndarray:
        """
        Build a user profile vector from liked/interacted items.
        Weighted average of item content vectors.
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        valid_items = [(iid, w) for iid, w in zip(
            liked_item_ids,
            weights or [1.0] * len(liked_item_ids)
        ) if iid in self.item_index]

        if not valid_items:
            profile = np.zeros(self.item_matrix.shape[1])
        else:
            vecs = np.array([
                self.item_matrix[self.item_index[iid]] * w
                for iid, w in valid_items
            ])
            profile = vecs.mean(axis=0)
            norm = np.linalg.norm(profile)
            if norm > 0:
                profile /= norm

        self.user_profiles[user_id] = profile
        return profile

    def recommend_for_user(
        self,
        user_id: str,
        top_k: int = 10,
        exclude_ids: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        """Recommend items based on user content profile."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        profile = self.user_profiles.get(user_id)
        if profile is None or np.allclose(profile, 0):
            return []

        scores = self.item_matrix @ profile
        exclude_set = set(exclude_ids or [])

        ranked = sorted(
            [(self.item_ids[i], float(scores[i]))
             for i in range(len(self.item_ids))
             if self.item_ids[i] not in exclude_set],
            key=lambda x: -x[1],
        )
        return ranked[:top_k]

    def similar_items(
        self,
        item_id: str,
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """Find items similar to a given item by content."""
        if not self.is_fitted:
            raise RuntimeError("Model not fitted")

        idx = self.item_index.get(item_id)
        if idx is None:
            return []

        item_vec = self.item_matrix[idx].reshape(1, -1)
        similarities = cosine_similarity(item_vec, self.item_matrix)[0]
        similarities[idx] = -1

        top_indices = np.argsort(-similarities)[:top_k]
        return [(self.item_ids[i], float(similarities[i])) for i in top_indices]

    def keyword_search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """TF-IDF keyword search over items."""
        if not self.is_fitted:
            return []

        query_vec = self.tfidf.transform([query])
        query_arr = normalize(query_vec.toarray(), norm="l2")[0]
        scores = self.item_matrix @ query_arr

        top_indices = np.argsort(-scores)[:top_k]
        return [
            (self.item_ids[i], float(scores[i]))
            for i in top_indices
            if scores[i] > 0
        ]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "content_model.pkl"), "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Content model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "ContentBasedModel":
        model_path = os.path.join(path, "content_model.pkl")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model found at {model_path}")
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Content model loaded from {path}")
        return model
