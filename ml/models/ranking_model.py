"""
Learning-to-Rank model.
Takes candidate items and re-ranks them using gradient boosted trees (LightGBM).
Features: user features + item features + cross features + context features.
"""
import numpy as np
import pickle
import os
from typing import List, Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class RankingModel:
    """
    LightGBM-based re-ranking model.
    Scores (user, item) pairs and returns ranked candidates.
    Falls back to passthrough scoring if model is not fitted.
    """

    def __init__(self):
        self.model = None
        self.feature_names: List[str] = []
        self.is_fitted = False

    def _build_features(
        self,
        user_features: Dict,
        item_features: Dict,
        candidate_score: float,
    ) -> np.ndarray:
        """
        Build feature vector for a (user, item) pair.

        user_features: age, num_interactions, avg_rating, preferred_categories
        item_features: popularity, avg_rating, recency_score, category_one_hot
        """
        u_age = float(user_features.get("age", 30))
        u_num_interactions = float(user_features.get("num_interactions", 0))
        u_avg_rating_given = float(user_features.get("avg_rating_given", 3.0))

        i_popularity = float(item_features.get("popularity_score", 0))
        i_avg_rating = float(item_features.get("avg_rating", 0))
        i_view_count = float(item_features.get("view_count", 0))
        i_recency = float(item_features.get("recency_score", 0))

        cross_pop_interaction = u_num_interactions * i_popularity

        return np.array([
            u_age,
            u_num_interactions,
            u_avg_rating_given,
            i_popularity,
            i_avg_rating,
            i_view_count,
            i_recency,
            candidate_score,
            cross_pop_interaction,
        ], dtype=np.float32)

    def fit(
        self,
        training_samples: List[Dict],
    ) -> None:
        """
        Fit the LightGBM ranker.

        training_samples: list of dicts with keys:
            user_features, item_features, candidate_score, label (0/1 or relevance)
        """
        try:
            import lightgbm as lgb
        except ImportError:
            logger.warning("LightGBM not installed, ranking model will use passthrough scoring")
            return

        if not training_samples:
            return

        X = np.array([
            self._build_features(
                s["user_features"],
                s["item_features"],
                s["candidate_score"],
            )
            for s in training_samples
        ])
        y = np.array([s["label"] for s in training_samples], dtype=np.float32)

        self.feature_names = [
            "user_age", "user_num_interactions", "user_avg_rating",
            "item_popularity", "item_avg_rating", "item_view_count",
            "item_recency", "candidate_score", "cross_pop_interaction",
        ]

        params = {
            "objective": "binary",
            "metric": "auc",
            "num_leaves": 63,
            "learning_rate": 0.05,
            "feature_fraction": 0.9,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "n_estimators": 200,
        }

        dtrain = lgb.Dataset(X, label=y, feature_name=self.feature_names)
        self.model = lgb.train(params, dtrain, num_boost_round=200)
        self.is_fitted = True
        logger.info(f"Ranking model trained on {len(training_samples)} samples")

    def rank(
        self,
        candidates: List[Tuple[str, float]],
        user_features: Dict,
        item_features_map: Dict[str, Dict],
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Re-rank candidate (item_id, score) pairs.
        Returns top_k (item_id, ranking_score) tuples.
        """
        if not candidates:
            return []

        if not self.is_fitted or self.model is None:
            return sorted(candidates, key=lambda x: -x[1])[:top_k]

        try:
            import lightgbm as lgb
        except ImportError:
            return sorted(candidates, key=lambda x: -x[1])[:top_k]

        feature_matrix = np.array([
            self._build_features(
                user_features,
                item_features_map.get(item_id, {}),
                score,
            )
            for item_id, score in candidates
        ])

        ranking_scores = self.model.predict(feature_matrix)
        ranked = sorted(
            [(candidates[i][0], float(ranking_scores[i])) for i in range(len(candidates))],
            key=lambda x: -x[1],
        )
        return ranked[:top_k]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "ranking_model.pkl"), "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Ranking model saved to {path}")

    @classmethod
    def load(cls, path: str) -> "RankingModel":
        model_path = os.path.join(path, "ranking_model.pkl")
        if not os.path.exists(model_path):
            model = cls()
            logger.warning(f"No ranking model found at {model_path}, using passthrough")
            return model
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Ranking model loaded from {path}")
        return model
