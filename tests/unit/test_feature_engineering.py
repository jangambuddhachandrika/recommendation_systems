"""Unit tests for feature engineering."""
import pytest
from ml.features.feature_engineering import (
    compute_user_features,
    compute_item_features,
    compute_interaction_weight,
    INTERACTION_WEIGHTS,
)
from datetime import datetime, timedelta


class TestInteractionWeights:
    def test_known_types(self):
        assert compute_interaction_weight("view") == 1.0
        assert compute_interaction_weight("click") == 2.0
        assert compute_interaction_weight("like") == 3.0
        assert compute_interaction_weight("purchase") == 5.0

    def test_watch_with_completion(self):
        weight = compute_interaction_weight("watch", completion_pct=50.0)
        assert weight == pytest.approx(2.5 * 0.5)

    def test_watch_full_completion(self):
        weight = compute_interaction_weight("watch", completion_pct=100.0)
        assert weight == pytest.approx(2.5)

    def test_watch_no_completion(self):
        weight = compute_interaction_weight("watch", completion_pct=None)
        assert weight == pytest.approx(2.5)

    def test_dislike_negative(self):
        assert compute_interaction_weight("dislike") < 0

    def test_unknown_type_defaults(self):
        weight = compute_interaction_weight("unknown_type")
        assert weight == 1.0


class TestComputeUserFeatures:
    def _make_interactions(self, types=None):
        types = types or ["view", "click", "like"]
        now = datetime.utcnow()
        return [
            {
                "interaction_type": t,
                "timestamp": (now - timedelta(hours=i)).isoformat(),
            }
            for i, t in enumerate(types)
        ]

    def test_basic_structure(self):
        user = {"age": 30, "location": "London", "interests": ["sci-fi"]}
        feats = compute_user_features(user, self._make_interactions(), [])
        assert "age" in feats
        assert "num_interactions" in feats
        assert "implicit_score" in feats
        assert "avg_rating_given" in feats
        assert "recency_score" in feats

    def test_num_interactions(self):
        user = {"age": 25}
        interactions = self._make_interactions(["view"] * 7)
        feats = compute_user_features(user, interactions, [])
        assert feats["num_interactions"] == 7

    def test_avg_rating_default(self):
        feats = compute_user_features({}, [], [])
        assert feats["avg_rating_given"] == 3.0

    def test_avg_rating_from_ratings(self):
        feats = compute_user_features(
            {}, [], [{"rating": 4.0}, {"rating": 2.0}]
        )
        assert feats["avg_rating_given"] == pytest.approx(3.0)

    def test_recency_score_recent(self):
        now = datetime.utcnow()
        interactions = [{"interaction_type": "view", "timestamp": now.isoformat()}]
        feats = compute_user_features({}, interactions, [])
        assert feats["recency_score"] > 0.9

    def test_recency_score_old(self):
        old = datetime.utcnow() - timedelta(days=200)
        interactions = [{"interaction_type": "view", "timestamp": old.isoformat()}]
        feats = compute_user_features({}, interactions, [])
        assert feats["recency_score"] == 0.0


class TestComputeItemFeatures:
    def _make_item(self, **kwargs):
        base = {
            "title": "Test Movie",
            "category": "movie",
            "tags": ["sci-fi"],
            "view_count": 100,
            "like_count": 20,
            "purchase_count": 5,
            "created_at": (datetime.utcnow() - timedelta(days=30)).isoformat(),
        }
        base.update(kwargs)
        return base

    def test_basic_structure(self):
        feats = compute_item_features(self._make_item(), [], [])
        assert "popularity_score" in feats
        assert "avg_rating" in feats
        assert "recency_score" in feats
        assert "days_old" in feats

    def test_popularity_increases_with_engagement(self):
        low = compute_item_features(self._make_item(view_count=10, like_count=1, purchase_count=0), [], [])
        high = compute_item_features(self._make_item(view_count=1000, like_count=500, purchase_count=100), [], [])
        assert high["popularity_score"] > low["popularity_score"]

    def test_recency_new_item(self):
        item = self._make_item(created_at=datetime.utcnow().isoformat())
        feats = compute_item_features(item, [], [])
        assert feats["recency_score"] == pytest.approx(1.0, abs=0.01)

    def test_recency_old_item(self):
        old = (datetime.utcnow() - timedelta(days=400)).isoformat()
        item = self._make_item(created_at=old)
        feats = compute_item_features(item, [], [])
        assert feats["recency_score"] == 0.0

    def test_avg_completion_watch(self):
        interactions = [
            {"interaction_type": "watch", "completion_percentage": 80.0},
            {"interaction_type": "watch", "completion_percentage": 60.0},
        ]
        feats = compute_item_features(self._make_item(), interactions, [])
        assert feats["avg_completion_pct"] == pytest.approx(70.0)
