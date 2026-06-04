"""Unit tests for the Collaborative Filtering model."""
import pytest
import numpy as np
import tempfile
import os
from ml.models.collaborative_filtering import CollaborativeFilteringModel


def make_interactions(n_users=10, n_items=15, density=0.4):
    interactions = []
    for uid in range(n_users):
        for iid in range(n_items):
            if np.random.random() < density:
                interactions.append({
                    "user_id": f"user_{uid}",
                    "item_id": f"item_{iid}",
                    "weight": np.random.uniform(1, 5),
                })
    return interactions


class TestCollaborativeFilteringModel:
    def test_fit_sets_is_fitted(self):
        model = CollaborativeFilteringModel(n_factors=16)
        interactions = make_interactions()
        model.fit(interactions)
        assert model.is_fitted

    def test_fit_builds_indexes(self):
        model = CollaborativeFilteringModel(n_factors=16)
        interactions = make_interactions(n_users=5, n_items=8)
        model.fit(interactions)
        assert len(model.user_index) == 5
        assert len(model.item_index) == 8

    def test_recommend_returns_list(self):
        model = CollaborativeFilteringModel(n_factors=16)
        interactions = make_interactions()
        model.fit(interactions)
        recs = model.recommend_for_user("user_0", top_k=5)
        assert isinstance(recs, list)
        assert len(recs) <= 5

    def test_recommend_excludes_seen(self):
        model = CollaborativeFilteringModel(n_factors=16)
        interactions = make_interactions(n_users=5, n_items=20, density=0.3)
        model.fit(interactions)
        recs = model.recommend_for_user("user_0", top_k=10, exclude_seen=True)
        seen = set(
            i["item_id"] for i in interactions if i["user_id"] == "user_0"
        )
        rec_ids = {r[0] for r in recs}
        assert len(rec_ids & seen) == 0

    def test_recommend_unknown_user_returns_empty(self):
        model = CollaborativeFilteringModel(n_factors=16)
        model.fit(make_interactions())
        recs = model.recommend_for_user("nonexistent_user", top_k=5)
        assert recs == []

    def test_recommend_scores_are_sorted_descending(self):
        model = CollaborativeFilteringModel(n_factors=16)
        model.fit(make_interactions())
        recs = model.recommend_for_user("user_0", top_k=10)
        scores = [s for _, s in recs]
        assert scores == sorted(scores, reverse=True)

    def test_similar_users(self):
        model = CollaborativeFilteringModel(n_factors=16)
        model.fit(make_interactions())
        similar = model.similar_users("user_0", top_k=3)
        assert len(similar) <= 3
        assert all(uid != "user_0" for uid, _ in similar)

    def test_similar_items(self):
        model = CollaborativeFilteringModel(n_factors=16)
        model.fit(make_interactions())
        similar = model.similar_items("item_0", top_k=5)
        assert len(similar) <= 5
        assert all(iid != "item_0" for iid, _ in similar)

    def test_not_fitted_raises(self):
        model = CollaborativeFilteringModel(n_factors=16)
        with pytest.raises(RuntimeError):
            model.recommend_for_user("user_0")

    def test_save_and_load(self):
        model = CollaborativeFilteringModel(n_factors=16)
        interactions = make_interactions()
        model.fit(interactions)
        recs_before = model.recommend_for_user("user_0", top_k=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)
            loaded = CollaborativeFilteringModel.load(tmpdir)

        assert loaded.is_fitted
        recs_after = loaded.recommend_for_user("user_0", top_k=5)
        assert [r[0] for r in recs_before] == [r[0] for r in recs_after]

    def test_empty_interactions(self):
        model = CollaborativeFilteringModel(n_factors=16)
        model.fit([])
        assert not model.is_fitted
