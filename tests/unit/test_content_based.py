"""Unit tests for the Content-Based Filtering model."""
import pytest
import tempfile
from ml.models.content_based import ContentBasedModel


SAMPLE_ITEMS = [
    {
        "item_id": "item_1",
        "title": "Interstellar",
        "description": "A journey through space and time",
        "tags": ["sci-fi", "space", "nolan"],
        "category": "movie",
        "metadata": {"director": "Nolan", "year": 2014},
    },
    {
        "item_id": "item_2",
        "title": "Arrival",
        "description": "Linguist deciphers alien language",
        "tags": ["sci-fi", "aliens", "linguistics"],
        "category": "movie",
        "metadata": {"director": "Villeneuve", "year": 2016},
    },
    {
        "item_id": "item_3",
        "title": "The Dark Knight",
        "description": "Batman faces the Joker in Gotham",
        "tags": ["action", "superhero", "batman"],
        "category": "movie",
        "metadata": {"director": "Nolan", "year": 2008},
    },
    {
        "item_id": "item_4",
        "title": "Gravity",
        "description": "Astronaut stranded in space after disaster",
        "tags": ["sci-fi", "space", "survival"],
        "category": "movie",
        "metadata": {"director": "Cuaron", "year": 2013},
    },
    {
        "item_id": "item_5",
        "title": "Parasite",
        "description": "Korean family infiltrates wealthy household",
        "tags": ["drama", "thriller", "korean"],
        "category": "movie",
        "metadata": {"director": "Bong", "year": 2019},
    },
]


class TestContentBasedModel:
    def test_fit_sets_is_fitted(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        assert model.is_fitted

    def test_fit_indexes_all_items(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        assert len(model.item_ids) == len(SAMPLE_ITEMS)
        assert all(item["item_id"] in model.item_index for item in SAMPLE_ITEMS)

    def test_similar_items_excludes_self(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        similar = model.similar_items("item_1", top_k=4)
        assert all(iid != "item_1" for iid, _ in similar)

    def test_similar_items_sci_fi_cluster(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        similar = model.similar_items("item_1", top_k=3)
        similar_ids = [iid for iid, _ in similar]
        # item_4 (Gravity) and item_2 (Arrival) share sci-fi/space tags
        assert "item_4" in similar_ids or "item_2" in similar_ids

    def test_similar_items_unknown_returns_empty(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        assert model.similar_items("nonexistent", top_k=5) == []

    def test_keyword_search_basic(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        results = model.keyword_search("space astronaut", top_k=3)
        result_ids = [iid for iid, _ in results]
        assert "item_1" in result_ids or "item_4" in result_ids

    def test_keyword_search_returns_scores(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        results = model.keyword_search("sci-fi", top_k=5)
        assert all(score >= 0 for _, score in results)

    def test_build_user_profile(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        profile = model.build_user_profile("user_1", ["item_1", "item_4"])
        assert profile.shape[0] == model.item_matrix.shape[1]

    def test_recommend_for_user(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        model.build_user_profile("user_1", ["item_1", "item_4"])
        recs = model.recommend_for_user("user_1", top_k=3, exclude_ids=["item_1", "item_4"])
        assert len(recs) <= 3
        rec_ids = [iid for iid, _ in recs]
        assert "item_1" not in rec_ids
        assert "item_4" not in rec_ids

    def test_recommend_scores_sorted(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        model.build_user_profile("user_1", ["item_1"])
        recs = model.recommend_for_user("user_1", top_k=5)
        scores = [s for _, s in recs]
        assert scores == sorted(scores, reverse=True)

    def test_not_fitted_raises(self):
        model = ContentBasedModel()
        with pytest.raises(RuntimeError):
            model.similar_items("item_1")

    def test_save_and_load(self):
        model = ContentBasedModel()
        model.fit(SAMPLE_ITEMS)
        sim_before = model.similar_items("item_1", top_k=3)

        with tempfile.TemporaryDirectory() as tmpdir:
            model.save(tmpdir)
            loaded = ContentBasedModel.load(tmpdir)

        assert loaded.is_fitted
        sim_after = loaded.similar_items("item_1", top_k=3)
        assert [i[0] for i in sim_before] == [i[0] for i in sim_after]

    def test_empty_items(self):
        model = ContentBasedModel()
        model.fit([])
        assert not model.is_fitted
