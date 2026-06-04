"""Unit tests for recommendation evaluation metrics."""
import pytest
from ml.evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    average_precision,
    mean_average_precision,
    evaluate_model,
    compute_coverage,
    compute_diversity,
)


class TestPrecisionAtK:
    def test_perfect_precision(self):
        recommended = ["a", "b", "c"]
        relevant = ["a", "b", "c"]
        assert precision_at_k(recommended, relevant, k=3) == 1.0

    def test_zero_precision(self):
        recommended = ["x", "y", "z"]
        relevant = ["a", "b", "c"]
        assert precision_at_k(recommended, relevant, k=3) == 0.0

    def test_partial_precision(self):
        recommended = ["a", "x", "b"]
        relevant = ["a", "b", "c"]
        assert precision_at_k(recommended, relevant, k=3) == pytest.approx(2 / 3)

    def test_k_larger_than_recommended(self):
        recommended = ["a", "b"]
        relevant = ["a", "b", "c"]
        assert precision_at_k(recommended, relevant, k=5) == pytest.approx(2 / 5)

    def test_k_zero(self):
        assert precision_at_k(["a"], ["a"], k=0) == 0.0


class TestRecallAtK:
    def test_perfect_recall(self):
        recommended = ["a", "b", "c"]
        relevant = ["a", "b", "c"]
        assert recall_at_k(recommended, relevant, k=3) == 1.0

    def test_partial_recall(self):
        recommended = ["a", "x", "y"]
        relevant = ["a", "b", "c"]
        assert recall_at_k(recommended, relevant, k=3) == pytest.approx(1 / 3)

    def test_empty_relevant(self):
        assert recall_at_k(["a", "b"], [], k=3) == 0.0

    def test_only_top_k_considered(self):
        recommended = ["x", "y", "a"]
        relevant = ["a", "b", "c"]
        assert recall_at_k(recommended, relevant, k=2) == 0.0
        assert recall_at_k(recommended, relevant, k=3) == pytest.approx(1 / 3)


class TestNDCGAtK:
    def test_perfect_ndcg(self):
        recommended = ["a", "b", "c"]
        relevant = ["a", "b", "c"]
        assert ndcg_at_k(recommended, relevant, k=3) == pytest.approx(1.0)

    def test_zero_ndcg(self):
        recommended = ["x", "y", "z"]
        relevant = ["a", "b", "c"]
        assert ndcg_at_k(recommended, relevant, k=3) == 0.0

    def test_position_matters(self):
        rec_good = ["a", "b", "x"]
        rec_bad = ["x", "a", "b"]
        relevant = ["a", "b"]
        assert ndcg_at_k(rec_good, relevant, k=3) > ndcg_at_k(rec_bad, relevant, k=3)


class TestAveragePrecision:
    def test_perfect_ap(self):
        recommended = ["a", "b", "c"]
        relevant = ["a", "b", "c"]
        assert average_precision(recommended, relevant) == pytest.approx(1.0)

    def test_empty_relevant(self):
        assert average_precision(["a", "b"], []) == 0.0

    def test_ap_ordering(self):
        rec_good = ["a", "b", "x", "x"]
        rec_bad = ["x", "x", "a", "b"]
        relevant = ["a", "b"]
        assert average_precision(rec_good, relevant) > average_precision(rec_bad, relevant)


class TestMAP:
    def test_perfect_map(self):
        recs = {"u1": ["a", "b"], "u2": ["c", "d"]}
        gt = {"u1": ["a", "b"], "u2": ["c", "d"]}
        assert mean_average_precision(recs, gt) == pytest.approx(1.0)

    def test_zero_map(self):
        recs = {"u1": ["x", "y"], "u2": ["p", "q"]}
        gt = {"u1": ["a", "b"], "u2": ["c", "d"]}
        assert mean_average_precision(recs, gt) == 0.0


class TestEvaluateModel:
    def test_full_evaluation(self):
        recommendations = {
            "u1": ["a", "b", "c", "d", "e"],
            "u2": ["f", "g", "h", "i", "j"],
        }
        ground_truth = {
            "u1": ["a", "c"],
            "u2": ["f", "i"],
        }
        results = evaluate_model(recommendations, ground_truth, k_values=[5])
        assert "precision_at_k" in results
        assert "recall_at_k" in results
        assert "ndcg_at_k" in results
        assert "map" in results
        assert results["precision_at_k"]["P@5"] > 0

    def test_missing_user_in_recs(self):
        recommendations = {"u1": ["a", "b"]}
        ground_truth = {"u1": ["a"], "u2": ["c"]}
        results = evaluate_model(recommendations, ground_truth, k_values=[2])
        assert results["map"] >= 0.0


class TestCoverageAndDiversity:
    def test_coverage(self):
        recs = {"u1": ["a", "b"], "u2": ["c", "d"]}
        all_items = ["a", "b", "c", "d", "e", "f"]
        assert compute_coverage(recs, all_items) == pytest.approx(4 / 6)

    def test_full_coverage(self):
        recs = {"u1": ["a", "b", "c"]}
        all_items = ["a", "b", "c"]
        assert compute_coverage(recs, all_items) == 1.0

    def test_diversity_all_same_category(self):
        recs = {"u1": ["a", "b", "c"]}
        cat_map = {"a": "sci-fi", "b": "sci-fi", "c": "sci-fi"}
        div = compute_diversity(recs, cat_map)
        assert div == pytest.approx(1 / 3)

    def test_diversity_all_different_categories(self):
        recs = {"u1": ["a", "b", "c"]}
        cat_map = {"a": "sci-fi", "b": "drama", "c": "thriller"}
        div = compute_diversity(recs, cat_map)
        assert div == pytest.approx(1.0)
