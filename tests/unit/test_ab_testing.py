"""Unit tests for A/B Testing framework."""
import pytest
from ab_testing.experiment_manager import Experiment, ExperimentManager


class TestExperiment:
    def test_assign_group_deterministic(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=0.5)
        g1 = exp.assign_group("user_abc")
        g2 = exp.assign_group("user_abc")
        assert g1 == g2

    def test_assign_group_returns_valid_group(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=0.5)
        for uid in [f"user_{i}" for i in range(50)]:
            assert exp.assign_group(uid) in ("control", "treatment")

    def test_traffic_split_zero_all_control(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=0.0)
        for uid in [f"user_{i}" for i in range(20)]:
            assert exp.assign_group(uid) == "control"

    def test_traffic_split_one_all_treatment(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=1.0)
        for uid in [f"user_{i}" for i in range(20)]:
            assert exp.assign_group(uid) == "treatment"

    def test_approximate_split(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=0.5)
        users = [f"user_{i}" for i in range(1000)]
        treatment_count = sum(1 for u in users if exp.assign_group(u) == "treatment")
        assert 400 < treatment_count < 600

    def test_get_algorithm_for_user(self):
        exp = Experiment("exp1", "Test", "collaborative", "hybrid", traffic_split=0.5)
        algo, group = exp.get_algorithm_for_user("user_1")
        assert algo in ("collaborative", "hybrid")
        assert group in ("control", "treatment")

    def test_metrics_tracking(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=1.0)
        exp.record_impression("user_1")
        exp.record_impression("user_2")
        exp.record_click("user_1")
        assert exp.metrics["treatment"]["impressions"] == 2
        assert exp.metrics["treatment"]["clicks"] == 1

    def test_ctr_calculation(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid", traffic_split=1.0)
        exp.metrics["treatment"]["impressions"] = 100
        exp.metrics["treatment"]["clicks"] = 10
        ctr = exp.compute_ctr()
        assert ctr["treatment"] == pytest.approx(0.1)

    def test_ctr_zero_impressions(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid")
        ctr = exp.compute_ctr()
        assert ctr["control"] == 0.0
        assert ctr["treatment"] == 0.0

    def test_get_summary_keys(self):
        exp = Experiment("exp1", "Test", "cf", "hybrid")
        summary = exp.get_summary()
        assert "experiment_id" in summary
        assert "ctr" in summary
        assert "conversion_rate" in summary
        assert "metrics" in summary


class TestExperimentManager:
    def test_default_experiment_created(self):
        mgr = ExperimentManager()
        assert "default" in mgr.experiments

    def test_create_experiment(self):
        mgr = ExperimentManager()
        exp = mgr.create_experiment("exp_new", "New Exp", "cf", "content", 0.3)
        assert "exp_new" in mgr.experiments
        assert exp.traffic_split == 0.3

    def test_assign_algorithm_returns_valid(self):
        mgr = ExperimentManager()
        algo = mgr.assign_algorithm("user_xyz")
        assert algo in ("collaborative", "content_based", "hybrid", "trending", "semantic", "cf", "content")

    def test_assign_algorithm_deterministic(self):
        mgr = ExperimentManager()
        a1 = mgr.assign_algorithm("user_abc")
        a2 = mgr.assign_algorithm("user_abc")
        assert a1 == a2

    def test_stop_experiment(self):
        mgr = ExperimentManager()
        mgr.stop_experiment("default")
        assert not mgr.experiments["default"].is_active

    def test_get_all_summaries(self):
        mgr = ExperimentManager()
        summaries = mgr.get_all_summaries()
        assert isinstance(summaries, list)
        assert len(summaries) >= 1

    def test_record_click_updates_metrics(self):
        mgr = ExperimentManager()
        mgr.assign_algorithm("user_1")
        mgr.record_click("user_1")
        total_clicks = sum(
            exp.metrics[g]["clicks"]
            for exp in mgr.experiments.values()
            for g in ("control", "treatment")
        )
        assert total_clicks >= 1
