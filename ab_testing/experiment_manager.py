"""
A/B Testing Framework for comparing recommendation algorithms.
Deterministically assigns users to control/treatment groups using consistent hashing.
"""
import hashlib
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json
import logging

logger = logging.getLogger(__name__)

AVAILABLE_ALGORITHMS = [
    "collaborative",
    "content_based",
    "hybrid",
    "trending",
    "semantic",
]


class Experiment:
    def __init__(
        self,
        experiment_id: str,
        name: str,
        control_algorithm: str,
        treatment_algorithm: str,
        traffic_split: float = 0.5,
        is_active: bool = True,
    ):
        self.experiment_id = experiment_id
        self.name = name
        self.control_algorithm = control_algorithm
        self.treatment_algorithm = treatment_algorithm
        self.traffic_split = traffic_split
        self.is_active = is_active
        self.started_at = datetime.utcnow()
        self.metrics: Dict[str, Dict] = {
            "control": {"impressions": 0, "clicks": 0, "conversions": 0},
            "treatment": {"impressions": 0, "clicks": 0, "conversions": 0},
        }

    def assign_group(self, user_id: str) -> str:
        """
        Deterministically assign a user to control or treatment.
        Uses MD5 hash for consistent, stateless assignment.
        """
        hash_val = int(hashlib.md5(f"{self.experiment_id}:{user_id}".encode()).hexdigest(), 16)
        normalized = hash_val / (2 ** 128)
        return "treatment" if normalized < self.traffic_split else "control"

    def get_algorithm_for_user(self, user_id: str) -> Tuple[str, str]:
        """Returns (algorithm_name, group)"""
        group = self.assign_group(user_id)
        algo = self.treatment_algorithm if group == "treatment" else self.control_algorithm
        return algo, group

    def record_impression(self, user_id: str) -> None:
        group = self.assign_group(user_id)
        self.metrics[group]["impressions"] += 1

    def record_click(self, user_id: str) -> None:
        group = self.assign_group(user_id)
        self.metrics[group]["clicks"] += 1

    def record_conversion(self, user_id: str) -> None:
        group = self.assign_group(user_id)
        self.metrics[group]["conversions"] += 1

    def compute_ctr(self) -> Dict[str, float]:
        results = {}
        for group in ("control", "treatment"):
            impressions = self.metrics[group]["impressions"]
            clicks = self.metrics[group]["clicks"]
            results[group] = clicks / impressions if impressions > 0 else 0.0
        return results

    def compute_conversion_rate(self) -> Dict[str, float]:
        results = {}
        for group in ("control", "treatment"):
            impressions = self.metrics[group]["impressions"]
            conversions = self.metrics[group]["conversions"]
            results[group] = conversions / impressions if impressions > 0 else 0.0
        return results

    def get_summary(self) -> Dict:
        return {
            "experiment_id": self.experiment_id,
            "name": self.name,
            "control_algorithm": self.control_algorithm,
            "treatment_algorithm": self.treatment_algorithm,
            "traffic_split": self.traffic_split,
            "is_active": self.is_active,
            "started_at": self.started_at.isoformat(),
            "metrics": self.metrics,
            "ctr": self.compute_ctr(),
            "conversion_rate": self.compute_conversion_rate(),
        }


class ExperimentManager:
    """
    Manages multiple A/B experiments.
    Routes users to the appropriate algorithm.
    """

    def __init__(self):
        self.experiments: Dict[str, Experiment] = {}
        self._default_algorithm = "hybrid"

        self._add_default_experiment()

    def _add_default_experiment(self):
        exp = Experiment(
            experiment_id="default",
            name="CF vs Hybrid",
            control_algorithm="collaborative",
            treatment_algorithm="hybrid",
            traffic_split=0.5,
            is_active=True,
        )
        self.experiments["default"] = exp

    def create_experiment(
        self,
        experiment_id: str,
        name: str,
        control_algorithm: str,
        treatment_algorithm: str,
        traffic_split: float = 0.5,
    ) -> Experiment:
        exp = Experiment(
            experiment_id=experiment_id,
            name=name,
            control_algorithm=control_algorithm,
            treatment_algorithm=treatment_algorithm,
            traffic_split=traffic_split,
        )
        self.experiments[experiment_id] = exp
        logger.info(f"Experiment created: {experiment_id} ({control_algorithm} vs {treatment_algorithm})")
        return exp

    def assign_algorithm(self, user_id: str) -> str:
        """Get the algorithm to use for a user across active experiments."""
        for exp in self.experiments.values():
            if exp.is_active:
                algo, group = exp.get_algorithm_for_user(user_id)
                exp.record_impression(user_id)
                logger.debug(f"User {user_id} -> experiment={exp.experiment_id}, group={group}, algo={algo}")
                return algo
        return self._default_algorithm

    def record_click(self, user_id: str) -> None:
        for exp in self.experiments.values():
            if exp.is_active:
                exp.record_click(user_id)

    def record_conversion(self, user_id: str) -> None:
        for exp in self.experiments.values():
            if exp.is_active:
                exp.record_conversion(user_id)

    def get_all_summaries(self) -> List[Dict]:
        return [exp.get_summary() for exp in self.experiments.values()]

    def stop_experiment(self, experiment_id: str) -> None:
        if experiment_id in self.experiments:
            self.experiments[experiment_id].is_active = False
            logger.info(f"Experiment {experiment_id} stopped")
