"""
Recommendation evaluation metrics: Precision@K, Recall@K, NDCG@K, MAP.
"""
import numpy as np
from typing import List, Dict, Tuple
import logging

logger = logging.getLogger(__name__)


def precision_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """Precision@K = |recommended[:k] ∩ relevant| / k"""
    if k == 0:
        return 0.0
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    hits = sum(1 for item in recommended_k if item in relevant_set)
    return hits / k


def recall_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """Recall@K = |recommended[:k] ∩ relevant| / |relevant|"""
    if not relevant:
        return 0.0
    recommended_k = recommended[:k]
    relevant_set = set(relevant)
    hits = sum(1 for item in recommended_k if item in relevant_set)
    return hits / len(relevant_set)


def dcg_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """Discounted Cumulative Gain @ K"""
    relevant_set = set(relevant)
    dcg = 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant_set:
            dcg += 1.0 / np.log2(i + 2)
    return dcg


def ndcg_at_k(recommended: List[str], relevant: List[str], k: int) -> float:
    """Normalized DCG @ K"""
    ideal = sorted([1 if r in set(relevant) else 0 for r in recommended[:k]], reverse=True)
    idcg = sum(v / np.log2(i + 2) for i, v in enumerate(ideal))
    if idcg == 0:
        return 0.0
    return dcg_at_k(recommended, relevant, k) / idcg


def average_precision(recommended: List[str], relevant: List[str]) -> float:
    """Average Precision for a single user."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    hits, precision_sum = 0, 0.0
    for i, item in enumerate(recommended):
        if item in relevant_set:
            hits += 1
            precision_sum += hits / (i + 1)
    return precision_sum / len(relevant_set)


def mean_average_precision(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, List[str]],
) -> float:
    """MAP across all users."""
    aps = [
        average_precision(recommendations.get(uid, []), ground_truth.get(uid, []))
        for uid in ground_truth
    ]
    return float(np.mean(aps)) if aps else 0.0


def evaluate_model(
    recommendations: Dict[str, List[str]],
    ground_truth: Dict[str, List[str]],
    k_values: List[int] = [5, 10, 20],
) -> Dict:
    """
    Full evaluation suite.

    recommendations: {user_id: [item_id, ...]} predicted top items
    ground_truth: {user_id: [item_id, ...]} actually interacted items
    """
    results = {
        "precision_at_k": {},
        "recall_at_k": {},
        "ndcg_at_k": {},
        "map": 0.0,
        "num_users": len(ground_truth),
    }

    for k in k_values:
        precisions, recalls, ndcgs = [], [], []
        for uid, relevant in ground_truth.items():
            recs = recommendations.get(uid, [])
            precisions.append(precision_at_k(recs, relevant, k))
            recalls.append(recall_at_k(recs, relevant, k))
            ndcgs.append(ndcg_at_k(recs, relevant, k))

        results["precision_at_k"][f"P@{k}"] = float(np.mean(precisions))
        results["recall_at_k"][f"R@{k}"] = float(np.mean(recalls))
        results["ndcg_at_k"][f"NDCG@{k}"] = float(np.mean(ndcgs))

    results["map"] = mean_average_precision(recommendations, ground_truth)

    logger.info(f"Evaluation results: {results}")
    return results


def compute_coverage(
    recommendations: Dict[str, List[str]],
    all_item_ids: List[str],
) -> float:
    """Catalog coverage = fraction of items ever recommended."""
    recommended_set = set(item for recs in recommendations.values() for item in recs)
    return len(recommended_set) / len(all_item_ids) if all_item_ids else 0.0


def compute_diversity(recommendations: Dict[str, List[str]], category_map: Dict[str, str]) -> float:
    """
    Intra-list diversity: average fraction of distinct categories per user's recommendations.
    """
    diversities = []
    for recs in recommendations.values():
        cats = [category_map.get(i, "unknown") for i in recs]
        if cats:
            diversities.append(len(set(cats)) / len(cats))
    return float(np.mean(diversities)) if diversities else 0.0
