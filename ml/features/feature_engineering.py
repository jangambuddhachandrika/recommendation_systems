"""
Feature engineering for the recommendation engine.
Computes user features, item features, and cross features.
Persists features to Redis Feature Store.
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
import redis.asyncio as aioredis
import json
import logging

logger = logging.getLogger(__name__)

INTERACTION_WEIGHTS = {
    "view": 1.0,
    "click": 2.0,
    "like": 3.0,
    "share": 3.0,
    "watch": 2.5,
    "purchase": 5.0,
    "dislike": -1.0,
    "skip": -0.5,
}


class FeatureStore:
    """
    Redis-backed feature store.
    Stores and retrieves user and item feature vectors.
    """

    def __init__(self, redis_url: str, db: int = 0):
        self.redis_url = redis_url
        self.db = db
        self._client: Optional[aioredis.Redis] = None

    async def connect(self):
        self._client = aioredis.from_url(
            self.redis_url, db=self.db, encoding="utf-8", decode_responses=True
        )

    async def disconnect(self):
        if self._client:
            await self._client.close()

    async def store_user_features(self, user_id: str, features: Dict) -> None:
        key = f"user_features:{user_id}"
        await self._client.set(key, json.dumps(features, default=str), ex=86400)

    async def get_user_features(self, user_id: str) -> Optional[Dict]:
        key = f"user_features:{user_id}"
        raw = await self._client.get(key)
        return json.loads(raw) if raw else None

    async def store_item_features(self, item_id: str, features: Dict) -> None:
        key = f"item_features:{item_id}"
        await self._client.set(key, json.dumps(features, default=str), ex=86400)

    async def get_item_features(self, item_id: str) -> Optional[Dict]:
        key = f"item_features:{item_id}"
        raw = await self._client.get(key)
        return json.loads(raw) if raw else None

    async def get_batch_item_features(self, item_ids: List[str]) -> Dict[str, Dict]:
        pipeline = self._client.pipeline()
        for item_id in item_ids:
            pipeline.get(f"item_features:{item_id}")
        results = await pipeline.execute()
        return {
            item_id: json.loads(raw) if raw else {}
            for item_id, raw in zip(item_ids, results)
        }


def compute_user_features(
    user: Dict,
    interactions: List[Dict],
    ratings: List[Dict],
) -> Dict:
    """
    Compute user feature vector from profile + interactions.
    """
    num_interactions = len(interactions)
    interaction_by_type = {}
    for inter in interactions:
        t = inter.get("interaction_type", "view")
        interaction_by_type[t] = interaction_by_type.get(t, 0) + 1

    implicit_score = sum(
        INTERACTION_WEIGHTS.get(inter.get("interaction_type", "view"), 1.0)
        for inter in interactions
    )

    avg_rating = np.mean([r["rating"] for r in ratings]) if ratings else 3.0

    categories = [inter.get("category", "unknown") for inter in interactions]
    category_counts = {}
    for c in categories:
        category_counts[c] = category_counts.get(c, 0) + 1
    top_category = max(category_counts, key=category_counts.get) if category_counts else "unknown"

    timestamps = [datetime.fromisoformat(i["timestamp"]) for i in interactions if "timestamp" in i]
    recency_score = 0.0
    if timestamps:
        hours_ago = (datetime.utcnow() - max(timestamps)).total_seconds() / 3600
        recency_score = max(0, 1 - hours_ago / 168)

    return {
        "age": user.get("age", 30),
        "location": user.get("location", "unknown"),
        "interests": user.get("interests", []),
        "num_interactions": num_interactions,
        "implicit_score": implicit_score,
        "avg_rating_given": float(avg_rating),
        "top_category": top_category,
        "category_distribution": category_counts,
        "recency_score": recency_score,
        "interaction_counts": interaction_by_type,
    }


def compute_item_features(
    item: Dict,
    interactions: List[Dict],
    ratings: List[Dict],
) -> Dict:
    """
    Compute item feature vector from metadata + interaction statistics.
    """
    view_count = item.get("view_count", 0)
    like_count = item.get("like_count", 0)
    purchase_count = item.get("purchase_count", 0)

    avg_rating = np.mean([r["rating"] for r in ratings]) if ratings else 0.0
    rating_count = len(ratings)

    watch_interactions = [i for i in interactions if i.get("interaction_type") == "watch"]
    avg_completion = np.mean([i.get("completion_percentage", 0) for i in watch_interactions]) if watch_interactions else 0.0

    popularity_score = (
        view_count * 1.0
        + like_count * 3.0
        + purchase_count * 5.0
        + avg_rating * rating_count * 2.0
    )

    created_at_str = item.get("created_at", datetime.utcnow().isoformat())
    if isinstance(created_at_str, str):
        created_at = datetime.fromisoformat(created_at_str.replace("Z", "+00:00").split("+")[0])
    else:
        created_at = datetime.utcnow()
    days_old = (datetime.utcnow() - created_at).days
    recency_score = max(0, 1 - days_old / 365)

    return {
        "title": item.get("title", ""),
        "category": item.get("category", "unknown"),
        "tags": item.get("tags", []),
        "view_count": view_count,
        "like_count": like_count,
        "purchase_count": purchase_count,
        "avg_rating": float(avg_rating),
        "rating_count": rating_count,
        "avg_completion_pct": float(avg_completion),
        "popularity_score": popularity_score,
        "recency_score": recency_score,
        "days_old": days_old,
    }


def compute_interaction_weight(interaction_type: str, completion_pct: Optional[float] = None) -> float:
    """Convert an interaction event to a scalar implicit feedback weight."""
    base = INTERACTION_WEIGHTS.get(interaction_type, 1.0)
    if interaction_type == "watch" and completion_pct is not None:
        return base * (completion_pct / 100.0)
    return base
