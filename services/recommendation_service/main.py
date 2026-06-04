from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from uuid import UUID
from datetime import datetime, timedelta
from typing import List, Optional
import asyncio

from shared.models.database import get_db, init_db
from shared.models.orm_models import Interaction, Item, Rating, InteractionType
from shared.models.schemas import (
    RecommendationResponse, RecommendationItem,
    SimilarItemResponse, TrendingResponse,
)
from shared.utils.auth import get_current_user_id
from shared.utils.cache import cache
from shared.utils.metrics import (
    recommendation_requests_total,
    recommendation_latency_seconds,
    metrics_endpoint,
)
from shared.config import settings
from ml.models.collaborative_filtering import CollaborativeFilteringModel
from ml.models.content_based import ContentBasedModel
from ml.models.ranking_model import RankingModel
from ml.features.feature_engineering import FeatureStore, compute_user_features, compute_item_features, compute_interaction_weight
from vector_store.faiss_store import FAISSVectorStore
from ab_testing.experiment_manager import ExperimentManager
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Recommendation Service",
    description="Core recommendation engine - personalized, collaborative, content-based, trending",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cf_model: Optional[CollaborativeFilteringModel] = None
cb_model: Optional[ContentBasedModel] = None
ranking_model: Optional[RankingModel] = None
faiss_store: Optional[FAISSVectorStore] = None
feature_store: Optional[FeatureStore] = None
experiment_manager: Optional[ExperimentManager] = None


@app.on_event("startup")
async def startup():
    global cf_model, cb_model, ranking_model, faiss_store, feature_store, experiment_manager
    await init_db()
    await cache.connect()

    feature_store = FeatureStore(settings.REDIS_URL, db=settings.REDIS_FEATURE_DB)
    await feature_store.connect()

    try:
        cf_model = CollaborativeFilteringModel.load(settings.COLLABORATIVE_MODEL_PATH)
    except Exception:
        logger.warning("CF model not found, starting untrained")
        cf_model = CollaborativeFilteringModel()

    try:
        cb_model = ContentBasedModel.load(settings.CONTENT_MODEL_PATH)
    except Exception:
        logger.warning("Content model not found, starting untrained")
        cb_model = ContentBasedModel()

    try:
        ranking_model = RankingModel.load(settings.RANKING_MODEL_PATH)
    except Exception:
        logger.warning("Ranking model not found, using passthrough")
        ranking_model = RankingModel()

    try:
        faiss_store = FAISSVectorStore.load(settings.FAISS_INDEX_PATH)
    except Exception:
        logger.warning("FAISS index not found, semantic search disabled")
        faiss_store = FAISSVectorStore(dim=settings.EMBEDDING_DIM)

    experiment_manager = ExperimentManager()
    logger.info("Recommendation Service started")


@app.on_event("shutdown")
async def shutdown():
    await cache.disconnect()
    if feature_store:
        await feature_store.disconnect()


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "recommendation-service",
        "cf_model_ready": cf_model.is_fitted if cf_model else False,
        "cb_model_ready": cb_model.is_fitted if cb_model else False,
        "faiss_ready": faiss_store.is_built if faiss_store else False,
    }


@app.get("/metrics")
async def metrics():
    return metrics_endpoint()


# ─── FR-4.1 Personalized Recommendations ──────────────────────────────────────

@app.get("/recommendations/{user_id}", response_model=RecommendationResponse)
async def get_recommendations(
    user_id: UUID,
    top_k: int = Query(10, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    start_time = time.time()
    cache_key = f"recs:{user_id}:{top_k}"
    cached = await cache.get(cache_key)
    if cached:
        return cached

    algorithm = experiment_manager.assign_algorithm(str(user_id)) if experiment_manager else "hybrid"
    recommendation_requests_total.labels(user_id=str(user_id), algorithm=algorithm).inc()

    interactions = await _get_user_interactions(db, user_id)
    ratings = await _get_user_ratings(db, user_id)

    candidates = await _generate_candidates(
        user_id=str(user_id),
        interactions=interactions,
        ratings=ratings,
        top_k=settings.CANDIDATE_POOL_SIZE,
        algorithm=algorithm,
        db=db,
    )

    user_feats = compute_user_features(
        {"age": None, "location": None, "interests": [], "skills": []},
        [{"interaction_type": i.interaction_type.value, "timestamp": i.timestamp.isoformat()} for i in interactions],
        [{"rating": r.rating} for r in ratings],
    )
    user_feats_cached = await feature_store.get_user_features(str(user_id)) if feature_store else {}
    if user_feats_cached:
        user_feats.update(user_feats_cached)

    item_feats_map = {}
    if feature_store:
        item_feats_map = await feature_store.get_batch_item_features(
            [c[0] for c in candidates[:settings.CANDIDATE_POOL_SIZE]]
        )

    ranked = ranking_model.rank(candidates, user_feats, item_feats_map, top_k=top_k) if ranking_model else candidates[:top_k]
    diversified = _apply_diversity(ranked, item_feats_map, lambda_=settings.DIVERSITY_LAMBDA)

    items = await _fetch_items(db, [UUID(iid) for iid, _ in diversified])
    item_map = {str(i.id): i for i in items}

    rec_items = [
        RecommendationItem(
            item_id=UUID(iid),
            title=item_map[iid].title if iid in item_map else "Unknown",
            category=item_map[iid].category.value if iid in item_map else "unknown",
            score=round(score, 4),
            reason=f"Recommended via {algorithm}",
        )
        for iid, score in diversified
        if iid in item_map
    ]

    response = RecommendationResponse(
        user_id=user_id,
        recommendations=rec_items,
        algorithm=algorithm,
        generated_at=datetime.utcnow(),
    )

    await cache.set(cache_key, response.model_dump(), ttl=settings.CACHE_TTL_SECONDS)
    latency = time.time() - start_time
    recommendation_latency_seconds.labels(algorithm=algorithm).observe(latency)
    return response


# ─── FR-4.2 Similar User Recommendations ──────────────────────────────────────

@app.get("/recommendations/{user_id}/similar-users")
async def similar_users(
    user_id: UUID,
    top_k: int = Query(10, ge=1, le=50),
    current_user_id: str = Depends(get_current_user_id),
):
    if not cf_model or not cf_model.is_fitted:
        raise HTTPException(status_code=503, detail="CF model not trained yet")

    similar = cf_model.similar_users(str(user_id), top_k=top_k)
    return {
        "user_id": str(user_id),
        "similar_users": [{"user_id": uid, "similarity": round(sim, 4)} for uid, sim in similar],
    }


# ─── FR-4.3 Similar Item Recommendations ──────────────────────────────────────

@app.get("/similar-items/{item_id}", response_model=SimilarItemResponse)
async def similar_items(
    item_id: UUID,
    top_k: int = Query(10, ge=1, le=50),
    use_semantic: bool = True,
    db: AsyncSession = Depends(get_db),
):
    cache_key = f"similar:{item_id}:{top_k}:{use_semantic}"
    cached = await cache.get(cache_key)
    if cached:
        return cached

    if use_semantic and faiss_store and faiss_store.is_built:
        similar_raw = faiss_store.similar_to_item(str(item_id), top_k=top_k)
        algorithm = "semantic_faiss"
    elif cb_model and cb_model.is_fitted:
        similar_raw = cb_model.similar_items(str(item_id), top_k=top_k)
        algorithm = "content_based"
    elif cf_model and cf_model.is_fitted:
        similar_raw = cf_model.similar_items(str(item_id), top_k=top_k)
        algorithm = "collaborative"
    else:
        similar_raw = []
        algorithm = "none"

    items = await _fetch_items(db, [UUID(iid) for iid, _ in similar_raw])
    item_map = {str(i.id): i for i in items}

    rec_items = [
        RecommendationItem(
            item_id=UUID(iid),
            title=item_map[iid].title if iid in item_map else "Unknown",
            category=item_map[iid].category.value if iid in item_map else "unknown",
            score=round(score, 4),
            reason=f"Similar via {algorithm}",
        )
        for iid, score in similar_raw
        if iid in item_map
    ]

    response = SimilarItemResponse(
        item_id=item_id,
        similar_items=rec_items,
        algorithm=algorithm,
    )
    await cache.set(cache_key, response.model_dump(), ttl=300)
    return response


# ─── FR-4.4 Trending Recommendations ──────────────────────────────────────────

@app.get("/recommendations/trending", response_model=TrendingResponse)
async def trending_items(
    top_k: int = Query(20, ge=1, le=100),
    window_hours: int = Query(24, ge=1, le=168),
    db: AsyncSession = Depends(get_db),
):
    cache_key = f"trending:{top_k}:{window_hours}"
    cached = await cache.get(cache_key)
    if cached:
        return cached

    since = datetime.utcnow() - timedelta(hours=window_hours)
    result = await db.execute(
        select(Interaction.item_id, func.count(Interaction.id).label("cnt"))
        .where(Interaction.timestamp >= since)
        .group_by(Interaction.item_id)
        .order_by(func.count(Interaction.id).desc())
        .limit(top_k * 2)
    )
    rows = result.fetchall()

    items = await _fetch_items(db, [row.item_id for row in rows])
    item_map = {i.id: i for i in items}

    max_cnt = max((r.cnt for r in rows), default=1)
    rec_items = [
        RecommendationItem(
            item_id=row.item_id,
            title=item_map[row.item_id].title if row.item_id in item_map else "Unknown",
            category=item_map[row.item_id].category.value if row.item_id in item_map else "unknown",
            score=round(row.cnt / max_cnt, 4),
            reason="Trending now",
        )
        for row in rows
        if row.item_id in item_map
    ][:top_k]

    response = TrendingResponse(
        trending_items=rec_items,
        window_hours=window_hours,
        generated_at=datetime.utcnow(),
    )
    await cache.set(cache_key, response.model_dump(), ttl=300)
    return response


# ─── FR-4.5 Recently Popular ───────────────────────────────────────────────────

@app.get("/recommendations/recently-popular", response_model=TrendingResponse)
async def recently_popular(
    top_k: int = Query(20, ge=1, le=100),
    window_hours: int = Query(48, ge=1, le=336),
    db: AsyncSession = Depends(get_db),
):
    return await trending_items(top_k=top_k, window_hours=window_hours, db=db)


# ─── Helpers ───────────────────────────────────────────────────────────────────

async def _get_user_interactions(db: AsyncSession, user_id: UUID) -> list:
    result = await db.execute(
        select(Interaction)
        .where(Interaction.user_id == user_id)
        .where(Interaction.timestamp >= datetime.utcnow() - timedelta(days=90))
        .order_by(Interaction.timestamp.desc())
        .limit(500)
    )
    return result.scalars().all()


async def _get_user_ratings(db: AsyncSession, user_id: UUID) -> list:
    result = await db.execute(
        select(Rating).where(Rating.user_id == user_id)
    )
    return result.scalars().all()


async def _generate_candidates(
    user_id: str,
    interactions: list,
    ratings: list,
    top_k: int,
    algorithm: str,
    db: AsyncSession,
) -> List[tuple]:
    candidates = {}

    if cf_model and cf_model.is_fitted:
        cf_results = cf_model.recommend_for_user(user_id, top_k=top_k)
        for iid, score in cf_results:
            candidates[iid] = candidates.get(iid, 0) + score * 0.5

    liked_ids = [str(i.item_id) for i in interactions]
    weights_list = [
        compute_interaction_weight(i.interaction_type.value, i.completion_percentage)
        for i in interactions
    ]
    if cb_model and cb_model.is_fitted and liked_ids:
        cb_model.build_user_profile(user_id, liked_ids, weights_list)
        seen_ids = liked_ids
        cb_results = cb_model.recommend_for_user(user_id, top_k=top_k, exclude_ids=seen_ids)
        for iid, score in cb_results:
            candidates[iid] = candidates.get(iid, 0) + score * 0.5

    if not candidates:
        result = await db.execute(
            select(Item.id)
            .where(Item.is_active == True)
            .order_by(Item.view_count.desc())
            .limit(top_k)
        )
        for row in result.fetchall():
            candidates[str(row[0])] = 0.1

    return sorted(candidates.items(), key=lambda x: -x[1])


async def _fetch_items(db: AsyncSession, item_ids: List[UUID]) -> list:
    if not item_ids:
        return []
    result = await db.execute(select(Item).where(Item.id.in_(item_ids)))
    return result.scalars().all()


def _apply_diversity(
    ranked: List[tuple],
    item_feats_map: dict,
    lambda_: float = 0.3,
    max_per_category: int = 5,
) -> List[tuple]:
    """
    MMR-style diversity re-ranking.
    Limits how many items from the same category appear in the top results.
    """
    category_count = {}
    diversified = []

    for item_id, score in ranked:
        feats = item_feats_map.get(item_id, {})
        cat = feats.get("category", "unknown")
        if category_count.get(cat, 0) < max_per_category:
            diversified.append((item_id, score))
            category_count[cat] = category_count.get(cat, 0) + 1

    return diversified
