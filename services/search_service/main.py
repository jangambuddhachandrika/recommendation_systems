"""
Search Service - FR-5: Keyword and Semantic Search
"""
from fastapi import FastAPI, Depends, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, or_
from typing import Optional
import numpy as np

from shared.models.database import get_db, init_db
from shared.models.orm_models import Item
from shared.models.schemas import SearchResponse, SearchResult
from shared.utils.cache import cache
from shared.utils.metrics import search_requests_total, metrics_endpoint
from shared.config import settings
from ml.models.content_based import ContentBasedModel
from vector_store.faiss_store import FAISSVectorStore
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Search Service",
    description="Keyword and semantic search for items",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

cb_model: Optional[ContentBasedModel] = None
faiss_store: Optional[FAISSVectorStore] = None


@app.on_event("startup")
async def startup():
    global cb_model, faiss_store
    await init_db()
    await cache.connect()

    try:
        cb_model = ContentBasedModel.load(settings.CONTENT_MODEL_PATH)
    except Exception:
        logger.warning("Content model not loaded for search")
        cb_model = ContentBasedModel()

    try:
        faiss_store = FAISSVectorStore.load(settings.FAISS_INDEX_PATH)
    except Exception:
        logger.warning("FAISS index not loaded for search")
        faiss_store = FAISSVectorStore(dim=settings.EMBEDDING_DIM)

    logger.info("Search Service started")


@app.on_event("shutdown")
async def shutdown():
    await cache.disconnect()


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "search-service"}


@app.get("/metrics")
async def metrics():
    return metrics_endpoint()


# ─── FR-5.1 Keyword Search ─────────────────────────────────────────────────────

@app.get("/search", response_model=SearchResponse)
async def search(
    q: str = Query(..., min_length=1, max_length=500),
    search_type: str = Query("hybrid", enum=["keyword", "semantic", "hybrid"]),
    top_k: int = Query(20, ge=1, le=100),
    category: Optional[str] = None,
    db: AsyncSession = Depends(get_db),
):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    cache_key = f"search:{q}:{search_type}:{top_k}:{category}"
    cached = await cache.get(cache_key)
    if cached:
        return cached

    search_requests_total.labels(search_type=search_type).inc()
    results_map = {}

    if search_type in ("keyword", "hybrid"):
        kw_results = await _keyword_search(q, top_k * 2, db, category)
        for item_id, item, score in kw_results:
            results_map[item_id] = (item, score * 0.5 if search_type == "hybrid" else score)

    if search_type in ("semantic", "hybrid") and cb_model and cb_model.is_fitted:
        sem_results = cb_model.keyword_search(q, top_k=top_k * 2)
        db_items = await _fetch_items_by_ids(db, [iid for iid, _ in sem_results])
        item_db_map = {str(i.id): i for i in db_items}
        for item_id, score in sem_results:
            if item_id in item_db_map:
                existing_score = results_map.get(item_id, (None, 0))[1]
                results_map[item_id] = (item_db_map[item_id], existing_score + score * 0.5)

    sorted_results = sorted(results_map.items(), key=lambda x: -x[1][1])[:top_k]

    response = SearchResponse(
        query=q,
        results=[
            SearchResult(
                item_id=item.id,
                title=item.title,
                category=item.category.value,
                score=round(score, 4),
                description=item.description,
                tags=item.tags or [],
            )
            for _, (item, score) in sorted_results
        ],
        total=len(sorted_results),
        search_type=search_type,
    )

    await cache.set(cache_key, response.model_dump(), ttl=120)
    return response


async def _keyword_search(query: str, top_k: int, db: AsyncSession, category: Optional[str] = None):
    terms = query.lower().split()

    q = select(Item).where(Item.is_active == True)

    if category:
        q = q.where(Item.category == category)

    text_conditions = []
    for term in terms:
        text_conditions.append(Item.title.ilike(f"%{term}%"))
        text_conditions.append(Item.description.ilike(f"%{term}%"))
        text_conditions.append(Item.tags.any(term))

    if text_conditions:
        q = q.where(or_(*text_conditions))

    q = q.limit(top_k)
    result = await db.execute(q)
    items = result.scalars().all()

    scored = []
    for item in items:
        score = 0.0
        text = f"{item.title} {item.description or ''} {' '.join(item.tags or [])}".lower()
        for term in terms:
            if term in item.title.lower():
                score += 2.0
            if item.description and term in item.description.lower():
                score += 1.0
            if item.tags and any(term in t.lower() for t in item.tags):
                score += 1.5
        scored.append((str(item.id), item, score))

    return sorted(scored, key=lambda x: -x[2])


async def _fetch_items_by_ids(db: AsyncSession, item_ids: list):
    if not item_ids:
        return []
    result = await db.execute(select(Item).where(Item.id.in_(item_ids)))
    return result.scalars().all()
