from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func
from uuid import UUID
from datetime import datetime, timedelta
from typing import List, Optional

from shared.models.database import get_db, init_db
from shared.models.orm_models import Interaction, Item, InteractionType
from shared.models.schemas import InteractionCreate, InteractionResponse, RatingCreate, RatingResponse
from shared.models.orm_models import Rating
from shared.utils.auth import get_current_user_id
from shared.utils.metrics import interaction_events_total, metrics_endpoint
from streaming.kafka.producer import KafkaEventProducer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Interaction Service",
    description="Tracks all user interactions - views, clicks, likes, purchases, watches",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

kafka_producer = KafkaEventProducer()


@app.on_event("startup")
async def startup():
    await init_db()
    await kafka_producer.start()
    logger.info("Interaction Service started")


@app.on_event("shutdown")
async def shutdown():
    await kafka_producer.stop()


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "interaction-service"}


@app.get("/metrics")
async def metrics():
    return metrics_endpoint()


# ─── Record Interaction ────────────────────────────────────────────────────────

@app.post("/interactions", response_model=InteractionResponse, status_code=201)
async def record_interaction(
    payload: InteractionCreate,
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    item_result = await db.execute(select(Item).where(Item.id == payload.item_id))
    if not item_result.scalar_one_or_none():
        raise HTTPException(status_code=404, detail="Item not found")

    interaction = Interaction(
        user_id=UUID(current_user_id),
        item_id=payload.item_id,
        interaction_type=payload.interaction_type,
        watch_duration_seconds=payload.watch_duration_seconds,
        completion_percentage=payload.completion_percentage,
        session_id=payload.session_id,
        context=payload.context,
    )
    db.add(interaction)

    item_result = await db.execute(select(Item).where(Item.id == payload.item_id))
    item = item_result.scalar_one_or_none()
    if item:
        if payload.interaction_type == InteractionType.VIEW:
            item.view_count = (item.view_count or 0) + 1
        elif payload.interaction_type == InteractionType.LIKE:
            item.like_count = (item.like_count or 0) + 1
        elif payload.interaction_type == InteractionType.PURCHASE:
            item.purchase_count = (item.purchase_count or 0) + 1

    await db.commit()
    await db.refresh(interaction)

    interaction_events_total.labels(interaction_type=payload.interaction_type.value).inc()

    event = {
        "user_id": current_user_id,
        "item_id": str(payload.item_id),
        "interaction_type": payload.interaction_type.value,
        "timestamp": datetime.utcnow().isoformat(),
        "context": payload.context,
    }
    await kafka_producer.send_event(event)

    logger.info(f"Interaction recorded: user={current_user_id} item={payload.item_id} type={payload.interaction_type}")
    return interaction


# ─── Get User Interactions ─────────────────────────────────────────────────────

@app.get("/interactions/user/{user_id}", response_model=List[InteractionResponse])
async def get_user_interactions(
    user_id: UUID,
    interaction_type: Optional[InteractionType] = None,
    days: int = Query(30, ge=1, le=365),
    limit: int = Query(100, le=500),
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    since = datetime.utcnow() - timedelta(days=days)
    query = select(Interaction).where(
        Interaction.user_id == user_id,
        Interaction.timestamp >= since,
    )
    if interaction_type:
        query = query.where(Interaction.interaction_type == interaction_type)
    query = query.order_by(Interaction.timestamp.desc()).limit(limit)
    result = await db.execute(query)
    return result.scalars().all()


@app.get("/interactions/item/{item_id}/stats")
async def get_item_stats(item_id: UUID, db: AsyncSession = Depends(get_db)):
    result = await db.execute(
        select(
            Interaction.interaction_type,
            func.count(Interaction.id).label("count"),
        )
        .where(Interaction.item_id == item_id)
        .group_by(Interaction.interaction_type)
    )
    rows = result.fetchall()
    return {"item_id": str(item_id), "stats": {r.interaction_type: r.count for r in rows}}


# ─── Ratings ───────────────────────────────────────────────────────────────────

@app.post("/ratings", response_model=RatingResponse, status_code=201)
async def submit_rating(
    payload: RatingCreate,
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    existing = await db.execute(
        select(Rating).where(
            Rating.user_id == UUID(current_user_id),
            Rating.item_id == payload.item_id,
        )
    )
    rating = existing.scalar_one_or_none()
    if rating:
        rating.rating = payload.rating
        rating.timestamp = datetime.utcnow()
    else:
        rating = Rating(
            user_id=UUID(current_user_id),
            item_id=payload.item_id,
            rating=payload.rating,
        )
        db.add(rating)

    await db.commit()
    await db.refresh(rating)

    event = {
        "user_id": current_user_id,
        "item_id": str(payload.item_id),
        "interaction_type": "rating",
        "rating": payload.rating,
        "timestamp": datetime.utcnow().isoformat(),
    }
    await kafka_producer.send_event(event)
    return rating


@app.get("/ratings/user/{user_id}", response_model=List[RatingResponse])
async def get_user_ratings(
    user_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(
        select(Rating).where(Rating.user_id == user_id).order_by(Rating.timestamp.desc())
    )
    return result.scalars().all()
