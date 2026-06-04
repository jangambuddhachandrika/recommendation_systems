"""
Training Service - FR-8: Offline Model Training
Handles periodic retraining of CF, content, and ranking models.
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy import select
from datetime import datetime, timedelta
from typing import Optional
import asyncio

from shared.models.orm_models import User, Item, Interaction, Rating
from shared.models.schemas import ModelMetricsResponse
from shared.config import settings
from ml.models.collaborative_filtering import CollaborativeFilteringModel
from ml.models.content_based import ContentBasedModel
from ml.models.ranking_model import RankingModel
from ml.evaluation.metrics import evaluate_model
from ml.features.feature_engineering import (
    FeatureStore, compute_user_features, compute_item_features, compute_interaction_weight
)
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Training Service",
    description="Offline model training and evaluation pipeline",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

engine = create_async_engine(settings.DATABASE_URL)
AsyncSessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

training_status = {
    "cf_model": {"status": "idle", "last_trained": None, "metrics": {}},
    "content_model": {"status": "idle", "last_trained": None, "metrics": {}},
    "ranking_model": {"status": "idle", "last_trained": None, "metrics": {}},
}


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "training-service", "training_status": training_status}


# ─── FR-8.1 Trigger Training ───────────────────────────────────────────────────

@app.post("/train/collaborative")
async def train_collaborative(background_tasks: BackgroundTasks, days: int = 90):
    if training_status["cf_model"]["status"] == "running":
        raise HTTPException(status_code=409, detail="CF training already in progress")
    background_tasks.add_task(_train_cf_model, days=days)
    return {"message": "CF model training started", "lookback_days": days}


@app.post("/train/content")
async def train_content(background_tasks: BackgroundTasks):
    if training_status["content_model"]["status"] == "running":
        raise HTTPException(status_code=409, detail="Content training already in progress")
    background_tasks.add_task(_train_content_model)
    return {"message": "Content model training started"}


@app.post("/train/all")
async def train_all(background_tasks: BackgroundTasks, days: int = 90):
    background_tasks.add_task(_train_all_models, days=days)
    return {"message": "Full pipeline training started"}


@app.get("/train/status")
async def get_training_status():
    return training_status


# ─── FR-8.3 Model Evaluation ───────────────────────────────────────────────────

@app.post("/evaluate")
async def evaluate_models(background_tasks: BackgroundTasks, days: int = 30):
    background_tasks.add_task(_evaluate_pipeline, days=days)
    return {"message": "Evaluation pipeline started"}


# ─── Feature Generation ────────────────────────────────────────────────────────

@app.post("/features/generate")
async def generate_features(background_tasks: BackgroundTasks):
    background_tasks.add_task(_generate_all_features)
    return {"message": "Feature generation started"}


# ─── Internal Training Functions ───────────────────────────────────────────────

async def _get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session


async def _train_cf_model(days: int = 90):
    training_status["cf_model"]["status"] = "running"
    try:
        async with AsyncSessionLocal() as db:
            since = datetime.utcnow() - timedelta(days=days)
            result = await db.execute(
                select(Interaction).where(Interaction.timestamp >= since)
            )
            interactions = result.scalars().all()

            if len(interactions) < 10:
                logger.warning("Insufficient interactions for CF training")
                training_status["cf_model"]["status"] = "skipped"
                return

            training_data = [
                {
                    "user_id": str(inter.user_id),
                    "item_id": str(inter.item_id),
                    "weight": compute_interaction_weight(
                        inter.interaction_type.value,
                        inter.completion_percentage,
                    ),
                }
                for inter in interactions
            ]

            model = CollaborativeFilteringModel(n_factors=128, n_iterations=20)
            model.fit(training_data)
            model.save(settings.COLLABORATIVE_MODEL_PATH)

            training_status["cf_model"].update({
                "status": "done",
                "last_trained": datetime.utcnow().isoformat(),
                "num_interactions": len(training_data),
                "num_users": len(model.user_index),
                "num_items": len(model.item_index),
            })
            logger.info(f"CF model trained: {len(training_data)} interactions")

    except Exception as e:
        training_status["cf_model"]["status"] = "failed"
        logger.error(f"CF training failed: {e}")


async def _train_content_model():
    training_status["content_model"]["status"] = "running"
    try:
        async with AsyncSessionLocal() as db:
            result = await db.execute(select(Item).where(Item.is_active == True))
            items = result.scalars().all()

            if not items:
                logger.warning("No items for content model training")
                training_status["content_model"]["status"] = "skipped"
                return

            item_dicts = [
                {
                    "item_id": str(item.id),
                    "title": item.title,
                    "description": item.description or "",
                    "tags": item.tags or [],
                    "category": item.category.value,
                    "metadata": item.metadata_ or {},
                }
                for item in items
            ]

            model = ContentBasedModel(max_features=10000)
            model.fit(item_dicts)
            model.save(settings.CONTENT_MODEL_PATH)

            training_status["content_model"].update({
                "status": "done",
                "last_trained": datetime.utcnow().isoformat(),
                "num_items": len(item_dicts),
            })
            logger.info(f"Content model trained: {len(item_dicts)} items")

    except Exception as e:
        training_status["content_model"]["status"] = "failed"
        logger.error(f"Content training failed: {e}")


async def _train_all_models(days: int = 90):
    await _train_content_model()
    await _train_cf_model(days=days)
    logger.info("Full training pipeline completed")


async def _evaluate_pipeline(days: int = 30):
    """Evaluate CF model using holdout interactions."""
    try:
        async with AsyncSessionLocal() as db:
            cutoff = datetime.utcnow() - timedelta(days=days)
            result = await db.execute(
                select(Interaction)
                .where(Interaction.timestamp >= cutoff)
                .where(Interaction.interaction_type.in_(["like", "purchase", "watch"]))
            )
            test_interactions = result.scalars().all()

            ground_truth = {}
            for inter in test_interactions:
                uid = str(inter.user_id)
                iid = str(inter.item_id)
                if uid not in ground_truth:
                    ground_truth[uid] = []
                ground_truth[uid].append(iid)

            try:
                model = CollaborativeFilteringModel.load(settings.COLLABORATIVE_MODEL_PATH)
                recommendations = {
                    uid: [iid for iid, _ in model.recommend_for_user(uid, top_k=20)]
                    for uid in ground_truth
                }
                metrics = evaluate_model(recommendations, ground_truth, k_values=[5, 10, 20])
                training_status["cf_model"]["metrics"] = metrics
                logger.info(f"CF evaluation: {metrics}")
            except Exception as e:
                logger.error(f"CF evaluation failed: {e}")

    except Exception as e:
        logger.error(f"Evaluation pipeline failed: {e}")


async def _generate_all_features():
    """Compute and store user/item features in the feature store."""
    feature_store = FeatureStore(settings.REDIS_URL, db=settings.REDIS_FEATURE_DB)
    try:
        await feature_store.connect()
        async with AsyncSessionLocal() as db:
            users_result = await db.execute(select(User).where(User.is_active == True))
            users = users_result.scalars().all()

            items_result = await db.execute(select(Item).where(Item.is_active == True))
            items = items_result.scalars().all()

            for user in users:
                interactions_res = await db.execute(
                    select(Interaction).where(Interaction.user_id == user.id)
                )
                user_interactions = [
                    {
                        "interaction_type": i.interaction_type.value,
                        "timestamp": i.timestamp.isoformat(),
                    }
                    for i in interactions_res.scalars().all()
                ]
                ratings_res = await db.execute(
                    select(Rating).where(Rating.user_id == user.id)
                )
                user_ratings = [{"rating": r.rating} for r in ratings_res.scalars().all()]

                feats = compute_user_features(
                    {
                        "age": user.age,
                        "location": user.location,
                        "interests": user.interests or [],
                    },
                    user_interactions,
                    user_ratings,
                )
                await feature_store.store_user_features(str(user.id), feats)

            for item in items:
                interactions_res = await db.execute(
                    select(Interaction).where(Interaction.item_id == item.id)
                )
                item_interactions = [
                    {"interaction_type": i.interaction_type.value}
                    for i in interactions_res.scalars().all()
                ]
                ratings_res = await db.execute(
                    select(Rating).where(Rating.item_id == item.id)
                )
                item_ratings = [{"rating": r.rating} for r in ratings_res.scalars().all()]

                feats = compute_item_features(
                    {
                        "title": item.title,
                        "category": item.category.value,
                        "tags": item.tags or [],
                        "view_count": item.view_count or 0,
                        "like_count": item.like_count or 0,
                        "purchase_count": item.purchase_count or 0,
                        "created_at": item.created_at.isoformat(),
                    },
                    item_interactions,
                    item_ratings,
                )
                await feature_store.store_item_features(str(item.id), feats)

            logger.info(f"Features generated: {len(users)} users, {len(items)} items")

    finally:
        await feature_store.disconnect()
