"""
Standalone training script — runs the full offline training pipeline.
Can be scheduled via cron or Kubernetes CronJob for daily/weekly retraining.

Usage:
    python scripts/train_models.py --mode all --days 90
    python scripts/train_models.py --mode cf --days 60
    python scripts/train_models.py --mode content
    python scripts/train_models.py --mode evaluate
"""
import asyncio
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timedelta
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy import select

from shared.models.orm_models import User, Item, Interaction, Rating
from shared.config import settings
from ml.models.collaborative_filtering import CollaborativeFilteringModel
from ml.models.content_based import ContentBasedModel
from ml.evaluation.metrics import evaluate_model
from ml.features.feature_engineering import (
    FeatureStore,
    compute_user_features,
    compute_item_features,
    compute_interaction_weight,
)

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://recuser:recpass@localhost:5432/recdb")
engine = create_async_engine(DATABASE_URL, echo=False)
SessionLocal = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def train_collaborative(days: int = 90):
    print(f"\n[CF] Training collaborative filtering model (last {days} days)...")
    since = datetime.utcnow() - timedelta(days=days)

    async with SessionLocal() as db:
        result = await db.execute(
            select(Interaction).where(Interaction.timestamp >= since)
        )
        interactions = result.scalars().all()

    if len(interactions) < 10:
        print(f"[CF] Only {len(interactions)} interactions found — need at least 10. Skipping.")
        return

    training_data = [
        {
            "user_id": str(i.user_id),
            "item_id": str(i.item_id),
            "weight": compute_interaction_weight(
                i.interaction_type.value, i.completion_percentage
            ),
        }
        for i in interactions
    ]

    model = CollaborativeFilteringModel(n_factors=128, n_iterations=20)
    model.fit(training_data)

    save_path = os.getenv("COLLABORATIVE_MODEL_PATH", "./ml/artifacts/collaborative")
    model.save(save_path)

    print(f"[CF] Done — {len(training_data)} interactions, "
          f"{len(model.user_index)} users, {len(model.item_index)} items")
    print(f"[CF] Saved to: {save_path}")
    return model


async def train_content():
    print("\n[Content] Training content-based model...")

    async with SessionLocal() as db:
        result = await db.execute(select(Item).where(Item.is_active == True))
        items = result.scalars().all()

    if not items:
        print("[Content] No items found. Skipping.")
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

    save_path = os.getenv("CONTENT_MODEL_PATH", "./ml/artifacts/content")
    model.save(save_path)

    print(f"[Content] Done — {len(item_dicts)} items")
    print(f"[Content] Saved to: {save_path}")
    return model


async def evaluate_pipeline(days: int = 30):
    print(f"\n[Eval] Evaluating CF model on last {days} days holdout...")
    cutoff = datetime.utcnow() - timedelta(days=days)

    async with SessionLocal() as db:
        result = await db.execute(
            select(Interaction)
            .where(Interaction.timestamp >= cutoff)
            .where(Interaction.interaction_type.in_(["like", "purchase", "watch"]))
        )
        test_interactions = result.scalars().all()

    ground_truth: dict = {}
    for inter in test_interactions:
        uid = str(inter.user_id)
        iid = str(inter.item_id)
        ground_truth.setdefault(uid, []).append(iid)

    if not ground_truth:
        print("[Eval] No positive test interactions found.")
        return

    cf_path = os.getenv("COLLABORATIVE_MODEL_PATH", "./ml/artifacts/collaborative")
    try:
        model = CollaborativeFilteringModel.load(cf_path)
    except FileNotFoundError:
        print("[Eval] CF model not found — train it first.")
        return

    recommendations = {
        uid: [iid for iid, _ in model.recommend_for_user(uid, top_k=20)]
        for uid in ground_truth
    }

    metrics = evaluate_model(recommendations, ground_truth, k_values=[5, 10, 20])

    print("\n[Eval] Results:")
    print(f"  MAP:   {metrics['map']:.4f}")
    for k, v in metrics["ndcg_at_k"].items():
        print(f"  {k}:  {v:.4f}")
    for k, v in metrics["precision_at_k"].items():
        print(f"  {k}: {v:.4f}")
    for k, v in metrics["recall_at_k"].items():
        print(f"  {k}: {v:.4f}")
    return metrics


async def generate_features():
    print("\n[Features] Generating user and item feature vectors...")
    feature_store = FeatureStore(
        os.getenv("REDIS_URL", "redis://localhost:6379"), db=0
    )
    await feature_store.connect()

    async with SessionLocal() as db:
        users_res = await db.execute(select(User).where(User.is_active == True))
        users = users_res.scalars().all()

        items_res = await db.execute(select(Item).where(Item.is_active == True))
        items = items_res.scalars().all()

        for user in users:
            inter_res = await db.execute(
                select(Interaction).where(Interaction.user_id == user.id)
            )
            rating_res = await db.execute(
                select(Rating).where(Rating.user_id == user.id)
            )
            feats = compute_user_features(
                {"age": user.age, "location": user.location, "interests": user.interests or []},
                [{"interaction_type": i.interaction_type.value, "timestamp": i.timestamp.isoformat()}
                 for i in inter_res.scalars().all()],
                [{"rating": r.rating} for r in rating_res.scalars().all()],
            )
            await feature_store.store_user_features(str(user.id), feats)

        for item in items:
            inter_res = await db.execute(
                select(Interaction).where(Interaction.item_id == item.id)
            )
            rating_res = await db.execute(
                select(Rating).where(Rating.item_id == item.id)
            )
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
                [{"interaction_type": i.interaction_type.value} for i in inter_res.scalars().all()],
                [{"rating": r.rating} for r in rating_res.scalars().all()],
            )
            await feature_store.store_item_features(str(item.id), feats)

    await feature_store.disconnect()
    print(f"[Features] Done — {len(users)} users, {len(items)} items stored in Redis")


async def main(mode: str, days: int):
    start = datetime.utcnow()
    if mode == "cf":
        await train_collaborative(days=days)
    elif mode == "content":
        await train_content()
    elif mode == "evaluate":
        await evaluate_pipeline(days=days)
    elif mode == "features":
        await generate_features()
    elif mode == "all":
        await train_content()
        await train_collaborative(days=days)
        await generate_features()
        await evaluate_pipeline(days=days)
    else:
        print(f"Unknown mode: {mode}")
        sys.exit(1)

    elapsed = (datetime.utcnow() - start).total_seconds()
    print(f"\nCompleted in {elapsed:.1f}s")
    await engine.dispose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Recommendation Engine Training Pipeline")
    parser.add_argument(
        "--mode",
        choices=["all", "cf", "content", "evaluate", "features"],
        default="all",
        help="Training mode",
    )
    parser.add_argument("--days", type=int, default=90, help="Lookback window in days")
    args = parser.parse_args()
    asyncio.run(main(args.mode, args.days))
