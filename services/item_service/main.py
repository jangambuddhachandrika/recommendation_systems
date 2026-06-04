from fastapi import FastAPI, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update, delete
from uuid import UUID
from typing import List, Optional

from shared.models.database import get_db, init_db
from shared.models.orm_models import Item, ItemCategory
from shared.models.schemas import ItemCreate, ItemUpdate, ItemResponse
from shared.utils.auth import get_current_user_id
from shared.utils.cache import cache
from shared.utils.metrics import metrics_endpoint
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Item Service",
    description="Item management microservice for the Recommendation Engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    await init_db()
    await cache.connect()
    logger.info("Item Service started")


@app.on_event("shutdown")
async def shutdown():
    await cache.disconnect()


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "item-service"}


@app.get("/metrics")
async def metrics():
    return metrics_endpoint()


# ─── Item CRUD ─────────────────────────────────────────────────────────────────

@app.post("/items", response_model=ItemResponse, status_code=201)
async def create_item(
    payload: ItemCreate,
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    item = Item(
        title=payload.title,
        category=payload.category,
        description=payload.description,
        tags=payload.tags,
        metadata_=payload.metadata,
    )
    db.add(item)
    await db.commit()
    await db.refresh(item)
    logger.info(f"Item created: {item.id} - {item.title}")
    return item


@app.get("/items", response_model=List[ItemResponse])
async def list_items(
    category: Optional[ItemCategory] = None,
    tag: Optional[str] = None,
    offset: int = 0,
    limit: int = Query(20, le=100),
    db: AsyncSession = Depends(get_db),
):
    query = select(Item).where(Item.is_active == True)
    if category:
        query = query.where(Item.category == category)
    if tag:
        query = query.where(Item.tags.contains([tag]))
    query = query.offset(offset).limit(limit)
    result = await db.execute(query)
    return result.scalars().all()


@app.get("/items/{item_id}", response_model=ItemResponse)
async def get_item(item_id: UUID, db: AsyncSession = Depends(get_db)):
    cached = await cache.get(f"item:{item_id}")
    if cached:
        return cached

    result = await db.execute(select(Item).where(Item.id == item_id, Item.is_active == True))
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")

    response = ItemResponse.model_validate(item)
    await cache.set(f"item:{item_id}", response.model_dump())
    return response


@app.put("/items/{item_id}", response_model=ItemResponse)
async def update_item(
    item_id: UUID,
    payload: ItemUpdate,
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(select(Item).where(Item.id == item_id))
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")

    update_data = payload.model_dump(exclude_none=True)
    if "metadata" in update_data:
        update_data["metadata_"] = update_data.pop("metadata")

    for field, value in update_data.items():
        setattr(item, field, value)

    await db.commit()
    await db.refresh(item)
    await cache.delete(f"item:{item_id}")
    return item


@app.delete("/items/{item_id}", status_code=204)
async def delete_item(
    item_id: UUID,
    db: AsyncSession = Depends(get_db),
    current_user_id: str = Depends(get_current_user_id),
):
    result = await db.execute(select(Item).where(Item.id == item_id))
    item = result.scalar_one_or_none()
    if not item:
        raise HTTPException(status_code=404, detail="Item not found")

    item.is_active = False
    await db.commit()
    await cache.delete(f"item:{item_id}")


@app.get("/items/batch", response_model=List[ItemResponse])
async def get_items_batch(
    ids: List[UUID] = Query(...),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(Item).where(Item.id.in_(ids), Item.is_active == True)
    )
    return result.scalars().all()
