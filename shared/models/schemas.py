from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List, Dict, Any
from uuid import UUID
from datetime import datetime
from shared.models.orm_models import InteractionType, ItemCategory


# ─── User Schemas ─────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    username: str = Field(..., min_length=3, max_length=100)
    email: EmailStr
    password: str = Field(..., min_length=8)
    age: Optional[int] = Field(None, ge=0, le=120)
    location: Optional[str] = None
    interests: List[str] = []
    skills: List[str] = []
    preferences: Dict[str, Any] = {}


class UserUpdate(BaseModel):
    age: Optional[int] = Field(None, ge=0, le=120)
    location: Optional[str] = None
    interests: Optional[List[str]] = None
    skills: Optional[List[str]] = None
    preferences: Optional[Dict[str, Any]] = None


class UserResponse(BaseModel):
    id: UUID
    username: str
    email: str
    age: Optional[int]
    location: Optional[str]
    interests: List[str]
    skills: List[str]
    preferences: Dict[str, Any]
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int


# ─── Item Schemas ──────────────────────────────────────────────────────────────

class ItemCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    category: ItemCategory
    description: Optional[str] = None
    tags: List[str] = []
    metadata: Dict[str, Any] = {}


class ItemUpdate(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=500)
    description: Optional[str] = None
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None
    is_active: Optional[bool] = None


class ItemResponse(BaseModel):
    id: UUID
    title: str
    category: ItemCategory
    description: Optional[str]
    tags: List[str]
    metadata: Dict[str, Any] = Field(alias="metadata_")
    view_count: int
    like_count: int
    purchase_count: int
    is_active: bool
    created_at: datetime

    class Config:
        from_attributes = True
        populate_by_name = True


# ─── Interaction Schemas ───────────────────────────────────────────────────────

class InteractionCreate(BaseModel):
    item_id: UUID
    interaction_type: InteractionType
    watch_duration_seconds: Optional[float] = None
    completion_percentage: Optional[float] = Field(None, ge=0, le=100)
    session_id: Optional[str] = None
    context: Dict[str, Any] = {}


class InteractionResponse(BaseModel):
    id: UUID
    user_id: UUID
    item_id: UUID
    interaction_type: InteractionType
    watch_duration_seconds: Optional[float]
    completion_percentage: Optional[float]
    timestamp: datetime

    class Config:
        from_attributes = True


# ─── Rating Schemas ────────────────────────────────────────────────────────────

class RatingCreate(BaseModel):
    item_id: UUID
    rating: float = Field(..., ge=1, le=5)


class RatingResponse(BaseModel):
    id: UUID
    user_id: UUID
    item_id: UUID
    rating: float
    timestamp: datetime

    class Config:
        from_attributes = True


# ─── Recommendation Schemas ────────────────────────────────────────────────────

class RecommendationItem(BaseModel):
    item_id: UUID
    title: str
    category: str
    score: float
    reason: str


class RecommendationResponse(BaseModel):
    user_id: UUID
    recommendations: List[RecommendationItem]
    algorithm: str
    generated_at: datetime
    experiment_id: Optional[str] = None


class SimilarItemResponse(BaseModel):
    item_id: UUID
    similar_items: List[RecommendationItem]
    algorithm: str


class TrendingResponse(BaseModel):
    trending_items: List[RecommendationItem]
    window_hours: int
    generated_at: datetime


# ─── Search Schemas ────────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    item_id: UUID
    title: str
    category: str
    score: float
    description: Optional[str]
    tags: List[str]


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total: int
    search_type: str


# ─── Monitoring / Metrics ──────────────────────────────────────────────────────

class FeedbackEvent(BaseModel):
    user_id: UUID
    item_id: UUID
    event_type: str
    experiment_id: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ModelMetricsResponse(BaseModel):
    model_name: str
    model_version: str
    precision_at_k: Dict[str, float]
    recall_at_k: Dict[str, float]
    ndcg: float
    map_score: float
    evaluated_at: datetime


# ─── A/B Testing ──────────────────────────────────────────────────────────────

class ExperimentCreate(BaseModel):
    name: str
    description: Optional[str] = None
    control_algorithm: str
    treatment_algorithm: str
    traffic_split: float = Field(0.5, ge=0.0, le=1.0)


class ExperimentResponse(BaseModel):
    id: UUID
    name: str
    control_algorithm: str
    treatment_algorithm: str
    traffic_split: float
    is_active: bool
    started_at: datetime
    results: Dict[str, Any]

    class Config:
        from_attributes = True
