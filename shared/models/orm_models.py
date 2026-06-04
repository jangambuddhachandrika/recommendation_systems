import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Integer, Float, Boolean, DateTime,
    ForeignKey, Text, JSON, Enum as SAEnum
)
from sqlalchemy.dialects.postgresql import UUID, ARRAY
from sqlalchemy.orm import relationship
from shared.models.database import Base
import enum


class InteractionType(str, enum.Enum):
    VIEW = "view"
    CLICK = "click"
    LIKE = "like"
    DISLIKE = "dislike"
    PURCHASE = "purchase"
    WATCH = "watch"
    SKIP = "skip"
    SHARE = "share"


class ItemCategory(str, enum.Enum):
    MOVIE = "movie"
    PRODUCT = "product"
    JOB = "job"
    COURSE = "course"
    ARTICLE = "article"
    MUSIC = "music"
    BOOK = "book"
    OTHER = "other"


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    username = Column(String(100), unique=True, nullable=False, index=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    age = Column(Integer, nullable=True)
    location = Column(String(255), nullable=True)
    interests = Column(ARRAY(String), default=list)
    skills = Column(ARRAY(String), default=list)
    preferences = Column(JSON, default=dict)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    interactions = relationship("Interaction", back_populates="user", lazy="dynamic")
    ratings = relationship("Rating", back_populates="user", lazy="dynamic")


class Item(Base):
    __tablename__ = "items"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(String(500), nullable=False, index=True)
    category = Column(SAEnum(ItemCategory), nullable=False)
    description = Column(Text, nullable=True)
    tags = Column(ARRAY(String), default=list)
    metadata_ = Column("metadata", JSON, default=dict)
    embedding = Column(ARRAY(Float), nullable=True)
    view_count = Column(Integer, default=0)
    like_count = Column(Integer, default=0)
    purchase_count = Column(Integer, default=0)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    interactions = relationship("Interaction", back_populates="item", lazy="dynamic")
    ratings = relationship("Rating", back_populates="item", lazy="dynamic")


class Interaction(Base):
    __tablename__ = "interactions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    item_id = Column(UUID(as_uuid=True), ForeignKey("items.id"), nullable=False, index=True)
    interaction_type = Column(SAEnum(InteractionType), nullable=False)
    watch_duration_seconds = Column(Float, nullable=True)
    completion_percentage = Column(Float, nullable=True)
    session_id = Column(String(255), nullable=True)
    context = Column(JSON, default=dict)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)

    user = relationship("User", back_populates="interactions")
    item = relationship("Item", back_populates="interactions")


class Rating(Base):
    __tablename__ = "ratings"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id"), nullable=False, index=True)
    item_id = Column(UUID(as_uuid=True), ForeignKey("items.id"), nullable=False, index=True)
    rating = Column(Float, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow)

    user = relationship("User", back_populates="ratings")
    item = relationship("Item", back_populates="ratings")


class ABExperiment(Base):
    __tablename__ = "ab_experiments"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name = Column(String(255), unique=True, nullable=False)
    description = Column(Text, nullable=True)
    control_algorithm = Column(String(100), nullable=False)
    treatment_algorithm = Column(String(100), nullable=False)
    traffic_split = Column(Float, default=0.5)
    is_active = Column(Boolean, default=True)
    started_at = Column(DateTime, default=datetime.utcnow)
    ended_at = Column(DateTime, nullable=True)
    results = Column(JSON, default=dict)


class ModelMetadata(Base):
    __tablename__ = "model_metadata"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_name = Column(String(255), nullable=False)
    model_version = Column(String(50), nullable=False)
    model_type = Column(String(100), nullable=False)
    metrics = Column(JSON, default=dict)
    artifact_path = Column(String(500), nullable=True)
    is_active = Column(Boolean, default=True)
    trained_at = Column(DateTime, default=datetime.utcnow)
    training_data_size = Column(Integer, nullable=True)
