from pydantic_settings import BaseSettings
from typing import Optional


class Settings(BaseSettings):
    # App
    APP_NAME: str = "Recommendation Engine"
    ENV: str = "development"
    DEBUG: bool = True

    # Database
    DATABASE_URL: str = "postgresql+asyncpg://recuser:recpass@postgres:5432/recdb"
    DATABASE_POOL_SIZE: int = 10

    # Redis (Feature Store / Cache)
    REDIS_URL: str = "redis://redis:6379"
    REDIS_FEATURE_DB: int = 0
    REDIS_CACHE_DB: int = 1
    CACHE_TTL_SECONDS: int = 300

    # Kafka
    KAFKA_BOOTSTRAP_SERVERS: str = "kafka:9092"
    KAFKA_TOPIC_INTERACTIONS: str = "user-interactions"
    KAFKA_TOPIC_EVENTS: str = "user-events"
    KAFKA_CONSUMER_GROUP: str = "rec-engine-group"

    # FAISS Vector Store
    FAISS_INDEX_PATH: str = "/app/vector_store/faiss_index"
    EMBEDDING_DIM: int = 128

    # Recommendation
    DEFAULT_TOP_K: int = 10
    MAX_TOP_K: int = 100
    CANDIDATE_POOL_SIZE: int = 1000
    DIVERSITY_LAMBDA: float = 0.3

    # Model paths
    MODEL_PATH: str = "/app/ml/artifacts"
    COLLABORATIVE_MODEL_PATH: str = "/app/ml/artifacts/collaborative"
    CONTENT_MODEL_PATH: str = "/app/ml/artifacts/content"
    RANKING_MODEL_PATH: str = "/app/ml/artifacts/ranking"

    # Trending window (hours)
    TRENDING_WINDOW_HOURS: int = 24
    RECENTLY_POPULAR_WINDOW_HOURS: int = 48

    # Monitoring
    PROMETHEUS_PORT: int = 8090

    # JWT Auth
    JWT_SECRET: str = "super-secret-jwt-key-change-in-production"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60

    # A/B Testing
    AB_TEST_ENABLED: bool = True
    AB_TEST_TRAFFIC_SPLIT: float = 0.5

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
