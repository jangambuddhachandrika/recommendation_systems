from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi import Response
import time
from functools import wraps

# ─── Prometheus Metrics ────────────────────────────────────────────────────────

recommendation_requests_total = Counter(
    "recommendation_requests_total",
    "Total number of recommendation requests",
    ["user_id", "algorithm"],
)

recommendation_latency_seconds = Histogram(
    "recommendation_latency_seconds",
    "Latency of recommendation generation in seconds",
    ["algorithm"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)

search_requests_total = Counter(
    "search_requests_total",
    "Total number of search requests",
    ["search_type"],
)

interaction_events_total = Counter(
    "interaction_events_total",
    "Total number of user interaction events",
    ["interaction_type"],
)

ctr_gauge = Gauge(
    "click_through_rate",
    "Click Through Rate for recommendations",
    ["algorithm"],
)

model_drift_score = Gauge(
    "model_drift_score",
    "Model drift score (higher = more drift)",
    ["model_name"],
)

active_experiments_gauge = Gauge(
    "active_ab_experiments",
    "Number of currently active A/B experiments",
)

cache_hits_total = Counter(
    "cache_hits_total",
    "Total number of cache hits",
    ["service"],
)

cache_misses_total = Counter(
    "cache_misses_total",
    "Total number of cache misses",
    ["service"],
)


def metrics_endpoint():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def track_latency(algorithm: str):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start = time.time()
            result = await func(*args, **kwargs)
            duration = time.time() - start
            recommendation_latency_seconds.labels(algorithm=algorithm).observe(duration)
            return result
        return wrapper
    return decorator
