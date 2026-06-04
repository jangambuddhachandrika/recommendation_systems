# Personalized Recommendation Engine

A production-grade, MAANG-scale recommendation system built with Python, FastAPI, and modern MLOps tooling. Implements all functional requirements from a real Software Requirements Specification (SRS).

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          API Gateway (Nginx)  :8080                 │
└────────┬────────┬────────┬────────┬────────┬────────────────────────┘
         │        │        │        │        │
    :8001    :8002    :8003    :8004    :8005   :8006
  User     Item   Inter-  Recom-  Search  Training
 Service  Service action  mend.   Service  Service
                 Service  Service
         │        │        │        │        │
┌────────▼────────▼────────▼────────▼────────▼────────┐
│              PostgreSQL  ·  Redis  ·  Kafka           │
│          Feature Store · FAISS Index · Model Store    │
└──────────────────────────────────────────────────────┘
         │
┌────────▼──────────────┐
│  Prometheus · Grafana  │   Monitoring & Alerting
└───────────────────────┘
```

---

## Tech Stack

| Layer              | Technology                          |
|--------------------|-------------------------------------|
| API Framework      | FastAPI + Uvicorn                   |
| Database           | PostgreSQL 15 (async via asyncpg)   |
| Cache / Features   | Redis 7 (feature store + cache)     |
| Event Streaming    | Apache Kafka                        |
| Vector Search      | FAISS (cosine similarity)           |
| ML — CF            | TruncatedSVD (matrix factorization) |
| ML — Content       | TF-IDF + cosine similarity          |
| ML — Ranking       | LightGBM (learning-to-rank)         |
| Monitoring         | Prometheus + Grafana                |
| Container          | Docker + Docker Compose             |
| Orchestration      | Kubernetes (manifests included)     |
| A/B Testing        | Built-in consistent hashing         |

---

## Project Structure

```
recommendation_system/
├── services/
│   ├── user_service/          # FR-1: User management + auth
│   ├── item_service/          # FR-2: Item CRUD
│   ├── interaction_service/   # FR-3: Interaction tracking
│   ├── recommendation_service/# FR-4: Personalized recommendations
│   ├── search_service/        # FR-5: Keyword + semantic search
│   └── training_service/      # FR-8: Offline model training
├── ml/
│   ├── models/
│   │   ├── collaborative_filtering.py   # Matrix factorization (SVD)
│   │   ├── content_based.py             # TF-IDF content model
│   │   └── ranking_model.py             # LightGBM re-ranker
│   ├── features/
│   │   └── feature_engineering.py      # User/item feature computation
│   └── evaluation/
│       └── metrics.py                  # P@K, R@K, NDCG, MAP
├── vector_store/
│   └── faiss_store.py                  # FAISS ANN index
├── streaming/
│   └── kafka/
│       ├── producer.py                 # Async event producer
│       └── consumer.py                 # Async event consumer
├── feature_store/                      # Redis feature store (via ml/features)
├── ab_testing/
│   └── experiment_manager.py           # A/B experiment framework
├── shared/
│   ├── models/
│   │   ├── orm_models.py               # SQLAlchemy ORM models
│   │   ├── schemas.py                  # Pydantic request/response schemas
│   │   └── database.py                 # Async DB engine + session
│   ├── utils/
│   │   ├── auth.py                     # JWT auth
│   │   ├── cache.py                    # Redis cache wrapper
│   │   └── metrics.py                  # Prometheus metrics
│   └── config/
│       └── settings.py                 # Pydantic settings (env-based)
├── monitoring/
│   ├── prometheus/prometheus.yml       # Scrape config
│   └── grafana/                        # Datasource + dashboard provisioning
├── k8s/                                # Kubernetes manifests
├── scripts/
│   ├── seed_data.py                    # Database seeder
│   └── train_models.py                 # Standalone training CLI
├── tests/
│   ├── unit/                           # Unit tests (no DB required)
│   └── integration/                    # API integration tests
├── docker-compose.yml
├── Dockerfile
├── nginx.conf
├── requirements.txt
└── pytest.ini
```

---

## Quick Start

### 1. Clone and configure

```bash
cp .env.example .env
# Edit .env if needed
```

### 2. Start all services

```bash
docker-compose up --build -d
```

Services will be available at:

| Service              | URL                          |
|----------------------|------------------------------|
| API Gateway          | http://localhost:8080        |
| User Service         | http://localhost:8001/docs   |
| Item Service         | http://localhost:8002/docs   |
| Interaction Service  | http://localhost:8003/docs   |
| Recommendation Svc   | http://localhost:8004/docs   |
| Search Service       | http://localhost:8005/docs   |
| Training Service     | http://localhost:8006/docs   |
| Prometheus           | http://localhost:9090        |
| Grafana              | http://localhost:3000        |

### 3. Seed sample data

```bash
docker-compose exec training-service python scripts/seed_data.py
```

### 4. Train models

```bash
# Via API
curl -X POST http://localhost:8006/train/all

# Or via CLI script
docker-compose exec training-service python scripts/train_models.py --mode all --days 90
```

---

## API Reference

### Authentication

```bash
# Register
POST /auth/register
{
  "username": "alice",
  "email": "alice@example.com",
  "password": "secret123",
  "age": 28,
  "interests": ["sci-fi", "drama"]
}

# Login
POST /auth/login
{ "email": "alice@example.com", "password": "secret123" }
# → { "access_token": "..." }
```

### Recommendations

```bash
# Personalized (FR-4.1)
GET /recommendations/{user_id}?top_k=10
Authorization: Bearer <token>

# Similar Items (FR-4.3)
GET /similar-items/{item_id}?top_k=10&use_semantic=true

# Trending (FR-4.4)
GET /recommendations/trending?top_k=20&window_hours=24

# Recently Popular (FR-4.5)
GET /recommendations/recently-popular?window_hours=48
```

### Search

```bash
# Keyword search (FR-5.1)
GET /search?q=space+adventure&search_type=keyword

# Semantic search (FR-5.2)
GET /search?q=space+adventure&search_type=semantic

# Hybrid
GET /search?q=space+adventure&search_type=hybrid
```

### Interactions

```bash
# Record interaction (FR-3)
POST /interactions
Authorization: Bearer <token>
{
  "item_id": "...",
  "interaction_type": "watch",
  "watch_duration_seconds": 5400,
  "completion_percentage": 85.5
}

# Explicit rating (FR-7.1)
POST /ratings
{ "item_id": "...", "rating": 4.5 }
```

### Training & Evaluation

```bash
# Trigger training (FR-8.1)
POST /train/all
POST /train/collaborative?days=90
POST /train/content

# Run evaluation (FR-8.3)
POST /evaluate

# Generate features (FR-8.2)
POST /features/generate

# Check training status
GET /train/status
```

---

## ML Pipeline

### Recommendation Flow

```
User Request
    │
    ▼
[Cache Check] → Cache Hit → Return
    │ Miss
    ▼
[A/B Experiment] → Assign algorithm (control / treatment)
    │
    ▼
[Candidate Generation]
  ├── Collaborative Filtering (SVD)    → ~500 candidates
  └── Content-Based (TF-IDF profile)  → ~500 candidates
    │
    ▼
[Re-Ranking] → LightGBM scoring on (user, item) feature pairs
    │
    ▼
[Diversity] → MMR-style category capping
    │
    ▼
[Top-K Results] → Cache & Return
```

### Interaction Weights (Implicit Feedback)

| Event     | Weight |
|-----------|--------|
| view      | 1.0    |
| click     | 2.0    |
| like      | 3.0    |
| share     | 3.0    |
| watch     | 2.5 × completion% |
| purchase  | 5.0    |
| dislike   | -1.0   |
| skip      | -0.5   |

### Evaluation Metrics (FR-8.3)

| Metric        | Description                              |
|---------------|------------------------------------------|
| Precision@K   | Fraction of top-K recs that are relevant |
| Recall@K      | Fraction of relevant items in top-K      |
| NDCG@K        | Ranking quality (position-weighted)      |
| MAP           | Mean Average Precision across users      |
| Coverage      | Fraction of catalog recommended          |
| Diversity     | Intra-list category diversity            |

---

## Monitoring (FR-10)

### Prometheus Metrics

| Metric                              | Type      | Description                    |
|-------------------------------------|-----------|--------------------------------|
| `recommendation_requests_total`     | Counter   | Total recommendation requests  |
| `recommendation_latency_seconds`    | Histogram | End-to-end latency per algo    |
| `interaction_events_total`          | Counter   | Events by type                 |
| `search_requests_total`             | Counter   | Search requests by type        |
| `click_through_rate`                | Gauge     | CTR per algorithm              |
| `model_drift_score`                 | Gauge     | Drift per model                |
| `cache_hits_total`                  | Counter   | Cache efficiency               |

### Grafana

- Navigate to http://localhost:3000 (admin / recengine123)
- Prometheus datasource is auto-provisioned

---

## A/B Testing (FR-10.3)

Users are deterministically assigned to control/treatment using consistent hashing on `experiment_id:user_id`. No state required.

```python
# Assign algorithm for a user
algo = experiment_manager.assign_algorithm(user_id)

# Record downstream events
experiment_manager.record_click(user_id)
experiment_manager.record_conversion(user_id)

# Get experiment summary
summaries = experiment_manager.get_all_summaries()
# → CTR, conversion rate, impression counts per group
```

---

## Running Tests

```bash
# Unit tests (no infrastructure required)
pip install pytest pytest-asyncio
pytest tests/unit/ -v

# Integration tests (requires docker-compose up)
pytest tests/integration/ -v
```

---

## Kubernetes Deployment

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/recommendation-service.yaml
kubectl apply -f k8s/ingress.yaml
```

The recommendation service is configured with:
- **HPA**: 2–10 replicas, scales on CPU (70%) and memory (80%)
- **Liveness + Readiness probes** on `/health`
- **Resource limits**: 2Gi RAM, 1 CPU per pod

---

## Scheduled Retraining (FR-8.1)

Add a Kubernetes CronJob for daily retraining:

```yaml
apiVersion: batch/v1
kind: CronJob
metadata:
  name: model-retraining
spec:
  schedule: "0 2 * * *"   # 2 AM daily
  jobTemplate:
    spec:
      template:
        spec:
          containers:
            - name: trainer
              image: rec-engine/training-service:latest
              command: ["python", "scripts/train_models.py", "--mode", "all"]
          restartPolicy: OnFailure
```
