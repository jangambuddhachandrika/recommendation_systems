FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p /app/ml/artifacts/collaborative \
             /app/ml/artifacts/content \
             /app/ml/artifacts/ranking \
             /app/vector_store/index

EXPOSE 8000

CMD ["uvicorn", "services.recommendation_service.main:app", "--host", "0.0.0.0", "--port", "8000"]
