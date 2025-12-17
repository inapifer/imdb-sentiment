# IMDB Sentiment Analysis API

Sentiment classification + similar reviews (semantic search) using embeddings + FAISS.

## Quick Start

### Option 1: Local (uv)

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync

# Start API
uv run uvicorn src.api:app --reload
```

### Option 2: Docker

```bash
docker build -t imdb-sentiment .
docker run -p 8000:8000 imdb-sentiment
```

## Usage

```bash
# Health check
curl http://localhost:8000/health

# Predict sentiment
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Amazing movie!"}'
```

**Response:**
```json
{
  "sentiment": "Positive",
  "confidence": 0.98,
  "similar_reviews": [{"text": "Great film...", "sentiment": "Positive", "score": 0.89}]
}
```

## Re-train Model (optional)

```bash
uv run python src/data_prep.py
```

---

**Stack:** FastAPI, SentenceTransformers, FAISS, scikit-learn, uv
