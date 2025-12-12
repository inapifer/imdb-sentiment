"""API endpoints para análisis de sentimiento."""
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException

from src.domain import ReviewRequest, SentimentResponse
from src import services


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga los modelos al iniciar."""
    services.load_models()
    yield
    print("🛑 Servicio detenido.")


app = FastAPI(title="IMDB Sentiment Analysis API", lifespan=lifespan)


@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: ReviewRequest) -> SentimentResponse:
    """Analiza el sentimiento de una reseña y retorna reviews similares."""
    if not services.is_ready():
        raise HTTPException(status_code=503, detail="Models not initialized")
    
    return services.analyze_sentiment(request.review_text)


@app.get("/health")
async def health_check() -> dict[str, str | bool]:
    """Verifica el estado del servicio."""
    return {"status": "healthy", "models_loaded": services.is_ready()}
