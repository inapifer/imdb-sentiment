"""FastAPI endpoints - Capa de presentación (sin lógica de negocio)."""
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException

from src.domain import ReviewRequest, SentimentResponse
from src.services import SentimentAnalysisService


# Instancia global del servicio (inicializada en lifespan)
_sentiment_service: SentimentAnalysisService | None = None


def _get_service() -> SentimentAnalysisService:
    """Obtiene el servicio o lanza error 503 si no está listo."""
    if _sentiment_service is None or not _sentiment_service.is_ready:
        raise HTTPException(status_code=503, detail="Models not initialized")
    return _sentiment_service


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga los modelos al iniciar y limpia al cerrar."""
    global _sentiment_service
    _sentiment_service = SentimentAnalysisService()
    _sentiment_service.load_models()
    yield
    print("🛑 Servicio detenido.")


app = FastAPI(title="IMDB Sentiment Analysis API", lifespan=lifespan)


@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: ReviewRequest) -> SentimentResponse:
    """Analiza el sentimiento de una reseña y retorna reviews similares."""
    service = _get_service()
    return service.analyze(request.review_text)


@app.get("/health")
async def health_check() -> dict[str, str | bool]:
    """Verifica el estado del servicio."""
    is_ready = _sentiment_service is not None and _sentiment_service.is_ready
    return {"status": "healthy", "models_loaded": is_ready}
