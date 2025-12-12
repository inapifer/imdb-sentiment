"""Modelos de datos para la API."""
from pydantic import BaseModel, Field


class ReviewRequest(BaseModel):
    """Solicitud de análisis de sentimiento."""
    review_text: str = Field(..., min_length=1, description="Texto de la reseña a analizar")


class SimilarReview(BaseModel):
    """Reseña similar encontrada en el vector store."""
    text: str
    sentiment: str
    score: float


class SentimentResponse(BaseModel):
    """Respuesta del análisis de sentimiento."""
    sentiment: str
    confidence: float
    similar_reviews: list[SimilarReview]
