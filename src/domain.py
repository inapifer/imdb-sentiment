"""Modelos de datos e interfaces (dominio del negocio)."""
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


# =============================================================================
# Modelos de datos (DTOs)
# =============================================================================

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


# =============================================================================
# Interfaces (contratos para implementaciones)
# =============================================================================

class IEmbedder(ABC):
    """Genera embeddings vectoriales a partir de texto."""
    
    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Genera embeddings para una lista de textos."""
        pass


class IClassifier(ABC):
    """Clasificador de sentimiento."""

    @abstractmethod
    def train(self, embeddings: np.ndarray[Any, np.dtype[np.float32]], labels: list[int]) -> None:
        """Entrena el clasificador."""
        pass

    @abstractmethod
    def predict(self, embedding: np.ndarray[Any, np.dtype[np.float32]]) -> tuple[int, float]:
        """Predice clase y confianza."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Guarda el modelo en disco."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Carga el modelo desde disco."""
        pass


class IVectorStore(ABC):
    """Almacén de vectores para búsqueda de similitud."""

    @abstractmethod
    def build(self, embeddings: np.ndarray[Any, np.dtype[np.float32]]) -> None:
        """Construye el índice a partir de embeddings."""
        pass

    @abstractmethod
    def search(
        self, query_embedding: np.ndarray[Any, np.dtype[np.float32]], k: int
    ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], np.ndarray[Any, np.dtype[np.int64]]]:
        """Busca los K vecinos más cercanos."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Guarda el índice en disco."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Carga el índice desde disco."""
        pass
