"""Implementaciones de servicios - Lógica de negocio."""
import pickle
import time
from typing import Any

import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from src.config import (
    EMBEDDING_DIM,
    METADATA_PATH,
    MODEL_NAME,
    RANDOM_STATE,
    SENTIMENT_MODEL_PATH,
    VECTOR_STORE_PATH,
)
from src.domain import IClassifier, IEmbedder, IVectorStore, SentimentResponse, SimilarReview


# =============================================================================
# Componentes de bajo nivel (Embedder, Classifier, VectorStore)
# =============================================================================

class SentenceTransformerEmbedder(IEmbedder):
    """Genera embeddings usando sentence-transformers."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        print(f"🧠 Cargando modelo de embeddings: {model_name}...")
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray[Any, np.dtype[np.float32]]:
        """Genera embeddings normalizados L2 para búsqueda por similitud."""
        embeddings = self._model.encode(texts, show_progress_bar=False)
        faiss.normalize_L2(embeddings)
        return embeddings


class SklearnClassifier(IClassifier):
    """Clasificador de sentimiento basado en LogisticRegression."""

    def __init__(self, random_state: int = RANDOM_STATE) -> None:
        self._model = LogisticRegression(random_state=random_state, max_iter=1000)
        self._is_fitted = False

    def train(self, embeddings: np.ndarray[Any, np.dtype[np.float32]], labels: list[int]) -> None:
        """Entrena el clasificador con embeddings y etiquetas."""
        print("🎓 Entrenando clasificador...")
        self._model.fit(embeddings, labels)
        self._is_fitted = True

    def predict(self, embedding: np.ndarray[Any, np.dtype[np.float32]]) -> tuple[int, float]:
        """Predice clase (0=Negativo, 1=Positivo) y confianza."""
        if not self._is_fitted:
            raise RuntimeError("Clasificador no entrenado.")
        
        predicted_class = int(self._model.predict(embedding)[0])
        probabilities = self._model.predict_proba(embedding)[0]
        confidence = float(probabilities[predicted_class])
        return predicted_class, confidence

    def save(self, path: str) -> None:
        joblib.dump(self._model, path)
        print(f"💾 Clasificador guardado en {path}")

    def load(self, path: str) -> None:
        self._model = joblib.load(path)
        self._is_fitted = True
        print(f"📂 Clasificador cargado desde {path}")


class FaissVectorStore(IVectorStore):
    """Índice FAISS para búsqueda de vecinos cercanos."""

    def __init__(self, dimension: int = EMBEDDING_DIM) -> None:
        self._dimension = dimension
        self._index: faiss.Index | None = None

    def build(self, embeddings: np.ndarray[Any, np.dtype[np.float32]]) -> None:
        """Construye el índice con los embeddings dados."""
        print("🔍 Construyendo índice FAISS...")
        self._index = faiss.IndexFlatIP(self._dimension)
        self._index.add(embeddings)

    def search(
        self, query_embedding: np.ndarray[Any, np.dtype[np.float32]], k: int
    ) -> tuple[np.ndarray[Any, np.dtype[np.float32]], np.ndarray[Any, np.dtype[np.int64]]]:
        """Busca los K vecinos más cercanos. Retorna (distancias, índices)."""
        if self._index is None:
            raise RuntimeError("Índice no construido.")
        return self._index.search(query_embedding, k)

    def save(self, path: str) -> None:
        if self._index is None:
            raise RuntimeError("Índice no construido.")
        faiss.write_index(self._index, path)
        print(f"💾 Índice FAISS guardado en {path}")

    def load(self, path: str) -> None:
        self._index = faiss.read_index(path)
        print(f"📂 Índice FAISS cargado desde {path}")


class MetadataStore:
    """Almacén de metadatos (textos y etiquetas) para recuperación."""

    def __init__(self) -> None:
        self._texts: list[str] = []
        self._labels: list[int] = []

    def set_data(self, texts: list[str], labels: list[int]) -> None:
        self._texts = texts
        self._labels = labels

    def get_text(self, index: int) -> str:
        """Obtiene el texto en el índice dado, o cadena vacía si inválido."""
        return self._texts[index] if 0 <= index < len(self._texts) else ""

    def get_label(self, index: int) -> int:
        """Obtiene la etiqueta (0/1) en el índice dado, o -1 si inválido."""
        return self._labels[index] if 0 <= index < len(self._labels) else -1

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"texts": self._texts, "labels": self._labels}, f)
        print(f"💾 Metadatos guardados en {path}")

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            data = pickle.load(f)
        self._texts = data["texts"]
        self._labels = data["labels"]
        print(f"📂 Metadatos cargados desde {path}")


# Alias para compatibilidad con data_prep.py
MetadataManager = MetadataStore


# =============================================================================
# Servicio de alto nivel (orquesta los componentes)
# =============================================================================

class SentimentAnalysisService:
    """Servicio principal que orquesta embedder, clasificador y vector store."""

    MAX_SIMILAR_REVIEWS = 3
    TEXT_TRUNCATE_LENGTH = 200

    def __init__(self) -> None:
        self._embedder: SentenceTransformerEmbedder | None = None
        self._classifier: SklearnClassifier | None = None
        self._vector_store: FaissVectorStore | None = None
        self._metadata: MetadataStore | None = None
        self.is_ready = False

    def load_models(self) -> None:
        """Carga todos los modelos y artefactos necesarios."""
        print("🚀 Cargando modelos...")
        start = time.time()

        try:
            self._embedder = SentenceTransformerEmbedder()
            
            self._classifier = SklearnClassifier()
            self._classifier.load(SENTIMENT_MODEL_PATH)
            
            self._vector_store = FaissVectorStore()
            self._vector_store.load(VECTOR_STORE_PATH)
            
            self._metadata = MetadataStore()
            self._metadata.load(METADATA_PATH)
            
            self.is_ready = True
            print(f"✅ Modelos cargados en {time.time() - start:.2f}s")
        except Exception as e:
            print(f"❌ Error cargando modelos: {e}")
            self.is_ready = False

    def analyze(self, review_text: str) -> SentimentResponse:
        """Analiza una reseña: predice sentimiento y busca similares."""
        if not self.is_ready:
            raise RuntimeError("Servicio no inicializado.")

        # 1. Generar embedding (shape: 1 x dimension)
        embedding = self._embedder.encode([review_text]).reshape(1, -1)  # type: ignore

        # 2. Clasificar sentimiento
        predicted_class, confidence = self._classifier.predict(embedding)  # type: ignore
        sentiment = "Positive" if predicted_class == 1 else "Negative"

        # 3. Buscar reseñas similares
        similar_reviews = self._find_similar_reviews(embedding)

        return SentimentResponse(
            sentiment=sentiment,
            confidence=confidence,
            similar_reviews=similar_reviews,
        )

    def _find_similar_reviews(
        self, embedding: np.ndarray[Any, np.dtype[np.float32]]
    ) -> list[SimilarReview]:
        """Busca las reseñas más similares en el vector store."""
        distances, indices = self._vector_store.search(embedding, self.MAX_SIMILAR_REVIEWS)  # type: ignore

        results: list[SimilarReview] = []
        for i, idx in enumerate(indices[0]):
            if idx < 0:
                continue  # Índice inválido

            text = self._metadata.get_text(idx)  # type: ignore
            label = self._metadata.get_label(idx)  # type: ignore
            score = float(distances[0][i])

            # Truncar texto largo
            truncated = text[:self.TEXT_TRUNCATE_LENGTH] + "..." if len(text) > self.TEXT_TRUNCATE_LENGTH else text

            results.append(SimilarReview(
                text=truncated,
                sentiment="Positive" if label == 1 else "Negative",
                score=score,
            ))

        return results
