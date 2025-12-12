"""Lógica de negocio - Análisis de sentimiento."""
import pickle
import time

import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

from src.config import METADATA_PATH, MODEL_NAME, SENTIMENT_MODEL_PATH, VECTOR_STORE_PATH
from src.domain import SentimentResponse, SimilarReview


# =============================================================================
# Modelos globales (cargados una vez al inicio)
# =============================================================================

_embedder: SentenceTransformer | None = None
_classifier: LogisticRegression | None = None
_faiss_index: faiss.Index | None = None
_metadata: dict[str, list] | None = None


# =============================================================================
# Funciones de carga
# =============================================================================

def load_models() -> None:
    """Carga todos los modelos en memoria."""
    global _embedder, _classifier, _faiss_index, _metadata
    
    print("🚀 Cargando modelos...")
    start = time.time()
    
    # Cargar embedder
    print(f"🧠 Cargando modelo de embeddings: {MODEL_NAME}...")
    _embedder = SentenceTransformer(MODEL_NAME)
    
    # Cargar clasificador
    print(f"📂 Cargando clasificador desde {SENTIMENT_MODEL_PATH}")
    _classifier = joblib.load(SENTIMENT_MODEL_PATH)
    
    # Cargar índice FAISS
    print(f"📂 Cargando índice FAISS desde {VECTOR_STORE_PATH}")
    _faiss_index = faiss.read_index(VECTOR_STORE_PATH)
    
    # Cargar metadata
    print(f"📂 Cargando metadatos desde {METADATA_PATH}")
    with open(METADATA_PATH, "rb") as f:
        _metadata = pickle.load(f)
    
    print(f"✅ Modelos cargados en {time.time() - start:.2f}s")


def is_ready() -> bool:
    """Verifica si los modelos están cargados."""
    return all([_embedder, _classifier, _faiss_index, _metadata])


# =============================================================================
# Función principal de análisis
# =============================================================================

def analyze_sentiment(review_text: str) -> SentimentResponse:
    """Analiza el sentimiento de una reseña y busca reseñas similares.
    
    Args:
        review_text: Texto de la reseña a analizar
        
    Returns:
        Respuesta con sentimiento, confianza y reseñas similares
    """
    if not is_ready():
        raise RuntimeError("Modelos no inicializados")
    
    # 1. Generar embedding
    embedding = _embedder.encode([review_text], show_progress_bar=False)  # type: ignore
    faiss.normalize_L2(embedding)  # Normalizar para búsqueda por similitud
    
    # 2. Predecir sentimiento
    predicted_class = int(_classifier.predict(embedding)[0])  # type: ignore
    probabilities = _classifier.predict_proba(embedding)[0]  # type: ignore
    confidence = float(probabilities[predicted_class])
    sentiment = "Positive" if predicted_class == 1 else "Negative"
    
    # 3. Buscar reseñas similares
    distances, indices = _faiss_index.search(embedding, 3)  # type: ignore
    
    similar_reviews = []
    for i, idx in enumerate(indices[0]):
        if idx < 0:
            continue
        
        text = _metadata["texts"][idx]  # type: ignore
        label = _metadata["labels"][idx]  # type: ignore
        score = float(distances[0][i])
        
        # Truncar texto si es muy largo
        if len(text) > 200:
            text = text[:200] + "..."
        
        similar_reviews.append(SimilarReview(
            text=text,
            sentiment="Positive" if label == 1 else "Negative",
            score=score
        ))
    
    return SentimentResponse(
        sentiment=sentiment,
        confidence=confidence,
        similar_reviews=similar_reviews
    )


# =============================================================================
# Funciones de entrenamiento (usadas por data_prep.py)
# =============================================================================

def create_embeddings(texts: list[str]) -> np.ndarray:
    """Genera embeddings normalizados para una lista de textos."""
    embedder = SentenceTransformer(MODEL_NAME)
    embeddings = embedder.encode(texts, show_progress_bar=False)
    faiss.normalize_L2(embeddings)
    return embeddings


def train_classifier(embeddings: np.ndarray, labels: list[int]) -> LogisticRegression:
    """Entrena un clasificador de regresión logística."""
    print("🎓 Entrenando clasificador...")
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(embeddings, labels)
    return model


def build_vector_index(embeddings: np.ndarray, dimension: int = 384) -> faiss.Index:
    """Construye un índice FAISS para búsqueda vectorial."""
    print("🔍 Construyendo índice FAISS...")
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)
    return index


def save_classifier(model: LogisticRegression, path: str) -> None:
    """Guarda el clasificador en disco."""
    joblib.dump(model, path)
    print(f"💾 Clasificador guardado en {path}")


def save_vector_index(index: faiss.Index, path: str) -> None:
    """Guarda el índice FAISS en disco."""
    faiss.write_index(index, path)
    print(f"💾 Índice FAISS guardado en {path}")


def save_metadata(texts: list[str], labels: list[int], path: str) -> None:
    """Guarda metadatos en disco."""
    with open(path, "wb") as f:
        pickle.dump({"texts": texts, "labels": labels}, f)
    print(f"💾 Metadatos guardados en {path}")
