"""Script de prueba manual para verificar los artefactos entrenados."""
import os
import pickle

import faiss
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer

# Configuración
ARTIFACTS_DIR = "artifacts"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def test_artifacts() -> None:
    """Prueba los artefactos: clasificador, índice FAISS y metadatos."""
    print("🧪 Verificando Artefactos...\n")

    # Rutas de los artefactos
    classifier_path = os.path.join(ARTIFACTS_DIR, "sentiment_model.joblib")
    vector_index_path = os.path.join(ARTIFACTS_DIR, "vector_store.faiss")
    metadata_path = os.path.join(ARTIFACTS_DIR, "metadata.pkl")

    # Verificar existencia
    artifact_paths = [classifier_path, vector_index_path, metadata_path]
    if not all(os.path.exists(path) for path in artifact_paths):
        print("❌ Faltan artefactos. Ejecuta primero: uv run python -m src.data_prep")
        return

    # Cargar artefactos
    sentiment_classifier = joblib.load(classifier_path)  # LogisticRegression
    vector_index = faiss.read_index(vector_index_path)    # FAISS Index
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)  # {"texts": [...], "labels": [...]}

    embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    # Texto de prueba
    test_review = "I tried to stay until the end, but this was too much for me"
    print(f"📝 Reseña de prueba: '{test_review}'")

    # 1. Generar embedding normalizado
    review_embedding = embedding_model.encode([test_review])
    faiss.normalize_L2(review_embedding)

    # 2. Predecir sentimiento
    predicted_class = sentiment_classifier.predict(review_embedding)[0]
    class_probabilities = sentiment_classifier.predict_proba(review_embedding)[0]
    
    sentiment_label = "Positive" if predicted_class == 1 else "Negative"
    confidence_score = class_probabilities[predicted_class]

    print(f"🔮 Predicción: {sentiment_label} (Confianza: {confidence_score:.2%})")

    # 3. Buscar reseñas similares
    num_similar = 3
    similarity_scores, similar_indices = vector_index.search(review_embedding, num_similar)

    print(f"\n🔍 Top {num_similar} Reseñas Similares:")
    for rank, idx in enumerate(similar_indices[0], start=1):
        score = similarity_scores[0][rank - 1]
        similar_text = metadata["texts"][idx]
        similar_label = "Positive" if metadata["labels"][idx] == 1 else "Negative"
        
        # Truncar texto para mejor visualización
        truncated_text = similar_text[:100] + "..." if len(similar_text) > 100 else similar_text
        print(f"   {rank}. [{similar_label}] Score: {score:.4f}")
        print(f"      {truncated_text}\n")


if __name__ == "__main__":
    test_artifacts()
