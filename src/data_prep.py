"""Entrenamiento del modelo de sentimiento."""
import json
import os
import time

import pandas as pd
from datasets import load_dataset
from sklearn.metrics import classification_report

from src.config import (
    ARTIFACTS_DIR,
    DATASET_SIZE,
    EMBEDDING_DIM,
    METADATA_PATH,
    METRICS_PATH,
    RANDOM_STATE,
    SENTIMENT_MODEL_PATH,
    VECTOR_STORE_PATH,
)
from src.services import (
    build_vector_index,
    create_embeddings,
    save_classifier,
    save_metadata,
    save_vector_index,
    train_classifier,
)


def main() -> None:
    """Pipeline de preparación de datos y entrenamiento."""
    print("🚀 Iniciando entrenamiento...")
    start_time = time.time()

    # Crear directorio de artefactos
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # 1. Cargar datos
    print("📦 Cargando dataset IMDB...")
    dataset = load_dataset("imdb")
    
    train_df = pd.DataFrame(dataset["train"]).sample(n=DATASET_SIZE, random_state=RANDOM_STATE)
    test_df = pd.DataFrame(dataset["test"]).sample(n=1000, random_state=RANDOM_STATE)
    
    print(f"✅ Datasets cargados. Train: {train_df.shape}, Test: {test_df.shape}")
    
    train_texts = train_df["text"].tolist()
    train_labels = train_df["label"].tolist()
    test_texts = test_df["text"].tolist()
    test_labels = test_df["label"].tolist()

    # 2. Generar embeddings
    print("⚡ Generando embeddings para training set...")
    train_embeddings = create_embeddings(train_texts)
    
    print("⚡ Generando embeddings para test set...")
    test_embeddings = create_embeddings(test_texts)

    # 3. Entrenar clasificador
    classifier = train_classifier(train_embeddings, train_labels)

    # 4. Evaluar
    print("📊 Evaluando en test set...")
    test_preds = []
    for i in range(len(test_embeddings)):
        pred = int(classifier.predict(test_embeddings[i].reshape(1, -1))[0])
        test_preds.append(pred)

    print(classification_report(test_labels, test_preds))
    
    # Guardar métricas
    report = classification_report(test_labels, test_preds, output_dict=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    # 5. Construir índice vectorial
    vector_index = build_vector_index(train_embeddings, EMBEDDING_DIM)

    # 6. Guardar artefactos
    save_classifier(classifier, SENTIMENT_MODEL_PATH)
    save_vector_index(vector_index, VECTOR_STORE_PATH)
    save_metadata(train_texts, train_labels, METADATA_PATH)

    elapsed = time.time() - start_time
    print(f"🎉 Entrenamiento completado en {elapsed:.2f} segundos!")


if __name__ == "__main__":
    main()
