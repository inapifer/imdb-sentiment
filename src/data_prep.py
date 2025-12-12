import json
import os
import time
from typing import Any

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
    FaissVectorStore,
    MetadataManager,
    SentenceTransformerEmbedder,
    SklearnClassifier,
)


def load_and_split_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads and splits the IMDB dataset."""
    print("📦 Loading IMDB dataset...")
    dataset: Any = load_dataset("imdb")

    train_df: pd.DataFrame = pd.DataFrame(dataset["train"]).sample(
        n=DATASET_SIZE, random_state=RANDOM_STATE
    )
    test_df: pd.DataFrame = pd.DataFrame(dataset["test"]).sample(n=1000, random_state=RANDOM_STATE)
    
    print(f"✅ Datasets loaded. Train: {train_df.shape}, Test: {test_df.shape}")
    return train_df, test_df


def main() -> None:
    """Main pipeline execution."""
    print("🚀 Starting Data Preparation Pipeline...")
    start_time: float = time.time()

    # Ensure artifacts directory exists
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # 1. Load Data
    train_df, test_df = load_and_split_data()
    train_texts: list[str] = train_df["text"].tolist()
    train_labels: list[int] = train_df["label"].tolist()
    test_texts: list[str] = test_df["text"].tolist()
    test_labels: list[int] = test_df["label"].tolist()

    # 2. Initialize Services
    embedder = SentenceTransformerEmbedder()
    classifier = SklearnClassifier()
    vector_store = FaissVectorStore(dimension=EMBEDDING_DIM)
    metadata_manager = MetadataManager()

    # 3. Generate Embeddings
    print("⚡ Generating embeddings for Training set...")
    train_embeddings = embedder.encode(train_texts)
    
    print("⚡ Generating embeddings for Test set...")
    test_embeddings = embedder.encode(test_texts)

    # 4. Train Classifier
    classifier.train(train_embeddings, train_labels)

    # 5. Evaluate
    print("📊 Test Set Performance (Unseen Data):")
    
    test_preds = []
    for i in range(len(test_embeddings)):
        # Reshape for single prediction
        emb = test_embeddings[i].reshape(1, -1)
        pred, _ = classifier.predict(emb)
        test_preds.append(pred)

    print(classification_report(test_labels, test_preds))
    
    # Save Metrics
    report_raw = classification_report(test_labels, test_preds, output_dict=True)
    report: dict[str, Any] = report_raw if isinstance(report_raw, dict) else {}
    with open(METRICS_PATH, "w") as f:
        json.dump(report, f, indent=2)

    # 6. Build Vector Store
    vector_store.build(train_embeddings)

    # 7. Save Artifacts
    classifier.save(SENTIMENT_MODEL_PATH)
    vector_store.save(VECTOR_STORE_PATH)
    
    metadata_manager.set_data(train_texts, train_labels)
    metadata_manager.save(METADATA_PATH)

    elapsed: float = time.time() - start_time
    print(f"🎉 Data Preparation Complete in {elapsed:.2f} seconds!")


if __name__ == "__main__":
    main()
