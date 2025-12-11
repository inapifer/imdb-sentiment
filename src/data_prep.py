import os
import time
import joblib
import numpy as np
import pandas as pd
import faiss
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
import json
import pickle

# Configuration
ARTIFACTS_DIR = "artifacts"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATASET_SIZE = 10000
RANDOM_STATE = 42

def main():
    print("🚀 Starting Data Preparation...")
    start_time = time.time()

    # Ensure artifacts directory exists
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)

    # 1. Load Dataset
    print(f"📦 Loading IMDB dataset...")
    dataset = load_dataset("imdb")
    
    # Train set: 5000 samples
    train_df = pd.DataFrame(dataset['train']).sample(n=DATASET_SIZE, random_state=RANDOM_STATE)
    
    # Test set: 1000 samples (for honest evaluation)
    test_df = pd.DataFrame(dataset['test']).sample(n=1000, random_state=RANDOM_STATE)
    
    # Keep track of metadata for retrieval (only from train set, which is our "knowledge base")
    train_texts = train_df['text'].tolist()
    train_labels = train_df['label'].tolist()
    
    test_texts = test_df['text'].tolist()
    test_labels = test_df['label'].tolist()
    
    print(f"✅ Datasets loaded. Train: {train_df.shape}, Test: {test_df.shape}")

    # 2. Generate Embeddings
    print(f"🧠 Loading Embedding Model: {MODEL_NAME}...")
    embedding_model = SentenceTransformer(MODEL_NAME)
    
    print("⚡ Generating embeddings for Training set...")
    train_embeddings = embedding_model.encode(train_texts, show_progress_bar=True)
    faiss.normalize_L2(train_embeddings)
    
    print("⚡ Generating embeddings for Test set...")
    test_embeddings = embedding_model.encode(test_texts, show_progress_bar=True)
    faiss.normalize_L2(test_embeddings)

    # 3. Train Classifier
    print("🎓 Training Logistic Regression Classifier...")
    clf = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    clf.fit(train_embeddings, train_labels)
    
    # Evaluation on TEST set (Unseen data)
    print("📊 Test Set Performance (Unseen Data):")
    test_preds = clf.predict(test_embeddings)
    print(classification_report(test_labels, test_preds))

    # Save Metrics (based on Test set)
    report = classification_report(test_labels, test_preds, output_dict=True)
    with open(os.path.join(ARTIFACTS_DIR, "metrics.json"), "w") as f:
        json.dump(report, f, indent=2)

    # 4. Build FAISS Index (Only with Train data)
    print("🔍 Building FAISS Index (Knowledge Base)...")
    d = train_embeddings.shape[1]
    index = faiss.IndexFlatIP(d) 
    index.add(train_embeddings)
    
    print(f"✅ FAISS Index built with {index.ntotal} vectors.")

    # 5. Save Artifacts
    print("💾 Saving artifacts...")
    
    # Save Classifier
    joblib.dump(clf, os.path.join(ARTIFACTS_DIR, "sentiment_model.joblib"))
    
    # Save FAISS Index
    faiss.write_index(index, os.path.join(ARTIFACTS_DIR, "vector_store.faiss"))
    
    # Save Metadata (Texts and Labels from Train set)
    metadata = {
        "texts": train_texts,
        "labels": train_labels
    }
    with open(os.path.join(ARTIFACTS_DIR, "metadata.pkl"), "wb") as f:
        pickle.dump(metadata, f)

    elapsed = time.time() - start_time
    print(f"🎉 Data Preparation Complete in {elapsed:.2f} seconds!")
    print(f"📂 Artifacts saved in '{ARTIFACTS_DIR}/'")

if __name__ == "__main__":
    main()
