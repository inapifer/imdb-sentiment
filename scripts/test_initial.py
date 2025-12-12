import os
import joblib
import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer

ARTIFACTS_DIR = "artifacts"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def test_artifacts():
    print("🧪 Testing Artifacts...")
    
    # Load paths
    model_path = os.path.join(ARTIFACTS_DIR, "sentiment_model.joblib")
    index_path = os.path.join(ARTIFACTS_DIR, "vector_store.faiss")
    metadata_path = os.path.join(ARTIFACTS_DIR, "metadata.pkl")
    
    if not all(os.path.exists(p) for p in [model_path, index_path, metadata_path]):
        print("❌ Missing artifacts!")
        return

    # Load everything
    clf = joblib.load(model_path)
    index = faiss.read_index(index_path)
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)
    
    embedding_model = SentenceTransformer(MODEL_NAME)
    
    # Test Input
    test_text = "I try to stay until the end, but this was too much for me, I could not stay there"
    print(f"\n📝 Test Input: '{test_text}'")
    
    # 1. Embed
    embedding = embedding_model.encode([test_text])
    faiss.normalize_L2(embedding)
    
    # 2. Predict Sentiment
    prediction = clf.predict(embedding)[0]
    proba = clf.predict_proba(embedding)[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    confidence = proba[prediction]
    
    print(f"🔮 Prediction: {sentiment} (Confidence: {confidence:.4f})")
    
    # 3. Search Similar
    k = 3
    D, I = index.search(embedding, k)
    
    print(f"\n🔍 Top {k} Similar Reviews:")
    for i, idx in enumerate(I[0]):
        sim_score = D[0][i]
        retrieved_text = metadata["texts"][idx]
        retrieved_label = "Positive" if metadata["labels"][idx] == 1 else "Negative"
        print(f"   {i+1}. [Score: {sim_score:.4f}] ({retrieved_label}) {retrieved_text[:100]}...")

if __name__ == "__main__":
    test_artifacts()
