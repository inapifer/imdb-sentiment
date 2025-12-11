import os
import time
import joblib
import faiss
import pickle
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# Configuration
ARTIFACTS_DIR = "artifacts"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Global variables for models
models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load models on startup and clean up on shutdown.
    This ensures models are loaded only once in memory.
    """
    print("🚀 Loading models...")
    start_time = time.time()
    
    try:
        # Load Classifier
        models["clf"] = joblib.load(os.path.join(ARTIFACTS_DIR, "sentiment_model.joblib"))
        
        # Load FAISS Index
        models["index"] = faiss.read_index(os.path.join(ARTIFACTS_DIR, "vector_store.faiss"))
        
        # Load Metadata
        with open(os.path.join(ARTIFACTS_DIR, "metadata.pkl"), "rb") as f:
            models["metadata"] = pickle.load(f)
            
        # Load Embedding Model
        models["embedding_model"] = SentenceTransformer(MODEL_NAME)
        
        elapsed = time.time() - start_time
        print(f"✅ Models loaded in {elapsed:.2f} seconds.")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        # We don't raise here to allow the app to start, but endpoints will fail
        # Ideally we might want to crash if models are critical
        
    yield
    
    # Clean up on shutdown
    models.clear()
    print("🛑 Models unloaded.")

app = FastAPI(title="IMDB Sentiment Analysis API", lifespan=lifespan)

class ReviewRequest(BaseModel):
    review_text: str

class SimilarReview(BaseModel):
    text: str
    sentiment: str
    score: float

class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    similar_reviews: list[SimilarReview]

@app.post("/predict", response_model=SentimentResponse)
async def predict_sentiment(request: ReviewRequest):
    if not models.get("clf"):
        raise HTTPException(status_code=503, detail="Models not initialized properly")
    
    text = request.review_text
    
    # 1. Generate Embedding
    embedding = models["embedding_model"].encode([text])
    faiss.normalize_L2(embedding)
    
    # 2. Predict Sentiment
    clf = models["clf"]
    prediction = clf.predict(embedding)[0]
    proba = clf.predict_proba(embedding)[0]
    
    sentiment_label = "Positive" if prediction == 1 else "Negative"
    confidence = float(proba[prediction])
    
    # 3. Retrieve Similar Reviews
    k = 3
    index = models["index"]
    D, I = index.search(embedding, k)
    
    similar_reviews: list[SimilarReview] = []
    metadata = models["metadata"]
    
    for i, idx in enumerate(I[0]):
        sim_score = float(D[0][i])
        if idx < 0: continue # Should not happen with IndexFlatIP
            
        retrieved_text = metadata["texts"][idx] or ""
        retrieved_label_int = metadata["labels"][idx]
        retrieved_label = "Positive" if retrieved_label_int == 1 else "Negative"
        
        # Truncate text for cleaner response
        truncated_text = retrieved_text[:200] + "..." if len(retrieved_text) > 200 else retrieved_text
        
        similar_reviews.append(SimilarReview(
            text=truncated_text,
            sentiment=retrieved_label,
            score=sim_score
        ))
        
    return SentimentResponse(
        sentiment=sentiment_label,
        confidence=confidence,
        similar_reviews=similar_reviews
    )

@app.get("/health")
async def health_check() -> dict[str, str | bool]:
    return {"status": "healthy", "models_loaded": "clf" in models}
