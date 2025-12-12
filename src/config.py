import os

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

# Model Configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DATASET_SIZE = 10000
RANDOM_STATE = 42
EMBEDDING_DIM = 384  # Dimension for all-MiniLM-L6-v2

# Artifact Paths
SENTIMENT_MODEL_PATH = os.path.join(ARTIFACTS_DIR, "sentiment_model.joblib")
VECTOR_STORE_PATH = os.path.join(ARTIFACTS_DIR, "vector_store.faiss")
METADATA_PATH = os.path.join(ARTIFACTS_DIR, "metadata.pkl")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "metrics.json")
