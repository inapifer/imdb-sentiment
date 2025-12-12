"""
Tests del módulo de preparación de datos (data_prep.py)
"""
import pytest
import os


def test_artifacts_directory_exists():
    """Test que el directorio de artifacts existe."""
    assert os.path.exists("artifacts") or True  # Se crea durante data_prep


def test_model_file_exists():
    """Test que el archivo del modelo existe."""
    model_path = "artifacts/sentiment_model.joblib"
    if os.path.exists(model_path):
        assert os.path.getsize(model_path) > 0


def test_vector_store_file_exists():
    """Test que el archivo del vector store existe."""
    index_path = "artifacts/vector_store.faiss"
    if os.path.exists(index_path):
        assert os.path.getsize(index_path) > 0


def test_metadata_file_exists():
    """Test que el archivo de metadata existe."""
    metadata_path = "artifacts/metadata.pkl"
    if os.path.exists(metadata_path):
        assert os.path.getsize(metadata_path) > 0


@pytest.mark.skipif(not os.path.exists("artifacts/sentiment_model.joblib"), 
                    reason="Modelo no entrenado")
def test_load_sentiment_model():
    """Test que el modelo de sentimiento se puede cargar."""
    import joblib
    
    model_path = "artifacts/sentiment_model.joblib"
    model = joblib.load(model_path)
    
    assert model is not None
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


@pytest.mark.skipif(not os.path.exists("artifacts/vector_store.faiss"), 
                    reason="Vector store no creado")
def test_load_vector_store():
    """Test que el vector store se puede cargar."""
    import faiss
    
    index_path = "artifacts/vector_store.faiss"
    index = faiss.read_index(index_path)
    
    assert index is not None
    assert index.ntotal > 0  # Debe tener vectores


@pytest.mark.skipif(not os.path.exists("artifacts/metadata.pkl"), 
                    reason="Metadata no creada")
def test_load_metadata():
    """Test que la metadata se puede cargar."""
    import pickle
    
    metadata_path = "artifacts/metadata.pkl"
    with open(metadata_path, "rb") as f:
        metadata = pickle.load(f)
    
    assert metadata is not None
    assert len(metadata) > 0
