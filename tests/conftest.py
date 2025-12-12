"""Configuración de pytest y fixtures compartidos."""
import asyncio
import os

import pytest
from httpx import ASGITransport, AsyncClient

from src.api import app, _sentiment_service
from src.config import ARTIFACTS_DIR
from src.services import SentimentAnalysisService


@pytest.fixture(scope="session", autouse=True)
def load_models_for_tests():
    """Cargar modelos una sola vez antes de todos los tests."""
    print("\n🚀 Cargando modelos para tests...")
    
    if not os.path.exists(ARTIFACTS_DIR):
        pytest.skip("Artifacts no encontrados. Ejecuta: uv run python -m src.data_prep")
    
    # Inicializar el servicio global de la API
    import src.api as api_module
    api_module._sentiment_service = SentimentAnalysisService()
    api_module._sentiment_service.load_models()
    
    if not api_module._sentiment_service.is_ready:
        pytest.skip("Error cargando modelos. Ejecuta: uv run python -m src.data_prep")
    
    print("✅ Modelos cargados exitosamente\n")
    yield


@pytest.fixture(scope="session")
def event_loop():
    """Crear event loop para toda la sesión de tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def client():
    """Cliente HTTP async para tests de API."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@pytest.fixture
def positive_review():
    """Fixture con reseña positiva de ejemplo."""
    return "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged from start to finish."


@pytest.fixture
def negative_review():
    """Fixture con reseña negativa de ejemplo."""
    return "Terrible movie. Complete waste of time and money. The acting was poor and the story made no sense."


@pytest.fixture
def short_positive_review():
    """Fixture con reseña positiva corta."""
    return "Amazing film!"


@pytest.fixture
def short_negative_review():
    """Fixture con reseña negativa corta."""
    return "Awful."


@pytest.fixture
def mixed_review():
    """Fixture con reseña mixta."""
    return "The special effects were amazing, but the story was quite weak and the characters were underdeveloped."


@pytest.fixture
def empty_review():
    """Fixture con reseña vacía."""
    return ""


@pytest.fixture
def very_long_review():
    """Fixture con reseña muy larga."""
    return " ".join(["This is an amazing movie!"] * 100)
