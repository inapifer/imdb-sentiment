"""
Tests para el endpoint de health check
"""
import pytest


@pytest.mark.asyncio
async def test_health_endpoint_returns_200(client):
    """Test que el endpoint de health retorna status 200."""
    response = await client.get("/health")
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_health_endpoint_returns_correct_structure(client):
    """Test que el endpoint de health retorna la estructura correcta."""
    response = await client.get("/health")
    data = response.json()
    
    assert "status" in data
    assert "models_loaded" in data


@pytest.mark.asyncio
async def test_health_endpoint_models_loaded(client):
    """Test que los modelos están cargados."""
    response = await client.get("/health")
    data = response.json()
    
    assert data["status"] == "healthy"
    assert data["models_loaded"] is True


@pytest.mark.asyncio
async def test_health_endpoint_is_fast(client):
    """Test que el health check responde rápido (< 100ms)."""
    import time
    
    start = time.time()
    response = await client.get("/health")
    elapsed = (time.time() - start) * 1000
    
    assert response.status_code == 200
    assert elapsed < 100, f"Health check tomó {elapsed:.2f}ms, esperado < 100ms"
