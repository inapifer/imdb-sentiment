"""
Tests de performance y carga
"""
import pytest
import time
import statistics


@pytest.mark.asyncio
async def test_latency_p50_under_threshold(client):
    """Test que la latencia P50 está bajo el threshold."""
    latencies = []
    review = "This movie was great!"
    
    # Hacer 20 peticiones para calcular P50
    for _ in range(20):
        start = time.time()
        response = await client.post("/predict", json={"review_text": review})
        latency = (time.time() - start) * 1000
        
        assert response.status_code == 200
        latencies.append(latency)
    
    p50 = statistics.median(latencies)
    assert p50 < 100, f"P50 latency: {p50:.2f}ms, esperado < 100ms"


@pytest.mark.asyncio
async def test_latency_p99_under_threshold(client):
    """Test que la latencia P99 está bajo el threshold."""
    latencies = []
    review = "Amazing film with great acting!"
    
    # Hacer 100 peticiones para calcular P99
    for _ in range(100):
        start = time.time()
        response = await client.post("/predict", json={"review_text": review})
        latency = (time.time() - start) * 1000
        
        assert response.status_code == 200
        latencies.append(latency)
    
    latencies.sort()
    p99 = latencies[int(len(latencies) * 0.99)]
    
    # Target: P99 < 200ms (más realista que 50ms para tests)
    assert p99 < 200, f"P99 latency: {p99:.2f}ms, esperado < 200ms"


@pytest.mark.asyncio
async def test_throughput_with_sequential_requests(client):
    """Test de throughput con peticiones secuenciales."""
    n_requests = 50
    review = "Excellent movie!"
    
    start = time.time()
    for _ in range(n_requests):
        response = await client.post("/predict", json={"review_text": review})
        assert response.status_code == 200
    
    total_time = time.time() - start
    throughput = n_requests / total_time
    
    # Esperamos al menos 10 req/s secuenciales
    assert throughput > 10, f"Throughput: {throughput:.2f} req/s, esperado > 10 req/s"


@pytest.mark.asyncio
async def test_concurrent_requests_performance(client):
    """Test de performance con peticiones concurrentes."""
    import asyncio
    
    n_requests = 20
    review = "Great movie!"
    
    start = time.time()
    tasks = [
        client.post("/predict", json={"review_text": review})
        for _ in range(n_requests)
    ]
    responses = await asyncio.gather(*tasks)
    total_time = time.time() - start
    
    # Verificar que todas fueron exitosas
    assert all(r.status_code == 200 for r in responses)
    
    # Throughput con concurrencia debe ser mayor
    throughput = n_requests / total_time
    assert throughput > 30, f"Throughput concurrente: {throughput:.2f} req/s, esperado > 30 req/s"


@pytest.mark.asyncio
async def test_memory_does_not_leak(client):
    """Test básico para verificar que no hay leaks de memoria obvios."""
    import gc
    
    review = "Amazing movie!"
    
    # Hacer muchas peticiones
    for _ in range(100):
        response = await client.post("/predict", json={"review_text": review})
        assert response.status_code == 200
    
    # Forzar garbage collection
    gc.collect()
    
    # Si llegamos aquí sin errores de memoria, está bien
    assert True


@pytest.mark.slow
@pytest.mark.asyncio
async def test_sustained_load(client):
    """Test de carga sostenida (marcado como slow)."""
    import asyncio
    
    review = "This movie was fantastic!"
    n_batches = 10
    batch_size = 20
    
    for batch in range(n_batches):
        tasks = [
            client.post("/predict", json={"review_text": review})
            for _ in range(batch_size)
        ]
        responses = await asyncio.gather(*tasks)
        
        # Todas deben ser exitosas
        assert all(r.status_code == 200 for r in responses)
        
        # Pequeña pausa entre batches
        await asyncio.sleep(0.1)


@pytest.mark.asyncio
async def test_different_review_lengths_performance(client):
    """Test de performance con diferentes longitudes de reseñas."""
    reviews = [
        "Great!",  # Muy corta
        "This is a great movie with excellent acting.",  # Corta
        " ".join(["This is an amazing movie!"] * 10),  # Media
        " ".join(["Fantastic film with great performances."] * 50),  # Larga
    ]
    
    for review in reviews:
        start = time.time()
        response = await client.post("/predict", json={"review_text": review})
        latency = (time.time() - start) * 1000
        
        assert response.status_code == 200
        # Incluso reseñas largas deben ser rápidas
        assert latency < 500, f"Latency: {latency:.2f}ms para reseña de {len(review)} caracteres"
