"""
Tests de integración end-to-end
"""
import pytest


@pytest.mark.asyncio
async def test_complete_workflow_positive(client):
    """Test del flujo completo con reseña positiva."""
    # 1. Verificar que la API está saludable
    health_response = await client.get("/health")
    assert health_response.status_code == 200
    
    # 2. Hacer predicción
    review = "This is an outstanding movie with excellent performances!"
    predict_response = await client.post("/predict", json={"review_text": review})
    
    assert predict_response.status_code == 200
    data = predict_response.json()
    
    # 3. Verificar resultados
    assert data["sentiment"] == "Positive"
    assert data["confidence"] > 0.5
    assert len(data["similar_reviews"]) == 3


@pytest.mark.asyncio
async def test_complete_workflow_negative(client):
    """Test del flujo completo con reseña negativa."""
    # 1. Verificar que la API está saludable
    health_response = await client.get("/health")
    assert health_response.status_code == 200
    
    # 2. Hacer predicción
    review = "Terrible movie, waste of time and money. Horrible acting."
    predict_response = await client.post("/predict", json={"review_text": review})
    
    assert predict_response.status_code == 200
    data = predict_response.json()
    
    # 3. Verificar resultados
    assert data["sentiment"] == "Negative"
    assert data["confidence"] > 0.5
    assert len(data["similar_reviews"]) == 3


@pytest.mark.asyncio
async def test_sequential_predictions(client):
    """Test de múltiples predicciones secuenciales."""
    reviews = [
        ("Amazing movie!", "Positive"),
        ("Terrible film.", "Negative"),
        ("Best movie ever!", "Positive"),
        ("Worst acting I've seen.", "Negative"),
    ]
    
    for review_text, expected_sentiment in reviews:
        response = await client.post("/predict", json={"review_text": review_text})
        assert response.status_code == 200
        
        data = response.json()
        assert data["sentiment"] == expected_sentiment


@pytest.mark.asyncio
async def test_api_handles_concurrent_requests(client):
    """Test que la API maneja peticiones concurrentes."""
    import asyncio
    
    review = "Great movie!"
    
    # Crear 10 peticiones concurrentes
    tasks = [
        client.post("/predict", json={"review_text": review})
        for _ in range(10)
    ]
    
    responses = await asyncio.gather(*tasks)
    
    # Todas deben ser exitosas
    for response in responses:
        assert response.status_code == 200
        data = response.json()
        assert data["sentiment"] == "Positive"


@pytest.mark.asyncio
async def test_similar_reviews_are_semantically_related(client):
    """Test que las reseñas similares son semánticamente relacionadas."""
    review = "The cinematography was breathtaking and the director's vision was clear."
    
    response = await client.post("/predict", json={"review_text": review})
    data = response.json()
    
    # Las reseñas similares deberían contener palabras relacionadas
    # Este es un test heurístico
    similar_texts = " ".join([r["text"].lower() for r in data["similar_reviews"]])
    
    # Al menos algunas reseñas similares deberían tener palabras relacionadas con cine
    movie_related_words = ["movie", "film", "director", "acting", "scene", "story", "plot"]
    assert any(word in similar_texts for word in movie_related_words)
