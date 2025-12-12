"""
Tests para el endpoint de predicción de sentimiento
"""
import pytest


class TestPredictEndpointBasics:
    """Tests básicos del endpoint de predicción."""
    
    @pytest.mark.asyncio
    async def test_predict_endpoint_returns_200_with_valid_input(self, client, positive_review):
        """Test que el endpoint retorna 200 con input válido."""
        response = await client.post("/predict", json={"review_text": positive_review})
        assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_predict_endpoint_returns_correct_structure(self, client, positive_review):
        """Test que la respuesta tiene la estructura correcta."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        assert "sentiment" in data
        assert "confidence" in data
        assert "similar_reviews" in data
    
    @pytest.mark.asyncio
    async def test_predict_endpoint_sentiment_is_valid(self, client, positive_review):
        """Test que el sentimiento es uno de los valores válidos."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        assert data["sentiment"] in ["Positive", "Negative"]
    
    @pytest.mark.asyncio
    async def test_predict_endpoint_confidence_is_valid(self, client, positive_review):
        """Test que la confianza está en el rango [0, 1]."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        assert 0 <= data["confidence"] <= 1
    
    @pytest.mark.asyncio
    async def test_predict_endpoint_returns_similar_reviews(self, client, positive_review):
        """Test que retorna reseñas similares."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        assert isinstance(data["similar_reviews"], list)
        assert len(data["similar_reviews"]) > 0


class TestPredictEndpointSentimentAccuracy:
    """Tests de precisión de sentimiento."""
    
    @pytest.mark.asyncio
    async def test_positive_review_classified_as_positive(self, client, positive_review):
        """Test que una reseña claramente positiva se clasifica correctamente."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        assert data["sentiment"] == "Positive"
        assert data["confidence"] > 0.6
    
    @pytest.mark.asyncio
    async def test_negative_review_classified_as_negative(self, client, negative_review):
        """Test que una reseña claramente negativa se clasifica correctamente."""
        response = await client.post("/predict", json={"review_text": negative_review})
        data = response.json()
        
        assert data["sentiment"] == "Negative"
        assert data["confidence"] > 0.6
    
    @pytest.mark.asyncio
    async def test_short_positive_review(self, client, short_positive_review):
        """Test que una reseña positiva corta se clasifica correctamente."""
        response = await client.post("/predict", json={"review_text": short_positive_review})
        data = response.json()
        
        assert response.status_code == 200
        assert data["sentiment"] == "Positive"
    
    @pytest.mark.asyncio
    async def test_short_negative_review(self, client, short_negative_review):
        """Test que una reseña negativa corta se clasifica correctamente."""
        response = await client.post("/predict", json={"review_text": short_negative_review})
        data = response.json()
        
        assert response.status_code == 200
        assert data["sentiment"] == "Negative"
    
    @pytest.mark.asyncio
    async def test_multiple_exclamation_marks(self, client):
        """Test con múltiples signos de exclamación."""
        review = "Amazing!!! Best movie ever!!!"
        response = await client.post("/predict", json={"review_text": review})
        data = response.json()
        
        assert data["sentiment"] == "Positive"


class TestPredictEndpointSimilarReviews:
    """Tests de búsqueda de reseñas similares."""
    
    @pytest.mark.asyncio
    async def test_similar_reviews_structure(self, client, positive_review):
        """Test que las reseñas similares tienen la estructura correcta."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        for review in data["similar_reviews"]:
            assert "text" in review
            assert "sentiment" in review
            assert "score" in review
    
    @pytest.mark.asyncio
    async def test_similar_reviews_count(self, client, positive_review):
        """Test que retorna exactamente 3 reseñas similares."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        assert len(data["similar_reviews"]) == 3
    
    @pytest.mark.asyncio
    async def test_similar_reviews_have_valid_scores(self, client, positive_review):
        """Test que los scores de similitud son válidos."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        for review in data["similar_reviews"]:
            assert 0 <= review["score"] <= 1
    
    @pytest.mark.asyncio
    async def test_similar_reviews_are_ordered_by_score(self, client, positive_review):
        """Test que las reseñas similares están ordenadas por score."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        scores = [r["score"] for r in data["similar_reviews"]]
        assert scores == sorted(scores, reverse=True)
    
    @pytest.mark.asyncio
    async def test_similar_reviews_have_text(self, client, positive_review):
        """Test que las reseñas similares tienen texto."""
        response = await client.post("/predict", json={"review_text": positive_review})
        data = response.json()
        
        for review in data["similar_reviews"]:
            assert len(review["text"]) > 0


class TestPredictEndpointValidation:
    """Tests de validación de input."""
    
    @pytest.mark.asyncio
    async def test_empty_review_text_returns_422(self, client, empty_review):
        """Test que un texto vacío retorna error o se procesa."""
        response = await client.post("/predict", json={"review_text": empty_review})
        # Puede ser 200 (procesa vacío) o 422 (rechaza vacío)
        assert response.status_code in [200, 422]
    
    @pytest.mark.asyncio
    async def test_missing_review_text_returns_422(self, client):
        """Test que la falta de review_text retorna error."""
        response = await client.post("/predict", json={})
        assert response.status_code == 422
    
    @pytest.mark.asyncio
    async def test_null_review_text_returns_422(self, client):
        """Test que review_text null retorna error."""
        response = await client.post("/predict", json={"review_text": None})
        assert response.status_code == 422
    
    @pytest.mark.asyncio
    async def test_invalid_json_returns_422(self, client):
        """Test que JSON inválido retorna error."""
        response = await client.post(
            "/predict",
            content="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
    
    @pytest.mark.asyncio
    async def test_very_long_review(self, client, very_long_review):
        """Test que reseñas muy largas se procesan correctamente."""
        response = await client.post("/predict", json={"review_text": very_long_review})
        assert response.status_code == 200


class TestPredictEndpointPerformance:
    """Tests de performance."""
    
    @pytest.mark.asyncio
    async def test_prediction_latency(self, client, positive_review):
        """Test que la predicción es rápida (< 200ms)."""
        import time
        
        start = time.time()
        response = await client.post("/predict", json={"review_text": positive_review})
        elapsed = (time.time() - start) * 1000
        
        assert response.status_code == 200
        assert elapsed < 200, f"Predicción tomó {elapsed:.2f}ms, esperado < 200ms"
    
    @pytest.mark.asyncio
    async def test_multiple_predictions_are_consistent(self, client, positive_review):
        """Test que múltiples predicciones son consistentes."""
        responses = []
        for _ in range(3):
            response = await client.post("/predict", json={"review_text": positive_review})
            responses.append(response.json())
        
        # Todas deben tener el mismo sentimiento
        sentiments = [r["sentiment"] for r in responses]
        assert len(set(sentiments)) == 1


class TestPredictEndpointEdgeCases:
    """Tests de casos extremos."""
    
    @pytest.mark.asyncio
    async def test_review_with_only_spaces(self, client):
        """Test con reseña de solo espacios."""
        response = await client.post("/predict", json={"review_text": "   "})
        # Puede ser 200 o 422 dependiendo de la validación
        assert response.status_code in [200, 422]
    
    @pytest.mark.asyncio
    async def test_review_with_special_characters(self, client):
        """Test con caracteres especiales."""
        review = "Great movie!!! 😀🎬🍿 @#$%"
        response = await client.post("/predict", json={"review_text": review})
        assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_review_with_numbers(self, client):
        """Test con números."""
        review = "I give this movie 10/10. Best of 2024!"
        response = await client.post("/predict", json={"review_text": review})
        assert response.status_code == 200
        assert response.json()["sentiment"] == "Positive"
    
    @pytest.mark.asyncio
    async def test_review_in_uppercase(self, client):
        """Test con texto en mayúsculas."""
        review = "THIS MOVIE WAS AMAZING!!!"
        response = await client.post("/predict", json={"review_text": review})
        assert response.status_code == 200
        assert response.json()["sentiment"] == "Positive"
    
    @pytest.mark.asyncio
    async def test_review_with_html_tags(self, client):
        """Test con tags HTML."""
        review = "<b>Great</b> movie! <script>alert('test')</script>"
        response = await client.post("/predict", json={"review_text": review})
        assert response.status_code == 200
    
    @pytest.mark.asyncio
    async def test_mixed_sentiment_review(self, client, mixed_review):
        """Test con reseña de sentimiento mixto."""
        response = await client.post("/predict", json={"review_text": mixed_review})
        data = response.json()
        
        assert response.status_code == 200
        assert data["sentiment"] in ["Positive", "Negative"]
        # La confianza puede ser menor en reseñas mixtas
        assert 0 <= data["confidence"] <= 1
