"""
Script de Pruebas para la API de IMDB Sentiment Analysis
Ejecutar con: uv run python src/test_api.py

=== EJEMPLOS CON CURL ===

# 1. Health Check
curl http://localhost:8000/health

# 2. Prediction (Reseña Positiva)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "This movie was absolutely fantastic! Great acting and amazing plot."}'

# 3. Prediction (Reseña Negativa)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Terrible movie. Waste of time and money."}'

# 4. Prediction con formato pretty (usando jq)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Amazing film with superb performances!"}' | jq .

# 5. Medir latencia con curl
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Great movie!"}' \
  -w "\n\nTime Total: %{time_total}s\n"

"""
import requests
import time
import sys
from typing import Dict, Any

# Configuration
API_URL = "http://localhost:8000"
PREDICT_ENDPOINT = f"{API_URL}/predict"
HEALTH_ENDPOINT = f"{API_URL}/health"

# Test Cases
TEST_REVIEWS = [
    {
        "name": "Positive Review",
        "text": "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged from start to finish. Highly recommend it to everyone!",
        "expected_sentiment": "Positive"
    },
    {
        "name": "Negative Review",
        "text": "Terrible movie. Waste of time and money. The acting was poor, the story made no sense, and I walked out halfway through.",
        "expected_sentiment": "Negative"
    },
    {
        "name": "Mixed Review (Edge Case)",
        "text": "The special effects were amazing, but unfortunately the story was quite weak and the characters were underdeveloped.",
        "expected_sentiment": None  # No clear expectation
    },
    {
        "name": "Short Positive",
        "text": "Great movie!",
        "expected_sentiment": "Positive"
    },
    {
        "name": "Short Negative",
        "text": "Awful.",
        "expected_sentiment": "Negative"
    }
]

def print_separator():
    print("\n" + "="*80 + "\n")

def check_health() -> bool:
    """Check if the API is healthy and ready."""
    try:
        response = requests.get(HEALTH_ENDPOINT, timeout=5)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Health Check: {data}")
            return data.get("models_loaded", False)
        else:
            print(f"❌ Health Check Failed: Status {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to API: {e}")
        return False

def test_prediction(review_text: str, test_name: str, expected_sentiment: str | None = None):
    """Test a single prediction."""
    print(f"📝 Testing: {test_name}")
    print(f"Review: {review_text[:100]}...")
    
    # Measure latency
    start_time = time.time()
    
    try:
        response = requests.post(
            PREDICT_ENDPOINT,
            json={"review_text": review_text},
            timeout=10
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        if response.status_code == 200:
            data = response.json()
            sentiment = data.get("sentiment")
            confidence = data.get("confidence")
            similar_reviews = data.get("similar_reviews", [])
            
            # Display results
            print(f"\n✅ Prediction: {sentiment} (Confidence: {confidence:.2%})")
            print(f"⏱️  Latency: {latency_ms:.2f} ms")
            
            # Check expectation
            if expected_sentiment and sentiment != expected_sentiment:
                print(f"⚠️  Warning: Expected {expected_sentiment}, got {sentiment}")
            
            # Display similar reviews
            print(f"\n🔍 Similar Reviews ({len(similar_reviews)}):")
            for i, sim_review in enumerate(similar_reviews, 1):
                print(f"  {i}. [{sim_review['sentiment']}] (Score: {sim_review['score']:.4f})")
                print(f"     {sim_review['text'][:100]}...")
            
            return {
                "success": True,
                "latency_ms": latency_ms,
                "sentiment": sentiment,
                "confidence": confidence
            }
        else:
            print(f"❌ Request Failed: Status {response.status_code}")
            print(f"   Response: {response.text}")
            return {"success": False, "error": response.text}
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Request Error: {e}")
        return {"success": False, "error": str(e)}

def run_benchmark():
    """Run multiple predictions to measure average performance."""
    print("\n🏃 Running Benchmark (10 predictions)...")
    latencies = []
    
    benchmark_text = "This is an excellent movie with great performances."
    
    for _ in range(10):
        start = time.time()
        try:
            response = requests.post(
                PREDICT_ENDPOINT,
                json={"review_text": benchmark_text},
                timeout=10
            )
            if response.status_code == 200:
                latencies.append((time.time() - start) * 1000)
        except requests.exceptions.RequestException:
            pass
    
    if latencies:
        avg_latency = sum(latencies) / len(latencies)
        p99_latency = sorted(latencies)[int(len(latencies) * 0.99)]
        min_latency = min(latencies)
        max_latency = max(latencies)
        
        print("\n📊 Benchmark Results:")
        print(f"   Average Latency: {avg_latency:.2f} ms")
        print(f"   Min Latency: {min_latency:.2f} ms")
        print(f"   Max Latency: {max_latency:.2f} ms")
        print(f"   P99 Latency: {p99_latency:.2f} ms")
        
        if p99_latency < 50:
            print("   ✅ Performance Target Met (< 50ms)")
        else:
            print(f"   ⚠️  Performance Target Not Met (P99: {p99_latency:.2f}ms > 50ms)")
        
        return {"avg": avg_latency, "p99": p99_latency}
    else:
        print("❌ Benchmark failed")
        return None

def main():
    print("🚀 Starting API Tests for IMDB Sentiment Analysis")
    print_separator()
    
    # 1. Health Check
    print("1️⃣  Checking API Health...")
    if not check_health():
        print("\n⛔ API is not ready. Make sure it's running with:")
        print("   uv run uvicorn src.api:app --reload")
        sys.exit(1)
    
    print_separator()
    
    # 2. Run Test Cases
    print("2️⃣  Running Test Cases...")
    results = []
    
    for test in TEST_REVIEWS:
        result = test_prediction(
            review_text=test["text"],
            test_name=test["name"],
            expected_sentiment=test.get("expected_sentiment")
        )
        results.append(result)
        print_separator()
    
    # 3. Run Benchmark
    print("3️⃣  Performance Benchmark")
    benchmark_results = run_benchmark()
    print_separator()
    
    # 4. Summary
    print("📋 Test Summary")
    successful_tests = sum(1 for r in results if r.get("success"))
    total_tests = len(results)
    
    print(f"   Tests Passed: {successful_tests}/{total_tests}")
    
    if benchmark_results:
        print(f"   Average Latency: {benchmark_results['avg']:.2f} ms")
        print(f"   P99 Latency: {benchmark_results['p99']:.2f} ms")
    
    if successful_tests == total_tests and benchmark_results and benchmark_results['p99'] < 50:
        print("\n🎉 All Tests Passed! API is working correctly.")
        return 0
    else:
        print("\n⚠️  Some tests failed or performance target not met.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
