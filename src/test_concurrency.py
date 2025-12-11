"""
Test de Concurrencia y Asincronía para IMDB Sentiment API
Ejecutar con: uv run python src/test_concurrency.py
"""
import asyncio
import aiohttp
import time
import statistics
from typing import List, Dict, Any
import sys

# Configuration
API_URL = "http://localhost:8000"
PREDICT_ENDPOINT = f"{API_URL}/predict"

# Test review
TEST_REVIEW = "This movie was absolutely fantastic! Great acting and amazing plot."


async def make_request(session: aiohttp.ClientSession, review_text: str, request_id: int) -> Dict[str, Any]:
    """Hacer una petición asíncrona."""
    start_time = time.time()
    
    try:
        async with session.post(
            PREDICT_ENDPOINT,
            json={"review_text": review_text},
            timeout=aiohttp.ClientTimeout(total=30)
        ) as response:
            latency_ms = (time.time() - start_time) * 1000
            
            if response.status == 200:
                data = await response.json()
                return {
                    "success": True,
                    "request_id": request_id,
                    "latency_ms": latency_ms,
                    "sentiment": data.get("sentiment"),
                    "confidence": data.get("confidence")
                }
            else:
                return {
                    "success": False,
                    "request_id": request_id,
                    "latency_ms": latency_ms,
                    "error": f"Status {response.status}"
                }
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        return {
            "success": False,
            "request_id": request_id,
            "latency_ms": latency_ms,
            "error": str(e)
        }


async def run_concurrent_requests(n_requests: int, batch_size: int = None) -> List[Dict[str, Any]]:
    """
    Ejecutar N peticiones concurrentes.
    
    Args:
        n_requests: Número total de peticiones
        batch_size: Si se especifica, ejecutar en batches (para evitar saturar)
    """
    if batch_size is None:
        batch_size = n_requests
    
    results = []
    
    async with aiohttp.ClientSession() as session:
        # Ejecutar en batches si es necesario
        for batch_start in range(0, n_requests, batch_size):
            batch_end = min(batch_start + batch_size, n_requests)
            batch_requests = batch_end - batch_start
            
            print(f"🚀 Lanzando batch de {batch_requests} peticiones (IDs: {batch_start}-{batch_end-1})...")
            
            # Crear todas las tareas del batch
            tasks = [
                make_request(session, TEST_REVIEW, i)
                for i in range(batch_start, batch_end)
            ]
            
            # Ejecutar todas en paralelo y esperar
            batch_results = await asyncio.gather(*tasks)
            results.extend(batch_results)
            
            # Pequeña pausa entre batches si hay más
            if batch_end < n_requests:
                await asyncio.sleep(0.5)
    
    return results


def analyze_results(results: List[Dict[str, Any]], total_time: float):
    """Analizar y mostrar estadísticas de los resultados."""
    print("\n" + "="*80)
    print("📊 ANÁLISIS DE RESULTADOS")
    print("="*80 + "\n")
    
    # Básicas
    total = len(results)
    successful = sum(1 for r in results if r.get("success"))
    failed = total - successful
    
    print(f"Total de Peticiones: {total}")
    print(f"✅ Exitosas: {successful} ({successful/total*100:.1f}%)")
    print(f"❌ Fallidas: {failed} ({failed/total*100:.1f}%)")
    print(f"⏱️  Tiempo Total: {total_time:.2f}s")
    print(f"🔥 Throughput: {total/total_time:.2f} requests/sec")
    
    # Latencias (solo exitosas)
    latencies = [r["latency_ms"] for r in results if r.get("success")]
    
    if latencies:
        print("\n📈 LATENCIAS (requests exitosas):")
        print(f"   Promedio: {statistics.mean(latencies):.2f} ms")
        print(f"   Mediana: {statistics.median(latencies):.2f} ms")
        print(f"   Mínima: {min(latencies):.2f} ms")
        print(f"   Máxima: {max(latencies):.2f} ms")
        print(f"   Desv. Est.: {statistics.stdev(latencies):.2f} ms" if len(latencies) > 1 else "   Desv. Est.: N/A")
        
        # Percentiles
        sorted_latencies = sorted(latencies)
        p50 = sorted_latencies[int(len(sorted_latencies) * 0.50)]
        p90 = sorted_latencies[int(len(sorted_latencies) * 0.90)]
        p95 = sorted_latencies[int(len(sorted_latencies) * 0.95)]
        p99 = sorted_latencies[int(len(sorted_latencies) * 0.99)]
        
        print(f"\n   P50: {p50:.2f} ms")
        print(f"   P90: {p90:.2f} ms")
        print(f"   P95: {p95:.2f} ms")
        print(f"   P99: {p99:.2f} ms")
        
        # Validar target de performance
        if p99 < 50:
            print(f"\n   ✅ Target P99 < 50ms: CUMPLIDO ({p99:.2f}ms)")
        else:
            print(f"\n   ⚠️  Target P99 < 50ms: NO CUMPLIDO ({p99:.2f}ms)")
    
    # Errores
    if failed > 0:
        print("\n❌ ERRORES:")
        error_types = {}
        for r in results:
            if not r.get("success"):
                error = r.get("error", "Unknown")
                error_types[error] = error_types.get(error, 0) + 1
        
        for error, count in error_types.items():
            print(f"   - {error}: {count} veces")
    
    # Distribución de sentimientos
    sentiments = {}
    for r in results:
        if r.get("success"):
            sentiment = r.get("sentiment", "Unknown")
            sentiments[sentiment] = sentiments.get(sentiment, 0) + 1
    
    if sentiments:
        print("\n😊 DISTRIBUCIÓN DE SENTIMIENTOS:")
        for sentiment, count in sentiments.items():
            print(f"   {sentiment}: {count} ({count/successful*100:.1f}%)")


async def test_scenario_1():
    """Escenario 1: 10 peticiones concurrentes (warm-up)"""
    print("\n" + "="*80)
    print("🧪 ESCENARIO 1: Warm-up (10 peticiones concurrentes)")
    print("="*80)
    
    start = time.time()
    results = await run_concurrent_requests(10)
    total_time = time.time() - start
    
    analyze_results(results, total_time)


async def test_scenario_2():
    """Escenario 2: 50 peticiones concurrentes"""
    print("\n" + "="*80)
    print("🧪 ESCENARIO 2: Carga Media (50 peticiones concurrentes)")
    print("="*80)
    
    start = time.time()
    results = await run_concurrent_requests(50)
    total_time = time.time() - start
    
    analyze_results(results, total_time)


async def test_scenario_3():
    """Escenario 3: 100 peticiones en batches de 25"""
    print("\n" + "="*80)
    print("🧪 ESCENARIO 3: Carga Alta (100 peticiones en batches de 25)")
    print("="*80)
    
    start = time.time()
    results = await run_concurrent_requests(100, batch_size=25)
    total_time = time.time() - start
    
    analyze_results(results, total_time)


async def test_scenario_4():
    """Escenario 4: Stress test - 200 peticiones en batches de 50"""
    print("\n" + "="*80)
    print("🧪 ESCENARIO 4: Stress Test (200 peticiones en batches de 50)")
    print("="*80)
    print("⚠️  Esto puede tardar un poco y consumir recursos...")
    
    start = time.time()
    results = await run_concurrent_requests(200, batch_size=50)
    total_time = time.time() - start
    
    analyze_results(results, total_time)


async def test_mixed_reviews():
    """Escenario 5: Peticiones concurrentes con reseñas variadas"""
    print("\n" + "="*80)
    print("🧪 ESCENARIO 5: Reseñas Mixtas (30 peticiones variadas)")
    print("="*80)
    
    reviews = [
        "This movie was absolutely fantastic! Great acting and amazing plot.",
        "Terrible movie. Complete waste of time and money.",
        "Amazing film!",
        "Awful.",
        "The special effects were great but the story was weak.",
        "Best movie I've seen this year!",
        "Horrible experience from start to finish.",
        "Decent movie with some good moments.",
        "Outstanding performances by the entire cast.",
        "Not worth your time or money.",
    ]
    
    results = []
    start = time.time()
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        for i in range(30):
            review = reviews[i % len(reviews)]
            tasks.append(make_request(session, review, i))
        
        results = await asyncio.gather(*tasks)
    
    total_time = time.time() - start
    analyze_results(results, total_time)


async def main():
    """Ejecutar todos los tests de concurrencia."""
    print("🚀 TEST DE CONCURRENCIA Y ASINCRONÍA")
    print("="*80)
    print("Asegúrate de que la API esté corriendo en http://localhost:8000")
    print("="*80)
    
    # Verificar que la API esté disponible
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(f"{API_URL}/health", timeout=aiohttp.ClientTimeout(total=5)) as response:
                if response.status != 200:
                    print("❌ La API no está respondiendo correctamente")
                    return 1
    except Exception as e:
        print(f"❌ No se puede conectar a la API: {e}")
        print("\n💡 Ejecuta primero: uv run uvicorn src.api:app --reload")
        return 1
    
    print("✅ API disponible\n")
    
    # Ejecutar escenarios
    try:
        await test_scenario_1()
        await asyncio.sleep(2)
        
        await test_scenario_2()
        await asyncio.sleep(2)
        
        await test_scenario_3()
        await asyncio.sleep(2)
        
        await test_mixed_reviews()
        await asyncio.sleep(2)
        
        # Preguntar antes del stress test
        print("\n" + "="*80)
        response = input("¿Ejecutar Stress Test (200 peticiones)? Puede tardar 30-60s (y/N): ")
        if response.lower() in ['y', 'yes', 's', 'si', 'sí']:
            await test_scenario_4()
        else:
            print("⏭️  Stress Test omitido")
        
        print("\n" + "="*80)
        print("✅ TESTS DE CONCURRENCIA COMPLETADOS")
        print("="*80)
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrumpidos por el usuario")
        return 1
    except Exception as e:
        print(f"\n\n❌ Error durante los tests: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
