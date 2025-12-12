"""
Test Visual Simplificado de Concurrencia
Ejecutar con: uv run python src/test_visual_concurrency.py
"""
import asyncio
import aiohttp
import time

API_URL = "http://localhost:8000/predict"
REVIEW = "This movie was fantastic!"

# Contador global para tracking visual
active_counter = {"count": 0, "max": 0}
start_time = None


async def make_request(request_id: int):
    """Hacer una petición y mostrar progreso visual."""
    global start_time
    active_counter["count"] += 1
    current = active_counter["count"]
    active_counter["max"] = max(active_counter["max"], current)
    
    elapsed = time.time() - start_time
    print(f"  [{elapsed:5.2f}s] 🚀 #{request_id:2d} START  │ Concurrentes: {current:2d} │ {'█' * current}")
    
    req_start = time.time()
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(
                API_URL,
                json={"review_text": REVIEW},
                timeout=aiohttp.ClientTimeout(total=10)
            ) as response:
                await response.json()
                latency = (time.time() - req_start) * 1000
                
                active_counter["count"] -= 1
                current = active_counter["count"]
                elapsed = time.time() - start_time
                
                status = "✅" if response.status == 200 else "❌"
                print(f"  [{elapsed:5.2f}s] {status} #{request_id:2d} END    │ Concurrentes: {current:2d} │ {'█' * current} ({latency:.0f}ms)")
                
                return response.status == 200
        except Exception as e:
            active_counter["count"] -= 1
            current = active_counter["count"]
            elapsed = time.time() - start_time
            print(f"  [{elapsed:5.2f}s] ❌ #{request_id:2d} ERROR  │ Concurrentes: {current:2d} │ {str(e)[:30]}")
            return False


async def test_concurrency(n: int):
    """Test con N peticiones concurrentes."""
    global start_time
    start_time = time.time()
    
    print(f"\n{'='*70}")
    print(f"🚀 TEST: {n} Peticiones Concurrentes")
    print(f"{'='*70}\n")
    
    # Lanzar todas las peticiones a la vez
    tasks = [make_request(i) for i in range(n)]
    results = await asyncio.gather(*tasks)
    
    total_time = time.time() - start_time
    success_count = sum(results)
    
    print(f"\n{'='*70}")
    print(f"📊 RESULTADOS")
    print(f"{'='*70}")
    print(f"  Total:            {n} peticiones")
    print(f"  Exitosas:         {success_count} ({success_count/n*100:.0f}%)")
    print(f"  Fallidas:         {n - success_count}")
    print(f"  Tiempo Total:     {total_time:.2f}s")
    print(f"  Throughput:       {n/total_time:.1f} req/s")
    print(f"  Max Concurrencia: {active_counter['max']} peticiones simultáneas")
    print(f"{'='*70}\n")


async def main():
    """Ejecutar tests incrementales."""
    print("\n" + "="*70)
    print("🎯 TEST VISUAL DE CONCURRENCIA - IMDB Sentiment API")
    print("="*70)
    
    # Verificar API
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get("http://localhost:8000/health") as response:
                if response.status != 200:
                    print("❌ API no disponible")
                    return
    except Exception:
        print("❌ API no está corriendo en http://localhost:8000")
        print("   Ejecuta: uv run uvicorn src.api:app --reload")
        return
    
    print("✅ API disponible\n")
    
    # Tests con diferentes niveles de concurrencia
    await test_concurrency(5)
    await asyncio.sleep(1)
    
    await test_concurrency(10)
    await asyncio.sleep(1)
    
    await test_concurrency(200)
    
    print("✅ Tests completados!")


if __name__ == "__main__":
    asyncio.run(main())
