# 🧪 API Testing Guide

## Quick Start

### 1. Arrancar la API
```bash
uv run uvicorn src.api:app --reload
```

### 2. Probar con el script Python
```bash
uv run python src/test_api.py
```

### 3. Probar con curl (Script completo)
```bash
./curl_examples.sh
```

### 4. Probar con REST Client (VS Code)
Abrir `api_requests.http` y hacer click en "Send Request" sobre cada petición.
**Requisito:** Extensión [REST Client](https://marketplace.visualstudio.com/items?itemName=humao.rest-client) instalada.

### 5. Tests de Concurrencia
```bash
# Opción 1: Script Visual (recomendado - muestra peticiones en tiempo real)
uv run python src/test_visual_concurrency.py

# Opción 2: Script completo (análisis detallado con estadísticas)
uv run python src/test_concurrency.py

# Opción 3: Script bash (rápido)
./test_concurrency.sh
```

**El script visual muestra:**
- ⏱️ Timestamp de cada petición
- 🚀 Cuando inicia cada request
- ✅/❌ Cuando termina y su latencia
- 📊 Cuántas peticiones concurrentes hay en cada momento
- █████ Gráfico ASCII en tiempo real

---

## 📝 Ejemplos curl Rápidos

### Health Check
```bash
curl http://localhost:8000/health
```

### Reseña Positiva
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "This movie was absolutely fantastic! Great acting and amazing plot."}'
```

### Reseña Negativa
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Terrible movie. Waste of time and money."}'
```

### Con formato pretty (requiere jq)
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Amazing film!"}' | jq .
```

### Medir latencia
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Great movie!"}' \
  -w "\nTime: %{time_total}s\n"
```

---

## 📊 Response Format

```json
{
  "sentiment": "Positive",
  "confidence": 0.9234,
  "similar_reviews": [
    {
      "text": "This film was absolutely amazing...",
      "sentiment": "Positive",
      "score": 0.8912
    },
    {
      "text": "Great performances and fantastic cinematography...",
      "sentiment": "Positive", 
      "score": 0.8734
    },
    {
      "text": "Excellent movie with superb acting...",
      "sentiment": "Positive",
      "score": 0.8621
    }
  ]
}
```

---

## 🎯 Performance Target

- **Latencia P99:** < 50ms
- **Endpoint:** `/predict`
- **Similar Reviews:** 3 reseñas más similares por request

---

## 🛠 Requisitos

### Para curl con formato pretty
Instalar `jq`:

```bash
# macOS
brew install jq

# Ubuntu/Debian
sudo apt-get install jq
```

### Para REST Client (.http files)
Instalar extensión en VS Code:

1. Abrir VS Code
2. Ir a Extensions (Cmd+Shift+X)
3. Buscar "REST Client" (humao.rest-client)
4. Instalar

Luego abrir `api_requests.http` y hacer click en "Send Request" sobre cada petición.

---

## 📚 Documentación Interactiva

FastAPI genera documentación automática en:

- **Swagger UI:** http://localhost:8000/docs
- **ReDoc:** http://localhost:8000/redoc

---

## 🚀 Benchmark

Ejecutar 10 requests y medir latencia promedio:

```bash
for i in {1..10}; do
  curl -s -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"review_text": "Great movie!"}' \
    -w "%{time_total}\n" \
    -o /dev/null
done
```

O usar el benchmark incluido en el script:

```bash
./scripts/curl_examples.sh  # Ver sección 7
```

---

## ⚡️ Tests de Concurrencia

### Opción 1: Script Python (Recomendado)
Análisis detallado con estadísticas completas:

```bash
uv run python scripts/test_concurrency.py
```

**Escenarios incluidos:**
- Warm-up: 10 peticiones concurrentes
- Carga Media: 50 peticiones concurrentes
- Carga Alta: 100 peticiones en batches
- Reseñas Mixtas: 30 peticiones variadas
- Stress Test: 200 peticiones (opcional)

**Métricas:**
- Latencia (promedio, mediana, min, max, p50, p90, p95, p99)
- Throughput (requests/sec)
- Tasa de éxito/error
- Distribución de sentimientos

### Opción 2: Script Bash
Test rápido con curl y GNU parallel:

```bash
./scripts/test_concurrency.sh
```

**Requisitos:**
```bash
# Opcional pero recomendado para mejor rendimiento
brew install parallel
```
