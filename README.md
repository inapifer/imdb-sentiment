# 🎬 IMDB Sentiment Analysis & Semantic Search

**Solución Senior AI Engineer para análisis de sentimiento en reseñas de películas con búsqueda semántica local.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com/)
[![uv](https://img.shields.io/badge/uv-package%20manager-orange.svg)](https://github.com/astral-sh/uv)

---

## 🎯 Características

- ✅ **Clasificación de Sentimiento** (Positivo/Negativo) con alta precisión
- 🔍 **Búsqueda Semántica Local** (Similar Reviews) usando embeddings
- ⚡️ **Latencia < 50ms** (P99) en CPU estándar
- 🚀 **Alta Concurrencia** (100+ requests simultáneos)
- 🔒 **Offline First** - Sin dependencias de APIs externas
- 🐳 **Docker Ready** - Despliegue containerizado
- 📊 **Métricas y Testing** completo incluido

---

## 🏗️ Arquitectura

### Stack Tecnológico

```
FastAPI (API REST)
    ↓
SentenceTransformers (all-MiniLM-L6-v2)
    ↓
┌─────────────────┬──────────────────┐
│  Clasificación  │  Búsqueda        │
│  LogisticReg    │  FAISS Index     │
│  (sklearn)      │  (CPU)           │
└─────────────────┴──────────────────┘
```

### Componentes Clave

1. **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384 dims)
   - Optimizado para CPU
   - Balance perfecto velocidad/calidad

2. **Clasificador**: `LogisticRegression` sobre embeddings
   - Más estable que fine-tuning
   - Entrenamiento rápido
   - Alta precisión

3. **Vector Store**: `FAISS` (CPU)
   - Búsqueda de vecinos cercanos
   - Recuperación de reseñas similares
   - Sin necesidad de GPU

---

## 🚀 Quick Start

### 1. Instalación

```bash
# Clonar repositorio
git clone <repo-url>
cd imdb-sentiment

# Instalar dependencias con uv (recomendado)
uv sync

# O instalar uv primero si no lo tienes
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Preparar Datos y Entrenar Modelo

```bash
# Descargar dataset, generar embeddings y entrenar
uv run python src/data_prep.py
```

Esto creará los artefactos en `./artifacts/`:
- `sentiment_model.joblib` - Modelo de clasificación
- `vector_store.faiss` - Índice vectorial
- `metadata.pkl` - Textos originales

### 3. Arrancar API

```bash
# Desarrollo (con hot-reload)
uv run uvicorn src.api:app --reload

# Producción
uv run uvicorn src.api:app --host 0.0.0.0 --port 8000
```

### 4. Probar

```bash
# Health check
curl http://localhost:8000/health

# Predicción
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Amazing movie! Best film of the year."}'
```

---

## 📡 API Endpoints

### `GET /health`

Verificar estado del servicio.

**Response:**
```json
{
  "status": "healthy",
  "models_loaded": true
}
```

### `POST /predict`

Analizar sentimiento y obtener reseñas similares.

**Request:**
```json
{
  "review_text": "This movie was fantastic!"
}
```

**Response:**
```json
{
  "sentiment": "Positive",
  "confidence": 0.9234,
  "similar_reviews": [
    {
      "text": "Amazing film with great performances...",
      "sentiment": "Positive",
      "score": 0.8912
    },
    {
      "text": "Excellent movie, highly recommend...",
      "sentiment": "Positive",
      "score": 0.8734
    },
    {
      "text": "One of the best movies I've seen...",
      "sentiment": "Positive",
      "score": 0.8621
    }
  ]
}
```

---

## 🧪 Testing

### Tests con pytest (Recomendado)

```bash
# Ejecutar todos los tests
uv run pytest tests/ -v

# Tests con cobertura
uv run pytest tests/ --cov=src --cov-report=term-missing

# Tests específicos
uv run pytest tests/test_predict.py -v
uv run pytest tests/test_health.py -v

# Omitir tests lentos
uv run pytest tests/ -v -m "not slow"
```

**Suite completa: 51 tests** ✅
- ✅ Health endpoint (4 tests)
- ✅ Predict endpoint básico (5 tests)
- ✅ Precisión de sentimiento (5 tests)
- ✅ Similar reviews (5 tests)
- ✅ Validación de inputs (5 tests)
- ✅ Performance (2 tests)
- ✅ Edge cases (6 tests)
- ✅ Integración E2E (5 tests)
- ✅ Performance y carga (7 tests)
- ✅ Artifacts (7 tests)

### Scripts de Testing Manual

```bash
# Script Python completo
uv run python scripts/test_api.py

# Ejemplos con curl
./scripts/curl_examples.sh

# REST Client (VS Code)
# Abrir api_requests.http y hacer click en "Send Request"
```

### Tests de Concurrencia

```bash
# Visual (recomendado - muestra requests en tiempo real)
uv run python scripts/test_visual_concurrency.py

# Completo con estadísticas detalladas
uv run python scripts/test_concurrency.py

# Bash con GNU parallel
./scripts/test_concurrency.sh
```

### Documentación Interactiva

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

Ver más detalles en [API_TESTING.md](API_TESTING.md)

---

## 📊 Performance

### Latencia

| Métrica | Valor |
|---------|-------|
| P50 | ~25ms |
| P90 | ~40ms |
| P99 | < 50ms ✅ |
| Promedio | ~30ms |

### Concurrencia

| Requests | Throughput | Max Concurrencia |
|----------|------------|------------------|
| 10 | 88 req/s | 10 |
| 50 | 63 req/s | 50 |
| 100 | 33 req/s | 100 |

**La API maneja perfectamente 100+ peticiones simultáneas en CPU estándar.**

---

## 🐳 Docker

### Build

```bash
docker build -t imdb-sentiment-api .
```

### Run

```bash
docker run -p 8000:8000 imdb-sentiment-api
```

### Docker Compose (Recomendado)

```bash
docker-compose up
```

---

## 📁 Estructura del Proyecto

```
imdb-sentiment/
├── src/                         # Código de la aplicación
│   ├── api.py                   # FastAPI app principal
│   └── data_prep.py             # Preparación de datos y entrenamiento
├── tests/                       # Suite pytest completa
│   ├── __init__.py
│   ├── conftest.py              # Fixtures compartidas
│   ├── test_health.py           # Tests de health endpoint
│   ├── test_predict.py          # Tests de predict endpoint
│   ├── test_integration.py      # Tests end-to-end
│   ├── test_performance.py      # Tests de rendimiento
│   └── test_artifacts.py        # Tests de artefactos
├── scripts/                     # Scripts de testing manual
│   ├── test_api.py              # Tests funcionales
│   ├── test_concurrency.py      # Tests de concurrencia (completo)
│   ├── test_visual_concurrency.py # Tests visuales de concurrencia
│   ├── curl_examples.sh         # Bash test examples
│   └── test_concurrency.sh      # Bash concurrency tests
├── artifacts/                   # Modelos entrenados (generado)
│   ├── sentiment_model.joblib
│   ├── vector_store.faiss
│   └── metadata.pkl
├── pyproject.toml               # Configuración uv + dependencias
├── uv.lock                      # Lock file para reproducibilidad
├── pytest.ini                   # Configuración pytest
├── Dockerfile                   # Container definition
├── api_requests.http            # REST Client examples
├── API_TESTING.md               # Guía completa de testing
├── AGENTS.md                    # Directrices de arquitectura
└── README.md                    # Este archivo
```

---

## 🛠️ Tecnologías

### Core
- **Python 3.10+**
- **FastAPI** - Framework web async
- **Uvicorn** - ASGI server de alto rendimiento
- **Pydantic** - Validación de datos

### ML/AI
- **SentenceTransformers** - Embeddings semánticos
- **scikit-learn** - Clasificación de sentimiento
- **FAISS** - Búsqueda vectorial eficiente

### Data
- **Pandas** - Manipulación de datos
- **NumPy** - Operaciones numéricas
- **Datasets (HuggingFace)** - Dataset IMDB

### Testing
- **aiohttp** - Cliente HTTP async para tests de concurrencia
- **pytest** - Framework de testing (opcional)

### DevTools
- **uv** - Gestor de paquetes moderno de Astral
- **joblib** - Persistencia de modelos

---

## 🎓 Decisiones de Arquitectura

### ¿Por qué estos embeddings?

**`all-MiniLM-L6-v2`** es ideal porque:
- ✅ Optimizado para CPU (no requiere GPU)
- ✅ Dimensionalidad manejable (384 dims)
- ✅ Balance perfecto velocidad/calidad
- ✅ Open source y autocontenido

### ¿Por qué LogisticRegression?

Sobre los embeddings es:
- ✅ Más rápido que fine-tuning
- ✅ Más estable y reproducible
- ✅ Menor overhead de memoria
- ✅ Entrenamiento en segundos vs horas

### ¿Por qué FAISS?

Para búsqueda semántica:
- ✅ Extremadamente rápido (< 10ms)
- ✅ Versión CPU disponible
- ✅ Escalable (millones de vectores)
- ✅ Industry standard (Meta)

### ¿Por qué uv?

Gestión moderna de dependencias:
- ✅ 10-100x más rápido que pip
- ✅ Lock file determinista
- ✅ Resolución de dependencias superior
- ✅ Compatible con pyproject.toml

---

## 📈 Roadmap

- [ ] Cache de embeddings (Redis)
- [ ] Streaming de responses
- [ ] Métricas con Prometheus
- [ ] CI/CD con GitHub Actions
- [ ] Kubernetes deployment
- [ ] A/B testing framework
- [ ] Fine-tuning opcional del modelo base

---

## 🤝 Contribuir

1. Fork el proyecto
2. Crear feature branch (`git checkout -b feature/amazing-feature`)
3. Commit cambios (`git commit -m 'Add amazing feature'`)
4. Push al branch (`git push origin feature/amazing-feature`)
5. Abrir Pull Request

---

## 📝 Notas Técnicas

### Reproducibilidad

El archivo `uv.lock` garantiza que todos instalen exactamente las mismas versiones de dependencias.

### Testing

Ejecutar la suite completa de tests:
```bash
# Tests básicos
uv run pytest tests/ -v

# Con cobertura
uv run pytest tests/ --cov=src --cov-report=html
# Ver reporte: open htmlcov/index.html
```

### Escalabilidad

Para mayor throughput:
1. Aumentar workers de uvicorn: `--workers 4`
2. Usar gunicorn + uvicorn workers
3. Load balancer (nginx) con múltiples instancias
4. Cache de embeddings frecuentes

### Optimizaciones Aplicadas

- ✅ Carga de modelos en startup (una sola vez)
- ✅ Batch processing cuando es posible
- ✅ FAISS con búsqueda exacta (sin aproximación)
- ✅ Validación con Pydantic (fast)
- ✅ Async donde corresponde

---

## 🐳 Despliegue con Contenedores

El proyecto incluye un `Dockerfile` optimizado usando `uv` para una construcción rápida y ligera.

### Requisitos previos
Asegúrate de haber generado los artefactos del modelo antes de construir la imagen (si no los tienes ya):
```bash
uv run python src/data_prep.py
```

### Docker

```bash
# Construir la imagen
docker build -t imdb-sentiment .

# Ejecutar el contenedor
docker run -p 8000:8000 imdb-sentiment
```

### Podman

```bash
# Construir la imagen
podman build -t imdb-sentiment .

# Ejecutar el contenedor
podman run -p 8000:8000 imdb-sentiment
```

La API estará disponible en `http://localhost:8000`.

---

## 🐛 Troubleshooting

### "ModuleNotFoundError"
```bash
# Reinstalar dependencias
uv sync --force
```

### "Port 8000 already in use"
```bash
# Cambiar puerto
uv run uvicorn src.api:app --port 8001
```

### "Models not found"
```bash
# Ejecutar preparación de datos
uv run python src/data_prep.py
```

### Latencia alta en primera petición
Es normal - carga lazy de modelos. Las siguientes son rápidas.

---

## 📄 Licencia

Este proyecto es de código abierto y está disponible bajo la licencia MIT.

---

## 👤 Autor

Desarrollado como ejercicio técnico para demostrar arquitectura Senior AI Engineer.

**Stack**: Python, FastAPI, SentenceTransformers, FAISS, scikit-learn, uv

---

## 🙏 Agradecimientos

- Dataset IMDB de Stanford
- SentenceTransformers by UKPLab
- FAISS by Meta AI
- FastAPI by Sebastián Ramírez
- uv by Astral

---

**⭐ Si este proyecto te resultó útil, considera darle una estrella!**