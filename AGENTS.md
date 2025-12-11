# AGENTS.md - IMDB Sentiment Analysis & Semantic Search

## 🧠 Contexto y Objetivo del Proyecto
Este repositorio implementa una solución "Senior AI Engineer" para el análisis de sentimiento en IMDB.
**Objetivo Crítico:** No solo clasificar (Positivo/Negativo), sino resolver la **Tarea 2** (Similar Reviews) mediante un motor de **Búsqueda Semántica Local** (RAG-Lite), sin depender de APIs externas.

## 🏗 Directrices de Arquitectura (NO NEGOCIABLES)
1.  **Modern Tooling (UV):** Se **DEBE** usar `uv` (de Astral) para la gestión de dependencias y entornos. Prohibido usar `pip` manual o `requirements.txt` anticuados.
2.  **Enfoque Híbrido (Embeddings + ML):**
    - **Modelo Base:** Usar `sentence-transformers/all-MiniLM-L6-v2` (Optimizado para CPU).
    - **Clasificación:** Entrenar una `LogisticRegression` sobre los embeddings (más rápido y estable que fine-tuning para este dataset).
    - **Recuperación (Similar Reviews):** Usar `FAISS` (CPU) para búsqueda vectorial de vecinos cercanos.
3.  **Offline First:** La solución debe ser autocontenida. No llamadas a OpenAI/Anthropic.
4.  **Performance:** Latencia de inferencia < 50ms en CPU estándar.

## 🛠 Tech Stack & Configuración
- **Gestor de Paquetes:** `uv`
- **Configuración:** `pyproject.toml` (Estándar moderno)
- **Librerías Clave:**
    - `fastapi`, `uvicorn[standard]` (API)
    - `sentence-transformers` (Vectorización)
    - `scikit-learn` (Clasificación)
    - `faiss-cpu` (Vector Index)
    - `pandas`, `datasets` (Procesamiento de datos)

## 📋 Plan de Implementación para el Agente

### 1. Inicialización del Entorno
El agente debe ejecutar los siguientes comandos para configurar la estructura:
```bash
uv init imdb-sentiment
uv add fastapi uvicorn[standard] sentence-transformers scikit-learn pandas numpy faiss-cpu datasets joblib
```

### 2. Preparación de Datos (`src/data_prep.py`)
- Descargar dataset IMDB (subset 5k train).
- Generar embeddings y entrenar el clasificador.
- **Persistencia:** Guardar artefactos en carpeta `./artifacts/`:
    - `sentiment_model.joblib` (Modelo sklearn)
    - `vector_store.faiss` (Índice FAISS)
    - `metadata.pkl` (Textos originales mapeados a IDs)

### 3. Motor de API (`src/api.py`)
- **Ciclo de Vida:** Cargar modelos en memoria una sola vez al inicio (`@app.on_event("startup")` o `lifespan`).
- **Endpoint:** `POST /predict`
    - Debe recibir JSON validado con Pydantic.
    - Debe devolver sentimiento, score de confianza y 3 reseñas similares.

### 4. Estrategia de Despliegue (Dockerfile)
Usar el patrón oficial de uv para Docker (Multi-stage + Caching):

```dockerfile
FROM python:3.10-slim-bookworm
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
ENV PATH="/app/.venv/bin:$PATH"
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

## ✅ Criterios de Validación
- **Reproducibilidad:** El archivo `uv.lock` debe existir.
- **Velocidad:** Ejecutar `uv run src/benchmark.py` y confirmar que el p99 latency es < 50ms.
- **Calidad de Código:** Todo el código debe tener Type Hints (`def func(x: str) -> dict:`).