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
5.  **Type Safety (Python):** **OBLIGATORIO** usar Type Hints en todo el código. Python es dinámico pero profesional = tipado estricto.
6.  **Organización de Carpetas (Separación de Concerns):** Mantener estricta separación entre código de aplicación (`src/`), tests automatizados (`tests/`), y scripts de testing manual (`scripts/`).

## 📁 Estructura de Directorios (OBLIGATORIA)
```
imdb-sentiment/
├── src/                         # Código de la aplicación SOLAMENTE
│   ├── api.py                   # FastAPI endpoints
│   └── data_prep.py             # Entrenamiento y preparación
├── tests/                       # Suite pytest (automatizados)
│   ├── conftest.py              # Fixtures compartidas
│   └── test_*.py                # Tests unitarios/integración
├── scripts/                     # Scripts de testing MANUAL
│   ├── test_*.py                # Python test scripts
│   └── *.sh                     # Bash test scripts
├── artifacts/                   # Modelos entrenados (generado)
├── pyproject.toml               # Configuración del proyecto
└── pytest.ini                   # Configuración de pytest
```

**Reglas Críticas:**
- ❌ NUNCA colocar tests en `src/` (contamina el código de producción)
- ❌ NUNCA colocar lógica de aplicación en `tests/` o `scripts/`
- ✅ `src/` = Código deployable
- ✅ `tests/` = Tests automatizados (pytest)
- ✅ `scripts/` = Testing manual, benchmarks, herramientas de desarrollo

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
- **Velocidad:** Ejecutar `uv run pytest tests/test_performance.py` y confirmar que el p99 latency es < 200ms.
- **Calidad de Código:** Todo el código debe tener Type Hints (`def func(x: str) -> dict:`).
- **Testing:** Suite completa de tests con pytest. Mínimo 80% cobertura.

## 📐 Estándares de Código Python

### Type Hints (OBLIGATORIO)
Todo el código Python debe incluir anotaciones de tipo completas:

```python
# ✅ CORRECTO
def predict_sentiment(review: str, model: LogisticRegression) -> dict[str, Any]:
    """Predice el sentimiento de una reseña."""
    embedding: np.ndarray = generate_embedding(review)
    prediction: int = model.predict([embedding])[0]
    confidence: float = model.predict_proba([embedding]).max()
    
    return {
        "sentiment": "Positive" if prediction == 1 else "Negative",
        "confidence": confidence
    }

# ❌ INCORRECTO (sin tipos)
def predict_sentiment(review, model):
    embedding = generate_embedding(review)
    prediction = model.predict([embedding])[0]
    confidence = model.predict_proba([embedding]).max()
    return {"sentiment": "Positive" if prediction == 1 else "Negative", "confidence": confidence}
```

### Principios Clave
1. **Funciones:** Anotar todos los parámetros y el return type
2. **Variables:** Anotar variables cuando el tipo no es obvio
3. **Colecciones:** Usar tipos genéricos (`list[str]`, `dict[str, int]`)
4. **Opcionales:** Usar `Optional[T]` o `T | None` para valores opcionales
5. **Any:** Usar `Any` solo cuando sea absolutamente necesario

### Ejemplos de Uso

```python
from typing import Optional, Any
import numpy as np
from numpy.typing import NDArray

# Función con tipos completos
async def get_similar_reviews(
    embedding: NDArray[np.float32],
    index: faiss.Index,
    metadata: list[dict[str, Any]],
    k: int = 3
) -> list[dict[str, Any]]:
    """Busca las K reseñas más similares."""
    distances, indices = index.search(embedding.reshape(1, -1), k)
    
    results: list[dict[str, Any]] = []
    for idx, dist in zip(indices[0], distances[0]):
        results.append({
            "text": metadata[idx]["text"],
            "sentiment": metadata[idx]["label"],
            "score": float(1 - dist)
        })
    
    return results

# Modelos Pydantic con tipos
from pydantic import BaseModel, Field

class PredictionRequest(BaseModel):
    review_text: str = Field(..., min_length=1, description="Texto de la reseña")

class SimilarReview(BaseModel):
    text: str
    sentiment: str
    score: float

class PredictionResponse(BaseModel):
    sentiment: str
    confidence: float
    similar_reviews: list[SimilarReview]
```

### Validación de Tipos
Usar herramientas de análisis estático:

```bash
# mypy (recomendado)
uv run mypy src/ --strict

# pyright (alternativa)
uv run pyright src/
```

### Beneficios
- ✅ Detección temprana de errores
- ✅ Mejor autocompletado en IDEs
- ✅ Documentación viva del código
- ✅ Refactoring más seguro
- ✅ Código más mantenible y profesional

## 🎨 Estándares de Formateo y Limpieza

### Principios de Código Limpio

#### 1. **Imports Organizados**
```python
# ✅ CORRECTO - Orden: stdlib, third-party, local
import os
import time
from typing import Any, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.utils import helper_function
```

#### 2. **Eliminar Código No Usado**
```python
# ❌ INCORRECTO
import sys  # No usado
import logging  # No usado

def process_data(data):
    # variable_no_usada = 123  # Nunca se usa
    return data.strip()

# ✅ CORRECTO
def process_data(data: str) -> str:
    return data.strip()
```

#### 3. **Nomenclatura Consistente**
- **Variables/funciones:** `snake_case`
- **Clases:** `PascalCase`
- **Constantes:** `UPPER_CASE`
- **Privadas:** `_leading_underscore`

```python
# ✅ CORRECTO
MAX_RETRIES = 3
embedding_model = None

class SentimentAnalyzer:
    def __init__(self):
        self._cache = {}
    
    def predict_sentiment(self, text: str) -> str:
        return "Positive"
```

#### 4. **Docstrings Concisas**
```python
# ✅ CORRECTO
def predict_sentiment(review: str) -> dict[str, Any]:
    """Predice el sentimiento de una reseña.
    
    Args:
        review: Texto de la reseña a analizar
        
    Returns:
        Dict con 'sentiment' y 'confidence'
    """
    pass
```

#### 5. **Líneas de Código**
- **Máximo 100 caracteres por línea**
- Romper líneas largas de forma legible
- Usar paréntesis para continuación

```python
# ✅ CORRECTO
result = long_function_name(
    param1=value1,
    param2=value2,
    param3=value3
)
```

### Herramientas Recomendadas

```bash
# Formateo automático
uv add --dev ruff black

# Formatear código
uv run black src/
uv run ruff check src/ --fix

# Pre-commit hooks (opcional)
uv add --dev pre-commit
```

### Checklist de Código Limpio
- [ ] Sin imports no usados
- [ ] Sin variables no usadas
- [ ] Sin código comentado (usar git)
- [ ] Nombres descriptivos y concisos
- [ ] Funciones pequeñas (< 50 líneas)
- [ ] Type hints en todo
- [ ] Docstrings en funciones públicas
- [ ] Máximo 100 caracteres/línea

## 🏛 SOLID Principles & Clean Architecture

### Principios SOLID (OBLIGATORIO)
1. **SRP (Single Responsibility):** Cada módulo tiene una sola responsabilidad
   - `config.py` → Configuración
   - `domain.py` → Interfaces y modelos de negocio
   - `services.py` → Implementaciones (embedder, classifier, vector store)
   - `api.py` → Endpoints HTTP
   - `data_prep.py` → Pipeline de entrenamiento

2. **OCP (Open/Closed):** Extender sin modificar
   - Interfaces abstractas (`IEmbedder`, `IClassifier`, `IVectorStore`)
   - Permite cambiar implementaciones sin tocar consumidores

3. **LSP (Liskov Substitution):** Las subclases deben ser intercambiables
   - Cualquier implementación de `IClassifier` funciona igual en la API

4. **ISP (Interface Segregation):** Interfaces pequeñas y específicas
   - Separar `train()` de `predict()` si un cliente solo necesita inferencia

5. **DIP (Dependency Inversion):** Depender de abstracciones, no de concreciones
   - La API depende de interfaces, no de `SentenceTransformer` directamente

### Arquitectura en Capas
```
src/
├── config.py        # Configuración (constantes, paths)
├── domain.py        # Core Business (interfaces, DTOs)
├── services.py      # Application Logic (implementaciones)
├── api.py           # Presentation Layer (FastAPI)
└── data_prep.py     # CLI/Script Layer (entrenamiento)
```

**Reglas:**
- ✅ `domain.py` NO importa nada de `services.py` o `api.py`
- ✅ `services.py` implementa interfaces de `domain.py`
- ✅ `api.py` usa solo abstracciones de `domain.py`
- ❌ NUNCA lógica de negocio en controladores (endpoints)
- ❌ NUNCA dependencias circulares