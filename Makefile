# Makefile - IMDB Sentiment Analysis Project
# Comandos esenciales para el día a día

.PHONY: help install train api test lint clean

help: ## Muestra este mensaje de ayuda
	@echo "📋 Comandos disponibles:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

install: ## Instala dependencias con uv
	@echo "📦 Instalando dependencias..."
	uv sync

train: ## Entrena el modelo y genera artefactos
	@echo "🎓 Entrenando modelo..."
	uv run python -m src.data_prep

api: ## Inicia el servidor FastAPI
	@echo "🚀 Iniciando servidor en http://localhost:8000"
	uv run uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

test: ## Ejecuta todos los tests
	@echo "🧪 Ejecutando tests..."
	uv run pytest tests/ -v

test-cov: ## Ejecuta tests con reporte de cobertura
	@echo "📊 Ejecutando tests con cobertura..."
	uv run pytest tests/ --cov=src --cov-report=html --cov-report=term

lint: ## Verifica tipos con mypy
	@echo "🔍 Verificando tipos..."
	uv run mypy src/ --config-file=mypy.ini

format: ## Formatea el código con ruff
	@echo "✨ Formateando código..."
	uv run ruff check src/ tests/ --fix || true
	uv run ruff format src/ tests/

quick: ## Test rápido (solo health + predict básicos)
	@echo "⚡ Tests rápidos..."
	uv run pytest tests/test_health.py tests/test_predict.py::TestPredictEndpointBasics -v

clean: ## Limpia archivos generados
	@echo "🧹 Limpiando archivos temporales..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage .mypy_cache .ruff_cache

dev: install train ## Setup completo para desarrollo (install + train)
	@echo "✅ Entorno listo para desarrollo"

# ============================================
# 🐳 Docker / Podman Commands
# ============================================
IMAGE_NAME := imdb-sentiment
CONTAINER_NAME := imdb-api
PORT := 8000

docker-requirements: ## Genera requirements.txt localmente (opcional, útil para debugging)
	@echo "📝 Generando requirements.txt desde pyproject.toml..."
	uv export --no-dev --no-hashes -o requirements.txt
	@echo "✅ requirements.txt actualizado"

docker-build: ## Construye la imagen con Docker (autónomo, no requiere pasos previos)
	@echo "🐳 Construyendo imagen con Docker..."
	docker build -t $(IMAGE_NAME) .

docker-run: ## Ejecuta el contenedor con Docker
	@echo "🐳 Iniciando contenedor con Docker..."
	docker run -d -p $(PORT):8000 --name $(CONTAINER_NAME) $(IMAGE_NAME)
	@echo "✅ Servicio disponible en http://localhost:$(PORT)"

docker-stop: ## Detiene y elimina el contenedor Docker
	@echo "🐳 Deteniendo contenedor Docker..."
	docker stop $(CONTAINER_NAME) || true
	docker rm $(CONTAINER_NAME) || true

docker-logs: ## Muestra logs del contenedor Docker
	docker logs -f $(CONTAINER_NAME)

podman-build: ## Construye la imagen con Podman (autónomo, no requiere pasos previos)
	@echo "🦭 Construyendo imagen con Podman..."
	podman build -t $(IMAGE_NAME) .

podman-run: ## Ejecuta el contenedor con Podman
	@echo "🦭 Iniciando contenedor con Podman..."
	podman run -d -p $(PORT):8000 --name $(CONTAINER_NAME) $(IMAGE_NAME)
	@echo "✅ Servicio disponible en http://localhost:$(PORT)"

podman-stop: ## Detiene y elimina el contenedor Podman
	@echo "🦭 Deteniendo contenedor Podman..."
	podman stop $(CONTAINER_NAME) || true
	podman rm $(CONTAINER_NAME) || true

podman-logs: ## Muestra logs del contenedor Podman
	podman logs -f $(CONTAINER_NAME)
