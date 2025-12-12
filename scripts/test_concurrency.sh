#!/bin/bash
# ============================================================================
# Test de Concurrencia con curl (usando GNU parallel o xargs)
# ============================================================================
# Requisitos:
#   - GNU parallel (recomendado): brew install parallel
#   - O usar xargs -P (incluido en macOS/Linux)
# ============================================================================

API_URL="http://localhost:8000"
REVIEW="This movie was absolutely fantastic! Great acting and amazing plot."

echo "🚀 Test de Concurrencia - IMDB Sentiment API"
echo "============================================================================"
echo ""

# Verificar que la API esté disponible
echo "🔍 Verificando API..."
if ! curl -s -f ${API_URL}/health > /dev/null 2>&1; then
    echo "❌ API no disponible en ${API_URL}"
    echo "   Ejecuta: uv run uvicorn src.api:app --reload"
    exit 1
fi
echo "✅ API disponible"
echo ""

# ============================================================================
# Función para hacer una petición
# ============================================================================
make_request() {
    local id=$1
    local start=$(date +%s.%N)
    
    response=$(curl -s -X POST ${API_URL}/predict \
        -H "Content-Type: application/json" \
        -d "{\"review_text\": \"${REVIEW}\"}" \
        -w "\n%{http_code},%{time_total}")
    
    local end=$(date +%s.%N)
    local status=$(echo "$response" | tail -1 | cut -d',' -f1)
    local time=$(echo "$response" | tail -1 | cut -d',' -f2)
    
    if [ "$status" = "200" ]; then
        echo "✓,$id,$time"
    else
        echo "✗,$id,$time,$status"
    fi
}

export -f make_request
export API_URL REVIEW

# ============================================================================
# Test 1: 10 peticiones concurrentes (Warm-up)
# ============================================================================
echo "============================================================================"
echo "🧪 TEST 1: Warm-up (10 peticiones concurrentes)"
echo "============================================================================"
echo ""

START_TIME=$(date +%s.%N)

# Verificar si GNU parallel está disponible
if command -v parallel &> /dev/null; then
    echo "Usando GNU parallel..."
    results=$(seq 1 10 | parallel -j 10 make_request {})
else
    echo "Usando xargs..."
    results=$(seq 1 10 | xargs -n 1 -P 10 -I {} bash -c "make_request {}")
fi

END_TIME=$(date +%s.%N)
TOTAL_TIME=$(echo "$END_TIME - $START_TIME" | bc)

# Analizar resultados
success_count=$(echo "$results" | grep -c "^✓")
total_count=$(echo "$results" | wc -l | tr -d ' ')
latencies=$(echo "$results" | grep "^✓" | cut -d',' -f3)

echo "📊 Resultados:"
echo "   Total: $total_count peticiones"
echo "   Exitosas: $success_count"
echo "   Tiempo Total: ${TOTAL_TIME}s"
echo "   Throughput: $(echo "scale=2; $total_count / $TOTAL_TIME" | bc) req/s"

if [ ! -z "$latencies" ]; then
    avg_latency=$(echo "$latencies" | awk '{sum+=$1} END {printf "%.4f", sum/NR}')
    echo "   Latencia Promedio: $(echo "$avg_latency * 1000" | bc) ms"
fi

echo ""

# ============================================================================
# Test 2: 50 peticiones concurrentes
# ============================================================================
echo "============================================================================"
echo "🧪 TEST 2: Carga Media (50 peticiones concurrentes)"
echo "============================================================================"
echo ""

START_TIME=$(date +%s.%N)

if command -v parallel &> /dev/null; then
    results=$(seq 1 50 | parallel -j 50 make_request {})
else
    results=$(seq 1 50 | xargs -n 1 -P 50 -I {} bash -c "make_request {}")
fi

END_TIME=$(date +%s.%N)
TOTAL_TIME=$(echo "$END_TIME - $START_TIME" | bc)

success_count=$(echo "$results" | grep -c "^✓")
total_count=$(echo "$results" | wc -l | tr -d ' ')
latencies=$(echo "$results" | grep "^✓" | cut -d',' -f3)

echo "📊 Resultados:"
echo "   Total: $total_count peticiones"
echo "   Exitosas: $success_count"
echo "   Tiempo Total: ${TOTAL_TIME}s"
echo "   Throughput: $(echo "scale=2; $total_count / $TOTAL_TIME" | bc) req/s"

if [ ! -z "$latencies" ]; then
    avg_latency=$(echo "$latencies" | awk '{sum+=$1} END {printf "%.4f", sum/NR}')
    min_latency=$(echo "$latencies" | sort -n | head -1)
    max_latency=$(echo "$latencies" | sort -n | tail -1)
    
    echo "   Latencia Promedio: $(echo "$avg_latency * 1000" | bc) ms"
    echo "   Latencia Mínima: $(echo "$min_latency * 1000" | bc) ms"
    echo "   Latencia Máxima: $(echo "$max_latency * 1000" | bc) ms"
fi

echo ""

# ============================================================================
# Test 3: 100 peticiones concurrentes
# ============================================================================
echo "============================================================================"
echo "🧪 TEST 3: Carga Alta (100 peticiones concurrentes)"
echo "============================================================================"
echo "⚠️  Esto puede tardar 10-20 segundos..."
echo ""

START_TIME=$(date +%s.%N)

if command -v parallel &> /dev/null; then
    results=$(seq 1 100 | parallel -j 50 make_request {})
else
    results=$(seq 1 100 | xargs -n 1 -P 50 -I {} bash -c "make_request {}")
fi

END_TIME=$(date +%s.%N)
TOTAL_TIME=$(echo "$END_TIME - $START_TIME" | bc)

success_count=$(echo "$results" | grep -c "^✓")
failed_count=$(echo "$results" | grep -c "^✗")
total_count=$(echo "$results" | wc -l | tr -d ' ')
latencies=$(echo "$results" | grep "^✓" | cut -d',' -f3)

echo "📊 Resultados:"
echo "   Total: $total_count peticiones"
echo "   ✅ Exitosas: $success_count"
echo "   ❌ Fallidas: $failed_count"
echo "   Tiempo Total: ${TOTAL_TIME}s"
echo "   Throughput: $(echo "scale=2; $total_count / $TOTAL_TIME" | bc) req/s"

if [ ! -z "$latencies" ]; then
    avg_latency=$(echo "$latencies" | awk '{sum+=$1} END {printf "%.4f", sum/NR}')
    min_latency=$(echo "$latencies" | sort -n | head -1)
    max_latency=$(echo "$latencies" | sort -n | tail -1)
    
    # Calcular percentil 99
    count=$(echo "$latencies" | wc -l | tr -d ' ')
    p99_index=$(echo "($count * 0.99)/1" | bc)
    p99_latency=$(echo "$latencies" | sort -n | sed -n "${p99_index}p")
    
    echo ""
    echo "📈 Latencias:"
    echo "   Promedio: $(echo "$avg_latency * 1000" | bc) ms"
    echo "   Mínima: $(echo "$min_latency * 1000" | bc) ms"
    echo "   Máxima: $(echo "$max_latency * 1000" | bc) ms"
    echo "   P99: $(echo "$p99_latency * 1000" | bc) ms"
    
    # Validar target
    p99_ms=$(echo "$p99_latency * 1000" | bc)
    if (( $(echo "$p99_ms < 50" | bc -l) )); then
        echo ""
        echo "   ✅ Target P99 < 50ms: CUMPLIDO (${p99_ms} ms)"
    else
        echo ""
        echo "   ⚠️  Target P99 < 50ms: NO CUMPLIDO (${p99_ms} ms)"
    fi
fi

echo ""

# ============================================================================
# Stress Test (opcional)
# ============================================================================
echo "============================================================================"
read -p "¿Ejecutar Stress Test (200 peticiones)? Puede tardar 30-60s (y/N): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[YySs]$ ]]; then
    echo ""
    echo "============================================================================"
    echo "🧪 TEST 4: Stress Test (200 peticiones)"
    echo "============================================================================"
    echo "⚠️  Esto puede tardar 30-60 segundos y consumir recursos..."
    echo ""
    
    START_TIME=$(date +%s.%N)
    
    if command -v parallel &> /dev/null; then
        results=$(seq 1 200 | parallel -j 50 make_request {})
    else
        results=$(seq 1 200 | xargs -n 1 -P 50 -I {} bash -c "make_request {}")
    fi
    
    END_TIME=$(date +%s.%N)
    TOTAL_TIME=$(echo "$END_TIME - $START_TIME" | bc)
    
    success_count=$(echo "$results" | grep -c "^✓")
    failed_count=$(echo "$results" | grep -c "^✗")
    total_count=$(echo "$results" | wc -l | tr -d ' ')
    latencies=$(echo "$results" | grep "^✓" | cut -d',' -f3)
    
    echo "📊 Resultados:"
    echo "   Total: $total_count peticiones"
    echo "   ✅ Exitosas: $success_count"
    echo "   ❌ Fallidas: $failed_count"
    echo "   Tiempo Total: ${TOTAL_TIME}s"
    echo "   Throughput: $(echo "scale=2; $total_count / $TOTAL_TIME" | bc) req/s"
    
    if [ ! -z "$latencies" ]; then
        avg_latency=$(echo "$latencies" | awk '{sum+=$1} END {printf "%.4f", sum/NR}')
        min_latency=$(echo "$latencies" | sort -n | head -1)
        max_latency=$(echo "$latencies" | sort -n | tail -1)
        
        echo ""
        echo "📈 Latencias:"
        echo "   Promedio: $(echo "$avg_latency * 1000" | bc) ms"
        echo "   Mínima: $(echo "$min_latency * 1000" | bc) ms"
        echo "   Máxima: $(echo "$max_latency * 1000" | bc) ms"
    fi
    
    echo ""
else
    echo "⏭️  Stress Test omitido"
fi

echo "============================================================================"
echo "✅ TESTS DE CONCURRENCIA COMPLETADOS"
echo "============================================================================"
echo ""
echo "💡 Tips:"
echo "  - Instala GNU parallel para mejor rendimiento: brew install parallel"
echo "  - Usa el script Python para análisis más detallado: uv run python src/test_concurrency.py"
echo ""
