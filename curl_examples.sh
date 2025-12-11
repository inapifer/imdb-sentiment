#!/bin/bash
# ============================================================================
# IMDB Sentiment Analysis API - Ejemplos con curl
# ============================================================================
# Asegúrate de que la API esté corriendo:
#   uv run uvicorn src.api:app --reload
# ============================================================================

echo "🚀 IMDB Sentiment Analysis API - Ejemplos con curl"
echo ""

# Colores para output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

API_URL="http://localhost:8000"

# ============================================================================
# 1. HEALTH CHECK
# ============================================================================
echo -e "${BLUE}1️⃣  Health Check${NC}"
echo "curl ${API_URL}/health"
echo ""
curl -s ${API_URL}/health | jq .
echo ""
echo "---"
echo ""

# ============================================================================
# 2. RESEÑA POSITIVA
# ============================================================================
echo -e "${GREEN}2️⃣  Reseña Positiva${NC}"
echo 'curl -X POST '${API_URL}'/predict \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '"'"'{"review_text": "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged from start to finish. Highly recommend it!"}'"'"
echo ""
curl -s -X POST ${API_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged from start to finish. Highly recommend it!"}' \
  | jq .
echo ""
echo "---"
echo ""

# ============================================================================
# 3. RESEÑA NEGATIVA
# ============================================================================
echo -e "${YELLOW}3️⃣  Reseña Negativa${NC}"
echo 'curl -X POST '${API_URL}'/predict \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '"'"'{"review_text": "Terrible movie. Complete waste of time and money. The acting was poor and the story made no sense."}'"'"
echo ""
curl -s -X POST ${API_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Terrible movie. Complete waste of time and money. The acting was poor and the story made no sense."}' \
  | jq .
echo ""
echo "---"
echo ""

# ============================================================================
# 4. RESEÑA CORTA
# ============================================================================
echo -e "${GREEN}4️⃣  Reseña Corta (Positiva)${NC}"
echo 'curl -X POST '${API_URL}'/predict \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '"'"'{"review_text": "Amazing film!"}'"'"
echo ""
curl -s -X POST ${API_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Amazing film!"}' \
  | jq .
echo ""
echo "---"
echo ""

# ============================================================================
# 5. MEDIR LATENCIA
# ============================================================================
echo -e "${BLUE}5️⃣  Medir Latencia${NC}"
echo 'curl -X POST '${API_URL}'/predict \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '"'"'{"review_text": "Great movie with excellent performances!"}'"'"' \'
echo '  -w "\nTime Total: %{time_total}s\n"'
echo ""
curl -s -X POST ${API_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "Great movie with excellent performances!"}' \
  -w "\n⏱️  Time Total: %{time_total}s\n" \
  | jq .
echo ""
echo "---"
echo ""

# ============================================================================
# 6. RESEÑA MIXTA (Edge Case)
# ============================================================================
echo -e "${YELLOW}6️⃣  Reseña Mixta (Edge Case)${NC}"
echo 'curl -X POST '${API_URL}'/predict \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '"'"'{"review_text": "The special effects were amazing, but the story was quite weak and the characters were underdeveloped."}'"'"
echo ""
curl -s -X POST ${API_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{"review_text": "The special effects were amazing, but the story was quite weak and the characters were underdeveloped."}' \
  | jq .
echo ""
echo "---"
echo ""

# ============================================================================
# 7. BENCHMARK SIMPLE (10 requests)
# ============================================================================
echo -e "${BLUE}7️⃣  Benchmark Simple (10 requests)${NC}"
echo "Ejecutando 10 requests para medir latencia promedio..."
echo ""

TOTAL_TIME=0
COUNT=10

for i in $(seq 1 $COUNT); do
  TIME=$(curl -s -X POST ${API_URL}/predict \
    -H "Content-Type: application/json" \
    -d '{"review_text": "Great movie!"}' \
    -w "%{time_total}" \
    -o /dev/null)
  TOTAL_TIME=$(echo "$TOTAL_TIME + $TIME" | bc)
  echo -n "."
done

AVG_TIME=$(echo "scale=4; $TOTAL_TIME / $COUNT" | bc)
echo ""
echo ""
echo "📊 Resultados del Benchmark:"
echo "   Requests: $COUNT"
echo "   Tiempo Total: ${TOTAL_TIME}s"
echo "   Latencia Promedio: ${AVG_TIME}s ($(echo "$AVG_TIME * 1000" | bc)ms)"
echo ""

# ============================================================================
# 8. ERROR HANDLING (Request inválido)
# ============================================================================
echo "---"
echo ""
echo -e "${YELLOW}8️⃣  Error Handling (Request sin texto)${NC}"
echo 'curl -X POST '${API_URL}'/predict \'
echo '  -H "Content-Type: application/json" \'
echo '  -d '"'"'{}'"'"
echo ""
curl -s -X POST ${API_URL}/predict \
  -H "Content-Type: application/json" \
  -d '{}' \
  | jq .
echo ""

echo "============================================================================"
echo -e "${GREEN}✅ Ejemplos completados${NC}"
echo "============================================================================"
echo ""
echo "💡 Tips:"
echo "  - Instala jq para formato pretty: brew install jq"
echo "  - Para medir solo latencia: añade -w '\n%{time_total}s\n' -o /dev/null"
echo "  - Para ver headers: añade -v o -i"
echo ""
