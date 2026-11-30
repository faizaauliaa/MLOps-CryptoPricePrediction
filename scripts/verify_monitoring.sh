#!/usr/bin/env bash
# Verifikasi stack observability (LK-11). Jalankan dari root repo setelah `docker compose up -d --build`.

set -u

section() {
  echo
  echo "=================================================================="
  echo " $1"
  echo "=================================================================="
}

section "1. Status kontainer"
docker compose ps -a

section "2. Endpoint /metrics dari replika model-serving #1 (contoh metrik)"
docker compose exec -T --index 1 model-serving curl -s http://localhost:8080/metrics \
  | grep -E '^(model_http_requests_total|model_predicted_rows_total|model_info|process_resident_memory_bytes)' \
  | head -n 12

section "3. Target scraping Prometheus (http://localhost:9090/targets)"
python3 scripts/prom_query.py targets

section "4. Query Prometheus: jumlah request per replika (5 menit terakhir)"
python3 scripts/prom_query.py query \
  'sum by (replica) (increase(model_http_requests_total{job="model-serving",endpoint="/invocations"}[5m]))'

section "5. Grafana"
curl -s http://localhost:3000/api/health; echo
