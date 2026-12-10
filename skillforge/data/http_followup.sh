#!/bin/bash
# Item 3 (Scala HTTP in Docker, 7B) and item 4 (HTTP smoke tasks with 14B), run one at a time.
cd "$(dirname "$0")/.." || exit 1
PY=../venv/bin/python
while pgrep -f "smoke2-http_cpp-7b" >/dev/null; do sleep 10; done
STAMP=$(date +%H%M)
echo "=== scala http 7b $(date)"
$PY -u run_benchmark.py data/smoke/http_scala.json --config scalar_repair --seed 42 --model qwen2.5-coder:7b \
    --run-id smoke2-http_scala-7b-$STAMP > data/smoke/http_scala_docker.log 2>&1
grep -E "first=|ERROR" data/smoke/http_scala_docker.log
for L in python javascript java cpp; do
  echo "=== $L http 14b $(date)"
  $PY -u run_benchmark.py data/smoke/http_$L.json --config scalar_repair --seed 42 --model qwen2.5-coder:14b \
      --run-id smoke2-http_$L-14b-$STAMP > data/smoke/http_${L}_14b.log 2>&1
  grep -E "first=|ERROR" data/smoke/http_${L}_14b.log
done
echo "=== finished $(date)"
