#!/bin/bash
cd "$(dirname "$0")/.." || exit 1
while pgrep -f "data/http_followup.sh" >/dev/null; do sleep 20; done
echo "=== scala http 7b recheck $(date)"
../venv/bin/python -u run_benchmark.py data/smoke/http_scala.json --config scalar_repair --seed 42 --model qwen2.5-coder:7b \
    --run-id smoke3-http_scala-7b-$(date +%H%M) > data/smoke/http_scala_recheck.log 2>&1
grep -E "first=|ERROR" data/smoke/http_scala_recheck.log
echo "=== done $(date)"
