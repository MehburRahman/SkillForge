#!/bin/bash
# Step 1 check: the same HTTP smoke tasks as before (7B, scalar_repair, seed 42), now with
# the tested server skeletons. Waits for the overnight auto run so the two never share Ollama.
cd "$(dirname "$0")/.." || exit 1
PY=../venv/bin/python
while pgrep -f "hidden-p0-seed42-auto-03" >/dev/null; do sleep 20; done
STAMP=$(date +%H%M)
for L in python javascript java cpp; do
  echo "=== $L http 7b skeleton $(date)"
  $PY -u run_benchmark.py data/smoke/http_$L.json --config scalar_repair --seed 42 --model qwen2.5-coder:7b \
      --run-id smoke3-http_$L-7b-skeleton-$STAMP > data/smoke/http_${L}_skeleton.log 2>&1
  grep -E "first=|ERROR" data/smoke/http_${L}_skeleton.log
done
echo "=== tests $(date)"
$PY -m pytest -q tests > data/full_pytest_skeleton.log 2>&1
tail -2 data/full_pytest_skeleton.log
echo "=== finished $(date)"
