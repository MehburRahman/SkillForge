#!/bin/bash
# Hidden-split comparison: same prompt (P0), config, seed and judge; only the generator differs.
set -u
cd "$(dirname "$0")/.."
PY=../venv/bin/python
echo "=== start $(date)"
for M in auto qwen2.5-coder:7b qwen2.5-coder:14b; do
  ID="hidden-p0-seed42-$(echo $M | sed 's/qwen2.5-coder://')-01"
  echo "=== model $M run $ID $(date)"
  $PY -u run_benchmark.py benchmark/mbpp_plus_240_python.json --split hidden --config full --seed 42 \
    --prompt-id P0 --model "$M" --judge-model llama3.2:3b --run-id "$ID" || echo "=== $M FAILED $(date)"
done
echo "=== finished $(date)"
