#!/bin/bash
# Option B: fresh MBPP+ training run, then a new prompt-evolution round on that evidence.
set -u
cd "$(dirname "$0")/.."
PY=../venv/bin/python
echo "=== start $(date)"
if ! curl -s --max-time 3 http://127.0.0.1:11434/api/tags >/dev/null; then
  echo "starting ollama"; nohup ollama serve >> data/ollama_overnight.log 2>&1 &
  for i in $(seq 1 30); do curl -s --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null && break; sleep 2; done
fi
echo "=== step 1: training run $(date)"
$PY -u run_benchmark.py benchmark/mbpp_plus_240_python.json --split train --config full --seed 42 \
  --model qwen2.5-coder:7b --judge-model llama3.2:3b --run-id train-p0-seed42-04 || { echo "=== training run FAILED $(date)"; exit 1; }
echo "=== step 2: evolution round $(date)"
$PY -u run_evolution.py benchmark/mbpp_plus_240_python.json --model qwen2.5-coder:7b --judge-model llama3.2:3b \
  --seed 42 --max-attempts 3 --proposal-attempts 2 --max-observations 20 --run-id evolution-p0-20261209-01
echo "=== finished with exit code $? $(date)"
