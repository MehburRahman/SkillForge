#!/bin/zsh
cd /Users/abir/Documents/CSE499/Latest-3/CSE499/skillforge
while pgrep -f http_skeleton_smoke.sh >/dev/null; do sleep 20; done
echo "=== java http 7b skeleton rerun $(date)"
../venv/bin/python -u run_benchmark.py data/smoke/http_java.json --config scalar_repair --seed 42 --model qwen2.5-coder:7b --run-id smoke3-http_java-7b-skeleton2-$(date +%H%M) > data/smoke/http_java_skeleton2.log 2>&1
grep -E "first=" data/smoke/http_java_skeleton2.log
echo "auto-04 start $(date)"
../venv/bin/python -u run_benchmark.py benchmark/mbpp_plus_240_python.json --split hidden --config full --seed 42 --prompt-id P0 --model auto --judge-model llama3.2:3b --run-id hidden-p0-seed42-auto-04 > data/hidden_auto04.log 2>&1
echo "auto-04 finished $(date) exit $?"
