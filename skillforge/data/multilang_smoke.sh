#!/bin/bash
# Short end-to-end check of every language with the real model: 3 MBPP+ tasks per
# language (function mode) and 1 HTTP task per language. Not a benchmark result.
cd "$(dirname "$0")/.." || exit 1
PY=../venv/bin/python
mkdir -p data/smoke
$PY - <<'PYEOF'
import json
for lang in ("cpp", "java", "javascript", "scala"):
    data = json.load(open(f"benchmark/mbpp_plus_{lang}.json"))
    picked = [t for t in data["tasks"] if t["split"] == "train"][:3]
    json.dump({**data, "tasks": picked}, open(f"data/smoke/mbpp_{lang}.json", "w"), indent=1)
for lang in ("python", "javascript", "java", "cpp", "scala"):
    data = json.load(open(f"data/{lang}_http.json"))
    tasks = data["tasks"] if isinstance(data, dict) else data
    first = tasks[:1]
    out = {**data, "tasks": first} if isinstance(data, dict) else first
    json.dump(out, open(f"data/smoke/http_{lang}.json", "w"), indent=1)
PYEOF
STAMP=$(date +%Y%m%d-%H%M)
echo "=== smoke start $(date)"
for f in data/smoke/mbpp_*.json data/smoke/http_*.json; do
  name=$(basename "$f" .json)
  echo "=== $name $(date)"
  $PY -u run_benchmark.py "$f" --config scalar_repair --seed 42 --model qwen2.5-coder:7b \
      --run-id "smoke-$name-$STAMP" > "data/smoke/$name.log" 2>&1
  grep -E "first=|Traceback|Error:" "data/smoke/$name.log" | head -10
done
echo "=== smoke finished $(date)"
