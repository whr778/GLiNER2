#!/bin/bash
# After the zero-shot instance named by ID is gone, and its gold metrics are
# on the Hub, launch the training box. Does not launch if those metrics are missing.
set -uo pipefail
ID=${ID:?zero-shot instance id required}
cd "$(dirname "$0")/../.."
echo "[watch] start $(date -u) id=$ID"

status=""
for _ in $(seq 1 240); do
  status=$(curl -s -u "$LAMBDA_API_KEY:" https://cloud.lambda.ai/api/v1/instances \
    | python3 -c "
import json, sys
d = json.load(sys.stdin)
found = ''
for x in (d.get('data') or []):
    if x.get('id') == '$ID':
        found = x.get('status') or 'present'
print(found)
")
  echo "[watch] $(date -u) status=${status:-absent}"
  [ -z "$status" ] && break
  sleep 60
done

ok=0
for _ in $(seq 1 20); do
  if uv run python - <<'PY'
import os, sys
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"].strip())
files = set(api.list_repo_files("whr778/gliner2-run-logs", repo_type="dataset"))
need = "ccnews-ru-grok47-eb23a-zeroshot/test_metrics_gold.json"
print("gold_metrics", need in files)
raise SystemExit(0 if need in files else 1)
PY
  then
    ok=1
    break
  fi
  echo "[watch] gold metrics not on the hub yet $(date -u)"
  sleep 30
done

if [ "$ok" != 1 ]; then
  echo "[watch] NOT launching train: gold metrics were not published $(date -u)"
  exit 1
fi

echo "[watch] launching train $(date -u)"
bash tools/lambda/ccnews_ru_train_launch.sh
echo "[watch] train launch rc=$? $(date -u)"
