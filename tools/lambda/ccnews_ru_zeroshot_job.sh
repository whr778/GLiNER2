#!/bin/bash
# Zero-shot of whr778/gliner2-eb23a on the Russian CC-News blind test.
# Does not train. Bootstrap downloads the checkpoint (CKPT) and the corpus (CFG).
# Gold-menu is scored first and kept. --model-schema is the second pass.
# Batch size 1: one document encodes to about 21,000 tokens.
set -uo pipefail
cd ~/gliner2
export PATH="$HOME/.local/bin:$PATH"
export HF_TOKEN=$(cat ~/.hf_token)
export GLINER2_STRICT_ATTN=1
PY=./.venv/bin/python
CFG=tools/train/config/ccnews/cc-news-ru-grok47-eb23a.yaml
CKPT=$HOME/ckpt/gliner2-eb23a
DEST=ccnews-ru-grok47-eb23a-zeroshot
OUT=out/cc-news-ru-grok47-eb23a
source tools/lambda/_publish.sh

fail() {
  echo "[ru-zs] *** FATAL: $* ***"
  printf '%s\n' "[ru-zs] *** FATAL: $* ***" > "$HOME/fatal.txt"
  args=("$HOME/fatal.txt")
  [ -s "$HOME/gold.log" ] && args+=("$HOME/gold.log")
  [ -s "$HOME/model.log" ] && args+=("$HOME/model.log")
  publish "$DEST" "${args[@]}" || echo "[ru-zs] the failure note did not reach the hub"
  exit 1
}

echo "[ru-zs] ===== START $(date -u) | $(git rev-parse --short HEAD) | whr778/gliner2-eb23a ====="
[ -s "$CKPT/model.safetensors" ] || fail "no weights at $CKPT"
[ -s "$CKPT/config.json" ] || fail "no config.json at $CKPT"

$PY - "$CKPT/config.json" <<'PY' || fail "checkpoint schema is not eb23a"
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
schema = cfg.get("default_schema") or {}
events = len(schema.get("events") or {})
relations = len(schema.get("relations") or [])
print(
    f"[treatment-gate] zero-shot checkpoint=whr778/gliner2-eb23a "
    f"events={events} relations={relations}",
    flush=True,
)
if events != 318 or relations != 904:
    raise SystemExit(1)
PY

score() {
  local tag=$1
  local logfile=$2
  shift 2
  echo "[ru-zs] $tag $(date -u)"
  $PY -u tools/train/eval.py --config "$CFG" --checkpoint "$CKPT" --split test --batch-size 1 "$@" \
    > "$logfile" 2>&1
  local rc=$?
  cat "$logfile"
  return "$rc"
}

score gold-menu "$HOME/gold.log" --no-model-schema || fail "gold-menu eval failed"
[ -s "$OUT/test_metrics.json" ] || fail "gold-menu metrics were not written"
cp "$OUT/test_metrics.json" "$HOME/test_metrics_gold.json"

if score model-schema "$HOME/model.log" --model-schema; then
  [ -s "$OUT/test_metrics.json" ] || fail "model-schema metrics were not written"
  cp "$OUT/test_metrics.json" "$HOME/test_metrics.json"
else
  echo "[ru-zs] model-schema eval failed; gold-menu metrics are kept"
  printf '%s\n' "[ru-zs] model-schema eval failed" > "$HOME/model_schema_failed.txt"
fi

PUBLISH_FILES=("$HOME/test_metrics_gold.json" "$HOME/gold.log" "$CFG")
[ -s "$HOME/test_metrics.json" ] && PUBLISH_FILES+=("$HOME/test_metrics.json" "$HOME/model.log")
[ -s "$HOME/model_schema_failed.txt" ] && PUBLISH_FILES+=("$HOME/model_schema_failed.txt" "$HOME/model.log")
publish "$DEST" "${PUBLISH_FILES[@]}" || fail "publish failed"
echo "[ru-zs] ===== DONE $(date -u) ====="
