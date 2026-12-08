#!/bin/bash
# Fine-tune eb23a on the Russian CC-News split. Launch this only after the
# zero-shot instance has terminated. The box terminates itself.
# Stops: JOB_TIMEOUT 8h on train.py and on the wrapper, HARD_DEADLINE 9h.
# The config is batch 4 x accumulation 4 (effective 16). KEEP_BATCH_SHAPE=1
# so a 40GB card does not put the micro-batch back to 8, which OOM'd.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[ru-train] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }
CFG=tools/train/config/ccnews/cc-news-ru-grok47-eb23a.yaml
[ -f "$CFG" ] || { echo "[ru-train] *** REFUSING TO LAUNCH -- $CFG missing ***"; exit 6; }
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[ru-train] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }
uv run python tools/train/check_label_menus.py --config "$CFG" \
  || { echo "[ru-train] *** REFUSING TO LAUNCH -- classification menus disagree ***"; exit 4; }
export CFG
export CKPT=whr778/gliner2-eb23a
export JOB_TIMEOUT=${JOB_TIMEOUT:-28800}
export HARD_DEADLINE=${HARD_DEADLINE:-32400}
export JOB="CFG=$CFG OUTDIR=./out/cc-news-ru-grok47-eb23a REPO=whr778/gliner2-cc-news-ru-grok47-eb23a DEST=cc_news_ru_grok47_eb23a PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-cc-news-ru-grok47-eb23a}
echo "[ru-train] commit $EXPECT_COMMIT | model -> whr778/gliner2-cc-news-ru-grok47-eb23a"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
