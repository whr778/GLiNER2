#!/bin/bash
# Zero-shot eb23a on the Russian CC-News test split, then the box terminates.
# The training launch is a separate box: ccnews_ru_train_launch.sh
# Stops: JOB_TIMEOUT 3h, HARD_DEADLINE 4h, terminate on the normal path.
set -uo pipefail
cd "$(dirname "$0")/../.."
export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[ru-zs] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }
CFG=tools/train/config/ccnews/cc-news-ru-grok47-eb23a.yaml
[ -f "$CFG" ] || { echo "[ru-zs] *** REFUSING TO LAUNCH -- $CFG missing ***"; exit 6; }
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[ru-zs] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }
export CFG
export CKPT=whr778/gliner2-eb23a
export JOB_TIMEOUT=${JOB_TIMEOUT:-10800}
export HARD_DEADLINE=${HARD_DEADLINE:-14400}
export JOB="bash tools/lambda/ccnews_ru_zeroshot_job.sh"
export NAME=${NAME:-ccnews-ru-eb23a-zeroshot}
echo "[ru-zs] commit $EXPECT_COMMIT | checkpoint $CKPT | logs -> ccnews-ru-grok47-eb23a-zeroshot/"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
