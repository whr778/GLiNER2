#!/bin/bash
# WikiEvents task-group shuffle off. One variable against the 2026-12-02
# loguniform run, which shuffled task groups on every training sample.
#
# The box clones EXPECT_COMMIT, so this refuses a commit that is not on origin.
set -uo pipefail
cd "$(dirname "$0")/../.."

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[noshuffle] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

CFG=tools/train/config/ab/wikievents-eb23a-noshuffle.yaml
[ -f "$CFG" ] || { echo "[noshuffle] missing $CFG"; exit 2; }
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[noshuffle] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

OUTDIR=./out/events/wikievents-eb23a-noshuffle
REPO=whr778/gliner2-wikievents-eb23a-noshuffle
DEST=wikievents_eb23a_noshuffle
export JOB_TIMEOUT=${JOB_TIMEOUT:-28800}
export HARD_DEADLINE=${HARD_DEADLINE:-32400}
export JOB="CFG=$CFG OUTDIR=$OUTDIR REPO=$REPO DEST=$DEST PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-wikievents-noshuffle}
echo "[noshuffle] commit $EXPECT_COMMIT"
echo "[noshuffle] job_timeout=${JOB_TIMEOUT}s hard_deadline=${HARD_DEADLINE}s"
echo "[noshuffle] model -> $REPO"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
