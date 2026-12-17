#!/bin/bash
# WikiEvents argument-role classification treatment. One box. No event-type
# classification. The control is the published 2026-12-02 loguniform run and
# is not retrained.
#
# The box clones EXPECT_COMMIT, so this refuses a commit that is not on origin.
set -uo pipefail
cd "$(dirname "$0")/../.."

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[rolecls] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

CFG=tools/train/config/ab/wikievents-eb23a-rolecls.yaml
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[rolecls] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

export JOB_TIMEOUT=${JOB_TIMEOUT:-28800}
export HARD_DEADLINE=${HARD_DEADLINE:-32400}
export JOB="CFG=$CFG OUTDIR=./out/events/wikievents-eb23a-rolecls REPO=whr778/gliner2-wikievents-eb23a-rolecls DEST=wikievents_eb23a_rolecls PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-wikievents-rolecls}
echo "[rolecls] commit $EXPECT_COMMIT"
echo "[rolecls] job_timeout=${JOB_TIMEOUT}s hard_deadline=${HARD_DEADLINE}s"
echo "[rolecls] model -> whr778/gliner2-wikievents-eb23a-rolecls"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
