#!/bin/bash
# Option 4 cold-start pair. One arm per invocation, on its own box.
#
#   ARM=control   bash tools/lambda/roles4_launch.sh
#   ARM=treatment bash tools/lambda/roles4_launch.sh
#
# Both arms cold-start jhu-clsp/mmBERT-base with the eb23a boundary head.
# The train file is the only difference. The box clones EXPECT_COMMIT, so this
# refuses to launch a commit that is not already on origin.
set -uo pipefail
cd "$(dirname "$0")/../.."
ARM=${ARM:?ARM=control or ARM=treatment}
case "$ARM" in control|treatment) ;; *) echo "ARM must be control or treatment"; exit 2;; esac

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[roles4] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

CFG=tools/train/config/ab/roles4-$ARM.yaml
uv run python tools/train/check_roles4_pair.py \
  || { echo "[roles4] *** REFUSING TO LAUNCH -- the pair check failed ***"; exit 3; }
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[roles4] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

export JOB_TIMEOUT=${JOB_TIMEOUT:-43200}
export HARD_DEADLINE=${HARD_DEADLINE:-46800}
export JOB="CFG=$CFG OUTDIR=./out/roles4-$ARM REPO=whr778/gliner2-roles4-$ARM DEST=roles4_$ARM PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-roles4-$ARM}
echo "[roles4] arm=$ARM commit $EXPECT_COMMIT"
echo "[roles4] job_timeout=${JOB_TIMEOUT}s hard_deadline=${HARD_DEADLINE}s"
echo "[roles4] model -> whr778/gliner2-roles4-$ARM"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
