#!/bin/bash
# One cell of the WikiEvents classification x loss_reduction grid.
#
#   ARM=eventcls|rolecls|eventrole REDUCTION=global|sum|per_query \
#     bash tools/lambda/wikievents_reduction_launch.sh
#
# global eventcls and global rolecls already finished. This script refuses
# those two so a grid launch cannot train them again.
#
# The box clones EXPECT_COMMIT, so this refuses a commit that is not on origin.
set -uo pipefail
cd "$(dirname "$0")/../.."

ARM=${ARM:?ARM=eventcls|rolecls|eventrole}
REDUCTION=${REDUCTION:?REDUCTION=global|sum|per_query}
case "$ARM" in
  eventcls|rolecls|eventrole) ;;
  *) echo "[reduction] bad ARM $ARM"; exit 2 ;;
esac
case "$REDUCTION" in
  global|sum|per_query) ;;
  *) echo "[reduction] bad REDUCTION $REDUCTION"; exit 2 ;;
esac
if [ "$REDUCTION" = "global" ] && [ "$ARM" != "eventrole" ]; then
  echo "[reduction] *** REFUSING $ARM global -- that cell already ran ***"
  exit 4
fi

if [ "$REDUCTION" = "global" ]; then
  tag=$ARM
elif [ "$REDUCTION" = "per_query" ]; then
  tag=${ARM}-perquery
else
  tag=${ARM}-sum
fi

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[reduction] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

CFG=tools/train/config/ab/wikievents-eb23a-${tag}.yaml
[ -f "$CFG" ] || { echo "[reduction] missing $CFG"; exit 2; }
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[reduction] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

OUTDIR=./out/events/wikievents-eb23a-${tag}
REPO=whr778/gliner2-wikievents-eb23a-${tag}
DEST=wikievents_eb23a_${tag//-/_}
export JOB_TIMEOUT=${JOB_TIMEOUT:-28800}
export HARD_DEADLINE=${HARD_DEADLINE:-32400}
export JOB="CFG=$CFG OUTDIR=$OUTDIR REPO=$REPO DEST=$DEST PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-wikievents-${tag}}
echo "[reduction] arm=$ARM reduction=$REDUCTION commit $EXPECT_COMMIT"
echo "[reduction] job_timeout=${JOB_TIMEOUT}s hard_deadline=${HARD_DEADLINE}s"
echo "[reduction] model -> $REPO"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
