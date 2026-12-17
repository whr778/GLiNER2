#!/bin/bash
# CASIE and CMNEE event-type plus role replications. One box per ARM.
# The box clones EXPECT_COMMIT, so this refuses a commit that is not on origin.
#
#   ARM=casie-control bash tools/lambda/eventrole_replicate_launch.sh
set -uo pipefail
cd "$(dirname "$0")/../.."

ARM=${ARM:?set ARM to casie-control, casie-eventrole, cmnee-control, or cmnee-eventrole}

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[$ARM] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

case "$ARM" in
  casie-control)
    CFG=tools/train/config/ab/casie-eb23a-control.yaml
    OUTDIR=./out/events/casie-eb23a-control
    REPO=whr778/gliner2-casie-eb23a-control
    DEST=casie_eb23a_control
    export JOB_TIMEOUT=${JOB_TIMEOUT:-36000}
    export HARD_DEADLINE=${HARD_DEADLINE:-39600}
    ;;
  casie-eventrole)
    CFG=tools/train/config/ab/casie-eb23a-eventrole.yaml
    OUTDIR=./out/events/casie-eb23a-eventrole
    REPO=whr778/gliner2-casie-eb23a-eventrole
    DEST=casie_eb23a_eventrole
    export JOB_TIMEOUT=${JOB_TIMEOUT:-36000}
    export HARD_DEADLINE=${HARD_DEADLINE:-39600}
    ;;
  cmnee-control)
    CFG=tools/train/config/ab/cmnee-eb23a-control.yaml
    OUTDIR=./out/events/cmnee-eb23a-control
    REPO=whr778/gliner2-cmnee-eb23a-control
    DEST=cmnee_eb23a_control
    export JOB_TIMEOUT=${JOB_TIMEOUT:-64800}
    export HARD_DEADLINE=${HARD_DEADLINE:-72000}
    ;;
  cmnee-eventrole)
    CFG=tools/train/config/ab/cmnee-eb23a-eventrole.yaml
    OUTDIR=./out/events/cmnee-eb23a-eventrole
    REPO=whr778/gliner2-cmnee-eb23a-eventrole
    DEST=cmnee_eb23a_eventrole
    export JOB_TIMEOUT=${JOB_TIMEOUT:-64800}
    export HARD_DEADLINE=${HARD_DEADLINE:-72000}
    ;;
  *)
    echo "[eventrole] unknown ARM=$ARM" >&2
    exit 2
    ;;
esac

uv run python tools/train/check_corpora_fetchable.py --config "$CFG" \
  || { echo "[$ARM] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

export JOB="CFG=$CFG OUTDIR=$OUTDIR REPO=$REPO DEST=$DEST PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-$ARM}
echo "[$ARM] commit $EXPECT_COMMIT"
echo "[$ARM] job_timeout=${JOB_TIMEOUT}s hard_deadline=${HARD_DEADLINE}s"
echo "[$ARM] model -> $REPO"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
