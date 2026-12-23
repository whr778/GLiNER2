#!/bin/bash
# EV35/EV36 parallel A/B launcher: one arm per invocation on its own 1x GPU box.
#
#   SERIES=ev35 ARM=wiki-control|wiki-desc|wiki-entrole|wiki-structgeom|wiki-spancontent|wiki-spanbetween|wojood-control|wojood-structgeom \
#     bash tools/lambda/ev35_ab_launch.sh
#   SERIES=ev36 ARM=wiki-control|wiki-combo \
#     bash tools/lambda/ev35_ab_launch.sh
#
# Refuses if HEAD is not pushed to origin/$BRANCH or if any corpus is unfetchable.
# Every box gets JOB_TIMEOUT + HARD_DEADLINE + idle_guard + normal-path terminate.
set -uo pipefail
cd "$(dirname "$0")/../.."

SERIES=${SERIES:-ev35}
ARM=${ARM:?ARM required}
case "${SERIES}:${ARM}" in
  ev35:wiki-control|ev35:wiki-desc|ev35:wiki-entrole|ev35:wiki-structgeom|ev35:wiki-spancontent|ev35:wiki-spanbetween|ev35:wojood-control|ev35:wojood-structgeom) ;;
  ev36:wiki-control|ev36:wiki-combo) ;;
  *) echo "[${SERIES}] unknown SERIES:ARM: ${SERIES}:${ARM}"; exit 2 ;;
esac

# Load credentials from ~/.zshrc when invoked from non-interactive shell.
if [ -z "${LAMBDA_API_KEY:-}" ] || [ -z "${HF_TOKEN:-}" ]; then
  eval "$(python3 - <<'PY'
import os, pathlib, re, shlex
rc = pathlib.Path.home() / ".zshrc"
if rc.exists():
    txt = rc.read_text(errors="ignore")
    for var in ("LAMBDA_API_KEY", "HF_TOKEN"):
        if os.environ.get(var):
            continue
        m = re.findall(rf"^\s*export\s+{var}=(.+?)\s*$", txt, flags=re.M)
        if m:
            val = m[-1].strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            print(f"export {var}={shlex.quote(val)}")
PY
)"
fi
: "${LAMBDA_API_KEY:?LAMBDA_API_KEY missing}"
: "${HF_TOKEN:?HF_TOKEN missing}"

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git -c url."git@github.com:".insteadOf="https://github.com/" fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[ev35] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

export CFG="tools/train/config/ab/${SERIES}-${ARM}.yaml"
export CKPT="whr778/gliner2-eb23a"
[ -f "$CFG" ] || { echo "[${SERIES}] missing $CFG"; exit 2; }
uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[${SERIES}] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

OUTDIR="./out/ab/${SERIES}-${ARM}"
REPO="whr778/gliner2-${SERIES}-${ARM}"
DEST="${SERIES}_${ARM//-/_}"
export JOB_TIMEOUT=${JOB_TIMEOUT:-14400}
export HARD_DEADLINE=${HARD_DEADLINE:-18000}
export REGIONS=${REGIONS:-"us-east-1 us-west-2 us-south-1 us-south-2 us-south-3 us-midwest-1"}
export JOB="CFG=$CFG OUTDIR=$OUTDIR REPO=$REPO DEST=$DEST PROBE=0 COREF_READOUT=0 KEEP_BATCH_SHAPE=1 bash tools/lambda/event_base_run.sh"
export NAME=${NAME:-${SERIES}-${ARM}}
echo "[${SERIES}] arm=$ARM commit=$EXPECT_COMMIT regions='$REGIONS'"
echo "[${SERIES}] job_timeout=${JOB_TIMEOUT}s hard_deadline=${HARD_DEADLINE}s"
echo "[${SERIES}] model -> $REPO | logs -> whr778/gliner2-run-logs/$DEST/"
exec env NAME="$NAME" JOB="$JOB" TYPES="${TYPES:-gpu_1x_a100_sxm4}" \
  bash tools/lambda/launch_when_available.sh
