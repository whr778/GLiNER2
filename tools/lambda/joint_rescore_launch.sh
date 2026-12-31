#!/bin/bash
# ONE greedy+joint blind-test rescore of the published ev34/ev35/ev36/eb25b-balanced
# Hub checkpoints. eb26a and full-mix eb25b are absent from the Hub and are not scored.
#
#   bash tools/lambda/joint_rescore_launch.sh
#
# Stops: JOB_TIMEOUT 16 h, HARD_DEADLINE 17 h, terminate on the normal path.
# A100 first: the 20,602-doc eb25b-balanced joint pass is the long pole.
set -uo pipefail
NAME=${NAME:-joint-rescore-20261231}
DEST=${DEST:-joint_rescore_20261231}
CFG=tools/train/config/ab/ev36-wiki-combo.yaml

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[$NAME] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }

[ -n "${HF_TOKEN:-}" ] || { echo "[$NAME] *** REFUSING TO LAUNCH -- HF_TOKEN is empty ***"; exit 2; }
[ -n "${LAMBDA_API_KEY:-}" ] || { echo "[$NAME] *** REFUSING TO LAUNCH -- LAMBDA_API_KEY is empty ***"; exit 2; }

uv run python - <<'PROBE' || { echo "[$NAME] *** REFUSING TO LAUNCH -- HF_TOKEN cannot write ***"; exit 2; }
import io, os, sys, uuid
from huggingface_hub import HfApi
tok = os.environ["HF_TOKEN"].strip()
api = HfApi(token=tok)
repo = "whr778/gliner2-run-logs"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
probe = f"_write_probe_{uuid.uuid4().hex}.txt"
api.upload_file(path_or_fileobj=io.BytesIO(b"joint rescore write probe\n"),
                path_in_repo=probe, repo_id=repo, repo_type="dataset")
api.delete_file(probe, repo, repo_type="dataset")
print(f"[launch] hub write OK as {api.whoami().get('name')}")
PROBE

for cfg in \
  tools/train/config/ab/ev36-wiki-combo.yaml \
  tools/train/config/ab/ev36-wiki-control.yaml \
  tools/train/config/ab/ev35-wiki-control.yaml \
  tools/train/config/ab/ev35-wiki-desc.yaml \
  tools/train/config/ab/ev35-wiki-entrole.yaml \
  tools/train/config/ab/ev35-wiki-structgeom.yaml \
  tools/train/config/ab/ev35-wiki-spancontent.yaml \
  tools/train/config/ab/ev35-wiki-spanbetween.yaml \
  tools/train/config/ab/ev34-control.yaml \
  tools/train/config/ab/ev34-noneg.yaml \
  tools/train/config/ab/ev34-inj1.yaml \
  tools/train/config/ab/ev34-lr5e4.yaml \
  tools/train/config/ab/ev35-wojood-control.yaml \
  tools/train/config/ab/ev35-wojood-structgeom.yaml \
  tools/train/config/base/eb25b-balanced.yaml
do
  uv run python tools/train/check_corpora_fetchable.py --config "$cfg" --offline \
    || { echo "[$NAME] *** REFUSING TO LAUNCH -- $cfg has an unfetchable corpus ***"; exit 3; }
done

export JOB_TIMEOUT=${JOB_TIMEOUT:-57600}
export HARD_DEADLINE=${HARD_DEADLINE:-61200}
echo "[$NAME] commit $EXPECT_COMMIT | logs -> $DEST/"
exec env NAME="$NAME" JOB="DEST=$DEST bash tools/lambda/joint_rescore_job.sh" \
     CFG="$CFG" TYPES="${TYPES:-gpu_1x_a100_sxm4 gpu_1x_a10}" \
     bash tools/lambda/launch_when_available.sh
