#!/bin/bash
# One Thai NER v2.2 retrain with a description on every label. The glosses
# are already in data/thainer_v2_2.{train,val,test}.jsonl and uploaded to
# whr778/thainer_v2_2. This run does not publish over the bare control or
# the partial-gloss checkpoint.
#
#   bash tools/lambda/thainer_desc_full_launch.sh
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
EXP=thainer-desc-full
CFG=tools/train/config/ner/thainer-v2.2-segmented-desc-full.yaml
JOB_FILE=tools/lambda/thainer_desc_full_job.sh

[ -f "$CFG" ] || { echo "[$EXP] *** REFUSING TO LAUNCH -- $CFG missing ***"; exit 6; }
[ -f "$JOB_FILE" ] || { echo "[$EXP] *** REFUSING TO LAUNCH -- $JOB_FILE missing ***"; exit 6; }
grep -q 'output_dir: ./out/thainer-v2.2-segmented-desc-full' "$CFG" \
  && grep -q 'word_splitter: "segmented:th"' "$CFG" \
  && grep -q 'num_epochs: 6' "$CFG" \
  && grep -q 'batch_size: 8' "$CFG" \
  && grep -q 'gradient_accumulation_steps: 2' "$CFG" \
  && grep -q 'seed: 42' "$CFG" \
  && grep -q 'metric_for_best: eval_entity_strict_micro_f1' "$CFG" \
  && grep -q 'pretrained: whr778/gliner2-eb23a' "$CFG" \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- $CFG is not the full-label description run ***"; exit 8; }
uv run python - "$JOB_FILE" "$CFG" <<'PY' || { echo "[$EXP] *** REFUSING TO LAUNCH -- job config != $CFG ***"; exit 8; }
import pathlib, sys
job, cfg = sys.argv[1:]
text = pathlib.Path(job).read_text(encoding="utf-8")
start = text.index("cat > tools/train/config/ner/thainer-v2.2-segmented-desc-full.yaml <<'EOF'\n")
start = text.index("\n", start) + 1
end = text.index("\nEOF\n", start)
embedded = text[start:end] + "\n"
on_disk = pathlib.Path(cfg).read_text(encoding="utf-8")
if embedded != on_disk:
    sys.exit(1)
PY

if [ -z "${HF_TOKEN:-}" ] || [ -z "${LAMBDA_API_KEY:-}" ]; then
  _zshrc_var() {
    uv run python - "$1" <<'PY'
import shlex, sys
from pathlib import Path
want = sys.argv[1]
zshrc = Path.home() / ".zshrc"
val = ""
if zshrc.is_file():
    for raw in zshrc.read_text(encoding="utf-8").splitlines():
        s = raw.strip()
        if not s.startswith("export "):
            continue
        try:
            parts = shlex.split(s, comments=True)
        except ValueError:
            continue
        for token in parts[1:]:
            if "=" in token:
                k, v = token.split("=", 1)
                if k == want:
                    val = v
print(val, end="")
PY
  }
  [ -n "${HF_TOKEN:-}" ] || export HF_TOKEN="$(_zshrc_var HF_TOKEN)"
  [ -n "${LAMBDA_API_KEY:-}" ] || export LAMBDA_API_KEY="$(_zshrc_var LAMBDA_API_KEY)"
fi
[ -n "${HF_TOKEN:-}" ] || { echo "[$EXP] *** REFUSING TO LAUNCH -- HF_TOKEN is empty ***"; exit 1; }
[ -n "${LAMBDA_API_KEY:-}" ] || { echo "[$EXP] *** REFUSING TO LAUNCH -- LAMBDA_API_KEY is empty ***"; exit 1; }

echo "[$EXP] hub write probe $(date -u)"
uv run python - <<'PY' || { echo "[$EXP] *** REFUSING TO LAUNCH -- HF_TOKEN cannot write ***"; exit 1; }
import io, os, sys, uuid
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN", "").strip()
if not tok:
    print("[thainer-desc-full] HF_TOKEN is EMPTY")
    sys.exit(1)
api = HfApi(token=tok)
repo = "whr778/gliner2-run-logs"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
probe = f"_write_probe_{uuid.uuid4().hex}.txt"
api.upload_file(path_or_fileobj=io.BytesIO(b"thainer desc full write probe\n"),
                path_in_repo=probe, repo_id=repo, repo_type="dataset")
api.delete_file(probe, repo, repo_type="dataset")
print(f"[thainer-desc-full] hub write OK as {api.whoami(token=tok).get('name')}")
PY

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH ***"; exit 5; }

uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }

echo "[$EXP] capacity $(date -u)"
HAS=$(curl -s -u "$LAMBDA_API_KEY:" https://cloud.lambda.ai/api/v1/instance-types \
  | uv run python -c "
import json, sys
want = {'gpu_1x_a100_sxm4', 'gpu_1x_h100_sxm5', 'gpu_1x_h100_pcie'}
data = json.load(sys.stdin).get('data') or {}
hits = []
for name in want:
    caps = (data.get(name) or {}).get('regions_with_capacity_available') or []
    regions = [c.get('name') for c in caps if str(c.get('name') or '').startswith('us-') and not str(c.get('name') or '').startswith('us-west')]
    if regions:
        hits.append(f'{name}:{regions[0]}')
print(' '.join(hits))
")
if [ -z "$HAS" ]; then
  echo "[$EXP] *** NO CAPACITY for A100 or H100 in us- (excluding us-west). Not launching. ***"
  exit 2
fi
echo "[$EXP] capacity: $HAS"

export JOB_TIMEOUT=${JOB_TIMEOUT:-10800}
export HARD_DEADLINE=${HARD_DEADLINE:-14400}
B64=$(base64 < "$JOB_FILE" | tr -d '\n')
case "$B64" in
  *\'*) echo "[$EXP] *** REFUSING TO LAUNCH -- job encoding contains a quote ***"; exit 8 ;;
esac
JOB="printf %s ${B64} | base64 -d > /tmp/thainer_desc_full_job.sh && bash /tmp/thainer_desc_full_job.sh"

echo "[$EXP] commit $EXPECT_COMMIT | model -> whr778/gliner2-thainer-v2.2-segmented-desc-full | logs -> thainer-v2.2-segmented-desc-full/"
# us-west H100 PCIe boxes have stuck in "booting" (2026-10-20 and 2026-10-21).
# A100 SXM4 is in us-east-1, so avoiding us-west does not drop the card this run uses.
export AVOID_REGIONS="${AVOID_REGIONS:-us-west}"
exec env NAME="thainer-v2.2-segmented-desc-full" JOB="$JOB" \
  TYPES="${TYPES:-gpu_1x_a100_sxm4 gpu_1x_h100_sxm5 gpu_1x_h100_pcie}" \
  MAX_WAIT="${MAX_WAIT:-900}" REGIONS="${REGIONS:-us-}" AVOID_REGIONS="$AVOID_REGIONS" \
  bash tools/lambda/launch_when_available.sh
