#!/bin/bash
# Blind-test rescore of published Hub checkpoints under greedy (control) and joint
# (treatment). Metrics first. No model publish.
#
# NOTE (2026-12-31, commit 210f3913): `--decode-mode joint` now skips both
# `per_head` (boundary override present) and `model_schema` eval, so the joint
# arm scores gold-menu only and is not a model_schema decode comparison.
#
#   DEST=joint_rescore_20261231 bash tools/lambda/joint_rescore_job.sh
#
# Each arm prints one TREATMENT line after the checkpoint is loaded with the same
# gold-menu floor merge eval.py uses. The two arms of one checkpoint must share a
# decoder floor; joint must actually be joint. A named metrics file that was never
# written is a failed arm.
set -uo pipefail
cd ~/gliner2
export PATH="$HOME/.local/bin:$PATH"
export HF_TOKEN=$(cat ~/.hf_token)
export GLINER2_STRICT_ATTN=1
PY=./.venv/bin/python
DEST=${DEST:?DEST}
OUT=$HOME/joint_rescore
JOBLOG=${JOBLOG:-$HOME/job.log}
mkdir -p "$OUT" "$HOME/ckpts"
source tools/lambda/_publish.sh
trap 'echo "[joint-rescore] exit trap: publishing the job log $(date -u)"; publish "$DEST" "$JOBLOG"' EXIT

echo "[joint-rescore] ===== START $(date -u) | $(git rev-parse --short HEAD) ====="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
{ echo "start $(date -u) commit $(git rev-parse --short HEAD) gpu $(nvidia-smi --query-gpu=name --format=csv,noheader)"; } > "$OUT/start.txt"
publish "$DEST" "$OUT/start.txt" || { echo "[joint-rescore] *** FATAL: cannot publish the start marker ***"; exit 1; }

# Small splits first so a late death still leaves the WikiEvents / CASIE / Wojood rows.
# eb25b-balanced is last: 20,602 test records, by_language, and app:news55.
RUNS=(
  "ev36-wiki-combo|whr778/gliner2-ev36-wiki-combo|tools/train/config/ab/ev36-wiki-combo.yaml|out/ab/ev36-wiki-combo"
  "ev36-wiki-control|whr778/gliner2-ev36-wiki-control|tools/train/config/ab/ev36-wiki-control.yaml|out/ab/ev36-wiki-control"
  "ev35-wiki-control|whr778/gliner2-ev35-wiki-control|tools/train/config/ab/ev35-wiki-control.yaml|out/ab/ev35-wiki-control"
  "ev35-wiki-desc|whr778/gliner2-ev35-wiki-desc|tools/train/config/ab/ev35-wiki-desc.yaml|out/ab/ev35-wiki-desc"
  "ev35-wiki-entrole|whr778/gliner2-ev35-wiki-entrole|tools/train/config/ab/ev35-wiki-entrole.yaml|out/ab/ev35-wiki-entrole"
  "ev35-wiki-structgeom|whr778/gliner2-ev35-wiki-structgeom|tools/train/config/ab/ev35-wiki-structgeom.yaml|out/ab/ev35-wiki-structgeom"
  "ev35-wiki-spancontent|whr778/gliner2-ev35-wiki-spancontent|tools/train/config/ab/ev35-wiki-spancontent.yaml|out/ab/ev35-wiki-spancontent"
  "ev35-wiki-spanbetween|whr778/gliner2-ev35-wiki-spanbetween|tools/train/config/ab/ev35-wiki-spanbetween.yaml|out/ab/ev35-wiki-spanbetween"
  "ev34-control|whr778/gliner2-ev34-control|tools/train/config/ab/ev34-control.yaml|out/ev34-control"
  "ev34-noneg|whr778/gliner2-ev34-noneg|tools/train/config/ab/ev34-noneg.yaml|out/ev34-noneg"
  "ev34-inj1|whr778/gliner2-ev34-inj1|tools/train/config/ab/ev34-inj1.yaml|out/ev34-inj1"
  "ev34-lr5e4|whr778/gliner2-ev34-lr5e4|tools/train/config/ab/ev34-lr5e4.yaml|out/ev34-lr5e4"
  "ev35-wojood-control|whr778/gliner2-ev35-wojood-control|tools/train/config/ab/ev35-wojood-control.yaml|out/ab/ev35-wojood-control"
  "ev35-wojood-structgeom|whr778/gliner2-ev35-wojood-structgeom|tools/train/config/ab/ev35-wojood-structgeom.yaml|out/ab/ev35-wojood-structgeom"
  "eb25b-balanced|whr778/gliner2-eb25b-balanced|tools/train/config/base/eb25b-balanced.yaml|out/eb25b-balanced"
)

failed=0
done_n=0

prove_arm() {  # ckpt cfg arm
  local ckpt=$1 cfg=$2 arm=$3
  CFG="$cfg" CKPT="$ckpt" ARM="$arm" $PY - <<'PY'
import json, os, sys
from pathlib import Path
sys.path.insert(0, "tools/train")
from train import _read_menu_calibration
from gliner2.training.eval_metrics import load_with_overrides

ckpt = Path(os.environ["CKPT"])
arm = os.environ["ARM"]
gold = _read_menu_calibration(ckpt, "gold_menu")
overrides = {}
if arm == "joint":
    overrides["decode_mode"] = "joint"
if gold is not None and gold.get("chosen_min_field_pair_logit") is not None:
    overrides["record_field_min_pair_logit"] = float(gold["chosen_min_field_pair_logit"])
model = load_with_overrides(ckpt, overrides or None, map_location="cuda")
decode = model.boundary_settings.decode_mode
settings_floor = float(model.boundary_settings.record_field_min_pair_logit)
decoder_floor = float(model.record_decoder.field_min_pair_logit)
gold_floor = None if gold is None else gold.get("chosen_min_field_pair_logit")
print(
    f"TREATMENT arm={arm} decode_mode={decode} gold_floor={gold_floor} "
    f"settings_floor={settings_floor} decoder_floor={decoder_floor}",
    flush=True,
)
if arm == "joint" and decode != "joint":
    raise SystemExit("joint arm did not set decode_mode=joint")
if arm == "greedy" and decode != "greedy":
    raise SystemExit("greedy arm did not keep decode_mode=greedy")
if gold_floor is not None and decoder_floor != float(gold_floor):
    raise SystemExit(f"decoder floor {decoder_floor} != gold floor {gold_floor}")
Path(os.environ["CKPT"] + f".{arm}.floor").write_text(
    json.dumps({"decode_mode": decode, "decoder_floor": decoder_floor, "gold_floor": gold_floor})
)
PY
}

score_one() {  # tag repo cfg outdir arm
  local tag=$1 repo=$2 cfg=$3 outdir=$4 arm=$5
  local ckpt=$HOME/ckpts/$tag
  local log=$OUT/${tag}-${arm}.log
  local metrics=$OUT/${tag}-${arm}.json
  local t0=$SECONDS
  echo "[joint-rescore] ===== $tag $arm $(date -u) ====="
  if [ ! -s "$ckpt/model.safetensors" ]; then
    $PY - "$repo" "$ckpt" <<'PY' || { echo "[joint-rescore] $tag download FAILED"; failed=$((failed+1)); return; }
import os, sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2], token=os.environ["HF_TOKEN"],
                  ignore_patterns=["training_state.pt", "optimizer.pt"])
PY
  fi
  [ -s "$ckpt/model.safetensors" ] || { echo "[joint-rescore] $tag has no weights"; failed=$((failed+1)); return; }

  prove_arm "$ckpt" "$cfg" "$arm" | tee "$OUT/${tag}-${arm}.treatment"
  local prc=${PIPESTATUS[0]}
  if [ "$prc" -ne 0 ]; then
    echo "[joint-rescore] $tag $arm TREATMENT gate failed"
    failed=$((failed+1))
    publish "$DEST" "$OUT/${tag}-${arm}.treatment" || true
    return
  fi
  if [ "$arm" = "joint" ] && [ -s "$ckpt.greedy.floor" ]; then
    $PY - "$ckpt.greedy.floor" "$ckpt.joint.floor" <<'PY' || { echo "[joint-rescore] $tag greedy/joint decoder floors DIFFER"; failed=$((failed+1)); return; }
import json, sys
g = json.loads(open(sys.argv[1]).read())
j = json.loads(open(sys.argv[2]).read())
print(f"FLOOR_PAIR greedy={g['decoder_floor']} joint={j['decoder_floor']}", flush=True)
if g["decoder_floor"] != j["decoder_floor"]:
    raise SystemExit(1)
PY
  fi

  local extra=()
  [ "$arm" = "joint" ] && extra=(--decode-mode joint)
  PYTHONUNBUFFERED=1 $PY tools/train/eval.py --config "$cfg" --checkpoint "$ckpt" --split test "${extra[@]}" > "$log" 2>&1
  local rc=$?
  echo "[joint-rescore] $tag $arm: exit $rc | $((SECONDS - t0)) s | $(date -u +%H:%M:%S)"
  if [ "$rc" -eq 0 ] && [ -s "$outdir/test_metrics.json" ]; then
    cp "$outdir/test_metrics.json" "$metrics"
    done_n=$((done_n+1))
  else
    failed=$((failed+1))
    grep -aE "Error|Traceback|FATAL" "$log" | tail -5
  fi
  publish "$DEST" "$OUT/${tag}-${arm}.treatment" "$log" $([ -s "$metrics" ] && echo "$metrics") \
    || echo "[joint-rescore] publish of $tag-$arm failed (continuing; final publish retries)"
}

for spec in "${RUNS[@]}"; do
  IFS='|' read -r tag repo cfg outdir <<< "$spec"
  [ -f "$cfg" ] || { echo "[joint-rescore] missing $cfg"; failed=$((failed+1)); continue; }
  score_one "$tag" "$repo" "$cfg" "$outdir" greedy
  score_one "$tag" "$repo" "$cfg" "$outdir" joint
  rm -rf "$HOME/ckpts/$tag" "$HOME/ckpts/$tag".greedy.floor "$HOME/ckpts/$tag".joint.floor
done

echo "[joint-rescore] scored $done_n, failed $failed $(date -u)"
publish "$DEST" "$OUT"/*.json "$OUT"/*.log "$OUT"/*.treatment "$OUT"/start.txt \
  || { echo "[joint-rescore] *** FATAL: FINAL PUBLISH FAILED ***"; exit 1; }
[ "$failed" -eq 0 ] || { echo "[joint-rescore] *** FATAL: $failed arm(s) failed (results published) ***"; exit 2; }
echo "[joint-rescore] ===== DONE $(date -u) ====="
