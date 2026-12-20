#!/bin/bash
# eb25b-balanced BASE RUN -- ONE pass over the balanced mix with 5 step evals
# (tools/train/config/base/eb25b-balanced.yaml; 830,919 records, 51,932 steps
# at effective batch 16, eval every 10,386 steps on the full val).
#
#   bash tools/lambda/eb25b_balanced_launch.sh
#
# Batch auto-scales in event_base_run.sh to preserve effective batch = 16:
#   - 1x H100 80 GB: batch_size=8, grad_accum=2, eval_batch_size=4
# TYPES is pinned to H100 (chosen 2026-12-20 over A100 at similar dollars).
# Stops: JOB_TIMEOUT 30 h on train.py, HARD_DEADLINE 32 h on the box,
# terminate on the normal path.
set -uo pipefail
EXP=eb25b-balanced
CFG=tools/train/config/base/eb25b-balanced.yaml

export BRANCH=$(git rev-parse --abbrev-ref HEAD)
export EXPECT_COMMIT=$(git rev-parse --short=12 HEAD)
git fetch -q origin "$BRANCH" && [ "$(git rev-parse --short=12 "origin/$BRANCH")" = "$EXPECT_COMMIT" ] \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- $EXPECT_COMMIT is not origin/$BRANCH; push first ***"; exit 5; }
[ -f "$CFG" ] || { echo "[$EXP] *** REFUSING TO LAUNCH -- $CFG missing ***"; exit 6; }
grep -q "pair_split_reduction: true" "$CFG" \
  && grep -q "hard_negative_keep_all_when_absent: false" "$CFG" \
  && grep -q "remove_events_prob: 0.0" "$CFG" \
  && grep -q "record_drop_anchor_field_loss: true" "$CFG" \
  && grep -q "strip_bare_space_subword: true" "$CFG" \
  && grep -q "record_field_max_tokens: 48" "$CFG" \
  && grep -q "expand_argument_coref: false" "$CFG" \
  && grep -q "eval_strategy: steps" "$CFG" \
  && grep -q "eval_steps: 10386" "$CFG" \
  && grep -q "num_epochs: 1" "$CFG" \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- $CFG is missing eb25b-balanced recipe keys ***"; exit 8; }

uv run python tools/train/check_corpora_fetchable.py --config "$CFG" --offline \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- a corpus is unfetchable ***"; exit 3; }
uv run python tools/train/check_label_menus.py --config "$CFG" \
  || { echo "[$EXP] *** REFUSING TO LAUNCH -- classification menus disagree ***"; exit 4; }
if [ -n "${SKIP_START_CHECK:-}" ]; then
  echo "[$EXP] local start check SKIPPED: $SKIP_START_CHECK"
else
  bash tools/lambda/local_start_check.sh "$CFG" \
    || { echo "[$EXP] *** REFUSING TO LAUNCH -- the config cannot start train.py locally ***"; exit 7; }
fi

export JOB_TIMEOUT=${JOB_TIMEOUT:-108000}     # train.py: 30 h
export HARD_DEADLINE=${HARD_DEADLINE:-115200} # whole box incl. provisioning: 32 h

JOB="CFG=$CFG \
OUTDIR=./out/eb25b-balanced \
REPO=whr778/gliner2-eb25b-balanced \
DEST=eb25b_balanced \
PROBE=0 COREF_READOUT=1 PUSH_EPOCHS=1 \
bash tools/lambda/event_base_run.sh"

echo "[$EXP] commit $EXPECT_COMMIT | model -> whr778/gliner2-eb25b-balanced | logs -> eb25b_balanced/"
exec env NAME="eb25b-balanced" JOB="$JOB" TYPES="${TYPES:-gpu_1x_h100_sxm5 gpu_1x_h100_pcie}" \
     bash tools/lambda/launch_when_available.sh
