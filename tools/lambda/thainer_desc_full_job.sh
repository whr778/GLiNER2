#!/bin/bash
# Install pythainlp, prove the splitter and a gloss on every label, then train.
# thainer_desc_full_launch.sh sends this file to the box.
set -uo pipefail
cd ~/gliner2
export PATH="$HOME/.local/bin:$PATH"
fail() { echo "[thainer-desc-full] *** FATAL: $* ***" >&2; exit 1; }

echo "[thainer-desc-full] install pythainlp $(date -u)"
uv pip install --no-upgrade 'pythainlp>=5.1' || fail "pythainlp install"
./.venv/bin/python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
  || fail "CUDA unavailable after the pythainlp install"

echo "[thainer-desc-full] write config $(date -u)"
mkdir -p tools/train/config/ner
cat > tools/train/config/ner/thainer-v2.2-segmented-desc-full.yaml <<'EOF'
# Thai NER v2.2 descriptions on every label. Same schedule as
# thainer-v2.2-eb23a.yaml. The only axis is entity_descriptions in the JSONL.
# Do not publish over whr778/gliner2-thainer-v2.2-segmented or
# whr778/gliner2-thainer-v2.2-segmented-desc.
#
# The corpus is already newmm-tokenized. model.word_splitter is the spec
# _build_model applies to the processor and save_pretrained stores. Eval reload
# reads that field. A checkpoint with no field stays whitespace.
#
# Longest converted input is 1,264 characters, so the window is 2048 and
# sliding_window is off. 271 of 11,132 train spans miss a segmented:th token
# edge; ignore_missing_entities skips those instead of raising.
#
# labels/unified-full-v4.yaml is the eb23a map. Source tags stay in the JSONL.
# The map plus title_snake yields Person, Organization, Location, Date, Time,
# Money, Facility, URL, Percent, Phone, Email, LEN, AGO, Law, ZIP, Temperature.
# LEN, AGO, and ZIP have no same-concept key in that file, so those spellings stay.
model:
  pretrained: whr778/gliner2-eb23a
  architecture: boundary
  word_splitter: "segmented:th"

training:
  checkpoint_restart: null
  output_dir: ./out/thainer-v2.2-segmented-desc-full
  experiment_name: thainer_v2_2_segmented_desc_full
  data_parallel: false
  num_epochs: 6
  batch_size: 8
  gradient_accumulation_steps: 2
  encoder_lr: 2.0e-5
  task_lr: 2.0e-4
  encoder_lr_backbone_only: true
  warmup_ratio: 0.10
  scheduler_type: cosine
  bf16: true
  fp16: false
  max_grad_norm: 1.0
  eval_strategy: epoch
  metric_for_best: eval_entity_strict_micro_f1
  greater_is_better: true
  save_best: true
  save_total_limit: 2
  save_epoch_checkpoint: true
  logging_steps: 10
  num_workers: 2
  validate_data: false
  allow_invalid_samples: true
  error_policy: skip
  ignore_missing_entities: true
  on_capacity_exceeded: truncate_with_warning
  schema_dropout: false
  sliding_window: false
  max_len: 2048
  gradient_checkpointing: true
  pin_memory: true
  early_stopping: false
  seed: 42
  default_schema_mode: dataset

eval:
  batch_size: 8
  threshold: 0.5
  eval_by_language: false

labels_file: labels/unified-full-v4.yaml

data:
  corpora:
    - data/thainer_v2_2
  event_files: {}
EOF

echo "[thainer-desc-full] restore $(date -u)"
./.venv/bin/python tools/data/restore_from_hf.py \
  --config tools/train/config/ner/thainer-v2.2-segmented-desc-full.yaml \
  || fail "data restore"

echo "[thainer-desc-full] proof $(date -u)"
./.venv/bin/python - <<'PY' || fail "treatment not applied"
import json
from pathlib import Path

from gliner2.processing.word_splitter import resolve_word_splitter

text = "ทักษิณชินวัตร"
toks = [t for t, _, _ in resolve_word_splitter("segmented:th")(text, lower=False)]
print(f"[treatment-gate] preflight word_splitter=segmented:th {text} -> {toks}", flush=True)
if toks != ["ทักษิณ", "ชินวัตร"]:
    raise SystemExit(1)

gloss = {
    "AGO": "age",
    "DATE": "date",
    "EMAIL": "email",
    "FACILITY": "facility",
    "LAW": "legislation",
    "LEN": "length",
    "LOCATION": "location",
    "MONEY": "the amount",
    "ORGANIZATION": "company or organization",
    "PERCENT": "percent",
    "PERSON": "person name",
    "PHONE": "phone number",
    "TEMPERATURE": "temperature",
    "TIME": "time",
    "URL": "URL",
    "ZIP": "zip code",
}
seen = set()
for split in ("train", "val", "test"):
    path = Path(f"data/thainer_v2_2.{split}.jsonl")
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        rec = json.loads(line)
        entities = rec["output"]["entities"]
        descs = rec["output"].get("entity_descriptions")
        n += 1
        if not isinstance(descs, dict) or set(descs) != set(entities):
            raise SystemExit(f"{split} descriptions do not cover the labels")
        for key, value in descs.items():
            if value != gloss.get(key):
                raise SystemExit(f"{split} {key}={value!r}")
            seen.add(key)
    print(f"[treatment-gate] {split} records_with_gloss={n}", flush=True)
    if n == 0:
        raise SystemExit(f"{split} is empty")
missing = sorted(set(gloss) - seen)
if missing:
    raise SystemExit(f"labels never described: {missing}")
print("[treatment-gate] entity_descriptions cover all 16 labels", flush=True)
PY

export CFG=tools/train/config/ner/thainer-v2.2-segmented-desc-full.yaml
export OUTDIR=./out/thainer-v2.2-segmented-desc-full
export REPO=whr778/gliner2-thainer-v2.2-segmented-desc-full
export DEST=thainer-v2.2-segmented-desc-full
export PROBE=0
export COREF_READOUT=0
export KEEP_BATCH_SHAPE=1
[ "$REPO" = "whr778/gliner2-thainer-v2.2-segmented" ] && fail "refusing to overwrite the control repo"
[ "$REPO" = "whr778/gliner2-thainer-v2.2-segmented-desc" ] && fail "refusing to overwrite the partial-gloss repo"
exec bash tools/lambda/event_base_run.sh
