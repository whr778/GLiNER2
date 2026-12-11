#!/bin/bash
# Install pythainlp, prove the splitter and the glosses, then train.
# thainer_desc_launch.sh sends this file to the box. The checked-out commit
# does not contain it, and the config below is written on the box for the
# same reason.
set -uo pipefail
cd ~/gliner2
export PATH="$HOME/.local/bin:$PATH"
fail() { echo "[thainer-desc] *** FATAL: $* ***" >&2; exit 1; }

echo "[thainer-desc] install pythainlp $(date -u)"
uv pip install --no-upgrade 'pythainlp>=5.1' || fail "pythainlp install"
./.venv/bin/python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
  || fail "CUDA unavailable after the pythainlp install"

echo "[thainer-desc] write config $(date -u)"
mkdir -p tools/train/config/ner
cat > tools/train/config/ner/thainer-v2.2-segmented-desc.yaml <<'EOF'
# Thai NER v2.2 descriptions. Same schedule as thainer-v2.2-eb23a.yaml.
# The only axis is entity_descriptions on AGO, LEN, and ZIP in the JSONL.
# Do not publish over whr778/gliner2-thainer-v2.2-segmented.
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
  output_dir: ./out/thainer-v2.2-segmented-desc
  experiment_name: thainer_v2_2_segmented_desc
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

echo "[thainer-desc] restore $(date -u)"
./.venv/bin/python tools/data/restore_from_hf.py \
  --config tools/train/config/ner/thainer-v2.2-segmented-desc.yaml \
  || fail "data restore"

echo "[thainer-desc] scope glosses to AGO/LEN/ZIP $(date -u)"
./.venv/bin/python - <<'PY' || fail "partial gloss scoping"
import json, sys
from pathlib import Path

sys.path.insert(0, "tools/data")
from _split import dumps_record

keep = {"AGO", "LEN", "ZIP"}
for split in ("train", "val", "test"):
    path = Path(f"data/thainer_v2_2.{split}.jsonl")
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    out_lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        rec = json.loads(line)
        entities = rec["output"]["entities"]
        descs = rec["output"].get("entity_descriptions") or {}
        scoped = {k: v for k, v in descs.items() if k in keep and k in entities}
        if scoped:
            rec["output"]["entity_descriptions"] = scoped
        else:
            rec["output"].pop("entity_descriptions", None)
        out_lines.append(dumps_record(rec))
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
PY

echo "[thainer-desc] proof $(date -u)"
./.venv/bin/python - <<'PY' || fail "treatment not applied"
import json
from pathlib import Path

from gliner2.processing.word_splitter import resolve_word_splitter

text = "ทักษิณชินวัตร"
toks = [t for t, _, _ in resolve_word_splitter("segmented:th")(text, lower=False)]
print(f"[treatment-gate] preflight word_splitter=segmented:th {text} -> {toks}", flush=True)
if toks != ["ทักษิณ", "ชินวัตร"]:
    raise SystemExit(1)

gloss = {"AGO": "age", "LEN": "length", "ZIP": "zip code"}
gained = {}
for split in ("train", "val", "test"):
    path = Path(f"data/thainer_v2_2.{split}.jsonl")
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    n = 0
    mentions = {k: 0 for k in gloss}
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        entities = rec["output"]["entities"]
        present = [k for k in gloss if k in entities]
        descs = rec["output"].get("entity_descriptions")
        for key in present:
            mentions[key] += len(entities[key])
        if not present:
            if descs:
                raise SystemExit(f"{split} bare record has entity_descriptions")
            continue
        n += 1
        if not isinstance(descs, dict):
            raise SystemExit(f"{split} abbreviated record has no descriptions")
        for key in present:
            if descs.get(key) != gloss[key]:
                raise SystemExit(f"{split} {key}={descs.get(key)!r}")
        if any(key not in entities for key in descs):
            raise SystemExit(f"{split} description for an absent label")
    gained[split] = n
    print(
        f"[treatment-gate] {split} records_with_gloss={n} mentions={mentions}",
        flush=True,
    )
if gained["train"] == 0:
    raise SystemExit("zero train records contain AGO/LEN/ZIP")
print(f"[treatment-gate] entity_descriptions {gloss}", flush=True)
PY

export CFG=tools/train/config/ner/thainer-v2.2-segmented-desc.yaml
export OUTDIR=./out/thainer-v2.2-segmented-desc
export REPO=whr778/gliner2-thainer-v2.2-segmented-desc
export DEST=thainer-v2.2-segmented-desc
export PROBE=0
export COREF_READOUT=0
export KEEP_BATCH_SHAPE=1
[ "$REPO" = "whr778/gliner2-thainer-v2.2-segmented" ] && fail "refusing to overwrite the control repo"
exec bash tools/lambda/event_base_run.sh
