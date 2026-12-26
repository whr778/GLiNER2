# ACE 2005 Inference, Scoring, and Viewer Guide

Concise reference for running `tools/infer.py`, `tools/train/score_predictions.py`, and the viewer's **Predictions vs gold** panel against ACE 2005 checkpoints trained with the configs in this directory.

## Choose the gold format before decoding

- **Document runs** (`ace2005-eb25{a,b}-doc-coref-{enable,ignore}.yaml` and `ace2005-eb26a-doc-coref-{enable,ignore}.yaml`): use `data/ace2005_doc_{eng,ara,zho}.val.jsonl` rebuilt with `convert_ace2005.py --offsets --merge-event-mentions`. One ACE event ID owns all its triggers. Document checkpoints reject Office side lists and mention-level gold. Both arms train TriggerLink (weight `0.3`) and decode with `record_merge_coreferent: link` at a fixed sigmoid probability of `0.5`. Do not override it or use `eval.coref_calibration` to reread raw splits. Full-document validation scores the assembled predictions; links are predicted within each encoder window.
- **Mention runs** (the other examples below): use single-trigger gold, e.g. `data/ace2005_eng.val.jsonl`. Do not pass `--merge-coreferent link`; merged events do not match these targets.
- **Entity coreference** is separate from trigger merging. For `enable`, `--include-coref` requests MentionLink on the same encoded states as validation, using the checkpoint's logit threshold. Document checkpoints with a non-null `entity_coref_threshold` request it automatically. For `ignore`, omit the flag: the saved threshold is null. Do not use `--entity-coref FLOAT` for this comparison; it re-encodes the text separately.

### Diagnose and correct APF offsets

From the repository root, set `ACE2005_ROOT` to the directory containing English, Arabic and Chinese. The default is `data/ace_2005_td_v7/data`. Scan all three languages without writing splits:

```bash
root="${ACE2005_ROOT:-data/ace_2005_td_v7/data}"
uv run python tools/data/convert_ace2005.py --input "$root" --offset-mode diagnose --report offsets-before.json
uv run python tools/data/convert_ace2005.py --input "$root" --offset-mode audit --report offsets-audit.json
```

Both scans inspect every adjudicated (`adj`) file, ignoring `fp1` and `fp2`. `diagnose` reports failures before displacement correction. `audit` applies proposed corrections in memory and validates the normalized JSONL records.

For an unresolved mention, the converter tests −1, 0 and +1 against the original APF coordinates **before** mapping and whitespace trimming. Each globally unique annotation votes only if exactly one shift reproduces its span. Two disjoint annotations outside the target must agree, with no contrary votes. The shifted target must match the normalized surface exactly and respect any resolved scope. Otherwise the existing local check still requires unique annotations on both sides agreeing on the displacement and only one candidate in that interval. Neither check picks the nearest occurrence.

`apf_votes` gives the independent counts per shift; `apf_shift` is added to both inclusive APF endpoints. `apf_minus_one` and `apf_plus_one` count applied source-coordinate corrections within `corrected`, not additional corrections. The separate `shift` field is for local corrections in normalized text.

If those checks fail, two boundary repairs are available. Both require a verbatim match in normalized input within any resolved scope:

- `cluster_end` keeps the projected start when the original source slice is exact and only the end splits a normalization cluster. Only trailing combining marks in that cluster can fall outside the repaired span. The document text is unchanged.
- `local_plus_one` requires `1,1` as the only exact source adjustment for the target and the nearest independent annotations on both sides, including ties. Distant zero votes are allowed; a −1 vote blocks it. This count is included in `apf_plus_one`.

`Boundaries:` summarizes unresolved annotations with coordinates and a nonempty surface, excluding dependent relation errors. With `--report`, share just this line and the status line. The JSON report has the same `boundaries` summary and a `boundary` entry per measured issue.

- `source_matches` and `projected_matches` test all nine `start,end` adjustments independently in tagless SGML and normalized input. `0,-1` means shorten the end by one; `0,0` is the unchanged control. `multiple` means more than one exact match, `none` means no match, and `unavailable` means no projection. Source offsets follow the document's escape convention, decoding literal escapes after slicing.
- `source` and `projected` classify the unchanged slice by the first comparison that agrees: exact, NFKC, converter normalization, or ignoring Unicode marks. `split_start` and `split_end` count boundaries inside a shared normalization cluster. No marks are removed from the data.
- `corroborated` counts source adjustments also supported by the nearest non-overlapping, globally unique annotations on both sides. `plus_one_neighbors` groups remaining `1,1` cases by left/right evidence; e.g. `1,1/0,0` means only the left neighbor supports the shift.

Reports contain document ordinals in sorted traversal order, no filenames, source IDs, paths or text. `apf` uses inclusive ends; `projected` and `correction` use exclusive ends. `nearest_shifts` lists up to five signed start differences in normalized characters. `unresolved` counts issues, not distinct mentions: one missing entity can also invalidate a relation or argument. `verified_spans` counts only passing documents. Omit `--report` for JSON on stdout, or supply a new `.json` file. Exit 1 means unresolved issues or no documents; a failing `diagnose` can still yield a passing `audit`.

After `audit` passes, rebuild **one language per output base**. By default `correct` repeats the checks and refuses to write any splits for that invocation if a document fails. It never changes the source APF or SGM. `run_all_converters.sh` uses this mode for document splits.

```bash
(
  set -e
  for pair in English:eng Arabic:ara Chinese:zho; do
    base="data/ace2005_doc_${pair##*:}"
    PYTHONHASHSEED=0 uv run python tools/data/convert_ace2005.py \
      --input "$root/${pair%%:*}" --offset-mode correct --out "$base.jsonl"
    uv run python tools/data/dedupe_splits.py "$base"
  done
)
```

### Quarantine invalid documents (opt-in)

Use the multilingual root to check all languages together. Preview the losses first. Use new report names on each run.

```bash
root="${ACE2005_ROOT:-data/ace_2005_td_v7/data}"
PYTHONHASHSEED=0 uv run python tools/data/convert_ace2005.py \
  --input "$root" --offset-mode audit --quarantine-invalid --report ace-preview.json
```

`QUARANTINED` (exit 0) means whole annotation-invalid documents were excluded **before** stratification. `failed_documents` and `unresolved` still describe the source. `quarantine.languages` records their sorted source ordinals, raw APF annotation counts (before event merging), actual split sizes and labels absent from the retained language. `quarantine.lost_labels` is the aggregate loss, including event-specific roles, before training label maps. Check both before accepting the exclusions. No source files are moved or edited.

Unreadable sources, failed record validation, an empty retained language, or duplicate normalized documents within or across splits block publication. To write the reviewed splits and independently compare every retained document to its source:

```bash
PYTHONHASHSEED=0 uv run python tools/data/convert_ace2005.py \
  --input "$root" --offset-mode correct --quarantine-invalid \
  --out data/ace2005_doc.jsonl --report ace-quarantine.json &&
uv run python tools/data/audit_ace2005_documents.py \
  --apf-root "$root" --quarantine-invalid --out ace-retained.json
```

The root invocation appends `_eng`, `_ara`, `_zho` for the language folders present and writes separate train, validation and test files. A single language input uses `--out` directly and only checks that language. For `run_all_converters.sh`, set `ACE2005_QUARANTINE_REPORT` to a new `.json` path to opt in for document splits only. Freeze these splits across runs: rebuilding can change blind-test membership.

### Audit reconstructed documents before training

From the repository root, with the nine `ace2005_doc_{eng,ara,zho}.{train,val,test}.jsonl` files in `data/`:

```bash
uv run python tools/data/audit_ace2005_documents.py \
  --apf-root /path/to/ace_2005_td_v7/data \
  --tokenizer /path/to/local/eb25a \
  --out ace-audit.json
```

`--apf-root` and `--tokenizer` are optional. Without them the report marks APF comparison and training-window coverage as unchecked. Use `--data-dir` for another split directory or `--config` for another document recipe. The audit reads all splits without scoring, uploading or rewriting them. `--out` must be a new file; omit it for stdout.

Exit codes: `0` PASS, `1` FAIL (including duplicates or invalid annotations), `2` REVIEW (source count changes, unaligned spans or links that do not fit a single window). Cross-sentence counts use punctuation as an estimate. Window coverage measures span containment, not model performance; argument links count every trigger–argument pair in a merged event.

### Document comparison on validation

```bash
mkdir -p out/predictions
for arm in enable ignore; do
  name="ace2005-eb25a-doc-coref-$arm"
  uv run python tools/infer.py \
    --model "./out/$name/best" --input data/ace2005_doc_eng.val.jsonl \
    --model-schema --labels-file tools/train/config/labels/unified-full-v4.yaml \
    --include-spans --output "out/predictions/$name.val.jsonl"
  uv run python tools/train/score_predictions.py \
    --predictions "out/predictions/$name.val.jsonl" \
    --out "out/predictions/$name.val.metrics.json"
done
```

Repeat with `eb25b`, `eb26a`, or the other languages using distinct output paths. Verify `coreferent merge link` in both logs and `'include_coref': True` only on `enable`. Inspect event cluster F1 and event cluster argument F1 alongside strict event argument F1. Compare only identical document splits; reserve blind test for the final score.

## Shared decode flags

- Leave `--threshold` and argument-coref overrides unset to inherit the checkpoint's calibrated `inference_defaults` and `boundary_settings`.
- **Always pass `--include-spans` and `--labels-file tools/train/config/labels/unified-full-v4.yaml`** when you plan to score or inspect predictions in the viewer:
  - `--include-spans` emits character offsets so the viewer can draw predictions and `score_predictions.py` can score span-exact `coref` `candidate_recall` and OneIE criteria.
  - `--labels-file` writes `gold_mapped` in the checkpoint's canonical spellings (`PER -> Person`, `ORG -> Organization`, `LOC -> Location`, `FAC -> Facility`, hyphen-to-underscore subtypes). Without it, predictions use mapped spellings while `gold` stays in raw corpus spellings, causing strict-match misses.

## 1. Check the checkpoint's `default_schema`

Before running `--model-schema`, confirm `entities` is listed in `default_schema` (and not hidden under `open_vocab`):

```bash
uv run python -c '
import json
cfg = json.load(open("out/ace2005-eb23a/best/config.json"))
s = cfg.get("default_schema") or {}
print("keys:", list(s.keys()))
print("open_vocab:", s.get("open_vocab"))
print("entities:", s.get("entities"))
print("relations:", s.get("relations"))
print("events count:", len(s.get("events") or {}))
print("inference_defaults:", cfg.get("inference_defaults"))
'
```

## 2. Run inference (`tools/infer.py`)

The following **mention-level** examples accept converted GLiNER2 `.jsonl` files and raw Office ACE `.json`/`.jsonl` files. On Apple Silicon, add `--device cpu` (or `--batch-size 1` on MPS) for long files; on CUDA, use `--device cuda --batch-size 8`.

### A. Full-ontology decode (`--model-schema`, matches `eval.model_schema: true`)

```bash
uv run python tools/infer.py \
  --model ./out/ace2005-eb23a/best \
  --input data/ace2005_eng.test.jsonl \
  --model-schema \
  --include-coref \
  --labels-file tools/train/config/labels/unified-full-v4.yaml \
  --include-spans \
  --include-confidence \
  --output out/predictions/ace2005_eng.test.model_schema.preds.jsonl
```

Verify the startup log line includes `entities=`:

```text
[infer] schema entities=..., relations=..., events=...
```

To narrow `--model-schema` to specific task heads:

```bash
uv run python tools/infer.py \
  --model ./out/ace2005-eb23a/best \
  --input data/ace2005_eng.test.jsonl \
  --model-schema \
  --tasks entities,events \
  --labels-file tools/train/config/labels/unified-full-v4.yaml \
  --include-spans \
  --include-confidence \
  --output out/predictions/ace2005_eng.test.ent_ev.preds.jsonl
```

### B. Checkpoints with `open_vocab: ["entities"]` (zero-shot `eb23a` control or older checkpoints)

If `default_schema` lists `"open_vocab": ["entities"]` with no concrete `"entities"` list, `--model-schema` alone drops `open_vocab` and queries zero entities. Either pass `--entities` explicitly or export the ACE checkpoint's `default_schema` and pass `--schema-json` to both arms so control and treatment run on the exact same menu:

Option 1 — add `--entities` alongside `--model-schema`:

```bash
uv run python tools/infer.py \
  --model ./out/ace2005-eb23a/best \
  --input data/ace2005_eng.test.jsonl \
  --model-schema \
  --entities Person,Organization,GPE,Location,Facility,VEH,WEA \
  --labels-file tools/train/config/labels/unified-full-v4.yaml \
  --include-spans \
  --include-confidence \
  --output out/predictions/ace2005_eng.test.model_schema.preds.jsonl
```

Option 2 — export the ACE checkpoint's `default_schema` and run the zero-shot `eb23a` control arm with `--schema-json`:

```bash
uv run python -c '
import json
cfg = json.load(open("out/ace2005-eb23a/best/config.json"))
open("/Volumes/Development/tmp/ace2005_schema.json", "w", encoding="utf-8").write(
    json.dumps(cfg["default_schema"], indent=2, ensure_ascii=False)
)
'

uv run python tools/infer.py \
  --model whr778/gliner2-eb23a \
  --input data/ace2005_eng.test.jsonl \
  --schema-json /Volumes/Development/tmp/ace2005_schema.json \
  --labels-file tools/train/config/labels/unified-full-v4.yaml \
  --threshold 0.3 \
  --include-spans \
  --include-confidence \
  --output out/predictions/ace2005_eng.test.eb23a_control.preds.jsonl
```

### C. Per-record gold-menu decode (`--gold-schema`)

Offers each document only the label types present in its own gold (mapped through `unified-full-v4.yaml`):

```bash
uv run python tools/infer.py \
  --model ./out/ace2005-eb23a/best \
  --input data/ace2005_eng.test.jsonl \
  --gold-schema \
  --labels-file tools/train/config/labels/unified-full-v4.yaml \
  --include-spans \
  --include-confidence \
  --output out/predictions/ace2005_eng.test.gold_schema.preds.jsonl
```

### D. Multi-language (EN + AR + ZH combined)

Concatenate the three splits and run any of the commands above on the combined file, then pass `--by-language` to `score_predictions.py`:

```bash
cat data/ace2005_eng.test.jsonl data/ace2005_ara.test.jsonl data/ace2005_zho.test.jsonl \
  > /Volumes/Development/tmp/ace2005_all.test.jsonl
```

## 3. Score predictions (`tools/train/score_predictions.py`)

```bash
uv run python tools/train/score_predictions.py \
  --predictions out/predictions/ace2005_eng.test.model_schema.preds.jsonl \
  --by-language \
  --out out/predictions/ace2005_eng.test.model_schema.scored.json \
  --card
```

- Automatically selects `gold_mapped` (`--gold auto`) when `--labels-file` was passed to `infer.py`.
- Reports strict and relaxed micro P/R/F1 for `entity`, `relation`, `event_type`, `event_trigger`, `event_argument`, and `event`, plus OneIE criteria (`Trig-I`, `Trig-C`, `Arg-I`, `Arg-C`).
- With `gold_coref` (or Office `clusters`), `coref.docs` counts graded documents and `empty_docs` counts the subset with `output.coref_clusters: []` (zero predicted pairs). Missing or null predictions count toward `skipped_docs` only. If all are skipped, no entity mention-pair precision, recall, F1 or candidate recall is reported.
- On `--model-schema` runs, the `off_menu` warning is expected because the full ACE ontology was offered on every document; predictions outside a single document's gold types are scored as false positives against `gold_mapped`.

## 4. Inspect in the viewer

Files written under `out/predictions/` with `--include-spans` and `--labels-file` appear automatically in the **Predictions vs gold** picker with all four layers (**Entities**, **Events**, **Relations**, **Coref**), gold rims, diffs, and per-record strict micro F1 (plus mention-pair F1 for Coref) in `gold_mapped` spellings.

## Troubleshooting: zero predicted or matched entities

1. Check the first line of the predictions JSONL:
   ```bash
   uv run python -c '
   import json
   r = json.loads(open("PATH_TO_PREDS.jsonl", encoding="utf-8").readline())
   print("output keys:", list(r["output"].keys()))
   print("pred entities:", r["output"].get("entities"))
   print("gold entities:", (r.get("gold_mapped") or r.get("gold") or {}).get("entities"))
   print("has gold_mapped:", "gold_mapped" in r)
   '
   ```
2. **`"entities"` missing from `output`:** The checkpoint's `default_schema` had `open_vocab: ["entities"]` and `--model-schema` was run without `--entities` (or `--schema-json`).
3. **`pred entities` populated under `Person`/`Organization`/`Location`/`Facility` while `gold` has `PER`/`ORG`/`LOC`/`FAC`:** Re-run `infer.py` with `--labels-file tools/train/config/labels/unified-full-v4.yaml`.
4. **Viewer shows every gold entity as missed while F1 is non-zero:** Re-run `infer.py` with `--include-spans`.
5. **`pred entities` has empty lists `[]` for every type:** Check `inference_defaults.per_head_thresholds.entity` in the checkpoint's `config.json` (`eb23a` defaults to `0.9`); test with `--threshold 0.3`.
