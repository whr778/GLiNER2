# Inference with `tools/infer.py`

`tools/infer.py` runs a checkpoint over text, the same way the viewer does:

- **Schema:** `--model-schema` starts from the schema the checkpoint ships (`config.json` `default_schema`).
- **Decode settings:** any setting you don't pass comes from the checkpoint's `inference_defaults`. These are the settings its eval was measured at; from 2026-10-24 the end-of-run sweep writes the SWEPT global threshold (`threshold`) and per-head picks (`per_head_thresholds`, e.g. `{"entity": 0.9, "relation": 0.3, "classification": 0.9, "structure": 0.7, "event": 0.7}` on `eb22g`) into `config.json`. Both `infer.py` and the viewer apply `per_head_thresholds` in a single forward pass by default unless you override `--threshold`, pass `--no-per-head-thresholds`, or uncheck the per-head option in the viewer.
- **Head-normalized spans (`--head-spans`):** optional post-processing (`head_spans=True`) strips leading stopwords/articles (`"the hospital" -> "hospital"`, `"an attacker" -> "attacker"`) and advances `start` character offsets while preserving numeric quantifiers (`"at least 246 people"`) and proper-noun prefixes (`"New York"`).
- **Labels:** your labels go through the checkpoint's `label_map`, so `person` reaches the model as the `Person` it trained on.

Results are printed as JSON on stdout. Every run first prints two `[infer]` lines: the label rewrites, and the exact schema sizes and decode settings used.

## Examples

All of these were run on 2026-10-05.

**1. The model's own schema, narrowed.** Entities are open-vocabulary (the schema ships an `open_vocab` marker), so name them yourself:

```bash
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced \
    --input document.txt --model-schema --tasks relations \
    --entities person,organization,location --include-confidence
```
```
[infer] label_map rewrites: {"entities": {"person": "Person", "organization": "Organization", "location": "Location"}}
[infer] schema relations=905, entities=3 | decode {'threshold': 0.3, 'chunk_size': 4096, 'chunk_overlap': 0, 'global_decode': True} ...
```

**2. Your own event menu.** Name the types and roles you want:

```bash
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced --input document.txt \
    --events '{"Cyber.Phishing": ["Place", "Victim", "Time", "Attacker"]}'
```

**3. A batch of documents.** A `.jsonl` file with one `{"input": ...}` per line; a corpus split works as-is. Any explicit flag overrides the checkpoint:

```bash
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced --input docs.jsonl \
    --events '{"Cyber.Phishing": ["Victim", "Place"], "Cyber.Databreach": ["Victim", "Compromised-Data"]}' \
    --threshold 0.5 --include-confidence
```

**4. A full schema file.** It replaces every other schema option:

```bash
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced --input document.txt --schema-json schema.json
```

**5. A blind-test set to a predictions file.** `--output` writes JSONL as it goes, one line per
input record: `{"input", "output": the prediction, "gold": the record's own output}`, in input order,
so a scorer can join prediction to gold line by line. Choose the menu:

```bash
# each document offered only its OWN gold labels -- what eval scores
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced \
    --input data/casie.test.jsonl --gold-schema --output casie_test.preds.jsonl

# ... with gold in the model's spellings, built exactly as eval builds it
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced \
    --input data/docfee.test.jsonl --gold-schema \
    --labels-file tools/train/config/labels/unified-full.yaml --output docfee_test.preds.jsonl

# the checkpoint's FULL shipped schema (see the over-firing caution below)
uv run python tools/infer.py --model whr778/gliner2-eb18-balanced \
    --input data/casie.test.jsonl --model-schema --tasks events --output casie_test.full.preds.jsonl
```

**6. The full menu, as production runs it.** The checkpoint's whole shipped schema, every task, with
global decode, coreferent-trigger merging, argument -> entity links and entity coreference
(run 2026-10-17 on 3 v2 test docs, CPU, ~130 s per doc, 14 GB peak):

```bash
uv run tools/infer.py --model whr778/gliner2-corefC-treatment \
    --input data/cc_news_events_sonnet55_v2.test.jsonl \
    --model-schema --global-decode --merge-coreferent link --include-spans --link-arguments \
    --entity-coref 0.2 --labels-file tools/train/config/labels/unified-full-v3.yaml \
    --device cpu --output v2_test.full.preds.jsonl
uv run tools/train/score_predictions.py --predictions v2_test.full.preds.jsonl --out v2_test.full.scored.json
```
```
[infer] device cpu
[infer] coreferent merge link (link threshold 0.5, link trained)
[infer] labels file tools/train/config/labels/unified-full-v3.yaml: matches the checkpoint's label_map
[infer] schema classifications=16, entities=810, events=276, relations=598
```

- `score_predictions` prints a WARNING: the gold of these documents was never asked the full menu, so a
  correct prediction of a label the gold does not cover counts as a false positive. Precision is a lower
  bound; recall is exact.
- Put `coref_clusters` on the input records (the `*_coref_llm` eval files carry them) and every line
  gets `gold_coref`, and `score_predictions` adds an end-to-end entity coref block (mention-pair F1,
  exact spans).
- **A checkpoint whose training saw over 1,000 labels in a task ships no labels for it** (`default_schema`
  lists the task under `open_vocab` instead): eb21 ships no entities. To run two checkpoints on one menu,
  write the menu to a file and pass `--schema-json` to both.

Each line of the predictions file:

| key | contents |
|---|---|
| `input` | the document text |
| `output` | **the model's prediction** |
| `gold` | the input record's own `output` (its gold labels), passed through unchanged |
| `gold_mapped` | only with `--labels-file`: the same gold with its labels transformed exactly as training transforms them, so its spellings match the predictions' (`Company Name` -> `CompanyName`). Score against THIS. |

Note the naming: in a training record `output` IS the gold; here it is the prediction, and the
gold moves to `gold`. A category with no predictions may be absent rather than empty: under
`--gold-schema` a document with no predicted relation has no `relation_extraction` key, so a
scorer should read a missing key as "no predictions".

A record with no gold labels under `--gold-schema` is written with `"output": {}` and not decoded.
`--docs-per-write` (default 64) sets how many documents are decoded per flush. Score a blind test
ONCE: pick settings on the validation split first.

`--input` also accepts a literal string or a `.txt` file (one document).

## Options

| Option | Meaning |
|---|---|
| `--model-schema` | start from the checkpoint's `default_schema` |
| `--tasks events,relations` | with `--model-schema`, keep only these task types: entities, relations, events, classifications, structures |
| `--entities`, `--relations`, `--events`, `--structures` | add to, or replace, that task in the schema (for `--entities`, `"*"` or `"any"` expands to the 125-type general taxonomy from `schema_spec.py`) |
| `--schema-json` | a full schema file; overrides all of the above |
| `--no-label-map` | send labels exactly as typed |
| `--threshold`, `--chunk-size`, `--chunk-overlap`, `--global-decode` / `--no-global-decode` | override the checkpoint |
| `--per-head-thresholds '{"entity":0.9,"event":0.7}'` | per-head thresholds; defaults to `inference_defaults.per_head_thresholds` when `--threshold` is omitted |
| `--no-per-head-thresholds` | ignore `per_head_thresholds` from `config.json` and use a single scalar threshold across all heads |
| `--head-spans` | strip leading stopwords/articles from extracted spans so extent predictions normalize to syntactic heads (updating character `start` offsets while preserving numeric quantifier phrases like `"at least 246"`) |
| `--include-confidence`, `--include-spans` | add scores and character offsets (for event/structure record fields, `confidence` is the role assignment probability that gated the filler and `pair_confidence` is the candidate span-pair score) |
| `--gold-schema` | each `.jsonl` record gets the schema of its own gold labels, as eval scores it |
| `--labels-file <unified YAML>` | add `gold_mapped`, and with `--gold-schema` build each schema from the mapped gold (eval's path). Warns if the file's map differs from the checkpoint's `label_map` -- usually the wrong file for that model |
| `--output preds.jsonl` | write `{input, output, gold}` per record as JSONL instead of printing |
| `--merge-coreferent off\|link`, `--coref-threshold` | merge mentions of one event (see below); default: the checkpoint's setting |
| `--link-arguments [ROLE_TYPES_JSON]` | give each event argument the `entity_id` of the entity on its span (needs `--include-spans`) |
| `--entity-coref 0.2` | cluster predicted entity mentions + pronouns into `coref_clusters` (needs `--include-spans` and a checkpoint with the link; 0.2 picked on val for corefC-treatment) |
| `--device auto\|cuda\|mps\|cpu` | where to load the model; use `cpu` for long files on Apple silicon (MPS keeps memory per input length) |
| `--word-splitter segmented:*` | override the checkpoint's `word_splitter`. Same strings as the training yaml (`whitespace`, `char`, `segmented`, `segmented:zh`, `segmented:*`). Quote `segmented:*`. Default: `config.json`, else whitespace |
| `--batch-size 8` | documents per forward pass |

Each decode setting resolves in this order:
1. the CLI flag (`--threshold`, `--per-head-thresholds`, `--no-per-head-thresholds`, `--chunk-size`, `--chunk-overlap`, `--global-decode`);
2. the checkpoint's `inference_defaults` (`eb22g`: `threshold=0.9`, `per_head_thresholds={"entity": 0.9, "relation": 0.3, "classification": 0.9, "structure": 0.7, "event": 0.7}`, `chunk_size=2730`, `chunk_overlap=0`, `global_decode=False`; `eb18`: `0.3 / 4096 / 0 / global on`);
3. `0.5`, the model's own window, overlap `0`, global `off`.

Note: passing `--threshold <T>` explicitly without `--per-head-thresholds` disables the checkpoint's stored `per_head_thresholds` so all heads decode at `<T>`. Passing `--no-per-head-thresholds` uses the checkpoint's scalar `inference_defaults.threshold` across all heads.

Checkpoints from before 63eb320 store no defaults and no label map, so they use step 3 and labels as typed.

## Per-head thresholds and `--head-spans` (head-normalized spans)

### Per-head operating points (`per_head_thresholds`)

When `train.py` finishes its end-of-run validation sweep (`threshold_sweep.json`), `pick_per_head_thresholds` selects the best validation threshold per decode head (`entity`, `relation`, `classification`, `structure`, `event`) and writes `inference_defaults.per_head_thresholds` into `best/config.json`.

- **Single-pass runtime execution:** `extract`, `batch_extract`, `extract_long`, and `batch_extract_long` accept `per_head_thresholds: Optional[Dict[str, float]] = None`. Rather than running multiple forward passes and splicing outputs, `BoundaryExtractor` and `SpanExtractor` apply each head's threshold directly inside a single forward pass (`_query_thresholds` per task type, `_decode_records` per event/structure group, `_decode_relations`, and `_decode_legacy_structures`), producing output byte-for-byte identical to `eval_metrics.splice_heads`.
- **In `tools/infer.py` and the Viewer:** Both read `inference_defaults.per_head_thresholds` from `config.json` automatically. In the viewer's Options panel, the active per-head thresholds are shown directly beneath the `Threshold` slider and can be unchecked to revert to a single global threshold.

```bash
# Uses eb22g's stored per_head_thresholds automatically:
uv run python tools/infer.py --model whr778/gliner2-eb22g \
    --input data/casie.test.jsonl --gold-schema \
    --labels-file tools/train/config/labels/unified-full-v4.yaml --output casie_test.eb22g.jsonl

# Override with custom per-head thresholds and head-span normalization:
uv run python tools/infer.py --model whr778/gliner2-eb22g \
    --input document.txt --model-schema --tasks events \
    --per-head-thresholds '{"entity": 0.9, "event": 0.7, "relation": 0.3}' \
    --head-spans --include-spans --include-confidence
```

### Head-span normalization (`--head-spans` / `head_spans=True`)

Training corpora mix **syntactic-head** annotations (`ace2005`, `wikievents`, `cc_news_events_sonnet55_v2`: `"hospital"`, `"attacker"`, `"Taliban"`) and **full noun-phrase extent** annotations (`casie`, `rams`, `docee`: `"the hospital"`, `"an attacker"`, `"The Taliban"`). When feeding extracted arguments or entities into downstream consumers such as the EKF/MHT tracker or strict head-evaluated benchmarks, leading determiners and prepositions create spurious surface mismatches.

Passing `--head-spans` (or `head_spans=True` in Python / checking **"Head spans (strip leading stopwords / articles)"** in the viewer) runs `gliner2/inference/head_spans.py` (`strip_leading_stopwords_from_results`):
1. **Multilingual function-word stripping:** Strips leading articles, determiners, and prepositions using the curated English function-word list, multilingual articles, and `tools/train/config/stopwords.yaml` across `entities`, `relation_extraction`, `event_extraction` (`triggers` and `arguments`), `coref_clusters`, and `structures`.
2. **Exact character offset preservation:** Advances `span["start"]` by the exact number of stripped leading characters (`delta`) so `doc_text[span["start"]:span["end"]] == span["text"]` always holds, and deduplicates spans that collapse to the same `(text, start, end)` after stripping.
3. **EKF quantifier & proper-noun protection:** Never strips numerals, scale/bucket words (`one`..`million`, `bin`, `milyon`, `dozen`, `hundreds`, `few`, `several`), quantifier prefixes before numbers (`"at least 246 people"`, `"more than 100,000"`, `"a dozen people"`, `"nearly 1,400"`), or proper-noun/month words (`"New York"`, `"United States"`, `"May 15"`).

## Label style (checkpoints trained on `unified-full-v3` and `unified-full-v4`)

A checkpoint whose `config.json` carries `label_style` (`LABEL_STYLE_SPEC.md`; `eb21` uses `labels/unified-full-v3.yaml` and all `eb22` models use `labels/unified-full-v4.yaml`) gets every label you send restyled
before the map applies, including labels the map never saw: `military rank` -> `Military_Rank`,
`person` -> `Person`, and structure names and fields too. The `[infer] label_map rewrites` line shows each change.
`--no-label-map` turns off both the map and the style. Older checkpoints are unchanged.

## Application menus (MENU_SPEC.md)

Production has no gold menu. An application sends its own curated menu, e.g.
`tools/train/config/menus/news55.json` (125 entity + 55 event types, the English-news menu). `--schema-json`
accepts a menu file:

```bash
uv run tools/infer.py --model whr778/gliner2-eb19 --input data/cc_news_events_sonnet55_v2.test.jsonl \
    --schema-json tools/train/config/menus/news55.json \
    --labels-file tools/train/config/labels/unified-full.yaml --output news.preds.jsonl
uv run tools/train/score_predictions.py --predictions news.preds.jsonl --menu app:tools/train/config/menus/news55.json \
    --corpus cc_news_events_sonnet55_v2 --labels-file tools/train/config/labels/unified-full.yaml
```

- A menu is scored only on corpora annotated exhaustively against it (`exhaustive_for`); any other corpus
  is refused.
- Documents with no gold are kept, because anything fired on them is a real false positive.
- `eval.py --menu app:news55` (or `widened:K`, `corpus_full`) scores a checkpoint the same way.

## Scoring a predictions file like the blind test

`tools/train/score_predictions.py` scores an `infer.py --output` file with the blind test's own scorer
(`eval_metrics.score_predictions`), record filter, duplicate drop and language buckets:

```bash
uv run tools/infer.py --model whr778/gliner2-eb19 --input test.jsonl --gold-schema \
    --labels-file tools/train/config/labels/unified-full.yaml --output test.preds.jsonl
uv run tools/train/score_predictions.py --predictions test.preds.jsonl --by-language \
    --out test.scored.json --card
```

- It scores against `gold_mapped` when every line has it, else `gold` (`--gold` overrides).
- `--card` prints the model card's blind-test and OneIE tables, plus one table per language.
- **Traced 2026-10-07:** on 40 real test records, every one of 426 metric keys, and the English bucket's
  404, equalled `compute_metrics` run directly on the same predictions.

**The number equals the blind test's only if** the predictions were made the same way:
- `--gold-schema`. A file made with any other menu prints a WARNING naming the off-menu records.
- The checkpoint's decode settings.
- `--labels-file` for a model trained with a label map.
- CPU, or `--batch-size 1` on MPS.

The one thing it cannot reproduce is the blind test's removal of test documents that also appear in
train/val, because it never sees those splits.

## Common menus and poison labels (tools/train/config/schemas/)

To compare models on equal terms, give every model the SAME menu with `--schema-json`, instead of each
checkpoint's own `default_schema`. Three steps: build the menu from a corpus, check it for poison
labels on VAL, then run and score.

**1. Build a menu** from one or more corpora's train gold (corpus spellings; `infer.py` maps them
through each checkpoint's `label_map`):

```bash
uv run tools/train/build_schema.py data/casie --exhaustive --out tools/train/config/schemas/casie.json
```
```
[schema] 798 train records -> entities=21, events=5
[schema] val/test gold labels not offered: 0
```

- `--exhaustive` declares that every document was annotated against the whole ontology. That is
  true of a single human-annotated corpus like CASIE or WikiEvents, and false for a union of corpora.
  It lets `score_predictions --menu app:` count a fired label the document lacks as a false positive.
- Several corpora give one union menu (`build_schema.py data/casie data/wikievents ...`).
- `--include-eval` also takes labels from val/test gold. Without it, those labels are only reported.

**2. Check the menu for poison labels on VAL.** A poison label is one whose mere presence suppresses
other outputs. `menu_poison_check.py` runs the first `--docs` val documents three ways: each document
offered its own gold labels (the reference), the whole menu, and the whole menu minus one label, for
every event role and type (and entity label, with `--entities`). It then confirms the suspects one at
a time:

```bash
uv run tools/train/menu_poison_check.py --model whr778/gliner2-eb21 \
    --menu tools/train/config/schemas/casie.json --data data/casie.val.jsonl --docs 40 \
    --labels-file tools/train/config/labels/unified-full-v3.yaml --out casie_poison.json
```
```
[poison] gold (each doc's own labels)                  events fired    79 | exact type+trigger hits   27 / 299
[poison] menu                                          events fired     0 | exact type+trigger hits    0 / 299
[poison] suspects (removal adds >= max(5, half the 27 hits the menu loses vs gold)): ['role:Damage_Amount', 'role:Payment_Method', 'role:Attack_Pattern']
[poison] confirmed so far ['role:Damage_Amount']       events fired   165 | exact type+trigger hits   32 / 299
[poison]   + minus role:Payment_Method                 events fired   176 | exact type+trigger hits   32 / 299
[poison]   + minus role:Attack_Pattern                 events fired   204 | exact type+trigger hits   32 / 299
[poison] POISON labels: ['role:Damage_Amount'] | menu 0 -> 32 hits without them (gold menu 27)
```

Then rebuild the menu without the poison label, in its CORPUS spelling (the check prints model spellings:
`Damage_Amount` is CASIE's `Damage-Amount`):

```bash
uv run tools/train/build_schema.py data/casie --exhaustive --drop Damage-Amount \
    --out tools/train/config/schemas/casie.json
```

**Why CASIE's `Damage_Amount` is poison** (2026-10-17, eb21 and corefC-treatment alike): it is the
label's NAME, not its spans. Renamed `Amount`, `Harm_Amount` or `Loss_Figure`, the same role is
harmless; renamed `Damage`, it is still poison. Removing the other money labels (`Price`, the entity
`Money`) does not help.

**The mechanism** (traced with `tools/train/probe_poison_mechanism.py`):
- It acts through the **trigger query** of the event type that lists the role. That type's trigger
  scores fall 10-100x and the other types are untouched. Text states carry nothing: the poisoned
  forward with clean query states scores as if the role were absent.
- The cue is the token `▁Damage`, and in eb21's training it occurs only in CASIE's role. `Damager`
  tokenizes as `▁Dama ger` and is harmless.
- **Cause, the training recipe (in `eb21` and earlier):** a gold event type listed only the roles argued in its document, while
  an injected absent type listed its full role list. `Damage_Amount` was listed 26 times on gold types
  and 1,543 times on absent ones, so the model learned it as "this type is absent".
- The absent-type dose amplifies it. At dose 1 the role cuts Ransom's trigger by about half; at dose
  20 (eb21) it removes it.
- **Training fix (`negative_gold_full_roles: true` in `eb22c`–`eb22g`):** gold event types now list their full role inventory (unargued roles included with empty gold) symmetrically with injected negative event types. Still run the check above when evaluating older checkpoints (`eb21`) or new menus.

**3. Run and score** every model on the same menu (`--batch-size 1` keeps CPU memory near 6 GB):

```bash
uv run tools/infer.py --model whr778/gliner2-eb21 --input data/casie.test.jsonl \
    --schema-json tools/train/config/schemas/casie.json --global-decode --merge-coreferent link \
    --include-spans --link-arguments --labels-file tools/train/config/labels/unified-full-v3.yaml \
    --device cpu --batch-size 1 --output casie_test.eb21.jsonl
uv run tools/train/score_predictions.py --predictions casie_test.eb21.jsonl \
    --menu app:tools/train/config/schemas/casie.json --corpus casie \
    --labels-file tools/train/config/labels/unified-full-v3.yaml --out casie_test.eb21.scored.json
```

`--menu app:` needs the corpus listed in the menu's `exhaustive_for` (`--exhaustive` at build time), and
`--labels-file` when the predictions carry `gold_mapped`.

## Coreferent triggers (eb20 and later)

One event is often mentioned several times ("Rebels **attacked** the base ... The **assault**
killed four"). A checkpoint trained with `record_coref_link` (eb20) carries a learned trigger x
trigger link that can merge those mentions into one event. Training picks the merge threshold on
validation at the end (`eval.coref_calibration`, or `tools/train/calibrate_coref_threshold.py --write`
for a checkpoint already trained) and writes it into `best/config.json` ONLY if the merges pass the
gates -- on the coreferent calibration set AND on one-trigger control corpora (CMNEE, MAVEN), where a merge
can only cost; the table is in `best/coref_threshold_sweep.json`. If it ships, the blind test is also
scored with the merge off (`test_metrics["coref_merge_off"]`). `infer.py` with no flag uses that stored
setting: `link` + the picked threshold, or `off` if nothing passed. The flags below override it.

```bash
# by hand, overriding the stored default -- pick on VAL, never on test
uv run tools/infer.py --model out/eb20/best \
    --input data/cc_news_events_sonnet55_v2.val.jsonl --gold-schema \
    --labels-file tools/train/config/labels/unified-full-v2.yaml \
    --merge-coreferent link --coref-threshold 0.7 --output sonnet55_val.t07.jsonl

# then score the blind test ONCE at the picked threshold (same flags, .test.jsonl)
```

- **Off (default):** one event per mention. "attacked" and "assault" come out as two events.
- **`link`:** same-type events whose link score clears `--coref-threshold` become one event, and
  every mention is listed in its `triggers`. The log prints `[infer] coreferent merge link
  (link threshold 0.7, link trained)` -- check it.
- **`link` on a checkpoint without the link raises** (`record_merge_coreferent: link needs
  record_coref_link: true`), rather than silently merging nothing.
- **The merge runs inside each window.** Mentions in different windows of a long document are not
  joined by the link. Global decode keeps merged events (traced 2026-10-06: 45 events either way,
  14 vs 13 multi-trigger).
- **An untrained link over-merges.** At init, threshold 0.5 halved the events (28 -> 14) and fused
  "met" with "told". Do not use `link` until the threshold is picked on val against the gates in
  `tools/events_working_papers/COREFERENT_LINK_SPEC.md` section 6: merge precision >= 0.8, and under 5% of
  distinct events fused.
- **Score arguments with `event_cluster_argument_*`**, not `event_argument_*`. The old key is the
  whole trigger set, so a correct event found through a non-first mention scores as a miss.
  `args` mode (merge on shared arguments) is kept for the record only: it traced NEGATIVE, 0 of 6
  merges right.

## LoRA adapters

`--model` accepts an adapter directory or Hub repo the same way it accepts a full
checkpoint. The directory has `adapter_config.json` and `adapter_model.safetensors` and
no `model.safetensors`. `AutoExtractor.from_pretrained` reads `base_model_name_or_path`
from the adapter file, loads that base, then applies the adapter. The extractor
`config.json` beside the adapter supplies `label_map` and `inference_defaults`. Without
that file the base's own config is used, and a directory that also contains
`model.safetensors` loads as a full checkpoint.

Traced 2026-11-16 on a tiny boundary adapter saved by `save_adapter_checkpoint`: the
loaded object is a `PeftModel`, `label_map` and `inference_defaults` came from the
extractor `config.json`, `apply_boundary_overrides` wrote through to the base, and
`batch_extract_long` ran. `infer.py` needs no separate adapter flag.

```bash
uv run python tools/infer.py --model ./out/cmnee-lora-eb23a/best \
    --input data/cmnee.test.jsonl --gold-schema --output cmnee_test.preds.jsonl
```

The same call with a Hub id (`--model whr778/gliner2-cmnee-lora-eb23a`) works once that
repo has been published. Decode settings, the label map, and `--gold-schema` / `--model-schema`
behave as they do for a full checkpoint. `eval.py --model-schema` scores the split offering
the checkpoint's `default_schema` on every record and writes `metrics["model_schema"]` for
the model card (`training.default_schema_mode: dataset | train | union_base` controls whether
that shipped schema is the target dataset menu or unioned with the base model; see
`TRAINING.md` §4).

## Cautions (measured)

- **Don't send the whole event menu.** On one 743-character CASIE article, the full shipped menu (320 event types) fired **225 types and 773 instances**. The same article with a one-type menu gave 0. Eval only ever offers each document its own gold types, so no reported score covers the full-menu case. Use `--tasks` and `--events` to send the types you mean.
- **Structures need record metadata on boundary models.** Without `mode`/`anchor`, a structure decodes to `{}` with no error. Both the viewer and `infer.py` (`_declare_records`) now fill `"mode": "natural", "anchor": "<first field>"` automatically when omitted; if you want `"mode": "anchorless"` or a non-first anchor field, declare it explicitly in `--structures` or `--schema-json`.
- **Subfolder checkpoints on the Hub:** `--model` accepts `repo@subfolder` or `repo:subfolder` (e.g. `whr778/gliner2-eb22g@checkpoint-epoch-1`), passing `subfolder=...` to `AutoExtractor.from_pretrained`.
- **Checkpoints before 2026-10-24 (or mid-run `checkpoint-epoch-N` dirs before the end-of-run sweep) store the config's pre-sweep threshold (`0.3`), not the post-training sweep result.** From 2026-10-24 onward, `train.py` writes the swept global threshold and `per_head_thresholds` into `best/config.json` `inference_defaults` at the end of training; for earlier checkpoints or mid-run epoch checkpoints, pass `--threshold` explicitly or backfill with `backfill_model_config.py`.
- **On Apple silicon (MPS), batched results depend on the batch.** The `mps-flash-attn` SDPA patch
  does not apply padding exactly: measured 2026-10-05, 3 of 5 CASIE docs decoded differently alone
  than when batched with longer docs, while CPU and stock SDPA on MPS were identical either way. Until
  that is resolved, produce a blind-test file on CPU or with `--batch-size 1` on MPS.
- **Use `AutoExtractor`, not `GLiNER2`, in your own code.** `GLiNER2` is the span class, and a boundary checkpoint fails to load with `'ExtractorConfig' object has no attribute 'max_width'`. `infer.py` had this defect until 2026-10-05. The same call loads a LoRA adapter directory; see "LoRA adapters" above.
- **An adapter directory with no extractor `config.json` loads the base's labels and decode settings.** `save_adapter_checkpoint` writes that file. A directory saved without it still loads the weights, and `label_map` and `inference_defaults` are the base's.
