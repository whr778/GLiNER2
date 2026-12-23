# Schema examples: evaluation and inference

Two different objects in this repo are both called "the schema", and confusing them has cost
real time. This is the catalogue of both, with every example transcribed from actual corpora,
actual checkpoints and actual code -- not written from memory.

| | evaluation schema | inference schema |
|---|---|---|
| what it is | the GOLD answer for one record | the QUESTION asked of the model |
| where it lives | `output` in a `data/*.jsonl` record | `Schema` builder, or `default_schema` in a checkpoint's `config.json` |
| who reads it | `compute_metrics`, `derive_schema` | `model.extract(text, schema)` |
| labels are | the answers | the MENU |
| built by | the converters in this directory | `model.create_schema()`, or `Schema.from_dict` |

The bridge between them: `derive_schema` (`gliner2/inference/schema.py`) unions the gold
`output` of many records into one inference schema, and that is how a checkpoint gets its
`default_schema`. The five task dimensions -- entities, events, relations, classifications,
structures -- appear in both, in two different shapes. Gold records also carry joins and
sidecar keys that are not themselves a sixth extraction task: `entity_types`,
`entity_descriptions`, `record_metadata`, `mention_types`, and top-level `coref_clusters`.

**The menu is an input.** A label the model is never offered cannot be predicted, and a label
offered under a different spelling is a different label. See `CLAUDE.md`, TRAINING DATA LABELS.

---

## 1. Evaluation schema -- the gold record

A JSONL record is `{"input": "<text>", "output": {...}}`, optionally with top-level
`coref_clusters`, `provenance`, and ACE keys `_ace_document` / `_entity_mentions` /
`_relation_mentions`. Converters write through `_split.dumps_record`. `add_coref_clusters.py`
is the exception: it appends `coref_clusters` in place and leaves the rest of the line
unchanged. The five task dimensions are optional and independent; a corpus supplies whichever
it annotates. A coreference-only corpus such as `gum_coref` ships `"output": {}`.

### 1.1 entities -- label to list of surfaces

```json
"entities": {
  "GPE": ["New Zealand", "Australia"],
  "Time": ["2017"],
  "Device": ["home security cameras"],
  "Capabilities": ["“hijacking” devices"],
  "Person": ["cybercriminals", "the user"]
}
```
From `data/casie_typed.train.jsonl` line 0. The common shape is label to surfaces, with no
character offsets: matching is by surface string. A gold mention may instead pin one
occurrence as a span dict (1.10). `data/thainer_v2_2.train.jsonl` line 0 is
`"PERSON": [{"text": "ทักษิณ ชินวัตร", "start": 0, "end": 14}]`.

### 1.2 events -- trigger plus typed arguments

```json
"events": [
  {
    "event_type": "Cyber.Ransom",
    "triggers": ["ransomware campaigns"],
    "arguments": [
      {"role": "Place", "entity": "New Zealand"},
      {"role": "Place", "entity": "Australia"}
    ]
  },
  {
    "event_type": "Cyber.Ransom",
    "triggers": ["ransomware attacks"],
    "arguments": [
      {"role": "Time", "entity": "2017"}
    ]
  },
  {
    "event_type": "Cyber.Ransom",
    "triggers": ["demanding a ransom payment"],
    "arguments": [
      {"role": "Victim", "entity": "home security cameras"},
      {"role": "Attack-Pattern", "entity": "“hijacking” devices"},
      {"role": "Attacker", "entity": "cybercriminals"},
      {"role": "Victim", "entity": "the user"}
    ]
  }
]
```
From `data/casie_typed.train.jsonl` line 0. **Three instances share `event_type`**. That is
the common case: on the eb16 blind-test mixture, 64.2% of gold event instances share their
type with another instance in the same document (`EVENT_ARGUMENT_DIAGNOSIS.md`; the figure
is that mixture's, dominated by cmnee). `boundary_head.event_records: true` exists because
the mention path compiles one instance per TYPE and cannot express the second one.

Trigger-only corpora leave `arguments` empty. `data/maven.train.jsonl` line 0 starts:

```json
{"event_type": "Know", "triggers": ["observed"], "arguments": []}
```

ACE conversion with `--merge-event-mentions` also writes `event_id`. `InputExample` keeps it.

### 1.3 relations -- a list of single-key objects

```json
"relations": [
  {"bind": {"head": "Db", "tail": "Ly49C"}},
  {"bind": {"head": "Db", "tail": "Ly49C"}}
]
```
From `data/bio_ner_relations.train.jsonl` line 25. The relation NAME is the key; `head`/`tail`
are surfaces. Duplicates are legal in the data but are **collapsed at scoring**:
`_gold_relation_set` (`gliner2/training/eval_metrics.py`) accumulates `(name, head, tail)`
into a `set`. The two identical `bind` rows above are ONE gold triple, so a corpus carrying
many exact-duplicate relations has a smaller effective support than its raw count suggests.
On this train split, 509 of 1,673 relation-bearing documents carry at least one exact
duplicate. A relation whose head or tail is empty or whitespace is dropped entirely.

### 1.4 classifications -- the menu travels WITH the answer

```json
"classifications": [
  {"task": "certainty",
   "labels": ["asserted", "hedged", "speculative", "denied"],
   "true_label": ["asserted"],
   "multi_label": false},
  {"task": "sentiment",
   "labels": ["positive", "negative", "neutral"],
   "true_label": ["neutral"],
   "multi_label": false},
  {"task": "language_register",
   "labels": ["technical", "plain", "legal", "colloquial"],
   "true_label": ["plain"],
   "multi_label": false}
]
```
From `data/cc_news_haiku45.train.jsonl` line 0. This is the one dimension whose gold record
carries its own `labels` menu, because a classification is only meaningful against its option
set. `true_label` is always a LIST even when `multi_label` is false.

### 1.5 json_structures -- a named record of fields

```json
"json_structures": [
  {"casualty_report": {
     "missing": "66",
     "location": "Villa St. Louis in the community of Orléans, Ontario"}}
],
"record_metadata": {
  "casualty_report": {"mode": "anchorless"}
}
```
From `data/casualty_anchorless.train.jsonl` line 0. Same single-key-object shape as relations:
the structure name is the key. Values are surfaces. `record_metadata` travels with the
structure and names the decode mode (`natural` | `latent` | `anchorless`), plus `anchor` when
the mode is `natural`. Every train record in this corpus carries both keys.

### 1.6 entity_types -- a JOIN, not a sixth dimension

```json
"entity_types": {
  "New Zealand": ["GPE"],
  "Australia": ["GPE"],
  "2017": ["Time"],
  "home security cameras": ["Device"],
  "“hijacking” devices": ["Capabilities"],
  "cybercriminals": ["Person"],
  "the user": ["Person"]
}
```
From `data/casie_typed.train.jsonl` line 0. Written by `tools/data/merge_entity_types.py`
**inside `output`**, never as an `entities` block. It maps an argument surface to the entity
type(s) that surface carries, so the typed role-constraint work can ask "is this filler's
type allowed for this role". Adding it as `entities` would silently invent entity supervision
the corpus never had. `cmnee_typed` carries `entity_types` beside `events` and no `entities`
block.

**`validate_data: true` drops this key.** `InputExample.from_dict` / `to_dict` rebuild
`output` from the five task dimensions, so sanitization removes `entity_types`. Traced on
`casie_typed.train.jsonl`: `ExtractorDataset(..., validate=False)` keeps the map;
`validate=True` drops it. The library default is `validate_data: true`. Event configs that
need the typed margin set `validate_data: false`.

### 1.7 entity_descriptions -- the prompt text for a type name

```json
"entities": {"Publisher": ["State University of New York Press"]},
"entity_descriptions": {
  "Publisher": "A publishing company affiliated with the State University of New York."
}
```
From `data/nuner_full.train.jsonl` line 0. Corpora whose type names are placeholders
(`e_0`, `Publisher`) put the meaning in this parallel map. `_schema_from_gold` copies it onto
the eval schema as its own key; the processor reads `schema["entity_descriptions"]`.
Validation keeps it.

### 1.8 coref_clusters -- top-level mention clusters

```json
"coref_clusters": [
  [{"text": "Prayuth Chan-ocha", "start": 58, "end": 75},
   {"text": "head", "start": 81, "end": 85}]
]
```
From `data/wikievents.train.jsonl` line 0 (first of 10 clusters). Each mention is a
`SurfaceSpan` into `input`. The key lives **beside** `output`, not inside it: 11% of
WikiEvents surfaces sit in two clusters of one document, so a surface cannot name its
cluster. Training copies the clusters onto the item schema as `_coref_clusters` and strips
them before compile. Validation preserves the top-level key. `gum_coref` records carry
`coref_clusters` and an empty `output`.

### 1.9 mention_types -- ACE surface to NAM/NOM/PRO

`convert_ace2005.py` writes `"mention_types": {"John Smith": "NAM", "He": "PRO"}` inside
`output`, plus `coref_clusters`. With `--offsets` it also writes `_ace_document`,
`_entity_mentions` and `_relation_mentions`. `InputExample.from_dict` drops `mention_types`
the same way it drops `entity_types`. The ACE mention lists survive validation because
`_MENTION_KEYS` are copied back onto the sanitized record.

### 1.10 Explicit character spans

A gold value may pin its occurrence instead of being re-found by surface search:
`{"text": "Kiox", "start": 112, "end": 116}` (`SurfaceSpan`, half-open character offsets).
The text at `[start, end)` must equal `text`, or the record is refused. Plain strings still
work, and every occurrence of the surface is gold. That is the behaviour the contained-span
dedupe tidies: a short listed surface re-matched INSIDE a longer gold mention of the same
type is dropped, about 9.8% of entity matches on eb21's corpora.

Offset gold now covers entities, event triggers and event arguments. `data/casie_off.train.jsonl`
line 0, first event:

```json
{
  "event_type": "Cyber.Ransom",
  "triggers": [{"text": "ransomware campaigns", "start": 1245, "end": 1265}],
  "arguments": [
    {"role": "Place", "entity": {"text": "New Zealand", "start": 1211, "end": 1222}},
    {"role": "Place", "entity": {"text": "Australia", "start": 1197, "end": 1206}}
  ]
}
```
Each slice of that record's `input` equals `text`. Validation keeps the span dicts.

---

## 2. Inference schema -- the question

### 2.1 The builder (the normal path)

```python
schema = (model.create_schema()
    .entities(["person", "organization", "location", "date"])
    .classification("sentiment", ["positive", "negative", "neutral"])
    .relations(["works_for", "located_in"])
    .events({"Attack": ["Attacker", "Target", "Place", "Time"]})
    .structure("contact")
        .field("email", dtype="str")
        .field("phone", dtype="str")
)
results = model.extract(text, schema)
```

Field `dtype` is `"str"` or `"list"`. `"string"` is refused by `Schema.from_dict`.
`.entities(["*"])` and `.entities(["any"])` expand to the 125-type general-domain taxonomy
(`DEFAULT_OPEN_VOCAB_ENTITIES`).

`events()` also takes a richer per-type form, and an empty role list for trigger-only types:

```python
.events({"Attack": {
    "roles": ["Attacker", "Target", "Place"],
    "description": "a deliberate hostile act",
    "role_descriptions": {"Attacker": "who carried it out"},
    "trigger_threshold": 0.4,
    "argument_threshold": 0.3,
    "exclusive_roles": ["Target"]}})
.events({"Know": []})
```

`exclusive_roles` is DECODE-TIME only -- a span bound to one instance cannot also bind to
another, resolved by Hungarian assignment across instances of that type. It needs no
retraining to turn on or off, but is only meaningful on a checkpoint trained with
`boundary_head.event_records: true`.

### 2.2 `default_schema` in a checkpoint's `config.json`

Every checkpoint ships the schema it was trained on, so a model is self-describing. Read it:

```bash
uv run python -c "
import json; d = json.load(open('<checkpoint>/config.json'))
print(sorted(d['default_schema']))
print(d['default_schema'].get('open_vocab'))
print(d.get('label_style', {}).get('name'))
print(d.get('inference_defaults'))
"
```

Real output from `whr778/gliner2-eb23a` -- keys `["classifications", "events",
"open_vocab", "relations"]`, 318 event types, 16 classification tasks, 904 relation names,
and NO `entities` key:

```json
{"events": {
   "Accident":  ["Date", "Location", "Result", "Subject"],
   "Attack":    ["Attack_Target", "Attacker", "Date", "Death_Count",
                 "Injured_Count", "Location"],
   "Collapse":  ["Collapsed_Structure", "Date", "Death_Count", "Injured_Count"],
   "Cyber.Ransom": ["Attack_Pattern", "Attacker", "Damage_Amount", "Payment_Method",
                    "Place", "Price", "Time", "Tool", "Victim"]},
 "classifications": [
   {"task": "actionability",
    "labels": ["Advisory", "Informational", "Requires_Action"]}],
 "open_vocab": ["entities"]}
```

(events and classifications truncated here for reading; the file carries all 318 and all 16.)
`eb16-eventrecords-tr` is the older spelling of the same trap: 78 event types, roles such as
`Death Count` and `attack_target` beside `Attacker`. Label style `title_snake` from
`unified-full-v4.yaml` is what writes `Attack_Target` and `Death_Count` on eb23a.

**Shipped beside it:** `label_map` and `label_style` (the training label transform; a consumer
must apply them so its labels are spelled the way the model trained) and `inference_defaults`
(the swept threshold, decode, and per-head picks). On eb23a that block is
`threshold: 0.9`, `chunk_size: 4096`, `global_decode: true`, and
`per_head_thresholds` for classification / entity / event / relation / structure.
`apply_label_map(schema, label_map, label_style)` applies the map and the style.

**`open_vocab` is the trap.** Past `_OPEN_VOCAB_LIMIT = 1000` distinct labels a dimension is
open-vocabulary: `derive_schema` records the dimension name under `open_vocab` and OMITS its
label list entirely (deliberately -- a truncated list would read as a complete ontology).
eb16, eb21, eb22g and eb23a event checkpoints carry `open_vocab: ["entities"]` and NO entity
list. The practical consequence, paid for once already: full-menu eval cannot widen entities,
so `eval_fullmenu_entity_*` are GOLD-menu numbers under a full-menu key name. A CASIE-only
checkpoint such as `gliner2-casie-eb23a` ships a concrete 21-type entity list and no
`open_vocab` marker.

### 2.3 `Schema.from_dict` -- the same dict, rehydrated

```python
from gliner2.inference.schema import Schema
schema = Schema.from_dict(json.load(open("<checkpoint>/config.json"))["default_schema"])
```
`from_dict` drops `open_vocab`, so a round-trip through it silently loses the open-vocabulary
dimensions. Offer those labels explicitly if you need them scored. `"*"` / `"any"` in
`entities` expand before validation.

**Strict since v2.1.0:** any other unknown key raises a `ValidationError`, so a typo
(`"entitys"`) fails instead of being ignored. `open_vocab` is dropped before validation
because shipped schemas carry it. `from_dict` takes the builder's options: per-type
`description` and `threshold` for entities and relations; `cls_threshold`, `top_k`, label
descriptions, prompts and examples for classifications; `event_descriptions` and
`event_role_descriptions` for events.

---

## 3. What eval does to the schema: menus

Three published menus. Quote the one that produced the number. Details live in `METRICS.md`.

| menu | what each record is offered | where the numbers live |
|---|---|---|
| **gold** (default) | `_schema_from_gold`: the labels in that document's own gold | the plain `eval_*` keys |
| **model schema** | the checkpoint's shipped `default_schema` on every record | a nested `model_schema` object |
| **full menu** | the gold schema plus a capped sample of absent labels | `eval_fullmenu_*` |

`compute_metrics(..., full_menu=..., menu_negatives=20)` calls `_widen_with_absent`
(`gliner2/training/eval_metrics.py`) to add labels the document does NOT have:

```bash
uv run python tools/train/eval.py --config <cfg> --split test \
    --threshold 0.3 --full-menu --menu-negatives 20
```

- Gold menu: the model is offered only labels the document actually has, so **the menu cannot
  express a wrong answer**. Precision is inflated by construction -- the incumbent's
  `event_type` precision is 1.0000 under gold and 0.2228 under the full menu.
- Full menu: gold plus up to `menu_negatives` absent labels, sampled deterministically from a
  seed derived from the RECORD INDEX, so two checkpoints see the identical menu for the
  identical document. That determinism is what makes the comparison legal.
- **Only entities, events and relations are widened.** Classification and structure are not in
  `_widen_with_absent` at all -- proven by gold == full for both. Their "full-menu" rows are
  gold-menu numbers. And entities are widened only if the menu carries an entity list, which
  an `open_vocab` checkpoint does not (2.2).

`prepare_model_schema` builds the model-schema menu: `open_vocab` is removed, each structure
is given `mode` and `anchor` when those are omitted, and the checkpoint's `label_map` /
`label_style` are applied. Gold answers stay intact. Current event configs set
`eval.calibration_menu: model_schema` and `eval.model_schema: true`.

Any precision-targeting intervention -- negatives, the typed margin -- is structurally
invisible under the gold menu. Score it under a menu that can express a wrong answer.

### 3.1 Menu modes (MENU_SPEC.md)

Production sends a CURATED menu per application, so eval, calibration and the blind test can
each be scored under the menu production will send. In config: `eval.menu`,
`eval.calibration_menu`, `eval.app_menus`. `parse_menu` accepts:

| mode | what each document is offered |
|---|---|
| `gold` | its own gold labels (the old default; precision inflated) |
| `widened:K` | gold plus K absent labels from its corpus's pool |
| `corpus_full` | gold plus its corpus's whole label pool (capped) |
| `model_schema` | the checkpoint's shipped `default_schema` |
| `app:<name>` | a fixed application menu, e.g. `app:news55` (125 entity / 55 event types); scored only on corpora the menu is EXHAUSTIVE for, with gold projected onto the menu |

An application menu file is `{"name", "exhaustive_for": [corpora], "schema": {...}}`. It is
mapped through the run's `label_map` and `label_style` before use.
`tools/train/sweep_menu_threshold.py` picks a threshold under a menu;
`score_predictions.py --menu app:<file>` scores an `infer.py` file under one.

**Order is part of the question.** Models trained before be581a1 read entity label POSITION:
gold first in training. Under a menu in any other order, their entities collapsed (0.000 vs
0.646 on the same labels). `tools/train/probe_label_order.py` checks a model.

---

## 4. Gotchas that have actually bitten

- **`derive_schema` keeps trigger-only event types** with an empty role list, matching
  `_schema_from_gold`. It still **drops single-label classification tasks**. A classification
  task present in the data can be absent from `default_schema` for that reason alone.
- **`validate_data: true` rebuilds `output` through `InputExample`.** That keeps the five
  task dimensions, `entity_descriptions`, `record_metadata`, span dicts and `event_id`. It
  drops `entity_types` and `mention_types`. Top-level `coref_clusters` and the ACE mention
  lists are copied back after sanitization.
- **Scan every nesting depth, and the keys beside `output`.** Reading `rec["events"]` instead
  of `rec["output"]["events"]` hid 147,456 Chinese labels. `coref_clusters` is top-level.
  Check the label MENU separately from the answers: a corpus can present a Chinese menu with
  English answers.
- **An empty inline `labels:` block in a training config silently OVERRIDES `labels_file`.**
  Delete it, or the wiring is a no-op that looks done.
- **Never compare across a changed test set.** If the eval config's corpus list moved, the
  denominator moved; `compare_runs.py` refuses, and so should you.
- **`eval_provenance`** records the operating point (threshold, menu, split, record count).
  Files written before 2026-09-18 have none, and a `<split>_metrics.json` without it records
  314 numbers and nothing about how they were produced.

## Related

- `tools/data/TRAINING_DATA.md` -- the corpora themselves
- `tools/data/README.md` -- the converters
- `METRICS.md` -- what each metric key means
- `tools/events_working_papers/MENU_SPEC.md` -- menu modes
- `tools/events_working_papers/EXPERIMENT_CATALOG.md` -- every run
