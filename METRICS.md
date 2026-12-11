# Evaluation Metrics

How GLiNER2 scores a model during training and on a blind test set. The scorer
is [`gliner2/training/eval_metrics.py`](gliner2/training/eval_metrics.py),
re-exported from [`gliner2/training/metrics.py`](gliner2/training/metrics.py).
`metrics.py` itself defines the boundary-training recalls (proposal oracle,
start and end), a different measurement. The trainer calls
`compute_metrics` once per evaluation pass and merges the returned dict into
its own metrics.

The one exception is the last section: **TVD** compares two CORPORA rather than a
prediction against its gold, so it has no gold and no place in the trainer. It lives in
[`tools/data/compare_label_distributions.py`](tools/data/compare_label_distributions.py)
and is documented here so every metric this project quotes has one definition.

- [Quick start](#quick-start)
- [What gets scored](#what-gets-scored)
- [Strict vs relaxed](#strict-vs-relaxed)
- [Micro, macro, support](#micro-macro-support)
- [Per-category match semantics](#per-category-match-semantics)
- [The overall `event` metric](#the-overall-event-metric)
- [Fine-grained span error analysis](#fine-grained-span-error-analysis)
- [Returned keys](#returned-keys)
- [The classification report](#the-classification-report)
- [Worked example](#worked-example)
- [Driving best-checkpoint selection](#driving-best-checkpoint-selection)
- [TVD — comparing two corpora](#tvd--comparing-two-corpora-not-two-predictions)
- [Notes and edge cases](#notes-and-edge-cases)

---


## The MENU is part of a metric's identity

> **The two schemas, and worked examples of both:** `tools/data/SCHEMA_EXAMPLES.md` catalogues
> the EVALUATION schema (the gold `output` block in a corpus record) against the INFERENCE
> schema (the menu you hand `model.extract`, and the `default_schema` every checkpoint ships in
> its `config.json`), with a real example of all five dimensions and the `open_vocab` trap that
> makes `eval_fullmenu_entity_*` gold-menu numbers under a full-menu key name.

A metric here is always quoted with its type (F1, TVD, RMSE, nrmse). For any schema-driven
task there is a second thing that must be quoted with it: **the label menu the model was
scored against.**

`_schema_from_gold` — the default eval path — builds the menu from each document's OWN gold.
The model is asked *"which of these are here?"* where every option is there by construction, so
it is never scored on proposing something that is not.

For heads with a span to get wrong this only inflates precision. For **`event_type`, which has
no span component, it pins precision at exactly 1.0000**, and therefore

    F1 = 2R / (1 + R)

exactly — verified against every gold-menu `event_type` reading on file, two models x (five
validation thresholds + one blind test): **12 of 12 match to 1e-4**. Every gold-menu
`event_type` F1 this project has published is a reparameterisation of recall and carries no
independent information. A model-schema `event_type` F1 is a different number: its precision
is measured.

Measured against a real 8-type menu instead, the same model scores precision **0.5521**, not
1.0000, and invents a type in 142 of 317 predictions.

Three published menus. Quote the one that produced the number.

| menu | what each record is offered | where the numbers live |
|---|---|---|
| **gold** (default) | `_schema_from_gold`: the labels in that document's own gold | the plain `eval_*` keys |
| **model schema** | the checkpoint's shipped `default_schema` on every record, including records whose gold schema is empty | a nested `model_schema` object (`schema_counts`, `threshold`, `per_head_thresholds`, and the same `eval_*` keys inside it) |
| **full menu** | the gold schema plus a capped sample of absent labels | `eval_fullmenu_*`, never merged into the plain keys |

`score_model_schema` builds the model-schema menu with `prepare_model_schema`: `open_vocab` is removed, each structure is given `mode` and `anchor` when those are omitted, and the checkpoint's `label_map` / `label_style` are applied. The gold answers are left intact. A label the shipped schema does not ask for stays in the gold and counts as a miss. An application menu (`build_menus`, mode `app:<name>`) is the path that drops unasked gold (`project_gold`), and it scores only corpora the menu is exhaustive for. `eval.model_schema: auto` runs the model-schema pass when the shipped schema has no `open_vocab` marker and its label count is from 1 to 128; `true` runs it whenever a schema exists; `false` skips it.

Under the model schema, `event_type` precision is a measurement: the menu contains types the document does not. Under the gold menu it is still pinned at 1.0000, and that F1 is still recall.

The full-menu pass (`tools/train/eval.py --full-menu`, `_widen_with_absent`) samples at most `menu_negatives` absent labels per record (default 20) from a seed derived from the record index, so two checkpoints see the same menu on the same document. It widens **entities, events, and relations only**, and only a dimension the gold schema already contains. Classification and structure rows under `eval_fullmenu_*` are the gold-menu numbers. An `open_vocab` checkpoint has no concrete entity list, so `eval_fullmenu_entity_*` stays the gold-menu figure under a full-menu key name.

Gold-menu and model-schema thresholds are calibrated separately. A published comparison uses each menu's own picks.

**Rules:**

- Report gold-menu `event_type` as **recall**. Report model-schema `event_type` as precision, recall, and F1.
- State the menu beside any precision figure from a schema-driven task.
- Keep `eval_fullmenu_*` and `model_schema` out of the plain `eval_*` keys. Every historical published number is a gold-menu number.

Source: [`EVENT_ARGUMENT_DIAGNOSIS.md`](tools/events_working_papers/EVENT_ARGUMENT_DIAGNOSIS.md)
§4h, §4i; model schema in `score_model_schema`.

## Quick start

```python
from gliner2.training import GLiNER2Trainer, TrainingConfig, make_compute_metrics

trainer = GLiNER2Trainer(
    model, TrainingConfig(...),
    compute_metrics=make_compute_metrics(batch_size=16, threshold=0.5),
)
```

Four entry points:

| Function | Use |
|---|---|
| `make_compute_metrics(batch_size, threshold)` | Returns a `(model, eval_dataset) -> dict` hook for the trainer. |
| `compute_metrics(model, eval_dataset, batch_size, threshold)` | Score a dataset directly; returns a flat `{metric_name: value}` dict. `menus[i]` replaces the gold schema for record `i`. `per_head_thresholds` decodes each head at its own threshold. |
| `score_model_schema(model, eval_dataset, ...)` | Offer `model.config.default_schema` on every record. Same key scheme, plus `schema_counts`. The training writer stores this dict under `model_schema`. |
| `evaluate_checkpoint(checkpoint_dir, test_data, ...)` | Load a saved checkpoint and score a test set — the blind final-test pass, typically against `out/<run>/best`. |

`eval_dataset[i]` must yield `(text, gold_output_dict)`. The trainer's
`ExtractorDataset` already satisfies this.

### How a record is scored

For each record whose offered menu is non-empty, `compute_metrics`:

1. **Builds the menu.** The default is `_schema_from_gold`: the entity labels,
   relation names, classification tasks and labels, event types and roles, and
   structure fields present in that record. `menus[i]`, when passed, is offered
   instead, which is how `--model-schema` scores every record against the
   shipped schema. The model is told which labels to look for and is scored on
   the surfaces it returns for them.
2. Runs `model.batch_extract(texts, schemas, ...)` to get predictions.
3. Tallies per-label true positives / false positives / false negatives for
   every category, in both a **strict** and a **relaxed** regime.
4. Finalizes each into micro/macro precision, recall, F1, support, and a
   per-label text report.

A category absent from the eval set is silently omitted from the output.

---

## What gets scored

Eight categories, each derived from a gold field and a prediction block:

| Category | Scores | Gold field | Prediction block | Per-label key |
|---|---|---|---|---|
| `entity` | entity spans | `output.entities` `{label: [surface]}` | `entities` | label |
| `relation` | relation triples | `output.relations` `[{name: {head, tail}}]` | `relation_extraction` | relation name |
| `classification` | task labels | `output.classifications` `[{task, labels, true_label}]` | `<task>` key | task |
| `structure` | filled fields | `output.json_structures` `[{name: {field: value}}]` | top-level key = structure name | `name.field` |
| `event_type` | event-type presence | `output.events[].event_type` | `event_extraction` keys | event type |
| `event_trigger` | trigger spans | `output.events[]` `{event_type, triggers}` | `event_extraction` | event type |
| `event_argument` | argument spans | `output.events[].arguments` `[{role, entity}]` | `event_extraction` | role |
| `event` | **combined** type + trigger + argument | (all of the above) | (all of the above) | namespaced |

The "per-label key" is the dimension along which results are broken out in the
per-label report and averaged for the macro score.

---

## Strict vs relaxed

Every category is reported twice:

- **strict** — exact match. Surfaces must be identical after trimming
  surrounding whitespace (case-sensitive).
- **relaxed** — the discrete *type/label* parts still match exactly, but the
  *surface* parts only need to **overlap**. Matching is one-to-one, and the
  matcher runs normalized-exact pairs first and overlap pairs second, so
  **relaxed can never score below strict** on the same data.

### The overlap rule

Two surfaces "overlap" (`_overlap`) when, after lowercasing and collapsing
whitespace, any of these hold:

- they are equal,
- one contains the other as a substring, or
- they share a token of length ≥ 2 that is not a stopword.

The stopword list (`the, a, an, of, in, on, at, to, for, and, or, by, with,
from, as, is, are, was, were`) keeps function words from creating spurious
matches — `"the president"` and `"the bombing"` do **not** overlap.

Examples that overlap: `New York City` ↔ `New York` (substring); `Bank of
America` ↔ `America` (shared content token); `USA` ↔ `usa` (normalized-equal).

### What the matcher is not

Four properties that are easy to assume and are not true here. They matter most
for events, where a mention carries several arguments.

**There is no IoU, Jaccard, or any overlap *ratio*.** `_overlap` is a boolean
predicate: equal, or substring either way, or **at least one** shared
non-stopword token of length ≥ 2. One token is enough, however long the two
surfaces are — `North Carolina` overlaps `Carolina Panthers stadium` on
`carolina`. There is no threshold to tune and no partial credit: a pair either
matches or it does not.

**Matching is on surface strings, not character offsets.** Nothing compares
span boundaries, so "span IoU" has no analogue in this implementation. Two
distinct mentions of the same string are identical to the matcher; for
arguments, the `trigger_key` in the strict key is what separates them.

**Scoring is per argument, never per event.** Each argument is one element of a
set, and TP/FP/FN accumulate over arguments. **An event is not required to have
all its arguments correct to earn credit** — a mention with four gold arguments
of which two are predicted correctly contributes 2 TP and 2 FN, not one failed
event. There is no event-level conjunction anywhere in the metric. The one
place a mention-level effect appears is strict scoring's `trigger_key`: get the
trigger set wrong and *every* argument of that mention misses under strict,
because the key no longer matches — but that is the key's doing, not an
all-or-nothing rule over arguments.

**Since 2026-08-29 there is one deliberate exception**, reported alongside rather
than replacing the above: the `per_event` keys in **Per-event completeness**
score each event as a unit. Every key described in the rest of this section
remains argument-pooled.

**Relaxed matching is greedy one-to-one, not optimal assignment.** Predictions
are walked in sorted order and each takes the first eligible unused gold item.
This is deterministic, but it is not a maximum matching: an early prediction can
consume a gold item that a later prediction would have matched better, leaving
the later one a false positive. Strict scoring is unaffected — it is plain set
intersection.

### Worked example: 4 gold arguments, 3 matched

> **"I matched 3 arguments but gold had 4 — what is the score, strict and
> relaxed?"**
>
> **TP 3, FP 0, FN 1 → precision 1.000, recall 0.750, F1 0.857 — and strict and
> relaxed are identical.**
>
> The fourth argument is a single false negative, not a failed event. Precision
> stays at 1.000 because the model predicted nothing wrong; it simply stopped
> early, and the metric charges that to recall alone. Strict and relaxed agree
> because relaxed only differs when a prediction is *nearly* right — here there
> is no fourth prediction for it to rescue.
>
> Had the model instead predicted a fourth argument and got it wrong, that is
> TP 3 / FP 1 / FN 1 → F1 0.750: **guessing wrong scores lower than staying
> silent**, on the same three correct arguments.

One event mention, four gold arguments. Every row below is the **contribution of
this one document** — micro F1 pools TP/FP/FN across the whole eval set before
computing P/R/F1, so a single event never has a score of its own. Numbers
produced by running the matchers, not by hand.

| what the model predicted | strict | relaxed |
|---|---|---|
| 3 of the 4, all exact, nothing extra | TP 3 / FP 0 / FN 1 → P 1.000, R 0.750, **F1 0.857** | identical |
| 4: three exact + one **wrong** entity | TP 3 / FP 1 / FN 1 → **F1 0.750** | identical |
| 4: three exact + one **near-miss** entity (`Carolina` for `North Carolina`) | **F1 0.750** | TP 4 → **F1 1.000** |
| all 4 arguments exact, but the **trigger** is wrong | TP 0 / FP 4 / FN 4 → **F1 0.000** | TP 4 → **F1 1.000** |

Three things to read off it:

- **Missing an argument costs recall only.** Predicting three of four and
  stopping gives precision 1.000 — silence is not punished, only the miss is.
- **Wrong and nearly-right are the same under strict and differ under relaxed.**
  That is the entire strict/relaxed distinction on a single row.
- **A wrong trigger zeroes every argument of that mention under strict**, because
  `trigger_key` is part of the strict key, while relaxed drops the trigger link
  and is untouched. A large strict-vs-relaxed gap on `event_argument` is usually
  a trigger problem, not an argument problem.

### Duplicates collapse

Both strict and relaxed operate on **sets**. Two gold arguments identical in
every scored component — same `(event_type, role, entity, trigger_key)` for
strict, same `(event_type, role, entity)` for relaxed — collapse to one element
and are scored once. A model that emits the same argument twice is not
penalised for the repeat, and gold that lists it twice does not get double
credit.

---

## Micro, macro, support

For a set of per-label counts (TP/FP/FN):

```
precision = TP / (TP + FP)
recall    = TP / (TP + FN)
f1        = 2 * precision * recall / (precision + recall)
```

(Any denominator of 0 yields 0.0.)

- **micro** — pool TP/FP/FN across *all* labels, then compute P/R/F1 once.
  Dominated by frequent labels; this is the headline number.
- **macro** — compute P/R/F1 per label, then take the **unweighted mean**.
  Every label counts equally, so rare labels matter as much as common ones.
- **support** — total gold count for the category, i.e. `Σ (TP + FN)`. This is
  the number of gold items the category was scored against.

---

## Per-category match semantics

- **Entity** — strict `(label, surface)`; relaxed = label exact + surface
  overlap. Aggregated per label.
- **Relation** — strict `(name, head, tail)`; relaxed = name exact + *both* head
  and tail surfaces overlap. Aggregated per relation name. The prediction parser
  accepts the engine's `(head, tail)` tuple shape and the
  `{"head": ..., "tail": ...}` dict shape (with or without spans/confidence).
- **Classification** — strict `(task, label)`; relaxed = task exact + label
  overlap. Multi-label gold/preds are unrolled and each `(task, label)` scored
  individually. Aggregated per task.
- **Structure** — strict `(name, field, value)` per filled field; relaxed =
  `(name, field)` exact + the value overlaps. Field-level, because instances
  carry no identity: aligning a predicted instance to a gold instance would
  need a matching heuristic that itself decides the score. Aggregated per
  `name.field`. Two instances that fill a field with the same value collapse
  to one triple. Predictions may be a string, `{"text": ...}`, or a list of
  either (the joint decode emits a list). A classification answer shaped
  `{"label", "confidence"}` is skipped, so it is not scored as a structure.
- **Event type** — `(event_type,)` presence among events that have a trigger
  surface. A triggerless event does not enter this set, and it does not enter
  strict `event_argument` (`trigger_key` is required). There is no surface to
  relax, so **strict == relaxed**. OneIE's external keys still count a
  triggerless argument and report that count separately.
- **Event trigger** — strict `(event_type, trigger)`; relaxed = event_type exact
  + trigger surface overlap (consistent with entity/relation relaxed). A
  mention's `triggers` list is flattened, so a two-trigger mention contributes
  two `(event_type, trigger)` pairs. Aggregated per event type.
- **Event argument** — strict `(event_type, role, entity, trigger_key)`, where
  `trigger_key` is the mention's full trigger set as a canonical sorted tuple
  (e.g. `("bombed",)`, or `("killed", "shot")` for a two-trigger mention);
  relaxed = `(event_type, role)` exact + entity overlap, dropping the trigger
  link entirely. Aggregated per role. `trigger_key` is part of the **strict**
  key so that identical `(type, role, entity)` arguments from different event
  mentions are distinguished — a consequence is that a wrong or incomplete
  predicted trigger set makes **all** of that mention's arguments miss under
  strict scoring (they still match under relaxed).

---

## OneIE-comparable metrics — EXTERNAL ONLY, and never a head

Four extra keys exist solely so this line can be compared with the event-extraction
literature. **They are not our metrics, they must never be quoted as
`event_argument`/`event_trigger`, and none of them is a scored head.**

OneIE's criteria, verbatim from the paper (section 4.2) and matched in its `scorer.py`:

> *"A trigger is correctly identified (**Trig-I**) if its offsets match a reference
> trigger. It is correctly classified (**Trig-C**) if its event type also matches."*
>
> *"An argument is correctly identified (**Arg-I**) if its offsets and event type match a
> reference argument mention. It is correctly classified (**Arg-C**) if its role label also
> matches."*

| key | criterion | emitted as |
|---|---|---|
| **Trig-I** | `(trigger)` — span alone, no event type | `eval_trigi_external_*` |
| **Trig-C** | `(event_type, trigger)` | `eval_trigc_external_*` |
| **Arg-I** | `(event_type, entity)` — no role | `eval_argi_external_*` |
| **Arg-C** | `(event_type, role, entity)` — no trigger | `eval_argc_external_*` |

### The DIFFERENCES are the reason to have them

The levels are for citation. The gaps are diagnostics that exist nowhere else in this file,
because `event_trigger` and `event_argument` each report their failure as a single number:

- **Trig-I − Trig-C** = trigger **TYPE** confusion, with the span already correct.
- **Arg-I − Arg-C** = **ROLE** confusion, with the span and event type already correct.

Worked example (`tests/training/test_argc_metric.py`), where every span is found and the
only errors are classification: Trig-I **1.0000** / Trig-C **0.8000** (+0.200 is type
confusion), Arg-I **1.0000** / Arg-C **0.6667** (+0.333 is role confusion).

### What each one counts, and what it is good and bad for

Every prediction and every gold item is reduced to its key (table above). A predicted key
that is also a gold key is a **true positive**; a predicted key with no gold match is a
**false positive**; a gold key never predicted is a **false negative**. Precision = TP /
(TP + FP), recall = TP / (TP + FN). So what a metric FORGIVES is exactly what its key
leaves out.

| metric | a hit needs | it forgives | good for | blind to |
|---|---|---|---|---|
| **Trig-I** | the trigger span | the event type | "did it find where events are mentioned?" -- the cleanest recall signal for triggers | calling an attack a meeting still counts as found |
| **Trig-C** | trigger span + event type | nothing about the trigger | the literature's standard trigger number; matches our `event_trigger` strict up to case and surface keying | says nothing about arguments |
| **Arg-I** | argument span + event type | the role | "did it find the participants of the right kind of event?" | swapping Attacker and Victim still counts as found |
| **Arg-C** | argument span + event type + role | **which event instance** the argument belongs to | comparability with published OneIE-style work | crediting an argument attached to the WRONG event of the right type -- the exact failure `event_records` exists to fix, and the one the EKF cannot tolerate |

**Strengths, taken together.** They are the only numbers here that line up with published
event-extraction results, and their GAPS isolate one error each: Trig-I - Trig-C is type
confusion, Arg-I - Arg-C is role confusion, and Arg-C - `event_argument` strict is
**binding** error (right participant, right role, wrong event instance).

**Weaknesses, taken together.** Each is looser than the metric it refines, so it reads
HIGHER without the model being better; keyed on surface, a repeated mention counts once;
and pooled over corpora they inherit the pool's language mix -- on eb17's blind test the
argument gold is 88.4% Chinese CMNEE, while English arguments score 0.0000. **Never quote
one without a per-corpus or per-language column beside it.**

**Measured on eb17-best's blind test** (20,717 records, re-scored 2026-09-29 at the shipped
operating point, micro):

| | Precision | Recall | F1 |
|---|--:|--:|--:|
| Trig-I | 0.7512 | 0.4261 | 0.5438 |
| Trig-C | 0.6675 | 0.4037 | 0.5031 |
| Arg-I | 0.6122 | 0.1233 | 0.2052 |
| Arg-C | 0.6053 | 0.1217 | 0.2027 |
| ours: `event_argument` strict | | | 0.1752 |
| ours: `event_argument` relaxed | | | 0.2288 |

Read through the gaps: Trig-I - Trig-C = **0.041** (type confusion is small), Arg-I - Arg-C =
**0.003** (role confusion is negligible), Arg-C - strict = **0.028** (some binding error).
The dominant failure is none of these -- it is argument **recall**, 0.12 at every level of
matching. The bracket `strict 0.1752 <= Arg-C 0.2027 <= relaxed 0.2288` holds, which is the
check that the two accountings agree.

### Three deviations from OneIE, each deliberate

- **Keyed on SURFACE, not offsets.** Our gold stores surfaces and true offsets cannot be
  reconstructed from it. Where a surface repeats in a document, offsets would give two
  mentions and a surface gives one key — so this is *more lenient there* and identical
  everywhere else. Stated rather than passed off as parity.
- **Case-insensitive**, because offsets are inherently case-agnostic.
- **Trigger-less events are INCLUDED**, and counted separately as
  `eval_argc_external_triggerless_{gold,pred}`, so the differing denominators against our
  own strict metric are visible rather than discovered later from a mismatched support
  column.

### Why they are quarantined

Each is **looser than the metric it refines** — `Trig-I ≥ Trig-C` and `Arg-I ≥ Arg-C` *by
construction* — and Arg-C in particular credits an argument bound to the **wrong instance**
of the right type, which is the exact failure `event_records` exists to fix. On identical
predictions Arg-C can read **0.800 where our strict reads 0.000**. So all four are:

- absent from `primitive_heads`, and therefore from `overall_*_micro_f1`,
  `head_macro_f1` and `head_min_f1` — the last of which is what a base **selects its
  checkpoint on**;
- named `*_external` so nothing prefix-matching `event_` can pick them up;
- guarded by `tests/training/test_argc_metric.py`, fail-checked by planting each name in
  `primitive_heads` and confirming the test fails.

Quote them only inside their bracket:
`event_argument_strict ≤ argc_external ≤ event_argument_relaxed`.

## Comparing the regimes: strict, relaxed, fair and OneIE

Four accountings score the same predictions. They differ only in what the matching KEY keeps,
so a gap between two of them measures exactly the requirement one drops. Read from the code
(`eval_metrics.py`: `_gold_event_*_set`, `_items_*`, and the fair block that feeds
`_classify_span_errors`), not from the prose above.

**What each one requires, per head**

| head | regime | event type | role | trigger link | span match | near-miss handling |
|---|---|---|---|---|---|---|
| entity | strict | -- | label exact | -- | exact | a wrong label is 1 FP + 1 FN |
| entity | relaxed | -- | label exact | -- | any overlap = full TP | same |
| entity | fair | -- | label, matched across labels | -- | exact, or HALF credit on a boundary error | charged once |
| trigger | strict | exact | -- | -- | exact | 1 FP + 1 FN |
| trigger | relaxed | exact | -- | -- | any overlap = full TP | same |
| trigger | fair | matched across types | -- | -- | exact or half credit | charged once |
| trigger | Trig-C | exact | -- | -- | exact, case-insensitive | 1 FP + 1 FN |
| trigger | Trig-I | **dropped** | -- | -- | exact, case-insensitive | -- |
| argument | strict | exact | exact | **required** | exact | 1 FP + 1 FN |
| argument | relaxed | exact | exact | dropped | any overlap = full TP | same |
| argument | Arg-C | exact | exact | dropped | exact, case-insensitive | 1 FP + 1 FN |
| argument | Arg-I | exact | **dropped** | dropped | exact, case-insensitive | -- |
| argument | fair | **dropped** | matched across roles | dropped | exact or half credit | charged once |

**Which orderings hold by construction, and which do not.**

- Arguments: `strict <= Arg-C` always -- Arg-C is strict minus the trigger requirement. `Arg-C
  <= Arg-I` always -- Arg-I also drops the role. `Arg-C <= relaxed` in practice (relaxed keeps
  every Arg-C requirement except exactness), which is why the model card prints it as a
  sanity bound that can fail.
- **Fair is NOT ordered against the others on arguments.** It is the only accounting that
  drops the EVENT TYPE (its key is `(role, entity)` per record), so it can read above relaxed
  and Arg-C; and it gives HALF credit where relaxed gives full, so it can also read below.
  It answers a different question -- "did the right participant get the right role, ignoring
  which event?" -- not "strict with partial credit".
- Triggers: `Trig-C <= Trig-I` always. `Trig-C` and strict key on the same pair and differ
  only by case and surface keying, so they track each other.
- Entities have no OneIE counterpart here (OneIE's entity metric scores ACE mention types,
  which our data does not carry -- see below).

**Measured on eb17-best's blind test** (20,717 records, re-scored 2026-09-29 at the shipped
operating point), micro F1:

| head | strict | relaxed | fair | OneIE -C | OneIE -I |
|---|--:|--:|--:|--:|--:|
| entity | 0.5736 | 0.6431 | 0.6300 | -- | -- |
| event trigger | 0.5024 | 0.5079 | 0.5140 | 0.5031 | 0.5438 |
| event argument | 0.1752 | 0.2288 | 0.2356 | 0.2027 | 0.2052 |

Reading it:

- **Entities** lose 0.07 to boundaries (strict -> relaxed); fair recovers most of it
  (0.6300), because it gives half credit on a boundary error and charges a label swap once.
- **Triggers** barely move across strict, relaxed, fair and Trig-C (0.50-0.51): trigger
  errors are not boundary or near-miss errors. Trig-I sits 0.04 higher, so what remains is
  mostly type confusion.
- **Arguments** move most, and the gaps name the cause: strict -> Arg-C is +0.028 (binding:
  right participant and role, wrong event instance), Arg-C -> Arg-I only +0.003 (roles are
  rarely confused), and every accounting stays near 0.2. The failure is RECALL (strict
  recall 0.11) that no accounting forgives. Pooled over corpora, and 88.4% of the argument
  gold is Chinese CMNEE; English arguments score 0.0000 under all of them.

**Not implemented: OneIE's `mention` metric.** It scores ACE's NAM/NOM/PRO mention-type
annotation. `convert_ace2005.py` tracks `entity_mention_type` but uses it only to FILTER and
never writes it to the output JSONL, so the metric would have no source and would read a
permanent 0.0000 — indistinguishable from a real failure. It needs the converter to emit the
field first.

## The overall `event` metric

`event` is a single combined score over the three event sub-categories. Their
TP/FP/FN counters are **summed**, then finalized like any other category, so the
**micro** numbers are the pooled aggregate of event types, triggers, and
arguments.

Two deliberate design points:

1. **The event type is counted in all three buckets** at different
   granularities (as bare type presence, inside the trigger key, and inside each
   argument key). This is intentional — "combined type + trigger + arguments"
   means all three contribute.
2. **Per-label rows are namespaced** `type:`, `trigger:`, `arg:` before
   summing, so the combined report keeps `type:Attack` distinct from
   `trigger:Attack` and never silently merges them. Namespacing affects only the
   per-label/macro breakdown; the micro totals are unchanged.

---

## Fine-grained span error analysis

An **additive diagnostic** for **entities and event spans (triggers,
arguments)**, based on Ortmann (2022), [*Fine-Grained Error Analysis and Fair
Evaluation of Labeled Spans*](https://aclanthology.org/2022.lrec-1.150/). It
runs automatically whenever those categories are scored and leaves the
strict/relaxed regimes untouched.

**The problem it addresses.** Strict/relaxed **double-penalize a near-miss**: a
span with the right surface but the wrong label, or the right label but a
slightly-off boundary, becomes *both* a false positive (under the predicted
label) and a false negative (under the gold label) — two errors for one
almost-right annotation. The strict/relaxed matchers pair only within a label
(`_match_relaxed`), so a label confusion is invisible: it looks like a
hallucination plus an unrelated miss.

**What it does.** For each record it matches predicted vs gold spans **across
labels**, one-to-one, and tags each pairing with a single typed error. The
"label" is the entity type, the event type (for triggers), or the role (for
arguments); the "surface" is the span text:

| Type | Meaning |
|---|---|
| `COR` | correct — same label, same surface |
| `LE` | labeling error — same surface, wrong label |
| `BES` | boundary error, system **s**maller (pred surface ⊂ gold) |
| `BEL` | boundary error, system **l**arger (gold surface ⊂ pred) |
| `BEO` | boundary **o**verlap — shared content token, no containment |
| `LBE` | labeling+boundary error — wrong label *and* overlapping surface |
| `FP` / `FN` | pred / gold with no overlapping counterpart at all |

Matching is greedy in priority order `COR → LE → BE → LBE`, so every annotation
is counted once. The order is our adaptation; the result is deterministic given
the fixed order and sorted inputs. Relabeling an already-matched pair does not
move the fair score below (equal weights), but because the match is greedy, in
rare records where one prediction overlaps several gold spans the order can
change which pairs match and thus shift the counts slightly.

It also records **label confusions** — the `(gold_label → pred_label)` pairs
behind every `LE`/`LBE` — and prints them as a small table under the error
counts, so you can see *which* labels get swapped (e.g. `LOC → PER`, or a
`Target → Attacker` role swap) rather than just how often.

**Fair P/R/F1.** We use the **reference FairEval tool's default weights**, which
are the paper's Eq. 6/7 rather than its plainer Eq. 5. A near-miss is charged
once instead of twice, *and* a boundary error earns partial true-positive credit,
because the system did find the span:

```
LE  = 0.5 FP + 0.5 FN            right span, wrong label -- no credit
LBE = 0.5 FP + 0.5 FN            both wrong -- no credit
BES = 0.5 TP + 0.5 FN            system span smaller: a recall miss
BEL = 0.5 TP + 0.5 FP            system span larger: a precision miss
BEO = 0.5 TP + 0.25 FP + 0.25 FN

tp = COR + 0.5*(BES + BEL + BEO)
fp = FP + 0.5*(LE + LBE) + 0.5*BEL + 0.25*BEO
fn = FN + 0.5*(LE + LBE) + 0.5*BES + 0.25*BEO
fair_f1 = 2 * P * R / (P + R)
```

Unlike Eq. 5 these weights move **F1**, not just P and R, because they add TP
mass. Two consequences worth knowing:

- The `BES`/`BEL`/`BEO` split now *changes the score* (`BES` costs recall only,
  `BEL` precision only), where under Eq. 5 all three weighed the same. That makes
  the surface approximation below load-bearing rather than cosmetic.
- Fair is no longer strictly harsher than relaxed on boundary errors. Relaxed
  still credits any overlap as a full true positive; fair now credits half. A
  category whose only hits are boundary-off scores ~0.5 under fair rather than 0.

With no typed near-misses fair matches strict up to the normalization `COR`
applies — strict is case-sensitive, but `COR` (like `LE`) lowercases and
collapses whitespace first, so the two can still differ on case- or
whitespace-only surface variants (`Apple` vs `apple`).

Fair is emitted as a **selectable regime**: `eval_<cat>_fair_micro_{precision,
recall,f1}` and `eval_<cat>_fair_support`, for `<cat>` in `entity`,
`event_trigger`, `event_argument`. Any returned float can drive
`metric_for_best` (e.g. `eval_entity_fair_micro_f1`). The trainer's built-in
default remains `eval_loss` and the
[threshold sweep](#driving-best-checkpoint-selection) still optimizes strict, but
the event A/B and synthetic-fine-tune configs now **select on fair F1**.

Note `metric_for_best` no longer falls back when its key is absent — it raises.
The old fallback was `eval_loss`, which swapped both the quantity and its
direction, so a run configured to maximize an F1 maximized loss instead.

**Surface-approximation caveats.** Gold spans carry no character offsets, so the
positional boundary sub-types are approximated from substring containment:
`York` ⊂ `New York` reads as `BES` even if it is a different occurrence in the
text. Counts are over the record's distinct `(label, surface)` pairs, not
mentions — a surface repeated in the text collapses to one. This is the same
deduplicated surface set the strict/relaxed regimes already score.

---

## Overall, across heads — the aggregate a BASE should be selected on

Until 2026-09-21 there was no aggregate metric, so a general-purpose base could be selected
only on ONE head or on `eval_loss` — and loss selection ships a different epoch per arm,
which voided both the absneg and roles2 verdicts. Three keys per regime
(`strict` / `relaxed`):

| key | what it is |
|---|---|
| `eval_overall_<regime>_micro_{precision,recall,f1,support}` | tp/fp/fn POOLED across the primitive heads |
| `eval_overall_<regime>_head_macro_f1` | unweighted mean of each head's own strict micro F1 |
| `eval_overall_<regime>_head_min_f1` | the WORST head's F1 |
| `eval_overall_<regime>_head_count` | how many heads were live |

**Three numbers because none is trustworthy alone.** `micro` is the honest overall, but entity
carries 78,666 support against classification's 10,291, so a head can collapse and barely move
it — absneg2's −0.1977 on classification shows up there as roughly −0.015. `head_macro`
weights every head equally, so a single collapsing head is visible. **`head_min` cannot be
improved by trading one head away**, which is the failure this programme keeps hitting:
absneg2 bought +0.0376 on `event_argument` and paid −0.1977 on classification; the gate3 warm
cells bought +0.024 on target and lost on all eight heads.

`eb17-best` is the first run to use `metric_for_best: eval_overall_strict_head_min_f1`.

**The `event` roll-up is EXCLUDED** from the pool: it is already type+trigger+argument, so
including it beside its own components would count every event key twice. Fewer than two live
heads emits nothing at all.

## Returned keys

Plus the span error diagnostic, per span category `<cat>` in `entity`,
`event_trigger`, `event_argument` (when scored):
`eval_<cat>_error_{COR,LE,BES,BEL,BEO,LBE,FP,FN}` (integer counts),
`eval_<cat>_fair_micro_{precision,recall,f1}`, `eval_<cat>_fair_support`, and
`eval_<cat>_error_report` (a multi-line table, including the label-confusion
list). The `fair` keys follow the `<category>_<regime>` scheme below; the
`error_*` keys sit outside it.

`compute_metrics` returns a flat dict. For every present `<category>` and each
`<regime>` in `strict`, `relaxed`:

```
eval_<category>_<regime>_micro_precision
eval_<category>_<regime>_micro_recall
eval_<category>_<regime>_micro_f1
eval_<category>_<regime>_macro_precision
eval_<category>_<regime>_macro_recall
eval_<category>_<regime>_macro_f1
eval_<category>_<regime>_support
eval_<category>_<regime>_classification_report   # multi-line string
```

The four OneIE-comparable keys follow the same scheme with `<regime>` fixed to
`external`, and are the only categories that do NOT appear in any aggregate:

```
eval_trigi_external_*      # Trig-I  (trigger)
eval_trigc_external_*      # Trig-C  (event_type, trigger)
eval_argi_external_*       # Arg-I   (event_type, entity)
eval_argc_external_*       # Arg-C   (event_type, role, entity)
eval_argc_external_triggerless_gold     # integer count, not an F1
eval_argc_external_triggerless_pred
```

`<category>` ∈ `entity, relation, classification, structure, event_type, event_trigger,
event_argument, event`. `<regime>` ∈ `strict, relaxed`. Two more categories carry `strict`
only: `event_cluster` and `event_cluster_argument` (next paragraph).

Example: `eval_event_strict_micro_f1`, `eval_entity_relaxed_macro_precision`,
`eval_event_argument_strict_support`.

Outside that scheme, when `event_argument` is present and at least one event was
scored (see **Per-event completeness** below):

```
eval_event_argument_per_event_mean_jaccard
eval_event_argument_per_event_exact_set_rate
eval_event_argument_per_event_support
```

These carry no `<regime>`: they are built from the strict argument set, whose
`trigger_key` is what supplies event identity.

**Event clusters (strict only; emitted whenever gold events are present).** `event_cluster`
scores EVENTS rather than mentions: each predicted event (type, its trigger mentions, its
(role, entity) arguments, read from `event_extraction`) is matched to an unmatched gold event of
the same type that shares a trigger mention, largest trigger overlap first; a matched pair is a
TP under the type, an unmatched predicted event an FP and an unmatched gold event an FN.
`event_cluster_argument` then scores arguments WITHIN matched events by (role, entity), and an
unmatched event carries every one of its arguments as FP or FN. Compared with `event_argument`
strict, which binds each argument to a trigger KEY, this is the per-event view the coreference
merge is read on: merging two mentions of one event into one instance changes `event_cluster`
and leaves `event_argument` relaxed alone ([COREFERENT_LINK_SPEC](tools/events_working_papers/COREFERENT_LINK_SPEC.md) s5).
Keys follow the scheme above (`eval_event_cluster_strict_micro_f1`, ...).

**Argument-coref fillers (recall only; not a head).** Training can add a cluster's other mentions as extra spans of the parent role (`expand_argument_coreferents`, `TrainingConfig.expand_argument_coref`). Eval reads the item with that expansion forced off (`_eval_item`), so `event_argument` strict F1 scores the annotated arguments. Bare strings and `{text, start, end}` offset dicts are unwrapped to surface text in `_gold_event_trigger_set`, `_gold_event_argument_set`, and `_gold_oneie_sets`. An emitted pronoun is a false positive on that F1. `_predict` reads `_coref_clusters` (attached by `coref.attach` from the record's `coref_clusters`) and stores `_argument_coref_opportunities` from `added_argument_mentions`: `(event_type, role, surface)` for the mentions expansion would have appended, excluding the annotated filler. The scorer counts how many of those the decode emitted under that event type and role. The surface must match exactly. The trigger is not part of the key.

```
eval_argument_coref_opportunities   # integer
eval_argument_coref_emitted         # integer
eval_argument_coref_recall          # emitted / opportunities
```

The three keys are omitted when there are no opportunities. They are absent from `primitive_heads`, so a hit cannot move `head_min`. This is a recall of extra fillers, and it is not comparable to `event_argument` strict F1. On CMNEE val, 1,493 records carry events and clusters and expansion adds 5,650 mentions across 1,174 of them. Sonnet 5.5's val event records carry no clusters; those sit on the `train_only` coref file and never enter this count.

**Argument mention clusters (exact-set strict micro-F1 and B³ F1; not a head).**
`score_predictions` also calls `score_argument_cluster_identity`. Arguments are paired
inside an event of the same type and role. Span-bearing events match on
`(event type, role, trigger spans)` in order, so two events that share a trigger
word stay apart. Events with only trigger strings match that string within the
role, in encounter order. A triggerless event's arguments are
ungraded (`eval_argument_mention_cluster_ungraded`). An argument whose span, or
whose surface when it has no span, sits in exactly one gold cluster is graded on
that cluster's mention-span set. Any other ownership is ungraded. The strict
micro-F1 counts a true positive only when the predicted set equals the gold set;
a partial overlap is a false positive and a false negative. B³ precision, recall,
and F1 give that overlap partial credit (`|intersection| / |predicted set|` and
`|intersection| / |gold set|`, averaged over every gold and predicted item,
unmatched items contributing 0). A document with no gold clusters is ignored. A
prediction with no `coref_clusters` key is skipped (clustering did not run) and
counted in `eval_argument_mention_cluster_skipped_documents`. `coref_clusters: []`
is graded as zero predicted clusters. The F1 keys are omitted when no document
was graded or no argument cluster was paired.
`eval_argument_mention_cluster_canonical_accuracy` is, among pronoun arguments,
the fraction whose cluster's longest non-pronoun mention is inside the predicted
set; it is omitted when that support is 0. In-pool B³ keys
(`eval_argument_mention_cluster_in_pool_b3_*`) are emitted only when the caller
passes `candidate_pools`. The trainer call does not pass them, so they are
absent from `eval_metrics.json`. These keys are absent from `primitive_heads`.
`eval_argument_cluster_link_*` comes from `score_argument_clusters`
(`tools/train/score_argument_coref.py`) and is not merged into the trainer dict.

```
eval_argument_mention_cluster_strict_micro_{precision,recall,f1}
eval_argument_mention_cluster_b3_{precision,recall,f1}
eval_argument_mention_cluster_{support,tp,fp,fn}
eval_argument_mention_cluster_{ungraded,graded_documents,skipped_documents}
eval_argument_mention_cluster_canonical_{accuracy,support}   # when support > 0
```

**Two reads that live beside the scorer, not in it.** The **held-out coreference pair AUC**
(`tools/events_working_papers/measure_coref_dist.py`) ranks, per natural group of a val record,
the trained TriggerLink / MentionLink score of every gold-coreferent trigger pair against the
same-type non-coreferent pairs and reports the AUC with and without the link's distance term;
it is the measure the coref link is trained toward ([COREFERENT_LINK_SPEC](tools/events_working_papers/COREFERENT_LINK_SPEC.md)
s5) and the one that qualified eb22d's distance MLP against a three-control floor
([EB22C_SCORE_LEVEL_AUTOPSY](tools/events_working_papers/EB22C_SCORE_LEVEL_AUTOPSY.md) s10). The
**threshold-robust per-source read** (`tools/train/diagnose_checkpoint.py`) scores ONE checkpoint
per val source over a threshold grid and reports each source at its own best threshold (precision
kept beside F1), so a head that is mis-thresholded is told apart from one that is unlearned; it
is a diagnostic, never a published number, because picking the best over a grid per source is
fitting the read to the split.

**Per-head thresholds.** `pick_per_head_thresholds` reads the end-of-run sweep and takes one threshold per decode head in `HEAD_CATEGORIES`: `entity`, `relation`, `classification`, `structure`, and `event`. `event` covers `event_type` and `event_trigger`. A head moves off the global pick only when some grid value scores that head's support-weighted strict micro-F1 strictly higher. A tie keeps the global pick, and a head with no support is left out. Classification is argmax over the menu, so it is flat across the grid and stays on the global pick.

`event_argument` is its own pick. `sweep_event_argument_threshold` holds triggers at `per_head["event"]` and moves `per_head["event_argument"]` only when another grid point scores `eval_event_argument_strict_micro_f1` strictly higher. A tie keeps the trigger threshold. The two stages used to share one value, and a high trigger gate dragged argument recall with it.

`compute_metrics_per_head` decodes once per distinct threshold, splices each record head by head, and scores the spliced predictions once, so `eval_overall_*` pools the per-head operating points. When `event_argument` differs from `event`, the event block cannot be spliced out of two top-level `event_extraction` dicts; the engine decodes once with both thresholds applied inside it. The returned dict is the usual key scheme plus `per_head_thresholds`.

The same calibration can sweep `boundary_head.record_field_min_pair_logit` (`sweep_min_field_pair_logit`). That value is a decode logit gate. It moves only on a strict improvement in `eval_event_argument_strict_micro_f1`, and the chosen value is stored as `chosen_min_field_pair_logit`. It is written onto `best/config.json` `boundary_head` when it differs from the checkpoint's current setting.

Gold-menu and model-schema calibrations are separate, and each published number
uses the picks from the menu it was scored under. In `test_metrics.json` the
gold-menu per-head pass sits beside the published keys under `per_head`
(`{"thresholds", "metrics"}`; per-language slices are added when
`eval.by_language` is on). The model-schema pass is the nested `model_schema`
object, with its own `per_head_thresholds`. `eval_provenance.per_head_thresholds`
is the gold-menu pick list; `eval_provenance.model_schema` is a flag that the
nested object was written, and `calibration_menu` names which menu the sweep
was run under. `best/threshold_sweep.json` carries `per_head_thresholds` and
`per_head_report` (per head: threshold, F1 at its own pick, F1 at the reference
pick, `flat`). The argument row's reference is `f1_at_event`. `best/config.json`
`inference_defaults` records the swept global threshold, the picks, and
`calibration_menu`.

---

## Class weighting: micro and macro are two points on a spectrum

Micro and macro are not a binary choice. Micro pools instances and lets frequent
classes dominate; macro weights every class equally however rare. Three
intermediate schemes are reported alongside them, following Harbecke et al.
(2022) — reporting the spectrum shows whether a model is good everywhere or only
where the data mass is, which no single averaged number can.

Each class *i* with gold support *nᵢ* > 0 gets a weight, the weights are
normalised to sum to 1, and the reported figure is Σᵢ wᵢsᵢ over the per-class
scores *sᵢ*:

| scheme | weight before normalisation | what it emphasises |
|---|---|---|
| `micro` | — (pooled TP/FP/FN, not a weighted mean) | instances; frequent classes dominate |
| `weighted` | `nᵢ` | instances, per class; tracks micro closely |
| `dodrans` | `nᵢ^(3/4)` | between the two — Latin *dodrans*, "three quarters" |
| `entropy` | `−nᵢ · log₂(nᵢ / Σⱼnⱼ)` | classes that are hard to predict from frequency alone |
| `macro` | `1` | class membership; every class counts the same |

Emitted as `eval_<category>_<regime>_{weighted,dodrans,entropy}_{precision,recall,f1}`
for every category, in both the strict and relaxed regimes, and shown as extra
rows in the classification report.

**Two properties worth knowing before reading these numbers.**

`entropy` is **not monotonic in class size**, unlike every other scheme here.
The weight `−n·log₂(n/N)` peaks at `n/N = 1/e ≈ 0.368` and falls away on both
sides, so a class holding 90% of instances receives *less* weight than one
holding 10%. A consequence is that entropy is not bracketed by weighted and
macro: on two classes with supports 90/10 and per-class F1 of 1.0/0.0, the
scores are micro 0.947, weighted 0.900, dodrans 0.839, **entropy 0.292**, macro
0.500 — entropy sits below macro, not between it and weighted.

Weights are computed over classes with **positive gold support** only. A label
that appears purely as false positives has *nᵢ* = 0, so it carries no weight in
these three schemes, while still being charged in full against micro and counted
as a zero-scoring class by macro. Where a single class holds every instance, the
entropy weight is identically zero and the scheme is **omitted rather than
reported as zero or NaN**.

---

## Per-event completeness: a second axis, and why it is not IoU

The schemes above vary how much each **label** counts. This section varies what
**unit** is scored. The two are orthogonal: weighted/dodrans/entropy answer
"how should a rare role count against a common one?", while the keys here answer
"how completely is a typical *event* recovered?". Neither substitutes for the
other.

### Why a corpus-level IoU would add nothing

The natural request is "score events by intersection-over-union of predicted
against gold arguments". For a fixed TP/FP/FN, Jaccard and Dice are **monotone
transforms of each other**:

```
IoU = TP / (TP + FP + FN)          F1 = 2·TP / (2·TP + FP + FN)

  =>  F1 = 2·IoU / (1 + IoU)        IoU = F1 / (2 − F1)
```

So an IoU of 0.750 *is* an F1 of 0.857 — the same fact in different units. Any
corpus-level IoU would rank every model exactly as the corpus-level F1 already
does, and would add **no information whatsoever**. This is also why strict
argument F1 can feel as though it is already doing overlap scoring: on the
overlap question, it is.

The strict matcher itself has no ratio anywhere in it — `_overlap` is a boolean
predicate, as **What the matcher is not** sets out. The relationship above is
about the *aggregate*, not the matcher.

### What genuinely differs: the aggregation unit

Everything else in this document pools TP/FP/FN across arguments corpus-wide,
so **an 8-argument mention counts eight times a 1-argument one**. Weighting
every event equally is a different question, and micro cannot answer it:

| | gold | predicted |
|---|---|---|
| event A (`Attack`) | 8 arguments | all 8 correct |
| event B (`Flood`) | 1 argument, `x` | 1 argument, `y` — wrong |

Micro pools these: TP 8, FP 1, FN 1 → **F1 0.889**. Read plainly that sounds
like near-perfect extraction. Per event it is **0.500** — one of the two events
is right. Both numbers are correct; they answer different questions, and 0.889
is the one that hides the failure. Downstream this matters concretely: the EKF
consumes records, and a record whose *toll* field is wrong is worse than absent,
however many of its sibling fields are right.

### The two keys

| key | meaning |
|---|---|
| `eval_event_argument_per_event_mean_jaccard` | mean over events of \|gold ∩ pred\| / \|gold ∪ pred\| on `(role, entity)` |
| `eval_event_argument_per_event_exact_set_rate` | fraction of events whose argument set is recovered **exactly** |
| `eval_event_argument_per_event_support` | number of events scored |

Jaccard rather than per-event F1 is a presentational choice only — by the
identity above nothing is ranked differently. The **exact-set rate** is the
harsher and more decision-relevant of the two: it is the fraction of events a
downstream consumer could use without further repair.

### How events are aligned, and why that is not arbitrary

A per-event metric needs to know which predicted event corresponds to which gold
event. Introducing a greedy alignment would add exactly the arbitrary
tie-breaking the relaxed matcher is already criticised for above — an early
prediction consuming a gold item a later one would have matched better.

No such step is needed. `(event_type, trigger_key)` is **already** the mention's
identity inside the strict key, so grouping arguments by that pair aligns
predictions to gold with no choices to make. The denominator is the **union** of
gold and predicted event keys, so a hallucinated event scores 0 rather than
being invisible — averaging over gold events alone would make inventing events
free.

The inherited consequence is that a **wrong trigger zeroes the event**: gold and
prediction land under different keys, both unmatched, both scoring 0. That is
the same behaviour strict scoring already has, for the same reason, and it is
why a large gap between these keys and relaxed argument F1 points at triggers
rather than arguments.

### Worked examples

Every row is one document; values are the ones pinned in
`tests/test_per_event_metrics.py`.

| gold | predicted | mean Jaccard | exact-set rate | micro F1 |
|---|---|---|---|---|
| 1 event, 4 args | all 4 | **1.000** | **1.000** | 1.000 |
| 1 event, 4 args | 3 of 4, nothing extra | **0.750** | **0.000** | 0.857 |
| 1 event, 4 args | same 4 args, **wrong trigger** | **0.000** | **0.000** | 0.000 |
| 1 event, 1 arg | that event **+ an invented event** | **0.500** | **0.500** | 1.000 |
| A: 8 args, B: 1 arg | A all correct, B wrong | **0.500** | **0.500** | 0.889 |

Three things to read off it:

- **Row 2 is the monotone identity in practice.** J 0.750 and F1 0.857 satisfy
  F1 = 2J/(1+J); they are one measurement, not two.
- **Row 4 shows why the union denominator matters.** Micro F1 is a perfect 1.000
  because the invented event contributes no gold to miss — under an
  average-over-gold-events rule it would also have been free. It is not.
- **Row 5 is the reason these keys exist.** 0.889 versus 0.500 on the same
  document, and the gap is entirely the aggregation unit.

### When not to use them

These keys are reported only where `event_argument` is present and at least one
event was scored. They are **not** a replacement for micro: a corpus of mostly
single-argument events makes per-event and micro nearly coincide, and the extra
keys then carry no signal. They earn their place when the argument count per
event varies widely — which is exactly when micro is most misleading.

---

## Which categories get which regimes

Not every category is scored every way, and the gaps are structural rather than
oversights.

| category | strict | relaxed | `fair` | micro + macro | weighted / dodrans / entropy |
|---|---|---|---|---|---|
| `entity` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `relation` | ✅ | ✅ | ❌ | ✅ | ✅ |
| `event_type` | ✅ | (≡ strict) | ❌ | ✅ | ✅ |
| `event_trigger` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `event_argument` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `classification`, `structure` | ✅ | ✅ | ❌ | ✅ | ✅ |
| `event_cluster`, `event_cluster_argument` | ✅ | ❌ (structural: the match IS the trigger overlap) | ❌ | ✅ | ✅ |

**The `fair` regime covers labeled spans only — entities, event triggers and
event arguments — and deliberately not relations.** FairEval's error categories
are about span boundaries (`BES`/`BEL`/`BEO`: system span smaller, larger, or
overlapping), and a relation is a typed edge between two arguments with no
boundary of its own, so there is nothing for those categories to describe. If
you want a relation's *arguments* scored for boundary error, that is the
`entity` row.

---

## The classification report

Each `eval_<category>_<regime>_classification_report` is a ready-to-print table:
one row per label (precision, recall, F1, per-label support), then `micro avg`
and `macro avg` rows. The avg rows show the category's total support. The
printed micro summary (one `P / R / F1  (strict -> relaxed)` line per category,
preceded by an `[eval]` header) is emitted on every eval pass. After the
blind-test pass, `tools/train/train.py` also prints the full per-label
classification reports followed by a second compact micro summary. With
`eval_by_language: true` in the `eval` config section this double-print runs once
per language in alphabetical order, then once over all data combined. Finally,
a `===== Blind test summary by language =====` recap prints just the compact
micro table for each language (labeled `[<lang>]`), plus a final `[all]` row
for the combined pass, so per-language results can be compared at a glance
without scrolling back through the detailed reports above.

---

## Worked example

Gold: one `Attack` event, trigger `bombed`, arguments `Attacker=rebels`,
`Target=base`, `Place=Aleppo`. Prediction: right event type, **wrong trigger
surface** `struck`, and one wrong argument entity `Place=Damascus`.

Micro `P / R / F1  (strict -> relaxed)`:

```
[eval] micro precision / recall / f1  (strict -> relaxed)
  event_type      P=1.0000->1.0000  R=1.0000->1.0000  F1=1.0000->1.0000
  event_trigger   P=0.0000->0.0000  R=0.0000->0.0000  F1=0.0000->0.0000
  event_argument  P=0.0000->0.6667  R=0.0000->0.6667  F1=0.0000->0.6667
  event           P=0.2000->0.6000  R=0.2000->0.6000  F1=0.2000->0.6000
```

Reading it:

- **event_type** is perfect — the type `Attack` was found (strict == relaxed).
- **event_trigger** strict is 0 (`struck` ≠ `bombed`); relaxed is also 0
  (`struck` and `bombed` share no content tokens or substring).
- **event_argument** strict is 0 because the wrong trigger poisons the strict
  argument key; relaxed is 2/3 (`rebels`, `base` match; `Damascus` ≠ `Aleppo`).
- **event** combines them. Strict: TP=1 (type) + 0 (trigger) + 0 (args) = 1,
  FP = 0 + 1 + 3 = 4, FN = 0 + 1 + 3 = 4, over **support 5** = 1 type + 1
  trigger + 3 args → P = R = 1/5 = 0.20. Relaxed: TP = 1 + 0 + 2 = 3 → 0.60.

The combined strict report (note the namespaced rows):

```
label                                     precision     recall         f1    support
----------------------------------------------------------------------------------
arg:Attacker                                 0.0000     0.0000     0.0000          1
arg:Place                                    0.0000     0.0000     0.0000          1
arg:Target                                   0.0000     0.0000     0.0000          1
trigger:Attack                               0.0000     0.0000     0.0000          1
type:Attack                                  1.0000     1.0000     1.0000          1
----------------------------------------------------------------------------------
micro avg                                    0.2000     0.2000     0.2000          5
macro avg                                    0.2000     0.2000     0.2000          5
```

---

## Driving best-checkpoint selection

The trainer selects the best checkpoint with `TrainingConfig.metric_for_best`
(default `eval_loss`, `greater_is_better=False`). To select on any metric above
instead, set the key and flip the direction:

```python
TrainingConfig(
    metric_for_best="eval_event_strict_micro_f1",
    greater_is_better=True,
    ...
)
```

All returned floats are eligible; `_classification_report` (a string) is not.

With `eval.metric_sweep` set, the trainer uses `make_sweeping_compute_metrics`. Each eval pass scores the threshold grid, returns the metrics at the value that optimizes `metric_for_best`, and stamps that value as `eval_chosen_threshold`. A missing `metric_key` raises. This per-epoch selection is separate from the end-of-run per-head calibration above.

---

---

## Comparing two checkpoints: five things must be held fixed

A model-vs-model table is only about the models if everything else matches. A v1-vs-v2
comparison in this repo was confounded four ways at once, and the menu is a fifth:

| held fixed? | what happens if not |
|---|---|
| **the scoring code** | v1's published relation strict F1 was **0.2071**; re-scored with current `eval_metrics.py` the SAME checkpoint on the SAME data scores **0.3232**. Its `test_metrics.json` carries 175 keys against a later scorer's 314 -- it predates the `dodrans`/`entropy`/`weighted` variants. |
| **the test data** | the label unification changed the test split too: structure gold support moved 4,245 -> 4,167, and docfee's classification MENU went from Chinese to English, so that head is scoring a different task. |
| **the menu** | a gold-menu F1 and a model-schema F1 are different measurements, and each menu keeps its own thresholds. Applying one menu's cutoffs to the other menu's score mixes the two. |
| **the threshold** | `metric_sweep: true` selects each checkpoint at its own best threshold, which is right for shipping one model and wrong for a comparison. Pass `--threshold` explicitly, and pass the same `per_head_thresholds`. |
| **the optimizer schedule** | `batch_size` is PER-GPU. The same config on 2 GPUs trains at effective batch 32 / 21,365 steps against 16 / 42,730 on one. See TRAINING.md section 9. |

**The re-scoring is the cheap half.** `tools/train/eval.py --config <cfg> --checkpoint
<ckpt> --split test --threshold 0.1` applies the config's label map, scores every
category, and takes a matched threshold; running it over each checkpoint costs ~14 min on
an A100 for a 15,456-record split. Do that before believing any delta against a number
that was published by an older tree.

**What this looked like in practice.** Comparing a new checkpoint against v1's PUBLISHED
figure suggested relations were fully recovered (+0.0003). Re-scored properly, the same
checkpoint was **-0.115** against v1 -- because v1's own number rose by 0.116 under the
current scorer. The provisional read was reported before the matched run finished, and it
was wrong. Wait for the matched table.

## Trigger -> argument link diagnostics: ownership AUC and the DET of the argument gate

These are DIAGNOSTICS of the record head, not heads and not selection metrics. They answer
two different questions about one event argument, and each needs its own measure.
`tools/train/measure_junction_det.py` computes both, per corpus, on the TRAIN and VAL splits
separately (see `JUNCTION_LAYER_SPEC.md`).

| question | what decode does (`records.decode_group`, list fields) | the right measure |
|---|---|---|
| **Ownership** -- which trigger owns this argument? | exclusive allocation: the argument goes to the instance with the highest score in its COLUMN | **per-column AUC** (gold trigger vs the K hardest false triggers on the SAME argument) and **top-1** (the gold trigger holds the column max). One gold per column and no threshold, so a DET does not apply |
| **Detection** -- does this argument survive the gate? | one global threshold on the column max of sigmoid(assign logit) | **DET curve** on the pooled column-max scores, with the operating point marked |

**Pooling is wrong for ownership and right for detection.** Per column, the role term R
(`field_proj(r_f) . cand_proj(a_j)`) is identical for every trigger, so it cancels and only
pair identity is measured. Pooling scores across columns mixes R back in: the first junction
AUC was reported POOLED as 0.609 when the per-column value was 0.631. Detection, by contrast,
IS pooled at decode -- one threshold over every column -- so the DET is pooled on purpose.

**Why a DET, not an AUC, for detection.** A DET plots the same miss / false-alarm trade-off
as an ROC, on normal-deviate (probit) axes. It holds no information the ROC lacks, but:

- it stretches the low-error tails, where the operating point sits, instead of a corner;
- curves of roughly Gaussian scores become near-straight lines, so epochs and corpora
  compare by eye;
- it shows CROSSINGS. An AUC averages over every threshold and can stay flat while the
  region that matters degrades -- a plausible shape for overfitting (confidently wrong at
  the top of the score range while the average holds).

**Two views of detection.**

| view | column max taken over | what it isolates |
|---|---|---|
| **scorer** | every instance row | the argument scorer and the junction, independent of trigger selection |
| **decode** | only the instances decode SELECTS (anchor score >= the gate) | the end-to-end gate; arguments whose owner is never selected score 0 and show as a straight diagonal: undecodable at ANY threshold |

`correct_at_op` is the end-to-end hit: the column max clears the gate AND its owner is the
gold trigger.

**The overfitting signature.** Run both splits on each epoch checkpoint. Overfitting reads as
the TRAIN curve still moving toward the origin while the VAL curve stalls or bends away in the
low-false-alarm region, and as train ownership AUC rising while val ownership AUC flattens.
The in-run junction AUC (`records.py` `_note_link_columns`) cannot show this: it is computed
on TRAINING batches, and against the model's OWN hardest false triggers, which get harder as
the model improves -- a flat in-run value can mean the junction is keeping pace.

**Read it per corpus.** Argument gold is dominated by CMNEE (88.4%), so a pooled number is a
Chinese number. CASIE is the only English corpus with both a train and a val split.

    uv run python tools/train/measure_junction_det.py --checkpoint <checkpoint-epoch-N> \
        --out /Volumes/Development/tmp/junction_det/epochN

Forwards are training-shaped (dropout off, no_grad) because only that path builds record
groups with gold, and gold injection stays at 1.0, so every number is CONDITIONAL on the gold
trigger being an instance. The tool refuses duplicate documents within a split (`casie.val`
and `scaling_joint/casie.val` are byte-identical) and any VAL document also found in training.

## TVD — comparing two corpora, not two predictions

Everything above scores a **prediction against its gold**. TVD answers a different
question that has no gold at all: **does corpus A distribute its labels the way corpus B
does?** It is used to ask whether generated text looks like real text
(`tools/data/compare_label_distributions.py`), which no F1 can answer — a generator can be
perfectly self-consistent and still put 53% of its documents in `positive` where real news
puts 49% in `neutral`.

**Definition.** For one classification task with label set `K`, let `p` and `q` be the two
corpora's label marginals. **Total variation distance** is

```
TVD(p, q) = 0.5 * sum over k in K of |p(k) - q(k)|
```

**Range 0 to 1.** `0` = identical distributions. `1` = disjoint support (no label used by
both). It reads directly as *the share of probability mass that would have to move to turn
one distribution into the other*, which is why it is quotable without a scale note.

**Why TVD and not KL or JS.** KL is unbounded and undefined when one side puts zero on a
label the other uses — routine here, since a 500-document sample will miss rare labels a
20,000-document reference has. Smoothing to avoid that inserts a free parameter into a
descriptive statistic. TVD is bounded, symmetric, needs no smoothing, and its units are
interpretable. JS is bounded and symmetric too but its units (bits, or a squared distance)
are not.

**Three counting rules, each of which has been got wrong at least once:**

1. **Count `true_label`, the ANSWER — never `labels`, the MENU.** A record carries both:
   the menu the annotator was offered and the answer given. Counting the menu reports the
   sampler's near-uniform draw and reads as a healthy distribution no matter what the
   annotator actually said. This was a real defect in this project, caught and retracted.
2. **Report support beside every TVD.** A TVD over 12 records and one over 500 are not the
   same measurement and must not be tabulated as if they were.
3. **A task a record does not carry contributes nothing to that task's marginal.** A task
   that was never offered is not evidence about its distribution.

**TVD is a FORM metric and needs a correctness companion.** Matching a marginal is
necessary, not sufficient: a corpus could reproduce the reference distribution exactly and
assign every individual document wrongly. Read it beside the per-task top-label breakdown
(what the mass actually sits on), and never as a quality score on its own. This is the
standing lesson from a form gate that was scored best-over-range and rewarded
indiscriminate firing.

**Worked example.** Reference `sentiment` = {neutral .49, negative .26, positive .25};
a generated arm = {positive .53, negative .31, neutral .16}.

```
0.5 * (|.49-.16| + |.26-.31| + |.25-.53|) = 0.5 * (0.33 + 0.05 + 0.28) = 0.33
```

A third of the probability mass sits on the wrong labels — and the top-label column names
which ones, which is the part that identifies the cause.

**Aggregating across tasks.** Report the per-task table, the count of tasks each arm wins,
**and** the mean TVD. The win count alone discards magnitude: 7-of-12 by 0.001 each is not
7-of-12 by 0.2. Count exact ties as ties; `min()` over equal values picks by dict order and
manufactures a margin where there is none.


## References

The metric definitions on this page are conventional; where a choice follows a
specific source, it is cited here.

**Span matching and fine-grained error analysis**

- Ortmann, K. (2022). *Fine-Grained Error Analysis and Fair Evaluation of
  Labeled Spans.* LREC 2022, 1400–1407.
  <https://aclanthology.org/2022.lrec-1.150/> — the source of the error
  categories (`COR`, `SPU`, `MIS`, `BE*`, `LE`, `LBE`) used in the span error
  analysis, and of the **`fair` scoring regime**: this implementation uses the
  reference tool's default weights, which are the paper's Eq. 6/7 rather than
  the plainer Eq. 5, so a boundary error earns partial TP credit and therefore
  moves F1 rather than only P and R.
- FairEval, the reference implementation of the above:
  <https://github.com/katrinortmann/FairEval>
- Chinchor, N. (1992). *MUC-4 Evaluation Metrics.* Proceedings of the Fourth
  Message Understanding Conference, 22–29.
  <https://aclanthology.org/M92-1002/> — the origin of strict versus partial
  matching for information extraction, which is what this page calls strict
  versus relaxed.

**Precision, recall, F-measure and averaging**

- van Rijsbergen, C. J. (1979). *Information Retrieval*, 2nd ed.
  Butterworth-Heinemann — the F-measure.
- Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to
  Information Retrieval*, Cambridge University Press, §8.3 — micro- versus
  macro-averaging, and why micro is dominated by frequent labels while macro
  weights every label equally.
- Opitz, J., & Burst, S. (2019). *Macro F1 and Macro F1.* arXiv:1911.03347.
  <https://arxiv.org/abs/1911.03347> — the two incompatible definitions of
  "macro F1" (mean of per-label F1 versus F1 of the mean P/R). This page uses
  the **mean of per-label F1**.
- Harbecke, D., Chen, Y., Hennig, L., & Alt, C. (2022). *Why only Micro-F1?
  Class Weighting of Measures for Relation Classification.* Proceedings of NLP
  Power! The First Workshop on Efficient Benchmarking in NLP, 32–41.
  <https://aclanthology.org/2022.nlppower-1.4/> — argues that reporting a single
  averaged measure hides where a model is strong and weak, and places micro and
  macro at the two ends of a class-weighting spectrum with intermediate schemes
  between them. Relevant here because this page reports micro **and** macro for
  every category rather than choosing one, and because the per-label breakdown
  is what makes the weighting choice inspectable.
- Sokolova, M., & Lapalme, G. (2009). *A systematic analysis of performance
  measures for classification tasks.* Information Processing & Management,
  45(4), 427–437. <https://doi.org/10.1016/j.ipm.2009.03.002>


## Notes and edge cases

- **Closed-set against the offered menu.** The default menu is rebuilt from
  each gold record, and the model is scored on the surfaces of the labels that
  menu names. Role-less event types are kept, so a trigger-only corpus is
  scored. `derive_schema`, which builds the shipped `default_schema`, still
  drops a type that has no roles. A triggerless event does not enter
  `event_type` or strict `event_argument`.
- **Strict is case-sensitive**, surfaces trimmed of surrounding whitespace only.
  **Relaxed normalizes** (lowercase + whitespace-collapse) before comparing.
- **Prediction format drift is handled.** Surfaces may arrive as plain strings
  or as `{"text": ...}` dicts (under `include_spans`/`include_confidence`);
  relations as tuples or dicts; classifications as a string, a list, or
  `{"label": ...}`. All shapes are parsed.
- **Empty categories are omitted** — if neither gold nor pred has any item for a
  category in the whole eval set, none of its keys appear.
- **Order-independence.** Set/aggregate metrics like F1 don't depend on record
  order, so eval/test metrics are deterministic across epochs.
