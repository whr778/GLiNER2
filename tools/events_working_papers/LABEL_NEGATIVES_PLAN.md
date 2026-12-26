# Label negatives: implementation plan

**Status 2026-12-26:** historical record of the work named in this file. Current event-line state is in `WHITE_PAPER_EVENTS.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, and `EXPERIMENT_CATALOG.md`. Claims in this file that name a live base or a next run are frozen at the date of the work.

**Status: BUILT, RUN, MEASURED — and the 2026-09-18 verdict is CONFOUNDED AND REOPENED.**

**Status update 2026-10-24:** the reopened question was answered: `absneg2` (3rd attempt, the first legal comparison, 2026-09-21) gives event_argument strict **+0.0376** at classification **-0.1977**, unshippable; `absneg4-roles` (pool scoped to event roles, 2026-09-22) is NEGATIVE and worse than the null. What shipped instead is the menu DOSE: the dose A/B (dose 20 vs 1, 2026-10-07, [[MENU_SPEC]] s8) is POSITIVE with no gold-menu cost, eb21 and the eb22 series train at dose 20 per dimension with `negative_pools: auto`, and the role-list leak in those negatives (menu poison, s5g here) is fixed by `negative_gold_full_roles` (rolesym A/B POSITIVE 2026-10-18).

> ## *** THE FEATURE NEVER APPLIED IN ANY SLIDING-WINDOW RUN (found 2026-09-19) ***
>
> `negatives=` was passed at exactly ONE of the two dataset branches in
> `ExtractorTrainer._prepare_data`. The SLIDING-WINDOW branch never received it, from this
> feature's own commit (`f89ebfd`, "absent label queries reach the model -- 0 -> 271 on real
> data") until `78dd190`. **Every config combining `negative_pools` with
> `sliding_window: true` trained with no injected negatives at all.**
>
> Proven through the trainer's own `_prepare_data` on the real config values:
> `sliding_window=False -> dataset.negatives PRESENT`, `sliding_window=True -> NONE`.
>
> **WHAT IT INVALIDATES.** `eb16-eventrecords-tr.yaml` and `eb16-eventrecords-neg.yaml` BOTH
> set `sliding_window: true`, so the neg config's negatives block did nothing and the two
> checkpoints differ only by output_dir and training nondeterminism. **The §5f verdict
> measures two nominal duplicates, not negatives.** That retrodicts the one thing it could
> never explain -- a -0.1492 classification collapse from an intervention that never touches
> classification. Treat those deltas as an unexplained run-to-run difference, and do NOT
> quote the classification floor from them.
>
> **WHY IT HID.** `label negatives ON: {...}` is logged by the LOADER when the pools file is
> read, and is true whether or not the dataset ever receives the injector -- it was the line
> everyone checked. The injector's own `composition_line()` WOULD have shown `0/0 records`,
> but it logs at EPOCH END and no A/B in this series reached one.
>
> **FIXED AND GATED.** Both branches now pass the injector, and a config declaring negatives
> whose training dataset carries none REFUSES TO START. Confirmed live: absent queries per
> forward **0.38 -> 4.11**. A clean A/B (`absneg`) is running as of 2026-09-20.
>
> **AND A STATIC POOL FILE WAS A SECOND SILENT GAP.** `negative_pools.json` is keyed by corpus
> name and omits anything added since it was generated, so a corpus absent from it is skipped
> as `no_candidate` and receives nothing -- measured at 300/300 records for
> `cmnee_roles_ner`. `negative_pools: auto` now derives the pools from the config's own
> corpora and refuses to start if any corpus lacks one.

The feature exists, two A/B arms trained, and the (now confounded) verdict is in §5f.

> ## *** THE CLEAN VERDICT AT LAST (`absneg2`, 2026-09-21) ***
>
> Third attempt, and the first whose comparison is legal on every axis. `compare_runs.py`:
> **"operating point identical (threshold=0.3, full_menu=False, 20602 records)"**.
>
> | metric (strict micro F1) | control | treatment | delta |
> |---|---:|---:|---:|
> | **event_argument** | 0.1840 | 0.2215 | **+0.0376 UP** |
> | event_argument (fair) | 0.2482 | 0.2958 | +0.0476 UP |
> | **classification** | 0.8538 | 0.6561 | **-0.1977 DOWN** |
> | event_type | 0.7390 | 0.6704 | -0.0686 DOWN |
> | event_trigger | 0.5213 | 0.4978 | -0.0234 DOWN |
> | event | 0.4394 | 0.4192 | -0.0202 DOWN |
> | entity | 0.5176 | 0.5057 | -0.0119 (inside floor) |
> | relation | 0.1201 | 0.1272 | +0.0070 (inside floor) |
> | structure | 0.2312 | 0.2153 | -0.0159 (inside floor) |
>
> **3 up, 8 down outside the +/-0.02 floor.**
>
> **THE MECHANISM HITS ITS TARGET AND BREAKS AN UNTARGETED HEAD.** `event_argument` +0.0376
> strict is the intervention doing exactly what it was designed to do, far outside the
> 0.0009-0.0020 seed floor. `classification` -0.1977 is a head a listwise DENOMINATOR has no
> route to.
>
> **WHY THIS COMPARISON IS TRUSTWORTHY, where two earlier ones were not:**
> - identical corpora, val and test (16 corpora both arms, 20,602 records, verified by
>   reading the configs -- a first attempt at that check falsely passed because both halves
>   errored to empty output);
> - both arms selected on `eval_entity_strict_micro_f1`, a TASK metric identical across arms
>   and deliberately NOT the treatment's target, at threshold 0.3 because at 0.5 the event
>   heads decode almost nothing;
> - **both arms shipped their FINAL (epoch-5) checkpoint** -- control improved 0.5212 ->
>   0.5965, treatment 0.5299 -> 0.5882, both still climbing -- so no selection confound;
> - treatment proven applied from inside the run: gate non-zero on ~88% of steps against
>   EXACTLY zero on the control, and injection identical (105,371 labels into 104,574 of
>   175,324 records on both).
>
> **IT REPRODUCES THE SHAPE OF THE 2026-09-18 CLAIM, WHICH WAS ITSELF VOID.** That run
> reported event_argument +0.0322 and classification -0.1492 -- from two nominal duplicates,
> so its agreement with this is coincidence. The PHENOMENON survives independent, clean
> measurement; the earlier numbers still do not.
>
> **AGAINST THE MEASURED FLOORS** -- which were NOT taken from the confounded pair. gate3's
> three seeds (s1/s4/s21, same config, same test set) give per-head sd, and the clean
> re-baseline's seed42/43 pair corroborates classification:
>
> | head | delta | floor sd | sigma |
> |---|---:|---:|---:|
> | event_argument | +0.0376 | 0.0009 | **~42** |
> | classification | -0.1977 | 0.0178 | **~11** |
> | structure | -0.0159 | 0.0025 | ~6 |
> | event_type | -0.0686 | 0.0395 | ~1.7 (marginal) |
> | relation | +0.0070 | 0.0110 | 0.6 (inside) |
> | entity | -0.0119 | 0.0139 | 0.9 (inside) |
>
> **CAVEAT ON TRANSFER, not on trust:** those sds come from the gate3 warm-cell config on an
> 18,786-record test set, while this ran a different config on 20,602 records. They are the
> programme's standing floors and the earlier verdict used them the same way, but a seed
> replicate OF THIS PAIR would make the sigmas exact rather than transferred.
>
> Single seed per arm, so `event_trigger` -0.0234 (no published sd for that head) is the one
> row genuinely wanting a replicate.
>
> **NOT SHIPPABLE AS-IS, and the question is now sharp:** can the argument gain be kept
> without the classification collapse? Candidates: exclude classification-bearing corpora
> from injection, or weight the absent-negative term per task.

> ## *** THE CLEAN RE-RUN (`absneg`, 2026-09-20) IS ALSO CONFOUNDED -- BY CHECKPOINT SELECTION ***
>
> First A/B in which the injector genuinely reached the dataset (treatment 4.14 absent
> queries/step, control exactly 0). Both arms commit `b880f06`, both calibrated to threshold
> 0.3 on their own val sets. The raw comparison is spectacular and must NOT be quoted:
>
> | metric (strict micro F1) | control | treatment | delta |
> |---|---:|---:|---:|
> | event_argument | 0.0222 | 0.1880 | +0.1657 |
> | event_trigger | 0.2326 | 0.4411 | +0.2084 |
> | event_type | 0.4839 | 0.6257 | +0.1418 |
> | relation | 0.0056 | 0.0788 | +0.0732 |
> | classification | 0.4583 | 0.5019 | +0.0436 |
> | entity | 0.4743 | 0.5040 | +0.0297 |
>
> **19 up, 0 down -- and that uniformity is the tell.** The treatment changes a listwise
> DENOMINATOR; it has no path to lifting `classification` by +0.0436 or `relation` by
> +0.0732. A model trained twice as long lifts everything, which is what happened:
>
> | arm | val-loss improvements | last improvement | SHIPPED |
> |---|---|---|---|
> | control | 2 (1.4965, 1.3127) | after epoch 2 | **epoch 2 of 5** |
> | treatment | 3 (1.6154, 1.5970, 1.5436) | after epoch 4 | **epoch 4 of 5** |
>
> **ROOT CAUSE: `metric_for_best: eval_loss` (config line 227) with two DIFFERENT
> OBJECTIVES.** The treatment's loss carries the extra absent-negative terms -- measured
> locally at total 7.32 -> 7.94 with the flag on -- so `eval_loss` is not the same quantity
> in the two runs, and selecting on it shipped checkpoints from different epochs. This is the
> same defect as the "+0.049 win" that turned out to be checkpoint selection; it was fixed on
> that path and not on this one.
>
> **NOT RECOVERABLE POST HOC.** Only `best/` was pushed and both boxes terminated, so the
> control's epoch-4 checkpoint no longer exists to be scored.
>
> **WHAT IT DOES ESTABLISH, weakly:** on identical data with one flag different, the control's
> val loss plateaued after epoch 2 while the treatment's improved to epoch 4. That is
> CONSISTENT with absent negatives regularising, and consistent-with is not measured -- n=1
> per arm, and it could be seed variance.
>
> **TO GET AN ANSWER:** re-run with `metric_for_best` on a TASK METRIC, or score both arms at
> a fixed epoch, so selection cannot differ by construction. ~$40, and the fix is one config
> line. Living checklist — tick items as they land and
record the measurement that proved each one. Companion to [[EVENT_ARGUMENT_DIAGNOSIS]] §4h,
§4i and [[EXPERIMENT_CATALOG]] (the run rows).

---

## 0. The evidence this exists to fix

| measurement | value | source |
|---|---:|---|
| incumbent fires on a schema of **only absent** event types | **63 / 100 docs** | `record_sweep_results/absent_type_firing.txt` |
| event-records epoch 2, same test | **54 / 100 docs** | same |
| incumbent real `event_type` precision, full 8-type menu | **0.5521** | `probe_event_type_fp.py` |
| ...as the blind test reports it | **1.0000** | pinned by construction |
| event types invented, 150 docs | **142 of 317** predictions | same |
| explicit label negatives anywhere in `data/` | **0** | 14 corpora scanned |
| absent queries in a training batch | **0 of 574** | `probe_absent_queries.py` |

`event_type` F1 = `2R/(1+R)` in **12 of 12** readings on file, because precision is pinned.
Every `event_type` F1 this project has quoted is a reparameterisation of recall.

---

## 1. What ALREADY EXISTS — do not rebuild any of this

The loss side is largely done. **This is a menu problem, not a loss problem**, and new loss
code should be treated as a smell everywhere except the record path (§4, item R).

- [x] **Taxonomy derivation** — `derive_schema()` (`inference/schema.py:31`) unions every
      entity label, event type + roles, relation name and classification task from gold
      records. Already called at `train.py:1324` and persisted as `default_schema` in
      `config.json` (incumbent: 858 entities, 78 event types, 827 relations, 4 tasks).
- [x] **Negative-query selection** — `negative_query_ratio` (**0.5**) and
      `max_negative_queries_per_batch` (**64**) at `models/boundary/model.py:845-864` sample
      `absent_queries = query_mask & ~positive_queries` into the pair loss. **Live in every
      run ever trained, and it has always selected from an empty set.**
- [x] **Abstention head** — `abstention_loss` (weight **0.2**), a per-query gate whose target
      is 1 for an absent query (`losses.py:601`). **Consumed at decode**
      (`engine.py:225-226`, `abstention_threshold` at 390 and 965), so training it reaches
      inference rather than being a training-only ornament.
- [x] **Count head** — `count_log_rate_loss` (weight **0.2**) supervises a count of zero.
- [x] **Span-axis hard negatives** — `hard_negatives_per_positive: 5`,
      `select_hard_negative_candidates`. These teach *"this span is not a `Person`"*. They are
      a different axis and stay as they are.
- [x] **Classification already has real negatives** — `InputExample.from_dict` carries
      `labels=cls_data["labels"]` (the full menu) with `true_label` separate. This is why its
      precision (0.5862) is real while `event_type`'s is 1.0000. **Classification is a
      VERIFY-ONLY item below, not a build item.**

**The gap is one line of intent:** `entities = output.get("entities")` and one `Event` per
gold event (`training/data.py:1143-1195`). The menu is the answer key.

### The representation of an absent query, per dimension — established by review

- **Entities: SOLVED, already supported end to end.** An absent entity query is
  `{"label": []}` — the label mapped to an EMPTY LIST. `GuideScores.inject` emits exactly
  that (`guide_scores.py:107`), so the collator, target builder and losses already accept it.
  This is also why "zero empty entity labels in `data/`" was the right thing to measure.
- **Events: NOT SUPPORTED — this is real implementation, not injection.** The training path
  skips any event whose triggers are empty
  (`processor.py:1183`, `if ... not triggers: continue`), so an `Event(type=X, triggers=[],
  arguments=[])` produces **no query at all** — measured, the query count does not move. But
  `_process_events` already accepts a second shape: the **inference schema**
  `dict[event_type, list[role]]`, which appends `labels.append([0, []])` — a menu entry with
  empty gold, i.e. precisely an absent query. The work is to let a training record carry
  menu-only event types alongside its gold list.
- **Relations / structures: to be established** the same way (Phase 3).
- **Classification: already has it** via `labels` + `true_label`.

### Two augmentations that are NOT negatives — do not confuse them

`SamplingConfig` (`processor.py:271`) is live in training (`sampling = self.sampling_config
if self.is_training else None`, line 909; `collate_fn_train` sets `is_training = True` at
line 418). It contains:

- `synthetic_entity_label_prob: 0.2` — **RENAMES** real labels to `entity 1`, `entity 2`, ...
  (`processor.py:1049-1057`). Label ANONYMISATION, forcing reliance on descriptions. It adds
  nothing absent.
- `remove_entities_prob` / `remove_entity_prob` / `remove_events_prob` / `remove_relations_prob`
  — **REMOVE positives**, shrinking the menu. The opposite direction.
- `max_num_labels: 1000` — an existing per-schema budget knob worth reusing for the token
  budget below rather than inventing another.

Neither adds a label the model must reject. **CORRECTED 2026-09-22:** the "0" here was a
HARDCODED PRINT in `probe_absent_queries.py`, not a measurement -- the probe counted queries
and then asserted zero from the reasoning that every query comes from the document's own gold.
That reasoning is true and the conclusion is false: a gold surface that fails to align leaves
its query standing with no mention, which is an absent query the corpus manufactured by
accident. Measured properly: **0.19% (2 of 1,079)**, all in chfinann. The plan's substance is
unaffected -- 0.19% is still nothing to train on, and none of it was injected -- but the
number was never zero. Original line: **0 absent queries of
574** in a real training batch.

---

## 2. Design decisions, made

- **Inject in `ExtractorDataset.__getitem__`, beside GIST — REVISED after code review.** The
  plan first said "the collator". The codebase already has this exact hook: `__getitem__`
  calls `self.guide_scores.inject(text, schema, n)` to add **absent entity queries**
  (`trainer.py:582`). Mirroring it costs three lines and inherits a proven path;
  a parallel collator mechanism would be the duplication this review exists to avoid.
  `__getitem__` runs per item per epoch in the worker, so seed as
  `f(seed, epoch, record_index)` — the trainer sets the epoch on the dataset, as
  `DistributedSampler.set_epoch` does.
- **Data is NEVER rewritten.** Runtime injection only. No stamping — the 108x blow-up from
  `stamp_field_cardinality` is on file. The only data-side artifact is a derived, cached
  per-corpus pool.
- **Phase 1 random, phase 2 hard.** Confusable negatives are more valuable and much easier to
  get wrong; earn them after random ones prove the plumbing.
- **Eval gets a NEW MODE with NEW METRIC KEYS** (`*_fullmenu_*`), never a silent change to
  `_schema_from_gold`. Every historical number is gold-menu; the menu is part of the metric's
  identity, which extends this project's rule that a metric is quoted with its type.
- **Token budget is a first-class config parameter.** Every injected label is schema-marker
  tokens: it costs throughput and eats the 8192 input budget. `k_negatives` is capped per
  dimension, not "add the taxonomy".

---

## 3. THE TRAPS — design for these or the run is worse than useless

1. **FALSE NEGATIVES FROM INCOMPLETE ANNOTATION. This is the one that can silently sink it.**
   The corpora annotate different things: cmnee has **zero** entity gold, biored **zero**
   events. Sampling `Organization` as a negative into a cmnee document teaches the model that
   a real organisation is not one, at loss weight, thousands of times. Two rules make phase 1
   safe:
   - **within-corpus**: sample only from labels that corpus itself annotates;
   - **within-dimension**: inject entity negatives only into records that carry entity gold,
     event negatives only into records with event gold, and so on.
   `tools/data/repair_contradicted_negatives.py` existing at all is evidence this class of
   contradiction has bitten this project before.
2. **DERIVE THE POOL AFTER LABEL UNIFICATION.** If the pool holds a pre-map alias (`LOC`) of a
   present canonical label (`Location`), the injected negative directly contradicts gold.
   Derive from the same post-transform records `derive_schema` sees at `train.py:1324`, and
   assert `negative ∉ gold labels` for that record at injection time.
3. **DERIVE FROM RECORDS, NOT FROM `default_schema`.** `_OPEN_VOCAB_LIMIT = 1000` drops a
   dimension past the cap — epoch-2's config carries `open_vocab: ["entities"]` with no entity
   list at all. The persisted copy is for inference and the viewer; the training pool must
   come from the corpus.
4. **PROVENANCE FOR MIXED CORPORA.** `mix_natural`, `warmstart_mix` and the replay files merge
   sources. Rule 1 needs to know which corpus a record came from — the loader knows the source
   file at load time; if a record cannot be attributed, fall back to a co-occurrence pool
   (labels seen alongside this record's labels) rather than the global taxonomy.
5. **OVERCORRECTION IS THE FAILURE MODE ON THE OTHER SIDE.** An abstention gate trained too
   hard collapses recall. Every gate below pairs the rejection metric with a recall guard.

---

## 4. Checklist

### Phase 0 — instrument first
- [x] `tools/train/probe_absent_queries.py` — counts absent queries in a real training batch.
      Reads **0 of 574** today. This is the before/after gate for the whole feature.
- [x] `tools/train/probe_event_type_fp.py` — real precision against a full menu (0.5521).
- [x] Absent-type firing probe — 63% / 54%. Promote to a committed tool alongside the above.
- [ ] Decide and document the acceptance targets (§5).

### Phase 1 — the pool ✅ DONE
- [x] `tools/data/build_negative_pools.py`: per-corpus, post-label-map pools for entities,
      events (types **and** roles), relations, structures →
      `tools/train/config/labels/negative_pools.json`.
- [x] Records **which dimensions each corpus annotates**, with per-dimension record counts so
      a thin dimension is visible rather than flipped by one stray record.
- [x] Reuses the training pipeline's own transforms (`load_labels_cfg`, `_category_fns`,
      `transform_record`) rather than re-implementing unification.
- [x] `tests/data/test_negative_pools.py` — 5 passing: empty entity pool for an events-only
      corpus, empty event pool for an entities-only corpus, post-label-map canonicalisation
      (`LOC` never survives alongside `Location`), record counts, sampling limit.

**The output validates the design empirically.** Scanned over `eb16-eventrecords-tr`:

| corpus | entity labels | event types | relations | annotates |
|---|---:|---:|---:|---|
| cmnee | **0** | 8 | 0 | events only |
| maven | **0** | 168 | 0 | events only |
| duee | **0** | 38 | 0 | events only |
| biored | 6 | **0** | 8 | entities, relations |
| docee | 61 | **0** | 0 | entities only |
| sentence_rex | 0 | 0 | 450 | relations only |
| paraloq_json | 1,349 | 0 | 0 | entities only |

A global taxonomy would have offered entity negatives to cmnee — which annotates no entities
at all — and event negatives to biored. **That is the contradiction §3.1 predicted, and the
per-corpus pool is what prevents it.** Note `docee` carries 61 entity labels and zero events
despite being an event corpus: its events were converted to entities + classifications
(EVENT_ARGUMENT_DIAGNOSIS §6).

### Phase 2 — the injector ✅ DONE for entities and events
- [x] Config knobs on `TrainerConfig`, beside GIST: `negative_pools`,
      `negative_labels_per_dim`, `negative_label_seed`. **Empty = OFF**, so every existing
      config reproduces bit-for-bit.
- [x] `gliner2/training/negatives.py` — `NegativeLabels`, mirroring `GuideScores`.
- [x] Injected at `ExtractorDataset.__getitem__` beside the GIST hook.
- [x] Entities: `{"label": []}`, the representation GIST already uses.
- [x] Events: `_process_events` now reads an `absent_events` key and emits
      `labels.append([0, []])` — the same menu-entry-with-empty-gold the inference path emits.
      Needed because the training list SKIPS an event with no triggers.
- [x] Deterministic `sha256(seed, epoch, index)` — not `hash()`, which is salted per process
      and would give DDP ranks different menus. Trainer calls `set_epoch` in the epoch loop
      beside `DistributedSampler.set_epoch`, so negatives resample per epoch.
      **CORRECTION 2026-10-08: they did NOT.** `__getitem__` runs in PERSISTENT forked DataLoader
      workers, which keep the epoch they were forked with, so the parent's `set_epoch` never reached
      them. Every multi-epoch run before 0d4f248 drew the same absent labels every epoch. Fixed with a
      shared-memory epoch (multiprocessing.Value); traced 1/5/20 in real forked workers, and epoch 0 is
      byte-identical to before. See MENU_SPEC.md section 9.
- [x] Asserted at injection: no injected label appears in that record's gold, either dimension.
- [x] `composition_line()` that can fail an A/B gate; logged once on the first epoch.
- [x] **CORPUS IDENTIFICATION WITHOUT PROVENANCE.** Records carry only `{"input", "output"}`.
      Candidate corpora are those whose pool contains every gold label the record uses, and
      the usable pool is their **intersection**; a dimension is vetoed if any candidate does
      not annotate it; no candidate means no negatives. Every fallback is conservative.
- [x] 13 tests: off-by-default, empty-list representation, never-injects-gold (50 draws),
      within-dimension both ways, no-candidate, determinism, per-epoch resampling, pool
      exhaustion, composition line, and **three end-to-end** through the real collator.

**THE GATE MOVED.** 100 real documents, `{"entities": 2, "events": 1}`:

| corpus | docs | queries before | after | docs with an absent query |
|---|---:|---:|---:|---:|
| cmnee | 51 | 340 | 585 | 42 |
| casie | 1 | 11 | 23 | 1 |
| docee | 2 | 7 | 11 | 2 |
| sentence_rex | 45 | 50 | 60 | 9 |
| **ALL** | **100** | **415** | **686** | **54** |

**271 absent queries created where there were 0.** `negative_query_ratio` and
`abstention_loss` finally have a positive class.

- [x] **Relations**: `absent_relations` as a NAME LIST. The inference shape
      `{name: {"head": "", "tail": ""}}` is unusable — the training loop checks
      `all(f in occ for f in field_names)` and appends `occ[f]`, so head/tail
      present-but-empty becomes a GOLD pair of empty surfaces rather than an absence.
      Verified: +2 absent relations = +4 queries.
- [x] **Structures**: `absent_structures` as `{name: [field, ...]}`, **and the injector emits
      `record_metadata` for them**. Without it `compile_record_specs` builds no spec, the
      record head never sees the negative, and it is a schema entry nobody decodes — measured,
      the query count did not move until the metadata was added.
- [x] Token budget: `max_per_record`, a single number across dimensions. Every injected label
      is schema-marker tokens, so it costs throughput and eats the input budget.

**Regression caught and fixed while doing this:** `build_negative_pools.py` originally did
`sys.path.insert(0, "tools/")` + `from train.train import ...`, which made the bare name
`train` resolve to the PACKAGE `tools/train/` and broke two sibling test modules that do
`from train import ...`. Only visible in a full-suite run. It loads `train.py` by file path
under a unique module name now.

### Phase 3 — per-head verification (mostly verify, not build)
- [x] **Absent queries reach the loss.** Measured through the real collator with targets
      built, 60 documents: control **0 of 559 (0.0%)**, negatives on **306 of 865 (35.4%)**.
      That is simultaneously the abstention gate's positive class (`target = 1` for an absent
      query) and `negative_query_ratio`'s selection pool. Both had been live and starved.
- [x] Selected-negative count logged in-band, once:
      `negative queries: 2 absent available, 1 selected into the pair loss`. An arm printing
      `available=0` has not applied the treatment, whatever its config says. This block ran in
      every model ever trained and always saw 0.
- [x] **Relations**: `_relation_loss` handles a zero-gold spec — a real training step with two
      absent relations is finite and puts gradient on the head.
- [x] **Structures**: an absent structure needs `record_metadata` or nothing decodes it;
      the injector emits it (Phase 2).
- [x] **Classification**: VERIFY ONLY, and verified — the injector leaves `classifications`
      byte-identical and adds no `absent_classifications`, while still injecting other
      dimensions. It already has a real menu, which is why its precision is real.
- [x] Real training steps with absent entity, relation and event queries: all finite, all with
      gradient, and the loss **changes** when negatives are added rather than ignoring them.
- [ ] Confirm the decode path rejects. `abstention_threshold` is READ at decode
      (`engine.py:225`, `390`, `965`), so the wiring is confirmed; the behavioural
      confirmation is the A/B acceptance metric (absent-type firing, 63% → lower).
- [ ] **R. RECORD PATH under `event_records: true`** — an absent event type as a record spec
      with zero gold instances. Not yet exercised; the event-records base is the run that
      would hit it.

### Phase 4 — eval and inference
- [x] `_widen_with_absent` + a `full_menu` parameter on `compute_metrics`, and
      `evaluate_checkpoint` runs a SECOND pass merging `eval_fullmenu_*` keys beside the
      originals. `_schema_from_gold` is untouched, so every published number still means what
      it meant.
- [x] Menu source: the model's own `default_schema` (the taxonomy it was trained on).
- [x] `uv run python tools/train/eval.py --full-menu`.
- [x] 5 tests + end-to-end on a tiny model: entity precision **0.25 → 0.105** when the menu
      widens from 2 labels to 5, which is the whole point — an untrained head fires
      indiscriminately and the gold menu cannot show it.
- [x] Widening never invents a dimension the record did not carry (that would change WHICH
      documents are scored for a head, not just the menu).
- [ ] One-time re-baseline of **both** models under the new mode (needs a GPU).
- [ ] Fixed-seed negative menu for the per-epoch eval, so rejection has a training **curve**.
- [x] `model_card.py` states the menu next to the metric table, so a published card cannot be
      read as if its `event_type` precision were a measurement.

### Phase 5 — the run: RAN 2026-09-16, and the answer is NOT YET

**The mechanism is confirmed. The A/B is underpowered and the treatment overcorrected.**

GATE 2 PASSED and discriminates cleanly — cumulative over 601 training batches:

| | absent available | selected into the pair loss |
|---|---:|---:|
| control | 2,683 | 2,649 |
| treatment | **23,421** | **13,341** |

8.7x more absent queries. The treatment applied. (The control is not zero because some absence
arises naturally when a gold surface fails to align — the gate still separates the arms
unambiguously.)

**GATE 1 CANNOT WORK AS BUILT.** With `num_workers: 2`, `__getitem__` runs in FORKED WORKER
PROCESSES, so the injector's counters increment in the worker's copy and the parent's
`composition_line()` always reads `0/0`. Gate 2 lives in the training process, which is why it
works. Either aggregate across workers or drop the line; do not "fix" it by moving it again.

**THE RESULT: the treatment stopped emitting.** Acceptance metric (absent-type firing, casie,
full menu):

| | precision | recall | predictions |
|---|---:|---:|---:|
| control | 0.3333 | 0.2857 | 6 |
| treatment | **0.0000** | **0.0000** | **0** |

Zero predictions is the failure mode this plan pre-registered: *"an overcorrecting abstention
gate is the failure mode on the other side, and a gate that admits nothing has a perfect FP
rate."* The blind test agrees — `event_type` recall 0.1405 → 0.0595, entity F1 0.0205 → 0.0119.

**THE 0.0000s WERE CHALLENGED AS A MULTIPLICATION ERROR. THEY ARE NOT — CHECKED.** Exactly
zero on several heads in BOTH arms is the right thing to be suspicious of, so each was run
down rather than argued away:

| zero head | cause | evidence |
|---|---|---|
| `event_argument` strict | **entailed, not computed** | strict requires the trigger link and `event_trigger` is exactly 0, so strict must be exactly 0. Relaxed is **non-zero (0.0113)** — the head does emit arguments |
| `event_trigger` | genuinely untrained | the INCUMBENT scores **0.0663** on casie through the same eval path, so the path produces non-zero triggers |
| `relation` | genuinely untrained | the INCUMBENT scores **0.0068** on biored — this head is near-zero even fully trained |
| supports | not vacuous | relation 815, trigger 856, argument 2,413 |

`event_type` is non-zero in both arms (0.2464 / 0.1122), which rules out a global scaling
fault: a multiplication error would not spare one head. The eval path is sound; the models are
undertrained.

**THE EVENT LOSS WAS THEN CHALLENGED DIRECTLY — CHECKED, AND IT IS NOT BROKEN.** With
`event_records: true` events are supervised through the RECORD head rather than the mention
path, which is a genuinely different loss, and "exactly zero" is the signature of a term that
never fires. So it was tested the classic way: can it overfit ONE example?

| | record targets | loss | instances | trigger |
|---|---:|---|---:|---|
| `event_records=False` | 0 | 6.702 → 0.700 | 1 | `tested` ✓ |
| `event_records=True` | **1** | 8.842 → 0.797 | 1 | `tested` ✓ |

Both paths drive the loss down and recover the trigger. Pinned by
`tests/models/boundary/test_event_loss_overfit.py`. The record loss was also confirmed not to
be silently dropped: `Dropped record auxiliary loss` appears **0 times** in either arm's log.

**A FALSE ALARM ON THE WAY, worth recording because it will recur.** A first version of that
overfit test reported `event_records=True` loss of 0.000 → 0.000 and a decode of 36 instances
covering every span. That was the HARNESS: `SamplingConfig.remove_events_prob` is **0.2** and
live during training, so on a one-example batch collated once outside the loop, a single
unlucky draw removes the only event and every step sees a zero loss. **Any test asserting on
loss magnitude with a small batch must disable schema dropout first** — this is the third time
sampling has produced a false reading here (the other two were query-count comparisons in
`test_negative_labels.py`).

**MEASURED: schema dropout acts on TYPE GROUPS, so its variance is far worse than its rate.**
`remove_events_prob` (0.2) is drawn ONCE PER `event_type` GROUP in `_process_events`, not per
instance. Train-split group counts:

| corpus | recs w/ events | inst/rec | groups/rec | P(document goes fully dark) |
|---|---:|---:|---:|---:|
| mendeley_ed | 1,420 | 1.00 | **1.00** | **20.0%** |
| duee | 11,603 | 1.16 | 1.09 | **18.6%** |
| cmnee | 9,281 | 2.09 | **1.48** | **13.4%** |
| casie | 798 | **8.41** | 1.78 | 9.6% |
| maven | 2,913 | 26.77 | **16.51** | **0.0%** |
| **ALL** | 26,015 | 4.57 | 2.97 | **14.4%** |

Expected instance loss is 20% everywhere — that is linearity. **The CONCENTRATION is what
differs.** With 1.00 groups per record, mendeley_ed's 20% arrives as exactly 20% of documents
contributing *nothing at all*; cmnee is 60% single-group, so 13.4% of its event-bearing
documents go dark per pass. casie carries 8.41 instances across only 1.78 groups, so one draw
can remove eleven events at once. maven, at 16.51 groups, never goes dark and loses smoothly.

**It is still defensible at full scale**, which is why the default stays on: the blackout is
per PASS, not permanent, so over 5 epochs a cmnee document is dark every time with probability
0.134^5 ≈ 0.004%. It is short runs where it bites, and A/B v2 sets `schema_dropout: false` on
both arms so the variable is removed from the comparison rather than interacting with it.

**AND A REAL CONTRIBUTING FACTOR TO THE A/B's DEGENERACY.** That same dropout is live in real
training: `remove_events_prob` 0.2, `remove_relations_prob` 0.2, `remove_json_structure_prob`
0.2, `remove_classification_label_prob` 0.5. Over 172 optimizer steps on ~1,400 records, one
fifth of events and relations are withheld from any given pass — the heads that read exactly
0.0000 are precisely the ones being dropped. It is sensible regularisation at 174k records and
5 epochs; it is a meaningful fraction of the total signal at this scale. **A future small A/B
should lower or disable it, and say which.**

**A LATENT HAZARD FOUND WHILE LOOKING.** `_record_loss` and `_relation_loss` are wrapped in
`try/except (RuntimeError, IndexError, ValueError)` that logs a warning and sets the term to
`None` (model.py:2058-2073). A loss that silently stops contributing is exactly the failure
this investigation was looking for; it is not firing today, but it should be counted and
surfaced rather than warned about once.

**AND THE A/B IS UNDERPOWERED, SO THIS IS NOT A VERDICT ON THE MECHANISM.** Both arms are
barely trained: 2 epochs over ~1,400 records leaves relation, trigger and argument F1 at
exactly 0.0000 in BOTH arms, and entity F1 at 0.02. Comparing 0.0205 against 0.0119 on models
that extract almost nothing measures which one is closer to silent, not which one discriminates
better. A treatment that suppresses an already-near-silent model is the expected result at this
scale.

**THROUGHPUT, measured, and it is the number that prices the real run:** 12.3 → 8.4 samples/s,
**32% slower**. The 16h02m event-base rebuild becomes **~23.5h** (~$47 on an A100) at
`{entities: 2, events: 1, relations: 1}`.

- [x] A/B: control vs negatives-on, one recipe-level variable, same data, same seed.
- [x] Gates read BEFORE any metric — and gate 1's defect is recorded above rather than papered over.
- [ ] **DO NOT launch the A100 on this evidence.** Three cheaper things first:
      1. **Is it calibration, not training?** The treatment now has a TRAINED abstention gate and
         `abstention_threshold` ships at **0.5**. A gate that learned to fire may simply need a
         different operating point — sweep it on the existing treatment checkpoint before
         retraining anything. Cheap, and it is the same lesson as the stage-0 gate that needed
         0.998.
      2. **Lower the dose.** `{entities: 1}` alone, and/or `abstention_loss_weight` below 0.2.
      3. **Re-run the A/B with enough training that both arms are non-degenerate** — more epochs
         or a larger slice — so the comparison measures discrimination rather than silence.

### Phase 6 — documentation
- [x] `METRICS.md` — "The MENU is part of a metric's identity", extending the existing rule
      that a metric is quoted with its type.
- [x] **Events tutorial** — `docs/events_tutorial.md`, written around the measured traps
      rather than the API. Linked from the README.
- [x] `model_card.py` states the menu beside the metric table.
- [x] `EVENT_ARGUMENT_DIAGNOSIS.md` opens by pointing at this plan and says its numbers are
      expected to be superseded.
- [x] `RESEARCH_PROGRAM.md`, `EVENT_LINE.md`, `TODO.md` — the A/B result is §5f.
- [ ] Supersede §4h/§4i with the measured outcome — after the A/B result.
- [ ] Model cards for anything published.

---

## 5. Gates and acceptance

**Gates, read before any metric** (a gate that cannot fail is not a gate — this project has
inverted a verdict for exactly that):
1. `probe_absent_queries.py` prints **0%** for control and the configured rate for treatment.
2. The in-band log shows `negative_query_ratio` selecting **> 0** queries in treatment.
3. The `[composition]` negatives line differs between arms.

**Acceptance:**
- Primary: absent-type firing **63% → materially lower** (target to be fixed in Phase 0).
- Primary: full-menu `event_type` precision **0.5521 → materially higher**.
- **Guard (the overcorrection side):** gold-menu recall must not collapse. `event_argument`
  relaxed recall and `entity` strict F1 are the tripwires.
- Neutral-or-better on the eight strict heads.

---

## 5b. A NEGATIVES-BASED OBJECTIVE MAY SIMPLY BE SLOW — read the A/B with this first

Raised from experience with `GISTEmbedLoss` in sentence-transformers, where a guide-filtered
contrastive objective is known to sit flat for a long warmup before it starts moving. The
analogy is LOOSE — that is contrastive over in-batch negatives, ours is a per-query BCE gate —
but the practical lesson transfers, and this codebase already agrees with it:

```python
consistency_scale = 1.0 if warmup <= 0 else min(self.global_step / warmup, 1.0)
boundary_head.set_consistency_scale(consistency_scale)
```

`consistency_warmup_steps` is **2000**, alongside `soft_iou_anneal_steps` and a scheduled
`gold_injection_prob`. Somebody already concluded that auxiliary terms here need a long ramp.

**The A/B runs ~810 steps. That is below the horizon this codebase already uses for a
different auxiliary loss**, and the scratch version ran 172.

**The mechanism fits the observation.** `abstention_loss` targets 1 for an absent query.
Injecting many absent queries shifts the gate's prior hard toward "absent": early on it
over-fires and the model emits nothing, and only later learns WHICH absences are real. The
scratch treatment emitted exactly zero predictions — which was pre-registered here as
overcorrection, but is equally consistent with the early phase of a slow objective. **Nothing
measured so far distinguishes those two.**

**So if the treatment reads silent again, the response is a RAMP, not abandonment.** The
pattern is already available in `set_consistency_scale`: ramp `abstention_loss_weight`, or
ramp the negatives dose itself from zero, over 1,000-2,000 steps. That makes the honest test
longer and more expensive than 810 steps — but answerable, which 810 may not be.

---

## 5c. THE VERDICT RUN: negatives REJECT better, at no recall cost — and the gate is not the lever

Run 2026-09-16 on the two pushed A/B checkpoints, no retraining.

### Q1 — does the treatment actually reject? YES, and cleanly.

Absent-type firing, **cmnee, 300 documents**, full 8-type menu, threshold 0.3. (The A/B's own
attempt at this ran on FOUR documents: it was pointed at casie, median 2,323 characters,
against a probe filtering at 900.)

| checkpoint | precision | recall | F1 | types invented | predicted |
|---|---:|---:|---:|---:|---:|
| base (warm-start point) | 0.4669 | 0.9669 | 0.6297 | **467** | 876 |
| control | 0.5310 | 0.9716 | 0.6867 | 363 | 774 |
| **treatment** | **0.5882** | 0.9622 | **0.7300** | **285** | 692 |

**Precision +0.0572 over the control with recall FLAT** (0.9716 → 0.9622) and inventions down
21% (363 → 285). Against the warm-start base it is +0.1213 precision and 39% fewer inventions.
Fine-tuning alone bought part of it — control beats base — but the negatives bought more, and
they bought it without paying recall.

**This is the acceptance metric this feature was built for, and it passes.**

### Q2 — is the argument-recall loss just calibration? NO, and not via this knob.

Sweeping `abstention_threshold` on the treatment (validation, pick-on-val discipline):

| abst thr | arg strict F1 | arg strict R | arg relaxed F1 | trigger F1 | entity F1 |
|---:|---:|---:|---:|---:|---:|
| 0.3 | 0.1651 | 0.0997 | 0.2204 | 0.3559 | 0.1408 |
| 0.5 | 0.1651 | 0.0997 | 0.2204 | 0.3559 | 0.1471 |
| 0.7 | 0.1651 | 0.0997 | 0.2204 | 0.3559 | 0.1498 |
| 0.9 | 0.1651 | 0.0997 | 0.2204 | 0.3559 | 0.1530 |

**Every event metric is bit-identical across the sweep.** Only `entity` moves, and only
slightly (+0.0122 from 0.3 to 0.9, monotone — a higher threshold abstains LESS).

The reason is structural: **`abstention_threshold` gates the MENTION path, and with
`event_records: true` events decode through the RECORD head, which does not consult it.** So
the earlier suggestion in this plan — sweep the gate to recover the lost argument recall — is
**wrong for events** and is withdrawn. The recall change is baked into what the record head
learned, not adjustable at decode by this knob.

### What the two results mean together

- **Type-level rejection: a clean win.** Precision up, recall flat, inventions down.
- **Argument-level: a genuine trade.** Blind test, `event_argument` precision +0.0493 strict /
  +0.0479 relaxed, recall −0.0544 / −0.0719, so F1 is down −0.0220 strict.

Both are real and they are not in conflict: negatives make the model more selective. At type
level that is pure gain because recall was already saturated (0.97); at argument level recall
had room to lose, and did.

### 5d. THE BASE REFERENCE — and two things above are WRONG because of it

Every number in this section compared one fine-tuned model to another. Neither had been scored
against the point they BOTH started from **on the same split**. Measured 2026-09-16
(cmnee+casie val, the split the per-epoch numbers below use):

| | arg P | arg R | arg F1 | entity F1 | trigger F1 |
|---|---:|---:|---:|---:|---:|
| **BASE, 0 steps** | 0.4039 | 0.0890 | 0.1458 | 0.1144 | 0.3724 |
| control ep2 | 0.4366 | 0.1147 | 0.1817 | 0.2250 | 0.4088 |
| treatment ep2 | **0.5008** | 0.0921 | 0.1557 | 0.1832 | 0.3959 |

Deltas against base:

| | arg P | arg R | arg F1 | entity | trigger |
|---|---:|---:|---:|---:|---:|
| control ep2 | +0.0327 | +0.0257 | +0.0359 | **+0.1106** | +0.0364 |
| treatment ep2 | **+0.0969** | +0.0031 | +0.0099 | **+0.0688** | +0.0235 |

**CORRECTION 1 — there is no catastrophic forgetting.** This plan reported "entity degrading
in the treatment (0.1984 → 0.1832)" and blamed no-replay fine-tuning on a corpus that is 92%
entity-free. That was epoch-to-epoch drift INSIDE an overall gain of **+0.0688 over base**.
Both arms improved entity substantially. The observation about the data mix was true; the
consequence inferred from it was not.

**CORRECTION 2 — recall was never lost, it grew less.** "The treatment costs recall" is wrong:
against base the treatment is **+0.0031**, still above where it started. The control gained
+0.0257. A smaller gain, not a loss.

**What the negatives actually buy: 3x the precision gain for about an eighth of the recall
gain** (+0.0969 against +0.0327). That matches the type-level result exactly — precision
+0.0572, recall flat, 21% fewer invented types.

**What survives from the trend analysis:** the treatment's recall advantage over base SHRANK
between epochs (+0.0107 → +0.0031), so it is heading toward crossing below. More steps at this
dose still looks wrong.

### The per-epoch trend: recall does NOT recover. §5b's prediction fails.

Read from the arms' own per-epoch validation (epoch 1 = 630 steps, epoch 2 = 1,260):

| | arg strict P | arg strict R | arg strict F1 | entity F1 |
|---|---:|---:|---:|---:|
| control, epoch 1 | 0.4196 | 0.1165 | 0.1824 | 0.2258 |
| control, epoch 2 | 0.4366 | 0.1147 | 0.1817 | 0.2250 |
| treatment, epoch 1 | 0.4811 | 0.0997 | 0.1651 | 0.1984 |
| **treatment, epoch 2** | **0.5008** | **0.0921** | **0.1557** | **0.1832** |

**The treatment's recall is still falling at 1,260 steps, ~4x faster than the control's
(−0.0076 against −0.0018), while its precision keeps climbing.** Entity degrades in the
treatment (0.1984 → 0.1832) and is flat in the control. On the trajectory that is visible,
more steps make the trade WORSE.

**This is evidence against §5b above, and against the intuition that a longer run fixes it.**
It does not *rule out* a later turn — two points over 630→1,260 steps cannot — but the
slow-objective framing predicted recovery and the curve shows monotone decline. Treat §5b as
a hypothesis that has now failed its first test.

**So the next move is not MORE of this dose, it is LESS of it, or a ramp:**
`negative_labels_per_dim` down to `{entities: 1}`, or `abstention_loss_weight` below 0.2, or
the negatives ramped from zero over 1,000-2,000 steps via the existing
`set_consistency_scale` pattern. The rejection win (§5c Q1) is already banked at the current
dose; the question is the smallest dose that keeps it.

---

## 5e. THE DOSE SWEEP: the active ingredient is `events: 1`, and the trade cannot be tuned away

Three arms against the control and BASE already measured on the same split. Blind test
(cmnee+casie), deltas against BASE:

| arm | dose | argF1 | argP | argR | trigF1 | entF1 |
|---|---|---:|---:|---:|---:|---:|
| control | none | **+0.0547** | +0.0169 | **+0.0719** | +0.0016 | **+0.0588** |
| `lo` | entities 1 | **+0.0545** | +0.0130 | **+0.0741** | −0.0004 | +0.0476 |
| `half` | entities 1, events 1 | +0.0304 | **+0.0633** | +0.0158 | **+0.0129** | +0.0391 |
| full | ent 2, evt 1, rel 1 | +0.0326 | **+0.0663** | +0.0176 | **+0.0141** | +0.0300 |
| `wlo` | full, abstention weight 0.1 | +0.0346 | **+0.0661** | +0.0201 | +0.0119 | +0.0289 |

Absent-type firing (cmnee, n=300, full menu):

| arm | precision | recall | F1 | types invented |
|---|---:|---:|---:|---:|
| base | 0.4669 | 0.9669 | 0.6297 | 467 |
| control | 0.5310 | 0.9716 | 0.6867 | 363 |
| `lo` | 0.5403 | 0.9669 | 0.6932 | 348 |
| **`half`** | **0.5977** | 0.9622 | **0.7373** | **274** |
| full | 0.5882 | 0.9622 | 0.7300 | 285 |
| `wlo` | 0.5823 | 0.9622 | 0.7255 | 292 |

### Three findings, and they are unusually clean

**1. `events: 1` IS THE ACTIVE INGREDIENT. Entity negatives alone do nothing.** `lo` is
indistinguishable from the control on every event head — argF1 0.3515 against 0.3517, argP
0.3930 against 0.3969 — and its firing precision (0.5403) barely beats the control's (0.5310).
Offering absent ENTITY labels does not teach a model to reject absent EVENT types, which in
hindsight is obvious and was worth a measurement rather than an assumption.

**2. DOSE BEYOND `events: 1` BUYS NOTHING.** `half`, full and `wlo` are within 0.004 of each
other on argument precision (0.4432 / 0.4462 / 0.4460) and within 0.012 on firing precision.
Doubling entity negatives, adding relation negatives, and halving the abstention weight all
move nothing. **`{entities: 1, events: 1}` is the minimum effective dose** — and it is
marginally the BEST on the acceptance metric (0.5977, 274 inventions).

**3. THE TRADE IS INHERENT, NOT A DOSE ARTEFACT.** Every arm carrying event negatives shows
the same shape: roughly **4x the precision gain (+0.065 against +0.015) for about a quarter of
the recall gain (+0.017 against +0.073)**, netting lower argument F1 (+0.031 against +0.055).
It cannot be tuned away by lowering the dose or the gate weight — those were the two levers
and neither moves it.

### So the decision is a preference, not a bug

Negatives buy **precision and rejection**; they cost **recall and argument F1**. Nothing here
is broken and nothing is recoverable by tuning. Choose on the application:

- **EKF / cross-document tracking: take the negatives.** An invented event type becomes a
  spurious track, and 274 inventions against 363 is a direct reduction in the failure that
  costs most downstream.
- **Maximising argument F1 on a benchmark: do not.** The control is +0.0547 against the
  treatment's +0.0304.

Recommended if adopted: `negative_labels_per_dim: {entities: 1, events: 1}`, default
`abstention_loss_weight` 0.2 (halving it changed nothing).

---

## 5f. THE FULL-MENU VERDICT, 2026-09-18 — the target moves, an untargeted head breaks

§5c measured absent-type FIRING and found precision up with firing recall flat. This is the
different question: what happens to the scored heads on the blind test, at one fixed operating
point, under a menu wide enough for precision to be a measurement at all.

Like-for-like, threshold 0.3, **full menu**, 18,786 records, both files carrying matching
`eval_provenance`:

| dimension | support | incumbent | negatives | delta | vs floor |
|---|---:|---:|---:|---:|---|
| **event_argument** | 20,827 | 0.1497 | **0.1819** | **+0.0322** | **36σ** |
| entity | 78,666 | 0.5405 | 0.5521 | +0.0116 | inside |
| relation | 5,258 | 0.0190 | 0.0197 | +0.0007 | inside |
| event_trigger | 14,041 | 0.2542 | 0.2449 | −0.0093 | inside |
| event_type | 9,862 | 0.3386 | 0.3233 | −0.0154 | inside |
| structure | 4,167 | 0.2351 | 0.2078 | −0.0274 | 11σ |
| **classification** | 10,291 | 0.8091 | **0.6600** | **−0.1492** | **8.4σ** |

**The mechanism works on its target, and is invisible without the wide menu** — under the gold
menu `event_argument` reads −0.0014. That is the whole case for scoring at the widened
operating point, and it is why `compare_runs.py` now takes `--menu gold|full|both`.

**The collateral is disqualifying until explained.** `negative_labels_per_dim: {entities: 1,
events: 1}` never targets classification and `negative_pools.json` has no classifications
dimension, yet classification falls 8.4σ with precision AND recall both down — not a trade.
Three mechanisms were proposed and ALL THREE REFUTED on 2026-09-18: pooled-denominator
dilution (query axis grows only +2.9%, and the sign is wrong), labels-as-input perturbation
(+16.9 tokens, classification presentation unchanged at |t|=0.48), and injected false
negatives (0.25–0.6% once the probe was tightened, not the 35.8% first reported).

**No defect is required to explain the trade.** Negatives are supposed to make the model
conservative; precision-up/recall-down is the designed behaviour, and under a wide menu that
is exactly what `event_argument` needed. What remains unexplained is why an untargeted head
pays for it.

**VERDICT: do not ship as configured.** Floors used above were measured, not assumed — gate3's
three seeds (classification sd 0.0178) and the clean re-baseline's seed42/43 pair
(classification 0.0013). See [[EXPERIMENT_CATALOG]].

## 5g. THE ROLE-LIST LEAK, 2026-10-17 -- absent event types told the model they were absent

Event negatives carried a second signal besides "no gold here": their ROLE LISTS.

- **The asymmetry.** `inject` gives an absent event type its full pool role list. The processor gives a gold
  type only the union of roles argued in its document.
- **What it leaks.** A role that is rarely argued is listed almost only on absent types. CASIE's Damage_Amount:
  26 gold listings vs 1,543 absent, against a 19:1 next-worst CASIE role.
- **What it did.** At inference a menu lists full role sets for every type. A listed `Damage_Amount` switched
  its type's trigger query off (trigger p 0.522 -> 0.001), and every CASIE event vanished under CASIE's own
  menu (MENU_SPEC s10).
- **The dose amplifies it.** Same warm start and data, only the dose varied: dose 1 roughly halves the trigger,
  and dose 20 removes it.
- **Why no gate caught it.** The gold-menu eval lists argued roles only, exactly the training shape for a gold
  type, so the leak cannot show there. Phase 3 verified absent queries per head, but never what the query's
  OWN PROMPT carries. Trap to add to s3: an absent label must differ from a present one ONLY in its gold.
- **Result (rolesym A/B, 2026-10-18): POSITIVE.** news55 (test, once per arm) event_type F1 0.153 -> 0.541 with precision UP (0.414 -> 0.460), trigger 0.069 -> 0.397, argument 0.007 -> 0.115; CASIE val full menu 2 -> 72 hits (gold menu 60 -> 47); WikiEvents dev full menu 48 -> 97 hits but 3.5x the firing; blind-test heads all inside the floor.
- **The fix:** `negative_gold_full_roles` puts the full pool role list on gold types too,
  with empty targets for unargued roles. Traced on real records; the proof line rides a shared counter in
  `epoch_line`. Side effect: the pair loss's absent-query sample includes the new empty role queries, so the
  absent-trigger share of that pool drops from 0.177 to 0.161.

## 6. Sequencing

The event-base blind test lands first: model report, then the comparable 18,786-record eval
through `config/ab/eventrecords-ep1-eval.yaml`. Those results are **expected to be superseded
by this work** and should be written up saying so. Then Phase 1 onward, in order.
