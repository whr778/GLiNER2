# Event Extraction in GLiNER2: What We Built, What Worked, and What Is Still Open

**William Roe**¹ (whr778@gmail.com), **Gemini**², and **Claude**³ (noreply@anthropic.com)

¹ Project author and maintainer  ·  ² AI assistant (Google, Gemini)  ·  ³ AI assistant (Anthropic, Claude)

*White paper, 2026-12-26. Synthesizes the event line recorded in `PAPER_0_FOUNDATION.md`, `JOINT_IE_SCALING.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, `EVENT_LINE.md`, and `EXPERIMENT_CATALOG.md`. Every number below is a measured strict, relaxed, or fair micro-F1 unless the row names another metric. Placeholders for `eb25b` and `eb26a` are left blank on purpose: those runs are unpublished, and the metrics will be filled when training finishes.*

---

## Abstract

This programme trains a schema-driven GLiNER2 boundary extractor to emit document-level event records: an event type, one or more coreferent trigger spans, and role-typed argument spans. The starting point was a mention-path decode that pooled every event of one type into a single record. On `eb16-rebuild-tr`, `event_argument` strict micro-F1 was **`0.0991`** while relaxed micro-F1 was **`0.5884`**: the model found argument surfaces and failed to bind them to the right trigger.

The work that followed is a sequence of measured bottlenecks, each closed by one mechanism:

1. Individuate event instances by trigger span (`event_records: true`).
2. Bind arguments to triggers with a relational junction (`record_link_mode: junction`).
3. Train coreferent trigger ownership and learned trigger/entity links.
4. Stop positive-gradient starvation in role assignment and span proposal (`eb22f` → `eb22g`).
5. Repair tokenizer pooling, candidate width, and argument-coref expansion (`eb23a` → `eb24a`).
6. Add zero-init span content, between-span context, structural geometry, and entity-to-role compatibility (EV35/EV36).

On the 20,602-document mixed blind test, `eb22g` reached per-head `event_argument` strict micro-F1 **`0.4637`** (relaxed **`0.5985`**, fair **`0.5901`**) and `event_trigger` **`0.6994`**. `whr778/gliner2-eb23a` is the published warm start since 2026-11-16; its same-support per-head argument F1 is **`0.4561`**, inside the ±0.02 single-run floor of `eb22g`. Fine-tunes of `eb23a` then recovered WikiEvents and CASIE after the argument-coref collapse, and EV36 set a WikiEvents `model_schema` argument F1 of **`0.2646`**.

`eb25b` and `eb26a` are the current base runs. The author reports that `eb25b` beat `eb25a`, and that `eb26a` is ahead of every previous base. Those two claims stay qualitative until the blind-test tables in §8 are filled.

---

## 1. The task

A document-level event record is a type, a trigger cluster, and a map from roles to argument spans. Four requirements have to hold at once:

- **Open schema.** Event types and roles arrive as prompt tokens at inference (`Schema.events({event_type: [roles]})`).
- **Multi-instance individuation.** One document can carry several events of the same type.
- **Long-range binding.** On `cc_news_long`, CASIE, and WikiEvents the median trigger-to-argument distance is **446 words** (mean 1,333; 90th percentile 4,112).
- **Coreference.** One real-world event is often evoked by several trigger mentions, and one argument is often mentioned more than once.

The metric that decides the line is `event_argument` strict micro-F1: type, role, span, and trigger must all match. Relaxed micro-F1 drops the trigger link. Fair (Ortmann) micro-F1 credits a partial span overlap. OneIE Trig-I / Trig-C / Arg-I / Arg-C are reported beside those heads and are not interchangeable with them.

Two menus are in use. A **gold menu** offers only the labels present in that document, so `event_type` precision is pinned at 1.0 and strict micro-F1 (`2R / (1 + R)`) is a monotone function of recall rather than recall itself. A **`model_schema`** menu offers the checkpoint's shipped taxonomy, which is the production question. A comparison that does not name the menu, the threshold, and the support is not a comparison.

---

## 2. Measurement rules

These rules were adopted after they were broken.

- Pick on validation. Score the blind test once.
- Quote the floor beside every delta. Single runs carry **±0.02** strict micro-F1. Relations carry **±0.041**.
- Never compare across a changed test set. Support counts must match.
- Quote a curve only with the operating point it was read at. Per-head thresholds and a single global threshold are different measurements.
- A gold-menu F1 and a `model_schema` F1 are different measurements.
- WikiEvents test is 20 documents. A delta inside ±0.02 on that set is not a win.
- `eb25a` grew val and test with new language corpora. A score on `eb25a` is not a comparison to `eb24a`. `eb25b` keeps `eb24a` val/test so that comparison is legal.

---

## 3. Architecture

The live extractor is `jhu-clsp/mmBERT-base` with an 8,192-token window and a boundary head. The encoder emits start/end scores. A sparse proposer pairs those endpoints into candidates. The record head then:

1. Seeds one event instance per trigger candidate (`event_records: true`, `candidate_pool: per_query`).
2. Scores each candidate against each role with a role-gated bilinear junction plus geometry (`record_link_mode: junction`).
3. Trains every coreferent trigger mention to own that event's arguments (`record_coreferent_ownership: true`).
4. Scores trigger-trigger and mention-mention pairs with `TriggerLink` and `EntityCorefLink` (`record_coref_link`, `entity_coref_link`, MLP distance width 64).
5. Decodes with per-head thresholds, optional `head_spans` normalization, and optional trigger-cluster merge.

Training uses offset-anchored event gold where the converter can place it (`casie_off`, `cmnee_ner_off`, `wikievents_off`). String gold remains on corpora whose offsets cannot be recovered. Label spelling is unified in `labels/unified-full-v4.yaml`. Absent entity and event labels are sampled at dose 20.

The decode output key is `event_extraction`. Each instance carries `trigger`, `triggers` (the coreferent cluster), and `arguments` keyed by role.

---

## 4. Research lines, in time order

The event line sits on two earlier lines. Those lines are summarized here because later event numbers are unreadable without them. The full records are Paper 0 and Paper 2.

### 4.1 Line 1 — span architecture (Paper 0, through 2026-08)

The first extractor was a 512-token DeBERTa-v3 span head (`fastino/gliner2-base-v1`). Three findings from that line still govern the event work.

- The span head, not the encoder, was the bottleneck. Fresh heads on RAMS scored argument F1 **`0.042`**; IE-pretrained heads scored **`0.462`**.
- Head warming has a data threshold. Warming mmBERT heads did nothing at 10K, lifted arguments about 2.3× at 40K, and kept climbing to 100K.
- A 19-instance-per-type cap made document-level events impossible to express. The boundary head removed that cap.

Windowing recovered more than the OneIE-style beam on the short-context model (argument strict F1 **`0.086` → `0.144`** from matching the eval window; the beam then moved **`0.144` → `0.137`**). That negative result is why later event work spent its effort on the record head and the loss, not on a larger beam.

### 4.2 Line 2 — joint boundary, mention-path events (Paper 2, 2026-08 to 2026-09)

The 137K joint boundary base (`joint-boundary-mmbert-137k`) trained entities, relations, structures, and events together. Events were decoded as trigger plus role edges, and they were supervised through the mention path. `enable_records: true` was set. `event_records: true` was not.

On `eb16-rebuild-tr` (18,786-document blind test, threshold 0.2):

| Head | Strict micro-F1 | Relaxed micro-F1 | Fair micro-F1 |
|---|---:|---:|---:|
| `event_type` | `0.8650` | `0.8650` | — |
| `event_trigger` | `0.5984` | `0.6210` | `0.6180` |
| `event_argument` | **`0.0991`** | **`0.5884`** | **`0.5737`** |

The 6× strict/relaxed gap is the diagnosis. Type-pooling collapsed **64.2%** of multi-instance gold events into one record. The model could find the argument surface and could not say which trigger owned it.

Label-negative training and gold-menu evaluation were diagnosed in the same period. A gold menu hides every absent label. `event_type` F1 on a gold menu is a recall. Production scoring needs `model_schema`.

### 4.3 Line 3 — record-head events (`eb17` → `eb22g`, 2026-09-15 to 2026-11-06)

This is the line that made document-level events work.

| Base | Date | What changed | Outcome |
|---|---|---|---|
| `eb17-best` | 2026-09-21 | First base with `event_records` and `validate_data` | Record-anchor crash diagnosed; superseded |
| `eb18-balanced` | 2026-09-30 | English event supervision, full 56-type news menu, 60/40 real/synthetic argument gold | Under-trained; LR ran out while the metric was still rising |
| `eb19` | 2026-10-04 | Junction layer, hard role negatives, identity proposal gold | Judged broken 2026-10-14; not a baseline |
| `eb20` | 2026-10-06 | Coreferent ownership and trigger link | Skipped |
| `eb21` | 2026-10-14 | Label negatives dose 20, unified-full-v3, entity-shuffle fix, v2.1.0 merge | First usable record-head base |
| `corefC` / `rolesym` | 2026-10-16 / 18 | News coref links; full unargued role lists on gold types | Coref AUC `0.685 → 0.811`; news55 `event_type` F1 `0.153 → 0.541` |
| `eb22c` | 2026-10-19 | Offset-anchored event gold | Score-level swing; not a collapse of gold ranking |
| `eb22d` | 2026-10-24 | Seed, DDP averaging, by-name restore, coref MLP 64, BCE marginal loss | Epoch 2 val argument F1 `0.0627` |
| `eb22e` | 2026-11-02 | Zero-init span residuals, rotary off | Epoch 1 argument F1 `0.0755`; WikiEvents test events `0.0000` at 0.5 |
| `eb22f` | 2026-11-03 | Split role BCE, withhold unresolved roles, drop anchor self-row | Overfit assignment P `0.0316 → 0.5545` (CASIE); epoch-1 argument still `0.0767` |
| `eb22g` | 2026-11-04..06 | `pair_split_reduction`, keep-all-absent off, `remove_events_prob: 0.0`, occurrence grouping | 20,602-doc per-head argument F1 **`0.4637`** |

The four mechanisms, in the order they were proved:

**Instance individuation.** Routing events through the record head keys each instance by its trigger span. The mention path had keyed them by type.

**Junction scoring.** The assignment logit decomposed as `s_ijf = P_ij + R_fj`. Role fit `R_fj` carried 95% of within-row discrimination. Pairwise compatibility `P_ij` sat at per-column AUC `0.576`, so false triggers stole 52–74% of arguments. The junction plus a contrastive column loss lifted per-column AUC to **`0.74–0.77`**. English argument F1 moved for the first time (`p5link` **`+0.035`**).

**Coreference.** Every coreferent trigger mention owns the event's arguments. Coreferent argument mentions compile as alternatives of one filler (`len(ft.values) = 1`). `TriggerLink` pair AUC reached **`0.802–0.843`**. Merge stays off by default because distinct-event fusion (`0.218–0.223`) failed the `< 0.05` gate.

**Positive-gradient starvation.** On `eb22e` epoch 1, 97.1% of gold role fillers were in the pool under scheduled injection, and their median assignment probability was **`0.0155`**, because `_list_field_bce` averaged 1 positive with `K = 8` hard negatives. With injection off, 61.7% of fillers were missing: 28.8% never proposed, 32.9% lost the trigger. `candidate_pair_loss` kept all 768 candidates on absent queries and diluted positive pair gradients by 7,700× (`pair_loss` pinned at `0.005–0.011`). That also left candidate logit levels unanchored, which is the `eb22c` score-level swing.

`eb22g` split the positive and negative reductions, stopped keeping every absent-query candidate, grouped occurrence alternatives, and set `remove_events_prob: 0.0`. On 64-doc overfit, CASIE `@0.5` argument F1 moved **`0.2506 → 0.4319`** and CMNEE **`0.5470 → 0.8005`**. The full 5-epoch run then produced the 20,602-document blind test in §7.

### 4.4 Tokenizer, width, and coref repair (`eb23a` → `eb24a`, 2026-11-09 to 2026-11-19)

Three defects sat under the `eb22g` checkpoint.

**Bare `'▁'` pooling.** `mmBERT-base` uses Gemma 2 BPE with `Metaspace(add_prefix_space=True)`. Per-word `tokenize` prepends `'▁'` to every word, so 100% of numbers and 19.0% of CJK character tokens pooled the bare space piece. `strip_bare_space_subword: true` strips that piece when a real subword follows.

**Candidate width.** Endpoint-only candidate states let a 99-token chimera beat a true 5-token argument. Gold-width census on 475,459 record spans set `record_field_max_tokens: 48` (covers 99.93% of CJK event arguments) and `record_field_min_pair_logit: -10.0`. At width 24, CMNEE dropped 107 gold arguments in a 400-step overfit; at 48 the drop count is 0.

**Argument-coref expansion.** `expand_argument_coref: true` copied every cluster mention onto a role by surface text. On WikiEvents that added 17,352 mentions to 4,435 gold arguments, 79.6% of them non-gold copies. Eval gold inherited the same expansion, so a perfect local prediction was capped below 0.54 F1. Turning expansion off lifted a held-out argument F1 from **`0.1346` to `0.4103`** at 0.5. `eb23a` still expanded. `eb24a` set `expand_argument_coref: false` and non-destructive decode coref (`copy: none`, `boost: 0.0`). `eb24a` is generated and unpublished.

`eb23a` trained 5 epochs from scratch and was published 2026-11-15 as `whr778/gliner2-eb23a`. Epoch 1 val argument F1 was **`0.1478`** against `eb22g` Epoch 1's **`0.0974`**. The published blind test is in §7. Every event fine-tune since 2026-11-16 warm-starts from this checkpoint.

### 4.5 Fine-tunes and decode calibration (2026-11-16 to 2026-12-03)

Warm-started from `eb23a`:

| Read | Strict micro-F1 | Notes |
|---|---:|---|
| CMNEE LoRA, gold-menu argument, 2,724-doc test `@0.5` | **`0.4819`** | trigger `0.8304`, type `0.9589` |
| CMNEE LoRA, `model_schema` argument | **`0.4205`** | trigger `0.6385` |
| Wojood Hadath, argument at val-selected `0.9` | **`0.6677`** | `Has_Agent` F1 `0.1705`, recall `0.1000` |
| ACE 2005 r2, argument `eng` / `zho` / `ara` | **`0.2090` / `0.1859` / `0.0347`** | after the coref-expansion fix |
| WikiEvents `gold_menu` per-head argument, published `wikievents-eb23a` | **`0.2367`** | global `@` card threshold `0.0718` |
| WikiEvents `model_schema` argument, same checkpoint | **`0.2196`** | trigger `0.3769` |
| CASIE `model_schema` argument / trigger, `casie-eb23a` | **`0.2472` / `0.4604`** | later Phase-1 calibration lifted these |

Decode calibration is menu-matched, and `event_argument` has its own cutoff. The published WikiEvents gold-menu **global** argument F1 was **`0.0718`**. The same checkpoint's gold-menu **per-head** argument F1 was **`0.2367`**. Menu-matched calibration then lifted gold-menu per-head argument F1 to **`0.2692`** (`+0.0325`) and `model_schema` argument F1 from **`0.2196` to `0.2535`**. `k_sampling: loguniform` then lifted WikiEvents gold-menu per-head argument F1 **`0.2692 → 0.3170`**. The same arm is null on `model_schema` (`-0.0123`, inside ±0.02). The earlier `0.0718 → 0.2692` write-up mixed the global operating point with the per-head one.

### 4.6 Zero-init architectural stack (EV35 / EV36, 2026-12-23)

Five one-variable arms on WikiEvents, warm-started from `eb23a`, against shared `ev35-wiki-control` (val argument F1 **`0.1888`**, `model_schema` test **`0.2442`**). Floor ±0.02 F1.

| Arm | Val argument F1 | Delta | `model_schema` test F1 | Verdict |
|---|---:|---:|---:|---|
| `#5` entity-to-role seed + `RoleEntityCompat` | **`0.2183`** | **`+0.0295`** | `0.2463` | val win; test inside floor |
| `#1a+#1b` interior span content + between-span context | **`0.2153`** | **`+0.0265`** | `0.2550` | val win; gold-menu test **`+0.0312`** |
| `#1a` interior span content | **`0.2144`** | **`+0.0256`** | `0.2510` | val win |
| `#2` containment / IoU / sentence geometry | `0.2060` | `+0.0172` | **`0.2623`** | test lean; Wojood null `0.6682` vs `0.6682` |
| `#3` KAIROS descriptions | `0.1859` | `-0.0029` | `0.2399` | null on argument; trigger **`-0.0414`** |

EV36 stacked `#5 + #1a+#1b + #2` against a matched control, with 17-point `0.05`-step argument calibration. Combo beat control at every epoch: val **`0.2178` vs `0.1856`** (**`+0.0322`**), calibrated val **`0.2280` vs `0.2031`** (**`+0.0249`**). Once-scored `model_schema` test argument F1 **`0.2646` vs `0.2507`** (**`+0.0139`**, inside ±0.02 on 20 documents; precision **`+0.0583`**). The stack is non-interfering and sub-additive.

`#5` is held out of the base mix: most base event corpora carry no positive entity annotations. `#3` stays out because it hurt triggers. `#1a+#1b` and `#2` are the flags written into `eb26a`.

### 4.7 Multilingual mix and the current bases (`eb25a` → `eb26a`, 2026-12)

| Base | Mix | Val/test | Status 2026-12-26 |
|---|---|---|---|
| `eb24a` | `eb23a` recipe, `expand_argument_coref: false`, copy `none`, boost `0.0` | `eb23a` sets | Generated. Not on the Hub |
| `eb25a` | `eb24a` plus `word_splitter: segmented:*` and the language corpora | Val/test grow | Unpublished. Not comparable to `eb24a` |
| `eb25b` | `eb25a` train mix plus `nuner_full` train-only; events loss weight `2.0`, scope `all` | `eb24a` val/test | Unpublished. Author: better than `eb25a`. Metrics: §8 |
| `eb25b-balanced` | Label-balanced one-pass probe of the `eb25b` mix | `eb25b` val/test | Published `whr778/gliner2-eb25b-balanced`. Not the full-mix `eb25b` |
| `eb26a` | `eb25b` plus EV35/EV36 `#1a+#1b+#2`; `#5` and `#3` held out | `eb25b` val/test | Unpublished. Author: ahead of every previous base. Metrics: §8 |

`nuner_full` is 784,182 train records, 54.51% of the `eb25b` mix, with 209,017 open-vocabulary labels. Event-bearing records are about 3% of that mix, which is why the events loss weight is 2.0 and why `task_loss_weight_scope: all` is required: without it the weight never reaches the record loss.

`eb25b-balanced` is a one-pass probe, not the full-mix base. Gold-menu blind test at threshold 0.9, 20,602 samples: `event_trigger` F1 **`0.3928`**, `event_argument` **`0.0579`** (support 20,827). Per-head argument F1 **`0.3195`** at event 0.5 / argument 0.5. Argument support differs from the `eb22g`/`eb23a` 26,768, so those numbers are not a comparison to the earlier bases. `whr778/gliner2-eb25b` is not on the Hub, so the balanced-vs-full-mix question is unanswered.

---

## 5. What improved event extraction

The gains are not one trick. They are a stack, and each layer was required by a measurement.

| Bottleneck | Evidence | Mechanism | Where it landed |
|---|---|---|---|
| Type pooling | strict `0.0991` vs relaxed `0.5884`; 64.2% of multi-instance events pooled | `event_records: true` | `eb17` onward |
| False-trigger theft | per-column AUC `0.576`; 52–74% of arguments stolen | junction + column loss | `eb19` onward; AUC `0.74–0.77` |
| Coreferent triggers | one event, several mentions | ownership + `TriggerLink` | `eb21` onward |
| Role-loss dilution | median assignment P `0.0155` with 97.1% of fillers present | split `_list_field_bce` | `eb22f` |
| Proposal starvation | injection-off reachability 38.3%; `pair_loss` `0.005–0.011` | `pair_split_reduction` | `eb22g`; mixed-test argument F1 `0.4637` |
| Bare space pooling | 100% of numbers pooled `'▁'` | `strip_bare_space_subword` | `eb23a` |
| Chimeric candidates | 99-token span beat a 5-token argument | width 48, pair-logit −10 | `eb23a` |
| Coref expansion | WikiEvents gold inflated 4,435 → 21,787 | `expand_argument_coref: false` | `eb24a` onward; ACE recovered |
| Missing interior evidence | endpoint-only candidate states | prefix-sum span content + between-span context | EV35/EV36; `eb26a` |
| Nested / sentence geometry | 74.69% of Hadath arguments sit inside the trigger | structural geom; null on Hadath, lean on WikiEvents | `eb26a` |
| Entity-to-role rescue | 52.9–59.7% of unproposed fillers already proposed as entities | seed + `RoleEntityCompat` | fine-tune time, not the base |

The mixed-test argument F1 moved from **`0.0991`** on the mention-path incumbent to **`0.4637`** on `eb22g`. That is the programme's measured event result on a stable 20,602-document test.

---

## 6. What did not work

Nulls and negatives are part of the record.

- Rank-16 LoRA on ACE 2005 left Arabic events at **`0.0000`**. Full-rank adaptation is the path that recovered them.
- `expand_argument_coref: true` collapsed ACE argument F1 below `0.01` in every language.
- Decode-time role exclusivity and untrained entity seeding were inside ±0.02. Item `#5` needs training.
- CASIE recipe attribution (negatives, injection 1.0, task LR 5e-4) was null on all three questions.
- Event density filtering lost to a trigger-confidence threshold (test precision **`-0.1440`**).
- Repeated-argument suppression on CMNEE changed offset F1 inside the floor. Do not enable.
- KAIROS ontology descriptions were null on argument F1 and cost **`0.0414`** trigger F1.
- Structural geometry was a clean null on Wojood Hadath, where the base junction already separates nested arguments (AUC `0.942`).
- Cross-model Procrustes transfer of query states did not recover CASIE dark memories. The apparent trigger jump was a threshold change.
- Global beam decoding on the short-context span model was neutral after window matching.
- Outcome-supervised RL and event forecasting are specified and unbuilt.

---

## 7. Comparable mixed-test results

Same 20,602-document blind test, gold menu, validation-selected per-head thresholds. Argument support **26,768**, trigger support **14,041**. Floor ±0.02 F1.

| Model | `event_type` F1 (gold-menu P=1.0) | `event_trigger` F1 | `event_argument` F1 | relaxed arg F1 | fair arg F1 |
|---|---:|---:|---:|---:|---:|
| `eb16-rebuild-tr` (18,786 docs, threshold 0.2; different test) | `0.8650` | `0.5984` | `0.0991` | `0.5884` | `0.5737` |
| `eb22g` (per-head `event=0.7`) | **`0.9414`** | **`0.6994`** | **`0.4637`** | **`0.5985`** | **`0.5901`** |
| `eb23a` (per-head `event=0.7`) | `0.9259` | `0.6766` | `0.4561` | `0.5909` | `0.5825` |
| `eb25b` | `[EB25B_EVENT_TYPE_F1]` | `[EB25B_EVENT_TRIGGER_F1]` | `[EB25B_EVENT_ARGUMENT_F1]` | `[EB25B_EVENT_ARGUMENT_RELAXED_F1]` | `[EB25B_EVENT_ARGUMENT_FAIR_F1]` |
| `eb26a` | `[EB26A_EVENT_TYPE_F1]` | `[EB26A_EVENT_TRIGGER_F1]` | `[EB26A_EVENT_ARGUMENT_F1]` | `[EB26A_EVENT_ARGUMENT_RELAXED_F1]` | `[EB26A_EVENT_ARGUMENT_FAIR_F1]` |

Note on `event_type`: under the gold menu precision is `1.0000` by construction, so strict micro-F1 (`2R / (1 + R)`) sits above raw recall (`eb22g` strict micro-F1 `0.9414` = recall `0.8894` per Paper 3; `eb23a` strict micro-F1 `0.9259` = recall `~0.8620`).

`eb23a` minus `eb22g`: argument **`-0.0076`** (inside ±0.02), trigger **`-0.0228`** (just outside), type **`-0.0155`** (inside). `eb23a` is the warm start because of the tokenizer and width repairs, and because every later fine-tune loaded it. It is not a mixed-test argument win over `eb22g`. The argument-coref expansion repair landed on `eb24a`.

`eb23a` at the card's single threshold 0.9 reads argument F1 **`0.3197`** (precision `0.732`, recall `0.205`). That operating point is not the per-head row above.

`eb25b` and `eb26a` must be scored on the `eb24a`/`eb25b` test, with menu, threshold, and support written beside the F1. If that test's argument support is not 26,768, the comparison to `eb22g`/`eb23a` is void and the table must say so.

Other `eb23a` per-head mixed-test heads: `entity` **`0.5237`**, `relation` **`0.3243`**, `classification` **`0.8835`**, `structure` **`0.2731`**, `event_cluster` **`0.6617`**, `event_cluster_argument` **`0.3734`**, `event` **`0.6194`**, `overall` **`0.5659`**.

---

## 8. Placeholders: `eb25b` and `eb26a`

Fill these when training finishes. Leave a cell blank rather than copy a validation number into a test row. Name the menu, the threshold, the document count, and the argument support.

### 8.1 `eb25b`

Author statement, 2026-12-26: `eb25b` was better than `eb25a`. `eb25a` grew the test set, so that comparison is qualitative until both models are scored on one shared test.

| Field | Value |
|---|---|
| Hub repo | `[EB25B_HUB_REPO]` |
| Commit | `[EB25B_COMMIT]` |
| Blind-test documents | `[EB25B_TEST_DOCS]` |
| Menu | `[EB25B_MENU]` |
| Thresholds | `[EB25B_THRESHOLDS]` |
| `event_type` strict micro-F1 (gold-menu P=1.0) | `[EB25B_EVENT_TYPE_F1]` |
| `event_trigger` strict micro-F1 | `[EB25B_EVENT_TRIGGER_F1]` |
| `event_argument` strict micro-F1 | `[EB25B_EVENT_ARGUMENT_F1]` |
| `event_argument` relaxed micro-F1 | `[EB25B_EVENT_ARGUMENT_RELAXED_F1]` |
| `event_argument` fair micro-F1 | `[EB25B_EVENT_ARGUMENT_FAIR_F1]` |
| `event_argument` support | `[EB25B_EVENT_ARGUMENT_SUPPORT]` |
| `event_cluster_argument` strict micro-F1 | `[EB25B_EVENT_CLUSTER_ARGUMENT_F1]` |
| `model_schema` `event_argument` strict micro-F1 | `[EB25B_MODEL_SCHEMA_ARGUMENT_F1]` |
| Delta vs `eb25a` on a shared test | `[EB25B_MINUS_EB25A_ARGUMENT_F1]` |
| Floor | ±0.02 strict micro-F1 |

### 8.2 `eb26a`

Author statement, 2026-12-26: `eb26a` is doing better than anything previous. That claim is recorded here and is not yet a scored result.

| Field | Value |
|---|---|
| Hub repo | `[EB26A_HUB_REPO]` |
| Commit | `[EB26A_COMMIT]` |
| Blind-test documents | `[EB26A_TEST_DOCS]` |
| Menu | `[EB26A_MENU]` |
| Thresholds | `[EB26A_THRESHOLDS]` |
| `event_type` strict micro-F1 (gold-menu P=1.0) | `[EB26A_EVENT_TYPE_F1]` |
| `event_trigger` strict micro-F1 | `[EB26A_EVENT_TRIGGER_F1]` |
| `event_argument` strict micro-F1 | `[EB26A_EVENT_ARGUMENT_F1]` |
| `event_argument` relaxed micro-F1 | `[EB26A_EVENT_ARGUMENT_RELAXED_F1]` |
| `event_argument` fair micro-F1 | `[EB26A_EVENT_ARGUMENT_FAIR_F1]` |
| `event_argument` support | `[EB26A_EVENT_ARGUMENT_SUPPORT]` |
| `event_cluster_argument` strict micro-F1 | `[EB26A_EVENT_CLUSTER_ARGUMENT_F1]` |
| `model_schema` `event_argument` strict micro-F1 | `[EB26A_MODEL_SCHEMA_ARGUMENT_F1]` |
| Delta vs `eb25b` on the shared test | `[EB26A_MINUS_EB25B_ARGUMENT_F1]` |
| Treatment-gate proof (`span_content`, `between`, `struct_geom`) | `[EB26A_TREATMENT_GATE]` |
| Floor | ±0.02 strict micro-F1 |

`eb26a` holds out `#5` (`record_role_seed_from_entities`, `record_role_entity_compat`) and `#3` (ontology descriptions). A later joint entity+event fine-tune is the place for `#5`.

---

## 9. Downstream use

The EKF/MHT tracker consumes document-level event records. Zero-shot `eb22g` passes Gate 1 (86.7% of Helene windows have a trigger and an argument at 0.10) and fails Gate 2. Without casualty fine-tuning it leaves 95–100% of `Location` fields empty and binds non-casualty numbers. `EventContainer` on the shipped `casualty-multilingual` extractor moved Helene pooled RMSE from **`97.24`** to **`29.68`** deaths. `gate4` and `casualty-ml` remain untrained on `eb23a`. Forecasting starts after a scored state history exists; nothing has been forecast.

---

## 10. Open items

- Fill §8 when `eb25b` and `eb26a` publish.
- Train `eb24a` if a same-mix comparison to `eb23a` on the two coref axes is still wanted. The later bases already carry `expand_argument_coref: false`.
- Enable `#5` at joint entity+event fine-tune time.
- Measure BCE versus decoded F1 on a frozen `eb23a` event fine-tune before any RL arm.
- Retrain `gate4` and `casualty-ml` on the current event base.
- Score the 2026-12-19 CASIE and WikiEvents replication checkpoints; the Hub repos hold epoch weights and no `test_metrics.json`.

---

## 11. References

### Methods and models

- Zaratiana, U., Pasternak, G., Boyd, O., Hurn-Maloney, G., Lewis, A. (2025). *GLiNER2: Schema-Driven Multi-Task Learning for Structured Information Extraction.* EMNLP 2025 System Demonstrations, pp. 130–140. https://aclanthology.org/2025.emnlp-demos.10/
- Zaratiana, U., Tomeh, N., Holat, P., Charnois, T. (2024). *GLiNER: Generalist Model for Named Entity Recognition using Bidirectional Transformer.* NAACL. https://aclanthology.org/2024.naacl-long.300/
- Marone, M., Weller, O., Fleshman, W., Yang, E., Lawrie, D., Van Durme, B. (2025). *mmBERT: A Modern Multilingual Encoder with Annealed Language Learning.* arXiv:2509.06888. https://arxiv.org/abs/2509.06888
- Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., Gallagher, A., Biswas, R., Ladhak, F., Aarsen, T., Cooper, N., Adams, G., Howard, J., Poli, I. (2025). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT). ACL. https://aclanthology.org/2025.acl-long.127/
- He, P., Gao, J., Chen, W. (2021). *DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing.* arXiv:2111.09543. https://arxiv.org/abs/2111.09543
- Lin, Y., Ji, H., Huang, F., Wu, L. (2020). *A Joint Neural Model for Information Extraction with Global Features* (OneIE). ACL. https://aclanthology.org/2020.acl-main.713/
- Ortmann, K. (2022). *Fine-Grained Error Analysis and Fair Evaluation of Labeled Spans.* LREC. https://aclanthology.org/2022.lrec-1.150/
- Dozat, T., Manning, C. D. (2017). *Deep Biaffine Attention for Neural Dependency Parsing.* ICLR. https://openreview.net/forum?id=Hk95PK9le
- Lee, K., He, L., Lewis, M., Zettlemoyer, L. (2017). *End-to-end Neural Coreference Resolution.* EMNLP. https://aclanthology.org/D17-1018/
- Kuhn, H. W. (1955). *The Hungarian Method for the Assignment Problem.* Naval Research Logistics Quarterly, 2(1–2), 83–97.
- Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A., Zagoruyko, S. (2020). *End-to-End Object Detection with Transformers* (DETR). ECCV. https://arxiv.org/abs/2005.12872
- Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems.* Journal of Basic Engineering, 82(1), 35–45.
- Gao, J., Zhao, H., Wang, W., Yu, C., Xu, R. (2024). *EventRL: Enhancing Event Extraction with Outcome Supervision for Large Language Models.* arXiv:2402.11430. https://arxiv.org/abs/2402.11430. Cited in `EVENT_OUTCOME_RL.md`. The arm is unbuilt.
- Bogdanov, S., Constantin, A., Bernard, T., Crabbé, B., Bernard, E. (2024). *NuNER: Entity Recognition Encoder Pre-training via LLM-Annotated Data.* EMNLP. https://aclanthology.org/2024.emnlp-main.660/
- Zhou, W., Zhang, S., Gu, Y., Chen, M., Poon, H. (2024). *UniversalNER: Targeted Distillation from Large Language Models for Open Named Entity Recognition.* ICLR. https://arxiv.org/abs/2308.03279

### Datasets

- Walker, C., Strassel, S., Medero, J., Maeda, K. (2006). *ACE 2005 Multilingual Training Corpus.* LDC2006T06.
- Li, S., Ji, H., Han, J. (2021). *Document-Level Event Argument Extraction by Conditional Generation* (WikiEvents). NAACL. https://aclanthology.org/2021.naacl-main.65/
- Ebner, S., Xia, P., Culkin, R., Rawlins, K., Van Durme, B. (2020). *Multi-Sentence Argument Linking* (RAMS). ACL. https://aclanthology.org/2020.acl-main.718/
- Wang, X., Wang, Z., Han, X., Jiang, W., Han, R., Liu, Z., Li, J., Li, P., Lin, Y., Zhou, J. (2020). *MAVEN: A Massive General Domain Event Detection Dataset.* EMNLP. https://aclanthology.org/2020.emnlp-main.129/
- Satyapanich, T., Ferraro, F., Finin, T. (2020). *CASIE: Extracting Cybersecurity Event Information from Text.* AAAI, 34(05), 8749–8757. https://doi.org/10.1609/aaai.v34i05.6401
- Zhu, M., Xu, Z., Zeng, K., Xiao, K., Wang, M., Ke, W., Huang, H. (2024). *CMNEE: A Large-Scale Document-Level Event Extraction Dataset based on Open-Source Chinese Military News.* LREC-COLING. https://aclanthology.org/2024.lrec-main.299/
- Tong, M., Xu, B., Wang, S., Han, M., Cao, Y., Zhu, J., Chen, S., Hou, L., Li, J. (2022). *DocEE: A Large-Scale and Fine-grained Benchmark for Document-level Event Extraction.* NAACL. https://aclanthology.org/2022.naacl-main.291/
- Li, X., Li, F., Pan, L., Chen, Y., Peng, W., Wang, Q., Lyu, Y., Zhu, Y. (2020). *DuEE: A Large-Scale Dataset for Chinese Event Extraction in Real-World Scenarios.* NLPCC, LNCS 12431, 534–545. https://doi.org/10.1007/978-3-030-60457-8_44
- Zheng, S., Cao, W., Xu, W., Bian, J. (2019). *Doc2EDAG: An End-to-End Document-level Framework for Chinese Financial Event Extraction* (ChFinAnn). EMNLP-IJCNLP. https://aclanthology.org/D19-1032/
- Chen, Y., Zhou, T., Li, S., Zhao, J. (2025). *A dataset for document level Chinese financial event extraction* (DocFEE). Scientific Data. https://doi.org/10.1038/s41597-025-05083-9
- Jarrar, M., Khalilia, M., Ghanem, S. (2022). *Wojood: Nested Arabic Named Entity Corpus and Recognition using BERT.* LREC. https://aclanthology.org/2022.lrec-1.387/
- Aljabari, A., Duaibes, L., Jarrar, M., Khalilia, M. (2024). *Event-Arguments Extraction Corpus and Modeling using BERT for Arabic* (Wojood Hadath). ArabicNLP. https://aclanthology.org/2024.arabicnlp-1.26/. Inside-trigger share measured in `ARGUMENT_INSIDE_TRIGGER.md`.
- Nguyen, T.-N., Tran, T.-B., Luu, T.-N., Nguyen, T. H., Nguyen, K.-H. (2024). *BKEE: Pioneering Event Extraction in the Vietnamese Language.* LREC-COLING. https://aclanthology.org/2024.lrec-main.217/. Trained with `segmented:vi` as `bkee-eb23a`.
- Tan, Q., Xu, L., Bing, L., Ng, H. T., Aljunied, S. M. (2022). *Revisiting DocRED — Addressing the False Negative Problem in Relation Extraction* (Re-DocRED). EMNLP. https://aclanthology.org/2022.emnlp-main.580/
- Yao, Y., Ye, D., Li, P., Han, X., Lin, Y., Liu, Z., Liu, Z., Huang, L., Zhou, J., Sun, M. (2019). *DocRED: A Large-Scale Document-Level Relation Extraction Dataset.* ACL. https://aclanthology.org/P19-1074/
- Luan, Y., He, L., Ostendorf, M., Hajishirzi, H. (2018). *Multi-Task Identification of Entities, Relations, and Coreference for Scientific Knowledge Graph Construction* (SciERC). EMNLP. https://aclanthology.org/D18-1360/
- Luo, L., Lai, P.-T., Wei, C.-H., Arighi, C. N., Lu, Z. (2022). *BioRED: A Rich Biomedical Relation Extraction Dataset.* Briefings in Bioinformatics, 23(5), bbac282. https://doi.org/10.1093/bib/bbac282
- Park, S., Moon, J., Kim, S., Cho, W. I., Han, J., Park, J., Song, C., Kim, J., Song, Y., Oh, T., Lee, J., Oh, J., Lyu, S., Jeong, Y., Lee, I., Seo, S., Lee, D., Kim, H., Lee, M., Jang, S., Do, S., Kim, S., Lim, K., Lee, J., Park, K., Shin, J., Kim, S., Park, L., Oh, A., Ha, J.-W., Cho, K. (2021). *KLUE: Korean Language Understanding Evaluation.* NeurIPS Datasets and Benchmarks. https://arxiv.org/abs/2105.09680
- Adelani, D. I., et al. (2022). *MasakhaNER 2.0.* EMNLP. https://aclanthology.org/2022.emnlp-main.298/
- Adelani, D. I., et al. (2023). *MasakhaNEWS.* IJCNLP-AACL. https://aclanthology.org/2023.ijcnlp-main.10/
- Raffel, C., et al. (2020). *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (C4 / CC-News source family). JMLR.
- Event Detection Dataset (Mendeley). English trigger-only economic news. https://data.mendeley.com/datasets/7d54rvzxkr/1

### Programme records

- `PAPER_0_FOUNDATION.md` — span substrate, head-init finding, data-integrity audit.
- `JOINT_IE_SCALING.md` — 137K boundary scaling curve and joint decode.
- `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md` — record head, junction, coreference, starvation fixes.
- `EVENT_LINE.md` — line-3 risk register and diagnostic trail.
- `JUNCTION_LAYER_SPEC.md` — junction, EV35/EV36 flags.
- `EVENT_ARGUMENT_DIAGNOSIS.md` — type-pooling diagnosis.
- `ARGUMENT_INSIDE_TRIGGER.md` — containment shares.
- `ARGUMENT_MENTION_COREF.md` — mention-coref path.
- `COREF_DATA_SOURCES.md` — coref corpora and licenses.
- `LIFE_OF_A_SAMPLE.md` — one training record through the collator and losses.
- `EKF_MHT_DESIGN.md` — tracker that consumes event records.
- `EXPERIMENT_CATALOG.md` — every run, newest first, with cost.
- `MODEL_LINEAGE.md` — config lineage.
- `RESEARCH_PROGRAM.md` — programme map.

---

## 12. Code map

| Mechanism | Implementation | Config |
|---|---|---|
| Trigger-seeded records | `gliner2/models/boundary/records.py` | `event_records: true` |
| Junction + column loss | `records.py` `_assign_logits`, `_column_loss` | `record_link_mode: junction` |
| Coreferent ownership | `records.py` `compute_group_loss` | `record_coreferent_ownership: true` |
| Trigger / entity links | `TriggerLink`, `EntityCorefLink` | `record_coref_link`, `entity_coref_link` |
| Split pair / role losses | `losses.py`, `_list_field_bce` | `pair_split_reduction: true` |
| Bare-space strip | `SchemaTransformer._tokenize_word` | `strip_bare_space_subword: true` |
| Argument-coref expansion | `gliner2/processing/argument_coref.py` | `expand_argument_coref` |
| Span content / between / geom | record head + `LinkJunction` | `record_candidate_span_content`, `record_link_between_context`, `record_link_structural_geom` |
| Entity-to-role | `RoleEntityCompat` | `record_role_seed_from_entities`, `record_role_entity_compat` |
| Bases | `tools/train/config/base/eb23a.yaml` … `eb26a.yaml` | generated by `make_eb2*_config.py` where noted |
