# The tools catalog

Every executable under `tools/` — **440 scripts** in the catalogued directories, plus 13 instruments kept beside the papers, 2 annotation helpers, and 1 generated label map — and what each one is for (updated **2026-12-24**: converters and launchers added after 2026-11-05, including `format_metrics.py`, `build_balanced_mix.py`, `restore_cmnee_coref.py`, `event_container.py`, `eb23a_launch.sh`, `eb24a_launch.sh`, `eb25b_balanced_launch.sh`, and `ev35_ab_launch.sh`). Compiled
2026-09-22 from the tools' own docstrings; the 49 scripts added since were catalogued
2026-10-05, including the new `tools/derive`, 24 more on 2026-10-14, 18 more on 2026-10-17 (coreference, menu poison, common menus), 36 on 2026-10-24 (the eb22c trace era), 8 on 2026-11-04 (`eb22e`–`eb22g`), and the post-`eb22g` tools on 2026-12-24.

**How to read it.** The tools divide into two kinds, and the division matters more than the
directory they live in:

- **Instruments** MEASURE something and are allowed to refuse. They exist because this
  programme's expensive mistakes have almost all been *silent* — supervision that trained
  nothing, a gate that could not fail, a delta inside a noise floor nobody quoted.
  Section 1 lists them by the question they answer, not by filename.
- **Production tools** build, convert, repair, publish or launch. Sections 2–7.

Everything runs through `uv`:

```bash
uv run python tools/<dir>/<tool>.py --help
```

**Two standing rules this catalog exists to serve.** A gate must be able to FAIL — before
trusting any check, ask what it would print if the thing it guards were broken. And a delta
is not a result without a noise floor beside it. Measured floors:
`event_argument` seed sd **0.0009–0.0020**, `entity` **0.0139**, relations **±0.041**.

| directory | scripts | what lives there |
|---|---:|---|
| [`tools/data`](#2-toolsdata--corpus-construction) | 150 | converters, annotators, repairs, label space, Hub mirrors |
| [`tools/train`](#3-toolstrain--training-probing-scoring) | 120 | training, probes, sweeps, scoring, model cards |
| [`tools/ekf_showcase`](#5-toolsekf_showcase--textnormaltracking) | 56 | the disaster-tracking research line end to end |
| [`tools/lambda`](#4-toolslambda--gpu-runs-that-stop-themselves) | 88 | GPU runs that provision, publish and terminate |
| [`tools/derive`](#3a-toolsderive--derive-a-fine-tuning-config-from-measurement) | 8 | measure a corpus against a base and write the config |
| [`tools/data/synthetic`](#21-toolsdatasynthetic) | 8 | LLM generation of base-training data |
| [`tools/prototypes`](#6-toolsprototypes--architecture-spikes) | 7 | architecture spikes on toy harnesses |
| [`tools`](#7-tools-root) | 3 | inference CLI and import-surface diffing |

Counted at each directory's top level (`tools/train/pr_sweep_results/pr_sweep.py` is in
`tools/train`); together they make the 440. `tools/data/annotation/` (2), `tools/events_working_papers/` (13), and `tools/train/config/labels/pile_phrase_to_entity.py` sit beside those directories.

---

## 1. Instruments — the things that measure

### 1a. Does the gold actually reach the model?

**`tools/train/probe_anchor_gate.py`** — the share of gold records that train NOTHING because the model never proposed their anchor. `compute_group_loss` resolves the gold anchor against the model's OWN candidate spans and skips the record on a miss; events anchor on the TRIGGER, so a missed trigger discards that instance's entire argument supervision. Refuses to report if the gate was never reached.

| instrument | the question, and what it found |
|---|---|
| `data/measure_surface_alignment.py` | **How much gold never aligns, and why.** A mention is supervision only if its surface aligns to the TOKENIZED text; a miss decodes to `(-1,-1)` and is skipped with no error. `surface in text` is the WRONG test — on docee it says 100.00% where the real path says 99.19%. Mix-wide **1.34%** never aligns; worst `bio_ner_relations` **4.77%**. Splits the loss by what would fix it: EXTENDABLE (repair), SUBTOKEN (**never** repair — changes the referent), RUNON, TOKENIZATION, ABSTRACTIVE. `--fail-over` gates a launch. |
| `train/probe_absent_queries.py` | **How many queries carry no gold** — the positive class of `abstention_loss`. Its headline `0` was once a hardcoded print; it now measures from `targets.mention_mask` and reads **0.19%** (2 of 1,079), concentrated in chfinann. |
| `data/audit_corpora.py` | Structural validity over every corpus in `data/`. STRUCT flags any structure with no `record_metadata` — which is silently undecodable on the boundary path. |
| `data/check_leakage.py` | Does any corpus share input text with another, or across its own splits? The standing contamination gate. |
| `data/near_dup_eval.py` | **Near-duplicates exact-match dedup misses**: eval docs whose 8-word shingles sit >= `--threshold` (0.2) inside one training doc or an earlier eval split. Found WikiEvents test #10 92% inside a train doc (exact dedup: 0). False-fires on shared footers (DocEE's ABC footer). `dedupe_splits.py --near-dup` acts on it. |
| `data/event_multiplicity.py` | Prices event-instance multiplicity against the KEY a decoder uses to address instances — the quantitative case for `event_records`. |
| `train/size_gold_capacity.py` | Sizes `max_gold_per_query` from a config's OWN corpora, rather than a default that silently truncates. |
| `train/trace_sample_life.py` | **The life of one training sample**: every stage on the REAL pipeline, printed, ending in its gradient. The trace behind `events_working_papers/LIFE_OF_A_SAMPLE.md`. |
| `train/measure_record_supervision.py` | How many trigger candidates the record head actually SUPERVISES, counted on real training batches. |
| `train/trace_anchor_raise.py` | Reproduces a record-spec raise on the REAL data path with no GPU and no training (eb17-best and its smoke both died in a DataLoader worker). |
| `data/measure_event_normalisation.py` | Is the event gold trigger-keyed or event-keyed? The two measurements that price design C (normalised events). |
| `data/trace_absent_event_negatives.py` | Traces absent-event negatives exactly as training injects them and tests whether "absent" is true; `data/adjudicate_absent_events.py` has Claude adjudicate a RANDOM sample of them. |
| `data/measure_target_structure.py` | **What does each corpus ask the model to learn?** Per event and relation corpus in a config, through the real collator: argument inflation (each occurrence a separate required list-role value), same-type pairing load and shared arguments, relation pair inflation `all` vs `nearest`, pairing ambiguity, null-like labels. Prints the TRAINING_DATA.md section "Target structure of event and relation corpora". Complements `measure_occurrence_ambiguity.py` (raw placements) with the collated targets. |
| `data/measure_occurrence_ambiguity.py` | Per event corpus: how many places training marks each gold trigger/argument string (every occurrence, `latent_all`), events per document and document length -- why whole-document event loss falls more slowly (`EVENT_ARGUMENT_DIAGNOSIS.md` s4l, TODO #26). |
| `data/measure_casualty_gold_coverage.py` | Per paragraph of casualty_docee: covered by gold, and if not, why (collision vs unique toll). `data/trace_casualty_gold_gap.py` traces each paragraph to its source snippet's ground truth -- the root cause that `rebuild_casualty_docee.py` fixed. |
| `data/measure_argument_inside_trigger.py` | How many gold event arguments sit inside a gold trigger of the same event. The measurement behind `ARGUMENT_INSIDE_TRIGGER.md` and the Wojood Hadath geometry A/B. |
| `data/audit_ace2005_documents.py` | Reconstruct ACE 2005 splits locally and audit them without training. `_ace_boundaries.py`, `_ace_offsets.py`, and `_ace_quarantine.py` are the text-free helpers. |
| `train/probe_supervision_gate.py` | How much event ARGUMENT supervision is dropped because the trigger was not proposed. The later form of `probe_anchor_gate.py`; dropped share 0.0% after record-anchor gold always injects. |
| `train/probe_absent_anchors.py` | Do ABSENT event types reach the trigger gate as negatives in real training batches? |
| `train/trace_life_mps.py` | One WikiEvents document through the real training path on MPS, gold injection 1.0 vs 0.0. |

### 1b. Will this config train at all? (pre-launch gates)

| instrument | what it refuses |
|---|---|
| `train/check_corpora_fetchable.py` | A box whose config names a corpus the box cannot fetch. |
| `train/check_label_menus.py` | A config whose classification MENUS disagree between corpora. Resolves files through the trainer's own `_split_files`/`_event_split`, so `event_files`-only corpora are scanned. **Caveat printed by the tool:** it reads the LOCAL tree, and a fresh box fetches from HF — eb17-best trained docee at 59 labels against 60 elsewhere while this gate read 60/60/60 on disk. |
| `train/check_hf_write.py` | A run that would spend hours earning something it cannot push. Only a real upload proves write access. |
| `data/check_augment_alignment.py` | An augmentation that changed the gold. |
| `data/check_gate_corpus.py` | A gate corpus separable WITHOUT reading the words. |
| `train/check_roles4_pair.py` | Option 4 retest pair is not comparable (train file, output dir, experiment name, and partial_annotation corpus name are the only allowed diffs). |

### 1c. What is the model actually doing?

| probe | the question |
|---|---|
| `train/probe_records.py` | Instance separation, value binding, and field FILL, scored separately. |
| `train/probe_event_multiinstance.py` | Does this checkpoint emit more than one event instance of the same type per document? |
| `train/probe_event_type_fp.py` | Event-type FALSE POSITIVES, which the blind test cannot see. |
| `train/probe_argument_recall.py` | Is low argument recall undertraining, or a missing mechanism? |
| `train/probe_beam_disagreement.py` | Is the joint beam INERT, or a coin flip? |
| `train/probe_task_losses.py` | Where the boundary loss actually goes, per task. |
| `train/probe_query_negatives.py` | Is there a query-axis hard negative to mine, or would a loss have nothing to bite on? |
| `train/probe_predicted_entity_types.py` | Does the model's OWN predicted type carry signal about argument correctness? |
| `train/cuda_attn_probe.py` | What attention path actually loads on CUDA, and does it produce NaN. |
| `train/debug_shared_pool_nan.py` | Localizes the non-finite that kills `candidate_pool: shared`. |
| `train/probe_trigger_misses.py` | **Where do gold triggers go missing?** Every gold trigger split into found / below the gate / wrong type / never decoded, per corpus and language, on train.py's own validation list. |
| `train/trace_argument_evidence.py` | Do a trigger's ARGUMENTS vouch for it? Argument evidence of gold vs false trigger candidates ("the King of Sweden"). Measured ~0.5 AUC on eb18, which put the existence head on hold. |
| `train/probe_event_density_filter.py` | Does a per-type Gaussian / GMM on event-instance features beat a trigger-confidence threshold at matched recall? Fit on train, pick on val, test only with `--score-test`. |
| `train/measure_assign_decomposition.py` | Is trigger -> argument assignment a JUNCTION or ROLE FIT? Splits the assign logit into P (pair) + R (role); per-column and per-row AUCs. Found role fit with a weak join (per-column 0.631 on eb18), which motivated the junction layer. |
| `train/measure_junction_det.py` | **Is the junction overfitting?** Ownership (per-column AUC, top-1) and the DET of the argument gate (scorer and decode views), TRAIN vs VAL per corpus family, on any checkpoint. See `METRICS.md`, "Trigger -> argument link diagnostics". |
| `train/measure_argument_key_gap.py` | Where does argument recall live? The same predictions scored WITH and WITHOUT the trigger key (`--classify` splits wrong-trigger arguments into boundary / sibling / false trigger). |
| `train/probe_candidate_coverage.py` | Why emission stops scaling with the window: gold COVERAGE by candidates under `candidate_budget`. |
| `train/probe_object_score_separation.py` | Does the object score already separate good instances from spurious ones? `train/reconcile_trigger_ratio.py` explains why this probe and the blind test disagree (0.96:1 vs 3.78:1). |
| `train/reliability_curve.py` | Is the model under-confident, or is a low threshold genuinely trading precision away? The question a threshold sweep cannot answer. |
| `train/measure_gradient_shares.py` | Which loss terms drive the update: gradient share per term on real training micro-batches. |
| `train/measure_absent_dilution.py` | How much ABSENT queries dilute the boundary loss, on real training batches with no model. Its `load_records(split=)` is the shared sampler the other measure tools use. |
| `train/measure_pos_neg_ratio.py` | The per-task negative:positive ratio the boundary BCE actually sees, before anyone sets `pos_weight`. |
| `train/eval_decode_pooling.py` | Decode-time pooling of same-type instances on boundary-variant triggers, rescored. Tested 2026-10-04: NEGATIVE (F1 -0.001 to -0.004). |
| `train/probe_label_order.py` | **Does the model read LABELS or their POSITION?** Same model, records and widened menu; only one dimension's label order changes (`--dimension entities|events|relations`). Found the entity position leak: 0.000 absent-first vs 0.646 gold-first (MENU_SPEC s9). |
| `train/measure_coref_separability.py` | Baseline for coreference: do trigger-instance states separate coreferent mention pairs from DIFFERENT same-type events? |
| `train/overfit_relations.py` | **Can the relation head fit a FEW training records?** Trains a checkpoint on N relation records of one corpus through the real dataset/negatives/collator/loss and decodes them every K steps; logs gold vs positive-labelled pairs and pos/neg logits. `--relation-gold-pairs`, `--labels-file`, `--relation-biaffine` (diagnostic: zero-init biaffine scorer on a warm checkpoint). Found eb21's relation head could not fit inflated labels; nearest + v4 + biaffine fixed it (TODO #40). Run on CUDA with `lambda/overfit_box.sh`. |
| `train/diagnose_checkpoint.py` | **Is a bad head unlearned or mis-thresholded?** Per-corpus strict F1 + support of ONE checkpoint on a config's VAL sources (event_files val + evaluated corpora), at a threshold grid; gold menu, global decode. Runs anywhere the checkpoint is (`--device cuda`). |
| `train/overfit_events.py` | **Can the event record head fit 64 training records, and does a loss change move F1?** Runs control vs treatment arms (`--legacy-role-loss`, `--remove-events-prob`, `--head-override`) on N event records (`casie_off`, `cmnee_ner_off`) and scores every K steps with `is_training=False` (gold injection off) at `@0.5 / @0.3 / @0.1`, logging `pair_loss`, `record_field_loss`, `gold_role_n`, and `gold_role_p_median`. Run on CUDA with `lambda/overfit_launch.sh` (`PRESET=events|eb22g`). |
| `train/probe_role_candidates.py` | **Paired role-candidate reachability and assignment probability probe (2026-11-03).** Collates each batch ONCE and runs two forwards on the identical gold role fillers — scheduled gold injection (`p_inj(t)`) vs `0.0` injection (inference) — splitting fillers into `candidate`, `not_in_pool`, `trigger_not_proposed`, and `trigger_not_seeded`, and reporting median/mean assignment probability and share `>= 0.1 / >= 0.5`. |
| `train/menu_poison_check.py` | **Which menu labels POISON the rest?** Runs a checkpoint on VAL under the gold menu, the full menu, and the full menu minus each event role / type (`--entities`: each entity label), counting events fired AND exact type+trigger hits; suspects are confirmed greedily so side effects drop out. Found CASIE's `Damage_Amount` (menu 0 -> 32 hits vs gold 27). Examples: `train/INFER.md` "Common menus and poison labels". |
| `train/probe_poison_mechanism.py` | **Where does a poison label act?** Trigger max p per event type under menu variants (role removed / original / one role added), and `--swap`: text states of one arm with query states of the other. Found the trigger QUERY of the listing type, not the text. |
| `train/probe_menu_axes.py` | Which menu AXIS silences events: per-doc menus varying one axis at a time (extra types, extra entities, role order, extra roles, one role). The probe that isolated `Damage_Amount`. |
| `train/coref_readout.py` | Entity-coreference readout: pair AUC of a checkpoint's mention link on VAL docs, beside string match and cosine, per corpus (pronoun pairs separately). |
| `train/measure_link_by_task.py` | Which TASKS does the junction's column loss train? Counted per task type on real training batches. |
| `train/probe_anchor_field.py` | What does the ANCHOR field's own assignment row cost the record head? |
| `train/probe_argument_misses.py` | Where do gold arguments go on a checkpoint's own validation sets: found, wrong trigger, never decoded. |
| `train/probe_argument_duplicates.py` | Compare repeated-argument policies on saved validation predictions, without changing inference. |
| `train/score_argument_coref.py` | Score argument-to-cluster links. Not a training head and does not move head-min F1. |
| `train/coref_threshold.py` | Pick the entity-coref cut-off on VAL, then score the blind test ONCE at it. Mentions are the gold mentions of the `*_coref_llm` eval files. |

### 1d. Measure the ceiling BEFORE spending on the treatment

| instrument | what it prices |
|---|---|
| `train/measure_margin_ceiling.py` | How much the typed margin could move at all. Refuted the Option-2 arm before it was bought. |
| `train/measure_logit_scale.py` | Per-corpus listwise logit scale, and the typed margin's `k`. |
| `train/measure_corpus_familiarity.py` | How well the BASE encoder already knows each corpus's (language, domain) cell. |
| `train/base_model_perplexity.py` | Per-language pseudo-perplexity, before committing supervised data. |
| `train/score_gist_guides.py` | Can any available guide tell "33 killed" from "10,000 evacuated"? |
| `ekf_showcase/span_giou_headroom.py` | Does a GIoU-shaped span target have anything to bite on? (Measured: essentially not.) |
| `ekf_showcase/reject_headroom.py` | Can a LEARNED reject beat the ratio gate? Separability first, build second. |
| `data/gate_purity_curve.py` | What purity the gate can deliver on a pool, and what it costs. |

### 1e. Is the delta real?

| instrument | what it enforces |
|---|---|
| `train/compare_runs.py` | Two runs' test metrics **with the noise floor made explicit**. |
| `train/coref_auc_floor.py` | Document-bootstrap noise floor for `coref_readout`'s pair AUC, PAIRED across arms (same gold mentions, same pairs); CIs for named contrasts. corefC's news gain +0.127 [+0.088, +0.179]. |
| `train/compare_capabilities.py` | Per-capability diff between two blind-test metric files. |
| `train/sweep_record_thresholds.py` | The record head across its own decode thresholds. |
| `train/sweep_preservation.py` | Several checkpoints on ONE held-out set, each at its own best threshold. |
| `train/sweep_entity_typed_arguments.py` | Can predicted entity types improve argument precision? |
| `data/compare_label_distributions.py` | Generated corpora against a real-text reference. |
| `data/compare_annotators.py` | Agreement between two annotators (or two runs) on the SAME documents -- the annotation noise floor -- and the real price of one batch. |
| `train/sweep_menu_threshold.py` | A checkpoint's decision threshold picked under an application MENU on val, the blind test scored ONCE; `--threshold T --test-menus ...` scores a menu-size ladder. |
| `train/sweep_record_anchor_threshold.py` | Sweeps the RECORD decode gates on VALIDATION; records decode at their own gates, not the span threshold. |
| `train/pr_sweep_results/pr_sweep.py` | Precision / recall over a threshold grid for eb17-best: pooled, CASIE val and CMNEE val separately. Results beside it. |

---

## 2. `tools/data` — corpus construction

**55 converters** (`convert_*.py`), one per source corpus: ace2005, amwal, arbanking77, bio_ner_relations,
biomed_ner, biored, bkee, casie, chfinann, cmnee, collection3, corefud (any CorefUD CoNLL-U corpus, e.g. GUM, LitBank), docee, docfee, docred, duee, events_biotech,
factrueval, finer_ord, gap (GAP pronoun coreference), gliclass_logic, gliner_multilingual, hf_token_ner, hiner, indee, klue, knowledgator_gliner,
masakhaner, masakhanews, maven, mee, mendeley_ed, mtl_bio, naamapadam, ner_uk, nerel, nuner, paraloq_json,
phoner_covid, pile_ner_definition, professorbob_re, pubmed_abstracts_ner, rams, redocred, runne,
scientific_text, scierc, sentence_rex, stockmark_ner, text2json, thainer, vietnamese_ecommerce_ner, wikievents, wojood, wojood_hadath.
`run_all_converters.sh` runs every one except ACE 2005 (licence).
`adapt_ace2005_office.py` converts the office ACE 2005 JSON into the same records.

> **Converter rule.** Every record write goes through `_split.dumps_record` — NFKC plus
> stray line-separator stripping — never raw `json.dumps`. Shared helpers: `_split.py`
> (partitioning), `_stratify.py` (greedy multi-label stratified split), `_mention_filter.py`.

**Builders** — `build_gate_corpus.py` (all text real), `build_negative_pools.py` (the labels
a document must learn to reject), `build_role_type_map.py`, `build_turkish_pool.py`,
`build_turkish_candidates.py`, `build_turkish_eval.py`, `build_chinese_candidates.py`, `build_zh_general_pool.py`,
`build_english_casualty_candidates.py`, `build_duplicate_control.py`,
`build_balanced_mix.py` (label-balanced copy of a training mix, capped per language x label),
`build_cmnee_ner_off.py` (rebuild CMNEE offset train from raw gold and the deduplicated partial NER split).

**Annotators (paid, Haiku)** — `annotate_casualty.py`, `annotate_gate.py`,
`annotate_event_type.py`, `annotate_event_entities.py`, `annotate_entities_zh.py`,
`annotate_long_news.py`, `annotate_multitask.py`. Coreference: `annotate_coref.py` (buys entity coref clusters over NUMBERED candidate mentions, batch + recover + voted eval draws; the `*_coref_llm` corpora) and `coref_llm_pilot.py` (its pilot: can an LLM cluster news mentions well enough to train the link on).
Russian CC-News: `annotate_ru_ccnews.py` (Grok 4.7, five tasks then coref; labels stay English).
Shared prompt rules live in `annotation/` (`__init__.py` loads the bytes between the markers in `GUIDELINES.md`; `notice.py` is the copyright line on annotated records); `annotation_notice.py` in `train/` reads the notice cards.

**Repairs** — `repair_turkish_surfaces.py` (lemmatised gold, **refusing unsafe repairs**),
`repair_casualty_anchors.py`, `repair_contradicted_negatives.py`, `dedupe_splits.py` (`--near-dup T` also drops train docs containing a later split's doc), `add_coref_clusters.py` (adds gold `coref_clusters` IN PLACE, every other byte unchanged),
`stamp_record_metadata.py`, `stamp_field_cardinality.py`, `interleave_splits.py`,
`rebuild_casualty_docee.py` (v2, with the `_standalone` fix the v1 build predated),
`merge_rams_passages.py` (one record per passage; RAMS stores one event per example),
`restore_cmnee_coref.py` (restore CMNEE clusters in existing splits without repartitioning),
`add_event_type_classification.py` (one document-level event-type classification per train record),
`merge_role_entities.py` (namespaced CMNEE argument spans onto CMNEE train records).

**Slices** — `build_capped_slice.py`: a seeded slice of whole documents, capped by
event-argument gold, holding LLM-annotated data at a fixed real : synthetic ratio.

**Collectors and screens** — `fetch_cc_news.py` (real English news from `vblagoje/cc_news` for annotation),
`fetch_cc_news_ru.py` (real Russian news from Common Crawl), `split_cc_news_ru_grok47.py` (split the Grok 4.7 Russian annotation into train/val/test),
`harvest_long_ccnews.py` (the long tail the collector threw away), `screen_ccnews_candidates.py` (free regex,
then the extractor), `prefilter_pool.py` (the free numeric-toll regex before the GPU),
`normalize_gate_source.py` (one `source` value per outlet for the gate corpus's balance).

**Self-consistency gold** — `vote_annotations.py` (k runs of the SAME documents -> one voted record; a
classification is voted only across runs asked the same menu), `repair_voted_classifications.py` (re-votes
an existing voted set's classifications from its raw runs, changing nothing else).

**Derived corpora** — `augment_baseword.py` (every surface word, text and labels, reduced to its base form),
`events_to_entities.py` (trigger-only events as typed spans), `roles_to_entities.py` (event ARGUMENT roles
as an entity corpus; Option 4), `merge_entity_types.py` (purchased entity TYPES attached as a typing signal
only), `merge_turkish_event.py` (the Turkish TYPE and ENTITY passes in DocEE's shape), `prepare_docee_zh.py`
(DocEE-zh into DocEE-en's label space), `split_rams_test.py` (rams.test into val and blind-test halves).

**Streaming** — `hf_stream.py`: HuggingFace token-NER datasets into training WITHOUT disk (`data.hf_streaming`).

**Label space** — `build_unified_full.py` (in `train/`; writes `labels/unified-full.yaml` over
every TAXONOMY corpus in `data/`, the base's spellings canonical -- what eb18/eb19 use),
`build_label_maps.py` (in `train/`; the older `labels/unified.yaml`), `apply_label_map.py`,
`translate_labels.py`, `unify_docee_menus.py`, `unify_classification_labels.py`,
`split_withdrawal_collision.py`.

**Hub mirrors** — `restore_from_hf.py` rebuilds `data/` on a fresh box; `push_corpus.py`,
`push_corpus_hf.py`, `push_dir_hf.py`, `push_repaired_corpora.py`, `push_scaling_slices.py`,
`publish_when_ready.sh`, `dataset_cards.py` (dataset cards for the private Hub mirrors). All repos PRIVATE.

Shared helpers besides `_split.py`: `_span_clean.py` (map a source span through `clean_text` without moving its edges).

### 2.1 `tools/data/synthetic`

`generate.py`, `prompts.py`, `providers.py`, `schema_spec.py`, `validate.py` (strict record
construction), `cost.py` (token-and-price model), `ab_generation.sh`, `__init__.py`.

---

## 3. `tools/train` — training, probing, scoring

`train.py` (3,272 lines) is the entry point. Around it: `eval.py`, `finalize_run.py`
(re-runs the post-training tail), `save_or_die.py` (gets a checkpoint off the machine or
refuses to let it die quietly), `push_to_hub.py`, `model_card.py`, `format_metrics.py`
(print the metrics card stored with a local `./out` folder, `best/`, or a Hub id; does not load weights),
`backfill_schema.py`, `refresh_structure_metrics.py`, `update_dose_cards.py`, `precompute_guide_scores.py`,
`make_nan_probe_configs.py`, `backfill_model_config.py` (adds `label_map` +
`inference_defaults` to a checkpoint published before 2026-10-01; re-run when a sweep moves
the threshold), `build_unified_full.py` (the label map, see section 2),
`map_pile_phrases.py` (map pile phrase labels onto v4 entity labels; writes `config/labels/pile_phrase_to_entity.py`),
`annotation_notice.py` (annotation notices for corpora annotated in this project).
How to run a trained checkpoint is in [`train/INFER.md`](train/INFER.md).

**Common inference menus** -- `build_schema.py` (one app menu from corpora's TRAIN gold, for `infer.py --schema-json` and `score_predictions --menu app:`; reports val/test labels it does not offer; `--drop` removes poison labels; outputs in `train/config/schemas/`).

**A/B config generators** (write both arms from a base so they differ only where intended) -- `make_corefB_configs.py`, `make_corefC_configs.py`, `make_rolesym_configs.py` (`negative_gold_full_roles`, the menu-poison fix), `make_relneg_configs.py` (relation negatives, NEGATIVE). **Base config generators** -- `make_eb22_config.py` (eb22 option A, a warm start; crashed, superseded), `make_eb22b_config.py` (eb22 as option B: from scratch with fastino gliner2.5-multi-v1's structural relation/span flags, TODO #40 fixes), `make_eb23a_config.py` (`base/eb23a.yaml` from `base/eb22g.yaml`: `strip_bare_space_subword`, `record_field_max_tokens: 48`, `record_field_min_pair_logit: -10.0`), `make_eb24a_config.py` (`base/eb24a.yaml` from `base/eb23a.yaml`: `expand_argument_coref: false`, `record_argument_coref_copy: none`).

**Mix builders** — `build_137k_replay.py`, `build_scaling_mix.py`,
`build_joint_scaling_mix.py`, `build_warmstart_mix.py`, `build_turkish_dose_mix.py`,
`build_zh_multitask_mix.py`, `build_casualty_multilingual.py`, `build_loc_control.py`.

**Added 2026-10-24 to 2026-11-04 (the eb22c–eb22g era).** `per_head_thresholds.py` (**one decision threshold per decode head**, picked on VAL from the sweep, test scored once beside the global pick; `--picks` forces the splice gate), `probe_event_collapse.py` (follow each gold event through event inference, stage by stage, per checkpoint: where do events vanish?), `probe_role_candidates.py` (paired-collate role-candidate reachability and assignment probability under scheduled vs `0.0` gold injection), `decompose_pair_score.py` (split each gold trigger's pair logit into the pair scorer's additive parts), `gradient_conflict.py` (do entity and event supervision push the SHARED weights in opposite directions? per-group gradient cosines), `measure_negative_balance.py` (positive vs negative event queries a config's mix carries, after the real injector), `overfit_classification.py` (can the classification head fit a FEW records, and what does schema dropout cost it?), `check_train_files.py` (which TRAIN files a config resolves to on THIS machine, and the task counts), `run_logged.sh` (torchrun with everything captured to a timestamped log, detached). Config writers: `make_eb21_trace_configs.py`, `make_eb22c_config.py`, `make_eb22c_trace_config.py`, `make_eb22c_bisect_configs.py` (one-change arms from the bce trace base), `make_eb22d_config.py` (asserts the only divergence from the proven trace base), `make_eb22e_config.py` (`span_residual_zero_init: true`, `enable_rotary_endpoints: false`), `make_eb22f_config.py` (`record_drop_anchor_field_loss: true`), `make_eb22g_config.py` (`pair_split_reduction: true`, `hard_negative_keep_all_when_absent: false`, `remove_events_prob: 0.0`).

**Instruments kept beside their papers, `tools/events_working_papers/`:** `measure_coref_dist.py` (how much of TriggerLink is its scalar distance bias, per natural group; the measurement behind `coref_link_distance: mlp`), `measure_geom_share.py` (how much of the junction is the geometry channel), `junction_heldout.py` (held-out junction read on val records), `trace_relation_gold_coverage.py` (which gold relation pairs reach the relation loss, on a real batch), `cache_cls_features.py` + `cls_head_ab.py` (classifier-head A/B on frozen eb22c features: ReLU vs GELU vs fg-GEGLU), `toy_fg_geglu.py` / `toy_fg_geglu_sweep.py` / `toy_fg_geglu_sweep24.py` (the fg-GEGLU toy reads behind FG_GEGLU.md), `md2pdf.py` (render a paper to PDF), `label_style/scripts/` (`measure.py`, `review_files.py`, `squashed.py`).

Probes, sweeps, gates and measures are in [section 1](#1-instruments--the-things-that-measure).

---

## 3a. `tools/derive` — derive a fine-tuning config from measurement

Point it at a pre-split corpus and a pretrained checkpoint; it measures what a fine-tuning
config needs and writes the evidence, one run per (corpus, base) pair. `README.md` there is
the entry point. `derive_config.py` drives 7 stages (`--gpu` adds 4–6 on the VALIDATION split):
`model_probe.py` (describe a base from its config.json alone -- span vs boundary, label map),
`corpus_probe.py` (per-head gold and label measurements, composed from existing tools),
`data_health.py` (each finding with severity, evidence and the fixing command; a BLOCK stops
stage 7), `label_review.py` (the corpus's labels against what the base was trained to read),
`labels_file.py` (the base's label map plus the new corpus), `gpu_stages.py`
(reachability, zero-shot baseline, operating points), `emit_config.py` (stage 7: the config,
every value annotated with its source). `lambda/derive_config_gpu_test.sh` runs stages 1–6
on GPU against three structurally different bases.

---

## 4. `tools/lambda` — GPU runs that stop themselves

> **Every job carries three independent stops**: a `timeout` on the job
> (`JOB_TIMEOUT`, which stops `train.py` and still lets the runner publish), a detached
> hard-deadline watchdog (`HARD_DEADLINE`), and terminate on the normal path.
> `idle_guard.sh` is stop 4: the box came up and NO JOB EVER STARTED.

**Plumbing** — `launch_when_available.sh` (polls for capacity, then provisions;
**pin the card**, or an A/B silently lands on two different GPUs), `provision.sh`,
`provision_box.sh`, `bootstrap_box.sh` (proves each step), `box_run.sh`, `_publish.sh`
(retry 6× and verify against the Hub's own file list — a clean return is not proof).

**Trace-era and eb22d–eb22g runners (2026-10-20..2026-11-04)** — `trace_launch.sh` + `trace_job.sh` (single- or multi-GPU `train.py` on a config, auto-scaling `batch_size` and `gradient_accumulation_steps` to preserve effective batch 16 across 1x/2x/4x 40GB/80GB GPUs, stopped right after the eval at `STOP_STEP` / `STOP_EPOCH`, every log published; `RESUME_FROM` resumes from a Hub checkpoint through `fetch_resume_checkpoint.sh`), `eb21_traces_launch.sh` (eb21-trace + eb21-5ep-trace in parallel), `eb22d_launch.sh` (5-epoch `eb22d` base), `eb22d_epoch_read.sh` (coref-merge calibration + full val on an uploaded epoch checkpoint), `eb22e_wikievents_eval.sh` (`eb22e` on WikiEvents dev/test), `eb22g_launch.sh` (5-epoch `eb22g` base with GPU auto-scaling and live per-epoch `checkpoint-epoch-N` uploads in `event_base_run.sh`), `rescore_launch.sh` + `rescore_job.sh` (threshold-robust per-source re-score of the A/B checkpoints on an A10), `overfit_launch.sh` + `overfit_job.sh` (the overfit matrix, `PRESET=relations|cls|events|eb22g`; auto-scales to `batch_size=2, grad_accum=2` on 24 GB A10 or `batch_size=4, grad_accum=1` on 40 GB+ GPUs), `gradient_launch.sh` + `gradient_job.sh` (gradient_conflict.py on CUDA), `ddp_sync_launch.sh` + `ddp_sync_probe.sh` + `ddp_trace.py` (do multi-GPU ranks drift apart? the probe that found DDP never averaging gradients, fixed 0b21629).

**Experiment runners** — `event_base_run.sh`, `absneg_ab_launch.sh`, `roles_ab_launch.sh`,
`pool_ab.sh`, `cardinality_ab.sh`, `decode_arms.sh`, `negatives_ab.sh`,
`negatives_verdict.sh`, `dose_sweep.sh`, `dose_curve_box.sh`,
`event_threshold_sweep.sh`, `base_reference.sh`, `rescore_blind_test.sh`,
`throughput_smoke.sh`, `pool_nan_debug.sh`, `pool_fp32_probe.sh`, `score_pool.py`.

**Base runs and their smokes** — `eb18_smoke.sh`, `eb19_smoke.sh` + `eb19_smoke_launch.sh`
(the recipe from scratch before the base is bought: loss health from the progress bar, the
in-run junction gate, the label-negatives dose and in-loss negative queries, speed, memory; ANY base config:
`CFG=tools/train/config/base/eb21.yaml bash tools/lambda/eb19_smoke_launch.sh`), `eb19_launch.sh`, `eb21_launch.sh` (the eb21 base, one box, full schedule),
`eb23a_launch.sh` and `eb24a_launch.sh` (full 5-epoch base runs, auto-scaled to effective batch 16), `eb25b_balanced_launch.sh` (ONE pass over the balanced mix, 5 step evals, H100). Launchers pin `EXPECT_COMMIT`, and
`provision_box.sh` refuses a box at any other commit. Per-epoch checkpoints (`PUSH_EPOCHS=1`)
are pushed AFTER `train.py` exits, not as each epoch ends -- to read an epoch mid-run, copy it
off the box. `eb22c_launch.sh` + `scale_then_train.sh` (a 3-variant batch/checkpointing scaling check on the
box, then the full run on the fastest variant that fits; exits if none trained). `local_start_check.sh <cfg>`
is a pre-launch gate: the REAL `train.py` on the config, 3 steps on the laptop, so a config that cannot start
never buys a box. `box_status.sh` (`NAME=<instance>`) prints one status line per poll from the Lambda API and
the box's GPU, with ALERT lines for an idle billing GPU, a failure or rescue hold, and an unanswered API.

**Fast A/Bs** — `fast_ab_launch.sh` (any family: `EXP=<family> ARM=<arm>`, one box per arm,
configs `train/config/ab/<EXP>-<ARM>.yaml`), `p2fast_ab_launch.sh` (its first instance),
`ev35_ab_launch.sh` (`SERIES=ev35|ev36`, one WikiEvents or Wojood arm per box),
`roles4_launch.sh` (Option 4 cold-start pair; train file is the only difference), `eventrole_replicate_launch.sh` (CASIE and CMNEE event-type plus role replications),
`wikievents_eventcls_launch.sh` (event-type classification treatment), `wikievents_rolecls_launch.sh` (argument-role classification, no event-type classification), `wikievents_noshuffle_launch.sh` (task-group shuffle off), `wikievents_reduction_launch.sh` (classification x `loss_reduction` grid; refuses the two cells already finished).

**Menu jobs** — `menu_threshold_launch.sh` + `menu_threshold_job.sh` (re-pick each ARM's threshold under
an app menu on val, publish per arm; `ARMS` comma-separated), `menu_probe_job.sh` (the menu-size ladder).
`pull_epoch_det.sh` copies each `checkpoint-epoch-N` off a running base and measures its junction DET mid-run.

**One-off CUDA checks** (publish nothing; results come back by scp; setup duplicated from `run_tests_cuda.sh`) -- `menu_read_box.sh` (a VAL menu read, `sweep_menu_threshold --val-only`, for several checkpoints: 13 min per model on an A10 vs hours on the laptop CPU), `overfit_box.sh` (the overfit traces above, per corpus, `SCRIPT` selects relations or events), `coref_cuda_check.sh` (entity-coref val sweep on CUDA with memory logged; same cut-off as CPU), `full_menu_timing.sh` (seconds per doc for the full-menu blind test; both runs OOMed in the relation decode, TODO #37).

**Language-specific jobs** — `wojood_camel_job.sh` (install CAMeL without replacing the cu128 torch wheel, prove an Arabic split, then train), `bkee_vi_job.sh` (install underthesea the same way, prove a Vietnamese split, then train), `thainer_desc_launch.sh` + `thainer_desc_job.sh` (Thai NER v2.2, partial entity descriptions) and `thainer_desc_full_launch.sh` + `thainer_desc_full_job.sh` (a description on every label), `ccnews_ru_zeroshot_launch.sh` + `ccnews_ru_zeroshot_job.sh` (zero-shot eb23a on the Russian CC-News test split), `ccnews_ru_then_train.sh` (launch the train box only after the zero-shot instance is gone and its gold metrics are on the Hub), `ccnews_ru_train_launch.sh` (fine-tune eb23a on that split).

**Operating-point jobs** — `sweep_and_rescore_eb17.sh` (record-gate sweep on validation),
`blind_test_record_anchor.sh` (the blind test ONCE at the picked point),
`anchor_sweep_wide.sh` (does the optimum move once the proposal cap is lifted?),
`width_threshold_arms.sh`, `window_overlap_arms.sh` (where window/overlap CAN matter:
`cc_news_long`), `rescore_eb17_eb18.sh` (the first like-for-like eb17 vs eb18 delta).

**`run_tests_cuda.sh`** — runs the TEST SUITE on a real CUDA box, then terminates it. `TESTS="<node ids>"` narrows it and keeps the tracebacks.
`resolve_device` picks cuda -> mps -> cpu, so a laptop run never takes the cuda branch:
two known device-specific facts (MPS `torch.gather` on int64 corrupting above 2^24, and
the DDP test's skip guard being unable to fire on Darwin) are invisible locally in both
directions. Needs no `$HF_TOKEN`, because it publishes nothing. Does the cu128 swap itself (`--reinstall-package torch`, the load-bearing flag) and REFUSES to score anything if `torch.cuda.is_available()` is still False -- without that it once ran the whole suite with CUDA dead and reported 2,814 passed.

---

## 5. `tools/ekf_showcase` — text→tracking

`run_pipeline.py` (1,561 lines) is the whole research line in one command: news feed →
EKF-tracked casualty timeline. `README.md` there is the entry point.
`event_container.py` keys casualty figures to an EVENT first and to child locations second, with conservation of the event-wide total.

**Feeds and ground truth** — `build_helene_feed.py`, `build_turkey_feed.py`, `build_turkey_feed_tr.py`, `build_turkey_feed_zh.py`,
`build_aegean_feed.py`, `harvest_helene_gt.py`, `harvest_turkey_gt.py`,
`harvest_aegean_gt.py`, `make_demo_feed.py`, `make_docee_feed.py`,
`build_real_comparison.py`, `turkey_truth_jsonl.py`.

**Gates** — `scope_gate.py` (676 lines: is this figure the place's own toll, the national
total, or another event's?), `scope_gate_test.py`, `gate_threshold_sweep.py`,
`gate_perclass.py` (scored PAIRED), `language_gate.py`, `gate_turkish_fp.py`,
`gate_turkish_heldout.py` (did it learn Turkish or TRT Haber's register?),
`gate_translation_ablation.py`, `gate56_composition.py`, `two_sided_gate_sweep.py`,
`viterbi_gate_sweep.py`, `benchmark_gate.py`, `frontend_gates.py`.

**Filter/association research** — `mht_associate.py`, `imm_gate_sweep.py`,
`robust_filter_sweep.py`, `vector_state_test.py`, `revision_test.py`,
`revision_state_test.py`, `hmm_collapse_test.py`, `aegean_collapse_test.py`,
`turkey_collapse_check.py`, `stream_ceiling.py` (method error vs source coverage).

**Extraction probes** — `binding_accuracy.py`, `event_binding_probe.py`,
`extractor_language_probe.py`, `false_positive_rate.py`, `energy_probe.py`,
`framing_experiment.py`, `bullet_premise_test.py`, `record_threshold_probe.py`,
`record_threshold_sweep.py`, `scope_label_probe.py`, `stage1_transfer_probe.py`,
`turkish_dose_probe.py`, `spatial_anchor.py`.

**Scoring** — `score_helene.py`, `score_turkey.py`, `rescore_helene.py`,
`rescore_recorded_run.py`.

---

## 6. `tools/prototypes` — architecture spikes

`ffn_variants.py` (plain GELU, GeGLU, fixed partial gating), `activation_variants.py`,
`lr_ladder.py` (does partial gating survive an LR that destabilises GeGLU?),
`divergence.py` (classify an MLM loss trace as trained / diverged / flat),
`case_graph.py` (one graph per case after extraction),
`plato_trigger_swap.py` (within-model trigger-state self-swap ceilings for Plato's Key on events), `plato_query_procrustes.py` (cross-model orthogonal Procrustes transfer of event `query_states`, CASIE held out of the fit).

---

## 7. `tools` root

`train/label_style_v3.py` (via `build_unified_full.py --v3`) — derive `labels/unified-full-v3.yaml`:
Title_Snake over every training label, from the reviewed `events_working_papers/label_style/*.tsv`; writes the
`style:` block training and inference apply; refuses blank decisions and failed gates.
`train/config/menus/` — application menus (MENU_SPEC.md): a curated schema plus the corpora annotated
exhaustively against it (`news55.json`). Used by `eval.menu` / `eval.calibration_menu`, `eval.py --menu`,
`score_predictions.py --menu` and `infer.py --schema-json`.
`train/score_predictions.py` — score an `infer.py --output` file exactly as the blind test scores
(same scorer, filter, duplicate drop, language buckets; `gold_mapped` when present); `--card` prints the
model card's tables. Warns when predictions were not made with `--gold-schema`.
`infer.py` — command-line inference, with optional document-level global decoding. Loads
boundary checkpoints (`AutoExtractor`; `GLiNER2` is the span class), takes the checkpoint's own
schema (`--model-schema --tasks ...`), and applies its `inference_defaults` and `label_map`
like the viewer. `--merge-coreferent link --coref-threshold` merges coreferent trigger mentions
on checkpoints trained with the link (eb20+). Examples and cautions in [`train/INFER.md`](train/INFER.md).
`train/calibrate_coref_threshold.py` — pick a trained checkpoint's coreference merge threshold on val
(grid 0.5-0.95) and, with `--write`, store it in its config.json only if the merges pass the gates
(>= 20 merges, precision >= 0.8, fusion < 5%, cluster + argument F1 >= off, and on the one-trigger
`--control` corpora no F1 loss and fusion < 5%). train.py runs the same sweep when
`eval.coref_calibration` is set, and scores the blind test again with the merge off if it ships.
`import_surface.py` / `compare_surface.py` — snapshot and diff a package's public import
surface, for verifying a refactor removed only what it meant to.

---

## Where the findings live

This catalog says what each tool *is*. What each one *measured* is in
[`events_working_papers/EXPERIMENT_CATALOG.md`](events_working_papers/EXPERIMENT_CATALOG.md)
(chronological, newest first, including the nulls and negatives — they are the majority),
with open work in [`events_working_papers/TODO.md`](events_working_papers/TODO.md) and the
training recipe in [`train/TRAINING.md`](train/TRAINING.md).
