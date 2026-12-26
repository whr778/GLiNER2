# Open items

**Only outstanding work lives here.** Everything resolved, refuted or superseded is in
[[EXPERIMENT_CATALOG]] (what was run, newest first) and [[PROJECT_HISTORY]]
(narrative, including [the full pre-2026-09-21 TODO](PROJECT_HISTORY.md#todo-archive-2026-09-21)
preserved verbatim). Last rewritten 2026-09-21; sections 1-2, rows 16/21 and the new rows 24-28 refreshed 2026-10-05; section 1 and rows 24/29 refreshed 2026-10-06; rows 36-38 added and row 23 annotated 2026-10-17. Rows 41-44 and section 1 refreshed 2026-10-21. Status refreshed 2026-12-26.

## Outstanding, at a glance

**2026-12-26.** Events white paper written: [[WHITE_PAPER_EVENTS]]. Fill `eb25b` and `eb26a` placeholders in §8 when those runs publish. Author: `eb25b` better than `eb25a`; `eb26a` better than anything previous. `whr778/gliner2-eb23a` same-support per-head argument F1 `0.4561`. ACE configs exist for `eb25b` and `eb26a` (`tools/train/config/ace2005/ace2005-eb25b-*`, `ace2005-eb26a-*`). No ACE training launched.

**2026-12-20.** Event density filter: per-type CASIE train/val/test **NEGATIVE** ([[EVENT_DENSITY_FILTER]] §9). Test treatment precision `0.4168` vs control `0.5608` (delta `-0.1440`, floor ±0.02). GMM precision `0.4833` (delta `-0.0775`). Do not ship.

**2026-12-23.** Event forecasting is now an open item. Proposal: [[EVENT_FORECASTING]]. Nothing is built and no forecast has been scored. The EKF pipeline is the first step: it already emits a time-ordered state history. Forecasting starts after that history, with a cutoff, a horizon, and its own metric.

**2026-12-23.** Outcome-supervised RL for event training is now an open item. Proposal: [[EVENT_OUTCOME_RL]]. Nothing is built and no RL arm has been scored. Training optimizes candidate and record BCE; eval scores decoded strict `event_argument` micro-F1. The first step is a frozen-checkpoint measurement of that gap.

**2026-12-23.** Adverse-event corpora from the review of [arXiv 2506.14900](https://huggingface.co/papers/2506.14900) are a possible future data task. Nothing is converted, mirrored, or added to a training config. See TODO row 53.

| # | item | why it matters | state | next action |
|---|---|---|---|---|
| 53 | **Adverse-event corpora: BioDEX, CADEC, CADECv2, SMM4H, SIDER, FAERS, VAERS** | The repo has biomedical NER (`bc4chemd`, `bc5cdr`, `biored`, `jnlpba`, `ncbi_disease`) and no adverse-drug-event corpus. The 2506.14900 DataLoch discharge summaries cannot be downloaded: access stays inside the DataLoch environment. The public or requestable resources from that review are a different task | **PROPOSAL 2026-12-23.** Reviewed, not wired. Official CADEC `CADEC.v2.zip` and CADECv2 `data.zip` were downloaded and counted. CADEC: 1,250 posts, 9,111 mentions, no official split, CSIRO Data Licence, no redistribution. CADECv2: 3,548 posts, 32,613 mentions, split 2,485 / 354 / 709, CC BY 4.0, 157 continuous offset mismatches, 53 post texts also in CADEC. BioDEX is document-level report extraction, no spans. SMM4H is registration-gated. SIDER, FAERS, and VAERS are tables or reports, not span gold. CADEC and CADECv2 free text still carries ages and occasional identifiers | decide which of these, if any, to wire. If CADEC or CADECv2: keep the 53 shared posts out of any joint train/test split, check offsets on real records before conversion, and do not mirror CADEC. Do not add a new corpus to an existing joint training config unless asked |
| 52 | **Outcome-supervised RL for event training** | EventRL (Gao et al., 2024) trains on decoded Trigger-F1 / Argument-F1 because token NLL barely moves when the event structure is wrong. This fork has the same gap in encoder form: BCE on injected candidates, decode detached, selection on strict `event_argument` micro-F1. Injection-off gold-role reachability on `eb22e` epoch 1 was `38.3%`. An RL arm is worth a GPU only if BCE and decoded F1 disagree on a frozen checkpoint | **PROPOSAL 2026-12-23** ([[EVENT_OUTCOME_RL]]): techniques specified. Unbuilt. Unscored | measure BCE, injection-off proposal hit rate, and decoded strict trigger / argument F1 on one frozen `eb23a` event fine-tune, same val docs. If the gap is real: continued-SFT control, soft-F1 control, then SCST with Product-F1. Pick on val; score the blind test once; quote ±0.02 strict micro-F1 |
| 51 | **Event forecasting pipeline** | extraction finds described events; the EKF tracks a reported quantity up to now. Neither scores a future value. Helene Wikipedia truth already has 31 snapshots from `t=25.3h` to `t=2286.3h`, including 8 downward revisions, so a hold of the current toll is a baseline that can fail. CASIE test is 107 document-local records with no `t_hours`, so it cannot score a temporal forecast as it stands | **PROPOSAL 2026-12-23** ([[EVENT_FORECASTING]]): pipeline specified with detailed steps. Unbuilt. Unscored | build the truncated-feed harness and the hold-forward control on `datasets/disaster_streams` val; pick the method on val; score Helene once. Quote pooled RMSE in deaths. Do not treat EKF hold or `est_ekf_ci` as a forecast |
| 54 | **Fill `eb25b` and `eb26a` blind-test metrics** | those bases are unpublished; the white paper cannot quote a win without menu, threshold, support, and F1 | **PENDING 2026-12-26** ([[WHITE_PAPER_EVENTS]] §8) | when training finishes, write gold-menu and `model_schema` `event_type` / `event_trigger` / `event_argument` strict micro-F1, relaxed and fair argument F1, document count, and argument support. Quote ±0.02. Do not compare `eb25a` to `eb24a` |
| 50 | **`mmBERT` (`Gemma 2` BPE) bare `'▁'` subword-pooling overload & record field width cap (`eb22g` -> `eb23a`)** | `jhu-clsp/mmBERT-base` uses a Gemma 2 BPE tokenizer with `Metaspace(add_prefix_space=True)` and single-digit splitting (`0`–`9` never merge with `'▁'`). Calling `tokenizer.tokenize(word)` per word prepends `'▁'` to every word, so **100% of numbers** (`"2026"` -> `['▁', '2', '0', '2', '6']`) and **19.0% of CJK character tokens** (`"俄"` -> `['▁', '俄']`, `5,602 / 29,551` tokens in 100 CMNEE docs) have a standalone bare `'▁'` as `sub_tokens[0]`. Under `token_pooling="first"`, all of those words pool the bare `'▁'` slot (`0.6514` cross-word cosine similarity at layer 22 vs `0.3715` at the actual digit/character slot `fp + 1`, and only `0.35–0.52` cosine similarity to their own character slot) | **TRACED + BUILT 2026-11-09 (`base/eb23a.yaml`, `make_eb23a_config.py`):** (1) Added `ExtractorConfig.strip_bare_space_subword: bool = False` (`SchemaTransformer._tokenize_word`), which strips `subs[0]` when `len(subs) > 1 and subs[0] in ("▁", "Ġ")`, eliminating 100% of bare `'▁'` pooling on numbers and CJK characters and shortening CJK subword sequences by ~19% while keeping `eb22g` (`False`) bit-identical. (2) Measured gold token widths across all 31 `eb22g` corpora (`475,459` record spans): raised `record_field_max_tokens` from `24 -> 48` (covers `99.93%` of CJK event arguments [P99.9 = 45], `99.9994%` of English event arguments, and `99.75%` of `text2json` structure fields) while blocking multi-sentence chimeras (`50–400` tokens). (3) Verified on 400-step A10 overfit (`overfit-events-eb22g-cap`): candidate width + pair-logit filtering lifts CASIE gold role P median `0.8706 -> 0.9060` (`record_field_loss` `0.1814 -> 0.1580`) and lifts `@0.1/@0.3/@0.5` argument F1 on both `casie_off` (`0.6279` vs `0.5949` @0.1) and `cmnee_ner_off` (`0.8329` vs `0.8124` @0.3) | **DONE 2026-11-15.** `whr778/gliner2-eb23a` published. Same-support per-head argument F1 `0.4561`. Next bases are `eb25b` / `eb26a` (row 54) |
| 49 | **Event argument role-loss dilution, false-empty supervision, and pipeline audit (`eb22e` -> `eb22f`)** | `_list_field_bce` averaged gold with `hard_k=8` negatives in one mean (diluting gold gradient 9x), unresolved gold roles were trained as all-negative (`ABSENT`), `_format_field` vetoed accepted arguments on the span-pair score, string-gold event arguments inflated across all document occurrences, and `candidate_pair_loss` diluted positive span gradients across 768-wide absent queries | **BUILT + MEASURED 2026-11-03..04:** (1) `probe_role_candidates.py` on `eb22e` epoch 1 (paired collate, 3,568 fillers): 97.1% candidates under scheduled injection 0.9559 (median P 0.0155), **38.3% with injection off** (28.8% not in pool, 32.9% trigger missing). (2) `overfit-events-eb22e` on A10 (4 runs, control vs treatment, 64 docs x 400 steps): median gold role P `0.0316 -> 0.5545` (CASIE) and `0.5078 -> 0.9196` (CMNEE); `event_argument` strict micro F1 @0.5 `0.1389 -> 0.1938` (+0.055 CASIE) and `0.3119 -> 0.5778` (+0.266 CMNEE). (3) `eb22f-epoch` (4x H100, step 16,585): entity `0.4679` (+0.042 vs `eb22e`), relation `0.1665` (+0.034), trigger `0.1619`, argument `0.0767` (proposal reachability at epoch 1 is the ceiling). (4) 2026-11-04 pipeline audit fixed 7 issues: `evaluate_config` `train_only` + hygiene, `eval_metrics` offset-dict unwrapping, coref alternative grouping in `RecordFieldTarget`, nearest-to-trigger resolution for string-gold event arguments, `pair_split_reduction: true` + `hard_negative_keep_all_when_absent: false`, and `remove_events_prob: 0.0` | evaluate whether `pair_split_reduction: true` + nearest-to-trigger argument resolution + earlier gold-injection anneal lifts `injection=0` proposal reachability above 38.3% on CASIE/WikiEvents |
| 45 | **Junction column loss never contrasts same-type sibling triggers (outside review Issue 4)** | in CASIE 94% / WikiEvents 81% of argument terms a same-type sibling trigger is never a column negative; the row loss covers it only when the column ranks in the sibling's top-8 wrong (hard_k=8); roles decode per row so both triggers can emit the same filler | VERIFIED 2026-10-22; fix BUILT d6cf209 as `record_link_column_siblings`; A/B `eb22c-colfix-trace` DONE 18:40 UTC: NULL at one epoch -- the term trains (0.52 -> 0.80 on training batches) but held-out the untrained controls already separate siblings as well (0.774 vs 0.776-0.780); flag stays OFF in eb22d (catalog) | built as designed; docstring fixed. Was: in `_column_loss`, add as negatives the same-type sibling gold instances whose own gold for that field excludes the column (bypass the overlap filter for them), keep the k non-gold; unit test on a 2-event group must show the sibling in `neg` only where it does not own the column; then ONE-change A/B read on event_argument precision for CASIE/WikiEvents val. Also fix the configuration.py:131 docstring ('K hardest in that column' is not what runs) |
| 46 | **eb22d: the next base = eb22c + proven fixes (DECIDED 2026-10-22)** | eb22c's event_type swing was a readout artefact (fixed 0.3 gate) and the trigger head climbs steadily on all three 30k runs (strict trigger F1 0.06 at 12k -> 0.28-0.32 at 30k, schedule unfinished) | DRAFTED 2026-10-22 21:30 UTC as base/eb22d.yaml (make_eb22d_config.py); all four A/Bs finished, none qualified for tier 2; AWAITING the user's approval before launch | TIER 1 (correctness, in regardless): model-init seed ba20e46, DDP gradient averaging 0b21629, by-name optimizer restore 21088c7, save_epoch_checkpoint 9390f36. TIER 2 (on their A/B verdicts only; encfix, colfix and geomgelu all NULL at one epoch 2026-10-22 -> out; geomgelu leans over the control on the held-out junction gate but inside the seed floor): encoder_lr_backbone_only (Issue 1, eb22c-encfix-trace), record_link_column_siblings (Issue 4, eb22c-colfix-trace). READOUT: pick thresholds per head on VAL (event_type best at 0.01 everywhere, triggers 0.05-0.5), score test once. SCHEDULE: the full 5 epochs, not a hand-stop through the 0.3 gate. Same data and eval as eb22c so every number compares; eb23 only when data or encoder changes |
| 48 | **eb22d decision by the morning of 2026-10-24: three arms to read** | eb22d (TODO 46) waits on: the corefdist resume (DONE: qualifies under the pre-registered rule, 4/4 CASIE and 3/4 CMNEE matched steps above the three-control band; caveat: `coref_link_distance: none` untested), relfix DONE NEGATIVE (robust relation inside/below the band at every step; CMNEE / DuEE trigger cost; not in eb22d), clsfix DONE NULL (classification probes equal the control at 12k / 16k on every task; the news one-label prior is in the mix, not the sampling; not in eb22d) | laptop reader running tonight: control + seed43 relation robust reads and classification probes at 4k / 8k / 12k / 16k (/Volumes/Development/tmp/relfix/controls/) | ALL THREE READ (2026-10-24 03:45 UTC): resume QUALIFIES, relfix NEGATIVE, clsfix NULL | the user decides eb22d: tier 1 as drafted (seed, DDP averaging, by-name restore, metric_sweep readout); tier 2 = `coref_link_distance: mlp` + `coref_link_distance_dim: 64` (the only arm that cleared its floor; the untested cheaper alternative `none` is the caveat); nothing else qualifies; base/eb22d.yaml regenerated with the tier-2 keys as the PROPOSAL (not launched); the pre-scoring item (per-head VAL threshold readout) is DONE 2026-10-24 and on by default (`eval.threshold_per_head`), so eb22d's blind test carries the per-head operating point beside the global one. **2026-10-24: marginal loss DECIDED bce** (the user; `make_eb22d_config.py` MARGINAL_LOSS, eb22d.yaml's model block now equals the trace base except the coref MLP); the `none` alternative is under discussion; NOT launched |
| 41 | **eb22c score-level swing (the 'event collapse')** | gold triggers stay proposed and ranked first at every checkpoint, but the LEVEL of every pair score swings across the fixed anchor gate (logit -0.85): in-run event_type 0.00-0.96 to 15k, 0.18-0.73 to 30k; entity and trigger levels move opposite 3.5k-7k, together 7k-26k, opposite 26k-30k. Every earlier 'collapse' verdict was read inside the swing | **mechanism located, cause open** -- [[EB22C_SCORE_LEVEL_AUTOPSY]]; unanchored-prior hypothesis DISPROVED; **gradient conflict MEASURED and NOT FOUND** (2026-10-21): entity/event agree or are orthogonal in every layer, the event gradient is 3-5x smaller than entity and binding, the trigger link is ~7% and orthogonal | discuss with the user, then ONE change with a control. Candidates the result favours: task_lr 4e-5 (common-mode, step size) or raising the event signal share; NOT query-weight separation and NOT a coref-link-weight A/B. The user holds the office run until this is decided |
| 42 | **In-run eval is one random draw, 80% MAVEN events** | `sliding_window` evals a seeded random 1,500 of ~19k val records: gold events MAVEN 617 / 778, CMNEE 48; entity gold 93% chfinann/docee/turkish_event/docfee. The in-run curves and best-checkpoint pick describe those corpora, and a swinging metric picks a lucky checkpoint | measured 2026-10-21 (rebuilt draw matches the logged support 6,857 vs 6,878) | pick checkpoints on a per-corpus val sweep (diagnose_checkpoint.py) rather than the in-run headline; consider a stratified eval draw |
| 44 | **Office eb22c read 0.0 events at epochs 2-3** | it trained on the starved mix (offset gold dropped by the validator) AND with DDP rank drift, so it is not explained by the score-level swing alone | open | not worth re-running as is; superseded by the next eb22c run on the fixed code |
| 36 | **Role-list leak in event negatives (menu poison)** | absent event types list their full pool role list, gold types only argued roles, so a rarely argued role reads as "absent": CASIE Damage_Amount zeroes CASIE events under CASIE's own menu (LABEL_NEGATIVES_PLAN s5g, MENU_SPEC s10) | **FIX BUILT 7871e33; rolesym A/B DONE 2026-10-18, POSITIVE:** news55 (test, once per arm) event_type F1 0.153 -> 0.541 with precision UP (0.414 -> 0.460), trigger 0.069 -> 0.397, argument 0.007 -> 0.115; CASIE val full menu 2 -> 72 hits (gold menu 60 -> 47); WikiEvents dev full menu 48 -> 97 hits but 3.5x the firing; blind-test heads all inside the floor  **news55 VAL pick 2026-10-18: both arms pick 0.5; treatment event_type 0.604 vs 0.080, trigger 0.416 vs 0.033 (strict micro F1), entity inside the floor; treatment wins every event head at every threshold** (catalog row) | eb22 with the flag (approved in direction 2026-10-18; price it first); a per-head threshold for arguments (they peak at 0.2) -- the per-head VAL threshold tool is BUILT 2026-10-24 (`pick_per_head_thresholds` in the end-of-run sweep, `per_head` block beside the blind test, `tools/train/per_head_thresholds.py` for existing checkpoints); the event head shares one threshold across type / trigger / argument because they are one decode |
| 37 | **Full shipped menu OOMs in the relation decode** | `TypedRelationPairGenerator.select` builds int64 [B, R, Q*K] = 5.47 GiB per tensor for 598 relations at batch 1; the full-menu blind test cannot run on a 40 GB GPU (CPU ~100 h per arm) | **FIXED a27cc6b (2026-10-17, user approved):** one shared candidate order + blocked topk; output byte-identical; select 62.0 -> 1.59 s, its memory +13.3 -> +0.8 GB; CPU doc 122.8 -> 59.6 s (encoder now dominates, 35.6 s) **GPU retime 2026-10-18: no OOM, peak 18.5 GB of 40, 12.7 s/doc on A100** (full blind test ~10.4 h per model, ~$62 for 3). **Host-copy relation decode 61b8bd8 (GPU profile: per-pair CUDA scalar reads, GPU ~18% busy): ~3.5 s/doc, output byte-identical; full blind test ~$17.** **Upstream PR fastino-ai/GLiNER2#195** (fix/relation-select-memory, 4e3d5a5) | full-menu blind test when wanted |
| 40 | **Relation head does not fit its training data** | eb21 relation F1 is ~the same on train and val; full-menu relations ~0.01-0.03 | **DIAGNOSED 2026-10-19** (catalog row): can learn clean labels (sentence_rex overfit F1 1.00); starved (0.64% of encoder gradient); text edges expanded to every mention pair (professorbob_re x20.6, biored x7.7, cc_news x7-8.5) are unlearnable; `No_Relation` is 37% of professorbob_re gold and on the shipped menu; scierc does not fit even at x1.9 **ROOT CAUSES TRACED 2026-10-23** (code review Issues 8-9): the relation loss sees only the gold pairs the ENTITY ranking keeps (biored 5 of 30, professorbob_re 4 of 27, sentence_rex 5 of 6 -- the corpus that fits), and upstream schema dropout drops 20% of gold relation instances per collate, flipping them to negatives when proposed; not a readout artefact (best-threshold F1 0.03 biored / 0.02 scierc) | BUILT `relation_keep_gold_pairs` (tests + mutants + trace); `training.schema_dropout: false` already exists; A10 overfit matrix DONE (16 runs, ~$1.2): dropout off +0.07..+0.16 F1@0.3 on all four corpora, keep-gold alone harmful under dropout, both = best separation; `training.schema_dropout` now takes a per-field dict (c100492); one-epoch A/B eb22c-relfix-trace DONE NEGATIVE (~$17.1): robust relation F1 at 200 records inside or below the two-control band at every step, below both on sentence_rex / professorbob_re at 16k (0.125 / 0.022 vs 0.198 / 0.142 and 0.179 / 0.148), and CMNEE / DuEE triggers below both controls at 8k-12k (DuEE 0.000); NOT in eb22d. Mechanism works (append live, 2-5% of gold kept by the ranking); the un-rebalanced ~3.5x larger relation loss is the likeliest reason. Next if pursued: dropout-off alone, or keep-gold + relation_loss_weight ~0.3, each its own arm |
| 39 | **Relation negatives (relneg A/B)** | the user asked whether `negative_labels_per_dim` should cover relations/structures; recommended no for eb22 (relations under-fire: 23 edges in 5 full-menu docs; it would confound eb22), so measured separately | **DONE 2026-10-19, NEGATIVE:** gold-menu relation F1 0.113 -> 0.007 (blind test, far outside the floor); full-menu VAL 0.0097 -> 0.0276, inside the floor and both near zero; do not add relation negatives (catalog row) | read professorbob_re VAL under corpus_full; structures not tested (41 pool labels in 4 corpora, none on the full menu) |
| 38 | **WikiEvents "gut test" (second domain and label space)** | with CASIE, two domains decide whether to go forward on corefC-treatment or keep working on the base | `config/schemas/wikievents.json` built (17 entities, 48 events); test is 20 docs, too few on its own; eb21/corefC are contaminated on test #10 **Dev poison check DONE 2026-10-18 (20 docs, catalog row):** full-menu hits eb21 23, corefC 31, rolesym 97; `Place` flags on all three but under rolesym removing it adds 380 firings for 11 hits (a precision brake, not poison) | WikiEvents test read with the eb22 blind test; consider RAMS for size; the poison scan should report firings beside hits |
| 31 | **v2.1.0 merge (fastino 2.1.0 + 45 commits)** | eb21 must not inherit three supervision bugs upstream fixed (classification gold-as-negative 22.6% of views, phantom contained spans 9.8% of entity matches, Indic word splitting) | **MERGED on `trial/merge-v2.1.0`, local 3,475/0, CUDA A10 3,461 passed (9 = 7 corpus-gated + 2 ordering artifacts)**; found + fixed 3 merge defects (span events lost on `[V]`, `open_vocab` refused, relation confidence) | eb21 smoke on the merge, then create `merge/upstream-20261014`; launch eb21 from it |
| 32 | **Port upstream's decoder-sync speedup into our boundary engine** | v2.1.0's eval/inference speedup (fewer GPU syncs, packed record decode) | **DEFERRED**: its grouping check skips candidate grouping unless entities/structures are asked, which would silently empty our `[V]` event decode **Step 1 DONE 2026-10-19:** relation copy, attribute/choice logits and classification ported, output byte-identical on 3 traces (catalog row); packed record decode never runs on our `per_query` models; grouping skip not ported (empties events) | step 2: packed record decode as inert code + un-skip `test_shared_records_use_batched_inference_path`; choice-field prefix-anchor bug FIXED 2026-10-19 (catalog row; offer upstream) |
| 33 | **Two CUDA batch-vs-single tests fail only inside the full suite** | `test_batch_vs_single_entities_with_confidence`, `test_batched_vs_single_span_rep` | pass in isolation on CUDA on BOTH branches (2026-10-14); the 2026-09-28 run had two unnamed ordering artifacts too | find the state one test leaks into the next |
| 34 | **abst5: a second seed** | abstention phase after a dose-5 main run is the best arm on events (news event_type +0.035, argument +0.035, gold inside the floor) but single-run, ~1.75x the floor | open, optional | one seed (~$4); change the recipe only if it reproduces |
| 35 | **Relations score ~0 on scierc and biored** | eb19, menusched-const20 and abst5-final all extract ~0 relations there at threshold 0.5 (max strict F1 0.002); on sonnet55 abst5 reaches 0.06 | found by the order probe, uninvestigated | score eb19 per relation corpus on the gold menu across thresholds before reading anything into it |
| 30 | **One label style (Title_Snake) for every training label** | the maps pick spellings by count with no style: RAMS's squashed `placeofemployment` is canonical for eb17-eb20's English roles, 6 labels are inverted across label files, and `Proposal` (role) is merged with DuEE's `proposal` (marriage-proposal event type) | **BUILT 2026-10-07** (`LABEL_STYLE_SPEC.md` s8): `labels/unified-full-v3.yaml` reviewed, generated (`build_unified_full.py --v3`) and gated -- 0 of 8.09M label uses unstyled; style applied in training and inference; old checkpoints byte-identical | **eb21 config BUILT, NOT LAUNCHED** (`config/base/eb21.yaml` = eb20 + v3 labels): corpora fetchable, menus agree, splits clean (blind test 20,602 = eb19's), and a tiny end-to-end CPU run saved a checkpoint whose config.json carries `label_style` and a fully styled default_schema. Leftovers decided (preserve list). Next: launch decision; label-only A/B design (warm vs cold) |
| 29 | **Coreferent triggers: only the first mention owns the arguments** | the record loss seeded the gold instance on `cols[0]`; other mentions owned nothing, and at decode one event can emit once per mention | **3a BUILT (opt-in; traced: 59/101 mentions were unowned); 3b-i decode merge NEGATIVE (0/6 right); 3b-ii coreference link BUILT (TriggerLink, pair loss, `link` decode, `event_cluster_*` metric; gates 1/2/6 pass, 3-5 need a trained link); `infer.py --merge-coreferent link --coref-threshold` (ea6e5e5). eb20 trains 3a + the link with the merge OFF -- RUNNING at the office; in-run pair AUC 0.873 cumulative at 5,000 groups vs 0.811 at init.** Live now: sonnet55 lists every coreferent trigger (25-27% of events) | eb20 picks the threshold ITSELF at the end (`eval.coref_calibration`, sonnet55 val, gates 4-5 + >= 20 merges + F1 >= off, plus the CMNEE + MAVEN control: no F1 loss and fusion < 5%; blind test also scored merge-off; `calibrate_coref_threshold.py` for a run started before this code); read `best/coref_threshold_sweep.json`, gate 3 (val pair AUC, hard negatives only, >= 0.85 vs prior 0.709), then the blind test, arguments on `event_cluster_argument_*` |
| 24 | ~~**eb19 base run**~~ **DONE** | first base with the junction, hard role negatives and identity proposal gold; the base everything warm-starts from next | **DONE 2026-10-06, stopped by hand after epoch 7 of 9, ~$65, terminated.** Beats eb18 on every head (same test, threshold 0.5): event_argument 0.1077 -> 0.1816, English argument 0.0175 -> 0.0522, relation 0.059 -> 0.165 (catalog row) | decide the stored threshold (sweep 0.5 vs stored 0.3); difference the anchor-gate lines; read the trigger-miss probe; then the next argument lever -- English arguments are still 0.05 |
| 25 | **Library ignores the checkpoint's `inference_defaults` and `label_map`** | `model.extract*()` runs threshold 0.5 / chunk 384 / overlap 64 / no global decode and raw labels, not what the eval measured (0.3 / 4096 / 0 / global, mapped). Only the viewer and now `infer.py` (c8bb693) apply them | **SPEC 2026-10-05** (`CHECKPOINT_DEFAULTS_SPEC.md`), not built. Every stored map is closed, so applying it twice is a no-op | build per the spec's six gates; upstream checkpoints must stay bit-identical |
| 26 | **Offset-anchored mentions** | gold triggers and arguments are STRINGS, so every occurrence of a surface is marked gold; pollutes the junction's gold links and the anchor gate | open (`JUNCTION_LAYER_SPEC.md` section 8). **MEASURED 2026-10-14** (`EVENT_ARGUMENT_DIAGNOSIS.md` s4l, `tools/data/measure_occurrence_ambiguity.py`): a WikiEvents gold trigger lands in 3.29 places (56.4% in >1), an argument in 4.53 (64.6%), against 1.15 / 1.13 in DuEE sentences -- the main reason whole-document event loss descends more slowly. Candidate for the round after eb21. **BUILT 2026-10-19 for eb22c** (processor + sliding window accept {text,start,end}; wikievents_off; x3.48 -> x1.00). **Overfit: MIXED** -- @0.1 argument +0.074, @0.3 even; not the main WikiEvents blocker (catalog row) **CASIE + CMNEE CONVERTED 2026-10-19** (casie_off x1.87 -> x1.01, cmnee_ner_off x1.85 -> x1.00); eb22c swaps all three with eval content-identical to eb22b | RAMS/MAVEN/DuEE optional; cc_news has no source offsets |
| 27 | **Coreference: ACE's converter discards it** | `convert_ace2005.py` emits one event per `event_mention` (a one-trigger list), so one attack mentioned 3 times becomes 3 events; entity mentions go into per-TYPE lists with the entity ID (E1) dropped. The format already holds event clusters (`triggers` is a list); entity clusters need a new field | open; ACE lives in the owner's office environment. The $100 annotation offer is NOT needed for the junction | (1) merge an ACE event's mentions into one record; (2) add an entity-cluster field; (3) decide `--no-subtypes` vs subtypes by reading what the labels tag (subtyped `PER.Individual` does not hit the `PER -> Person` synonym) |
| 28 | **Duplicate (role, entity) arguments in decode output** | seen once on p5link-junc_w03 with the link zeroed: `Attacker: NetProspex` and `Attacker: attackers` each emitted twice on one CASIE doc | ONE document, not yet a claim; source unknown (chunk merge or two mentions of one string) | count duplicates over a validation slice before chasing |
| 23 | **Full event menu over-fires** | the viewer (and `infer.py --model-schema`) sends the checkpoint's whole shipped menu by default, and no score we report covers that: eval offers each document only its OWN gold types (`_schema_from_gold`) | **MEASURED 2026-10-05, one document** (p5link-junc_w03, a 743-char CASIE article, threshold 0.3): 320-type menu -> **225 types fired, 773 instances**, `Cyber.Phishing` alone 18; the same article with a one-type menu -> 0. Warned in `tools/train/INFER.md` | **STEP 1 BUILT; DOSE A/B POSITIVE 2026-10-07** (`MENU_SPEC.md` s8): dose 20 vs 1 under the news menu -- event_type F1 0.205 -> 0.566 (P 0.118 -> 0.917), trigger 0.158 -> 0.426, entity 0.389 -> 0.481; no gold-menu cost | **DONE 2026-10-14** (`MENU_SPEC.md` s9): threshold re-picked (dose 20 best at 0.5; dose 1 at 0.7 still loses), dose 20 in eb21, section-4 refinements REJECTED, dose schedule + abstention phase measured. Open only: abst5 second seed (#34). **2026-10-17:** a production-shaped menu also exposed menu POISON (row 36) and a relation-decode OOM on the full shipped menu (row 37) |
| 21 | ~~**eb18-balanced: English event supervision + reach + capacity + global_decode**~~ **DONE** | eb17's English arguments scored 0.0000 (under-learned; 78.5% of gold unreachable at 16 starts) | **RAN 2026-10-01, ~$44**, best epoch 4, threshold settled at 0.3 on measurement; P1-P6 closed. PROVISIONAL base: its LR ran out at epoch 5 with the metric still rising, so its scores steer fix DIRECTION only | superseded by eb19 (section 1, 9 epochs) |
| 1 | ~~**absneg4: absent pool scoped to event roles**~~ **CLOSED -- NEGATIVE** | the last hope for the only lever that ever moved `event_argument` | **DONE 2026-09-22, ~$34.** Scoping LOSES the gain (`event_argument` -0.1027 vs absneg2-treatment, recall 0.1481 -> 0.0681, below control) while recovering only 15% of the classification collapse | none. The lever is dead: the gain depends on the unscoped pool and the -0.1977 classification cost is inseparable from it |
| 2 | ~~**eb17-best: the warm-start base**~~ **DONE** | folded in every measured lesson to its date | **RAN after the 2026-09-22 crash fix** (`sanitize()` made metadata-aware); blind test strict argument F1 0.1752 (0.2331 at anchor 0.1); superseded as the base by eb18 then eb19 | none |
| 3 | **classification collapses under interventions it never targets** | −0.1977 on absneg2, −0.403 on warm cells, −0.1492 before that; blocks shipping negatives | ROOT CAUSE NARROWED: 96% is `docee_event` alone. **NEW LEAD 2026-10-14:** 22.6% of classification training views (13,476 of 59,720 on eb21's corpora) offered the real gold as a NEGATIVE (synthetic renaming + true-label reinsertion; upstream fbf18fb, fixed by the v2.1.0 merge) -- every model trained so far carries it; untested whether it explains this | see whether (1) spares it; else isolate docee |
| 4 | ~~**`record_anchor_threshold` defaults to 0.5**~~ **CONFIRMED + REACHABLE; the gate is the TRIGGER score, and it IS trained (verified 2026-10-02)** | arguments and instances decode through the record gate | `record_anchor_threshold_wins` (3117569) makes the gate reachable; eb17 blind test 0.1752 -> 0.2331 at 0.1. **CORRECTION of 142de4d** ("the gate we tune is the object head: untrained"): in `natural` mode `forward_group` sets `object_logits = anchor_logits`, the anchor query's `candidates.pair_logits` -- the TRIGGER span score; `object_head` is used only in `anchorless`. `object_loss = zero` there because no separate head exists, not because the gate is unsupervised: boundary_preprocessing adds a MentionTarget for every field of every instance, the trigger included, and a real eb18 batch with event_records on shows the trigger query carrying its gold spans (3 for 'races'). Every event in cmnee/casie/cc_news_events/rams_merged/wikievents has a trigger (100.0%). So the 0.83 AUC measured a TRAINED score, and 'train the object head' (option A) is unnecessary | the record gate IS the trigger threshold: tune it with the argument gate (#22) as a 2-D sweep on VALIDATION on the final base; the lever beneath it is trigger detection itself |
| 5 | **Cross-event contamination** | 6 of 86 audited Helene `dead` observations belong to OTHER events | **keying root cause FIXED at source; both anchors turn out to ALREADY EXIST as `--scope-filter`/`--event-year`; the cached artefact is IRREPRODUCIBLE** | do NOT overwrite the cache; re-score `--scope-filter` on corrected labels |
| 6 | ~~`candidate_pool: shared` A/B~~ **CLOSED — REFUTED** | at 2 epochs entity −0.0745; at **4 epochs still −0.0435 against a 2-epoch control**. Needs 2x the compute and still loses the biggest head | **DONE 2026-09-21**, ~$6, all 3 arms, gates discriminated | — **NOTE 2026-09-30:** #180 (dense record loss diluted by padding) was live in the shared arms and is now fixed locally (426a38d), so those arms' EVENT deltas are confounded. The entity verdict stands (the entity head does not use the record loss). A rerun could only move the event heads |
| 7 | ~~Purchased NER gold idle~~ **DONE** | swapped into eb17-best; train entity mentions 707,007 → 905,691 (**+28.1%**) with the blind test byte-identical | **DONE 2026-09-21** | — |
| 8 | ~~`turkish_event` lemmatised gold~~ **DONE** | train+val 93.02% → **99.83%** aligned, **9,648 mentions recovered** | **DONE + PUSHED TO HF 2026-09-21** — this was a BLOCKER, not housekeeping: a fresh box fetches corpora from HF, so the repair would never have reached a GPU run | — |
| 9 | **Relation warm-start regression (−0.037, −22%)** | `task_lr: 5.0e-4` was tuned for COLD heads | hypothesis unverified | try a lower task_lr on the warm stage |
| 10 | **EKF: §10 crux reopened, §14 does not reproduce** | the EKF's claimed edge under unreliability | open | re-derive on real streams |
| 11 | **EKF: exposure counts are not casualties** | 12 of Helene's 106 `dead` are audited non-casualty; schema has nowhere to put them | **THE LABELS ARE MACHINE-READABLE and durable** (verified 2026-09-29): `tools/ekf_showcase/helene_audit_labels.json`, 86 per-occurrence labels — **helene 64, non-casualty 11, cross-event 6, unclear 5** — with `label/value/span/n_obs/why/value_error`. Keyed on `sha1(value\|context)[:16]` **so a label survives re-extraction**, and it replaced a `(span, value)` string match that was only **27% correct on its own positive class** | extend the schema when a scored stream actually contains one. Repriced 2026-11-14 on the Step C3 `casualty-multilingual` Helene feed: the audit key matches 8 of 27 `dead` observations (7 `helene`, 1 `non-casualty`). That non-casualty (`11 workers swept away`) is keyed `unknown` and sits outside the 6 scored streams, so it is not part of the pooled RMSE 97.24 deaths. 19 are unmatched because the feed was rebuilt |
| 12 | ~~**No benchmark that can score the filter**~~ **PREMISE STALE — REWRITTEN 2026-09-29. The non-oracle benchmark EXISTS and the filter has been scored on it.** What is open is the NEXT MECHANISM | Türkiye's baseline was an oracle *because truth and feed share a source* — `score_helene.py` says it outright: "the truth was read from the sentence the extractor reads, and the baseline scored **0.000**". Helene fixes that: truth is Wikipedia's casualty table, the feed is AP prose, so `est_last_value` no longer reproduces truth by construction | **SCORED, and the result is that ASSOCIATION IS AT ITS CEILING**: scope gate takes pooled 314.5 → **29.3 deaths**, a random-removal control of the same size gives 244.7 (so the gate SELECTS), and the ground-truth oracle also gives **29.3** — headroom for better association **−0.1 deaths**. The residual is elsewhere: `NC_RESIDUAL.md` prices North Carolina at 52.4 achieved vs a **23.0 oracle floor** — **half of it is unreachable from this feed**, 25 deaths never appear in it and the largest figure published is 98 against truth 123. No extractor recovers a number nobody printed | **REPRICED 2026-11-14 on the Step C3 `casualty-multilingual` streams. The lower scope bound fires 0 times** (`down_ratio` 2–5, warmup 0 and 2) and the old sub-state figures (`"one"`, `"three"`, `"dozens"`) are not in these kept place streams. Helene pooled RMSE **97.24 deaths** (6/6) is 7 readings above 2× truth, filed under the wrong state (Florida 120, Georgia 70 and 230, South Carolina 48, Tennessee 57/215/250). The one too-small scored reading is a span of `166` read as `1`; dropping it with truth moves the pool to **100.12**. Closest-observation ceiling **28.76** (68.49 addressable). Türkiye **1,445.56 → 1,323.40** if the two pre-scale span errors are dropped with truth; ceiling **1,113.24**. Aegean **7.83** vs ceiling **7.58** (0.26 addressable). The residual on these streams is an upward mis-key the decode gate kept, plus span truncation |
| 14 | **docee trained at a 59-label menu on every GPU run** | `docee_event` is **96% of the classification collapse** (item 3), and until today docee offered 59 labels (no `none`) while docee_zh and turkish_event offered 60 -- for the SAME task, inside one run | **FOUND + FIXED 2026-09-22.** HF and local are now identical; the menu gate resolves the trainer's real file list and fails on the shipped data (`sizes=[59,60,60]`) | re-read item 3 against this: the collapse may be a menu inconsistency, not an intervention side-effect |
| 15 | **1.34% of gold surfaces never align** | a mention that misses the tokenized path is dropped with no error; `surface in text` reports these corpora as clean | **MEASURED 2026-09-22** with `tools/data/measure_surface_alignment.py`. bio_ner_relations 4.77%, paraloq_json 3.31%, chfinann 3.03%, biored 2.56% | repair only the EXTENDABLE 8.2%; SUBTOKEN must NOT be extended (changes the referent); TOKENIZATION 37.7% is a splitter question, and it is the largest bucket |
| 17 | ~~**Upstream main has 4 fixes we do not have**~~ **DONE 2026-10-14: all four arrived with the v2.1.0 merge (#31)** | two touch the record head and eval-loss, which are exactly what eb17 exercises | **ANALYSED 2026-09-22, deliberately not merged.** Merge base `3c913c7` (PR #141); 12 commits since, 7 substantive, one of them OURS (`9d54ecb`, PR #155, already here). Cherry-pick tested: `e1007d4` (classification decoding on node-budget exhaustion) and `d9b26b2` (choice/enum record fields collapsing to one document-wide answer) apply **CLEAN**; `f619651` (TypeError in `build_boundary_batch_metadata` for fallback records under eval-loss -- a fabricated `(0,0)` mention, and **we run eval-loss**) and `a7a69c3` (warn on fallback substitution) each conflict in **ONE trivial hunk** -- the `_create_fallback_record` docstring plus a ruff one-lining of `dummy_tokens`; resolution is take-theirs, and they must be applied in order since the second rewrites the first's docstring | Take all four as cherry-picks AFTER eb17 lands -- not a merge. **SKIP `7b400b7`**, a pure ruff pass touching runtime.py (625), processor.py (407), schema.py (93): ~1,100 lines of reformatting against files we rewrote, for zero behaviour. Also read `a7a69c3`'s OPEN ITEM: it says the fallback record omits `schema_special_positions`, so the layout declares a query the encoder builds no marker for, and the record is loss-neutral only BY ACCIDENT -- relevant because `error_policy: skip` is what creates fallback records in our configs |
| 16 | **EVENT ARGUMENTS: does the binding objective we ALREADY have work?** | strict argument F1 requires the argument to attach to the right trigger; we train that binding through the record head (`record_loss_weight` 1.0, instances seeded from the ANCHOR) | **STEPS 1-2 DONE, row was stale (re-verified in code 2026-10-01).** (1) Arg-C shipped as `eval_argc_external_*` (`56de584`; Trig-I/Trig-C/Arg-I in `cd8def7`), quarantined from the `event_*` heads. (2) ANSWERED on eb17, an `event_records: true` base (EVENT_ARGUMENT_DIAGNOSIS O2): strict argument F1 **0.1752** (0.2331 at anchor 0.1) vs the incumbent's 0.0991 -- **yes for Chinese** (CMNEE 0.2019, 88.4% of the pool), **no for English** (WikiEvents, CASIE, RAMS 0.0000), diagnosed as UNDER-LEARNING (S15), which eb18 (#21) is built to fix | **(3) eb18 read 2026-10-02/04:** the headline is still CMNEE (88.4% of argument gold); English arguments ~0.0016. The pairwise objective this row anticipated was BUILT as the junction layer (`JUNCTION_LAYER_SPEC.md`): p5link moved English to 0.0215 / 0.0275. Next: read eb19's blind test PER CORPUS -- never quote the headline without the English column |
| 22 | ~~**ARGUMENT threshold: make `record_field_threshold` reachable**~~ **BUILT 2026-10-02** | arguments were recall-starved at every measured operating point, and the one record knob moved instances and arguments together | `record_field_threshold_wins` (opt-in) routes all five field-gate sites (decode_group, the absent-able field filter, both choice-field calls) through `record_field_threshold`; anchor/object stay on the record gate. Eval-time key; `eval.py --record-field-threshold`. **Traced on eb18, 24 real val docs:** default and anchor-0.1 arms BIT-IDENTICAL to before; argument gate 0.1/0.05 keeps instances at 81 and trigger/type unchanged while argument F1 0.0678 -> 0.0916 / 0.1043 -- beats the old single knob (anchor 0.1: 0.0755, 231 instances, P 0.168). PROVISIONAL (eb18 under-trained, 24 docs) | sweep it per head on VALIDATION on the final base, then score the blind test once with a same-commit control |
| 18 | **Viewer: the model list was 50 behind -- DONE 2026-10-01** | it is how models are chosen, so a missing checkpoint is invisible rather than broken | `viewer/backend/sync_hub_models.py` adds every published GLiNER2 extractor (config.json `model_type: extractor`), keeps hand-written labels, reports but never deletes vanished entries. Run 2026-10-01: 125 on the Hub, 76 listed -> **49 added** (incl. eb17-best), 0 gone, 2 skipped -- `gliner2-eb16-composed` and `gliner2-warmstart-137k-realsynth-replay30-repaired` are EMPTY repos (only .gitattributes: created, never pushed) | re-run after each publish (eb18 when it lands); decide whether to delete the 2 empty repos |
| 19 | ~~**Viewer: one slider silently drives TWO gates**~~ **DONE 2026-10-02** | a user lowering `threshold` also loosened RECORD decode | The viewer has a **record (instance) gate** and an **argument gate**, each unchecked = follows the threshold, pre-set from the checkpoint's own `boundary_head` when it carries `*_wins`. Applied per request under a lock and restored after, so the cached model is never left changed. Traced over HTTP on eb18 x a CMNEE val doc: defaults (5 instances, 8 args) -> argument 0.05 (5, 10) -> defaults (5, 8) | the browser click path is type-checked, not clicked |
| 20 | **Viewer: structure fields came back empty -- RESOLVED 2026-10-01, NOT A DEFECT** | an empty structure reads as "the model found nothing" | **MEASURED through the viewer's own `extract()`** on casualty_docee val#9: `gliner2-casualty-multilingual` (trained on the structure) fills dead "2" / injured "26" at 0.5, 0.3 and 0.1, matching the text; `eb17-best` (never trained on casualty data) returns `{}` at 0.5/0.3 and junk at 0.1. An empty structure means the model does not know that schema. Two side observations, ONE document each, not yet claims: the doc's gold lists 2 of its 4 casualty reports (Paris 2/26 and Phachi 20 absent), and the training metadata anchors on `injured` where the viewer preset anchors on `dead` **GOLD GAP MEASURED 2026-10-01** (`tools/data/measure_casualty_gold_coverage.py`): of casualty_docee train's 34,635 paragraphs (one snippet each), 72.4% carry gold, **9.1% lose it to `_locate_in_slice` collisions** (a toll stated twice, e.g. "20 killed ... death toll of 20", has 2 hits and is dropped by design), and **14.0% (4,833) state a UNIQUE numeric toll with no gold** -- 1,570 of them in the FIRST paragraph, which the builder never mutes; val/test match (31-32% ungolded). Cost: training teaches those real tolls as negatives, and eval's DEFAULT gold menu (`_schema_from_gold`, fields = union of the doc's gold fields) still queries them, so a correct reading scores as FP. NOT eb18 (does not train casualty_docee); IS casualty-docee (the production EKF extractor), casualty-loc-split, loc-control. **ROOT CAUSE PROVEN 2026-10-01** (`tools/data/trace_casualty_gold_gap.py`, every paragraph traced to its `disaster_streams_docee250` source `gt`): casualty_docee was built at `9b2764e` (2026-08-09 19:37), **18 minutes BEFORE** `c5641a4` added `_standalone`; the pre-fix `_locate_in_slice` matched raw substrings, so small tolls collided with dates ("2"/"20" inside "2026") and were dropped. Replaying the pre-fix locator predicts record presence on 34,629/34,635 paragraphs (99.98%) and explains **all 3,756** unexplained ones; muting is ruled out (it arrived 2026-08-12, after the build). The builder is correct today; the CORPUS was never rebuilt. Smaller, separate: the realizer broke its exact-digits rule on 4.2% ("a couple" for 2, "four", "dozens") | **REBUILT 2026-10-01 (v2, Hub `6b09fd3`; v1 kept at `0ac8531`)** by `tools/data/rebuild_casualty_docee.py`, args recovered by reproducing v1 byte-for-byte (157 streams, 125/16/16, max_interference 3, seed 42). Unexplained paragraphs 3,756 -> **0**; coverage 72.7% -> 85.0%; 47 docs whose ONLY gold was read out of a larger number removed and 105 such fields dropped (all verified non-standalone); 0 real gold lost. Splits disjoint, 0 duplicates; pushed, hash-verified, restore-tested. **NEXT: re-score the incumbent casualty-docee on v2's test before any comparison** (v1 scores are void against v2); the realizer word-number gap (4.1%) remains |
| 13 | ~~**Chunking silently drops `record_metadata`**~~ **CLOSED -- FIXED 2026-09-22 (`aedcbb2`), row was stale** | every chunked long document lost record supervision silently | **RE-VERIFIED 2026-10-01 on real data** at eb18's window (4096 subwords, stride 3072): text2json 7,754 records -> 7,891 chunks, **0** without `record_metadata`; the same count on `aedcbb2^` gives **235** (the gate bites, and matches the fix's own measurement). casualty_docee does not split at this window. `aedcbb2` is an ancestor of eb18's `40b15e0`, so eb18 trains with the fix | none |

---

## 1. In flight

**Geometry / distance arms (launched 2026-10-22 ~15:20 UTC, 29dd303):** `eb22c-geomgelu-trace` -- DONE 20:45 UTC, NULL at one epoch (held-out junction gate above the control at every step but inside the seed floor at 16k), out of eb22d; and `eb22c-corefdist-trace` -- DONE 21:05 UTC: inside the floor on CASIE, +0.110 CMNEE held-out coref AUC over the control at 16k (beyond the matched-step spread, one step), mention link the only one above chance; resume-or-second-seed is the user's call (catalog); one epoch each on H100 SXM5, restartable epoch checkpoints to HF; reads = in-run junction gate / coref AUC lines vs the control + the 4k-16k re-score (catalog rows). Both are tier-2 candidates for eb22d (row 46) on their verdicts.

**Outside-review A/Bs (2026-10-22), one change each against eb22c-ddp-trace, 1 epoch, restartable:** Issue 1 `eb22c-encfix-trace` -- DONE 17:00 UTC, NULL inside the seed floor on every source, out of eb22d (catalog); Issue 4 `eb22c-colfix-trace` -- DONE 18:40 UTC, NULL at one epoch (held-out sibling contrast ends where the untrained controls end), out of eb22d; both on 1x H100 with checkpoint-epoch-1 to HF. Read = threshold-robust re-score at 4k-16k vs control + seed43 (catalog rows). The re-score of all 40 original checkpoints is DONE (A10, ~$2, catalog + autopsy section 9): the swing is the 0.3 readout on maven / cmnee / casie, DuEE excepted; triggers climb late and steadily on every run.

**Gradient-conflict measurement (row 41) -- DONE 2026-10-21, no conflict found (catalog).**

**Separation A/B and task_lr 4e-5 -- DONE 2026-10-22, both NULL inside a large seed floor (catalog).** Threshold-robust re-score of all checkpoints running locally (diagnose_checkpoint, precision kept). `gradient_conflict.py` on 1x H100 (bf16, batch
4, 48 batches) at eb22c-autopsy checkpoints 3,500 / 4,000 / 4,500 / 22,000 / 24,000; results publish to run-logs
`gradient-conflict/`. Two launches failed before work started (a JOB quoting bug, a laptop-only checkpoint path);
both boxes terminated themselves, ~4 min billed each; fixed 4317695 / e4a632c.

**Nothing else is running.** eb22c-autopsy is DONE (30k steps, ~$42). The office eb22c run is HELD by the user
until row 41 is decided. eb20 (office) and eb19 are history -- see the catalog.

## 2. Ready to launch

Nothing queued. eb17-best (2026-09-21) and eb18-balanced (2026-10-01) both ran; see the catalog.

**Standing note, still true:** `__getitem__` runs in FORKED workers, so the injector's counters
live in the child and `composition_line()` reads the parent's. A `[composition] ... 0/0 records`
line under `num_workers > 0` is an artefact of forking, NOT evidence that negatives failed. The
guard that works is `ExtractorTrainer._wired`, which runs in the parent.

## 3. P0 — blocks the next experiment

**`record_anchor_threshold` defaults to 0.5 and nothing calibrates it.** The record threshold
itself was swept and moved the 137k structure reference to 0.1119 at 0.1; the anchor cutoff
never got the same treatment, and it gates whether a record FORMS at all.

**NO BOX IS NEEDED: the sweep already exists** as
`tools/ekf_showcase/record_threshold_sweep.py`, and it was run 2026-08-20 on
`joint-boundary-mmbert-137k-clean` with a decisive result -- **1 of 40 windows yields a
matching record at the default 0.5, against 37 of 40 at 0.10.** So the entry's premise
("nothing calibrates record cutoffs") was stale, and two earlier drafts of it -- a $2 box,
then "once absneg4 frees the queue" -- were both wrong. Lambda boxes are independent and
self-terminating, so nothing frees a slot either.

**RUN 2026-09-21 on `eb16-eventrecords-tr`: FLAT.** 1 record at every threshold from 0.50
down to 0.01, 0 span-matched. That is NOT a threshold finding -- the probe's casualty/structure
schema does not engage this checkpoint's record head, which is supervised on EVENTS
(`event_records: true`). The honest reading is that the instrument does not apply here, not
that 0.5 is fine.

**A REAL INSTRUMENT BUG WAS FOUND AND FIXED ALONG THE WAY, and it was NOT the cause.**
`model.boundary_settings` and `model.boundary_head.settings` start as the SAME frozen object,
so `dataclasses.replace` rebinds only the model's and leaves the head holding the original --
and the decode path reads the head's. Proven by trace: after replacing, the model read 0.01
while the head still read 0.5. The sweep now sets both. **Fixing it did not change the flat
result**, so both statements stand: the bug was real, and it was not what made this sweep
flat. Third one-of-two-places bug found today.

**NEXT:** sweep on eb17-best once it trains -- the threshold should be calibrated on the model
that will ship it -- or build a probe whose schema actually engages an `event_records` head.
PICK ON VALIDATION, SCORE THE BLIND TEST ONCE.
PICK ON VALIDATION, SCORE THE BLIND TEST ONCE -- sweeping on test and quoting the best is
fitting the test set, and a "+0.049 win" on this programme already turned out to be exactly
that.

### Cross-event contamination — not blocked, and the readout is already fixed

Whole-article reading via `extract_long` binds casualty figures lifted from unrelated stories
sharing an article body.

**TWO STALE BLOCKERS, both cleared.** The entry read "Gated by item 0 (2026-08-17)" -- item 0
CLOSED 2026-08-19. The 2026-09-21 rewrite additionally mis-cited it as "item 4". And "fix the
unsound readout first" was done twice over, in `tools/ekf_showcase/event_binding_probe.py`:

- **2026-08-17, the scorer.** Signal C scored `bool(bound) and not OURS.search(bound)`, so it
  fired on any non-empty string lacking "helene". A casualty-trained record head has no
  `event` field in distribution and copies the anchor number in, so `'230'` counted as a
  caught cross-event and C read 9/11 on pure artifact. Now `validate_binding` keeps a binding
  only if it names an event the schema ALSO found, `_NUMERIC` rejects copied numbers, the
  `recs[0]` fallback is gone, and "bound nothing" is reported separately from "bound ours".
- **2026-08-20, the LABELS.** The ground truth itself was **27% correct on its own positive
  class** (3 of 11). All six `'230'`s were marked cross-event (Milton) when every one is
  Helene's OWN national total (truth 228, windows read "Helene death toll hits 230"); `'250'`
  likewise; one `'1,400'` is "1,400 LANDSLIDES", not people. It MISSED Maria's 3,000, the 1916
  hurricanes' 80 and a Taiwan typhoon's "dozens".

**CONSEQUENCE: every published score on this instrument is uninterpretable.** A detector
reading 3/11 might have found the three real cases or three of the eight false ones. That
includes the three signal results still quoted in `EKF_MHT_BUILD_RECORD.md` §27.2 (nearest
3/11 at 32.5% FP, only-competitor 3/11 at 31.3%, bound 2/11 at 26.5%) and the 2026-08-11
"4.7% cross-event of 106" figure. **Do not reuse either.**

**THE CORRECTED GROUND TRUTH** lives in `tools/ekf_showcase/helene_audit_labels.json`, keyed
by `sha1(value|normalised context)` so a label survives re-extraction. 86 occurrences:
64 helene, 11 non-casualty, **6 cross-event**, 5 unclear.

| span | belongs to |
|---|---|
| 3,000 | Hurricane Maria, Puerto Rico |
| 1,400 | Hurricane Katrina |
| 80 | the **1916** Appalachian hurricanes |
| dozens | Typhoon heading to Taiwan (injuries, not deaths) |
| at least 16 | Bosnia floods/landslides |
| at least two | Hurricane John, Mexico |

**EXTERNAL ANCHORS LOOK RIGHT, and the two are complementary.** Against the corrected six:
spatial (outside Helene's six-state footprint) catches 5/6, temporal (outside Sept 2024)
catches 3/6, **composed 6/6** -- the one spatial misses is the 1916 Appalachian hurricanes,
IN the footprint and 108 years early, which is exactly what temporal is for. This matches the
pattern that external-anchor checks work where text-proximity inference does not: the temporal
filter already took Izmit from 15 false bindings to 3 with zero genuine losses, while all
three text signals infer ownership from the words near the number and Helene articles
routinely name Milton and Katrina for comparison.

**CAVEAT, and it is the one that matters.** That 6/6 is a feasibility analysis over the places
and dates recorded in the audit's own `why` fields -- NOT an end-to-end run. A real filter must
EXTRACT place and date per observation, and that extraction can fail. **The false-positive rate
against the 64 genuine observations is unmeasured, and FP is precisely where all three prior
signals died** (3/11 recall at 26-32% FP). Recall on six cases proves nothing on its own.

### RE-RUN 2026-09-21, against the corrected labels -- the text signals are dominated

`whr778/gliner2-base-v1-casualty-docee`, 104 observations, audit classes
{cross-event 6, helene 82, non-casualty 12, unclear 4}:

| signal | catches cross-event | FP on genuine Helene |
|---|---|---|
| A nearest is a competitor | 3/6 | 19/82 = **23.2%** |
| B only a competitor named | 3/6 | 16/82 = **19.5%** |
| **C bound event is a competitor** | **0/6** | 1/82 = 1.2% |
| C-raw (unsound, diagnostic) | 3/6 | 32/82 = 39.0% |

**C IS DEAD.** Honestly scored it catches NOTHING -- for all six cross-event cases it either
bound nothing (3) or named something the schema never found (3). Its old 9/11 was pure
artifact, and the fix is confirmed working by the fact that C-raw still reads 3/6 at 39% FP
beside it.

**A AND B CAP AT 3/6, and the per-case detail says why:**

    '1,400'        nearest='Hurricane Katrina'    caught
    '3,000'        nearest='Hurricane Maria'      caught
    'at least two' nearest='John'                 caught
    'at least 16'  nearest='Hurricane Helene'     Bosnia is a PLACE, not a storm
    'dozens'       nearest='Hurricane Helene'     Taiwan typhoon, not named nearby
    '80'           nearest='None'  events=[]      1916 -- names no event at all

**THE DECIDING RESULT: A/B's three catches are a STRICT SUBSET of spatial's five.**
Katrina -> Louisiana, Maria -> Puerto Rico, John -> Mexico are all outside the six-state
footprint, so spatial gets those three PLUS Bosnia and Taiwan, and temporal gets the 1916
case. The text signals find less, at 19.5-23.2% false positives -- roughly one genuine
observation in five discarded. **They are dominated and should not be shipped.**

### SPATIAL ANCHOR BUILT 2026-09-21 -- `tools/ekf_showcase/spatial_anchor.py`

The pipeline ALREADY binds every observation to a place; that is what `event_key` is. So the
anchor needs no extraction and no model call: is that place inside the event's footprint? The
footprint and its 38 aliases come from the event's own `rollup.json`, not an invented
gazetteer -- `hierarchy.parts` is the six states, aliases map `asheville` to `north carolina`
and `carolinas` to `__aggregate__`.

| signal | catches cross-event | FP on genuine | model call |
|---|---|---|---|
| A nearest is a competitor | 3/6 | 23.2% | no |
| B only a competitor named | 3/6 | 19.5% | no |
| C bound event is a competitor | 0/6 | 1.2% | yes |
| **SPATIAL** | **4/6** | **1.2%** | **no** |

**Strictly better than A and B on BOTH axes**, and cheaper than C, which catches nothing.

    at least two   event_key=mexico                 FLAG
    3,000          event_key=puerto rico            FLAG
    at least 16    event_key=bosnia                 FLAG
    1,400          event_key=reading pennsylvania   FLAG   (Katrina)
    dozens         event_key=tennessee              pass   <- MIS-ASSOCIATED upstream
    80             event_key=north carolina         pass   <- 1916, TEMPORAL's job

**ABSTAINING IS LOAD-BEARING.** `event_key` is sometimes a TYPE (`Storm`, `Floods`) rather
than a place -- `collapse_type` territory. Those carry no spatial evidence and are passed,
never flagged; 5 genuine observations abstain this way. Flagging them would manufacture
exactly the false positives that make A and B unshippable.

**THE ONE FALSE POSITIVE IS ALSO AN UPSTREAM BUG**, not a filter error: a genuine Helene
figure of 180 is keyed `scotland`. Both remaining misses and the single FP are association
errors, so the ceiling here is set by the keying, not by the test over it.

### TEMPORAL ANCHOR ADDED -- one case, and the naive version does NOT work

| anchor | catches | FP on genuine |
|---|---|---|
| SPATIAL | 4/6 | 1/81 = 1.2% |
| TEMPORAL (year < 1950) | 1/6 | 0/81 = 0.0% |
| **COMBINED** | **5/6** | **1/81 = 1.2%** |

**The permissive version reproduces the A/B failure exactly.** 10 of 81 GENUINE Helene
observations carry a non-2024 year, essentially all in a comparative clause -- "Helene is
already the deadliest hurricane to hit the mainland U.S. since Katrina in 2005", "Helene
passed the 35 killed after Hurricane Hugo" (1989). **The year is attached to the COMPARISON,
not to the figure**, which is the same proximity-is-not-attachment problem that caps A and B:

    a year < 2010 in context    2/6    9/81 = 11.1% FP
    a year < 2000               1/6    2/81
    a year < 1950               1/6    0/81

Only an ANCIENT year survives. `temporal_flag` therefore returns True or ABSTAINS and never
False -- absence of an old year is not evidence a figure is current, so the signal can only
ADD to spatial, never overrule it.

**STATE THE EVIDENCE HONESTLY: this rests on ONE positive** (`'80'`, the 1916 Appalachian
hurricanes). The sharpness of the threshold -- 11.1% FP at 2010 against 0% at 1950 -- is
itself a fragility signal. It is a conservative complement to the spatial anchor, not a
validated signal in its own right, and it adds exactly one case.

**WHAT REMAINED WAS NOT A DETECTION PROBLEM -- and the cause is now found and fixed.**
The single miss and the single false positive were both upstream association errors, and they
share ONE mechanism: **AP embeds a rail of unrelated headlines INSIDE the story body**, and it
is flattened into the text with no separator.

    dozens   keyed `tennessee`  -- "RELATED COVERAGE Typhoon headed to Taiwan injures
                                    dozens ... 11 workers at a Tennessee factory ..."
    180      keyed `scotland`   -- "... paired at pro-am event in Scotland More than 180
                                    people have been killed from Hurricane Helene ..."

A genuine Helene figure took its place from a GOLF headline. The boundary is unrecoverable
downstream -- the headlines run together with no punctuation -- so the fix belongs at
HTML->text time, where the rail is a DOM node (`build_helene_feed.plain`).

**TWO TRAPS, both measured before committing:**

- **Strip by text and you lose more than you gain.** 74% of articles carry the marker, and
  11 of 106 `dead` observations sit within 400 chars after one -- 7 of them GENUINE. Dropping
  everything after the marker would discard 7 real observations to remove 2 cross-event ones.
- **`contains(@class,"Enhancement")` is too broad.** It also matches `LinkEnhancement`, an
  inline link inside the prose; stripping those deletes real article words ("Broadway",
  "assassination attempts"). Measured 26-48 nodes per article against 1-2 for the block
  selector. The committed xpath targets `@data-gtm-region="RELATED COVERAGE"` and
  `div[contains(@class,"PageListEnhancement")]` only.

**A SECOND LATENT DEFECT, found in passing: `lxml` was never declared.** Without it `plain()`
fell back to stripping every tag with NO structural selection, returning navigation, rails
and footer as article text -- a 26,598-character median document against 5,100, which is how
an article about a four-day workweek comes to "name" Florida and Georgia. It now RAISES
instead of silently producing a feed worth nothing, and lxml is a declared dependency.

**VERIFIED on the real article**: `RELATED COVERAGE`, `Scotland` and `Typhoon headed to
Taiwan` are all gone, and the 180 figure now sits in clean body prose.

### THE REBUILD WAS ATTEMPTED AND MUST NOT BE INSTALLED

The feed rebuilt cleanly and offline from cached HTML: 70 -> 65 rows, 375,609 -> 332,419
chars, and `RELATED COVERAGE` present in 52 rows -> **0**. **The 5 dropped articles are a
CORRECTION**, every one off-topic and qualifying only because the rail injected Helene states
and toll words into it -- "Georgia Supreme Court restores near-ban on abortions"
(has_toll=True, states=[NC, GA]), "Elon Musk makes first appearance at Trump rally"
(has_toll=True, states=[NC, SC]).

**But the pipeline re-run cannot be installed, and a CONTROL is what showed why:**

| run | dead obs | joined to audit labels | cross-event |
|---|---|---|---|
| committed artefact | 106 | 102 | **6** |
| control: OLD feed, current config | 47 | 27 | **0** |
| rebuilt: new feed, current config | 44 | 22 | **0** |

**The current configuration extracts NONE of the six cross-event observations -- from the old
feed either.** So the text change costs 3 observations (47 -> 44), not 62; the other 59 and
all six positives are lost to a configuration difference. Overwriting the cache would destroy
the basis for every cross-event measurement and orphan 80 of 86 hand-assigned audit labels.

**The committed `tracked_rollup.json` is IRREPRODUCIBLE.** It records only `feed`,
`associate` and counts -- no models, thresholds or flags. `run_pipeline` now writes an
`invocation` block (args, argv, git_commit) and the artefact I produced carries it, but the
committed one predates that. Same class as the `eval_provenance` defect, in a different
pipeline, and already fixed going forward.

### BOTH ANCHORS ALREADY EXISTED -- I duplicated them

    --scope-filter   "drop observations keyed outside the rollup's declared hierarchy.
                      Needs --rollup. 4/6 cross-event at 7.3% FP on Helene, no model."
    --event-year     "reject casualty figures whose nearest date predates this year ...
                      The 1999 Izmit toll was tracked as a 2023 figure in every Turkiye
                      configuration until this existed"

`--scope-filter` IS the spatial anchor; `--event-year` IS the temporal one, and better
engineered (nearest date to the span, with slack). I missed them by searching the probe files
and "association" rather than the pipeline's flag list.

**What survives as new work:** the `--scope-filter` figure of **7.3% FP predates the
2026-08-20 label correction**; re-scored against the corrected labels it is **4/6 at 1.2%**.
That is the same uninterpretability that voided the three text signals. `spatial_anchor.py`
is therefore worth keeping as a SCORER against the audit labels -- which no flag does -- but
its filter logic should defer to `--scope-filter` rather than reimplement it.

**NEXT:** re-score `--scope-filter` and `--event-year` in place, on an artefact that still
carries the six positives. Do NOT regenerate that artefact until the configuration which
produced 106 observations is identified.

31 tests.

## 4. Open experiments, cheap

- **BCE vs decoded event F1, frozen checkpoint** — added 2026-12-23. Local measurement, no new trainer. On one `eb23a` event fine-tune, same val docs, injection off: log candidate/record BCE, proposal hit rate, greedy `event_trigger` and `event_argument` strict micro-F1, and entity strict micro-F1. An outcome-RL arm waits on that gap. See [[EVENT_OUTCOME_RL]] §6 and TODO row 52.

- **`candidate_pool: shared` — CLOSED, REFUTED, 2026-09-21 (all 3 arms).**
  Operating point verified identical (threshold 0.3, test, 2,831 records, same box):

  | head | per_query | shared | delta |
  |---|---|---|---|
  | entity | 0.1788 | 0.1043 | **−0.0745** |
  | event_trigger | 0.7064 | 0.6769 | −0.0295 |
  | event_argument | 0.3537 | 0.3446 | −0.0091 |
  | event_type | 0.9748 | 0.9693 | −0.0054 |

  **0 up / 3 down.** The hypothesis was that `per_query` makes entity and event queries
  compete for candidate budget, so `shared` should RECOVER argument recall; measured, it makes
  `event_argument` slightly worse and `entity` much worse.

  **QUOTE THE ENTITY NUMBER ONLY.** Those floors were measured on the 18,786/20,602-record
  blind test and this probe scores 2,831 records -- roughly 2.7x the noise by support alone --
  so the trigger and argument deltas may sit inside a properly-scaled floor. Entity's −0.0745
  survives that rescaling; the others should not be claimed.

  **BOTH GATES DISCRIMINATED**, which is what attempt one could never do: treatment
  3.853e+00, control exactly 0.000e+00 ("control confirmed inert on the shared pool, as
  designed"). So this is a real reading of a live treatment, not an arm that failed to switch.

  **`shared-long` (4 epochs) answered the last question: more training does not rescue it.**

  | head | per_query (2ep) | shared (2ep) | shared-long (4ep) | 4ep vs 2ep control |
  |---|---|---|---|---|
  | entity | 0.1788 | 0.1043 | 0.1353 | **−0.0435** |
  | event_trigger | 0.7064 | 0.6769 | 0.6882 | −0.0182 |
  | event_argument | 0.3537 | 0.3446 | 0.3625 | +0.0087 |
  | event_type | 0.9748 | 0.9693 | 0.9765 | +0.0017 |

  Doubling the epochs recovers only part of the entity loss and **still trails a control with
  HALF the training** by −0.0435. The nominal gains on argument and type sit inside the floor
  once rescaled for a 2,831-record test set. Operating point verified identical on all three
  (threshold 0.3, test, 2,831 records, one box).

  **VERDICT: do not ship `shared`.** The hypothesis -- that `per_query` makes entity and event
  queries compete for candidate budget, so one document pool would recover the 30-35% of
  argument recall an entity menu costs -- is refuted. `per_query` stays the default, and the
  `shared_pool_builder` tensors that sit untrained in every checkpoint are confirmed to cost
  nothing worth recovering. **~$6 for a question open since a guard wrongly called
  `candidate_pool` structural.**
  **The gate has PASSED on arm 1: `shared-pool grad norm 3.853e+00`.** That matters more than
  it looks: `shared_pool_builder` exists in every checkpoint and receives NO gradient under
  `per_query`, so an arm that failed to switch is indistinguishable from one that switched and
  did nothing — attempt one died on exactly that confusion. A non-zero reading proves the
  treatment is live before any result is believed.

  Three arms (shared 2ep, perquery 2ep, shared-long 4ep), 1,260 steps per epoch at ~20 min,
  so ~2.7h and **~$6** — not the ~$4/1.5h first estimated. The control is re-run on the SAME
  box deliberately: attempt one's control was bf16 on an A10, so reusing it would confound
  card with treatment. Note the script's header comment claims it runs only the two `shared`
  arms; `ARMS` actually defaults to three. The code is right, the comment is stale.
- **Negative documents** (data, not decode) for cross-event contamination.
- **Base-word positive/negative samples** — a different granularity, aimed at noun-phrase
  boundaries rather than event interference.
- **A lower `task_lr` on warm stages** — 5.0e-4 was tuned for cold heads and the relation head
  regresses −0.037 in the warm start.

## 5. Data debt

- **Adverse-event corpora, possible future task** — added 2026-12-23. Reviewed after [arXiv 2506.14900](https://huggingface.co/papers/2506.14900). Not converted. Candidates and constraints are in TODO row 53. CADECv2 is the span corpus with an official split. CADEC is downloadable and not redistributable. BioDEX, SIDER, FAERS, and VAERS are not span-annotated extraction sets. SMM4H needs registration. The paper’s own DataLoch summaries are not a download.

- **The purchased NER gold: both reasons for leaving it idle turned out to be wrong**
  (checked 2026-09-21).

  **1. The flag already exists and is already in use.** `partial_annotation` is documented in
  `build_negative_pools.py` and live in roles2/roles3: a corpus declared partial for a
  dimension "contributes POSITIVES to the dimension while being refused as a source of
  NEGATIVES for it". Nothing needs building.

  **2. It is a corpus SWAP, not an addition, and the exhaustiveness bar is already met.**
  `cmnee_ner` IS `cmnee` plus entities -- the same 9,281 documents (99.9% overlap), the same
  19,422 events -- and `cmnee` currently contributes **ZERO** entity mentions. Same for
  `duee_ner`/`duee`. Swapping adds **167,315 entity mentions, +23.7%** of the base's entity
  supervision, already paid for at $6.92.

  Probed for exhaustiveness *within an offered label*, which is the only risk that matters
  because the menu is built from the record's own gold keys:

  | corpus | annotated/doc | missed/doc | missed as % of annotated |
  |---|---|---|---|
  | cmnee_ner | 13.0 | 4.23 | **32.4%** |
  | duee_ner | 4.1 | 0.29 | **7.1%** |
  | **docee (already used as supervision)** | 8.7 | 2.87 | **33.0%** |

  `cmnee_ner` is exactly as exhaustive as `docee`, which supplies 26.9% of the base's entity
  mentions today; `duee_ner` is 4.6x cleaner than both. So the bar excluding them is one the
  incumbent mix does not clear either. The probe is an UPPER BOUND -- a string match is not
  proof of the same entity in context, and this methodology once read 35.8% loose against
  0.25-0.6% tightened -- but the comparison between corpora is fair, being the same probe at
  the same settings.

  **Note the `entity_types` decision still stands and is different.** `merge_entity_types.py`
  writes a typing SIGNAL rather than an `entities` block because it attaches types to
  argument spans for the typed margin; that is not the same as using a corpus's own entity
  gold as supervision.
- **`turkish_event` REPAIRED 2026-09-21** (`tools/data/repair_turkish_surfaces.py`). The
  `max_len` diagnosis was wrong: the annotator lemmatised the LABELS but not the TEXT, so
  gold read `mesafe` where the document reads `mesafenin`. 234 of 235 failures were the gold
  surface being a prefix of a longer word, every failing position well inside the window,
  0 case-only, 0 genuinely absent.

  Train+val went **93.02% -> 99.83% aligned, 9,648 mentions recovered**; 88 derivational
  repairs were REFUSED and left for `skip` (`futbol` -> `futbolcunun` is football -> of the
  footballer). TEST DELIBERATELY UNTOUCHED and verified byte-identical -- repairing it would
  move the blind set, and would buy nothing, since those surfaces score zero either way.

  **`tools/data/augment_baseword.py` had already written down this exact failure**: "never
  lemmatize text and label strings in separate passes ... the passes diverge and the label
  stops matching", and "a mention it cannot find is silently dropped -- it quietly shrinks
  supervision and reads as 'augmentation did not help'." The RAMS base-word corpus avoids it
  by rebuilding text and labels from the SAME token list. That is also the dup-control
  experiment (lemma beat dup-control +0.0119 strict argument, PROVISIONAL).

  REMAINING: `data/turkish_event.{train,val}.jsonl` now differ from the HF mirror
  `whr778/turkish-event`, which still holds the unrepaired originals. Re-upload when convenient.

- **`biored` aligns at 97.4%** and only 8 of its 126 failures are the prefix pattern, so it has
  a DIFFERENT cause. Not yet diagnosed.

## 6. EKF / casualty line

- **§10's crux is reopened and §14 does not reproduce.** The harder-regime ablation concluded
  the EKF's edge *widens* under unreliability; that does not hold on real streams.
- **Exposure counts are not casualties** — 12 of Helene's 106 `dead` observations are audited
  non-casualty (six are exposure figures), and the schema has nowhere to put them.
- **No benchmark can score the filter.** Türkiye's baseline was an oracle by construction:
  truth read from the sentence the extractor read.
- **Regional disaster profiles as a plausibility prior** — an operator observation, recorded
  as an idea. The flag-not-veto mechanism it needs already exists twice and is switchable.
- **Do NOT buy scope labels under the current scheme** — settled by a $2.25 dual-label probe.
- **Event forecasting sits after tracking** — specified 2026-12-23 in [[EVENT_FORECASTING]]. The EKF pipeline is the first step. The forecast stage, the truncated-feed harness, and the forecast metric are unbuilt.

## 6b. Closed 2026-09-21 by a cheap local check

- **`biored`'s 97.4% alignment: DIAGNOSED, and NO ACTION.** 108 of 126 failures are
  "word-bounded but the tokenizer splits it differently" -- biomedical hyphenation, where the
  gold marks a SUB-TOKEN of a compound: `'mannose'` inside `'mannose-binding'`,
  `'Catecholamine'` inside `'Catecholamine-induced'`, `'-31T/C'` inside `'IL1B-31T/C'`. This is
  NOT the Turkish case and must not be repaired the same way -- extending `'mannose'` to
  `'mannose-binding'` changes a chemical into a binding property, exactly like the derivational
  repairs that were refused. Splitting on hyphens would change tokenisation globally. At 126 of
  4,927 mentions on a corpus that is 0.7% of the base, leave it.

- **Chunking units: the claim is CORRECT and the configs are now right.**
  `gliner2/training/chunking.py` line 26 states "Window / stride are measured in **subword
  tokens**", and the function is `chunk_text_by_subwords`. The "word window" comments the
  entry complained about have since been fixed -- every current config says subword.

- **Classification inheritance is REAL but INERT at the current window, so it does NOT explain
  the docee collapse.** `chunking.py:200` copies a document's `classifications` verbatim to
  every chunk with no check that the fragment supports the label, which is genuine injected
  label noise. But the +124.5% figure was measured at a 384/256 window on deberta. At eb17's
  4096-subword window, measured over 1,200 documents each:

  | corpus | median subwords | % chunked |
  |---|---|---|
  | **docee** | 646 | **0.2%** |
  | chfinann | 336 | 0.0% |
  | docfee | 1,198 | 6.0% |
  | docee_zh | 620 | 2.2% |

  docee is barely chunked at all, so this mechanism cannot be behind its −0.333. Recorded so
  nobody chases it. It WOULD matter again at a small window.

- **"Boundary beats span at 10K": the entry MIS-CITES it, and the claim is stronger than the
  entry suggests.** The live claim (`PROJECT_HISTORY` line 793) compares **0.177 against
  0.050** -- the span curve's 10K point -- not 0.158. That is +0.127, **6.4x the +/-0.02
  single-run variance**, and the same passage had already retired every marginal claim on that
  curve ("no point-to-point difference on it is interpretable"). It appears in PROJECT_HISTORY
  only, NOT in PAPER_0 or RESEARCH_PROGRAM, so it has not propagated.

  **What remains genuinely unverified is the same-test-set question**: 0.177 and 0.050 come
  from different experiments, and a support mismatch (3,527 against 20,845) invalidated a row
  of this very curve once. Re-derive on a shared test set before it goes near Paper 0 -- but
  it is not the marginal claim the entry described.

## 7. Research direction

- **Event forecasting** — added 2026-12-23. Use the EKF tracked history as the first step, then forecast a future quantity or a future event type. First scored question: at cutoff `t0`, predict Helene / synthetic death toll at `t0+h`, against hold-forward of the EKF mean. See [[EVENT_FORECASTING]] and TODO row 51.
- **Outcome-supervised RL for event training** — added 2026-12-23. Possible future experiments: measure the BCE vs decoded-F1 gap, then SCST / MRT / GRPO on decoded event F1 if the gap is real. See [[EVENT_OUTCOME_RL]] and TODO row 52.
- **Adverse-event corpora** — added 2026-12-23. Possible future data task: BioDEX, CADEC, CADECv2, SMM4H, SIDER, FAERS, VAERS. See TODO row 53.
- **Does a fine-tune need an explicit regularizer, or is early stopping enough?**
- **Chunking distorts the real-news arm** — `window_size`/`stride` are **subword tokens, not
  words**, and the configs' comments say "word window". Measured, and not where expected.
- **We cannot compare event arguments to the literature** because we do not compute the
  metric the literature reports.
- **RESUMED 2026-10-04 -- the trigger-anchored argument line** (briefly held for design C). Built, opt-in:
  `proposal_gold: identity` (p2fast null, right direction), `absent_reduction`, `record_negative_instances`
  (K=8: precision +0.12, recall -0.016), `record_role_hard_negatives` (p3arg: argument recall +0.016*,
  F1 +0.023* -- the eb19 base candidate). Next: eb19 recipe = eb18 + `record_role_hard_negatives: 8` (negatives
  retune TESTED 2026-10-04 p4neg: net NEGATIVE at K=2/4/8@0.25 -- dropped; false triggers 52-74% of wrong-trigger
  attachments remain open); decode-time pooling (boundary share
  14-26%) -- TESTED 2026-10-04, NEGATIVE, dropped; existence head ON HOLD (`EXISTENCE_HEAD_SPEC.md` section 5: argument evidence still AUC ~0.5).
- **DONE 2026-10-05 -- the junction layer (`JUNCTION_LAYER_SPEC.md`, built 21f357e, A/B p5link).** The trigger->argument
  score was role fit with a weak join (per-column junction AUC 0.58-0.63; pair term below chance in-row). The junction
  + column loss lifts it to 0.74 / 0.77 and gives argument F1 +0.035* (English arguments move for the first time).
  In eb19 at column weight 0.3 -- RUNNING since 2026-10-05.
- **PARKED -- design C (events as slots: anchorless records).** The structural fix for the shared root cause
  (event identity = a trigger mention). Found 2026-10-04: events are hard-wired natural
  (`processing/records.py` `_event_record_cfg`); anchorless = 32 learned slots, one attention layer,
  `object_head` + Hungarian matching on EVERY slot, trigger becomes an ordinary (list) field; eb18 never
  trained a single anchorless/latent group, so the slot heads are at random init. Anchorless was A/B'd ONCE
  (0ca9447, 2026-08-10, casualty STRUCTURES not events, 9-doc probe): natural 7/9 instances, anchorless
  1/9, cause never established. **Resume with a free diagnostic first:** switch to let events run
  anchorless, trace one real event batch (Hungarian assignment, object vs field loss, slot divergence),
  then a one-document two-event overfit on CPU. No GPU until that passes.
- **Matryoshka representations (added 2026-10-04, explore AFTER the argument fix lands).**
  [Matryoshka loss](https://sbert.net/examples/sentence_transformer/training/matryoshka/README.html)
  trains nested prefixes of an embedding (e.g. 768 -> 256 -> 64) so a truncated prefix still works.
  The owner's prior: nearly all of a full embedding's signal fits in 64 dimensions. Two possible
  payoffs here, to be measured separately:
  1. *Speed of queries.* Encode a document once, cache its span/candidate states at 64 dims, and
     score many label menus by cheap dot products (the "full taxonomy" deployment case). Note the
     encoder dominates compute, so truncating head dims alone buys little; the win is in reuse.
  2. *Signal concentration.* Forcing the label/query and candidate states into a shared 64-dim
     prefix may regularise the many-label heads.
  **Measure first, before training anything:** the effective rank (PCA spectrum) of eb18's query
  states and candidate states on real batches. If 64 components already hold ~all the variance,
  truncation may need little or no retraining; if not, Matryoshka training is the lever.
  Trigger: after event_argument is fixed, so an argument regression is not confounded with it.

## 8. Tracked, not dropped — the beam-aware / structured loss (Phase B)

**The argument that made this interesting no longer holds, and the entry used to claim the
opposite.** It read: *"Phase B is now MORE interesting, not less — every measurement of the
beam to date ran with its scalar constraints disconnected."* Two things have happened since:

1. **The disconnected constraints were fixed**, and the decode-arms run then measured that
   **joint matches greedy on all seven heads**. So the null is no longer "a null about a beam
   with its constraints off" — it is a null about a beam with them on.
2. **The strongest candidate constraint was refuted.** TypedRole has almost nothing to act on:
   the probability mass on type-disallowed candidates is median 0.00003 / mean 0.00284, so the
   model already ranks them near zero. See [[OPTION_2_TYPED_ROLE_CONSTRAINTS]].

**What survives is narrower and still real:** the beam decodes JOINTLY over candidate scores
trained GREEDILY, so nothing in training ever optimises for constraint satisfaction. That
train/test mismatch is a genuine structural argument for putting the beam in the loss. But it
is now the *only* argument, and the constraint it would enforce has been measured to be nearly
inert. Treat Phase B as **lower priority than it was**, not higher.
