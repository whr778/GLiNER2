# Event density filter: Gaussian / GMM as a decode-time gate

**Status 2026-12-26:** historical record of the work named in this file. Current event-line state is in `WHITE_PAPER_EVENTS.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, and `EXPERIMENT_CATALOG.md`. Claims in this file that name a live base or a next run are frozen at the date of the work.

**Status:** measured 2026-12-20. The per-type train-fit / val-pick / once-scored test is **NEGATIVE**. At the frozen val pick, test treatment precision is `0.4168` vs control `0.5608` (delta `-0.1440`, floor ±0.02). GMM k=2 precision is `0.4833` (delta `-0.0775`). Paper for the question: can Ng-style anomaly detection filter event extractions?

Companion to [[EXISTENCE_HEAD_SPEC]] (arguments do not vouch for the trigger), [[EB22C_SCORE_LEVEL_AUTOPSY]] (the trigger score LEVEL drifts across a fixed gate), and [[MENU_SPEC]] (a full menu over-fires). Rows in [[EXPERIMENT_CATALOG]].

## 1. The idea

In Andrew Ng's anomaly-detection lecture the samples are continuous aircraft-engine measurements. Fit a Gaussian (or a GMM, when the normal class is multimodal) to **normal** operation, then flag a sample whose density \(p(x)\) sits below \(\epsilon\).

The event analogue: treat each decoded event instance as a sample, take continuous measurements from it, fit the density of gold-matching extractions, and drop instances that look unlike gold.

## 2. What decode already does

In natural mode an event instance *is* a trigger candidate. `decode_group` keeps it when the trigger probability clears a threshold:

```1112:1117:gliner2/models/boundary/records.py
    obj_prob = torch.sigmoid(group.object_logits.detach() / temperature).tolist()
    select_thr = object_threshold if group.spec.mode == "anchorless" else anchor_threshold
    order = sorted(range(ni), key=lambda i: (-obj_prob[i], i))
    selected_instances = [
        inst for inst in order if obj_prob[inst] >= select_thr
    ]
```

That threshold is already a one-dimensional cut on a continuous score. A Gaussian on trigger confidence alone is a smoother version of the same gate. A useful density filter has to use **other** measurements: argument count, argument confidences, trigger length.

The existence-head prerequisite already failed on this point: on eb18, argument evidence separating gold from false triggers had AUC ~0.5 ([[EXISTENCE_HEAD_SPEC]]).

## 3. Ng's conditions, against this task

The engine method works when three things hold: normal samples form a compact cloud, anomalies sit outside it, and anomalies are rare.

| condition | engines | event extractions |
|---|---|---|
| compact normal cloud | yes, by construction of a healthy engine | gold `n_args` is skewed, with a long tail |
| anomalies outside the cloud | failures leave the operating region | false triggers often sit inside the gold cloud |
| anomalies rare | yes | at floor 0.3, false instances are the majority |

An unsupervised fit on whatever the model emits therefore learns the false cloud.

## 4. Gold events are not a Gaussian blob

Counted on the gold files, 2026-12-20. `n_args` is the number of argument fillers on the event.

| corpus | events | `n_args` mean | `n_args` median | `n_args` max | gold with 0 arguments |
|---|---:|---:|---:|---:|---:|
| WikiEvents train | 3,191 | 1.39 | 1 | 10 | 500 (15.7%) |
| WikiEvents dev | 345 | 1.24 | 1 | 8 | 84 (24.3%) |
| CASIE train | 6,708 | 2.68 | 2 | 22 | 619 (9.2%) |
| CASIE val | 838 | 2.62 | 2 | 14 | 74 (8.8%) |

WikiEvents train `n_args` histogram: `{0: 500, 1: 1426, 2: 907, 3: 267, 4: 72, 5: 15, 6: 1, 7: 1, 8: 1, 10: 1}`. A Gaussian fitted to that distribution treats a legitimate 0-argument event and a legitimate 10-argument event as unusual. CASIE has the same shape with a longer tail.

CASIE splits used below: `casie_off` train 798 / val 95 / test 107. Unique texts 797 / 95 / 107. Train has one duplicated document. Cross-split overlap of input text is 0 / 0 / 0.

## 5. Pooled probe, 24 CASIE val documents

Checkpoint `whr778/gliner2-casie-eb23a`. Full CASIE event menu from the checkpoint `default_schema`. Floor `0.3`, confidences on, `chunk_size=4096`, `global_decode=True`. Fit on docs 0–11, score docs 12–23. Features: trigger confidence, argument count, mean argument confidence, max argument confidence, trigger character length. Gold match is strict `(mapped event type, trigger text)`.

At floor 0.3 the model emitted **950** trigger instances: **198** strict gold matches and **752** false (**79.2%** false).

Held-out separation, gold vs false (**AUC**):

| score | held-out AUC |
|---|---:|
| trigger confidence | **0.801** |
| Gaussian fitted to gold features | 0.736 |
| GMM, 2 components, gold fit | 0.722 |
| GMM, 3 components, gold fit | 0.730 |
| Gaussian fitted to all predictions (Ng-style) | 0.548 |
| mean argument confidence | 0.537 |
| argument count | 0.578 |

On all 24 documents, trigger-confidence AUC was 0.818 and mean argument confidence AUC was 0.537.

A Gaussian cut that kept the densest 90% of fit-gold events, scored on the held-out 12 documents: kept 82/99 gold and 178 false (**precision 0.315**, **recall 0.828**). Raising the existing trigger threshold to `0.75` on the same held-out rows: **precision 0.358**, **recall 0.869**.

The Gaussian dropped real gold events whose argument counts sit in the tail, including `Cyber.Ransom` / `demanding` (trigger confidence 0.997, 11 arguments), `Cyber.Ransom` / `a ransom is paid` (0.971, 14 arguments), and `Cyber.Phishing` / `lure` (1.000, 10 arguments). High-confidence false events stayed inside the gold cloud. On the first val document, gold `were hit` scored 0.992; false `a campaign` scored 0.987 with 3 arguments. That 743-character article is the same CASIE document [[MENU_SPEC]] used for the full-menu over-fire.

This probe pooled every event type into one Gaussian, and it decoded with `extract_events` rather than the eval path. CASIE has five types, and their gold `n_args` means differ (`Cyber.Ransom` 2.07 vs `Cyber.DiscoverVulnerability` 3.10 on val). A pooled Gaussian can treat a normal Ransom event as unlike a normal Discover event. The remaining honest test is section 9.

A harness smoke on 2026-12-20 used the eval decode path (`batch_extract_long`, `chunk_size=4096`, `global_decode=True`). Val doc 0 gold mapped to `[('Cyber.Phishing', 'were hit'), ('Cyber.Phishing', 'spear-phishing'), ('Cyber.Phishing', 'come from')]`. Predicted `were hit` under `Cyber.Phishing` scored 0.992 and matched strict gold; predicted `hit` scored 0.377, missed strict, and matched relaxed. Across 4 val docs: 21 gold triggers, 70 predictions, 18 strict hits, 35 relaxed hits.

Train-fit / val-pick smoke, 8 train docs and 4 val docs, `min_gold=2` so a type with 2 train gold rows still fitted: per-type means differed (3 of 3), arms differed (control_only 7, treatment_only 13), matched-recall gap 0.000. At matched recall 0.700, control precision was 0.583 and treatment precision was 0.467. That smoke is a harness check on too few documents to pick an operating point. The real test uses `min_gold=20`, all of train, all of val, and test once.

## 6. Where a density model still fits

Two uses match Ng's conditions better than decode-time filtering:

1. **Score-level calibration.** The eb22c autopsy found gold triggers still ranked first while every score drifted across a fixed gate. A Gaussian on a checkpoint's score distribution is a calibration check. The operating point is still a threshold.
2. **Training-record hygiene.** Flag documents whose event counts or argument patterns are extreme relative to their corpus. Gold itself is skewed, so the model has to be heavy-tailed.

## 7. The test

**Question.** Does a **per-type** Gaussian (and a 2-component GMM) beat a trigger-confidence threshold at matched recall?

**Arms.** Same decoded instances, floor 0.3, same menu.

| arm | decision |
|---|---|
| control | keep iff trigger confidence \(\ge t\) |
| treatment | keep iff the instance's per-type gold density \(\ge \epsilon\) |
| diagnostic | unsupervised Gaussian fitted to all train predictions; reported, not picked |

**Splits.** Fit the density on **train** gold-matching predictions. Pick \(t\) and \(\epsilon\) on **val**. Score **test once**, and only after the val pick is frozen. `--score-test` is required to touch test.

**Pick rule.** On val, pick the control threshold that maximises strict trigger micro-F1. Then pick the treatment \(\epsilon\) whose val recall is closest to that control recall; ties keep the higher precision. Also report each arm's own best val F1, labelled as such. Do not pick on test.

**Features.** The same five as the pooled probe. A type with fewer than 20 train gold-matching rows falls back to the pooled train Gaussian, and the fallback is printed.

**Gates that can fail.**

- Fit gold count is 0: refuse.
- Every per-type gold mean vector is identical: refuse. The per-type arm would be the pooled arm.
- Control and treatment keep the same instances on val: refuse. The arms did not differ.
- Treatment recall misses control recall by more than 0.05: refuse. The match failed.
- Test is scored without a frozen val pick: refuse.

**Win condition.** On test, at the val-picked matched recall, treatment precision exceeds control precision by more than the single-run floor \(\pm 0.02\) trigger F1. Quote that floor beside the delta. A val win that dies on test is a null.

**Instrument.** `tools/train/probe_event_density_filter.py`.

```bash
uv run python tools/train/probe_event_density_filter.py \
  --checkpoint whr778/gliner2-casie-eb23a \
  --extract --splits train,val \
  --out /Volumes/Development/tmp/event_density_filter

uv run python tools/train/probe_event_density_filter.py \
  --score --out /Volumes/Development/tmp/event_density_filter
```

Test stays unread until `--score-test`.

## 8. What this test does not claim

A density filter can only drop instances the floor already emitted. Gold triggers the floor never decoded stay missed. Argument F1 is not the readout: the filter acts on trigger instances. Relaxed trigger match is reported beside strict, because a boundary variant of a gold trigger is a different error from a false type.

## 9. Full CASIE run, 2026-12-20

Checkpoint `whr778/gliner2-casie-eb23a`. Eval decode: `batch_extract_long`, floor `0.3`, `chunk_size=4096`, `global_decode=True`, confidences on, CASIE `default_schema`. Gold types mapped through the checkpoint `label_map` and `label_style`. Scoring keys are unique `(split, doc, type, trigger.lower())`.

| split | docs | gold rows | unique gold keys | pred rows | unique pred keys |
|---|---:|---:|---:|---:|---:|
| train | 798 | 6,708 | 6,092 | 19,225 | 17,484 |
| val | 95 | 838 | 762 | 2,440 | 2,227 |
| test | 107 | 938 | 854 | 2,728 | 2,471 |

All five types fitted on train gold-matching predictions (`min_gold=20`). Per-type means differed 5 of 5. Train density AUC gold vs false was `0.793`; train trigger-confidence AUC was `0.870`. Val unsupervised density AUC was `0.518`.

Val pick, frozen before test:

| arm | kept | tp | fp | fn | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control t=`0.95` | 716 | 420 | 296 | 342 | 0.5866 | 0.5512 | 0.5683 |
| treatment matched-recall eps=`-3.763` | 955 | 420 | 535 | 342 | 0.4398 | 0.5512 | 0.4892 |
| treatment best-F1 eps=`-4.539` | 1,105 | 472 | 633 | 290 | 0.4271 | 0.6194 | 0.5056 |
| GMM k=2 matched-recall eps=`-2.901` | 844 | 419 | 425 | 343 | 0.4964 | 0.5499 | 0.5218 |

Gates: matched-recall gap `0.0000` (GMM `0.0013`); val arms differed (`control_only=149`, `treatment_only=388`). Treatment best-F1 on val (`0.5056`) still sits below control F1 (`0.5683`).

Test, scored once at the frozen pick:

| arm | kept | tp | fp | fn | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| control t=`0.95` | 781 | 438 | 343 | 416 | 0.5608 | 0.5129 | 0.5358 |
| treatment matched-recall | 1,070 | 446 | 624 | 408 | 0.4168 | 0.5222 | 0.4636 |
| GMM k=2 matched-recall | 898 | 434 | 464 | 420 | 0.4833 | 0.5082 | 0.4954 |

Win condition: test treatment precision exceeds control precision by more than ±0.02. Measured delta `-0.1440`. GMM delta `-0.0775`. Both outside the floor, in the wrong direction. The density filter kept more false instances than the trigger threshold at matched recall. Do not ship it.
