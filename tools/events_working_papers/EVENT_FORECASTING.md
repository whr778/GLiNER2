# Event forecasting: a pipeline proposal

**Status 2026-12-26:** historical record of the work named in this file. Current event-line state is in `WHITE_PAPER_EVENTS.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, and `EXPERIMENT_CATALOG.md`. Claims in this file that name a live base or a next run are frozen at the date of the work.

**Status:** proposal, 2026-12-23. Nothing in this paper has been built as a forecast stage, and no forecast has been scored. Tracking numbers quoted below are the latest recorded EKF results; they measure how well the pipeline follows a reported quantity up to now.

Companion to [[PIPELINES]] (as-built extraction and EKF maps), [[EKF_MHT_DESIGN]] (Paper 1, tracking and association), and [[PAPER_3_DOCUMENT_EVENTS_AND_COREF]] (document-level event records). Open item: [[TODO]] row 51.

## Metrics used in this paper

Every figure names its type. Tracking figures and forecast figures are different measurements and are never compared as if they were the same.

| metric | units | what it scores |
|---|---|---|
| pooled RMSE | deaths | one RMSE over every (stream, time) point. Headline for a **quantity forecast** and for current EKF tracking |
| nRMSE | dimensionless | per-stream RMSE normalised by that stream's range, then averaged. Historical EKF headline; quoted only when the source figure used it |
| MAE | deaths | mean absolute error of a quantity forecast at one horizon |
| strict micro-F1 | — | exact span and role match. Extraction quality of the front end |
| event-type F1 | — | whether the forecast event type matches the later observed type |
| Brier score | — | squared error of a predicted probability for a discrete future event |

A tracking pooled RMSE answers: given every article up to time `t`, how close is the estimated toll **at `t`** to truth **at `t`**. A forecast pooled RMSE answers: given every article up to cutoff `t0`, how close is the predicted toll **at `t0+h`** to truth **at `t0+h`**.

## Abstract

GLiNER2 event extraction turns one document into structured event records. The EKF pipeline turns a feed of articles into a tracked state over time. Both stop at the present: they report what the text has already described.

Event forecasting starts from that tracked history and predicts a later value. The first scored target this repository can already support is a death toll at a future hour. The later target is a discrete event: whether a named type will occur, and which type follows.

The proposed pipeline has five stages. Stages 1–3 are the as-built extractors and tracker, run on a feed truncated at a cutoff. Stage 4 emits a forecast with a horizon and an interval. Stage 5 scores that forecast against truth that was hidden at the cutoff. The EKF hold-forward of the current mean is the control. It is the quantity the tracker already computes, and on a rising toll it is a baseline that can fail.

## 1. What this fork already does

### 1.1 Document event extraction

One document in, structured records out. The standard event pipeline has no time, no tracking, and no state ([[PIPELINES]] §1). A CASIE test record is `{input, output}` with `output.events` holding `event_type`, `triggers`, and typed `arguments`. The first test document carries 17 events. Time, when present, is a free-text argument such as `Thursday night` or `May 2016`. The record has no `t_hours` and no document date.

Traced on `data/casie.test.jsonl` (107 documents): event-type counts are `Cyber.DiscoverVulnerability` 268, `Cyber.Ransom` 191, `Cyber.Phishing` 188, `Cyber.Databreach` 155, `Cyber.PatchVulnerability` 136. 68 of 107 documents carry more than one event type. That co-occurrence is within one article. It is a document fact, and a forecast needs a later document or a later clock time.

The inference key is `event_extraction`. A counter that reads `events` returns zero on a working decode.

### 1.2 The EKF tracking pipeline

`tools/ekf_showcase/run_pipeline.py` takes a feed of articles and writes `tracked.json`. Stage 2 calls the extractor as a subroutine. The observation seam is `(t, role, value, qualifier, source, event_key)`. Everything upstream produces one; everything downstream consumes one ([[PIPELINES]] §2).

As-built stages:

```
  feed.jsonl  [{t_hours, text, url}, ...]
        |
  [0a] language gate
  [0]  relevance gate
  [1]  optional event classification
  [2]  casualty extraction          === standard event / structure pipeline ===
  [3]  normalize span -> (value, qualifier, source)
  [3b] temporal filter
  [3c] associate -> event_key
  [3d] rollup and scope filter
  [3e] global scope decode {own, aggregate, reject}     default
  [3f] EventContainer                                   opt-in alternative to [3e]
  [4]  one EKF per event_key
        |
  tracked.json  {grid, tracked_by_event: {key: {role: {ekf, last_value, sigma, lo, hi}}}}
```

MHT (`[M1–M5]`: gate, cost matrix, Hungarian, top-K hypotheses, track birth/death) is specified and not built. What ships is hard assignment plus the scope decode. Track birth was built and lost to the magnitude gate.

Latest recorded tracking scores, Step C3 `casualty-multilingual` under `decode`: Helene pooled RMSE **`97.2`** deaths, Türkiye **`1,445.6`**, Aegean **`7.8`**. `EventContainer` on the same extractor moved Helene **`97.24 -> 29.68`** (`5/6` streams) and Aegean **`7.83 -> 5.29`**. The design-paper global-decode figures (Helene **`20.7`**) predate the current gate and have not been re-measured under it. Those numbers are tracking scores.

### 1.3 What the filter already computes at the last grid point

`_ekf_rise` holds the mean between reports and grows `P`:

```177:179:datasets/disaster_streams/evaluate.py
    def grow(mu, P, t0, t1):
        dt = max(0.0, (t1 - t0) / 24.0)
        return P + (q_rel * max(mu, 1.0) * max(dt, 1e-3)) ** 2
```

`est_ekf_ci` exposes that uncertainty. `sigma` widens with time since the last report and narrows as reports agree. It is a statement of the filter's self-consistency under its own noise model. A mis-bound figure makes the filter confidently wrong.

On synthetic stream `test-00000`, role `dead`, the first observation is `{t_hours: 5.4, qualifier: at_least, value: 1, source: preliminary}`. At grid `t=30.0` the filter reports `mean 4.914`, `sigma 0.380`. Before any report, `sigma` is `None`.

That hold is the estimated toll **now**, given reports **so far**. A forecast uses the same state as its starting point and then predicts a later truth.

## 2. The forecast question

A forecast names four things before any model is chosen:

1. **Cutoff `t0`.** The last hour the pipeline is allowed to read.
2. **Horizon `h`.** The later hour being predicted.
3. **Target.** The quantity or event type at `t0+h`.
4. **Truth source.** A series that was hidden from the pipeline at `t0`.

Two targets are in scope.

**Quantity forecast.** Predict a reported count at `t0+h`: `dead`, `injured`, or `missing`, for one `event_key`. Headline metric: pooled RMSE in deaths at the forecast hour.

**Discrete-event forecast.** Predict whether a named event type will appear after `t0`, or which type follows the types already seen. Headline metric: event-type F1, with Brier score when the output is a probability.

A third, later target is the **settled** toll: the last Wikipedia snapshot, after revisions. Helene Total is `49` at `t=25.3h`, `241` at `t=241.7h`, `250` at `t=440.7h`, and `228` at `t=2286.3h`. The settled value is a different label from the next snapshot.

## 3. What the existing data can and cannot score

Traced 2026-12-23 on the files the pipelines already use.

### 3.1 Helene Wikipedia truth is a forecastable series

`datasets/helene2024/ground_truth.json`: 31 snapshots, source English Wikipedia casualty table via the Wayback Machine. Onset `2024-09-26T23:10:00Z`. First snapshot `t=25.317h`, Total `49`. Last snapshot `t=2286.309h`, Total `228`. `real_truth.jsonl` is the Total series of those 31 points.

`datasets/helene2024/real_feed.jsonl`: 65 articles, `t_hours` from `-17.08` to `1086.15`. 55 of 65 are marked `has_toll`. The first article is pre-onset and already quotes other people's forecasts: storm-surge heights, landfall category, inland flood risk. Those quoted forecasts are text in the feed. They are inputs. They are scored only if the protocol says the target is "what the article predicted", which this proposal does not.

The feed ends at `t=1086.15h`. Truth continues to `t=2286.309h`. After the last article, a forecast of the settled toll has a truth point and no further feed.

Truth is revised. Eight downward steps on the integer series:

| stream | from | to | change |
|---|---|---|---|
| Florida | `t=169.941h`, 22 | `t=194.668h`, 21 | −1 |
| North Carolina | `t=223.966h`, 119 | `t=241.656h`, 94 | −25 |
| North Carolina | `t=267.943h`, 98 | `t=290.151h`, 84 | −14 |
| North Carolina | `t=440.710h`, 123 | `t=997.713h`, 102 | −21 |
| North Carolina | `t=2128.515h`, 103 | `t=2286.309h`, 96 | −7 |
| Total | `t=267.943h`, 241 | `t=290.151h`, 208 | −33 |
| Total | `t=440.710h`, 250 | `t=997.713h`, 233 | −17 |
| Total | `t=2128.515h`, 235 | `t=2286.309h`, 228 | −7 |

Two snapshots also carry `_ranges`: North Carolina `[70, 119]` at `2024-10-07` and `[77, 119]` at `2024-10-08`. `score_helene.py` already skips keys that start with `_`. A forecast scorer must do the same.

Hold of the last **truth** at or before `t=72h` (oracle observations, no model): Total last value `58` at `t=49.891h`; next truth `113` at `t=75.82h`; settled Total `228`. North Carolina hold `6` against later `46`, then settled `96`. Florida hold `12` against settled `26`. A hold of the current toll fails while the toll is still rising. That is the control a forecast has to beat.

Helene is the right first **real** event because truth and feed come from different sources. Türkiye's tracking baseline was an oracle: truth was read from the sentence the extractor reads ([[TODO]] row 12). A forecast scored on that construction would inherit the same defect.

### 3.2 Synthetic streams can pick the method

`datasets/disaster_streams/{train,val,test}` already have `observations.jsonl` and `trajectory.jsonl` on a 6-hour grid. Stream `test-00000` has 17 `dead` observations and 179 trajectory points. Trajectory `dead` runs from `0.0` at `t=0` to `33.0` at `t=1068`.

Cutoff at `t<=24h`: 2 observations, last `{t_hours: 14.5, value: 5, qualifier: point, source: official}`. EKF mean at the cutoff `4.914`, last value `5`. Truth at `t=30h` is `10.136`; at `t=1068h` is `33.0`. Hold-forward error at the end of the stream is about `−28` deaths. The control fails on this stream, so a later treatment comparison is interpretable.

Pick the forecast method on **val**. Score **test** once. Then score Helene once.

### 3.3 CASIE cannot score a temporal forecast as it stands

CASIE test records have `input` and `output` only. There is no feed clock, no incident id across documents, and no later label. Within-document type co-occurrence (68 of 107 documents) can train a document classifier. It cannot score "what happens next".

Discrete-event forecasting needs a timestamped multi-document incident corpus, with train / val / test split by incident, and with every sample unique across those splits.

### 3.4 The cached Helene track is a tracking artefact

`datasets/helene2024/_cache/tracked_rollup.json` has `tracked_by_event.heuristic` with keys such as `north carolina`, `__aggregate__`, `florida`. North Carolina `dead` has `n_obs 26`; the last `ekf` value is `267.86` and the last `last_value` is `250`. Settled North Carolina truth is `96`. That cache is a tracking output, and this particular file predates the current `sigma` fields (`dead` keys are `n_obs`, `ekf`, `last_value`). A forecast experiment rebuilds the track from a truncated feed. It does not read a full-feed cache and call the last point a prediction.

## 4. Proposed pipeline

The EKF pipeline is stage 3. Forecasting is stages 4 and 5. Stages 1–3 stay as they are, with one added constraint: every article with `t_hours > t0` is removed before the language gate.

```
  feed.jsonl
        |
  [F0] FREEZE THE QUESTION     t0, h, target, truth source, metric
        |
  [F1] TRUNCATE THE FEED       keep articles with t_hours <= t0
        |   GATE: zero kept articles have t_hours > t0
        |   PROOF LINE: n_kept, n_dropped, max kept t_hours, t0
        v
  [F2] EXTRACT                 as-built stages [0a]..[2]
        |   document records, still local to each article
        v
  [F3] TRACK                   as-built stages [3]..[4]
        |   state at t0: event_key, role, mu, P, last_value,
        |   n_obs, last_obs_t, hours_since_last
        |   THIS IS THE FIRST STEP OF FORECASTING
        v
  [F4] FORECAST                NEW
        |   quantity: predicted value at t0+h, plus interval
        |   discrete: predicted type or probability at t0+h
        v
  [F5] SCORE                   NEW
        |   reveal truth at t0+h
        |   score control and treatment on the same cutoffs
        v
  forecast.json
```

### 4.1 Detailed steps

**Step 0. Write the question down.** Record `t0`, `h`, target (`dead` at `t0+h`, or settled `dead`, or next event type), truth file, and metric. A run that cannot name these four is a tracking run.

**Step 1. Choose splits that can fail.** Synthetic `train` fits any slope or rate. Synthetic `val` picks the method and the horizon set. Synthetic `test` is scored once. Helene is the real blind event, scored once after the val pick. Türkiye and Aegean stay unused for the first forecast pick: both have already been used to choose tracking knobs, and Türkiye truth shares a source with its feed.

**Step 2. Truncate the feed.** Copy `feed.jsonl` to a cutoff file containing only rows with `t_hours <= t0`. Print one proof line after logging exists:

```
[forecast-cutoff] t0=72.0 n_kept=K n_dropped=D max_kept_t=T
```

The gate fails if `max_kept_t > t0`, or if `n_dropped = 0` on a feed that continues past `t0`, or if `n_kept = 0`. A cutoff that drops nothing is a full-feed tracking run.

**Step 3. Run the as-built EKF pipeline on the truncated feed.** Same flags as the tracking control for that event (`--scope-method decode` or `container`, recorded). Write `tracked_t0.json`. Read the state at the last grid point `<= t0`:

| field | source |
|---|---|
| `mu` | `tracked_by_event[key][role].ekf` at `t0` |
| `P` | `sigma ** 2` at `t0` |
| `last_value` | `last_value` at `t0` |
| `n_obs` | observations with `t_hours <= t0` |
| `last_obs_t` | time of the last kept observation |
| `hours_since_last` | `t0 - last_obs_t` |

If `n_obs = 0`, the forecast for that stream is absent. Absent is recorded as absent.

**Step 4. Score the tracking state at `t0` as a tracking check.** Before any forecast, pooled RMSE in deaths of `mu` against truth at `t0` must be in the same range as the known tracking score for that extractor and scope method. A truncated run that cannot recover the tracking number at `t0` is not ready to forecast.

**Step 5. Emit the control forecasts.** Two controls, both using only data `<= t0`:

| control | prediction at `t0+h` |
|---|---|
| hold last value | `last_value` at `t0` |
| hold EKF mean | `mu` at `t0` |

These are the programme rule "always report the trivial baseline beside the model". On `test-00000` at cutoff 24h they already miss the later truth by about 28 deaths.

**Step 6. Emit the first treatment forecast.** The first treatment is deliberately small: a slope from the tracked history, using only grid points `<= t0`.

1. Take the last `W` hours of EKF means on that stream, `W` chosen on val.
2. Fit a rise rate `r` in deaths per hour. If the series has fewer than two points, `r = 0`.
3. Predict `mu + r * h`, floored at `0`.
4. Widen the interval by the same `grow` the filter already uses, with `dt = h / 24`.

A saturating cap, a revision model, and a learned rate are later arms. Each later arm is one change against this treatment, with the two hold controls still reported.

**Step 7. Hide truth until the forecast is written.** The scorer reads `ground_truth.json` only after `forecast.json` exists. Truth at `t0+h` is the last snapshot with `t <= t0+h`, the same carry-forward `score_helene.py` already uses.

**Step 8. Score.** For each `(event_key, role, t0, h)`:

- pooled RMSE in deaths of the forecast against truth at `t0+h`
- MAE in deaths, beside it
- the same two metrics for both controls
- `n` streams and `n` cutoffs in the pool

Quote the measured floor beside any delta. Single-run extraction floors on this programme are ±0.02 F1; a forecast RMSE floor has to be measured on repeated synthetic val runs before a Helene delta is claimed.

**Step 9. Record the run.** Add a catalog row when the run ends, including nulls and negatives. Mark it RUNNING at launch if it will take hours.

### 4.2 Discrete-event forecast, after the quantity forecast works

The same cutoff logic applies. The front end changes from the casualty structure to document event extraction.

**Step D0.** Choose an ontology the extractor already knows. CASIE types are available. An insider-threat ontology is not in this fork; that application waits on a label set and a timestamped corpus.

**Step D1.** Build a feed of timestamped documents for one incident, or for a stream of incidents of the same type. Split by incident. Verify uniqueness across train, val, and test.

**Step D2.** Truncate at `t0`. Extract `event_extraction` records from each kept document. Attach the document clock to each record.

**Step D3.** Cluster records into incidents: same victim or place, overlapping time, coreferent triggers where `TriggerLink` is available. The cluster history up to `t0` is the state.

**Step D4.** Forecast. Control: the most frequent next type on train, and the last observed type held forward. Treatment: a next-type distribution conditioned on the cluster history.

**Step D5.** Score event-type F1 and Brier score on val, pick, then score test once.

CASIE as a bag of independent articles skips D1 and cannot run D5.

### 4.3 What the first experiment is

One question: at cutoff `t0`, does a slope forecast of `dead` beat hold of the EKF mean, on synthetic val, at horizons 24h, 72h, and 168h?

- Control A: hold last value
- Control B: hold EKF mean
- Treatment: slope forecast of §4.1 step 6
- Pick `W` on val by pooled RMSE in deaths
- Score synthetic test once
- Score Helene once, same `W`, same horizons, truth from Wikipedia
- Catalog the outcome, including a null

No GPU is required for this first experiment if the truncated EKF tracks are already produced. Extraction of a truncated Helene feed is the only model call.

## 5. Evaluation rules

These are the programme rules, applied to forecasting.

**A gate must be able to fail.** The cutoff gate prints `max_kept_t`. If truncation is broken, that number exceeds `t0`. A scorer that reads truth at `t0` rather than `t0+h` reports a tracking RMSE and can look like a successful forecast; the proof line therefore also prints the scored hour.

**Pair every form gate with a correctness companion.** Counting truncated articles is the form gate. Pooled RMSE against hidden future truth is the correctness companion.

**Prove the treatment applied.** One line per arm: `W`, `r`, `mu`, `h`, predicted value. A slope of `0` on a rising val stream is a treatment that did not apply.

**No arm without a control.** Hold last value and hold EKF mean are both reported. A slope win over last value that loses to the EKF hold is a null against the stronger control.

**A delta is not a result without a noise floor.** Measure the val RMSE floor on repeated cutoff draws before quoting a Helene win.

**Pick on validation, score the blind test once.** Helene horizons and `W` are frozen from synthetic val.

**Never compare across a changed test set.** A forecast RMSE on a rebuilt Helene feed is a new measurement. It is not a delta against the tracking RMSE `97.2` or `29.68`.

**Always report the trivial baseline beside the model.** Hold-forward is that baseline.

## 6. What stays out of the first experiment

MHT stays unbuilt. The go/no-go in [[PIPELINES]] §5.4 still waits on a casualty model warm-started from `eb23a` and on multi-incident feeds. Forecasting one keyed stream does not need a hypothesis tree.

A new forecast head on the GLiNER2 encoder stays out. The first treatment reads the tracked history the pipeline already writes.

Quoted forecasts inside articles stay inputs. The first target is the later Wikipedia toll, which those articles have not yet reported.

Insider-threat forecasting stays a later discrete-event application. The 2021 Paxton-Fear thesis studies post-incident understanding of witness narratives. This fork has no insider-threat ontology and no future-threat label.

The cached `tracked_rollup.json` stays a tracking artefact. Forecast runs write their own truncated tracks.

## 7. Open decisions

1. First target: next-snapshot toll, or settled toll. The proposal starts with next-snapshot at fixed horizons, because every Helene snapshot is already a labelled hour.
2. Scope method for the truncated track: `decode` (default) or `container`. Record which one ran. A gap measured on one method does not transfer to the other.
3. Whether `injured` and `missing` are scored in the first run. `dead` is the headline; the other roles can be reported beside it.
4. Discrete-event corpus. CASIE needs timestamps and incident ids before it can enter §4.2.

## 8. Trace notes, 2026-12-23

Real objects, real files:

- Helene truth: 31 snapshots, Total `49 -> 228`, 8 downward revisions, `_ranges` on two snapshots.
- Helene feed: 65 articles, `t=-17.08 .. 1086.15`.
- Hold of Helene truth at `t<=72h`: Total `58` against later `113` and settled `228`.
- Synthetic `test-00000` `dead`: cutoff 24h, EKF `4.914`, later truth `33.0`.
- CASIE test: 107 documents, no `t_hours`, 68 documents with more than one event type.
- `tracked_rollup.json` North Carolina `dead`: last EKF `267.86`, last value `250`, `n_obs 26`; settled truth `96`. Tracking residual, full-feed cache.

No forecast was scored in this trace. The hold errors above are illustrations that the control can fail. They are the reason the first experiment is worth running.
