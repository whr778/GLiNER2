# Event arguments and mention-coreference clusters

**Status 2026-12-26:** historical record of the work named in this file. Current event-line state is in `WHITE_PAPER_EVENTS.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, and `EXPERIMENT_CATALOG.md`. Claims in this file that name a live base or a next run are frozen at the date of the work.

**Status:** as built on `merge/upstream-20261014`, 2026-12-03. This describes the code that joins an event argument to an entity-mention cluster. It is the mention path. `TriggerLink` scores pairs of triggers of one event type and is specified in `COREFERENT_LINK_SPEC.md`. `event_cluster_argument` strict micro-F1 grades those trigger clusters. It does not grade this link.

Two steps run, and they do not share a decision. Training can copy a gold cluster's other mentions onto a role. At inference, `MentionLink` clusters predicted mentions and a later span match writes `coref_cluster` onto each predicted argument. The junction that assigns a span to a role never reads that id.

## 1. Training

A record carries `coref_clusters`: lists of mentions `{text, start, end}` in code-point offsets into `input`. `attach_coref_copies` (`gliner2/processing/argument_coref.py`) runs first, on the training list only. A coref-only record (clusters, no events) donates its clusters onto an event record with the same text, and only when that text has exactly one donor. An event record that already has clusters is left alone.

`ExtractorDataset.__getitem__` then does two things when `use_coref_clusters` is on.

`coref.attach` (`gliner2/processing/coref.py`) stores the clusters on the schema under `_coref_clusters`. The collator strips that key before any event target is compiled, maps each mention onto word edges, and drops a mention whose edges are not word edges inside the encoded window. `MentionLink` (`gliner2/models/boundary/mention_link.py`) trains on the mentions that remain. A mention is the mean of the encoder word states over its span. The score of two mentions is a scaled dot product of a projected state, plus a distance bias:

```python
    def forward(self, states: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
        """[M, M] logits for mention states [M, H] at word midpoints [M]."""
        z = self.w(states)
        dist = torch.log1p((mid[:, None] - mid[None, :]).abs()).unsqueeze(-1)
        return z @ z.t() / math.sqrt(self.dim) + self.dist(dist).squeeze(-1)
```

The loss is every same-cluster pair, plus each mention's `k` hardest mentions from other clusters. Its own mean. Nothing else reads the link, so the role loss is unchanged whether `MentionLink` is on or off.

Separately, if `training.expand_argument_coref` is true, `expand_argument_coreferents` copies cluster mates onto the event before the collator strips the clusters. The match key is the argument's stripped surface, not the argument's own offsets. A surface that sits in exactly one cluster gains every other mention in that cluster whose offsets reproduce the mention text, as another gold filler of the same role, tagged `_coref_group`. A surface that sits in two clusters is skipped, and the annotated argument is kept. Those extra fillers become positive cells of the trigger–argument junction.

That copy is what collapsed ACE and WikiEvents. On `wikievents_off` it added 17,352 mentions to 4,435 arguments. 79.6% of the added spans were not the annotated local argument, 43.6% were pronouns, and the median trigger distance moved from 17 characters to 1,024. The same mentions were also written into the eval answer key, so a perfect local prediction was capped below 0.54 strict micro-F1 on 20 WikiEvents docs. Held-out ACE `event_argument` strict micro-F1 at 0.5 went from `0.1346` with expansion on to `0.4103` with it off (`+0.2757`, precision `0.0833` to `0.4211`). `expand_argument_coref: false` leaves the role targets as the annotated spans. `MentionLink` still trains through `coref.attach`.

## 2. Inference

`BoundaryEngine._attach_in_engine_entity_coref` runs when `entity_coref_threshold` is set and `MentionLink` exists, and then only when the clusters can change an argument or the caller asked for them. Clustering is skipped when `record_argument_coref_copy` is `none`, `record_argument_coref_boost` is `0.0`, `record_merge_coreferent` is off, and the call did not set `_include_coref` or `COREF_READOUT=1`.

```python
    def _should_run_in_engine_entity_coref(
        self, metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Whether in-engine ``MentionLink`` clustering can affect outputs or was requested."""
        settings = self.boundary_settings
        if (
            getattr(settings, "entity_coref_threshold", None) is None
            or getattr(self, "mention_link", None) is None
        ):
            return False
        copy_mode = getattr(settings, "record_argument_coref_copy", "all")
        boost = float(getattr(settings, "record_argument_coref_boost", 0.0) or 0.0)
        merge_mode = getattr(settings, "record_merge_coreferent", "off")
        if copy_mode != "none" or boost > 0.0 or merge_mode == "link":
            return True
        meta = metadata or {}
        if meta.get("_include_coref") or os.environ.get("COREF_READOUT") == "1":
            return True
        return False
```

The candidate mentions (`gliner2/inference/entity_coref.py`, `candidate_mentions`) are the predicted entity spans, then event-argument spans that do not overlap an entity, then pronouns in the text that overlap neither. The pronoun list is English (`PRONOUNS`: he, she, they, him, and the rest of that set). `resolve_from_states` reuses `core["text_states"]` from the forward pass and scores those mentions with the same `MentionLink`. Clustering is best antecedent: left to right, each mention joins the earlier mention with the highest logit when that logit is at least `entity_coref_threshold`. A mention joins one cluster, so one pronoun that scores above the threshold with two people does not merge those people. Clusters of size 1 are dropped. The rest are written to `coref_clusters`.

Each predicted argument is then matched to those clusters by character span (`attach_argument_clusters`):

- `strict` requires the argument span to equal a mention span.
- `relaxed` tries an exact span first. If that misses, it accepts a character overlap when exactly one cluster overlaps.

One hit writes `coref_cluster` (the index into `coref_clusters`) onto that argument. Under `relaxed`, it also writes `coref_match` as `strict` or `relaxed`. Two hits increment `ambiguous` and leave the argument unlinked. Zero hits increment `none`.

What is appended to the role depends on `record_argument_coref_copy`:

| copy | what is appended |
|---|---|
| `all` | every other mention in the cluster |
| `canonical` | only when the matched argument's surface is an English pronoun: the longest non-pronoun mention |
| `gated` | mentions whose role-assignment probability is at least `record_argument_coref_min_score` |
| `none` | nothing. The argument keeps `coref_cluster` and its own span |

`record_argument_coref_boost` is a second write, and it runs before that attachment. Role probabilities are collected only when copy is `gated` or boost is greater than 0. If two mentions of one cluster are both candidates for the same trigger and role, both below the argument threshold, the second is at least half that threshold (or `min_score`, whichever is higher), and `best + boost × second` clears the threshold, the higher-scoring mention is added as an argument. Boost `0` adds nothing.

On frozen `whr778/gliner2-eb22g`, `casie_off.val` `event_argument` strict micro-F1 at 0.5 moved from `0.1615` at boost `0.00` (0 rescued) to `0.1621` at boost `0.25` (21 rescued). Precision stayed `0.1507`. That delta is inside the ±0.02 single-run floor. Past 0.25, more spans were rescued and the F1 did not rise.

## 3. What the configs ship

| config | expansion | copy | boost | match | threshold |
|---|---|---|---|---|---|
| `base/eb23a.yaml` | `true`, explicitly set in YAML to preserve the published checkpoint recipe | `canonical` | `0.25` | `relaxed` | `0.5` |
| event fine-tunes, ACE configs, `eb24a`, and new defaults | `false` (`TrainingConfig.expand_argument_coref` and `ExtractorDataset` both default to `False`) | `none` | `0.0` | inherited | `0.5` where the base set it |

`TrainingConfig.expand_argument_coref` and `ExtractorDataset.__init__` now default to `False`, so new configs cannot accidentally inflate role targets by omission. `base/eb23a.yaml` sets `expand_argument_coref: true` explicitly to keep the published `whr778/gliner2-eb23a` recipe reproducible. The event fine-tunes, the ACE configs, and `eb24a` keep `expand_argument_coref: false` and `copy: none`, and eval reads always force expansion off (`_eval_item` in `gliner2/training/eval_metrics.py`).

`tools/train/make_eb24a_config.py` says the `0.5` threshold stays live so predictions still emit clusters. The engine does not do that on the config alone. Copy `none` and boost `0` take the skip branch. `tools/lambda/eb24a_launch.sh` sets `COREF_READOUT=1`, which forces clustering for that job. A local `train.py` eval or an inference call without that variable and without `include_coref` omits `coref_clusters` and `coref_cluster`.

Training `MentionLink` while expansion is off did not move the argument metric. WikiEvents, 10 epochs, `coref_clusters: enable` against `ignore`, `per_head` gold-menu `event_argument` strict micro-F1 was `0.2548` against `0.2552` (`+0.0004`, inside ±0.02). `ignore` won the global read at 0.7 (`0.1863` to `0.2552`, `+0.0689`) and `--model-schema` (`0.0615` to `0.1246`, `+0.0631`). On frozen `eb23a`, decoding with threshold `0.5` against no clustering was `0.1136` against `0.1143`.

## 4. What is missing

The cluster id is a label on an argument the role head already accepted. It is not an input to that decision, and the number we quote for arguments does not grade it.

**The junction and the cluster are separate.** `MentionLink` scores mention pairs. The record head scores a trigger against a candidate span for a role. Attachment runs after both, and it joins them by span equality or overlap. A correct cluster on a wrong role, and a wrong cluster on a right role, are both possible, and neither loss sees the other's error.

**The link metric grades the retired objective.** `score_argument_clusters` (`gliner2/inference/argument_coref.py`) is a standalone script (`tools/train/score_argument_coref.py`). Epoch eval does not call it. For a gold argument whose surface sits in exactly one gold cluster, the metric requires every mention span of that cluster under that role. The comparison is `(event type, role, span)`. The integer `coref_cluster` is only a gate: an argument without one is ignored, and a wrong index still counts if the span is in the required set. With `copy: none`, a correct local argument plus a correct cluster id fails this metric, because the other mentions were never appended. The metric scores the copy that `expand_argument_coref: false` was added to stop.

**There is no score of cluster identity.** Nothing reports, for each predicted argument span, whether its predicted cluster is the gold cluster that contains that span. `event_argument` strict micro-F1 compares role spans with local gold and drops `coref_cluster` on the floor. A better `MentionLink` cannot show up in the number the fine-tunes are selected on. That is consistent with the enable/ignore tie in section 3.

**Inference mentions are a different set from the gold clusters `MentionLink` trained on.** The candidate pool is predicted entities, non-overlapping predicted arguments, and an English pronoun list. A gold mention that is none of those never enters a predicted cluster. `他` and `هو` are not in `PRONOUNS`, so Chinese and Arabic pronouns are clustered only when the model predicted them as an entity or an argument. `canonical` uses the same list, so a non-English pronoun argument never receives a copied name. `it` and `its` are in the list and are harvested wherever they stand outside an entity span.

**Best antecedent is a chain.** It stops one pronoun from gluing two people together. It still merges A with C when B is the best antecedent of C and A is the best antecedent of B, even when the A–C logit is below 0.5. The cutoff is the fixed `entity_coref_threshold: 0.5`. Trigger clusters go through `coref_calibration.py` and a validation-chosen threshold. These mention clusters do not.

**A mention the window cannot place is dropped.** `word_mentions` keeps a mention only when both edges are word edges inside the encoded window. The others stay singletons, and the engine keeps clusters of size greater than 1. An argument whose only other mention sits outside the window is returned with no `coref_cluster`.

**Relaxed overlap that touches two clusters is a silent miss.** The argument is counted in `ambiguous` and left without `coref_cluster` and without a reason field. The common case is a long argument span that overlaps two shorter mentions the linker put in different clusters.

**Expansion now defaults to `False`, though when enabled it still matches by string.** `TrainingConfig.expand_argument_coref` and `ExtractorDataset.__init__` both default to `False` (as of `8734d98577da`), and `base/eb23a.yaml` now sets `expand_argument_coref: true` explicitly to keep the published checkpoint recipe reproducible. When explicitly turned on, `expand_argument_coreferents` looks up the stripped argument string rather than requiring the argument's own `[start, end)` to be a member of the cluster. One cluster that contains the string anywhere is enough, including a different occurrence of `he`. Two clusters that share the string are skipped as a pair, which is the right refusal, and the annotated span stays.

**Copy and boost add spans the role head refused or never scored.** `all` and `canonical` append mentions with no role probability. Boost appends a span that was below the field threshold. On local-gold `event_argument` strict micro-F1 those spans are false positives unless the corpus annotated them on that event. The CASIE boost sweep in section 2 is the measurement: 21 extra spans, `+0.0006` strict micro-F1.

## 5. What would be an improvement

The measured argument gains since `eb23a` are menu-matched calibration and loguniform negative sampling (`PIPELINES.md`, 2026-12-03). They do not come from this link. Another copy mode is the change that already failed.

Three changes would make the link do work the current metrics can see. None of them is measured.

1. **Grade the cluster id.** For each predicted argument whose span sits in a gold cluster, score whether the predicted member spans are that gold cluster. Report it as its own strict micro-F1, next to `event_argument`, and leave it out of checkpoint selection until it has a floor. `score_argument_clusters` stays available as the old "emit every mention" score. It is the wrong selection metric while gold is local.

2. **Keep role targets and decoded arguments local.** The event fine-tunes, the ACE configs, and `eb24a` already set `expand_argument_coref: false` and `copy: none`, and the ACE held-out read is the reason to leave them there. `base/eb23a.yaml` does not: omitting the key turns expansion on. A new config has to write `false`. A filler shared across mentions has to be a property of the cluster, stored beside the argument, and the strict argument metric has to keep comparing the annotated span.

3. **One role decision per cluster, unmeasured.** The junction could tie the candidates that `MentionLink` has already put in one cluster, so a pronoun and a name share a filler score, and still emit only the span that cleared the threshold. That is a different mechanism from copying gold mentions into the target and from appending them at decode. Both of those were measured, and both either collapsed strict micro-F1 or moved it by `0.0006`.

Until (1) exists, training `MentionLink` harder, sweeping `entity_coref_threshold`, or turning `COREF_READOUT` on will not change the `event_argument` number, because that number does not read `coref_cluster`.

## 6. Implemented alternatives and measured local arms (2026-12-03)

All five design alternatives were implemented, traced on real WikiEvents documents, verified with 46 unit and end-to-end pytest checks, and evaluated on all 20 documents of `data/wikievents.dev.jsonl` (`whr778/gliner2-wikievents-eb23a`, WITH `entities` in every schema via `_schema_from_gold`, whole-doc single-pass; single-run floor ±0.02 strict micro-F1). An earlier local check (`bc98850`) was marked **CONFOUNDED** in `EXPERIMENT_CATALOG.md` after code review caught an omitted `entities` block in the eval script (halving candidate coverage from 42.6% to 24.5%), a `pool_cluster_logits` presence-key/flood bug, and `score_argument_cluster_identity` trigger-keying and `include_spans=False` defects.

1. **Alternative 1 — Graded cluster metrics (`score_argument_cluster_identity`).** Pairs events on `(event_type, role, trigger spans)` in occurrence order, and pairs string-only triggers (this dev file) by trigger string with predictions ordered by span start. Triggerless arguments are ungraded. Handles both `include_spans=True` and `False`, distinguishes missing `coref_clusters` (skipped) from `coref_clusters=[]` (graded), returns `{}` on non-coref corpora, and emits exact-set micro P/R/F1, **B³ cluster P/R/F1**, **in-pool B³ P/R/F1** (separating mention-detection recall from `MentionLink` quality), and **canonical-mention accuracy** on pronouns.
2. **Alternative 2 — Bounded decode (`record_argument_coref_emit="best"`, `record_argument_coref_pool="noisy_or" | "logsumexp"`).** Dedupe keeps one highest-scoring span per `(event, role, cluster)` ranked by `role_scores` (so it works when `include_confidence=False`). Pooling fires only on unfilled `(event, role, cluster)` pairs, combines only the top-2 candidate scores, filters by `record_field_min_pair_logit`, and emits at most one span with no leaked `confidence` or private keys.
3. **Alternative 3 — Non-destructive `canonical_mention` metadata (`record_argument_coref_canonical=True`).** Attaches `"canonical_mention": {"text", "start", "end"}` (the cluster's longest non-pronoun mention) directly onto linked arguments while keeping `copy="none"`, leaving `event_argument` strict micro-F1 100% invariant.
4. **Alternative 4 — Wider candidate pool (`entity_coref_candidates="multilingual" | "proposer"`).** Adds Chinese and Arabic pronouns (`ZH_PRONOUNS`, `AR_PRONOUNS`) and, under `"proposer"`, harvests top-64 non-prefix proposer spans from `candidates` (zero extra encoding) followed by `prune_unanchored_clusters` to drop clusters touching no predicted entity or argument.
5. **Alternative 5 — Zero-initialized cluster-context residual (`record_cluster_context=True`).** `ClusterContextResidual` on `RecordHead` (`enable_cluster_context()`) adds `tanh(gate) * proj(mean_mate_state)` to non-anchor candidate states using gold `coref_clusters` in training and `MentionLink` clusters at inference (preserving `bf16` activation dtype under autocast, `da4d3a51a049`). Verified bit-identical at step 0 (`abs_diff = 0.00e+00`) with non-zero gradients (`|grad(gate)| = 2.78e-3`, `|grad(proj.weight)| = 5.30e-2`) on real WikiEvents data, and run as a single-axis 10-epoch A/B on A100 (`tools/train/config/ab/wikievents-eb23a-clusterctx.yaml`, `whr778/gliner2-wikievents-eb23a-clusterctx`) against the identical `wikievents-eb23a-loguniform` control.

### Calibrated `per_head` whole-doc (`entity=0.9, event=0.3, event_argument=0.1, min_pair_logit=-4.0`)

| arm | `event_argument` strict micro-F1 (P / R) | B³ F1 | in-pool B³ F1 | exact-cluster F1 | pool cov | notes |
|---|---:|---:|---:|---:|---:|---|
| `L0_control` (`copy=none, thr=0.5`) | `0.2360` (`0.2215 / 0.2524`) | `0.0723` | `0.0941` | `0.0038` | `42.6%` | baseline (`116` clusters) |
| `shipped_eb23a` (`copy=canonical, boost=0.25`) | `0.2333` (`0.2169 / 0.2524`) | `0.0707` | `0.0914` | `0.0037` | `42.6%` | `-0.0027` (+13 FP, 0 TP) |
| `L1_thr_0.3` / `L1_thr_0.7` / `L1_thr_0.9` | `0.2360` (unchanged) | `0.0740` / `0.0730` / `0.0726` | `0.0945` / `0.0974` / `0.0968` | `0.0075` / `0.0120` / `0.0122` | `42.6%` | B³ peaks at `0.3`; in-pool B³ at `0.7` |
| `Alt2a_dedupe_L0` (`emit=best`) | **`0.2397`** (`0.2345 / 0.2452`) | **`0.0814`** | **`0.1094`** | `0.0044` | `42.6%` | `+0.0037` arg F1, `+0.0091` B³ F1, `73` dupes dropped |
| `Alt2b_dedupe_eb23a` | **`0.2397`** (`0.2345 / 0.2452`) | **`0.0814`** | **`0.1094`** | `0.0044` | `42.6%` | `86` dropped; erases `copy=canonical` FPs |
| `Alt2c_pool_noisy_or` / `Alt2d_pool_logsumexp` | `0.2346` (`0.2192 / 0.2524`) | `0.0713` | `0.0924` | `0.0038` | `42.6%` | `-0.0014` (`8` rescued, 0 TP / 8 FP) |
| `Alt3_canonical_meta` (`canonical=True`) | `0.2360` (`0.2215 / 0.2524`) | `0.0723` | `0.0941` | `0.0038` | `42.6%` | `0.0000` delta; **`277/529`** args linked; **`17/19` (`89.5%`)** pronouns exact-match gold canonical |
| `Alt4a_multilingual` | `0.2360` (`0.2215 / 0.2524`) | `0.0723` | `0.0941` | `0.0038` | `42.6%` | bit-identical on English; adds `zh`/`ar` pronouns |
| `Alt4b_proposer` (`thr=0.5`) / `Alt4c` (`thr=0.3`) | `0.2360` (`0.2215 / 0.2524`) | `0.0754` / `0.0775` | `0.0956` / `0.0969` | `0.0074` / `0.0109` | **`44.7%`** | `+2.1pp` pool cov; `+0.0052` B³; `291/539` canon links |

### Fixed `threshold=0.5` single-pass (`min_pair_logit=-10.0`)

| arm | `event_argument` strict micro-F1 (P / R) | B³ F1 | in-pool B³ F1 | exact-cluster F1 | pool cov | notes |
|---|---:|---:|---:|---:|---:|---|
| `L0_control` | `0.1968` (`0.3660 / 0.1346`) | `0.0703` | `0.1048` | `0.0118` | `44.1%` | baseline (`125` clusters) |
| `shipped_eb23a` | `0.1958` (`0.3590 / 0.1346`) | `0.0697` | `0.1035` | `0.0117` | `44.1%` | `-0.0010` |
| `L1_thr_0.3` / `L1_thr_0.7` | `0.1968` (unchanged) | `0.0726` / `0.0595` | `0.1067` / `0.0919` | `0.0173` / `0.0123` | `44.1%` | `0.3` wins B³ and exact-cluster |
| `Alt2a_dedupe_L0` | `0.1929` (`0.3750 / 0.1298`) | `0.0653` | `0.1007` | `0.0126` | `44.1%` | `-0.0039` (`22` dropped; low-recall regime) |
| `Alt2c_noisy_or` / `Alt2d_logsumexp` | `0.1958` / `0.1961` | `0.0697` / `0.0699` | `0.1035` / `0.1040` | `0.0117` / `0.0117` | `44.1%` | `3` / `2` rescues (0 TP) |
| `Alt3_canonical_meta` | `0.1968` (`0.3660 / 0.1346`) | `0.0703` | `0.1048` | `0.0118` | `44.1%` | `0.0000` delta; `95/173` args linked |
| `Alt4b_proposer` | `0.1968` (`0.3660 / 0.1346`) | `0.0681` | `0.0987` | `0.0119` | **`45.2%`** | `+1.1pp` pool coverage |

Re-measured 2026-12-04 on the same 20 dev documents after clusters stopped sharing one bucket per trigger string (`3e0349d`). `event_argument` strict micro-F1, exact-cluster F1, pool coverage, canonical resolution (`17/19`), and this fixed-`0.5` table are unchanged. Calibrated B³ and in-pool B³ moved; the largest B³ move is `L1_thr_0.0` `0.0753 -> 0.0714`.

### Alternative 5 Lambda A/B (`wikievents-eb23a-clusterctx` vs `wikievents-eb23a-loguniform`, blind test, 20 docs)

Both arms ran 10 epochs (`260` steps, `bs=4, accum=2`, `k_sampling=loguniform`, `expand_argument_coref=false`) from `whr778/gliner2-eb23a` on 1x A100-SXM4-40GB (ECC uncorrected `0`). In-run `[treatment-gate]` confirmed `ClusterContextResidual` fired live (`gate=0.020102`, `proj.weight` norm `17.6704`, `Dropped record loss count: 0`). Single-run floor ±0.02 strict micro-F1.

| blind-test readout (20 docs) | `wikievents-eb23a-loguniform` (control) | `wikievents-eb23a-clusterctx` (Alt 5, CPU re-score) | delta (vs ±0.02 floor) |
|---|---:|---:|---:|
| **`--model-schema` `per_head` `event_argument` strict micro-F1** | `0.2412` (`P=0.2248 / R=0.2602`) | `0.2385` (`P=0.1967 / R=0.3029`) | `-0.0027` (null; was `0.2626` / `+0.0214` with pronoun-only context) |
| `--model-schema` `per_head` `event_argument` relaxed / fair | `0.3071` / `0.3872` | `0.3187` / `0.3970` | `+0.0116` / `+0.0098` |
| `--model-schema` `per_head` `event_trigger` / `event_type` / `entity` | `0.4463` / `0.6237` / `0.5404` | `0.4479` / `0.6383` / `0.5332` | `+0.0016` / `+0.0146` / `-0.0072` |
| `--model-schema` `per_head` `event_cluster_argument` | `0.2095` | `0.2039` | `-0.0056` |
| **`gold_menu` `per_head` `event_argument` strict micro-F1** | **`0.3170`** (`P=0.3348 / R=0.3010`) | `0.2916` (`P=0.2611 / R=0.3301`) | `-0.0254` (was `-0.0116`) |
| `gold_menu` `per_head` `event_argument` relaxed / fair | `0.4271` / `0.4713` | `0.4084` / `0.4603` | `-0.0187` / `-0.0110` |
| `gold_menu` `per_head` `event_trigger` | `0.5213` | `0.5282` | `+0.0069` |
| `gold_menu` `per_head` `event_type` / `entity` | `0.9437` / `0.5417` | `0.9345` / `0.5373` | `-0.0092` / `-0.0044` |

**Verdict.** Frozen decode changes sit inside the ±0.02 single-run floor on `event_argument` strict micro-F1: pooling rescue adds FPs at both operating points, whereas **Alternative 3 (`canonical_mention`)** delivers immediate downstream utility (`89.5%` exact pronoun-to-canonical resolution on `19` resolved pronouns with zero F1 penalty), **Alternative 2 (`emit=best`)** improves calibrated precision (`+0.0130` P, `+0.0037` F1, `+0.0091` B³), and **Alternative 4 (`proposer`)** raises candidate coverage (`+2.1pp`) and B³ (`+0.0052`). **Alternative 5 (`record_cluster_context`)** trains stably in `bf16` (`gate` opens to `0.020102`, `0` dropped losses). The published `--model-schema` `per_head` `0.2626` (`+0.0214`) was the pronoun-only inference context. Re-scored on CPU on 2026-12-04 with predicted entities and arguments in the context, the same checkpoint is `0.2385` (`-0.0027` vs the control `0.2412`, null inside ±0.02) and `gold_menu` `per_head` is `0.2916` (`-0.0254`). Keep `record_cluster_context` off. The control was not re-scored: cluster context is off on that checkpoint, so its blind-test path did not change. Enable `record_argument_coref_canonical=True` (and optionally `entity_coref_candidates="proposer"`) whenever downstream consumers need canonical entity mentions on extracted arguments.
