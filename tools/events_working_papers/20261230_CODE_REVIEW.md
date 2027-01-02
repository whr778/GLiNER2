# Code review: whole project, 2026-12-30

**Date**: 2026-12-30
**Branch**: `merge/upstream-20261014` at `871183c1`
**Target**: Code, configs, converters, tests, docs, working papers, viewer, and Lambda scripts.
**Prior review**: [20261109_CODE_REVIEW.md](20261109_CODE_REVIEW.md)
**Follow-up on 2026-12-30 closed §3, fixed the three HIGH findings, fixed the six MEDIUM findings with a clear check, and fixed the LOW findings.** The working tree now carries those fixes on top of `871183c1`. `tests/models/test_sequence_limit.py` parametrizes span and boundary. Every finding below was traced against the live tree. A suspicion that could not be executed is listed as unconfirmed and is not a finding.

Traced 2026-12-30 with `uv run python` on this laptop. `/Volumes/Development` was unmounted. Licensed ACE splits are not in `data/`. Hub `whr778/gliner2-eb25b` and `whr778/gliner2-eb26a` were not loaded.

---

## 1. Verdict

The live event fine-tune path had one train/decode break that the existing test did not catch. A warm start whose YAML has no `model.boundary_head` block left `RecordHead.field_min_pair_logit` at `-inf` while decode used `-10.0`. That YAML shape is live on `wojood-hadath-eb23a`, `bkee-eb23a`, `casualty-ml-eb23a`, and `cmnee-lora-eb23a`. **Fixed 2026-12-30:** `_build_model` now copies the resolved floor on every warm start.

The `eb26a` mix on this disk is contaminated: four documents sit in train and in val or test. **Fixed 2026-12-31:** `eb26a.yaml` and `eb26a-balanced.yaml` now set `training.split_hygiene: raise`, matching the ACE configs. Training refuses until the files are cleaned.

`tools/data/check_leakage.py --config` did not pass `train_only`, so the documented aggregate gate was not the trainer's file list. On `eb26a` it tried to fetch `data/cmnee_ner_off.val.jsonl` and died. **Fixed 2026-12-30:** the gate now uses the trainer's `train_only` list. The same command now finishes and reports the four known overlaps.

Install docs and several `ImportError` strings named extras that `pyproject.toml` does not declare, and they named Python 3.10 against `requires-python >=3.12`. **Fixed 2026-12-30:** docs and hints now say Python 3.12+, `gliner2[local]`, `gliner2[segment]`, and `pip install disentangled-flash`.

The three HIGH findings are fixed. The six clear MEDIUM findings are fixed: one document key, tutorial base name, lineage note, publish-order comment, span fallback crash, and `from_encoder` remote-code default. **2.6 is fixed:** an eval override now copies `record_field_min_pair_logit` onto `record_decoder.field_min_pair_logit`. **2.4 is fixed:** the `eb26a` base configs now raise on split contamination. **2.7 is fixed:** joint decode now uses `resolve_record_threshold`, so a span sweep moves the instance gate with greedy. LOW findings 2.11–2.17 and 2.20 are fixed.

§3 is closed. Public `batch_extract` collates with `error_policy="fallback"`. Skip is not on that path. Mention-level `eb26a` ACE YAMLs load and form a clean A/B pair. Sequence-limit refuse is live on span and boundary.

---

## 2. Findings

### 2.1 HIGH — Warm start without `boundary_head` trains an unfloored argument pool — FIXED

`RecordHead` starts with no training-side pair-logit veto:

```1068:1072:gliner2/models/boundary/records.py
        # Minimum span-pair logit for TRAINING field candidates in `forward_group`,
        # mirroring the decode veto (`record_field_min_pair_logit` in decode_group).
        # -inf (default) = no training-side filter, the historical pool; train.py
        # copies the resolved setting (default -10.0) so train and decode cannot drift.
        self.field_min_pair_logit = float("-inf")
```

`from_pretrained` does not copy the resolved floor. The comment on the constructor says `train.py` does:

```1922:1925:gliner2/models/boundary/model.py
            # NOTE: `field_min_pair_logit` is NOT set here. Decode reads
            # `boundary_settings.record_field_min_pair_logit`; train.py copies
            # that resolved value onto the decoder so the training field pool
            # uses the same floor.
```

Before the fix, `_build_model` copied the floor only when the YAML contained a `boundary_head` key, then returned. The `from_encoder` path always synced. The pretrained path returned before that copy.

Traced on the local boundary checkpoint `out/joint-boundary-mmbert-10k/best`:

| `_build_model` YAML | `boundary_settings.record_field_min_pair_logit` | `record_decoder.field_min_pair_logit` |
|---|---:|---:|
| `pretrained` only | `-10.0` | `-inf` |
| `boundary_head: {}` | `-10.0` | `-10.0` |
| ACE-style `boundary_head` | `-10.0` | `-10.0` |

`forward_group` reads the decoder attribute (`records.py:1563`, `1700`). With `-inf` it keeps every candidate. Decode still vetoes at `-10.0` (`engine.py:3076`).

A scan of `tools/train/config/**/*.yaml` found **78** pretrained configs with no `boundary_head` block and **171** with one. Live event configs in the missing set include:

- `tools/train/config/wojood/wojood-hadath-eb23a.yaml` — full-rank event fine-tune, no `boundary_head`
- `tools/train/config/bkee/bkee-eb23a.yaml` — same
- `tools/train/config/casualty/casualty-ml-eb23a.yaml` — comment says the checkpoint carries `record_field_min_pair_logit -10`; the YAML does not restate `boundary_head`
- `tools/train/config/ab/cmnee-lora-eb23a.yaml` — comment: "The boundary head is not copied here."

ACE LoRA configs do carry `boundary_head`, so they take the sync path.

The existing test does not cover this path. `test_warm_start_applies_resolved_pair_logit_floor_when_yaml_omits_key` calls `_apply_boundary_head_overrides` directly (`tests/training/test_event_supervision_fixes.py:265-280`). It never calls `_build_model` with a pretrained YAML that omits `boundary_head`. That is a gate that cannot fail for the bug above.

`format_treatment_gate` prints `boundary_settings.record_field_min_pair_logit` (`trainer.py:716`), not `record_decoder.field_min_pair_logit`. On the broken warm start the gate would print `-10.0` while the training pool stays at `-inf`.

**Fix, 2026-12-30.** `_build_model` now calls `_sync_training_pair_logit_floor` on both the pretrained and `from_encoder` paths:

```1436:1445:tools/train/train.py
        if "boundary_head" in model_cfg:
            _apply_boundary_head_overrides(model, model_cfg["boundary_head"])
        _sync_training_pair_logit_floor(model)
        return model
    encoder = model_cfg.pop("encoder")
    model = AutoExtractor.from_encoder(
        encoder, architecture=architecture or "span", **model_cfg
    )
    _sync_training_pair_logit_floor(model)
    return model
```

Re-traced on `out/joint-boundary-mmbert-10k/best`:

| `_build_model` YAML | settings | decoder |
|---|---:|---:|
| `pretrained` only | `-10.0` | `-10.0` |
| `boundary_head: {}` | `-10.0` | `-10.0` |
| ACE-style `boundary_head` | `-10.0` | `-10.0` |
| `record_field_min_pair_logit: -4.0` | `-4.0` | `-4.0` |

`test_pretrained_build_without_boundary_head_floors_training_pool` calls `_build_model` on a tiny checkpoint whose YAML omits `boundary_head`.

---

### 2.2 HIGH — Install docs and error strings name extras and a Python version the package does not provide — FIXED

`pyproject.toml` declares `requires-python = ">=3.12"` and two extras: `segment` and `local`. Traced from installed metadata: `Provides-Extra: ['segment', 'local']`, `Requires-Python: >=3.12`.

Before the fix, `README.md` said Python 3.10 or newer and told the reader to install `gliner2[train]`, `gliner2[test]`, `gliner2[benchmark]`, and `gliner2[disentangled-flash]`. Those extras are not in `pyproject.toml`. `sentencepiece` and `protobuf` are already base dependencies (`pyproject.toml:95-96`).

The same missing extra was named in live error strings:

- `gliner2/processor.py` — `pip install "gliner2[train]"`
- `gliner2/training/lora.py`
- `gliner2/models/base.py` — `gliner2[disentangled-flash]`

`tests/test_peft_optional_import.py` asserted the `gliner2[train]` string, so the test pinned the stale hint.

**Fix, 2026-12-30.** README, RELEASE, and the three ImportError strings now match the package: Python 3.12+, extras `local` and `segment`, and `pip install disentangled-flash`. `sentencepiece` and `protobuf` hints name those packages. The peft test asserts `gliner2[local]`. `tests/test_install_hints.py` fails if README or RELEASE still say Python 3.10, or if a hint names an undeclared extra.

---

### 2.3 HIGH — `check_leakage.py --config` does not use the trainer's `train_only` file list — FIXED

The trainer resolves val and test with `train_only`:

```2836:2838:tools/train/train.py
        _split_files(corpora, "val", train_only) + _event_split(event_files, "val"), "val")
        ...
        _split_files(corpora, "test", train_only) + _event_split(event_files, "test"), "test")
```

Before the fix, the documented aggregate gate called `_split_files(corpora, split)` with the default empty `train_only`. On `eb26a` that list included `nuner_full`, `cmnee_ner_off`, `gliner_multilingual`, and 35 other train-only names.

Traced: `_split_files(eb26a.corpora, "val")` immediately printed `[data] data/cmnee_ner_off.val.jsonl missing; fetching ...` and died on the Hub fetch. `data/cmnee_ner_off.val.jsonl` is absent. `data/nuner_full.val.jsonl` and `data/nuner_full.test.jsonl` are present, so a successful fetch-or-skip path would also pool NuNER val/test documents the trainer never scores.

`tools/data/README.md:73` tells the operator to run this command as the gate. The trainer's own hygiene path is separate and does pass `train_only`.

**Fix, 2026-12-30.** `aggregate_gate` reads `data.train_only` and passes it to `_split_files`:

```95:101:tools/data/check_leakage.py
    train_only = set(data.get("train_only") or ())

    pooled, files_for = {}, {}
    for split in ("train", "val", "test"):
        files = [
            f for f in _split_files(corpora, split, train_only) + _event_split(events, split)
            if Path(f).exists() and Path(f).stat().st_size > 0
        ]
```

Re-traced on `eb26a`: val 23 files and test 22 files, matching the trainer. `cmnee_ner_off` and `nuner_full` stay in train only. `uv run python tools/data/check_leakage.py --config tools/train/config/base/eb26a.yaml` finished without a Hub fetch and reported train ∩ val = 2, train ∩ test = 2, val ∩ test = 0. `tests/data/test_check_leakage_train_only.py` fails if a `train_only` val copy is scored, and fails if the gate tries to fetch a missing `train_only` val file.

---

All HIGH, MEDIUM, and LOW findings below are fixed (with second-pass audit follow-ups applied 2027-01-02).

### 2.4 MEDIUM — Local `eb26a` mix shares four documents across train and val/test — FIXED

Before the fix, `eb26a.yaml` did not set `training.split_hygiene`. The trainer default is `drop` (`train.py:2788`). Training would remove the lower-priority copies. The files on disk are still contaminated.

Reconfirmed 2026-12-31, `document_key` identity, 1-based rows:

| pair | shared documents | live rows |
|---|---:|---|
| `gliner_multilingual.train` ∩ `text2json.val` | 2 | train 17912 vs val 390; train 43402 vs val 497 |
| `gliner_multilingual.train` ∩ `text2json.test` | 1 | train 17720 vs test 128 |
| `gliner_multilingual.train` ∩ `sentence_rex.test` | 1 | train 55516 vs test 157 |
| `gliner_multilingual.train` ∩ `scaling_joint/text2json.val` | 0 | |

The trainer loads both `data/text2json.val.jsonl` and `data/scaling_joint/text2json.val.jsonl`. The contamination is on the corpora val file. `eb26a-balanced` uses the same val/test files through `data/balanced3k/` symlinks and shares the same four documents. Default `drop` removes the train copies and leaves val and test in place. `gliner_multilingual` is train-only. ACE splits are absent here, so ACE contamination was not measured.

**Fix, 2026-12-31.** `eb26a.yaml` and `eb26a-balanced.yaml` now set `training.split_hygiene: raise`, the same policy as the ACE configs. Re-traced: both YAMLs read `raise`, and `check_and_clean` on the four live overlap records raises `ValueError`. The files on disk are unchanged. `eb25b.yaml` and `eb25b-balanced.yaml` still default to `drop`. `check_leakage.py --config tools/train/config/base/eb26a.yaml` still scores the files and stays red until those four documents are removed from train or from val/test.

`tests/training/test_event_supervision_fixes.py` asserts both `eb26a` base configs read `raise`. `pytest tests/training/test_event_supervision_fixes.py tests/training/test_ace_mention_configs.py tests/training/test_ace_document_decode.py`: 36 passed.

---

### 2.5 MEDIUM — Split routing and leakage checks do not share one document key — FIXED

`SplitWriter` groups on `normalize_group_key`, which runs `clean_text` first. Before the fix, `document_key` and `check_leakage.text_key` used NFKC/casefold/whitespace only.

Traced before the fix:

| input | `clean_text` | `document_key(text) == document_key(clean_text(text))` |
|---|---|---|
| `foo\u00adbar` | `foobar` | false |
| `foo\ufeffbar` | `foobar` | false |
| `foo\u200ebar` | `foobar` | false |
| `plain text` | `plain text` | true |

On disk, stored `input` still contains invisible characters that `clean_text` would drop:

- `data/sentence_rex.train.jsonl`: 1 / 34,314 rows.
- `data/gliner_multilingual.train.jsonl`: 4 / 73,892 rows.

**Fix, 2026-12-30.** `clean_text` lives in `split_hygiene`. `document_key` runs it first. `_split.clean_text` re-exports that function. `check_leakage.text_key` calls `document_key`. Re-traced: the three dirty strings now match their cleaned copies; ZWNJ stays distinct; hygiene drops train `foo\u00adbar` against test `foobar`; the five on-disk rows now key-match their cleaned copies. `pytest tests/test_split_hygiene.py tests/test_split_normalisation.py tests/data/test_check_leakage_train_only.py`: 28 passed with the neighbouring converter tests.

---

### 2.6 MEDIUM — Eval override of `record_field_min_pair_logit` does not move the training pool — FIXED

`apply_boundary_overrides` rebuilds `boundary_settings` and resyncs proposers and `max_field_tokens` (`eval_metrics.py:1853-1890`, `model.py:217-219`). Before the fix it did not assign `record_decoder.field_min_pair_logit`.

Traced before the fix on `out/joint-boundary-mmbert-10k/best`:

| load path | settings | decoder |
|---|---:|---:|
| `from_pretrained` | `-10.0` | `-inf` |
| `apply_boundary_overrides(..., {"record_field_min_pair_logit": -4.0})` | `-4.0` | `-inf` |
| YAML `boundary_head: {}` warm start, then the same override | `-4.0` | `-10.0` |

Decode calls `forward_group`, which reads the decoder attribute, then `decode_group`, which reads settings. On `out/maven-tier2-eventrecords/best`, six CASIE val docs, the unfloored eval pool kept 9,876 field candidates. Setting the decoder to `-10.0` kept 6,580 and left the emitted events unchanged on those six docs. Setting the decoder to `-4.0` kept 3,461 and changed emitted events on 4 of 6 docs.

**Fix, 2026-12-30.** `resync_derived_settings` now copies the resolved floor onto the decoder, the same place it already copies `max_field_tokens`. `apply_boundary_overrides` and `_apply_boundary_head_overrides` both call that resync. The treatment gate prints both readers.

Re-traced on `out/joint-boundary-mmbert-10k/best`:

| load path | settings | decoder |
|---|---:|---:|
| `from_pretrained` | `-10.0` | `-inf` |
| `apply_boundary_overrides(..., {"record_field_min_pair_logit": -4.0})` | `-4.0` | `-4.0` |
| later `apply_boundary_overrides(..., {"decode_mode": "greedy"})` | `-4.0` | `-4.0` |
| `load_with_overrides(..., None)` | `-10.0` | `-inf` |
| `resync_derived_settings` on a fresh load | `-10.0` | `-10.0` |

A plain eval load with no override still leaves the decoder at `-inf`. `evaluate_config` applies overrides only when a YAML eval-time key differs from the checkpoint. The 20-epoch `eb26a` / `eb25b` best models were not on this laptop, so those blind tests were not re-scored here.

`tests/training/test_event_supervision_fixes.py::test_eval_override_copies_pair_logit_floor_onto_decoder` fails if the override leaves the decoder behind. `pytest tests/training/test_event_supervision_fixes.py tests/training/test_phase1_event_improvements.py tests/test_boundary_head_overrides.py tests/models/boundary/test_event_improvements_1_to_5.py`: 74 passed.

---

### 2.7 MEDIUM — Joint decode keeps a 0.5 instance gate when the span threshold moves — FIXED

Default `decode_mode` is `greedy` (`configuration.py:275`). Default `record_anchor_threshold_wins` is false. Greedy event decode uses `resolve_record_threshold`, which then returns the span threshold (`engine.py:233-235`, `3053-3054`).

Before the fix, joint decode hardcoded the record anchor:

```1008:1011:gliner2/models/boundary/engine.py
        gate = dict(
            instance_threshold=self.boundary_settings.record_anchor_threshold,
            temperature=self.boundary_settings.record_temperature,
        )
```

Traced 2026-12-31 on `out/joint-boundary-mmbert-137k/best` with `record_anchor_threshold=0.5` and `record_anchor_threshold_wins=False`:

| span threshold | greedy record gate | joint instance gate before | joint instance gate after |
|---:|---:|---:|---:|
| 0.1 | 0.1 | 0.5 | 0.1 |
| 0.3 | 0.3 | 0.5 | 0.3 |
| 0.5 | 0.5 | 0.5 | 0.5 |
| 0.7 | 0.7 | 0.5 | 0.7 |

On the first casualty val document, greedy at span 0.1 emitted `injured=507`. Joint at span 0.1 emitted nothing before the fix, because the instance gate stayed 0.5. After the fix the joint gate is 0.1. That document is anchor-only, so joint still emits nothing: the beam rebuilds a natural record from role edges and skips the anchor field. On 12 casualty val documents at span 0.1, greedy emitted 22 structures and joint emitted 7. Those extra greedy fills were almost all false: field F1 0.0351 greedy, 0.0000 joint.

**Fix, 2026-12-31.** `_decode_joint` now sets `instance_threshold=resolve_record_threshold(self.boundary_settings, threshold)`. With `record_anchor_threshold_wins=True`, both gates stay 0.5. Re-traced: greedy output on the first casualty document is unchanged, and `out/maven-tier2-eventrecords/best` greedy event counts on 8 CASIE val documents stayed 39 / 5 / 1 at span 0.1 / 0.3 / 0.5.

Published Hub configs for `ev34`, `ev35`, `ev36`, and `eb25b-balanced` all carry `decode_mode: greedy`. This change does not move those greedy scores. `whr778/gliner2-eb26a` and full-mix `whr778/gliner2-eb25b` are not on the Hub.

`tests/models/boundary/test_record_threshold_precedence.py::test_joint_decode_consults_the_resolver` fails if joint decode stops calling the resolver. `pytest tests/models/boundary/test_record_threshold_precedence.py tests/models/boundary/test_joint_decode.py tests/models/boundary/test_joint_events.py tests/models/boundary/test_joint_keeps_event_records.py tests/models/boundary/test_joint_records.py`: 31 passed.

---

### 2.8 MEDIUM — User-facing event tutorial still names `eb21` as the current base — FIXED

The tutorial named `whr778/gliner2-eb21` as the current base. The published warm start since 2026-11-16 is `whr778/gliner2-eb23a`. Current base configs are `eb25b` / `eb26a`.

**Fix, 2026-12-30.** The load line names `whr778/gliner2-eb23a`. Section 6 names `eb23a` as the published base and `eb25b` / `eb26a` as the current unpublished configs. `docs/events_tutorial.md` no longer contains `eb21`.

---

### 2.9 MEDIUM — `MODEL_LINEAGE.md` says PAPER_0 §10.3 is TBD; the table is filled — FIXED

The lineage note said PAPER_0 §10.3's table was TBD in every cell. `PAPER_0_FOUNDATION.md:577-603` is a populated event-dataset sweep. That table is not the seven-arm struct-loss comparison the lineage cited.

**Fix, 2026-12-30.** The Stage 1 table cites §6. The note says §10.3 is filled and is the event-dataset sweep, and that the seven-arm WikiEvents comparison is still unwritten.

---

### 2.10 MEDIUM — `event_base_run.sh` header and body disagree on publish order — FIXED

The header said the model is pushed first. The body publishes metrics first (`event_base_run.sh:157-171`), then the model.

**Fix, 2026-12-30.** Header item 2 now says metrics are pushed first, then the model.

The body matches the workspace rule: publish metrics before the model. The header describes the opposite order. An operator who audits from the comment will misread a correct script. Catalog rows from October still say "model first" for `eb22d`; those rows describe the old script.

Idle stops themselves looked present: `idle_guard.sh` is the fourth stop for a box whose job never started, and `event_base_run.sh` still retries and verifies Hub uploads.

---

### 2.11 LOW — README lists two tutorials numbered 13 — FIXED

`README.md` linked Event Extraction as `tutorial/13-events.md` beside Span Attributes as `tutorial/13-span_attributes.md`. Training links 8–11 were also repeated later in the same file.

**Fix, 2026-12-30.** The events tutorial is `tutorial/17-events.md`. README, `tutorial/7-api.md`, and `tutorial/4-combined.md` point at that file. The advanced README block no longer repeats training links 8–11. Re-traced: `tutorial/13-events.md` is absent, README links `17-events.md`, and Span Attributes remains `13-span_attributes.md`.

---

### 2.12 LOW — `_native.py` documents a Unicode-version fallback that the loader does not run — FIXED

```3:6:gliner2/_native.py
The compiled extension ``gliner2._fast_core`` is strictly optional: if it is not
built or if the runtime Python Unicode version differs from the combining-mark
table compiled into the extension, callers transparently fall back to the pure
Python implementations with identical semantics.
```

Before the fix, `_load_fast_core` only caught `ImportError`. The extension publishes `UNICODE_VERSION` (`csrc/fast_core.cpp:994`). Traced on this laptop: Python `unicodedata.unidata_version` `15.0.0`, extension `UNICODE_VERSION` `15.0.0`, `FAST_CORE` loaded, `FAST_WHITESPACE_AVAILABLE` false.

**Fix, 2026-12-30.** `_load_fast_core` returns `None` when the compiled Unicode version differs from `unicodedata.unidata_version`. Re-traced: matching versions still load `FAST_CORE`; a forced `0.0.0` runtime version returns `None`; restoring `15.0.0` loads again. `pytest tests/test_fast_core.py`: the mismatch test passed.

---

### 2.13 LOW — ACE mention-level configs do not raise on split contamination — FIXED

Document ACE configs set `training.split_hygiene: raise`. Mention-level `ace2005-eb26a-coref-enable.yaml` did not set the key, so the trainer default `drop` applied. Same pattern on the `eb25a` and `eb25b` mention pairs.

**Fix, 2026-12-30.** The six mention YAMLs now set `split_hygiene: raise`. Re-traced all twelve `eb25a`/`eb25b`/`eb26a` ACE YAMLs: every one reads `raise`. Licensed ACE splits are still absent, so overlap on those shards was not scanned. TriggerLink weights still match the recipe: mention `0.0`, document `0.3` with `record_merge_coreferent: link`.

---

### 2.14 LOW — Four non-converter writers skip `dumps_record` — FIXED

Project rule: normalized UTF-8 JSONL via `dumps_record`. These wrote `json.dumps` for records:

| file | write |
|---|---|
| `tools/data/vote_annotations.py` | voted JSONL |
| `tools/data/adjudicate_absent_events.py` | sampled rows |
| `tools/data/stamp_record_metadata.py` | rewritten corpus |
| `tools/data/build_english_casualty_candidates.py` | candidate JSONL |

`tools/data/add_coref_clusters.py` documents its own `json.dumps` exception.

**Fix, 2026-12-30.** All four writers now emit `dumps_record`. Re-traced `vote_annotations.py` on two dirty run files whose `input` held `foo\u00adbar`: the voted line is `foobar` and equals `dumps_record` of that record. `pytest tests/data/test_dumps_record_writers.py`: 1 passed.

`convert_docfee.py:184-195` still shuffle-splits rows rather than documents. `tools/data/README.md:78-81` already records that debt for DocEE, DocFEE, and Mendeley.

---

### 2.15 LOW — Schema-dropout test does not check a nonzero probability — FIXED

The name said the resolved event probability is nonzero. The assertion only checked that the attribute exists. `tests/training/test_schema_dropout_knob.py` is the stronger gate. Traced: `apply_schema_dropout(SamplingConfig(), True)` leaves `remove_events_prob` at `0.2`.

**Fix, 2026-12-30.** The test now asserts `cfg.remove_events_prob == 0.2`. Re-traced the same call: `0.2`. `pytest tests/training/test_event_supervision_fixes.py tests/training/test_schema_dropout_knob.py` passed.

---

### 2.16 LOW — Catalog still carries RUNNING rows whose outcome was never written back — FIXED

`EXPERIMENT_CATALOG.md:78-79` already say the 2026-12-19 CASIE and WikiEvents replication checkpoints are on the Hub with no `test_metrics.json`. Older rows still opened with **RUNNING** even where a later sentence recorded the end.

**Fix, 2026-12-30.** Launch rows now point at the later recorded outcome, or say the outcome was never written back. No new F1 numbers were invented.

| row | later record |
|---|---|
| `eb22d-trace-h100` | 2026-10-27 `eb22d-epoch2-read` |
| `eb22d-epoch-read` | same epoch-2 row re-read epoch 1 |
| `eb22d` base | epochs 1–2 recorded; 5-epoch end not written back |
| `eb22c-anchorfix-trace` | no later epoch-read row |
| `eb21` | 2026-10-15 `eb21 DONE` |
| `eb20` | outcome cell now `ABANDONED` |
| `eb17-best` | later rows score the checkpoint; launch metrics never written back |
| `absneg4` | 2026-09-22 `absneg4-roles` NEGATIVE |
| cc_news full-menu | pilot done; main batch on the 2026-09-30 mix row |

`eb26a.yaml` and the ACE `eb26a` configs exist. There is still no `tools/lambda/eb25b_launch.sh` or `eb26a_launch.sh`. That matches the unpublished bases.

---

### 2.17 LOW — Gold-menu `event_type` is titled F1 in the white paper and recall in `METRICS.md` — FIXED

`METRICS.md:81`: report gold-menu `event_type` as recall. `WHITE_PAPER_EVENTS.md:41` states that gold-menu `event_type` precision is pinned and the F1 is a recall. The §7 table header said `event_type` F1.

**Fix, 2026-12-30.** The §7 column and the `eb25b` / `eb26a` placeholder rows now say `event_type` recall. Placeholder token names are unchanged.

`scripts/update_paper_metrics.py:44-51` reads top-level `eval_*_strict_micro_f1` keys. Those are the gold-menu global operating point, not `per_head.metrics`. A table filled by that script is a different measurement from `WHITE_PAPER_EVENTS.md` §7.

---

### 2.18 MEDIUM — Span `batch_extract` crashes on the default fallback for one malformed row — FIXED

`collate_fn_inference` defaults `error_policy` to `"fallback"`. A classification schema missing `labels` becomes a dummy record. `_create_fallback_record` omits `schema_special_positions`. Before the fix, span `_extract_embeddings_fast` indexed that empty list and raised `IndexError`. Boundary returned 3 results.

**Fix, 2026-12-30.** The fast path treats a missing schema-index row as empty positions. Span decode already skips an empty schema embedding list. Re-traced on the same three-row batch: span returns 3 results, middle payload `{}`, neighbours still extract `person` and `company`. A well-formed two-text batch still returns 2 aligned results. `pytest tests/test_span_fallback_batch.py`: 2 passed.

---

### 2.19 MEDIUM — `from_encoder` defaults `trust_remote_code=True` and runs encoder-config remote code — FIXED

Before the fix, `AutoExtractor.from_encoder` and `GLiNER2.from_encoder` defaulted `trust_remote_code=True` and forwarded the flag only to `AutoConfig.from_pretrained`. Default load of a local encoder with an `AutoConfig` `auto_map` wrote the config marker. `False` loaded `BertConfig` with the marker absent. `AutoModel`-only default left modeling code unloaded because the constructor still used trust false.

**Fix, 2026-12-30.** Both loaders default `trust_remote_code` to false and forward the flag to config, tokenizer, and constructor. Re-traced on the same tiny encoder:

| encoder `auto_map` | default | `True` |
|---|---|---|
| `AutoConfig` only | marker absent, `BertConfig` | config marker written, `ValueError` on `PayloadConfig` |
| `AutoModel` only | marker absent, `BertModel` | model marker written, `PayloadModel` |
| both | markers absent, `BertConfig` / `BertModel` | both markers written, `ValueError` on `PayloadConfig` |

`jhu-clsp/mmBERT-base` `AutoConfig` loads with trust false (`ModernBertConfig`, no `auto_map`). `pytest tests/test_remote_code_opt_in.py tests/test_auto_from_encoder.py`: 15 passed with `tests/test_config_utf8.py`.

---

### 2.20 LOW — Mention-level ACE `eb26a` YAMLs have no dedicated test — FIXED

Document decode tests parametrize `eb25a` / `eb25b` / `eb26a` (`tests/training/test_ace_document_decode.py:41`). No test file named the mention pairs.

**Fix, 2026-12-30.** `tests/training/test_ace_mention_configs.py` loads the three mention pairs, inherits parent coref keys, applies YAML overrides, and runs `apply_coref_clusters_mode` on a tiny records model. Re-traced:

- Each enable/ignore pair differs only in `training.coref_clusters`, `output_dir`, and `experiment_name`.
- `office_ace: true`, `ace_document` unset, `labels_file: labels/unified-full-v4.yaml`, no inline `labels:`, `split_hygiene: raise`.
- After overrides, TriggerLink weight `0.0`, merge `off`.
- Enable keeps MentionLink weight `0.3` and threshold `0.5`. Ignore applies `entity_coref_link_weight: 0.0` and `entity_coref_threshold: None`.
- `_check_ace_coref` still raises `ACE document gold requires TriggerLink training and link decoding` on the mention arm.

Licensed ACE splits and Hub `whr778/gliner2-eb26a` were not loaded. `pytest tests/training/test_ace_mention_configs.py`: 9 passed.

---

## 3. Closed unconfirmed items

These were executed on 2026-12-30. None remains unconfirmed.

### 3.1 `batch_extract` / `kept_indices`

Public `batch_extract` does not set `error_policy`. Inference collate defaults to `"fallback"` (`processor.py:672`), not `"raise"`. Fallback keeps the row, so `kept_indices` stays aligned and `metadata_list[sample_idx + i]` matches the collated order.

`error_policy="skip"` drops the middle row: `kept_indices == [0, 2]`, batch length 2. `batch_extract` never reads `kept_indices` (`runtime.py:516-540`). Forcing skip on the processor collate, with distinct per-text schemas:

- texts: `Alice works at Acme.` / `hello world` / `Bob works at Beta.`
- schemas: person / malformed classification / company
- span results: 2 rows; result 1 formatted with the malformed schema metadata (`{'entities': {}}`)
- boundary results: 2 rows; result 1 is Bob/company. Zipping to the original texts assigns Bob's extraction to `hello world`.

`num_workers>0` builds `ExtractorCollator(..., is_training=False)` without `allow_invalid_samples` (`runtime.py:431-445`), so that path also stays on fallback. Trainer eval loss uses skip when `allow_invalid_samples` is true (`trainer.py:561-565`). Decode uses `_predict` → `batch_extract` (`eval_metrics.py:527-529`) after dropping records with no usable gold schema. ACE mention YAMLs set `allow_invalid_samples: true` and `error_policy: skip`; those keys govern the trainer collator, not public `batch_extract`.

The skip/metadata mismatch is real when collate skip is forced. It is not live on the public `batch_extract` default or on trainer decode. The live default-path break is §2.18.

### 3.2 Mention-level `eb26a` ACE YAMLs

Closed as §2.20. The mention pairs now have `tests/training/test_ace_mention_configs.py`.

### 3.3 Sequence-limit refuse on boundary

`check_input_length` lives on `models/base.py`. Span encode and boundary `encode_tokens` both call it. Traced on tiny span and tiny boundary models with `max_len=32` and a 40-label schema: both raised `sequence length 90 exceeds model max_len 32`. A short schema extracted. Train mode accepted an 80-token batch. `tests/models/test_sequence_limit.py` now parametrizes both architectures; `uv run pytest tests/models/test_sequence_limit.py`: 4 passed.

### 3.4 `from_encoder` `trust_remote_code`

Closed as §2.19.

---

## 4. What looked sound

- Empty inline `labels: {events: {}}` does not override `labels_file` (`train.py` `load_labels_cfg`; existing test).
- Gold `output.events` vs prediction `event_extraction` scoring split is the live one.
- `expand_argument_coref` is forced off on eval items.
- `record_merge_coreferent: link` without a trained TriggerLink raises.
- Trainer split hygiene materializes records and defaults to `drop`. ACE document and mention configs raise.
- Active `eb26a` / ACE `eb26a` configs point at `labels/unified-full-v4.yaml` and do not carry a competing inline `labels:` block.
- All `convert_*.py` writers checked in the converter pass use `dumps_record` or `SplitWriter`.
- Inference overlong refuse is on `check_input_length` and covered for the span and boundary tiny models.
- Public `batch_extract` collates with fallback and does not skip rows. Trainer decode filters empty gold schemas, then calls `batch_extract`.
- Mention-level `ace2005-eb26a-coref-{enable,ignore}.yaml` form a clean A/B pair, load through the train helpers on a tiny records model, and are covered by `tests/training/test_ace_mention_configs.py`.
- `GLiNER2.from_pretrained` default does not import an `AutoConfig` `auto_map` payload.
- v2.2.1 merge tests keep `FAST_WHITESPACE_AVAILABLE` false and cover CJK / `segmented:*` parity.
- Viewer predictions path jail and localhost CORS allowlist are in place. The API is unauthenticated and documented as a local tool.
- Lambda scripts still probe HF write with upload-then-delete, retry Hub publishes, and arm an idle guard before the job starts.
- `WHITE_PAPER_EVENTS.md` leaves `eb25b` / `eb26a` metrics as bracket placeholders. `eb23a` per-head mixed-test figures in that paper match the 2026-12-26 Hub read recorded in the catalog: `event_argument` strict micro-F1 `0.4561`, support 26,768.

---

## 5. Method

Read: prior reviews, `TODO.md`, `WHITE_PAPER_EVENTS.md`, trainer / record-head / engine / hygiene / leakage / packaging / tutorial / Lambda publish path.

Executed:

1. `_build_model` on `out/joint-boundary-mmbert-10k/best` with and without `boundary_head`.
2. `apply_boundary_overrides` of `record_field_min_pair_logit` to `-4.0`.
3. `resolve_record_threshold` vs the joint instance gate.
4. Document-key vs `clean_text` on synthetic strings and four on-disk JSONL files.
5. Local `eb26a` train/val/test overlap scan on the trainer file list, then a print of the four shared documents.
6. `_split_files` on `eb26a` val without `train_only`, which attempted the `cmnee_ner_off.val` fetch.
7. Installed package extras and `Requires-Python`.
8. `_native` Unicode versions on this interpreter.
9. Span and boundary sequence-limit refuse, then `pytest tests/models/test_sequence_limit.py`.
10. `batch_extract` on a three-row batch with a malformed middle classification schema: default fallback, forced skip, span vs boundary.
11. Mention-level ACE `eb25a` / `eb25b` / `eb26a` YAML diffs and `eb26a` load through train helpers on a tiny records model.
12. `AutoExtractor.from_encoder` / `GLiNER2.from_encoder` against a local encoder `auto_map`, default vs `trust_remote_code=False`, and `from_pretrained` on the same config map.
13. `_build_model` pair-logit floor before and after the pretrained sync, including a YAML override to `-4.0`.
14. `check_leakage.py --config eb26a` after passing `train_only`, plus `tests/data/test_check_leakage_train_only.py`.
15. Installed extras and `Requires-Python` against README, RELEASE, and ImportError hints, then `pytest tests/test_peft_optional_import.py tests/test_install_hints.py`.
16. Document-key vs `clean_text` after unifying `document_key`, then the hygiene / normalisation / leakage tests.
17. Span `batch_extract` on the malformed middle schema after the fast-path empty-index guard, then `tests/test_span_fallback_batch.py`.
18. `from_encoder` remote-code markers after defaulting trust false and forwarding the flag, then `tests/test_remote_code_opt_in.py`.
19. README tutorial numbering after renaming `tutorial/13-events.md` to `tutorial/17-events.md`.
20. `_native._load_fast_core` on matching Unicode versions and on a forced mismatch.
21. ACE mention YAML `split_hygiene` after setting `raise`, then `tests/training/test_ace_mention_configs.py`.
22. `vote_annotations.py` on dirty `foo\u00adbar` inputs after routing the four writers through `dumps_record`.
23. Schema-dropout `remove_events_prob` after the test asserted `0.2`.
24. Catalog RUNNING titles against later recorded outcomes.
25. Eval pair-logit floor before and after `resync_derived_settings` copied it, then the neighbouring override tests.
26. `eb26a` / `eb26a-balanced` hygiene policy after setting `raise`, then `check_and_clean` on the four live overlap records.
27. Joint vs greedy instance gates before and after `_decode_joint` called `resolve_record_threshold`, then the joint resolver test.

Not executed: a full `pytest` sweep, a GPU train step, ACE conversion, a Hub load of `eb23a` / `eb25b` / `eb26a`, or a re-score of the 20-epoch `eb26a` / `eb25b` best models. Full-mix `eb25b` and `eb26a` were still absent from the Hub on 2026-12-31.

---

## 6. Second-pass audit follow-ups (2027-01-02)

An audit of this review and commits `fca43b3d`..`210f3913` traced and fixed the following follow-ups:

- **§2.1 / §2.6 (`record_field_min_pair_logit`, `eval_provenance`, `eval.py`):** Removed the `floor > -inf` guard in `resync_derived_settings`, `_apply_boundary_head_overrides`, and `_sync_training_pair_logit_floor` so `-inf` actually disables the decoder floor. Updated `sweep_min_field_pair_logit` to check decoder-floor parity before reusing `baseline_metrics` and to restore `decoder.field_min_pair_logit` on exit. Fixed `evaluate_config` to record `gold_eval_thr` (not YAML `ev["threshold"]`) in `eval_provenance`. Added `--record-field-min-pair-logit` to `tools/train/eval.py`. Replaced the source-grep and `try/except Exception` tests in `tests/training/test_event_supervision_fixes.py` with behavioral tests.
- **§2.2 (packaging docs):** Removed false "no torch required" / "remain torch-free" base-install claims from `README.md` and `RELEASE.md` (base `pyproject.toml` pins `gliner`, `peft`, `kernels`, `transformers`), with a regression check in `tests/test_install_hints.py`.
- **§2.3 / §2.4 (leakage & split hygiene):** Eliminated the duplicate `load(files)` pass in `tools/data/check_leakage.py:aggregate_gate`. Set `training.split_hygiene: raise` on `eb25b.yaml` and `eb25b-balanced.yaml`. Removed the four overlapping train rows from `data/gliner_multilingual.train.jsonl` (`73,892 -> 73,888`) and `data/balanced3k/gliner_multilingual.train.jsonl` (`62,521 -> 62,517`), leaving val/test untouched and verifying `0` overlaps.
- **§2.7 / `210f3913` (joint decode & `model_schema`):** Wired per-group `instance_thresholds` into `_decode_joint`, `boundary_record_groups_to_role_edges`, and `boundary_record_instance_nodes` so joint decode matches greedy on `per_head["structure"]` and `_event_thresholds`. Guarded secondary `model_schema` calibration in `train.py:main()` when `decode_mode == "joint"` to match `_model_schema_pass`'s skip (`210f3913`). Documented the skip in `tools/lambda/joint_rescore_job.sh` and reconciled the two 2026-12-31 rows in `EXPERIMENT_CATALOG.md`.
- **§2.14 (`dumps_record` writers):** Routed `tools/data/stamp_field_cardinality.py` (also switching from `.splitlines()` to file iteration so raw U+2028 does not fragment lines on read) and `tools/data/screen_ccnews_candidates.py` through `_split.dumps_record`, and expanded `tests/data/test_dumps_record_writers.py` to cover all six non-converter JSONL writers.
- **§2.17 (`WHITE_PAPER_EVENTS.md` §7):** Restored `event_type` strict micro-F1 labels (`gold-menu P=1.0`) for `0.8650`, `0.9414`, and `0.9259` so strict micro-F1 is not mislabeled as raw recall (`eb22g` actual recall is `0.8894`), and aligned §1 and §8 labels/placeholders.
- **§2.18 (span fallback):** Updated `_extract_embeddings_loop` (`gliner2/processor.py`) to use precomputed `schema_special_indices` when present, eliminating the `{'dummy': []}` leak on `token_pooling="mean"` and `"max"`, and parametrized `tests/test_span_fallback_batch.py` across `first`, `mean`, and `max`.
