"""Fixes from the 2026-12-20 event-training review, one test per mechanism.

Each test is written so it fails on the pre-fix code: chunking dropped a whole
multi-trigger event when one mention fell outside the window; the anchor gate
starved argument supervision late in the anneal; `task_loss_weights` never
reached the record loss; `skip_sample` zeroed mentions but kept records;
string event arguments supervised every occurrence; dropped auxiliary losses
were warning-only; an empty inline labels category silently replaced the
shared file's category.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "train"))


# ---------------------------------------------------------------- F5 chunking

def test_chunking_keeps_placed_trigger_of_multi_trigger_event():
    from gliner2.training import chunking
    from gliner2.training.chunking import _filter_events

    chunking._CHUNK_DROPS.clear()
    text = "alpha struck the depot . beta struck the depot again later ."
    ev = {
        "event_type": "Attack",
        "triggers": ["alpha struck", "beta struck"],
        "arguments": [{"role": "place", "entity": "the depot"}],
    }
    # Chunk holds only the first trigger mention.
    kept = _filter_events([ev], text[:24], 0, 24)
    assert len(kept) == 1, "event with one placed trigger must survive the chunk"
    assert kept[0]["triggers"] == ["alpha struck"]
    assert chunking._CHUNK_DROPS["trigger_mentions_cut"] == 1

    # No trigger in chunk: event dropped, and counted.
    kept_none = _filter_events([ev], "unrelated words only", 0, 20)
    assert kept_none == []
    assert chunking._CHUNK_DROPS["events_dropped_no_trigger_in_chunk"] == 1


# ------------------------------------------------------- F1 anchor injection

def test_anchor_query_gold_survives_zero_scheduled_injection():
    from gliner2.models.boundary.proposal import assemble_candidates

    torch.manual_seed(0)
    b, q, c, n = 1, 2, 2, 8
    starts = torch.zeros(b, q, c, dtype=torch.long)
    ends = torch.zeros(b, q, c, dtype=torch.long)
    scores = torch.zeros(b, q, c)
    valid = torch.zeros(b, q, c, dtype=torch.bool)
    qm = torch.ones(b, q, dtype=torch.bool)
    gold = torch.tensor([[[[2, 3]], [[5, 6]]]])
    gm = torch.ones(b, q, 1, dtype=torch.bool)
    # Query 0 follows the annealed schedule at p=0; query 1 is a record anchor
    # at the anchor rate p=1.
    prob = torch.tensor([[0.0, 1.0]])
    _, _, gold_out, *_ = assemble_candidates(
        starts, ends, scores, valid, qm, capacity=8, n_boundaries=n,
        gold_pairs=gold, gold_mask=gm, gold_injection_prob=prob,
    )
    assert not gold_out[0, 0].any(), "non-anchor query at p=0 must inject nothing"
    assert gold_out[0, 1].any(), "anchor query gold must be injected at p=0 schedule"


def test_anchor_query_mask_marks_natural_anchor_queries():
    from gliner2.models.boundary.model import BoundaryExtractorModel
    from gliner2.processing.records import (
        FieldCardinality, RecordFieldSpec, RecordSpec,
    )

    spec = RecordSpec(
        task_index=0, task_name="purchase", task_type="events", mode="natural",
        fields=(
            RecordFieldSpec(1, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(2, "item", 1, FieldCardinality.OPTIONAL_ONE),
        ),
        anchor_query_id=1,
    )
    latent = RecordSpec(
        task_index=1, task_name="order", task_type="json_structures", mode="latent",
        fields=(RecordFieldSpec(2, "item", 0, FieldCardinality.OPTIONAL_ONE),),
        anchor_query_id=None,
    )
    batch = SimpleNamespace(record_specs=({0: spec, 1: latent},))
    query_mask = torch.ones(1, 4, dtype=torch.bool)
    mask = BoundaryExtractorModel._anchor_query_mask(None, batch, query_mask)
    assert mask is not None
    assert mask[0].tolist() == [False, True, False, False]


# ------------------------------------------------------------- F3 record dose

def _tiny_batch_and_model():
    from gliner2.processor import SamplingConfig, SchemaTransformer
    from gliner2.training import ExtractorCollator
    from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer
    from tests.models.boundary.test_record_head_pipeline import (
        _build_tiny_records_model,
    )

    model = _build_tiny_records_model()
    model.train()
    proc = SchemaTransformer(
        tokenizer=build_tiny_tokenizer(),
        sampling_config=SamplingConfig(
            remove_json_structure_prob=0.0, shuffle_json_fields=False,
            remove_json_field_prob=0.0, synthetic_entity_label_prob=0.0,
        ),
    )
    collator = ExtractorCollator(
        proc, is_training=True, architecture="boundary", max_gold_per_query=16
    )
    output_dict = {
        "json_structures": [{"purchase": {"buyer": "Alice", "item": "apples"}}],
        "record_metadata": {"purchase": {"mode": "natural", "anchor": "buyer"}},
    }
    batch = collator([("Alice bought apples and Bob sold oranges", output_dict)])
    return model, batch


def test_task_loss_weight_scope_all_scales_record_field_loss():
    import dataclasses

    model, batch = _tiny_batch_and_model()
    base = model.forward(batch)
    base_field = float(base.losses["record_field_loss"].detach())
    if base_field == 0.0:
        import pytest
        pytest.skip("tiny fixture produced no record field loss")

    def _set_settings(**kw):
        model.boundary_settings = dataclasses.replace(model.boundary_settings, **kw)
        model.boundary_head.settings = model.boundary_settings

    _set_settings(task_loss_weights={"json_structures": 3.0},
                  task_loss_weight_scope="all")
    dosed = model.forward(batch)
    dosed_field = float(dosed.losses["record_field_loss"].detach())
    assert dosed_field > base_field * 1.5, (
        f"scope 'all' with weight 3.0 must raise the record field term: "
        f"{base_field} -> {dosed_field}"
    )

    _set_settings(task_loss_weight_scope="span")
    span_only = model.forward(batch)
    assert float(span_only.losses["record_field_loss"].detach()) == base_field, (
        "scope 'span' must not reach the record loss"
    )


# ------------------------------------------------- F7b skip_sample symmetry

def test_skip_sample_drops_records_with_mentions():
    from gliner2.processing.targets import (
        MentionTarget, RecordTarget, TargetGraph, pad_target_graphs,
    )

    mentions = tuple(
        MentionTarget(query_id=0, start=i, end=i + 1) for i in range(40)
    )
    graph = TargetGraph(
        mentions=mentions,
        records=(RecordTarget(instance_id="r0", task_index=0),),
    )
    out = pad_target_graphs(
        [graph], query_counts=[1], text_lengths=[256],
        max_gold_per_query=32, on_capacity_exceeded="skip_sample",
        build_dense=False,
    )
    assert not out.mention_mask.any()
    assert not out.records, (
        "a capacity-skipped sample must lose its records too, not train "
        "arguments for a row whose mention gold was removed"
    )


# ------------------------------------------- F7a nearest string occurrence

def test_string_trigger_resolves_to_one_occurrence_nearest_unique_argument():
    from gliner2.processor import SchemaTransformer, _GoldContext
    from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer

    proc = SchemaTransformer(tokenizer=build_tiny_tokenizer())
    text = "Ann killed Bob . later Carol killed Dave ."
    tokens = proc._tokenize_text(text)
    ctx = _GoldContext(
        text=text, text_tokens=tokens, start_idx_map=[], end_idx_map=[],
        len_prefix=0, char_limit=None,
    )
    all_matches = proc._resolve_gold("killed", ctx)
    assert all_matches == [(1, 1), (6, 6)], "fixture needs two occurrences of the trigger"
    carol = proc._resolve_gold("Carol", ctx)
    assert carol == [(5, 5)]
    chosen = proc._resolve_event_trigger_gold("killed", ctx, [carol[0][0]])
    assert chosen == [(6, 6)]
    first = proc._resolve_event_trigger_gold("killed", ctx, [])
    assert first == [(1, 1)]


def test_string_argument_resolves_to_nearest_trigger_occurrence():
    from gliner2.processor import SchemaTransformer, _GoldContext
    from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer

    proc = SchemaTransformer(tokenizer=build_tiny_tokenizer())
    text = "met Ann . left . met Bob . Ann left ."
    tokens = proc._tokenize_text(text)
    ctx = _GoldContext(
        text=text, text_tokens=tokens, start_idx_map=[], end_idx_map=[],
        len_prefix=0, char_limit=None,
    )
    all_matches = proc._resolve_gold("Ann", ctx)
    assert len(all_matches) == 2, "fixture needs two occurrences of the argument"

    trigger = proc._resolve_gold("met", ctx)
    nearest = proc._resolve_gold("Ann", ctx, anchor=trigger[-1][0])
    assert nearest == [all_matches[-1]], (
        "with a later trigger, the argument must resolve to the occurrence "
        "nearest that trigger, not every occurrence"
    )
    # Offset-anchored and anchorless paths are unchanged.
    assert proc._resolve_gold("Ann", ctx) == all_matches


# ------------------------------------------- F9 training-pool pair-logit floor

def test_forward_group_applies_field_min_pair_logit_only_when_set():
    from gliner2.models.boundary.records import RecordHead
    from gliner2.processing.records import (
        FieldCardinality, RecordFieldSpec, RecordSpec,
    )
    from tests.models.boundary.test_record_head_pipeline import make_candidates

    spec = RecordSpec(
        task_index=0, task_name="purchase", task_type="json_structures", mode="natural",
        fields=(
            RecordFieldSpec(0, "buyer", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(1, "item", 1, FieldCardinality.OPTIONAL_ONE),
        ),
        anchor_query_id=0,
    )
    torch.manual_seed(0)
    cands = make_candidates([[(0, 1), (3, 4)], [(1, 2), (4, 5)]], 24, high_logit_field=0)
    cands.pair_logits[0, 1] = torch.tensor([0.0, -20.0])

    head = RecordHead(24, record_dim=24, instance_queries=8)
    group = head.forward_group(spec, torch.randn(2, 24), cands, 0)
    assert group.field_spans[1].shape[0] == 2, "default (-inf) keeps every candidate"

    head.field_min_pair_logit = -10.0
    group = head.forward_group(spec, torch.randn(2, 24), cands, 0)
    assert group.field_spans[1].shape[0] == 1, (
        "a set floor must drop the -20 logit candidate from the TRAINING pool, "
        "matching the decode veto"
    )
    assert group.field_spans[0].shape[0] == 2, "the anchor field is never floored"


def test_warm_start_applies_resolved_pair_logit_floor_when_yaml_omits_key():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "train"))
    import train as T
    from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model

    model = _build_tiny_records_model()
    assert model.record_decoder.field_min_pair_logit == float("-inf")
    T._apply_boundary_head_overrides(model, {"record_coref_link_weight": 0.0})
    assert model.boundary_settings.record_field_min_pair_logit == -10.0
    assert model.record_decoder.field_min_pair_logit == -10.0, (
        "a warm start must floor the training pool at the resolved -10.0 "
        "even when the yaml omits record_field_min_pair_logit"
    )


def test_pretrained_build_without_boundary_head_floors_training_pool(tmp_path):
    """``_build_model`` must copy the decode floor even when YAML omits ``boundary_head``."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "train"))
    import train as T
    from tests.fixtures.tiny_boundary_checkpoint import save_tiny_boundary_checkpoint

    src = tmp_path / "base"
    save_tiny_boundary_checkpoint(src)
    model = T._build_model({"pretrained": str(src), "architecture": "boundary"})
    assert model.boundary_settings.record_field_min_pair_logit == -10.0
    assert model.record_decoder.field_min_pair_logit == -10.0

    overridden = T._build_model({
        "pretrained": str(src),
        "architecture": "boundary",
        "boundary_head": {"record_field_min_pair_logit": -4.0},
    })
    assert overridden.boundary_settings.record_field_min_pair_logit == -4.0
    assert overridden.record_decoder.field_min_pair_logit == -4.0


def test_eval_override_copies_pair_logit_floor_onto_decoder():
    """``apply_boundary_overrides`` must move the training-pool floor with settings."""
    from gliner2.training.eval_metrics import apply_boundary_overrides
    from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model

    model = _build_tiny_records_model()
    assert model.record_decoder.field_min_pair_logit == float("-inf")
    apply_boundary_overrides(model, {"record_field_min_pair_logit": -4.0})
    assert model.boundary_settings.record_field_min_pair_logit == -4.0
    assert model.record_decoder.field_min_pair_logit == -4.0, (
        "an eval floor override must copy onto record_decoder.field_min_pair_logit"
    )

    apply_boundary_overrides(model, {"decode_mode": "greedy"})
    assert model.boundary_settings.record_field_min_pair_logit == -4.0
    assert model.record_decoder.field_min_pair_logit == -4.0


def test_decode_mode_override_does_not_move_an_unfloored_pool():
    """`--decode-mode joint` must not copy the settings floor onto a fresh load."""
    from gliner2.training.eval_metrics import apply_boundary_overrides
    from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model

    model = _build_tiny_records_model()
    assert model.record_decoder.field_min_pair_logit == float("-inf")
    apply_boundary_overrides(model, {"decode_mode": "joint"})
    assert model.boundary_settings.decode_mode == "joint"
    assert model.record_decoder.field_min_pair_logit == float("-inf"), (
        "a decode_mode override copied the settings floor onto the decoder"
    )


def test_joint_decode_skips_model_schema_pass():
    """`--decode-mode joint` must not score model_schema.

    Joint eval currently drops the calibrated per-head argument gate, so that
    pass is not the published operating point. The skip has to fire before the
    checkpoint is loaded, or a missing path would hide a live joint score.
    """
    from train import _model_schema_pass

    ev = {
        "model_schema": True,
        "batch_size": 1,
        "threshold": 0.5,
        "stopwords": None,
        "threshold_per_head": True,
    }
    out = _model_schema_pass(
        Path("/no/such/ckpt"),
        [],
        ev,
        {},
        {"boundary_overrides": {"decode_mode": "joint"}},
        split_label="test",
    )
    assert out is None


def test_greedy_decode_does_not_skip_model_schema_pass():
    """Greedy model_schema must still load the checkpoint."""
    from train import _model_schema_pass

    ev = {
        "model_schema": True,
        "batch_size": 1,
        "threshold": 0.5,
        "stopwords": None,
        "threshold_per_head": True,
    }
    try:
        _model_schema_pass(
            Path("/no/such/ckpt"),
            [],
            ev,
            {},
            {"boundary_overrides": {"decode_mode": "greedy"}},
            split_label="test",
        )
    except Exception:
        return
    raise AssertionError("greedy model_schema skipped the checkpoint load")


def test_eval_config_does_not_treat_yaml_pair_logit_floor_as_an_override():
    """YAML keeps the training floor; calibration owns the eval floor.

    EV36 combo YAML has -10 and the checkpoint has the model_schema floor -2.
    Copying the YAML value made eval.py score model_schema at -10 and skip per-head.
    """
    import inspect
    from train import evaluate_config

    src = inspect.getsource(evaluate_config)
    assert 'bh.pop("record_field_min_pair_logit", None)' in src
    assert 'if "record_field_min_pair_logit" not in (overrides or {})' in src


# ------------------------------------------------------------- F8 counters

def test_dropped_aux_loss_counter_counts_each_kind():
    from gliner2.models.boundary import model as M

    before = M.dropped_aux_loss_counts()
    M._note_dropped_aux_loss("record_runtime_error")
    M._note_dropped_aux_loss("record_runtime_error")
    M._note_dropped_aux_loss("record_target_capacity")
    after = M.dropped_aux_loss_counts()
    assert after["record_runtime_error"] == before.get("record_runtime_error", 0) + 2
    assert after["record_target_capacity"] == before.get("record_target_capacity", 0) + 1


def test_coref_link_unseeded_counter_exists():
    from gliner2.models.boundary.records import coref_link_unseeded_counts

    counts = coref_link_unseeded_counts()
    assert set(counts) == {"unseeded", "gold_mentions"}
    assert counts["unseeded"] <= counts["gold_mentions"]


# ------------------------------------------------- F11 labels + schema log

def test_empty_inline_labels_category_keeps_file_category(tmp_path):
    import yaml

    import train as T

    labels = {
        "labels": {
            "entities": {"map": {"LOC": "Location"}},
            "events": {"map": {"Attack": "attack"}},
        }
    }
    labels_path = tmp_path / "labels.yaml"
    labels_path.write_text(yaml.safe_dump(labels), encoding="utf-8")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("{}", encoding="utf-8")
    cfg = {"labels_file": "labels.yaml", "labels": {"events": {}}}
    merged = T.load_labels_cfg(cfg, str(cfg_path))
    assert merged["events"] == {"map": {"Attack": "attack"}}, (
        "an empty inline `events: {}` must not override the labels_file category"
    )
    assert merged["entities"] == {"map": {"LOC": "Location"}}


def test_base_configs_select_on_document_eval_and_keep_head_min():
    from pathlib import Path
    import sys
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "train"))
    import train as T

    root = Path(__file__).resolve().parents[2] / "tools" / "train" / "config" / "base"
    for name in ("eb25b.yaml", "eb25b-balanced.yaml", "eb26a.yaml", "eb26a-balanced.yaml"):
        cfg = yaml.safe_load((root / name).read_text(encoding="utf-8"))
        built = T._build_training_config(cfg)
        assert built.eval_full_documents is True, name
        assert built.metric_for_best == "eval_overall_strict_head_min_f1", name
        if name.startswith("eb26a"):
            assert cfg["training"]["split_hygiene"] == "raise", name


def test_eb26a_configs_are_exact_one_group_treatment_over_eb25b():
    from pathlib import Path
    from gliner2.configuration import BoundaryHeadSettings, validate_boundary_head
    import yaml

    root = Path(__file__).resolve().parents[2] / "tools" / "train" / "config" / "base"
    expected_bh_additions = {
        "record_candidate_span_content": True,
        "record_link_between_context": True,
        "record_span_content_dim": 64,
        "record_link_structural_geom": True,
        "coref_link_sentence_feature": True,
    }
    expected_grid = [round(0.10 + 0.05 * i, 2) for i in range(17)]

    for ctrl_name, treat_name in (
        ("eb25b.yaml", "eb26a.yaml"),
        ("eb25b-balanced.yaml", "eb26a-balanced.yaml"),
    ):
        ctrl = yaml.safe_load((root / ctrl_name).read_text(encoding="utf-8"))
        treat = yaml.safe_load((root / treat_name).read_text(encoding="utf-8"))
        assert treat["data"] == ctrl["data"], treat_name
        assert treat["labels_file"] == ctrl["labels_file"], treat_name

        tr_diffs = {
            k for k in set(ctrl["training"]) | set(treat["training"])
            if ctrl["training"].get(k) != treat["training"].get(k)
        }
        assert tr_diffs == {"experiment_name", "output_dir", "split_hygiene"}, (treat_name, tr_diffs)
        assert treat["training"]["split_hygiene"] == "raise", treat_name

        ctrl_bh = ctrl["model"]["boundary_head"]
        treat_bh = treat["model"]["boundary_head"]
        bh_diffs = {
            k: treat_bh.get(k)
            for k in set(ctrl_bh) | set(treat_bh)
            if ctrl_bh.get(k) != treat_bh.get(k)
        }
        assert bh_diffs == expected_bh_additions, (treat_name, bh_diffs)

        settings = BoundaryHeadSettings(**validate_boundary_head(treat_bh))
        assert settings.record_candidate_span_content is True
        assert settings.record_link_between_context is True
        assert settings.record_span_content_dim == 64
        assert settings.record_link_structural_geom is True
        assert settings.coref_link_sentence_feature is True
        assert settings.record_role_seed_from_entities is False
        assert settings.record_role_entity_compat is False

        ev_diffs = {
            k for k in set(ctrl["eval"]) | set(treat["eval"])
            if ctrl["eval"].get(k) != treat["eval"].get(k)
        }
        assert ev_diffs == {"event_argument_threshold_sweep"}, (treat_name, ev_diffs)
        assert treat["eval"]["event_argument_threshold_sweep"] == expected_grid


def test_cmnee_pair_carries_the_casie_review_keys_and_stays_one_variable():
    from pathlib import Path
    import yaml

    root = Path(__file__).resolve().parents[2] / "tools" / "train" / "config" / "events"
    left = yaml.safe_load((root / "cmnee-eb23a.yaml").read_text(encoding="utf-8"))
    right = yaml.safe_load((root / "cmnee-multi.yaml").read_text(encoding="utf-8"))
    left_bh = left["model"]["boundary_head"]
    right_bh = right["model"]["boundary_head"]
    assert left_bh["record_coref_link"] is True
    assert left_bh["record_coref_link_weight"] == 0.3
    assert left_bh["record_anchor_injection_prob"] == 1.0
    assert left_bh["record_field_min_pair_logit"] == -10.0
    assert "record_negative_instances" not in left_bh
    # multi-v1 is shared-pool, so the control cannot take TriggerLink.
    assert "record_coref_link" not in right_bh
    assert right_bh["record_coref_link_weight"] == 0.0
    assert right_bh["record_field_min_pair_logit"] == -10.0
    assert "record_negative_instances" not in right_bh
    assert left["training"]["eval_full_documents"] is True
    assert right["training"]["eval_full_documents"] is True
    assert left["model"]["pretrained"] != right["model"]["pretrained"]
    assert left["data"] == right["data"]
    train_diffs = {
        k for k in set(left["training"]) | set(right["training"])
        if left["training"].get(k) != right["training"].get(k)
    }
    assert train_diffs == {"experiment_name", "output_dir"}


def test_schema_dropout_default_true_resolves_nonzero_event_prob():
    """The gate that can fail for test 6 of the review: with the config key
    omitted (default True), the resolved remove_events_prob is whatever
    SamplingConfig carries -- the startup log prints it, and this pins that
    the resolved value is visible rather than silently assumed zero."""
    from gliner2.processor import SamplingConfig
    from gliner2.training.trainer import apply_schema_dropout

    cfg = SamplingConfig()
    changed = apply_schema_dropout(cfg, True)
    assert changed == {}, "setting True must change nothing"
    assert cfg.remove_events_prob == 0.2
