"""Unit tests for Phase 1 event-extraction improvements:
1. Decoupled HEAD_CATEGORIES['event'], conditioned event_argument sweep, and sweep_min_field_pair_logit.
2. Menu-matched calibration (gold_menu vs model_schema) in tools/train/train.py.
3. MentionLink inference clustering skip when unused vs preserved when active/requested.
4. record_empty_role_weight (1.0 identity vs 0.25 scaling on n_pos == 0 event rows; json_structures invariance).
5. Warm-start span-width cap (16) + save_pretrained -> from_pretrained round-trip on max_span_width=96.
6. negative_sampling.k_sampling: loguniform, data.coref_clusters: ignore, max_negative_queries_per_batch: 256, and treatment gate.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import torch

from gliner2 import AutoExtractor, ExtractorConfig
from gliner2.configuration import BoundaryHeadSettings, validate_boundary_head
from gliner2.inference.engine import BoundaryExtractor
from gliner2.models.boundary.records import (
    RecordGroupOutput,
    _list_field_bce,
    compute_group_loss,
)
from gliner2.processing.records import FieldCardinality, RecordFieldSpec, RecordSpec
from gliner2.processing.targets import RecordFieldTarget, RecordTarget
from gliner2.training.eval_metrics import (
    HEAD_CATEGORIES,
    apply_boundary_overrides,
    compute_metrics,
    per_head_report,
    pick_per_head_thresholds,
    sweep_min_field_pair_logit,
)
from gliner2.training.trainer import apply_coref_clusters_mode, format_treatment_gate
from tests.fixtures.tiny_boundary_checkpoint import TINY_BOUNDARY_HEAD
from tests.fixtures.tiny_encoder import build_tiny_encoder_config
from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer
from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "train"))
import train as T  # noqa: E402


class _DS:
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


EVENT_TEXT = "Militants attacked the convoy in Syria."
EVENT_GOLD = {
    "entities": {"GPE": ["Syria"]},
    "events": [
        {
            "event_type": "Conflict.Attack",
            "triggers": ["attacked"],
            "arguments": [{"role": "Place", "entity": "Syria"}],
        }
    ],
}


class _TwoStageEventModel:
    """Simulates Stage A trigger gate (per_head['event']) and Stage B role gate (per_head['event_argument'])."""

    def __init__(self, menu_mode="model_schema"):
        self.menu_mode = menu_mode
        self.config = type("Cfg", (), {"boundary_head": {"record_field_min_pair_logit": -10.0}})()
        self.boundary_settings = BoundaryHeadSettings(record_field_min_pair_logit=-10.0)
        self.calls = []

    def modules(self):
        return []

    def batch_extract(self, texts, schemas, batch_size=8, threshold=0.5, per_head_thresholds=None):
        ph = dict(per_head_thresholds or {})
        ev_t = ph.get("event", threshold)
        arg_t = ph.get("event_argument", ev_t)
        ent_t = ph.get("entity", threshold)
        min_logit = self.boundary_settings.record_field_min_pair_logit
        self.calls.append((threshold, ph, min_logit))

        if self.menu_mode == "model_schema":
            ent_pred = ["Syria"] if ent_t >= 0.9 else ["Syria", "convoy", "Militants"]
            if ev_t >= 0.9:
                triggers = ["attacked"]
            elif ev_t >= 0.7:
                triggers = ["attacked", "convoy"]
            else:
                triggers = ["attacked", "convoy", "Militants", "in"]
            if arg_t <= 0.3 and min_logit == -4.0:
                args = [{"role": "Place", "entity": "Syria"}]
            elif arg_t <= 0.3:
                args = [{"role": "Place", "entity": "Syria"}, {"role": "Place", "entity": "convoy"}]
            else:
                args = []
        else:
            ent_pred = ["Syria"] if ent_t <= 0.5 else []
            triggers = ["attacked"] if ev_t <= 0.3 else []
            args = [{"role": "Place", "entity": "Syria"}] if (triggers and arg_t <= 0.3) else []

        ev_list = [{"triggers": [t], "arguments": list(args) if t == "attacked" else []} for t in triggers]
        return [{"entities": {"GPE": ent_pred}, "event_extraction": {"Conflict.Attack": ev_list}} for _ in texts]


class TestDecoupledCalibration:
    """Verify HEAD_CATEGORIES['event'] decoupling, conditioned event_argument sweep, and min_pair_logit sweep."""

    def test_head_categories_event_excludes_event_argument(self):
        assert HEAD_CATEGORIES["event"] == ("event_type", "event_trigger")
        assert "event_argument" not in HEAD_CATEGORIES["event"]

    def test_decoupled_calibration_picks_high_event_threshold_then_sweeps_arguments(self):
        model = _TwoStageEventModel(menu_mode="model_schema")
        ds = _DS([(EVENT_TEXT, EVENT_GOLD)])
        cal = T._calibrate_threshold(
            model,
            ds,
            thresholds=[0.3, 0.7, 0.9],
            eval_bs=2,
            eval_stopwords=frozenset(),
            chunk_size=None,
            chunk_overlap=0,
            global_decode=False,
            calibrate_min_field_pair_logit=[-10.0, -4.0, -2.0],
        )
        assert cal["per_head_thresholds"]["entity"] == 0.9
        assert cal["per_head_thresholds"]["event"] == 0.9
        assert cal["per_head_thresholds"]["event_argument"] == 0.3
        assert cal["chosen_min_field_pair_logit"] == -4.0
        assert model.boundary_settings.record_field_min_pair_logit == -10.0

        rep = cal["per_head_report"]
        assert "event" in rep and "event_argument" in rep
        assert rep["event"]["threshold"] == 0.9
        assert rep["event_argument"]["threshold"] == 0.3

    def test_sweep_min_field_pair_logit_reuses_baseline_and_keeps_default_on_tie(self):
        model = _TwoStageEventModel(menu_mode="gold")
        ds = _DS([(EVENT_TEXT, EVENT_GOLD)])
        ph = {"entity": 0.3, "event": 0.3, "event_argument": 0.3}
        base = compute_metrics(model, ds, threshold=0.3, per_head_thresholds=ph, report=False)
        model.calls.clear()
        chosen_logit, by_logit = sweep_min_field_pair_logit(
            model,
            ds,
            candidates=[-10.0, -4.0],
            threshold=0.3,
            per_head=ph,
            baseline_metrics=base,
        )
        assert chosen_logit == -10.0
        assert len(model.calls) == 1
        assert model.calls[0][2] == -4.0
        assert set(by_logit.keys()) == {-10.0, -4.0}
        assert model.boundary_settings.record_field_min_pair_logit == -10.0


class TestMenuMatchedCalibration:
    """Verify gold_menu and model_schema calibration blocks stay separate and ship cleanly."""

    def test_read_menu_calibration_handles_menu_blocks_and_legacy_flat_payload(self, tmp_path):
        sweep_payload = {
            "calibration_menu": "model_schema",
            "chosen_threshold": 0.9,
            "per_head_thresholds": {"entity": 0.9, "event": 0.9, "event_argument": 0.3},
            "chosen_min_field_pair_logit": -4.0,
            "gold_menu_calibration": {
                "menu": "gold",
                "chosen_threshold": 0.3,
                "per_head_thresholds": {"entity": 0.3, "event": 0.3, "event_argument": 0.3},
                "chosen_min_field_pair_logit": -10.0,
            },
            "model_schema_calibration": {
                "menu": "model_schema",
                "chosen_threshold": 0.9,
                "per_head_thresholds": {"entity": 0.9, "event": 0.9, "event_argument": 0.3},
                "chosen_min_field_pair_logit": -4.0,
            },
        }
        (tmp_path / "threshold_sweep.json").write_text(json.dumps(sweep_payload), encoding="utf-8")

        gold_cal = T._read_menu_calibration(tmp_path, "gold")
        ms_cal = T._read_menu_calibration(tmp_path, "model_schema")
        assert gold_cal["chosen_threshold"] == 0.3
        assert gold_cal["per_head_thresholds"] == {"entity": 0.3, "event": 0.3, "event_argument": 0.3}
        assert gold_cal["chosen_min_field_pair_logit"] == -10.0
        assert ms_cal["chosen_threshold"] == 0.9
        assert ms_cal["per_head_thresholds"] == {"entity": 0.9, "event": 0.9, "event_argument": 0.3}
        assert ms_cal["chosen_min_field_pair_logit"] == -4.0

        # Legacy flat threshold_sweep.json fallback
        legacy_dir = tmp_path / "legacy"
        legacy_dir.mkdir()
        (legacy_dir / "threshold_sweep.json").write_text(
            json.dumps({"chosen_threshold": 0.7, "per_head_thresholds": {"event": 0.7}}),
            encoding="utf-8",
        )
        legacy_cal = T._read_menu_calibration(legacy_dir, "gold")
        assert legacy_cal["chosen_threshold"] == 0.7
        assert legacy_cal["per_head_thresholds"] == {"event": 0.7}
        assert legacy_cal["chosen_min_field_pair_logit"] is None
        assert T._read_menu_calibration(legacy_dir, "model_schema") is None

    def test_ship_thresholds_persists_chosen_min_field_pair_logit(self, tmp_path):
        (tmp_path / "config.json").write_text(
            json.dumps({"boundary_head": {"record_field_min_pair_logit": -10.0}, "inference_defaults": {}}),
            encoding="utf-8",
        )
        T._ship_thresholds(
            tmp_path,
            0.9,
            {"entity": 0.9, "event": 0.9, "event_argument": 0.3},
            calibration_menu="model_schema",
            chosen_min_field_pair_logit=-4.0,
        )
        saved = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
        assert saved["boundary_head"]["record_field_min_pair_logit"] == -4.0
        assert saved["inference_defaults"]["threshold"] == 0.9
        assert saved["inference_defaults"]["per_head_thresholds"] == {
            "entity": 0.9,
            "event": 0.9,
            "event_argument": 0.3,
        }


class TestMentionLinkInferenceSkip:
    """Verify MentionLink clustering skips when unused and runs when coref is active or requested."""

    def test_mention_link_skips_when_unused_and_runs_when_requested_or_active(self, monkeypatch):
        model = _build_tiny_records_model()
        model.enable_mention_link()
        with torch.no_grad():
            model.mention_link.w.weight.zero_()
            model.mention_link.w.bias.fill_(5.0)

        apply_boundary_overrides(
            model,
            {
                "entity_coref_threshold": 0.1,
                "record_argument_coref_copy": "none",
                "record_argument_coref_boost": 0.0,
                "record_merge_coreferent": "off",
            },
        )

        calls = {"n": 0}
        orig_forward = model.mention_link.forward

        def spy_forward(*args, **kwargs):
            calls["n"] += 1
            return orig_forward(*args, **kwargs)

        model.mention_link.forward = spy_forward

        text = "Alice met Bob. She left."
        schema = {"entities": ["Person"], "events": {"Leave": ["Person"]}}

        # 1. Unused coref (wikievents-eb23a / casie-eb23a regime): 0 MentionLink calls
        monkeypatch.delenv("COREF_READOUT", raising=False)
        res_skip = model.batch_extract([text], [schema], threshold=0.0, include_spans=True)[0]
        assert calls["n"] == 0
        assert "coref_clusters" not in res_skip

        # 2. Explicit include_coref=True on batch_extract & batch_extract_long
        res_opt = model.batch_extract(
            [text], [schema], threshold=0.0, include_spans=True, include_coref=True
        )[0]
        assert calls["n"] == 1
        assert "coref_clusters" in res_opt

        calls["n"] = 0
        res_long = model.batch_extract_long(
            [text], [schema], threshold=0.0, chunk_size=64, chunk_overlap=0, include_coref=True
        )[0]
        assert calls["n"] >= 1
        assert "coref_clusters" in res_long

        # 3. COREF_READOUT=1 environment variable (calibrate_coref_threshold.py)
        calls["n"] = 0
        monkeypatch.setenv("COREF_READOUT", "1")
        res_env = model.batch_extract([text], [schema], threshold=0.0, include_spans=True)[0]
        assert calls["n"] == 1
        assert "coref_clusters" in res_env
        monkeypatch.delenv("COREF_READOUT", raising=False)

        # 4. Active Lever 2B boost > 0 or copy != 'none' (eb23a default regime)
        calls["n"] = 0
        apply_boundary_overrides(model, {"record_argument_coref_boost": 0.25})
        res_boost = model.batch_extract([text], [schema], threshold=0.0, include_spans=True)[0]
        assert calls["n"] == 1
        assert "coref_clusters" in res_boost


class TestRecordEmptyRoleWeight:
    """Verify record_empty_role_weight=1.0 identity, 0.25 scaling on n_pos==0 event rows, and json_structures invariance."""

    @staticmethod
    def _make_group_and_targets(
        task_type: str,
        raw_assign_anchor: torch.Tensor,
        raw_assign_0: torch.Tensor,
        raw_assign_1: torch.Tensor,
    ):
        fa = RecordFieldSpec(
            query_id=0,
            name="trigger",
            role_index=0,
            cardinality=FieldCardinality.REQUIRED_ONE,
            is_anchor=True,
        )
        f0 = RecordFieldSpec(
            query_id=1,
            name="Attacker",
            role_index=1,
            cardinality=FieldCardinality.ZERO_OR_MORE,
        )
        f1 = RecordFieldSpec(
            query_id=2,
            name="Place",
            role_index=2,
            cardinality=FieldCardinality.ZERO_OR_MORE,
        )
        spec = RecordSpec(
            task_index=0,
            task_name="Attack",
            task_type=task_type,
            mode="natural",
            fields=(fa, f0, f1),
            anchor_query_id=0,
            occurrence_policy="all",
        )
        spans_anchor = torch.tensor([[0, 1], [5, 6]], dtype=torch.long)
        spans_0 = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        spans_1 = torch.tensor([[2, 3], [4, 5]], dtype=torch.long)
        cm = torch.ones((2,), dtype=torch.bool)
        cl = torch.zeros((2,), dtype=torch.float32)
        group = RecordGroupOutput(
            spec=spec,
            object_logits=torch.tensor([3.0, -3.0]),
            assign_logits=[raw_assign_anchor, raw_assign_0, raw_assign_1],
            field_query_ids=[0, 1, 2],
            field_specs=[fa, f0, f1],
            field_spans=[spans_anchor, spans_0, spans_1],
            field_cand_mask=[cm, cm, cm],
            field_cand_logits=[cl, cl, cl],
            instance_seed=[(0, 0), (0, 1)],
            instance_spans=[(0, 1), (5, 6)],
        )
        # Gold trigger=(0,1), Attacker=[(1,2)] (n_pos=1), Place=[] (n_pos=0)
        rec = RecordTarget(
            instance_id="inst-0",
            task_index=0,
            fields=(
                RecordFieldTarget(query_id=0, values=(((0, 1),),)),
                RecordFieldTarget(query_id=1, values=(((1, 2),),)),
                RecordFieldTarget(query_id=2, values=()),
            ),
            anchor_query_id=0,
        )
        return group, [rec]

    def test_validation_rules(self):
        assert validate_boundary_head({})["record_empty_role_weight"] == 1.0
        assert validate_boundary_head({"record_empty_role_weight": 0.25})["record_empty_role_weight"] == 0.25
        assert validate_boundary_head({"record_empty_role_weight": 0.0})["record_empty_role_weight"] == 0.0
        with pytest.raises(ValueError, match="record_empty_role_weight"):
            validate_boundary_head({"record_empty_role_weight": -0.1})
        with pytest.raises(ValueError, match="record_empty_role_weight"):
            validate_boundary_head({"record_empty_role_weight": True})

    def test_events_identity_at_1_and_exact_scaling_at_025(self):
        torch.manual_seed(42)
        base_a = torch.randn(2, 3)
        base0 = torch.randn(2, 3)
        base1 = torch.randn(2, 3)

        # Default (no kwarg) vs explicit 1.0 -> exact 0.0 diff
        aa_def = base_a.clone().requires_grad_(True)
        a0_def = base0.clone().requires_grad_(True)
        a1_def = base1.clone().requires_grad_(True)
        g_def, tgt = self._make_group_and_targets("events", aa_def, a0_def, a1_def)
        out_def = compute_group_loss(g_def, tgt)
        out_def["field_loss"].backward()

        aa_one = base_a.clone().requires_grad_(True)
        a0_one = base0.clone().requires_grad_(True)
        a1_one = base1.clone().requires_grad_(True)
        g_one, _ = self._make_group_and_targets("events", aa_one, a0_one, a1_one)
        out_one = compute_group_loss(g_one, tgt, empty_role_weight=1.0)
        out_one["field_loss"].backward()

        assert float((out_def["field_loss"] - out_one["field_loss"]).detach().abs()) == 0.0
        assert float((a0_def.grad - a0_one.grad).abs().max()) == 0.0
        assert float((a1_def.grad - a1_one.grad).abs().max()) == 0.0

        # w=0.25 -> pos role (f0) grad unchanged (0.0 diff), empty role (f1) grad scaled by exact 0.25x
        aa_q = base_a.clone().requires_grad_(True)
        a0_q = base0.clone().requires_grad_(True)
        a1_q = base1.clone().requires_grad_(True)
        g_q, _ = self._make_group_and_targets("events", aa_q, a0_q, a1_q)
        out_q = compute_group_loss(g_q, tgt, empty_role_weight=0.25)
        out_q["field_loss"].backward()

        empty_bce = float(_list_field_bce(base1[0], []).detach())
        expected_delta = 0.75 * (empty_bce / 3.0)
        assert float((out_one["field_loss"] - out_q["field_loss"]).detach()) == pytest.approx(expected_delta, rel=1e-6)
        assert float((a0_one.grad - a0_q.grad).abs().max()) == 0.0
        assert torch.allclose(a1_q.grad, 0.25 * a1_one.grad, atol=1e-7)

    def test_json_structures_invariant_under_empty_role_weight(self):
        torch.manual_seed(99)
        base_a = torch.randn(2, 3)
        base0 = torch.randn(2, 3)
        base1 = torch.randn(2, 3)

        aa_one = base_a.clone().requires_grad_(True)
        a0_one = base0.clone().requires_grad_(True)
        a1_one = base1.clone().requires_grad_(True)
        g_one, tgt = self._make_group_and_targets("json_structures", aa_one, a0_one, a1_one)
        out_one = compute_group_loss(g_one, tgt, empty_role_weight=1.0)
        out_one["field_loss"].backward()

        aa_q = base_a.clone().requires_grad_(True)
        a0_q = base0.clone().requires_grad_(True)
        a1_q = base1.clone().requires_grad_(True)
        g_q, _ = self._make_group_and_targets("json_structures", aa_q, a0_q, a1_q)
        out_q = compute_group_loss(g_q, tgt, empty_role_weight=0.25)
        out_q["field_loss"].backward()

        assert float((out_one["field_loss"] - out_q["field_loss"]).detach().abs()) == 0.0
        assert float((a0_one.grad - a0_q.grad).abs().max()) == 0.0
        assert float((a1_one.grad - a1_q.grad).abs().max()) == 0.0


class TestSpanWidthWarmStartAndRoundTrip:
    """Verify warm-start span-width override (96 -> 16) and save_pretrained -> from_pretrained round-trip."""

    def test_warm_start_width16_caps_candidates_and_roundtrips_cleanly(self, tmp_path):
        tokenizer = build_tiny_tokenizer()
        encoder_config = build_tiny_encoder_config(vocab_size=len(tokenizer))
        bh = dict(TINY_BOUNDARY_HEAD)
        bh["max_span_width"] = 96
        config = ExtractorConfig(
            model_name="tiny-bert-fixture",
            architecture="boundary",
            boundary_head=bh,
            token_pooling="first",
        )
        torch.manual_seed(11)
        model = BoundaryExtractor(config, encoder_config=encoder_config, tokenizer=tokenizer).eval()

        B, L, Q, H = 1, 40, 2, model.hidden_size
        torch.manual_seed(12)
        t_states = torch.randn(B, L, H)
        t_mask = torch.ones(B, L, dtype=torch.bool)
        q_states = torch.randn(B, Q, H)
        q_mask = torch.ones(B, Q, dtype=torch.bool)

        with torch.no_grad():
            out_96 = model.boundary_head(t_states, t_mask, q_states, q_mask)
        widths_96 = (out_96.candidates.indices[..., 1] - out_96.candidates.indices[..., 0])[
            out_96.candidates.valid_mask
        ]
        assert int((widths_96 > 16).sum()) > 0

        # Warm-start override to proposal_max_span_width=16 while keeping max_span_width=96
        T._apply_boundary_head_overrides(model, {"proposal_max_span_width": 16})
        assert model.boundary_settings.max_span_width == 96
        assert model.boundary_settings.proposal_max_span_width == 16
        assert model.boundary_head.boundary_proposer.settings.max_span_width == 16

        with torch.no_grad():
            out_16 = model.boundary_head(t_states, t_mask, q_states, q_mask)
        widths_16 = (out_16.candidates.indices[..., 1] - out_16.candidates.indices[..., 0])[
            out_16.candidates.valid_mask
        ]
        assert int(widths_16.max()) <= 16
        assert int((widths_16 > 16).sum()) == 0

        # Save to disk and reload via AutoExtractor.from_pretrained
        ckpt_dir = tmp_path / "ckpt_width16"
        model.save_pretrained(str(ckpt_dir))
        saved_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        assert saved_cfg["boundary_head"]["max_span_width"] == 96
        assert saved_cfg["boundary_head"]["proposal_max_span_width"] == 16

        reloaded = AutoExtractor.from_pretrained(str(ckpt_dir), map_location="cpu").eval()
        assert reloaded.boundary_head.boundary_proposer.settings.max_span_width == 16
        with torch.no_grad():
            out_reloaded = reloaded.boundary_head(t_states, t_mask, q_states, q_mask)
        widths_reloaded = (
            out_reloaded.candidates.indices[..., 1] - out_reloaded.candidates.indices[..., 0]
        )[out_reloaded.candidates.valid_mask]
        assert int((widths_reloaded > 16).sum()) == 0
        assert float((out_16.candidates.pair_logits - out_reloaded.candidates.pair_logits).abs().max()) == 0.0


class TestYamlTrainingConfigAndTreatmentGate:
    """Verify k_sampling, coref_clusters, max_negative_queries_per_batch wiring and treatment gate log."""

    def test_build_training_config_wires_k_sampling_and_coref_clusters(self):
        cfg = {
            "data": {"coref_clusters": "ignore"},
            "negative_sampling": {"k_sampling": "loguniform"},
            "model": {
                "boundary_head": {
                    "max_negative_queries_per_batch": 256,
                    "record_empty_role_weight": 0.25,
                    "proposal_max_span_width": 16,
                    "entity_coref_link_weight": 0.0,
                    "entity_coref_threshold": None,
                }
            },
            "training": {"num_epochs": 5, "batch_size": 2},
        }
        tcfg = T._build_training_config(cfg)
        assert tcfg.negative_k_sampling == "loguniform"
        assert tcfg.coref_clusters == "ignore"

        model = _build_tiny_records_model()
        T._apply_boundary_head_overrides(model, cfg["model"]["boundary_head"])
        apply_coref_clusters_mode(model, tcfg)
        gate = format_treatment_gate(model, tcfg)
        assert "max_negative_queries_per_batch=256" in gate
        assert "k_sampling=loguniform" in gate
        assert "record_empty_role_weight=0.25" in gate
        assert "proposer_max_span_width=16" in gate
        assert "coref_clusters=ignore" in gate
        assert "entity_coref_link_weight=0.0" in gate
        assert "entity_coref_threshold=None" in gate
        assert "record_field_min_pair_logit=-10.0" in gate
        assert "decoder=-10.0" in gate

    def test_build_training_config_rejects_conflicting_blocks(self):
        with pytest.raises(ValueError, match="Conflicting coref_clusters"):
            T._build_training_config(
                {"data": {"coref_clusters": "ignore"}, "training": {"coref_clusters": "require"}}
            )
        with pytest.raises(ValueError, match="Conflicting k_sampling"):
            T._build_training_config(
                {"negative_sampling": {"k_sampling": "loguniform"}, "training": {"k_sampling": "fixed"}}
            )

    def test_pair_query_mask_in_global_default_identity_and_cap_sensitivity(self):
        from gliner2.processing.targets import PaddedTargetBatch

        model = _build_tiny_records_model()
        T._apply_boundary_head_overrides(
            model,
            {
                "loss_reduction": "global",
                "negative_query_ratio": 1.0,
                "max_negative_queries_per_batch": 1,
                "pair_query_mask_in_global": False,
            },
        )
        head = model.boundary_head
        head.train()
        torch.manual_seed(7)
        t_states = torch.randn(1, 10, 32)
        t_mask = torch.ones(1, 10, dtype=torch.bool)
        q_states = torch.randn(1, 6, 32)
        q_mask = torch.ones(1, 6, dtype=torch.bool)

        # 2 positive queries, 4 absent queries -> n_keep=1 vs n_keep=4
        start_tgt = torch.zeros(1, 6, 10)
        end_tgt = torch.zeros(1, 6, 10)
        inside_tgt = torch.zeros(1, 6, 10)
        mention_pairs = torch.zeros(1, 6, 1, 2, dtype=torch.long)
        mention_mask = torch.zeros(1, 6, 1, dtype=torch.bool)
        for q_idx in (0, 1):
            start_tgt[0, q_idx, 1] = 1.0
            end_tgt[0, q_idx, 2] = 1.0
            inside_tgt[0, q_idx, 1:3] = 1.0
            mention_pairs[0, q_idx, 0] = torch.tensor([1, 3])
            mention_mask[0, q_idx, 0] = True
        targets = PaddedTargetBatch(
            start_targets=start_tgt,
            end_targets=end_tgt,
            inside_targets=inside_tgt,
            mention_pairs=mention_pairs,
            mention_mask=mention_mask,
        )

        torch.manual_seed(99)
        out_default_cap1 = head(t_states, t_mask, q_states, q_mask, targets=targets, gold_injection_prob=1.0)
        T._apply_boundary_head_overrides(model, {"max_negative_queries_per_batch": 4, "pair_query_mask_in_global": False})
        torch.manual_seed(99)
        out_default_cap4 = head(t_states, t_mask, q_states, q_mask, targets=targets, gold_injection_prob=1.0)
        assert float((out_default_cap1.losses["pair_loss"] - out_default_cap4.losses["pair_loss"]).abs()) == 0.0

        T._apply_boundary_head_overrides(model, {"max_negative_queries_per_batch": 1, "pair_query_mask_in_global": True})
        torch.manual_seed(99)
        out_active_cap1 = head(t_states, t_mask, q_states, q_mask, targets=targets, gold_injection_prob=1.0)
        T._apply_boundary_head_overrides(model, {"max_negative_queries_per_batch": 4, "pair_query_mask_in_global": True})
        torch.manual_seed(99)
        out_active_cap4 = head(t_states, t_mask, q_states, q_mask, targets=targets, gold_injection_prob=1.0)
        assert float(out_active_cap1.losses["pair_loss"]) != float(out_active_cap4.losses["pair_loss"])

