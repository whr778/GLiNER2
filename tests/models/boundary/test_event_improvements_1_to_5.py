"""Tests for event improvements #1-#5 (trace-verified contracts and failure gates)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from gliner2.configuration import BoundaryHeadSettings, validate_boundary_head
from gliner2.inference.label_map import apply_label_map
from gliner2.inference.schema import Schema
from gliner2.models.boundary.records import RecordGroupOutput, decode_group
from gliner2.processing.records import (
    FieldCardinality,
    RecordFieldSpec,
    RecordSpec,
    normalize_record_metadata,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "train"))
import train as T  # noqa: E402


def _make_event_group(
    role_names: list[str],
    role_spans: list[list[tuple[int, int]]],
    role_logits: list[list[float]],
    *,
    within_instance_role_exclusive: bool | None = None,
    shared_role_pairs: tuple[tuple[str, str], ...] = (),
    max_fillers_by_role: dict[str, int] | None = None,
) -> RecordGroupOutput:
    max_fillers_by_role = max_fillers_by_role or {}
    fields = [
        RecordFieldSpec(
            query_id=0,
            name="trigger",
            role_index=0,
            cardinality=FieldCardinality.REQUIRED_ONE,
            is_anchor=True,
        )
    ]
    for idx, rname in enumerate(role_names, start=1):
        fields.append(
            RecordFieldSpec(
                query_id=idx,
                name=rname,
                role_index=idx,
                cardinality=FieldCardinality.ZERO_OR_MORE,
                is_anchor=False,
                max_fillers=max_fillers_by_role.get(rname),
            )
        )
    spec = RecordSpec(
        task_index=0,
        task_name="Conflict.Attack",
        task_type="events",
        mode="natural",
        fields=tuple(fields),
        anchor_query_id=0,
        within_instance_role_exclusive=within_instance_role_exclusive,
        shared_role_pairs=shared_role_pairs,
    )
    field_spans = [torch.tensor([[2, 3]], dtype=torch.long)]
    field_cand_mask = [torch.tensor([True])]
    field_cand_logits = [torch.tensor([4.0])]
    assign_logits = [torch.tensor([[0.0, 4.0]])]

    for spans, logits in zip(role_spans, role_logits):
        field_spans.append(torch.tensor(spans, dtype=torch.long))
        field_cand_mask.append(torch.ones(len(spans), dtype=torch.bool))
        field_cand_logits.append(torch.full((len(spans),), 3.0))
        assign_logits.append(torch.tensor([[0.0] + list(logits)], dtype=torch.float32))

    return RecordGroupOutput(
        spec=spec,
        object_logits=torch.tensor([3.0]),
        assign_logits=assign_logits,
        field_query_ids=[f.query_id for f in fields],
        field_specs=fields,
        field_spans=field_spans,
        field_cand_mask=field_cand_mask,
        field_cand_logits=field_cand_logits,
        instance_seed=[(0, 0)],
        instance_spans=[(2, 3)],
    )


# =============================================================================
# Item #4: Within-instance cross-role competition + role_max_fillers
# =============================================================================


def test_item4_within_instance_role_exclusive_default_false_and_eval_key():
    s = BoundaryHeadSettings(**validate_boundary_head({}))
    assert s.record_within_instance_role_exclusive is False
    assert "record_within_instance_role_exclusive" in T._EVAL_TIME_BOUNDARY_KEYS
    assert "record_within_instance_role_exclusive" not in T._STRUCTURAL_BOUNDARY_KEYS


def test_item4_decode_group_resolves_cross_role_collision_to_strongest_role():
    group = _make_event_group(
        ["Attacker", "Target", "Place"],
        role_spans=[[(5, 7)], [(5, 7), (9, 10)], [(5, 7)]],
        role_logits=[[1.2], [2.4, 1.5], [0.8]],
    )
    # Default False: same span (5, 7) is emitted on all three roles
    dec_off = decode_group(group, anchor_threshold=0.5, field_threshold=0.5)
    assert len(dec_off) == 1
    assert dec_off[0].fields[1] == [(5, 7)]
    assert dec_off[0].fields[2] == [(5, 7), (9, 10)]
    assert dec_off[0].fields[3] == [(5, 7)]

    # Exclusive True: Target (logit 2.4 > 1.2 > 0.8) wins (5, 7); Attacker and Place drop it
    dec_on = decode_group(
        group,
        anchor_threshold=0.5,
        field_threshold=0.5,
        within_instance_role_exclusive=True,
    )
    assert len(dec_on) == 1
    assert 1 not in dec_on[0].fields
    assert dec_on[0].fields[2] == [(5, 7), (9, 10)]
    assert 3 not in dec_on[0].fields


def test_item4_shared_role_pairs_exempts_rams_style_co_roles_only():
    group = _make_event_group(
        ["Recipient", "Beneficiary", "Giver"],
        role_spans=[[(4, 6)], [(4, 6)], [(4, 6)]],
        role_logits=[[2.5], [1.8], [1.1]],
        within_instance_role_exclusive=True,
        shared_role_pairs=(("Beneficiary", "Recipient"),),
    )
    dec = decode_group(group, anchor_threshold=0.5, field_threshold=0.5)
    assert dec[0].fields[1] == [(4, 6)]  # Recipient kept
    assert dec[0].fields[2] == [(4, 6)]  # Beneficiary kept via shared_role_pairs
    assert 3 not in dec[0].fields        # Giver still rejected


def test_item4_max_fillers_runs_before_cross_role_competition():
    # Attacker has two candidates: (1, 2) @ 3.0 and (5, 7) @ 2.0, with max_fillers=1.
    # Target has (5, 7) @ 1.5. Because Attacker caps to (1, 2) first, (5, 7) must remain
    # available to Target instead of being killed by a filler Attacker itself dropped.
    group = _make_event_group(
        ["Attacker", "Target"],
        role_spans=[[(1, 2), (5, 7)], [(5, 7)]],
        role_logits=[[3.0, 2.0], [1.5]],
        within_instance_role_exclusive=True,
        max_fillers_by_role={"Attacker": 1},
    )
    dec = decode_group(group, anchor_threshold=0.5, field_threshold=0.5)
    assert dec[0].fields[1] == [(1, 2)]
    assert dec[0].fields[2] == [(5, 7)]


def test_item4_schema_events_and_label_map_preserve_role_constraints():
    # Plain event schema remains byte-identical (no record_metadata injected)
    plain = Schema().events({"Attack": ["Attacker", "Target"]}).build()
    assert "record_metadata" not in plain

    rich = Schema().events({
        "transaction.transfer": {
            "roles": ["giver", "recipient", "beneficiary"],
            "within_instance_role_exclusive": True,
            "shared_role_pairs": [["recipient", "beneficiary"]],
            "role_max_fillers": {"giver": 1},
        }
    })
    built = rich.build()
    rmeta = normalize_record_metadata(built["record_metadata"])
    assert rmeta["transaction.transfer"]["within_instance_role_exclusive"] is True
    assert rmeta["transaction.transfer"]["shared_role_pairs"] == [["beneficiary", "recipient"]]
    assert rmeta["transaction.transfer"]["fields"]["giver"]["max_fillers"] == 1

    mapped, _ = apply_label_map(
        built,
        label_map={},
        label_style={"name": "title_snake", "acronyms": []},
    )
    ev_meta = mapped["record_metadata"]["Transaction.Transfer"]
    assert ev_meta["fields"]["Giver"]["max_fillers"] == 1
    assert ev_meta["shared_role_pairs"] == [["Beneficiary", "Recipient"]]

    with pytest.raises(ValueError):
        Schema().events({"Attack": {"roles": ["Attacker"], "role_max_fillers": {"Attacker": 0}}})


# =============================================================================
# Item #3: Event & role descriptions wired end-to-end + symmetric dropout
# =============================================================================


class _CharTokenizerStub:
    """Minimal deterministic tokenizer stub for SchemaTransformer tests without network access."""

    pad_token_id = 0
    unk_token_id = 1

    def __init__(self):
        from gliner2.processor import SchemaTransformer

        self._vocab = {"<pad>": 0, "<unk>": 1}
        for tok in SchemaTransformer.SPECIAL_TOKENS:
            self._vocab[tok] = len(self._vocab)

    def add_special_tokens(self, spec):
        for tok in spec.get("additional_special_tokens", []):
            if tok not in self._vocab:
                self._vocab[tok] = len(self._vocab)
        return 0

    def tokenize(self, word: str):
        if word in self._vocab:
            return [word]
        return [word]

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._vocab.setdefault(tokens, len(self._vocab))
        return [self._vocab.setdefault(t, len(self._vocab)) for t in tokens]


def test_item3_schema_build_and_label_map_emit_event_and_role_descriptions():
    # Plain schema must remain byte-identical (no empty description keys)
    plain = Schema().events({"Conflict.Attack": ["Attacker", "Target"]}).build()
    assert "event_descriptions" not in plain
    assert "event_role_descriptions" not in plain

    rich = Schema().events({
        "conflict.attack": {
            "roles": ["attacker", "target", "place"],
            "description": "A physical or cyber attack event.",
            "role_descriptions": {
                "attacker": "Agent initiating the attack.",
                "target": "Entity harmed or targeted.",
            },
        }
    }).build()
    assert rich["event_descriptions"] == {
        "conflict.attack": "A physical or cyber attack event."
    }
    assert rich["event_role_descriptions"] == {
        "conflict.attack": {
            "attacker": "Agent initiating the attack.",
            "target": "Entity harmed or targeted.",
        }
    }

    mapped, _ = apply_label_map(
        rich,
        label_map={},
        label_style={"name": "title_snake", "acronyms": []},
    )
    assert mapped["event_descriptions"] == {
        "Conflict.Attack": "A physical or cyber attack event."
    }
    assert mapped["event_role_descriptions"] == {
        "Conflict.Attack": {
            "Attacker": "Agent initiating the attack.",
            "Target": "Entity harmed or targeted.",
        }
    }


def test_item3_processor_formats_descriptions_symmetrically_and_guards_leakage():
    import random
    from gliner2.processor import SamplingConfig, SchemaTransformer
    from gliner2.training.trainer import apply_schema_dropout

    scfg = SamplingConfig(remove_events_prob=0.0)
    changed = apply_schema_dropout(scfg, {"remove_event_descriptions_prob": 0.5})
    assert changed == {"remove_event_descriptions_prob": 0.5}

    proc = SchemaTransformer(tokenizer=_CharTokenizerStub(), sampling_config=scfg)

    # 1. Inference path preserves exact task_name while embedding [DESCRIPTION]
    inf_schema = Schema().events({
        "Cyber.Databreach": {
            "roles": ["Attacker", "Victim"],
            "description": "Unauthorized exposure of sensitive records.",
            "role_descriptions": {"Attacker": "Perpetrator of the breach."},
        }
    }).build()
    b_inf = proc.collate_fn_inference(
        [("Hackers breached Acme Corp yesterday.", inf_schema)],
        architecture="boundary",
        event_records=True,
    )
    prompt_str = b_inf.schema_tokens_list[0][0][2]
    assert prompt_str.startswith("Cyber.Databreach [DESCRIPTION] ")
    assert "trigger: Unauthorized exposure of sensitive records." in prompt_str
    assert "Attacker: Perpetrator of the breach." in prompt_str
    assert {s.task_name for s in b_inf.record_specs[0].values()} == {"Cyber.Databreach"}

    # 2. Training path applies remove_event_descriptions_prob symmetrically across gold & absent_events
    random.seed(12345)
    sample_sym = {
        "events": [{"event_type": "Cyber.Databreach", "triggers": ["breached"], "arguments": []}],
        "absent_events": {"Cyber.Phishing": ["Attacker", "Victim"]},
        "event_descriptions": {
            "Cyber.Databreach": "Data breach event.",
            "Cyber.Phishing": "Deceptive phishing attack.",
        },
        "event_role_descriptions": {
            "Cyber.Databreach": {"Attacker": "Breaching actor."},
            "Cyber.Phishing": {"Attacker": "Phishing sender."},
        },
    }
    kept_draws, dropped_draws = 0, 0
    for _ in range(40):
        b_tr = proc.collate_fn_train(
            [("Hackers breached Acme Corp yesterday.", dict(sample_sym))],
            architecture="boundary",
            event_records=True,
        )
        ev_prompts = [
            st[2]
            for st, tt in zip(b_tr.schema_tokens_list[0], b_tr.task_types[0])
            if tt == "events"
        ]
        assert len(ev_prompts) == 2
        has_desc = ["[DESCRIPTION]" in p for p in ev_prompts]
        assert len(set(has_desc)) == 1, f"Asymmetric description leakage: {ev_prompts}"
        if has_desc[0]:
            kept_draws += 1
        else:
            dropped_draws += 1
    assert kept_draws > 5 and dropped_draws > 5

    # 3. Failure gate: gold-only descriptions with un-described absent_events must auto-suppress
    proc.sampling_config.remove_event_descriptions_prob = 0.0
    sample_leaky = {
        "events": [{"event_type": "Cyber.Databreach", "triggers": ["breached"], "arguments": []}],
        "absent_events": {"Cyber.Phishing": ["Attacker", "Victim"]},
        "event_descriptions": {"Cyber.Databreach": "Gold-only description!"},
    }
    b_leak = proc.collate_fn_train(
        [("Hackers breached Acme Corp yesterday.", sample_leaky)],
        architecture="boundary",
        event_records=True,
    )
    leak_prompts = [
        st[2]
        for st, tt in zip(b_leak.schema_tokens_list[0], b_leak.task_types[0])
        if tt == "events"
    ]
    assert len(leak_prompts) == 2
    assert all("[DESCRIPTION]" not in p for p in leak_prompts)


# =============================================================================
# Item #5: Entity-to-role candidate seeding + zero-init RoleEntityCompat
# =============================================================================


def test_item5_entity_seeding_and_role_entity_compat_step0_and_gradients():
    from gliner2.models.boundary.model import resync_derived_settings
    from gliner2.models.boundary.records import RecordHead
    from gliner2.models.outputs import CandidateTensorBatch
    from gliner2.training.trainer import describe_links

    s = BoundaryHeadSettings(**validate_boundary_head({}))
    assert s.record_role_seed_from_entities is False
    assert s.record_role_entity_compat is False
    assert s.record_role_entity_seed_top_k == 256
    for key in (
        "record_role_seed_from_entities",
        "record_role_entity_seed_min_logit",
        "record_role_entity_seed_top_k",
    ):
        assert key in T._EVAL_TIME_BOUNDARY_KEYS
        assert key not in T._STRUCTURAL_BOUNDARY_KEYS

    torch.manual_seed(7)
    hidden, rdim = 16, 8
    # Queries: 0=Person (entity), 1=Location (entity), 2=trigger, 3=Attacker, 4=Place
    q_states = torch.randn(5, hidden, requires_grad=True)
    # Candidate batch [B=1, Q=5, C=2]
    indices = torch.zeros(1, 5, 2, 2, dtype=torch.long)
    valid = torch.zeros(1, 5, 2, dtype=torch.bool)
    pair_logits = torch.full((1, 5, 2), -12.0)

    # Entity 0 proposes doc span (10, 12) @ +3.5 and prefix span (1, 2) @ +4.0 (< doc_offset=4)
    indices[0, 0, 0] = torch.tensor([10, 12])
    valid[0, 0, 0] = True
    pair_logits[0, 0, 0] = 3.5
    indices[0, 0, 1] = torch.tensor([1, 2])
    valid[0, 0, 1] = True
    pair_logits[0, 0, 1] = 4.0

    # Entity 1 proposes doc span (15, 17) @ +2.2
    indices[0, 1, 0] = torch.tensor([15, 17])
    valid[0, 1, 0] = True
    pair_logits[0, 1, 0] = 2.2

    # Trigger (q=2) proposes (8, 9) @ +4.0
    indices[0, 2, 0] = torch.tensor([8, 9])
    valid[0, 2, 0] = True
    pair_logits[0, 2, 0] = 4.0

    # Attacker (q=3) only proposed (20, 21) @ +1.0 -- MISSED (10, 12)!
    indices[0, 3, 0] = torch.tensor([20, 21])
    valid[0, 3, 0] = True
    pair_logits[0, 3, 0] = 1.0

    # Place (q=4) proposed nothing valid!
    cand_states = torch.randn(1, 5, 2, hidden)
    cands = CandidateTensorBatch(
        indices=indices,
        proposal_logits=pair_logits.clone(),
        pair_logits=pair_logits.clone().requires_grad_(True),
        valid_mask=valid,
        query_mask=torch.ones(1, 5, dtype=torch.bool),
        candidate_states=cand_states,
    )

    spec = RecordSpec(
        task_index=1,
        task_name="Conflict.Attack",
        task_type="events",
        mode="natural",
        fields=(
            RecordFieldSpec(0, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
        ),
        anchor_query_id=0,
    )
    # Build real query_id spec matching queries 2, 3, 4
    ev_spec = RecordSpec(
        task_index=1,
        task_name="Conflict.Attack",
        task_type="events",
        mode="natural",
        fields=(
            RecordFieldSpec(2, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(3, "Attacker", 1, FieldCardinality.ZERO_OR_MORE, is_anchor=False),
            RecordFieldSpec(4, "Place", 2, FieldCardinality.ZERO_OR_MORE, is_anchor=False),
        ),
        anchor_query_id=2,
    )
    struct_spec = RecordSpec(
        task_index=2,
        task_name="Invoice",
        task_type="json_structures",
        mode="natural",
        fields=(
            RecordFieldSpec(2, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(3, "Vendor", 1, FieldCardinality.ZERO_OR_MORE, is_anchor=False),
        ),
        anchor_query_id=2,
    )
    _ = spec

    head = RecordHead(hidden, rdim, instance_queries=4)
    g_base = head.forward_group(ev_spec, q_states, cands, 0)
    assert g_base.field_spans[1].tolist() == [[20, 21]]
    assert g_base.field_spans[2].tolist() == []

    # Step-0 bit-identity when enable_role_entity_compat() is attached before training
    head.enable_role_entity_compat()
    g_compat0 = head.forward_group(
        ev_spec, q_states, cands, 0, entity_query_ids=(0, 1), doc_offset=4
    )
    for a, b in zip(g_base.assign_logits, g_compat0.assign_logits):
        assert torch.equal(a, b)

    # Enable entity-to-role seeding: (10, 12) and (15, 17) are seeded into non-anchor event roles,
    # prefix span (1, 2) < doc_offset=4 is excluded, anchor (field 0) is untouched, and
    # json_structures groups are untouched.
    class _DummyModel(torch.nn.Module):
        def __init__(self, dec):
            super().__init__()
            self.record_decoder = dec

    dummy = _DummyModel(head)
    resync_derived_settings(
        dummy,
        BoundaryHeadSettings(
            **validate_boundary_head(
                {
                    "record_role_seed_from_entities": True,
                    "record_role_entity_seed_min_logit": 0.0,
                    "record_role_entity_seed_top_k": 8,
                }
            )
        ),
    )
    proof = describe_links(dummy)
    assert any("entity-to-role seeding" in line for line in proof)
    assert any("role_entity_compat" in line for line in proof)

    g_seeded = head.forward_group(
        ev_spec, q_states, cands, 0, entity_query_ids=(0, 1), doc_offset=4
    )
    assert g_seeded.field_spans[0].tolist() == [[8, 9]]
    assert g_seeded.field_spans[1].tolist() == [[20, 21], [10, 12], [15, 17]]
    assert g_seeded.field_spans[2].tolist() == [[10, 12], [15, 17]]

    g_struct = head.forward_group(
        struct_spec, q_states, cands, 0, entity_query_ids=(0, 1), doc_offset=4
    )
    assert g_struct.field_spans[1].tolist() == [[20, 21]]

    # Step-0 gradient into role_q must be finite and strictly non-zero
    loss = g_seeded.assign_logits[1].sum() + g_seeded.assign_logits[2].sum()
    loss.backward()
    rq_grad = head.role_entity_compat.role_q.weight.grad
    assert rq_grad is not None and torch.isfinite(rq_grad).all()
    assert float(rq_grad.abs().sum().item()) > 0.0


def test_item2_config_gates_and_sentence_segmentation():
    from types import SimpleNamespace
    from gliner2.models.boundary.records import build_word_sentence_ids

    with pytest.raises(ValueError, match="record_link_structural_geom needs record_link_mode: junction"):
        validate_boundary_head({"record_link_mode": "additive", "record_link_structural_geom": True})
    with pytest.raises(ValueError, match="coref_link_sentence_feature needs record_coref_link: true"):
        validate_boundary_head({"record_coref_link": False, "coref_link_sentence_feature": True})
    with pytest.raises(ValueError, match="per_query only"):
        validate_boundary_head(
            {
                "record_coref_link": True,
                "coref_link_sentence_feature": True,
                "candidate_pool": "shared",
            }
        )

    # Prefix tokens + English abbreviation ("Dr.") + period + newline break + CJK "。" + Arabic "؟"
    doc_text = "Dr. Smith arrived.\nHackers hit Corp.\n黑客攻击了系统。هل حدث؟ نعم"
    doc_toks = ["Dr.", "Smith", "arrived.", "Hackers", "hit", "Corp.", "黑客攻击了系统", "。", "هل", "حدث", "؟", "نعم"]
    smap, emap = [], []
    cursor = 0
    for tok in doc_toks:
        idx = doc_text.index(tok, cursor)
        smap.append(idx)
        emap.append(idx + len(tok))
        cursor = idx + len(tok)
    batch = SimpleNamespace(
        text_tokens=[["[P]", "choiceA", *doc_toks]],
        original_texts=[doc_text],
        start_mappings=[smap],
        end_mappings=[emap],
    )
    sids = build_word_sentence_ids(batch, 0, doc_offset=2, device=torch.device("cpu"))
    assert sids is not None
    # Prefix tokens get -1
    assert sids[:2].tolist() == [-1, -1]
    # "Dr." does NOT split sentence 0; "arrived." + "\n" split before "Hackers"
    assert sids[2] == sids[3] == sids[4] == 0
    assert sids[5] == sids[6] == sids[7] > sids[4]
    # CJK "。" and Arabic "؟" advance sentence indices
    assert sids[8] == sids[9]  # "黑客攻击了系统" and "。" share sentence
    assert sids[10] > sids[9]  # "هل" starts new sentence after "。"
    assert sids[13] > sids[12]  # "نعم" starts new sentence after "؟"


def test_item2_structural_geom_and_coref_sentence_step0_rng_and_grads():
    from gliner2.models.boundary.records import RecordHead
    from gliner2.models.boundary.model import CandidateTensorBatch
    from gliner2.processing.records import FieldCardinality, RecordFieldSpec, RecordSpec
    from gliner2.training.trainer import describe_links

    hidden, rdim = 16, 8
    spec = RecordSpec(
        task_index=0,
        task_name="Conflict.Attack",
        task_type="events",
        mode="natural",
        fields=(
            RecordFieldSpec(0, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(1, "Attacker", 1, FieldCardinality.ZERO_OR_MORE, is_anchor=False),
        ),
        anchor_query_id=0,
    )

    # Global RNG parity check: enabling structural_geom & coref_sentence_feature must not shift RNG
    torch.manual_seed(777)
    _ = RecordHead(hidden, rdim, instance_queries=4, link=True, coref=True)
    draw_ctrl = torch.randn(4)

    torch.manual_seed(777)
    head = RecordHead(
        hidden,
        rdim,
        instance_queries=4,
        link=True,
        coref=True,
        link_structural_geom=False,
        coref_sentence_feature=False,
    )
    draw_before_enable = torch.randn(4)
    assert torch.equal(draw_ctrl, draw_before_enable)

    q_states = torch.randn(2, hidden)
    indices = torch.tensor(
        [[[[2, 6], [12, 14], [0, 0]], [[3, 5], [1, 8], [13, 15]]]],
        dtype=torch.long,
    )
    valid = torch.tensor([[[True, True, False], [True, True, True]]])
    pair_logits = torch.tensor([[[2.0, 1.5, -9.0], [1.2, 0.8, 1.1]]])
    cand_states = torch.randn(1, 2, 3, hidden)
    cands = CandidateTensorBatch(
        indices=indices,
        proposal_logits=pair_logits,
        pair_logits=pair_logits,
        valid_mask=valid,
        query_mask=torch.ones((1, 2), dtype=torch.bool),
        candidate_states=cand_states,
    )
    sids = torch.tensor([0] * 10 + [1] * 10, dtype=torch.long)

    g_ctrl = head.forward_group(spec, q_states, cands, 0)

    rng_before = torch.random.get_rng_state()
    head.enable_link_structural_geom()
    head.enable_coref_sentence_feature()
    assert torch.equal(rng_before, torch.random.get_rng_state())

    class _Dummy(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.record_decoder = d

    lines = describe_links(_Dummy(head))
    assert any("structural geometry: 4 features" in ln for ln in lines)
    assert any("sentence feature: mlp width" in ln for ln in lines)

    g_step0 = head.forward_group(spec, q_states, cands, 0, sentence_ids=sids)
    for a, b in zip(g_ctrl.assign_logits, g_step0.assign_logits):
        assert torch.equal(a, b)
    assert torch.equal(g_ctrl.coref_logits, g_step0.coref_logits)

    # Check exact structural features: [3,5) inside [2,6); [2,6) inside [1,8); [13,15) in sent 1 vs sent 0
    sf = head.link._structural_geometry(g_step0.field_spans[0], g_step0.field_spans[1], sids)
    assert float(sf[0, 0, 0]) == 1.0  # cand [3,5) inside trig [2,6)
    assert float(sf[0, 1, 1]) == 1.0  # trig [2,6) inside cand [1,8)
    assert float(sf[0, 2, 3]) > 0.69  # log1p(1) ~= 0.6931 across sentence boundary

    loss = (g_step0.assign_logits[1] * torch.tensor([[1.0, -0.5, 0.25, -0.75], [-0.3, 0.8, -0.4, 0.6]])).sum() + (
        g_step0.coref_logits * torch.tensor([[0.5, -1.0], [-1.0, 0.5]])
    ).sum()
    loss.backward()
    assert float(head.link.struct_geom_q.weight.grad.abs().sum().item()) > 0.0
    assert float(head.coref.sent_dist[-1].weight.grad.abs().sum().item()) > 0.0


def test_item1_config_gates_and_prefix_sum_exactness():
    from gliner2.models.boundary.records import _build_prefix_sum, _interval_mean_from_prefix

    with pytest.raises(ValueError, match="record_span_content_dim must be >= 1"):
        validate_boundary_head({"record_span_content_dim": 0})
    with pytest.raises(ValueError, match="record_link_between_context needs record_link_mode: junction"):
        validate_boundary_head({"record_link_mode": "additive", "record_link_between_context": True})
    with pytest.raises(ValueError, match="per_query only"):
        validate_boundary_head({"record_candidate_span_content": True, "candidate_pool": "shared"})

    torch.manual_seed(99)
    x = torch.randn(32, 12)
    pref = _build_prefix_sum(x)
    starts = torch.tensor([[0, 5, 10, 18], [3, 12, 20, 25]])
    ends = torch.tensor([[4, 5, 8, 32], [9, 13, 20, 30]])
    got = _interval_mean_from_prefix(pref, starts, ends, x.dtype)
    for r in range(2):
        for c in range(4):
            s_i, e_i = int(starts[r, c]), int(ends[r, c])
            expected = x[s_i:e_i].mean(dim=0) if e_i > s_i else torch.zeros(12)
            assert torch.allclose(got[r, c], expected, atol=1e-6)


def test_item1_span_content_and_between_context_step0_and_step1_grads():
    from gliner2.models.boundary.records import RecordHead
    from gliner2.models.boundary.model import CandidateTensorBatch
    from gliner2.processing.records import FieldCardinality, RecordFieldSpec, RecordSpec
    from gliner2.training.trainer import describe_links

    torch.manual_seed(2026)
    hidden, rdim, cdim = 16, 8, 6
    spec = RecordSpec(
        task_index=0,
        task_name="Cyber.Phishing",
        task_type="events",
        mode="natural",
        fields=(
            RecordFieldSpec(0, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(1, "Victim", 1, FieldCardinality.ZERO_OR_MORE, is_anchor=False),
        ),
        anchor_query_id=0,
    )
    q_states = torch.randn(2, hidden)
    token_states = torch.randn(24, hidden, requires_grad=True)
    # Trigger at [10, 12); role candidates BEFORE ([2, 5) -> between [5, 10)),
    # OVERLAPPING ([11, 13) -> between empty), and AFTER ([16, 19) -> between [12, 16))
    indices = torch.tensor(
        [[[[10, 12], [0, 0], [0, 0]], [[2, 5], [11, 13], [16, 19]]]],
        dtype=torch.long,
    )
    valid = torch.tensor([[[True, False, False], [True, True, True]]])
    pair_logits = torch.tensor([[[2.5, -9.0, -9.0], [1.1, 0.4, 1.3]]])
    cand_states = torch.randn(1, 2, 3, hidden)
    cands = CandidateTensorBatch(
        indices=indices,
        proposal_logits=pair_logits,
        pair_logits=pair_logits,
        valid_mask=valid,
        query_mask=torch.ones((1, 2), dtype=torch.bool),
        candidate_states=cand_states,
    )

    head = RecordHead(hidden, rdim, instance_queries=4, link=True)
    g_ctrl = head.forward_group(spec, q_states, cands, 0)

    rng_before = torch.random.get_rng_state()
    head.enable_candidate_span_content(cdim)
    head.enable_link_between_context(cdim)
    assert torch.equal(rng_before, torch.random.get_rng_state())

    # Conflicting width re-enable must fail loudly rather than silently keep stale width
    with pytest.raises(ValueError, match="conflicts with loaded"):
        head.enable_candidate_span_content(cdim + 4)
    with pytest.raises(ValueError, match="conflicts with loaded"):
        head.enable_link_between_context(cdim + 4)

    class _Dummy(torch.nn.Module):
        def __init__(self, d):
            super().__init__()
            self.record_decoder = d

    lines = describe_links(_Dummy(head))
    assert any(f"candidate span content: prefix-sum width {cdim}" in ln for ln in lines)
    assert any(f"between-span context: prefix-sum width {cdim}" in ln for ln in lines)

    g_step0 = head.forward_group(spec, q_states, cands, 0, token_states=token_states)
    for a, b in zip(g_ctrl.assign_logits, g_step0.assign_logits):
        assert torch.equal(a, b)

    weights = torch.tensor([[0.2, 1.1, -0.7, 0.9]])
    opt = torch.optim.SGD(
        list(head.span_content.parameters())
        + [
            head.link.between_in.weight,
            head.link.between_in.bias,
            head.link.between_q.weight,
            head.link.between_q.bias,
        ],
        lr=0.05,
    )
    opt.zero_grad()
    loss0 = (g_step0.assign_logits[1] * weights).sum()
    loss0.backward()
    assert float(head.span_content.proj_out.weight.grad.abs().sum().item()) > 0.0
    # Both directional halves of between_q (after [12,16) and before [5,10)) receive step-0 gradient
    assert float(head.link.between_q.weight.grad[:cdim].abs().sum().item()) > 0.0
    assert float(head.link.between_q.weight.grad[cdim:].abs().sum().item()) > 0.0
    opt.step()

    opt.zero_grad()
    g_step1 = head.forward_group(spec, q_states, cands, 0, token_states=token_states)
    assert not torch.equal(g_ctrl.assign_logits[1], g_step1.assign_logits[1])
    loss1 = (g_step1.assign_logits[1] * weights).sum()
    loss1.backward()
    assert float(head.span_content.proj_in.weight.grad.abs().sum().item()) > 0.0
    assert float(head.link.between_in.weight.grad.abs().sum().item()) > 0.0
    assert token_states.grad is not None and float(token_states.grad.abs().sum().item()) > 0.0


def test_item3_derive_merge_and_model_schema_roundtrip():
    """event_descriptions and event_role_descriptions survive derive_schema -> merge_schemas -> prepare_model_schema -> Schema.from_dict."""
    import json
    from gliner2.configuration import ExtractorConfig
    from gliner2.inference.schema import Schema, derive_schema, merge_schemas
    from gliner2.training.eval_metrics import prepare_model_schema

    rec_a = {
        "output": {
            "events": [{"event_type": "Attack", "arguments": [{"role": "Attacker", "value": "A"}]}],
            "event_descriptions": {"Attack": "physical assault"},
            "event_role_descriptions": {"Attack": {"Attacker": "party attacking", "Victim": "party attacked"}},
        }
    }
    rec_b = {
        "output": {
            "events": [{"event_type": "Attack", "arguments": [{"role": "Victim", "value": "B"}]}],
        }
    }
    merged = merge_schemas(derive_schema([rec_a]), derive_schema([rec_b]))
    assert merged["event_descriptions"] == {"Attack": "physical assault"}
    assert merged["event_role_descriptions"] == {
        "Attack": {"Attacker": "party attacking", "Victim": "party attacked"}
    }
    cfg = ExtractorConfig.from_dict(json.loads(ExtractorConfig(default_schema=merged).to_json_string()))
    built = Schema.from_dict(prepare_model_schema(cfg)).build()
    assert built["event_descriptions"] == merged["event_descriptions"]
    assert built["event_role_descriptions"] == merged["event_role_descriptions"]


def test_prepare_entity_role_cache_matches_fallback_and_backprops() -> None:
    """Sample-level entity_role_cache matches direct entity_query_ids forward and preserves gradients."""
    from types import SimpleNamespace
    from gliner2.models.boundary.records import RecordHead

    torch.manual_seed(11)
    q_ent, k, h = 4, 8, 32
    fields_a = [
        RecordFieldSpec(query_id=4, name="trigger", role_index=0, cardinality=FieldCardinality.REQUIRED_ONE, is_anchor=True),
        RecordFieldSpec(query_id=5, name="attacker", role_index=1, cardinality=FieldCardinality.ZERO_OR_MORE, is_anchor=False),
    ]
    fields_b = [
        RecordFieldSpec(query_id=6, name="trigger", role_index=0, cardinality=FieldCardinality.REQUIRED_ONE, is_anchor=True),
        RecordFieldSpec(query_id=7, name="victim", role_index=1, cardinality=FieldCardinality.ZERO_OR_MORE, is_anchor=False),
    ]
    spec_a = RecordSpec(task_index=0, task_type="events", task_name="Attack", mode="natural", fields=fields_a, anchor_query_id=4)
    spec_b = RecordSpec(task_index=1, task_type="events", task_name="Injure", mode="natural", fields=fields_b, anchor_query_id=6)

    starts = torch.randint(0, 12, (1, 8, k))
    indices = torch.stack([starts, starts + torch.randint(1, 3, (1, 8, k))], dim=-1)
    valid_mask = torch.ones((1, 8, k), dtype=torch.bool)
    pair_logits = torch.randn((1, 8, k), requires_grad=True)
    cand_states = torch.randn((1, 8, k, h), requires_grad=True)
    query_states = torch.randn((8, h), requires_grad=True)
    candidates = SimpleNamespace(
        indices=indices, valid_mask=valid_mask, pair_logits=pair_logits, candidate_states=cand_states,
    )

    head = RecordHead(
        hidden_size=h, record_dim=16, instance_queries=4, link=True, coref=True,
        seed_roles_from_entities=True, role_entity_compat=True,
    )
    with torch.no_grad():
        head.role_entity_compat.role_q.weight.normal_(0.0, 0.05)

    cache = head.prepare_entity_role_cache(query_states, candidates, 0, list(range(q_ent)), doc_offset=0)
    assert cache is not None and "seed_tuples" in cache and "compat_ctx" in cache

    g_cached_a = head.forward_group(spec_a, query_states, candidates, 0, entity_role_cache=cache)
    g_cached_b = head.forward_group(spec_b, query_states, candidates, 0, entity_role_cache=cache)
    g_direct_a = head.forward_group(spec_a, query_states, candidates, 0, entity_query_ids=list(range(q_ent)), doc_offset=0)
    g_direct_b = head.forward_group(spec_b, query_states, candidates, 0, entity_query_ids=list(range(q_ent)), doc_offset=0)

    for ca, da in zip(g_cached_a.assign_logits, g_direct_a.assign_logits):
        assert torch.allclose(ca, da, atol=1e-6)
    for cb, db in zip(g_cached_b.assign_logits, g_direct_b.assign_logits):
        assert torch.allclose(cb, db, atol=1e-6)

    loss = sum(t.sum() for t in g_cached_a.assign_logits) + sum(t.sum() for t in g_cached_b.assign_logits)
    loss.backward()
    assert head.role_entity_compat.role_q.weight.grad is not None
    assert head.role_entity_compat.role_q.weight.grad.norm() > 0
    assert head.role_entity_compat.ent_k.weight.grad is not None
    assert head.role_entity_compat.ent_k.weight.grad.norm() > 0


def test_engine_record_groups_forwards_sentence_ids_token_states_and_entity_cache() -> None:
    """BoundaryExtractor._record_groups and _record_forward_group_kwargs match full #1+#2+#5 forward_group."""
    from types import SimpleNamespace
    from gliner2.models.boundary.engine import BoundaryExtractor
    from gliner2.models.boundary.records import RecordHead, build_word_sentence_ids

    torch.manual_seed(17)
    q_ent, k, h, t_len = 2, 6, 32, 10
    fields = [
        RecordFieldSpec(query_id=2, name="trigger", role_index=0, cardinality=FieldCardinality.REQUIRED_ONE, is_anchor=True),
        RecordFieldSpec(query_id=3, name="victim", role_index=1, cardinality=FieldCardinality.ZERO_OR_MORE, is_anchor=False),
    ]
    spec = RecordSpec(task_index=0, task_type="events", task_name="Attack", mode="natural", fields=fields, anchor_query_id=2)

    starts = torch.randint(0, 7, (1, 4, k))
    indices = torch.stack([starts, starts + torch.randint(1, 3, (1, 4, k))], dim=-1)
    candidates = SimpleNamespace(
        indices=indices,
        valid_mask=torch.ones((1, 4, k), dtype=torch.bool),
        pair_logits=torch.randn((1, 4, k)),
        candidate_states=torch.randn((1, 4, k, h)),
    )
    queries = [
        SimpleNamespace(query_id=0, task_type="entities"),
        SimpleNamespace(query_id=1, task_type="entities"),
        SimpleNamespace(query_id=2, task_type="events"),
        SimpleNamespace(query_id=3, task_type="events"),
    ]
    tokens = ["The", "bomb", "exploded", ".", "Three", "civilians", "were", "injured", "nearby", "."]
    batch = SimpleNamespace(
        record_specs=[{0: spec}],
        query_layouts=[SimpleNamespace(queries=queries)],
        text_tokens=[tokens],
        original_texts=[" ".join(tokens)],
        start_mappings=[[0] * t_len],
        end_mappings=[[1] * t_len],
    )
    core = {
        "query_states": torch.randn((1, 4, h)),
        "text_states": torch.randn((1, t_len + 3, h)),
        "text_lengths": torch.tensor([t_len]),
        "word_offsets": [0],
    }

    head = RecordHead(
        hidden_size=h,
        record_dim=16,
        instance_queries=4,
        link=True,
        coref=True,
        seed_roles_from_entities=True,
        role_entity_compat=True,
        link_structural_geom=True,
        coref_sentence_feature=True,
        candidate_span_content=True,
        span_content_dim=16,
        link_between_context=True,
    )
    with torch.no_grad():
        head.span_content.proj_out.weight.normal_(0.0, 0.2)
        head.link.between_q.weight.normal_(0.0, 0.2)
        head.link.struct_geom_q.weight.normal_(0.0, 0.2)
        head.role_entity_compat.role_q.weight.normal_(0.0, 0.2)

    dummy_engine = SimpleNamespace(enable_records=True, record_decoder=head)
    dummy_engine._record_forward_group_kwargs = BoundaryExtractor._record_forward_group_kwargs.__get__(dummy_engine)
    groups = BoundaryExtractor._record_groups(dummy_engine, batch, 0, core, candidates)
    assert len(groups) == 1

    s_ids = build_word_sentence_ids(batch, 0, 0, core["query_states"].device)
    ent_cache = head.prepare_entity_role_cache(core["query_states"][0], candidates, 0, [0, 1], doc_offset=0)
    ref = head.forward_group(
        spec,
        core["query_states"][0],
        candidates,
        0,
        sentence_ids=s_ids,
        token_states=core["text_states"][0, :t_len],
        entity_role_cache=ent_cache,
    )
    bare = head.forward_group(spec, core["query_states"][0], candidates, 0, entity_role_cache=ent_cache)
    assert not torch.allclose(groups[0].assign_logits[1], bare.assign_logits[1])
    for ga, ra in zip(groups[0].assign_logits, ref.assign_logits):
        assert torch.equal(ga, ra)


def test_event_argument_threshold_sweep_config_and_calibration(monkeypatch) -> None:
    """eval.event_argument_threshold_sweep validates bounds and drives only the 2D event_argument sweep."""
    from gliner2.training import eval_metrics as EM

    grid_05 = [round(0.10 + 0.05 * i, 2) for i in range(17)]
    ev = T._parse_eval_settings(
        {"eval": {"threshold_sweep": True, "event_argument_threshold_sweep": grid_05}},
        "dummy.yaml",
        {},
    )
    assert ev["event_argument_threshold_sweep"] == grid_05

    ev_none = T._parse_eval_settings({"eval": {"threshold_sweep": True}}, "dummy.yaml", {})
    assert ev_none["event_argument_threshold_sweep"] is None

    for bad in ([], [0.0, 0.5], [0.5, 1.0], [float("nan")], "0.5"):
        with pytest.raises(ValueError, match="event_argument_threshold_sweep"):
            T._parse_eval_settings(
                {"eval": {"threshold_sweep": True, "event_argument_threshold_sweep": bad}},
                "dummy.yaml",
                {},
            )

    seen: dict[str, list[float]] = {}

    def fake_sweep_thresholds(model, ds, thresholds, **kwargs):
        t_list = list(thresholds)
        seen["1d"] = t_list
        by_t = {
            t: {
                "eval_entity_strict_support": 10,
                "eval_entity_strict_micro_f1": 0.50 if t == 0.9 else 0.40,
                "eval_event_trigger_strict_support": 10,
                "eval_event_trigger_strict_micro_f1": 0.45 if t == 0.9 else 0.35,
                "eval_event_type_strict_support": 10,
                "eval_event_type_strict_micro_f1": 0.55 if t == 0.9 else 0.45,
                "eval_event_argument_strict_support": 10,
                "eval_event_argument_strict_micro_f1": 0.15,
            }
            for t in t_list
        }
        return 0.9, by_t[0.9], by_t

    def fake_sweep_event_arg(model, ds, ev_t, base_ph, thresholds, **kwargs):
        a_list = list(thresholds)
        seen["arg"] = a_list
        by_a = {
            t: {
                "eval_event_argument_strict_support": 10,
                "eval_event_argument_strict_micro_f1": 0.28 if t == 0.45 else 0.18,
            }
            for t in a_list
        }
        return 0.45, by_a

    monkeypatch.setattr(EM, "sweep_thresholds", fake_sweep_thresholds)
    monkeypatch.setattr(EM, "sweep_event_argument_threshold", fake_sweep_event_arg)

    cal = T._calibrate_threshold(
        object(),
        object(),
        thresholds=(0.1, 0.3, 0.5, 0.7, 0.9),
        eval_bs=2,
        eval_stopwords=frozenset(),
        chunk_size=4096,
        chunk_overlap=0,
        global_decode=True,
        event_argument_thresholds=grid_05,
    )
    assert seen["1d"] == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert seen["arg"] == grid_05
    assert cal["per_head_thresholds"]["event"] == 0.9
    assert cal["per_head_thresholds"]["event_argument"] == 0.45


def test_record_head_checkpointed_junction_and_token_cache_parity_and_memory(monkeypatch):
    """LinkJunction + TriggerLink gradient checkpointing and prepare_token_state_cache must be bit-identical and cut saved autograd memory."""
    import copy
    from types import SimpleNamespace
    import gliner2.models.boundary.records as R

    torch.manual_seed(17)
    hidden, dim, n_trig, n_cand, seq_len = 32, 16, 72, 80, 96
    head = R.RecordHead(
        hidden_size=hidden,
        record_dim=dim,
        instance_queries=8,
        link=True,
        coref=True,
        coref_distance="mlp",
        coref_distance_dim=16,
        coref_sentence_feature=True,
        link_geom_dim=16,
        link_geom_activation="gelu",
        link_structural_geom=True,
        candidate_span_content=True,
        span_content_dim=16,
        link_between_context=True,
        role_entity_compat=True,
        seed_roles_from_entities=True,
    )
    with torch.no_grad():
        head.span_content.proj_out.weight.normal_(0.0, 0.05)
        head.link.between_q.weight.normal_(0.0, 0.05)
        head.link.struct_geom_q.weight.normal_(0.0, 0.05)
        head.coref.sent_dist[-1].weight.normal_(0.0, 0.05)
        head.role_entity_compat.role_q.weight.normal_(0.0, 0.05)

    head_ref = copy.deepcopy(head)
    spec = RecordSpec(
        task_index=0,
        task_name="Conflict.Attack",
        task_type="events",
        mode="natural",
        fields=(
            RecordFieldSpec(0, "trigger", 0, FieldCardinality.REQUIRED_ONE, is_anchor=True),
            RecordFieldSpec(1, "Attacker", 1, FieldCardinality.ZERO_OR_MORE),
            RecordFieldSpec(2, "Victim", 2, FieldCardinality.ZERO_OR_MORE),
        ),
        anchor_query_id=0,
    )
    q_base = torch.randn(5, hidden)
    tok_base = torch.randn(seq_len, hidden)
    max_c = max(n_trig, n_cand)
    cand_states_base = torch.randn(1, 5, max_c, hidden)
    starts = torch.randint(0, seq_len - 4, (1, 5, max_c))
    ends = starts + torch.randint(1, 4, (1, 5, max_c))
    indices = torch.stack([starts, ends], dim=-1)
    valid = torch.zeros(1, 5, max_c, dtype=torch.bool)
    valid[0, 0, :n_trig] = True
    valid[0, 1, :n_cand] = True
    valid[0, 2, :n_cand] = True
    valid[0, 3, :24] = True
    valid[0, 4, :24] = True
    pair_logits = torch.randn(1, 5, max_c)
    sentence_ids = torch.arange(seq_len) // 12

    def _run(mod: R.RecordHead, use_ckpt_and_cache: bool):
        q = q_base.clone().requires_grad_(True)
        tok = tok_base.clone().requires_grad_(True)
        cs = cand_states_base.clone().requires_grad_(True)
        cands = SimpleNamespace(
            indices=indices,
            valid_mask=valid,
            pair_logits=pair_logits,
            candidate_states=cs,
        )
        mod.train()
        saved = [0]

        def _pack(t):
            saved[0] += t.numel() * t.element_size()
            return t

        if not use_ckpt_and_cache:
            monkeypatch.setattr(R, "_grad_checkpoint", lambda fn, *a, **kw: fn(*a))
        with torch.autograd.graph.saved_tensors_hooks(_pack, lambda x: x):
            ent_cache = mod.prepare_entity_role_cache(q, cands, 0, [3, 4])
            tok_cache = mod.prepare_token_state_cache(tok) if use_ckpt_and_cache else None
            out = mod.forward_group(
                spec,
                q,
                cands,
                0,
                sentence_ids=sentence_ids,
                token_states=tok,
                entity_role_cache=ent_cache,
                token_state_cache=tok_cache,
            )
            loss = (
                out.assign_logits[1].square().mean()
                + out.assign_logits[2].square().mean()
                + out.coref_logits.square().mean()
            )
        monkeypatch.undo()
        loss.backward()
        return out, loss.detach(), saved[0], q.grad, tok.grad, cs.grad

    out_ckpt, loss_ckpt, bytes_ckpt, gq_c, gt_c, gcs_c = _run(head, True)
    out_ref, loss_ref, bytes_ref, gq_r, gt_r, gcs_r = _run(head_ref, False)

    assert torch.allclose(out_ckpt.assign_logits[1], out_ref.assign_logits[1], atol=1e-6)
    assert torch.allclose(out_ckpt.assign_logits[2], out_ref.assign_logits[2], atol=1e-6)
    assert torch.allclose(out_ckpt.coref_logits, out_ref.coref_logits, atol=1e-6)
    assert torch.allclose(loss_ckpt, loss_ref, atol=1e-6)
    assert torch.allclose(gq_c, gq_r, atol=1e-5)
    assert torch.allclose(gt_c, gt_r, atol=1e-5)
    assert torch.allclose(gcs_c, gcs_r, atol=1e-5)
    for (n1, p1), (n2, p2) in zip(head.named_parameters(), head_ref.named_parameters()):
        assert n1 == n2
        if p1.grad is None and p2.grad is None:
            continue
        assert p1.grad is not None and p2.grad is not None, n1
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5), f"grad mismatch on {n1}"
    # Saved autograd bytes must drop substantially when LinkJunction + TriggerLink checkpointing engages.
    assert bytes_ckpt < 0.35 * bytes_ref, (bytes_ckpt, bytes_ref)
