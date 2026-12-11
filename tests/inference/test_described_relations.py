"""A described relation's result is keyed by the relation name, not its prompt."""

from __future__ import annotations

import pytest
import torch

from gliner2.models.boundary.relations import (
    RelationProposalSettings,
    SparseRelationScorer,
    TypedRelationPairGenerator,
)
from tests.fixtures.tiny_boundary_checkpoint import build_tiny_boundary_model
from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model


def _one_instance_model():
    model = build_tiny_span_model()
    last = [module for module in model.count_pred.modules() if isinstance(module, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(-10.0)
        last.bias[1] = 10.0
    return model


def test_described_relation_is_keyed_by_its_name():
    text = "Ann works at Acme."
    model = _one_instance_model()

    result = model.extract_relations(
        text,
        {"works_at": "person works at organization", "lives_in": ""},
        threshold=0.0,
        include_confidence=True,
        include_spans=True,
    )

    relations = result["relation_extraction"]
    assert set(relations) == {"works_at", "lives_in"}
    assert len(relations["works_at"]) == 1
    for side in ("head", "tail"):
        span = relations["works_at"][0][side]
        assert set(span) == {"text", "confidence", "start", "end"}
        assert text[span["start"] : span["end"]] == span["text"]


def test_described_relation_keeps_its_threshold():
    model = _one_instance_model()
    schema = model.create_schema().relations(
        {"works_at": {"description": "person works at organization", "threshold": 1.0}}
    )

    result = model.extract("Ann works at Acme.", schema, threshold=0.0)

    assert result == {"relation_extraction": {"works_at": []}}


def _boundary_relation_model(decode_mode: str):
    model = build_tiny_boundary_model().eval()
    model.enable_relations = True
    model.relation_pair_generator = TypedRelationPairGenerator(RelationProposalSettings())
    model.relation_scorer = SparseRelationScorer(model.hidden_size)
    object.__setattr__(model.boundary_settings, "decode_mode", decode_mode)
    return model


@pytest.mark.parametrize("decode_mode", ["greedy", "joint"])
def test_boundary_described_relation_is_keyed_by_name_and_keeps_threshold(decode_mode):
    text = "Ann works at Acme."
    model = _boundary_relation_model(decode_mode)

    result = model.extract_relations(
        text,
        {"works_at": "person works at organization", "lives_in": ""},
        threshold=0.0,
        include_confidence=True,
        include_spans=True,
    )
    relations = result["relation_extraction"]
    assert set(relations) == {"works_at", "lives_in"}
    assert len(relations["works_at"]) >= 1

    schema = model.create_schema().relations(
        {"works_at": {"description": "person works at organization", "threshold": 1.0}}
    )
    suppressed = model.extract(text, schema, threshold=0.0)
    assert suppressed == {"relation_extraction": {"works_at": []}}
