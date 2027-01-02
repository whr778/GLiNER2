"""Span batch_extract must survive one malformed row on the default fallback path."""

import pytest

from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model


TEXTS = ["Alice works at Acme.", "hello world", "Bob works at Beta."]
SCHEMAS = [
    {"entities": {"person": "people"}},
    {"classifications": [{"task": "t"}]},
    {"entities": {"company": "companies"}},
]


@pytest.mark.parametrize("token_pooling", ["first", "mean", "max"])
def test_span_batch_extract_keeps_neighbours_when_one_schema_falls_back(token_pooling):
    model = build_tiny_span_model()
    model.processor.token_pooling = token_pooling
    results = model.batch_extract(TEXTS, SCHEMAS, threshold=0.0)

    assert len(results) == 3
    assert "person" in results[0]["entities"]
    assert results[1] == {}
    assert "company" in results[2]["entities"]


def test_span_batch_extract_well_formed_batch_stays_aligned():
    model = build_tiny_span_model()
    results = model.batch_extract(
        ["Alice works at Acme.", "Bob works at Beta."],
        {"entities": {"company": "companies"}},
        threshold=0.0,
    )

    assert len(results) == 2
    assert "company" in results[0]["entities"]
    assert "company" in results[1]["entities"]
