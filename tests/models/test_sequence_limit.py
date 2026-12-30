"""Inference refuses a schema+text sequence longer than the encoder cap."""

from __future__ import annotations

import pytest
import torch

from gliner2.inference.schema import Schema
from tests.fixtures.tiny_boundary_checkpoint import build_tiny_boundary_model
from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model


@pytest.fixture(params=["span", "boundary"])
def tiny_extract_model(request):
    if request.param == "span":
        return build_tiny_span_model()
    return build_tiny_boundary_model()


def test_extract_refuses_a_sequence_past_max_len(tiny_extract_model):
    tiny_extract_model.config.max_len = 32
    schema = Schema.from_dict({"entities": [f"Label{i}" for i in range(40)]})
    with pytest.raises(ValueError, match="sequence length .* exceeds model max_len 32"):
        tiny_extract_model.extract("Hello world", schema)


def test_training_mode_does_not_apply_the_inference_cap(tiny_extract_model):
    tiny_extract_model.config.max_len = 32
    tiny_extract_model.train()
    batch = type("Batch", (), {"input_ids": torch.zeros(1, 80, dtype=torch.long)})()
    tiny_extract_model.check_input_length(batch)
