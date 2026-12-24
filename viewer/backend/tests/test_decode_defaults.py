"""Omitted decode settings take the checkpoint, matching tools/infer.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402


def test_omitted_options_take_checkpoint_inference_defaults():
    model = SimpleNamespace(config=SimpleNamespace(inference_defaults={
        "threshold": 0.9,
        "chunk_size": 4096,
        "chunk_overlap": 0,
        "global_decode": True,
        "per_head_thresholds": {"event": 0.7, "entity": 0.9},
    }))
    got = app._resolved_decode(model, app.Options())
    assert got["threshold"] == 0.9
    assert got["chunk_size"] == 4096
    assert got["chunk_overlap"] == 0
    assert got["global_decode"] is True
    assert got["per_head_thresholds"] == {"event": 0.7, "entity": 0.9}


def test_explicit_threshold_does_not_keep_stored_per_head():
    model = SimpleNamespace(config=SimpleNamespace(inference_defaults={
        "threshold": 0.9,
        "per_head_thresholds": {"event": 0.7},
    }))
    got = app._resolved_decode(model, app.Options(threshold=0.4))
    assert got["threshold"] == 0.4
    assert got["per_head_thresholds"] is None
