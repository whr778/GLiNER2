"""The model list is most recently used first; unused models keep the old order."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import models  # noqa: E402


def _isolate(tmp_path, monkeypatch):
    store = tmp_path / "models.json"
    store.write_text(json.dumps([
        {"path": "org/alpha", "label": "alpha"},
        {"path": "org/beta", "label": "beta"},
    ]), encoding="utf-8")
    monkeypatch.setattr(models, "_STORE", store)
    monkeypatch.setattr(models, "_USAGE", tmp_path / "model_usage.json")
    monkeypatch.setattr(models, "models_root", lambda: tmp_path / "no-discovered")
    return store


def test_never_used_keeps_default_then_saved(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    listed = models.list_models("org/default")
    assert [m["id"] for m in listed] == ["org/default", "org/alpha", "org/beta"]


def test_touch_moves_a_model_to_the_front(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    models.touch_model("org/beta")
    listed = models.list_models("org/default")
    assert [m["id"] for m in listed] == ["org/beta", "org/default", "org/alpha"]
    models.touch_model("org/alpha")
    listed = models.list_models("org/default")
    assert [m["id"] for m in listed] == ["org/alpha", "org/beta", "org/default"]


def test_unused_models_keep_relative_order_after_used_ones(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    models.touch_model("org/beta")
    listed = models.list_models("org/default")
    unused = [m["id"] for m in listed if m["id"] != "org/beta"]
    assert unused == ["org/default", "org/alpha"]
