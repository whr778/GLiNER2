"""Opening a predictions file is jailed to the configured roots."""

import json
import sys
from pathlib import Path

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402
import config  # noqa: E402


def test_predictions_outside_the_roots_are_refused(tmp_path, monkeypatch):
    outside = tmp_path / "secret.jsonl"
    outside.write_text(json.dumps({"input": "x", "output": {}, "gold": {}}) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "predictions_root", lambda: tmp_path / "predictions")
    monkeypatch.setattr(config, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(config, "models_root", lambda: tmp_path / "out")
    (tmp_path / "predictions").mkdir()
    try:
        app.predictions(str(outside))
        raise AssertionError("expected 403")
    except HTTPException as exc:
        assert exc.status_code == 403


def test_predictions_inside_predictions_root_open(tmp_path, monkeypatch):
    root = tmp_path / "predictions"
    root.mkdir()
    path = root / "one.jsonl"
    path.write_text(json.dumps({"input": "Ann", "output": {}, "gold": {}}) + "\n", encoding="utf-8")
    monkeypatch.setattr(config, "predictions_root", lambda: root)
    monkeypatch.setattr(config, "data_root", lambda: tmp_path / "data")
    monkeypatch.setattr(config, "models_root", lambda: tmp_path / "out")
    body = app.predictions(str(path))
    assert body["count"] == 1
