"""Catalog rows come from config.json and the model card, and search can fail."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import catalog  # noqa: E402


def _ckpt(tmp_path: Path) -> Path:
    folder = tmp_path / "ckpt"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({
        "model_type": "extractor",
        "architecture": "boundary",
        "model_name": "bert-base-uncased",
        "word_splitter": "segmented:*",
        "default_schema": {
            "events": {"Attack": ["Target"]},
            "relations": ["located_in"],
            "classifications": [{"task": "topic", "labels": ["a", "b"]}],
            "open_vocab": ["entities"],
        },
        "inference_defaults": {"threshold": 0.9, "chunk_size": 4096},
    }), encoding="utf-8")
    (folder / "test_metrics.json").write_text(json.dumps({
        "eval_entity_strict_micro_f1": 0.5,
        "eval_event_strict_micro_f1": 0.4,
        "eval_structure_strict_micro_f1": 0.3,
        "by_language": {"eng": {}, "zho": {}, "tur": {}},
    }), encoding="utf-8")
    return folder


def test_catalog_row_reads_schema_tasks_metric_tasks_and_languages(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    folder = _ckpt(tmp_path)
    row = catalog.upsert(str(folder), label="demo", source="saved")
    assert row["architecture"] == "boundary"
    assert row["word_splitter"] == "segmented:*"
    assert row["tasks"] == ["entities", "relations", "events", "classifications", "structures"]
    assert row["languages"] == ["eng", "zho", "tur"]
    assert row["open_vocab"] == ["entities"]
    assert row["error"] is None


def test_catalog_search_filters_language_and_task(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    folder = _ckpt(tmp_path)
    catalog.upsert(str(folder), label="demo", source="saved")
    entries = [{"id": str(folder), "path": str(folder), "label": "demo", "source": "saved"}]
    assert [r["id"] for r in catalog.search(entries, language="zho", task="events")] == [str(folder)]
    assert catalog.search(entries, language="spa") == []
    assert catalog.search(entries, task="structures")[0]["id"] == str(folder)
    assert catalog.search(entries, q="demo")[0]["label"] == "demo"


def test_unrefreshed_model_is_listed_with_empty_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    entries = [{"id": "org/missing", "path": "org/missing", "label": "missing", "source": "saved"}]
    row = catalog.listed(entries)[0]
    assert row["tasks"] == []
    assert row["error"] == "not refreshed"
    assert catalog.search(entries, task="events") == []
