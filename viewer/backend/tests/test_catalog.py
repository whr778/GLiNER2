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
    assert row["encoder"] == "bert-base-uncased"
    assert row["parent"] is None
    assert row["warm_start"] is False
    assert row["error"] is None


def test_catalog_row_reads_parent_from_model_card(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    folder = _ckpt(tmp_path)
    (folder / "MODEL_CARD.md").write_text(
        "---\nbase_model: org/parent-extractor\n---\n\n# demo\n",
        encoding="utf-8",
    )
    row = catalog.upsert(str(folder), label="demo", source="saved")
    assert row["parent"] == "org/parent-extractor"
    assert row["encoder"] == "bert-base-uncased"
    assert row["warm_start"] is True


def test_catalog_parent_falls_back_to_card_body(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    folder = _ckpt(tmp_path)
    (folder / "MODEL_CARD.md").write_text(
        "# demo\n\nA model fine-tuned from `./out/parent/best`.\n",
        encoding="utf-8",
    )
    row = catalog.read_row(str(folder))
    assert row["parent"] == "./out/parent/best"
    assert row["warm_start"] is True


def test_encoder_parent_is_not_a_warm_start(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    folder = _ckpt(tmp_path)
    (folder / "MODEL_CARD.md").write_text(
        "---\nbase_model: bert-base-uncased\n---\n",
        encoding="utf-8",
    )
    row = catalog.read_row(str(folder))
    assert row["parent"] == "bert-base-uncased"
    assert row["warm_start"] is False


def test_catalog_search_filters_language_and_task(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    folder = _ckpt(tmp_path)
    catalog.upsert(str(folder), label="demo", source="saved")
    entries = [{"id": str(folder), "path": str(folder), "label": "demo", "source": "saved"}]
    assert [r["id"] for r in catalog.search(entries, language="zho", task="events")] == [str(folder)]
    assert catalog.search(entries, language="spa") == []
    assert catalog.search(entries, task="structures")[0]["id"] == str(folder)
    assert catalog.search(entries, q="demo")[0]["label"] == "demo"
    (folder / "MODEL_CARD.md").write_text("---\nbase_model: org/parent-extractor\n---\n", encoding="utf-8")
    catalog.upsert(str(folder), label="demo", source="saved")
    assert catalog.search(entries, q="parent-extractor")[0]["id"] == str(folder)


def test_unrefreshed_model_is_listed_with_empty_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    entries = [{"id": "org/missing", "path": "org/missing", "label": "missing", "source": "saved"}]
    row = catalog.listed(entries)[0]
    assert row["tasks"] == []
    assert row["error"] == "not refreshed"
    assert catalog.search(entries, task="events") == []


def test_local_subfolder_catalog_row_reads_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    sub = tmp_path / "run" / "epoch_2"
    sub.mkdir(parents=True)
    (sub / "config.json").write_text(json.dumps({
        "model_type": "extractor",
        "architecture": "boundary",
        "model_name": "bert-base-uncased",
        "default_schema": {"events": {"Attack": ["Target"]}},
    }), encoding="utf-8")
    (sub / "val_metrics.json").write_text(json.dumps({
        "eval_entity_strict_micro_f1": 0.6,
        "by_language": {"eng": {}, "tha": {}},
    }), encoding="utf-8")
    row = catalog.upsert(f"{tmp_path / 'run'}@epoch_2", label="ep2", source="saved")
    assert row["error"] is None
    assert row["subfolder"] == "epoch_2"
    assert row["tasks"] == ["entities", "events"]
    assert row["languages"] == ["eng", "tha"]


def test_fallback_store_does_not_leak_when_primary_dir_is_writable(tmp_path, monkeypatch):
    fallback = tmp_path / "fallback.json"
    fallback.write_text(json.dumps({"stale/model": {"id": "stale/model", "tasks": ["events"]}}), encoding="utf-8")
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    monkeypatch.setattr(catalog, "_FALLBACK_STORE", fallback)
    assert catalog._load() == {}


def test_create_model_second_subfolder_catalogs_the_new_epoch(tmp_path, monkeypatch):
    import app
    import models

    monkeypatch.setattr(models, "_STORE", tmp_path / "models.json")
    monkeypatch.setattr(models, "_USAGE", tmp_path / "usage.json")
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")
    monkeypatch.setattr(models, "models_root", lambda: tmp_path / "empty_out")
    run_dir = tmp_path / "run"
    for ep in ("epoch_1", "epoch_2"):
        sub = run_dir / ep
        sub.mkdir(parents=True)
        (sub / "config.json").write_text(json.dumps({
            "model_type": "extractor",
            "architecture": "boundary",
            "model_name": "bert-base-uncased",
            "default_schema": {"entities": ["Person"]} if ep == "epoch_1" else {"events": {"Attack": ["Target"]}},
        }), encoding="utf-8")
        (sub / "val_metrics.json").write_text(json.dumps({"eval_entity_strict_micro_f1": 0.5}), encoding="utf-8")

    app.create_model(app.ModelEntry(path=f"{run_dir}@epoch_1", label="ep1"))
    app.create_model(app.ModelEntry(path=f"{run_dir}@epoch_2", label="ep2"))
    rows = {r["id"]: r for r in app.get_catalog()["models"]}
    id1 = f"{run_dir.resolve()}@epoch_1"
    id2 = f"{run_dir.resolve()}@epoch_2"
    assert rows[id1]["error"] is None
    assert rows[id2]["error"] is None
    assert "events" in rows[id2]["tasks"]

    # Refreshing one subfolder refreshes only that entry, and delete drops it.
    ref = app.refresh_models(app.RefreshRequest(path=id2))
    assert [r["id"] for r in ref["catalog"]] == [id2]
    app.delete_model(id2)
    after = {r["id"]: r for r in app.get_catalog()["models"]}
    assert id2 not in after and id1 in after


def test_hub_refresh_uses_models_fallback_without_writing_readonly_store(tmp_path, monkeypatch):
    import app
    import models
    import sync_hub_models

    ro_dir = tmp_path / "readonly"
    ro_dir.mkdir()
    ro_store = ro_dir / "models.json"
    ro_store.write_text("[]", encoding="utf-8")
    fallback_models = tmp_path / "fallback-models.json"
    monkeypatch.setattr(models, "_STORE", ro_store)
    monkeypatch.setattr(models, "_FALLBACK_STORE", fallback_models)
    monkeypatch.setattr(models, "_USAGE", tmp_path / "usage.json")
    monkeypatch.setattr(models, "models_root", lambda: tmp_path / "empty_out")
    monkeypatch.setattr(catalog, "_STORE", tmp_path / "catalog.json")

    # Make _STORE look non-writable to models._store_path
    monkeypatch.setattr(models, "_store_path", lambda: fallback_models)
    seen_write = {}

    def fake_sync(owner="whr778", write=False, saved=None):
        seen_write["write"] = write
        return {"owner": owner, "on_hub": 1, "listed": 0, "added": [{"path": "whr778/demo", "label": "boundary: demo"}], "skipped": [], "gone": [], "wrote": False}

    monkeypatch.setattr(sync_hub_models, "sync_owner", fake_sync)
    monkeypatch.setattr(catalog, "read_row", lambda mid, label=None, source=None: {"id": mid, "path": mid, "label": label or mid, "source": source, "tasks": ["events"], "languages": ["eng"], "error": None})

    res = app.refresh_models(app.RefreshRequest(hub=True, owner="whr778"))
    assert seen_write["write"] is False
    assert any(m["path"] == "whr778/demo" for m in res["models"])
    assert fallback_models.is_file()
