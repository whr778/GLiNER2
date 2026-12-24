"""Inference tickets write the same JSONL line tools/infer.py --output writes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gold  # noqa: E402
import jobs  # noqa: E402
from infer import _gold_schema, prediction_row  # noqa: E402

CASIE = Path(__file__).resolve().parents[3] / "data" / "casie.test.jsonl"
PANEL = {"entities": ["person", "organization"]}


def setup_function():
    jobs.clear()


def _casie_records(n):
    lines = [ln for ln in CASIE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines[:n]]


def test_casie_row_is_an_infer_output_and_gold_schema_names_its_labels(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    rec = _casie_records(1)[0]
    schema = _gold_schema(rec)
    assert schema["entities"] and schema["events"]
    pred = {"entities": {"Attacker": [{"text": "Hackers", "start": 0, "end": 7, "confidence": 0.4}]}}
    hand = {"input": rec["input"], "output": pred, "gold": rec["output"]}
    assert prediction_row(rec, pred) == hand
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(prediction_row(rec, pred), ensure_ascii=False) + "\n", encoding="utf-8")
    summary = gold.summary(str(path))
    assert summary["count"] == 1 and summary["data_file"] is False
    assert "entity" in summary["records"][0]["f1"]


def test_jsonl_job_writes_a_file_the_predictions_screen_can_open(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    seen = []

    def predict(texts, schemas):
        seen.append((texts[0][:12], sorted(schemas[0])))
        return [{"entities": {}} for _ in texts]

    job = jobs.create("jsonl", None, "data/casie.test.jsonl", "gold", {}, {}, 2, "unit-model")
    jobs.execute(job, predict, batch_size=1)
    assert job.status == "done" and job.done == 2 and job.total == 2
    assert seen[0][0] == "Hackers logg"
    assert "entities" in seen[0][1] and "events" in seen[0][1]
    summary = gold.summary(job.output_path)
    assert summary["count"] == 2 and summary["data_file"] is False
    listed = {entry["path"] for entry in gold.list_files(str(tmp_path))}
    assert job.output_path in listed


def test_stop_during_the_only_batch_is_not_marked_done(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    job = jobs.create("text", "Ann said she left.", None, "panel", PANEL, {}, 0, "unit-model")

    def predict(texts, schemas):
        jobs.cancel(job.id)
        assert job.status == "stopping"
        return [{"entities": {"person": ["Ann"]}} for _ in texts]

    jobs.execute(job, predict, batch_size=1)
    assert job.status == "cancelled"
    assert job.result["result"]["entities"]["person"] == ["Ann"]


def test_cancel_stops_before_the_next_record(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    job = jobs.create("jsonl", None, "data/casie.test.jsonl", "panel", PANEL, {}, 4, "unit-model")

    def predict(texts, schemas):
        jobs.cancel(job.id)
        return [{"entities": {}} for _ in texts]

    jobs.execute(job, predict, batch_size=1)
    assert job.status == "cancelled" and job.done == 1
    rows = [json.loads(ln) for ln in Path(job.output_path).read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1 and rows[0]["gold"]["events"]


def test_delete_removes_the_ticket_and_its_output(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    job = jobs.create("jsonl", None, "data/casie.test.jsonl", "panel", PANEL, {}, 1, "unit-model")
    jobs.execute(job, lambda texts, schemas: [{"entities": {}} for _ in texts], batch_size=1)
    out = Path(job.output_path)
    assert out.is_file()
    jobs.delete(job.id)
    assert jobs.get(job.id) is None
    assert not out.exists()
    assert not (tmp_path / "jobs" / f"{job.id}.json").exists()


def test_delete_while_running_removes_the_file_when_the_batch_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    job = jobs.create("jsonl", None, "data/casie.test.jsonl", "panel", PANEL, {}, 3, "unit-model")

    def predict(texts, schemas):
        jobs.delete(job.id)
        assert job.delete_after and job.status == "stopping"
        return [{"entities": {}} for _ in texts]

    jobs.execute(job, predict, batch_size=1)
    assert jobs.get(job.id) is None
    assert not Path(job.output_path).exists()


def test_dataset_path_outside_data_root_is_refused():
    try:
        jobs.resolve_dataset("/etc/passwd")
    except ValueError as exc:
        assert "data" in str(exc).lower() or "inside" in str(exc).lower()
    else:
        raise AssertionError("path outside data_root was accepted")


def test_queue_lists_the_ticket_before_it_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    job = jobs.create("text", "Ann said she left.", None, "panel", PANEL, {"device": "cpu"}, 0, "unit-model")
    assert job.status == "queued"
    assert [item.id for item in jobs.list_jobs()] == [job.id]
    jobs.execute(job, lambda texts, schemas: [{"entities": {"person": ["Ann"]}} for _ in texts])
    assert job.status == "done" and job.result["result"]["entities"]["person"] == ["Ann"]


def test_a_job_left_running_reloads_as_interrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)
    job = jobs.create("text", "Ann said she left.", None, "panel", PANEL, {}, 0, "unit-model")
    job.status = "running"
    jobs.save(job)
    jobs.clear()
    jobs.load()
    restored = jobs.get(job.id)
    assert restored is not None and restored.status == "interrupted"
    assert jobs._claim() is None


def test_dataset_search_finds_casie_off():
    hits = jobs.list_datasets("casie_off.test")
    assert any(item["path"].endswith("casie_off.test.jsonl") for item in hits)


def test_tasks_filter_skips_records_without_matching_task_and_preserves_descriptions(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    import app
    import config

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    ds = data_dir / "mixed.jsonl"
    ds.write_text(
        json.dumps({"input": "Only entity text.", "output": {"entities": {"Person": ["Ann"]}}}) + "\n"
        + json.dumps({
            "input": "Hackers attacked Bank.",
            "output": {
                "entities": {"Person": ["Hackers"]},
                "events": [{"event_type": "Attack", "triggers": ["attacked"], "arguments": [{"role": "Target", "entity": "Bank"}]}],
            },
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "data_root", lambda: data_dir)
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path / "preds")

    seen = {"calls": 0, "word_splitter": None, "kwargs": None, "texts": []}

    class DummyModel:
        def __init__(self):
            self.config = SimpleNamespace(boundary_head={}, label_map={"entities": {"Person": "PER"}}, label_style=None, inference_defaults=None)
            self._param = torch.zeros(1)

        def parameters(self):
            return iter([self._param])

        def batch_extract_long(self, texts, schemas, **kwargs):
            seen["calls"] += 1
            seen["texts"].extend(texts)
            seen["kwargs"] = kwargs
            return [{
                "entities": {"Person": [{"text": "Hackers", "start": 0, "end": 7}]},
                "event_extraction": {"Attack": [{
                    "triggers": [{"text": "attacked", "start": 8, "end": 16}],
                    "arguments": [{"role": "Target", "entity": {"text": "Bank", "start": 17, "end": 21}}],
                }]},
            } for _ in texts]

    def fake_get_model(model_id, device=None, word_splitter=None):
        seen["word_splitter"] = word_splitter
        return DummyModel()

    monkeypatch.setattr(app, "get_model", fake_get_model)
    job = jobs.create(
        "jsonl", None, str(ds), "gold", {},
        {"tasks": "events", "no_label_map": True, "link_arguments": True, "include_coref": True, "word_splitter": "segmented:*"},
        0, "unit-model",
    )
    app._run_inference_job(job)
    assert job.status == "done" and job.done == 2
    assert seen["word_splitter"] == "segmented:*"
    assert seen["texts"] == ["Hackers attacked Bank."]
    assert seen["kwargs"]["include_coref"] is True
    assert job.label_map is None
    rows = [json.loads(ln) for ln in Path(job.output_path).read_text(encoding="utf-8").splitlines()]
    assert rows[0]["output"] == {}
    assert rows[1]["output"]["event_extraction"]["Attack"][0]["arguments"][0]["entity_id"] == "e2"

    # Companion descriptions survive _narrow_schema
    narrowed = app._narrow_schema({
        "entities": ["Person"],
        "entity_attributes": {"Person": {"values": ["a"]}},
        "events": {"Attack": ["Target"]},
        "event_descriptions": {"Attack": "desc"},
        "event_role_descriptions": {"Attack": {"Target": "who"}},
    }, "events")
    assert set(narrowed) == {"events", "event_descriptions", "event_role_descriptions"}


def test_worker_handles_cancel_or_delete_when_runner_fails_before_execute(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "predictions_dir", lambda: tmp_path)

    # Cancel while loading weights, then get_model raises -> ends cancelled, not stuck stopping
    job1 = jobs.create("text", "Ann left.", None, "panel", PANEL, {}, 0, "bad-model")
    jobs._STOP.clear()

    def cancel_and_fail(j):
        jobs.cancel(j.id)
        jobs._STOP.set()
        raise RuntimeError("download failed")

    jobs._loop(cancel_and_fail)
    assert job1.status == "cancelled"

    # Delete while loading weights, then get_model raises -> dropped cleanly
    jobs.clear()
    job2 = jobs.create("text", "Ann left.", None, "panel", PANEL, {}, 0, "bad-model")
    jobs._STOP.clear()

    def delete_and_fail(j):
        jobs.delete(j.id)
        jobs._STOP.set()
        raise RuntimeError("download failed")

    jobs._loop(delete_and_fail)
    assert jobs.get(job2.id) is None
    assert not (tmp_path / "jobs" / f"{job2.id}.json").exists()


def test_readonly_predictions_root_falls_back(tmp_path, monkeypatch):
    import config

    ro = tmp_path / "ro_preds"
    ro.mkdir()
    fb = tmp_path / "fallback_preds"
    monkeypatch.setattr(config, "predictions_root", lambda: ro)
    monkeypatch.setattr(jobs, "_FALLBACK_PREDICTIONS", fb)
    monkeypatch.setattr(jobs, "_is_writable_dir", lambda p: False)
    assert jobs.predictions_dir() == fb
