"""The aggregate leakage gate must score the trainer's train_only file list."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

from gliner2.training.split_hygiene import document_key
from tools.data._split import dumps_record, normalize_group_key

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "train"))
sys.path.insert(0, str(ROOT / "tools" / "data"))

import check_leakage  # noqa: E402
import train as T  # noqa: E402


def _write_split(prefix: Path, split: str, texts: list[str]) -> None:
    path = Path(f"{prefix}.{split}.jsonl")
    path.write_text(
        "".join(dumps_record({"input": text, "output": {}}) + "\n" for text in texts),
        encoding="utf-8",
    )


def _config(tmp_path: Path, scored: Path, held: Path, train_only: bool) -> Path:
    data = {"corpora": [str(scored), str(held)]}
    if train_only:
        data["train_only"] = [held.name]
    path = tmp_path / "mix.yaml"
    path.write_text(yaml.safe_dump({"data": data}), encoding="utf-8")
    return path


def test_aggregate_gate_keeps_train_only_out_of_val_and_test(tmp_path, capsys):
    scored = tmp_path / "scored"
    held = tmp_path / "held"
    _write_split(scored, "train", ["scored train document"])
    _write_split(scored, "val", ["scored val document"])
    _write_split(scored, "test", ["scored test document"])
    _write_split(held, "train", ["held train document"])
    _write_split(held, "val", ["scored train document"])
    _write_split(held, "test", ["held test document"])

    leaked = check_leakage.aggregate_gate(str(_config(tmp_path, scored, held, False)), 1)
    assert leaked >= 1, "without train_only the held val copy must contaminate train"

    clean = check_leakage.aggregate_gate(str(_config(tmp_path, scored, held, True)), 1)
    out = capsys.readouterr().out
    assert clean == 0
    assert "held is train_only" in out


def test_aggregate_gate_does_not_fetch_a_missing_train_only_val(tmp_path, monkeypatch):
    scored = tmp_path / "scored"
    held = tmp_path / "held"
    _write_split(scored, "train", ["scored train document"])
    _write_split(scored, "val", ["scored val document"])
    _write_split(scored, "test", ["scored test document"])
    _write_split(held, "train", ["held train document"])

    fetched = []

    def record_missing(path):
        fetched.append(path)
        if Path(path).is_file():
            return None
        raise AssertionError(f"gate tried to fetch {path}")

    monkeypatch.setattr(T, "_fetch_if_missing", record_missing)
    cfg = _config(tmp_path, scored, held, True)
    assert check_leakage.aggregate_gate(str(cfg), 1) == 0
    assert f"{held}.val.jsonl" not in fetched
    assert f"{held}.test.jsonl" not in fetched


def test_text_key_matches_hygiene_after_clean_text():
    dirty = "foo\u00adbar"
    assert check_leakage.text_key(dirty) == document_key(dirty)
    assert check_leakage.text_key(dirty) == document_key("foobar")
    assert normalize_group_key(dirty) == "foobar"
