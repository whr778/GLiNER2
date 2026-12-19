"""Tests for data.labels_passthrough: zero-shot corpora bypass the label map."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "train"))
import train as T  # noqa: E402

FNS = T._category_fns({"entities": {"map": {"person": "Person"}}})


def _write(path, labels):
    path.write_text(json.dumps({"input": "Ada met Bob .", "output": {
        "entities": {lab: ["Ada"] for lab in labels}}}) + "\n", encoding="utf-8")


def test_passthrough_corpus_keeps_its_labels_while_others_are_mapped(tmp_path):
    zs, tax = tmp_path / "zeroshot.train.jsonl", tmp_path / "taxo.train.jsonl"
    _write(zs, ["person"]); _write(tax, ["person"])
    out = T.read_transformed([str(zs), str(tax)], FNS, {"zeroshot"})
    assert list(out[0]["output"]["entities"]) == ["person"]
    assert list(out[1]["output"]["entities"]) == ["Person"]


def test_without_passthrough_every_corpus_is_mapped(tmp_path):
    zs = tmp_path / "zeroshot.train.jsonl"
    _write(zs, ["person"])
    assert list(T.read_transformed([str(zs)], FNS, set())[0]["output"]["entities"]) == ["Person"]


def test_a_passthrough_name_the_config_does_not_load_is_refused():
    cfg = {"data": {"corpora": ["data/nuner_full"], "labels_passthrough": ["nuner_ful"]}}
    with pytest.raises(SystemExit, match="nuner_ful"):
        T.labels_passthrough(cfg)


EB25B = Path(__file__).resolve().parent.parent / "tools" / "train" / "config" / "base" / "eb25b.yaml"
NUNER_TRAIN = Path(__file__).resolve().parent.parent / "data" / "nuner_full.train.jsonl"
GLINER_TRAIN = Path(__file__).resolve().parent.parent / "data" / "gliner_multilingual.train.jsonl"


def _eb25b():
    import yaml
    return yaml.safe_load(EB25B.read_text(encoding="utf-8"))


def test_eb25b_passthrough_is_nuner_only_and_train_only():
    cfg = _eb25b()
    data = cfg["data"]
    assert cfg["labels_file"] == "labels/unified-full-v4.yaml"
    assert "data/nuner_full" in data["corpora"]
    assert data["labels_passthrough"] == ["nuner_full"]
    assert "nuner_full" in data["train_only"]
    assert T.labels_passthrough(cfg) == {"nuner_full"}


def test_eb25b_keeps_nuner_out_of_val_and_test(monkeypatch):
    cfg = _eb25b()
    data = cfg["data"]
    monkeypatch.setattr(T, "_fetch_if_missing", lambda p: None)
    train_only = set(data["train_only"])
    train = T._split_files(data["corpora"], "train", train_only)
    val = T._split_files(data["corpora"], "val", train_only)
    test = T._split_files(data["corpora"], "test", train_only)
    assert "data/nuner_full.train.jsonl" in train
    assert not any("nuner_full" in p for p in val)
    assert not any("nuner_full" in p for p in test)


@pytest.mark.skipif(not (NUNER_TRAIN.is_file() and GLINER_TRAIN.is_file()),
                    reason="nuner_full or gliner_multilingual train JSONL absent")
def test_eb25b_real_records_keep_nuner_raw_and_map_the_taxonomy(tmp_path):
    cfg = _eb25b()
    fns = T._category_fns(T.load_labels_cfg(cfg, str(EB25B)))
    passthrough = T.labels_passthrough(cfg)
    nuner_line = NUNER_TRAIN.read_text(encoding="utf-8").splitlines()[4]
    gliner_line = GLINER_TRAIN.read_text(encoding="utf-8").splitlines()[0]
    nuner_raw = json.loads(nuner_line)
    gliner_raw = json.loads(gliner_line)
    assert list(nuner_raw["output"]["entities"]) == ["kitchen utensil", "action"]
    assert list(gliner_raw["output"]["entities"]) == ["organization"]

    nuner_path = tmp_path / "nuner_full.train.jsonl"
    gliner_path = tmp_path / "gliner_multilingual.train.jsonl"
    nuner_path.write_text(nuner_line + "\n", encoding="utf-8")
    gliner_path.write_text(gliner_line + "\n", encoding="utf-8")

    mixed = T.read_transformed([str(nuner_path), str(gliner_path)], fns, passthrough)
    assert list(mixed[0]["output"]["entities"]) == ["kitchen utensil", "action"]
    assert list(mixed[0]["output"]["entity_descriptions"]) == ["kitchen utensil", "action"]
    assert list(mixed[1]["output"]["entities"]) == ["Organization"]

    mapped = T.read_transformed([str(nuner_path)], fns, set())
    assert list(mapped[0]["output"]["entities"]) == ["Kitchen_Utensil", "Action"]


NUNER_CONFIGS = [
    Path(__file__).resolve().parent.parent / "tools" / "train" / "config" / "ner" / name
    for name in (
        "nuner-full-eb24a.yaml",
        "nuner-full-eb25a.yaml",
        "nuner-full-eb25b.yaml",
    )
]
NUNER_VAL = Path(__file__).resolve().parent.parent / "data" / "nuner_full.val.jsonl"


@pytest.mark.parametrize("path", NUNER_CONFIGS, ids=[p.name for p in NUNER_CONFIGS])
def test_nuner_full_configs_declare_passthrough(path):
    import yaml
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert cfg["data"]["corpora"] == ["data/nuner_full"]
    assert cfg["data"]["labels_passthrough"] == ["nuner_full"]
    assert T.labels_passthrough(cfg) == {"nuner_full"}
    assert "labels_file" not in cfg


@pytest.mark.skipif(not NUNER_VAL.is_file(), reason="nuner_full val JSONL absent")
@pytest.mark.parametrize("path", NUNER_CONFIGS, ids=[p.name for p in NUNER_CONFIGS])
def test_nuner_full_configs_keep_real_val_labels_raw(path, tmp_path):
    import yaml
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    line = NUNER_VAL.read_text(encoding="utf-8").splitlines()[1]
    raw = json.loads(line)
    assert list(raw["output"]["entities"]) == ["activity/event", "experience"]

    nuner_path = tmp_path / "nuner_full.val.jsonl"
    nuner_path.write_text(line + "\n", encoding="utf-8")
    fns = T._category_fns(T.load_labels_cfg(cfg, str(path)))
    passthrough = T.labels_passthrough(cfg)
    loaded = (T.read_transformed([str(nuner_path)], fns, passthrough)
              if fns else T._read_records([str(nuner_path)]))
    assert list(loaded[0]["output"]["entities"]) == ["activity/event", "experience"]
    assert list(loaded[0]["output"]["entity_descriptions"]) == ["activity/event", "experience"]

    mapped_cfg = dict(cfg)
    mapped_cfg["labels_file"] = "labels/unified-full-v4.yaml"
    map_fns = T._category_fns(T.load_labels_cfg(mapped_cfg, str(path)))
    kept = T.read_transformed([str(nuner_path)], map_fns, T.labels_passthrough(mapped_cfg))
    rewritten = T.read_transformed([str(nuner_path)], map_fns, set())
    assert list(kept[0]["output"]["entities"]) == ["activity/event", "experience"]
    assert list(rewritten[0]["output"]["entities"]) == ["Activity_Event", "Experience"]
