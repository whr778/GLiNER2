"""Unit tests for the SciERC and BioRED converters' doc -> GLiNER2 logic (no network)."""

import importlib.util
import json
from pathlib import Path

import pytest

_DATA = Path(__file__).resolve().parents[1] / "tools" / "data"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DATA / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scierc = _load("convert_scierc")
biored = _load("convert_biored")


def test_scierc_flattens_tokens_endinclusive_ner_and_relations():
    doc = {
        "sentences": [["English", "is", "a", "language"], ["It", "uses", "nouns"]],
        "ner": [[[0, 0, "Material"]], [[6, 6, "OtherScientificTerm"]]],  # global idx: nouns=6
        "relations": [[], [[6, 6, 0, 0, "USED-FOR"]]],
    }
    rec = scierc.convert_doc(doc)
    assert rec["input"] == "English is a language It uses nouns"
    assert rec["output"]["entities"] == {"Material": ["English"], "OtherScientificTerm": ["nouns"]}
    assert rec["output"]["relations"] == [{"USED-FOR": {"head": "nouns", "tail": "English"}}]


def test_scierc_none_when_empty():
    assert scierc.convert_doc({"sentences": [], "ner": [], "relations": []}) is None


def test_scierc_uses_global_token_offsets_once_per_occurrence():
    doc = {"sentences": [["…", "a", "metric"], ["metric"]],
           "ner": [[[1, 2, "Metric"]]], "clusters": [[[1, 2], [3, 3], [3, 3]]]}
    rec = json.loads(scierc.dumps_record(scierc.convert_doc(doc)))
    assert rec["input"] == "... a metric metric"
    assert rec["coref_clusters"] == [[{"text": "a metric", "start": 4, "end": 12},
                                      {"text": "metric", "start": 13, "end": 19}]]


def test_scierc_restore_preserves_legacy_membership_and_refuses_label_drift(tmp_path):
    docs = [{"sentences": [[t, t]], "ner": [[[0, 0, "Task"]]], "clusters": [[[0, 0], [1, 1]]]}
            for t in ("one", "two", "three")]
    out = tmp_path / "scierc.jsonl"
    paths = list(scierc.derive_split_paths(out).values())
    for path, doc in zip(paths, docs):
        row = scierc.convert_doc(doc)
        del row["coref_clusters"]
        path.write_text(scierc.dumps_record(row) + "\n", encoding="utf-8")
    raw = "\n".join(json.dumps(doc, ensure_ascii=False) for doc in reversed(docs))
    with pytest.raises(ValueError, match="labels changed"):
        scierc.restore_coref(raw.replace('"Task"', '"Other"', 1), out)
    assert all("coref_clusters" not in p.read_text(encoding="utf-8") for p in paths)
    scierc.restore_coref(raw, out)
    for path, doc in zip(paths, docs):
        assert json.loads(path.read_text(encoding="utf-8")) == scierc.convert_doc(doc)


def test_biored_entities_and_identifier_linked_relations():
    doc = {
        "passages": [{"text": "Gene X causes disease Y.", "annotations": [
            {"infons": {"type": "GeneOrGeneProduct", "identifier": "G1"}, "text": "Gene X"},
            {"infons": {"type": "DiseaseOrPhenotypicFeature", "identifier": "D1"}, "text": "disease Y"},
        ]}],
        "relations": [
            {"infons": {"type": "Positive_Correlation", "entity1": "G1", "entity2": "D1"}},
            {"infons": {"type": "Association", "entity1": "G1", "entity2": "UNKNOWN"}},  # dangling -> skipped
        ],
    }
    rec = biored.convert_doc(doc)
    assert rec["output"]["entities"] == {
        "GeneOrGeneProduct": ["Gene X"], "DiseaseOrPhenotypicFeature": ["disease Y"]}
    assert rec["output"]["relations"] == [
        {"Positive_Correlation": {"head": "Gene X", "tail": "disease Y"}}]


def test_biored_none_without_entities():
    assert biored.convert_doc({"passages": [{"text": "x", "annotations": []}], "relations": []}) is None
