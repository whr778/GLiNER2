"""End-to-end source-offset scans must not publish ambiguous ACE documents."""

import json
import sys
import xml.etree.ElementTree as ET

import pytest

from tests.test_ace2005_mention_filter import _write_ldc_full_pair
from tools.data import convert_ace2005 as ace
from tools.data.audit_ace2005_documents import check_record


def _source(folder, *, disagree=False):
    folder.mkdir(parents=True)
    apf = _write_ldc_full_pair(folder)
    tree = ET.parse(apf)
    tree.find(".//relation_mention_argument").set("REFID", "E1-3")
    tree.write(apf, encoding="utf-8")
    sgm = folder / "doc.sgm"
    text = sgm.read_text(encoding="utf-8").replace("works", "did")
    if disagree:
        text = text.replace("Smith attacked", "Smith reattacked")
    sgm.write_text(text, encoding="utf-8")
    return apf


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    def invoke(mode, *extra):
        argv = ["convert_ace2005.py", "--input", str(tmp_path), "--offset-mode", mode, *map(str, extra)]
        monkeypatch.setattr(sys, "argv", argv)
        code = ace.main()
        captured = capsys.readouterr()
        for sensitive in ("Smith", "John", "doc.apf.xml", "E1-3", str(tmp_path), "Arabic"):
            assert sensitive not in captured.out + captured.err
        return code, captured.out

    return invoke


def test_diagnose_audit_and_correct_roundtrip(tmp_path, run):
    apf = _source(tmp_path / "Arabic/nw/adj")
    for other in ("fp1", "fp2"):
        _source(tmp_path / "Arabic/nw" / other, disagree=True)
    original = apf.read_bytes()
    code, output = run("diagnose")
    report = json.loads(output)
    assert code == 1 and report["documents"] == 1
    assert report["corrected"] == 0
    entity, relation, argument = report["findings"][0]["issues"]
    assert (entity["kind"], relation["kind"], argument["kind"]) == (
        "entity", "relation_endpoints", "argument",
    )
    assert entity["apf"] == [149, 153]
    assert entity["projected"] == [121, 126]
    assert entity["occurrences"] == 2
    assert entity["nearest_shifts"] == [-2, -78]
    assert not entity["applied"]

    report_path = tmp_path / "audit.json"
    code, output = run("audit", "--report", report_path)
    assert code == 0 and "PASS" in output
    audit = json.loads(report_path.read_text(encoding="utf-8"))
    assert audit["corrected"] == 1 and audit["unresolved"] == 0
    assert audit["verified_spans"] == dict(entities=10, relations=1, coref=10, triggers=3, arguments=7)
    assert not list(tmp_path.glob("*.jsonl"))

    out = tmp_path / "converted.jsonl"
    code, output = run("correct", "--out", out, "--no-stratify")
    assert code == 0 and json.loads(output)["findings"] == audit["findings"]
    row = json.loads(out.read_text(encoding="utf-8"))
    check_record(row)
    assert row == ace.parse_apf(apf, offsets=True, merge_event_mentions=True)
    expected = dict(text="Smith", start=119, end=124)
    assert row["input"].rindex("Smith") == expected["start"]
    assert row["_relation_mentions"][0]["head"] == expected
    assert row["output"]["events"][1]["arguments"][0]["entity"] == expected
    assert any(expected in cluster for cluster in row["coref_clusters"])
    assert apf.read_bytes() == original


def test_failed_scan_collects_all_documents_and_preserves_outputs(tmp_path, run):
    _source(tmp_path / "adj/a", disagree=True)
    apf = _write_ldc_full_pair(tmp_path / "adj")
    tree = ET.parse(apf)
    tree.find(".//entity_mention[@ID='E3-1']").attrib.pop("ID")
    tree.find(".//event_mention_argument").attrib.pop("ROLE")
    tree.write(apf, encoding="utf-8")
    _source(tmp_path / "adj/z")
    old = tmp_path / "out.train.jsonl"
    old.write_text("unchanged", encoding="utf-8")
    code, output = run("correct", "--out", tmp_path / "out.jsonl")
    report = json.loads(output)
    assert code == 1 and report["status"] == "FAIL"
    assert report["documents"] == 3 and report["failed_documents"] == 2
    assert report["verified_spans"]["triggers"] == 3
    bad, malformed, valid = report["findings"]
    assert bad["issues"][0]["nearest_shifts"] == [-2, -78]
    assert bad["issues"][0]["correction"] is None
    assert {i["kind"] for i in malformed["issues"]} == {"entity_id", "argument_role"}
    assert valid["issues"][0]["applied"]
    assert list(tmp_path.glob("*.jsonl")) == [old]
    assert old.read_text(encoding="utf-8") == "unchanged"


def test_empty_and_broken_sources_never_pass(tmp_path, run):
    code, output = run("audit")
    assert code == 1 and json.loads(output)["documents"] == 0
    apf = _source(tmp_path / "adj")
    apf.write_text("<broken>", encoding="utf-8")
    code, output = run("audit")
    assert code == 1 and json.loads(output)["failed_documents"] == 1
