"""The office audit must detect contaminated splits and missing supervision."""

import json
import xml.etree.ElementTree as ET
from collections import Counter

import pytest
import yaml

from gliner2.training.ace_document import require_ace_document
from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer
from tests.test_ace2005_mention_filter import _write_ldc_full_pair, parse_apf
from tools.data._split import dumps_record
from tools.data.audit_ace2005_documents import DEFAULT_CONFIG, LANGUAGES, SPLITS, audit


@pytest.fixture
def office(tmp_path):
    for code, language in LANGUAGES.items():
        for split in SPLITS:
            folder = tmp_path / language / "adj" / split
            folder.mkdir(parents=True)
            apf = _write_ldc_full_pair(folder)
            sgm = folder / "doc.sgm"
            text = sgm.read_text(encoding="utf-8")
            sgm.write_text(text.replace("</TEXT>", f" {code} {split}</TEXT>"), encoding="utf-8")
            row = parse_apf(apf, offsets=True, merge_event_mentions=True)
            path = tmp_path / f"ace2005_doc_{code}.{split}.jsonl"
            path.write_text(dumps_record(row) + "\n", encoding="utf-8")
    return tmp_path


def test_complete_reconstruction_and_coverage(office):
    tokenizer = build_tiny_tokenizer()
    report = audit(office, apf_root=office, tokenizer=tokenizer)
    assert report["status"] == "PASS"
    assert report["unique_documents"] == 9
    assert report["totals"]["multi_trigger_events"] == 9
    assert report["totals"]["training_uncovered_trigger_pairs"] == 0
    assert "Dallas" not in json.dumps(report, ensure_ascii=False)

    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg["labels_file"] = str(DEFAULT_CONFIG.parents[1] / cfg["labels_file"])
    cfg["training"].update(max_len=6, window_stride=6)
    path = office / "short.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    report = audit(office, path, tokenizer=tokenizer)
    assert report["status"] == "REVIEW"
    assert report["totals"]["training_uncovered_trigger_pairs"] == 9
    assert report["totals"]["training_uncovered_triggers"] == 0


def test_duplicate_documents_and_incorrect_offsets_fail(office):
    train = (office / "ace2005_doc_eng.train.jsonl").read_text(encoding="utf-8")
    (office / "ace2005_doc_zho.test.jsonl").write_text(train * 2, encoding="utf-8")
    row = json.loads(train)
    row["output"]["events"][0]["triggers"][0]["start"] += 1
    (office / "ace2005_doc_ara.val.jsonl").write_text(dumps_record(row) + "\n", encoding="utf-8")
    report = audit(office, apf_root=office)
    assert report["status"] == "FAIL"
    assert any("duplicate of ace2005_doc_eng.train.jsonl:1" in e for e in report["errors"])
    assert any("inconsistent ACE document span" in e for e in report["errors"])
    assert any("absent from the splits" in e for e in report["errors"])


def test_missing_inputs_never_pass(tmp_path):
    report = audit(tmp_path)
    assert report["status"] == "FAIL"
    assert len(report["errors"]) == 9


def test_displaced_offsets_recover_the_same_document(tmp_path):
    apf = _write_ldc_full_pair(tmp_path)
    expected = parse_apf(apf, offsets=True, merge_event_mentions=True)
    tree = ET.parse(apf)
    for path in (".//anchor", ".//entity_mention[@ID='E1-3']/head", ".//timex2_mention/extent"):
        tree.find(f"{path}/charseq").attrib.update(START="9999", END="10005")
    tree.write(apf, encoding="utf-8")

    stats = Counter()
    row = json.loads(dumps_record(parse_apf(apf, offsets=True, merge_event_mentions=True, stats=stats)))
    require_ace_document(row, apf.name)
    assert row == expected
    assert stats["offsets_kept_as_string"] == 0
    assert parse_apf(apf, offsets=True)["output"]["events"][0]["triggers"] == ["met"]


@pytest.mark.parametrize("scope", ["extent", "ldc_scope"])
def test_repeated_trigger_uses_annotated_context(tmp_path, scope):
    apf = _write_ldc_full_pair(tmp_path)
    sgm = tmp_path / "doc.sgm"
    sgm.write_text(sgm.read_text(encoding="utf-8").replace("works for", "met up at"), encoding="utf-8")
    tree = ET.parse(apf)
    mention = tree.find(".//event_mention")
    mention.find("anchor/charseq").attrib.update(START="9999", END="10001")
    ET.SubElement(ET.SubElement(mention, scope), "charseq").text = "He met Mary Lee"
    tree.write(apf, encoding="utf-8")
    row = parse_apf(apf, offsets=True, merge_event_mentions=True)
    trigger, = row["output"]["events"][0]["triggers"]
    assert trigger["start"] == row["input"].rindex("met") != row["input"].index("met")


@pytest.mark.parametrize("start", [19, 23])
def test_trigger_after_decoded_or_literal_sgml_escape(tmp_path, start):
    (tmp_path / "doc.sgm").write_text("<TEXT>AT&amp;T met Smith. He met Mary.</TEXT>", encoding="utf-8")
    apf = tmp_path / "doc.apf.xml"
    apf.write_text(
        '<document><event ID="EV1" TYPE="Contact"><event_mention ID="EV1-1">'
        f'<anchor><charseq START="{start}" END="{start + 2}">met</charseq></anchor>'
        '</event_mention></event></document>', encoding="utf-8",
    )
    row = parse_apf(apf, offsets=True, merge_event_mentions=True)
    assert row["output"]["events"][0]["triggers"] == [{"text": "met", "start": 19, "end": 22}]


def test_ambiguous_trigger_stops_conversion_and_is_reported(office):
    apf = office / "English/adj/train/doc.apf.xml"
    tree = ET.parse(apf)
    anchor = tree.find(".//anchor/charseq")
    anchor.text = "Smith"
    anchor.attrib.update(START="9999", END="10003")
    tree.write(apf, encoding="utf-8")
    with pytest.raises(ValueError, match="doc.apf.xml: unresolved ACE trigger EV1-1"):
        parse_apf(apf, offsets=True, merge_event_mentions=True)
    report = audit(office, apf_root=office)
    assert report["status"] == "FAIL"
    assert any("EV1-1" in e and "START=9999" in e for e in report["errors"])
    assert report["totals"]["documents"] == 9
