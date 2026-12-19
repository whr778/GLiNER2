"""The office audit must detect contaminated splits and missing supervision."""

import json

import pytest
import yaml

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
