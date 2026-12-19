"""End-to-end source-offset scans must not publish ambiguous ACE documents."""

import json
import sys
import xml.etree.ElementTree as ET

import pytest

from tests.test_ace2005_mention_filter import _write_ldc_full_pair
from tools.data import convert_ace2005 as ace
from tools.data.audit_ace2005_documents import LANGUAGES, audit, check_record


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


def _arabic_pair(folder, shift, anchors):
    """Repeated surfaces after whitespace, inside a word and on a single character."""
    folder.mkdir(exist_ok=True)
    text = "  بغداد هو وهو ه ثم هو والقاهرة دمشق  "
    (folder / "doc.sgm").write_text(f"<TEXT>{text}</TEXT>", encoding="utf-8")
    doc = ET.Element("document")
    entity = ET.SubElement(doc, "entity", ID="E1", TYPE="PER")
    targets = [("هو", text.index("هو")), ("هو", text.index("وهو") + 1), ("ه", text.index(" ه ثم") + 1)]
    mentions = [(word, start - shift) for word, start in targets]
    for word, delta in zip(("بغداد", "القاهرة", "دمشق"), anchors):
        mentions.append((word, text.index(word) - delta))
    for i, (word, start) in enumerate(mentions):
        mention = ET.SubElement(entity, "entity_mention", ID=f"M{i}", TYPE="PRO")
        for tag in ("head", "extent"):
            ET.SubElement(ET.SubElement(mention, tag), "charseq",
                          START=str(start), END=str(start + len(word) - 1)).text = word
    relation = ET.SubElement(ET.SubElement(doc, "relation", TYPE="PHYS"), "relation_mention")
    ET.SubElement(relation, "relation_mention_argument", ROLE="Arg-1", REFID="M0")
    ET.SubElement(relation, "relation_mention_argument", ROLE="Arg-2", REFID="M2")
    event = ET.SubElement(ET.SubElement(doc, "event", ID="EV1", TYPE="Contact"), "event_mention")
    ET.SubElement(event, "anchor").append(entity[1].find("head/charseq"))
    ET.SubElement(event, "event_mention_argument", ROLE="Entity", REFID="M2")
    apf = folder / "doc.apf.xml"
    ET.ElementTree(doc).write(apf, encoding="utf-8")
    return apf


@pytest.mark.parametrize("delta", [1, -1])
def test_apf_shift_before_trimming_matches_unshifted_document(tmp_path, run, delta):
    apf = _arabic_pair(tmp_path / "adj", 0, (0, 0))
    expected = ace.parse_apf(apf, offsets=True, merge_event_mentions=True)
    code, output = run("audit")
    assert code == 0 and json.loads(output)["findings"] == []

    _arabic_pair(tmp_path / "adj", delta, (delta, delta))
    code, output = run("diagnose")
    before = json.loads(output)
    assert code == 1 and before["corrected"] == 0
    assert "بغداد" not in output and "هو" not in output
    code, output = run("audit")
    audit = json.loads(output)
    assert code == 0 and audit["corrected"] == 4
    assert audit["boundaries"]["annotations"] == 0
    assert audit["apf_plus_one"] == (4 if delta == 1 else 0)
    assert audit["apf_minus_one"] == (4 if delta == -1 else 0)
    issues = audit["findings"][0]["issues"]
    assert all(i["apf_shift"] == delta and i["apf_votes"][str(delta)] == 2 for i in issues)
    if delta == 1:
        assert [i["projected"] for i in issues[:3]] == [[6, 7], [9, 11], None]
    out = tmp_path / "corrected.jsonl"
    code, output = run("correct", "--out", out, "--no-stratify")
    assert code == 0 and json.loads(output)["findings"] == audit["findings"]
    assert json.loads(out.read_text(encoding="utf-8")) == expected


@pytest.mark.parametrize("anchors", [(1,), (1, 0, 1), (1, 1, -1)])
def test_duplicate_or_conflicting_apf_evidence_fails_closed(tmp_path, run, anchors):
    _arabic_pair(tmp_path / "adj", 1, anchors)
    code, output = run("audit")
    report = json.loads(output)
    assert code == 1 and report["apf_plus_one"] == 0
    first = report["findings"][0]["issues"][0]
    assert first["apf_votes"]["1"] == anchors.count(1)
    assert first["correction"] is None
    if anchors == (1, 0, 1):
        assert report["boundaries"]["plus_one_neighbors"] == {"1,1/0,0": 4}


def test_apf_consensus_cannot_move_a_nonmatching_surface(tmp_path, run):
    _arabic_pair(tmp_path / "adj", 2, (1, 1))
    code, output = run("audit")
    first = json.loads(output)["findings"][0]["issues"][0]
    assert code == 1 and first["apf_votes"]["1"] == 2
    assert first["correction"] is None


def test_local_plus_one_with_distant_zero_matches_unshifted_control(tmp_path, run):
    apf = _arabic_pair(tmp_path / "adj", 0, (0, 0, 0))
    expected = ace.parse_apf(apf, offsets=True, merge_event_mentions=True)
    _arabic_pair(tmp_path / "adj", 1, (1, 1, 0))
    sgm = apf.with_name("doc.sgm")
    original = apf.read_bytes(), sgm.read_bytes()
    path = tmp_path / "diagnose.json"
    code, output = run("diagnose", "--report", path)
    report = json.loads(path.read_text(encoding="utf-8"))
    assert code == 1 and report["corrected"] == 0 and report["unresolved"] == 6
    counts = report["boundaries"]
    assert json.loads(output.split("Boundaries: ")[1]) == counts
    assert counts["annotations"] == 4
    assert counts["source_matches"] == counts["corroborated"] == {"1,1": 4}
    assert counts["projected_matches"] == {"0,1": 1, "1,1": 2, "unavailable": 1}
    assert all("boundary" not in i for i in report["findings"][0]["issues"] if not i.get("apf"))
    code, output = run("audit")
    audit = json.loads(output)
    assert code == 0 and audit["unresolved"] == 0
    assert audit["corrected"] == audit["apf_plus_one"] == audit["local_plus_one"] == 4
    assert audit["cluster_end"] == 0
    assert not list(tmp_path.glob("*.jsonl"))
    out = tmp_path / "out.jsonl"
    code, output = run("correct", "--out", out, "--no-stratify")
    assert code == 0 and json.loads(output)["findings"] == audit["findings"]
    assert json.loads(out.read_text(encoding="utf-8")) == expected
    assert ace.parse_apf(apf, offsets=True, merge_event_mentions=True) == expected
    assert original == (apf.read_bytes(), sgm.read_bytes())
    for sensitive in ("هو", "بغداد", "M0", "doc.sgm", str(tmp_path)):
        assert sensitive not in output + path.read_text(encoding="utf-8")


def test_local_plus_one_cannot_leave_the_resolved_extent(tmp_path, run):
    apf = _arabic_pair(tmp_path / "adj", 1, (1, 1, 0))
    tree = ET.parse(apf)
    scope = tree.find(".//entity_mention[@ID='M0']/extent/charseq")
    scope.text = "دمشق"
    scope.attrib.update(START="32", END="35")
    tree.write(apf, encoding="utf-8")
    code, output = run("audit")
    first = json.loads(output)["findings"][0]["issues"][0]
    assert code == 1 and first["boundary"]["corroborated"]
    assert first["correction"] is None


def test_local_agreement_does_not_choose_between_two_source_matches(tmp_path, run):
    apf = _arabic_pair(tmp_path / "adj", 1, (1, 1, 0))
    sgm = apf.with_name("doc.sgm")
    sgm.write_text(sgm.read_text(encoding="utf-8").replace("وهو ه", "وهه ه"), encoding="utf-8")
    code, output = run("correct", "--out", tmp_path / "out.jsonl")
    issue = json.loads(output)["findings"][0]["issues"][2]
    assert issue["boundary"]["source_matches"] == [[-1, -1], [1, 1]]
    assert issue["boundary"]["corroborated"] and issue["correction"] is None
    assert code == 1 and not list(tmp_path.glob("*.jsonl"))


def test_combining_mark_composed_into_base_is_not_a_verbatim_match(tmp_path, run):
    apf = _arabic_pair(tmp_path / "adj", 0, (0, 0, 0))
    sgm = apf.with_name("doc.sgm")
    text = sgm.read_text(encoding="utf-8").replace("هو وهو", "هو\u0654 وهو")
    sgm.write_text(text, encoding="utf-8")
    code, output = run("audit")
    first = json.loads(output)["findings"][0]["issues"][0]
    assert first["boundary"]["source"] == "exact" and first["boundary"]["split_end"]
    assert first["boundary"]["projected"] == "marks_only"
    assert code == 1 and first["correction"] is None


def test_boundary_probe_distinguishes_combining_mark_from_offset_error(tmp_path, run):
    apf = _arabic_pair(tmp_path / "adj", 0, (0, 0, 0))
    sgm = apf.with_name("doc.sgm")
    text = sgm.read_text(encoding="utf-8").replace("هو وهو", "هو\u064e وهو")
    sgm.write_text(text, encoding="utf-8")
    code, output = run("diagnose")
    report = json.loads(output)
    assert code == 1 and report["boundaries"]["split_end"] == 1
    first = report["findings"][0]["issues"][0]["boundary"]
    assert first["source"] == "exact" and first["source_matches"] == [[0, 0]]
    assert first["projected"] == "marks_only" and first["projected_matches"] == [[0, -1]]
    assert first["split_end"] and not first["split_start"]
    assert first["left"] == [0, 0] and first["right"] == [1, 1]
    assert not first["corroborated"]
    code, output = run("audit")
    report = json.loads(output)
    assert code == 1 and report["corrected"] == report["cluster_end"] == 1
    assert report["boundaries"]["plus_one_neighbors"] == {"0,0/1,1": 3}


@pytest.mark.parametrize("marks", ["\u064e", "\u064e\u0651"])
def test_preserve_source_end_without_removing_marks_from_input(tmp_path, run, marks):
    apf = _arabic_pair(tmp_path / "adj", 0, (0, 0, 0))
    sgm = apf.with_name("doc.sgm")
    text = sgm.read_text(encoding="utf-8").replace("هو وهو", f"هو{marks} وهو")
    sgm.write_text(text, encoding="utf-8")
    tree = ET.parse(apf)
    for cs in tree.iter("charseq"):
        if int(cs.get("START")) > 9:
            for key in ("START", "END"):
                cs.set(key, str(int(cs.get(key)) + len(marks)))
    tree.write(apf, encoding="utf-8")
    out = tmp_path / "out.jsonl"
    code, output = run("correct", "--out", out, "--no-stratify")
    report = json.loads(output)
    assert code == 0 and report["corrected"] == report["cluster_end"] == 1
    assert report["apf_plus_one"] == 0
    row = json.loads(out.read_text(encoding="utf-8"))
    check_record(row)
    assert row["input"][6:8 + len(marks)] == "هو" + marks
    expected = dict(text="هو", start=6, end=8)
    assert row["_relation_mentions"][0]["head"] == expected
    assert expected in row["coref_clusters"][0]
    assert row == ace.parse_apf(apf, offsets=True, merge_event_mentions=True)


@pytest.mark.parametrize("endpoint,value,expected", [("START", "11", "1,0"), ("END", "12", "0,1")])
def test_diagnose_independent_source_endpoints(tmp_path, run, endpoint, value, expected):
    apf = _arabic_pair(tmp_path / "adj", 0, (0, 0, 0))
    tree = ET.parse(apf)
    for cs in tree.findall(".//entity_mention[@ID='M1']/*/charseq"):
        cs.set(endpoint, value)
    tree.write(apf, encoding="utf-8")
    code, output = run("diagnose")
    counts = json.loads(output)["boundaries"]
    assert code == 1 and counts["source_matches"] == counts["projected_matches"] == {expected: 1}
    assert counts["corroborated"] == {}


def _document(folder, suffix):
    folder.mkdir(parents=True)
    apf = _write_ldc_full_pair(folder)
    sgm = folder / "doc.sgm"
    text = sgm.read_text(encoding="utf-8").replace("</TEXT>", f" {suffix}</TEXT>")
    sgm.write_text(text, encoding="utf-8")
    return apf


def test_quarantine_preview_and_build_match_across_languages(tmp_path, run):
    for code, language in LANGUAGES.items():
        for i in range(3):
            _document(tmp_path / language / "adj" / str(i), f"{code} {i}")
    apf = _document(tmp_path / "Arabic/adj/bad", "invalid document")
    tree = ET.parse(apf)
    tree.find(".//relation_mention_argument").set("REFID", "missing")
    tree.find(".//relation").set("TYPE", "PHYS")
    tree.write(apf, encoding="utf-8")
    original = apf.read_bytes()
    out = tmp_path / "data/ace2005_doc.jsonl"
    assert run("correct", "--out", out)[0] == 1
    code, output = run("audit", "--quarantine-invalid")
    preview = json.loads(output)
    assert code == 0 and preview["status"] == "QUARANTINED"
    assert not out.parent.exists()
    q = preview["quarantine"]
    assert q["excluded"] == preview["failed_documents"] == 1
    assert q["unique_documents"] == q["retained"] == 9
    assert q["within_split_duplicates"] == q["cross_split_duplicates"] == 0
    assert q["splits"] == {"train": 3, "val": 3, "test": 3}
    arabic = q["languages"]["ara"]
    assert arabic["ordinals"] == [preview["findings"][0]["document"]]
    assert arabic["lost_labels"] == q["lost_labels"] == ["relation:PHYS"]
    assert arabic["excluded_annotations"] == dict(
        entities=10, relations=1, coref_clusters=5, coref_pairs=6, events=2, triggers=3, arguments=7,
    )
    report = tmp_path / "quarantine.json"
    code, output = run("correct", "--quarantine-invalid", "--out", out, "--report", report)
    assert code == 0 and json.loads(output.split("Quarantine: ")[1]) == q
    assert json.loads(report.read_text(encoding="utf-8"))["quarantine"] == q
    assert apf.read_bytes() == original
    assert len(list(out.parent.glob("*.jsonl"))) == 9
    assert audit(out.parent, apf_root=tmp_path)["status"] == "FAIL"
    checked = audit(out.parent, apf_root=tmp_path, quarantine_invalid=True)
    assert checked["status"] == "PASS" and checked["unique_documents"] == 9
    assert checked["quarantined_documents"] == {"Arabic": 1}
    for code, info in q["languages"].items():
        for split, count in info["splits"].items():
            assert checked["files"][f"ace2005_doc_{code}.{split}.jsonl"]["documents"] == count == 1


def test_quarantine_fails_on_unreadable_or_entirely_invalid_input(tmp_path, run):
    out = tmp_path / "out.jsonl"
    out.write_text("unchanged", encoding="utf-8")
    args = ("--quarantine-invalid", "--no-stratify", "--out", out)
    _source(tmp_path / "adj/bad", disagree=True)
    code, output = run("correct", *args)
    assert code == 1 and json.loads(output)["quarantine"]["empty_languages"] == ["single"]
    _document(tmp_path / "adj/good", "valid")
    apf = _document(tmp_path / "adj/broken", "unreadable")
    apf.write_text("<broken>", encoding="utf-8")
    code, output = run("correct", *args)
    assert code == 1 and json.loads(output)["quarantine"]["unquarantinable"] == 1
    assert out.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize("index,field", [(0, "within_split_duplicates"), (1, "cross_split_duplicates")])
def test_quarantine_blocks_aggregate_duplicates_before_writing(tmp_path, run, index, field):
    for language in ("English", "Chinese"):
        for i in range(3):
            suffix = f"{language} {i}"
            if language == "Chinese" and i == 0:
                suffix = f"ENGLISH  {index}"
            _document(tmp_path / language / "adj" / str(i), suffix)
    out = tmp_path / "data/ace2005_doc.jsonl"
    code, output = run("correct", "--quarantine-invalid", "--out", out)
    report = json.loads(output)
    assert code == 1 and report["status"] == "FAIL"
    assert report["quarantine"][field] == 1
    assert not out.parent.exists()
