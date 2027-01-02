"""Non-converter JSONL writers emit normalized UTF-8 JSONL through dumps_record."""
import json

from tools.data._split import dumps_record
from tools.data.vote_annotations import main as vote_main


def test_vote_annotations_writes_dumps_record(tmp_path, monkeypatch):
    rec = {
        "input": "foo\u00adbar",
        "output": {"events": [{"event_type": "Attack", "triggers": ["hit"], "arguments": []}]},
    }
    runs = []
    for name in ("a.jsonl", "b.jsonl"):
        path = tmp_path / name
        path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        runs.append(str(path))
    out = tmp_path / "voted.jsonl"
    monkeypatch.setattr(
        "sys.argv",
        ["vote_annotations.py", "--runs", *runs, "--out", str(out), "--min-votes", "2"],
    )
    vote_main()
    line = out.read_text(encoding="utf-8").splitlines()[0]
    assert "\u00ad" not in line
    voted = json.loads(line)
    assert voted["input"] == "foobar"
    assert voted["output"]["events"][0]["votes"] == 2
    assert line == dumps_record(voted)


def test_stamp_record_metadata_writes_dumps_record(tmp_path, monkeypatch):
    from tools.data import stamp_record_metadata as srm

    prefix = tmp_path / "corp"
    train = tmp_path / "corp.train.jsonl"
    rec = {
        "input": "dead\u00adcount\u2028five",
        "output": {"json_structures": [{"casualty_report": {"dead": "five"}}]},
    }
    train.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["stamp_record_metadata.py", str(prefix), "--no-backup"])
    assert srm.main() == 0
    lines = train.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "\u00ad" not in lines[0] and "\u2028" not in lines[0]
    written = json.loads(lines[0])
    assert written["input"] == "deadcount five"
    assert written["output"]["record_metadata"]["casualty_report"]["anchor"] == "dead"
    assert lines[0] == dumps_record(written)


def test_stamp_field_cardinality_writes_dumps_record(tmp_path):
    from tools.data import stamp_field_cardinality as sfc

    train = tmp_path / "corp.train.jsonl"
    rec = {
        "input": "quake\u00adreport\u2028five",
        "output": {
            "json_structures": [{"quake": {"place": "City", "size": "5.0"}}],
            "record_metadata": {"quake": {"mode": "natural", "anchor": "place"}},
        },
    }
    train.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    cards = sfc.observed_cardinality(train)
    stats = sfc.stamp(train, cards, apply=True)
    assert stats["records_stamped"] == 1
    lines = train.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "\u00ad" not in lines[0] and "\u2028" not in lines[0]
    written = json.loads(lines[0])
    assert written["input"] == "quakereport five"
    assert written["output"]["record_metadata"]["quake"]["fields"]["size"]["cardinality"] == "optional_one"
    assert lines[0] == dumps_record(written)


def test_build_english_casualty_candidates_writes_dumps_record(tmp_path, monkeypatch):
    from tools.data import build_english_casualty_candidates as becc

    src = tmp_path / "docee.val.jsonl"
    rec = {"input": "At least 5 people were killed in the bl\u00adast\u2028today."}
    src.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "cands.jsonl"
    monkeypatch.setattr(becc, "SOURCES", {str(src): "docee-val"})
    monkeypatch.setattr(
        "sys.argv",
        ["build_english_casualty_candidates.py", "--out", str(out), "--eval-only"],
    )
    becc.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "\u00ad" not in lines[0] and "\u2028" not in lines[0]
    written = json.loads(lines[0])
    assert written["input"] == "At least 5 people were killed in the blast today."
    assert lines[0] == dumps_record(written)


def test_adjudicate_absent_events_writes_dumps_record(tmp_path, monkeypatch):
    from tools.data import adjudicate_absent_events as aae

    class _FakeProvider:
        def complete_batch(self, items, id_path=None):
            return {item[0]: '{"occurs": false, "evidence": ""}' for item in items}

    row = {
        "id": "c-0",
        "corpus": "c",
        "event_type": "Attack",
        "text": "foo\u00adbar\u2028baz",
        "examples": ["hit"],
        "loose": False,
        "tight": False,
    }
    monkeypatch.setattr(aae, "OUT", tmp_path)
    monkeypatch.setattr(aae, "sample", lambda per_corpus, config: [row])
    monkeypatch.setattr(aae, "build_provider", lambda cfg: _FakeProvider())
    monkeypatch.setattr("sys.argv", ["adjudicate_absent_events.py", "--per-corpus", "1"])
    aae.main()
    lines = (tmp_path / "rows.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "\u00ad" not in lines[0] and "\u2028" not in lines[0]
    written = json.loads(lines[0])
    assert written["text"] == "foobar baz"
    assert lines[0] == dumps_record(written)


def test_screen_ccnews_candidates_writes_dumps_record(tmp_path, monkeypatch):
    from tools.data import screen_ccnews_candidates as scc

    class _FakeModel:
        def batch_extract(self, texts, schemas, batch_size=8, threshold=0.3):
            return [{"casualty_report": [{"dead": "5"}]} for _ in texts]

    src = tmp_path / "raw.jsonl"
    out = tmp_path / "screened.jsonl"
    src.write_text(
        json.dumps({"input": "At least 5 people were killed yest\u00aderday\u2028morning."}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(scc.AutoExtractor, "from_pretrained", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr("sys.argv", ["screen_ccnews_candidates.py", str(src), str(out), "cpu", "1"])
    scc.main()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert "\u00ad" not in lines[0] and "\u2028" not in lines[0]
    written = json.loads(lines[0])
    assert written["input"] == "At least 5 people were killed yesterday morning."
    assert lines[0] == dumps_record(written)
