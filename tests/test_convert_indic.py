"""Indic converters keep source tags and character offsets on fixture rows."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

_DATA = Path(__file__).resolve().parents[1] / "tools" / "data"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DATA / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bio = _load("convert_hf_token_ner")
indee = _load("convert_indee")
split = _load("_split")


def _written(rec):
    return json.loads(split.dumps_record(rec))


def test_bio_offset_keeps_the_source_tag_and_the_gap():
    rec = bio.bio_offset_record(
        ["राम", "दिल्ली", "गया"],
        ["B-PER", "B-LOC", "O"],
    )
    written = _written(rec)
    assert written["input"] == "राम दिल्ली गया"
    assert written["output"]["entities"]["PER"][0] == {"text": "राम", "start": 0, "end": 3}
    assert written["output"]["entities"]["LOC"][0] == {"text": "दिल्ली", "start": 4, "end": 10}
    assert "ORG" not in written["output"]["entities"]


def test_bio_offset_joins_a_continued_span():
    rec = bio.bio_offset_record(
        ["नई", "दिल्ली", "में"],
        ["B-LOC", "I-LOC", "O"],
    )
    written = _written(rec)
    span = written["output"]["entities"]["LOC"][0]
    assert span["text"] == "नई दिल्ली"
    assert written["input"][span["start"]:span["end"]] == span["text"]


def test_bio_offset_drops_a_row_with_no_entity():
    assert bio.bio_offset_record(["एक", "वाक्य"], ["O", "O"]) is None


def test_indee_trigger_excludes_the_linked_argument_and_the_coref():
    xml = """<DOCUMENT>
      <P>
        <NATURAL_EVENT ID="0" TYPE="COLD_WAVE">
          <W> पछुआ </W><W> हवा </W>
        </NATURAL_EVENT>
        <W> से </W>
        <AFTER_EFFECTS-ARG ID="2">
          <LINK EVENT_ARG="0" TYPE_REL="EVENT_ARG"/>
          <W> पारा </W><W> गिरा </W>
        </AFTER_EFFECTS-ARG>
      </P>
      <P>
        <NATURAL_EVENT ID="1" TYPE="COLD_WAVE">
          <EVENT-COREF-LINK EVENT_ID="0"/>
          <W> कोल्ड </W>
        </NATURAL_EVENT>
        <PLACE-ARG ID="9">
          <W> गया </W>
        </PLACE-ARG>
      </P>
    </DOCUMENT>"""
    rec = indee.document_to_record(xml, Counter())
    written = _written(rec)
    text = written["input"]
    events = written["output"]["events"]
    assert [ev["event_type"] for ev in events] == [
        "NATURAL_EVENT:COLD_WAVE",
        "NATURAL_EVENT:COLD_WAVE",
    ]
    trigger = events[0]["triggers"][0]
    assert trigger["text"] == " पछुआ  हवा "
    assert text[trigger["start"]:trigger["end"]] == trigger["text"]
    arg = events[0]["arguments"][0]
    assert arg["role"] == "AFTER_EFFECTS-ARG"
    assert arg["entity"]["text"] == " पारा  गिरा "
    assert text[arg["entity"]["start"]:arg["entity"]["end"]] == arg["entity"]["text"]
    assert "पारा" not in events[0]["triggers"][0]["text"]
    assert events[1]["triggers"][0]["text"] == " कोल्ड "
    assert events[1]["arguments"] == []
