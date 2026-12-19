"""Russian converters keep a gold span as a slice of the cleaned text."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))

from convert_collection3 import records_from_lines  # noqa: E402
from convert_factrueval import convert_document as convert_fact, outer_char_span  # noqa: E402
from convert_nerel import convert_document as convert_nerel  # noqa: E402
from convert_runne import convert_doc as convert_runne  # noqa: E402


def test_nerel_drops_a_discontinuous_span_and_keeps_the_relation_surfaces():
    text = "США и Украину"
    ann = (
        "T1\tCOUNTRY 0 3\tСША\n"
        "T2\tCOUNTRY 6 13\tУкраину\n"
        "T3\tPERSON 0 3;6 13\tСША Украину\n"
        "R1\tHEADQUARTERED_IN Arg1:T1 Arg2:T2\n"
        "R2\tAGENT Arg1:T3 Arg2:T1\n"
    )
    stats = Counter()
    rec = convert_nerel(text, ann, stats)
    assert stats["discontinuous"] == 1
    assert "PERSON" not in rec["output"]["entities"]
    usa = rec["output"]["entities"]["COUNTRY"][0]
    assert usa == {"text": "США", "start": 0, "end": 3}
    assert rec["input"][usa["start"]:usa["end"]] == "США"
    assert rec["output"]["relations"] == [
        {"HEADQUARTERED_IN": {"head": "США", "tail": "Украину"}}
    ]
    assert isinstance(rec["output"]["relations"][0]["HEADQUARTERED_IN"]["head"], str)


def test_runne_end_is_inclusive():
    text = "Аб"
    rec = convert_runne(
        {"id": "1", "sentences": text, "ners": [[0, 0, "PERSON"], [0, 1, "ORGANIZATION"]]},
        Counter(),
    )
    person = rec["output"]["entities"]["PERSON"][0]
    org = rec["output"]["entities"]["ORGANIZATION"][0]
    assert person == {"text": "А", "start": 0, "end": 1}
    assert org["text"] == "Аб"
    assert rec["input"][person["start"]:person["end"]] == "А"
    assert rec["input"][org["start"]:org["end"]] == text


def test_factrueval_keeps_a_space_gap_and_drops_a_letter_in_the_gap():
    text = "Иван Иванов и ИванXПетров"
    assert outer_char_span(text, [(0, 4), (5, 11)]) == (0, 11)
    assert text[0:11] == "Иван Иванов"
    assert outer_char_span(text, [(14, 18), (19, 25)]) is None
    spans = "\n".join([
        "1 name 0 4 0 1",
        "2 surname 5 6 0 1",
        "3 name 14 4 0 1",
        "4 surname 19 6 0 1",
    ])
    objects = "10 Person 1 2\n11 Person 3 4\n"
    stats = Counter()
    rec = convert_fact(text, spans, objects, "", "", stats)
    assert stats["mention_gap_dropped"] == 1
    assert stats["mention_kept"] == 1
    kept = rec["output"]["entities"]["Person"]
    assert kept == [{"text": "Иван Иванов", "start": 0, "end": 11}]
    assert rec["input"][kept[0]["start"]:kept[0]["end"]] == "Иван Иванов"


def test_factrueval_uses_only_unique_unambiguous_placed_mentions():
    stats = Counter()
    rec = convert_fact(
        "…Иван он Иван",
        "1 name 1 4\n2 pronoun 6 2\n3 name 9 4",
        "10 Person 1\n11 Person 2\n12 Person 3\n13 Person 1 3",
        "20 10 11 12 12 13\n\n21 11",
        "", stats,
    )
    assert rec["input"] == "...Иван он Иван"
    assert rec["coref_clusters"] == [[{"text": "Иван", "start": 3, "end": 7},
                                      {"text": "Иван", "start": 11, "end": 15}]]
    assert stats["coref_unplaced"] == stats["coref_duplicate"] == 1
    assert stats["coref_ambiguous"] == 2
    assert len(rec["output"]["entities"]["Person"]) == 3


def test_collection3_skips_docstart_and_joins_a_bio_run():
    lines = [
        "<DOCSTART>",
        "",
        "Д\tB-PER",
        ".\tI-PER",
        "Медведев\tI-PER",
        "сказал\tO",
        "",
        "нет\tO",
        "",
    ]
    recs = records_from_lines(lines, Counter())
    assert len(recs) == 1
    rec = recs[0]
    assert rec["input"] == "Д . Медведев сказал"
    assert "<DOCSTART>" not in rec["input"]
    span = rec["output"]["entities"]["PER"][0]
    assert span == {"text": "Д . Медведев", "start": 0, "end": len("Д . Медведев")}
    assert rec["input"][span["start"]:span["end"]] == "Д . Медведев"
