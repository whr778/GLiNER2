"""MEE stores a mention only when a slice of the joined tokens can be trusted."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))

from convert_mee import convert_row, place_mention  # noqa: E402


def _row(tokens, entities=None, triggers=None, arguments=None):
    return {
        "tokens": tokens,
        "entities": entities or {},
        "triggers": triggers or {},
        "arguments": arguments or [],
    }


def test_exact_offsets_are_a_slice_of_the_joined_tokens():
    stats = Counter()
    rec = convert_row(_row(
        ["His", "mother", "was", "born", "in", "Burgundy", "."],
        entities={"T1": {"type": "GEO", "start": "23", "end": "31", "text": "Burgundy"}},
        triggers={"T2": {"type": "Life_Be-Born", "start": "15", "end": "19", "text": "born"}},
    ), stats)
    text = rec["input"]
    geo = rec["output"]["entities"]["GEO"][0]
    trig = rec["output"]["events"][0]["triggers"][0]
    assert text[geo["start"]:geo["end"]] == geo["text"] == "Burgundy"
    assert text[trig["start"]:trig["end"]] == trig["text"] == "born"
    assert rec["output"]["events"][0]["event_type"] == "Life_Be-Born"


def test_a_shifted_offset_moves_onto_the_surface():
    placed = place_mention("xx Denmark", "0", "7", "Denmark")
    assert placed == (3, 10)
    assert "xx Denmark"[placed[0]:placed[1]] == "Denmark"


def test_a_semicolon_end_keeps_the_contiguous_surface():
    text = "the Dunand - Bénéteau family"
    start = text.index("Dunand")
    placed = place_mention(text, str(start), f"{start + 6};{start + 7}", "Dunand - Bénéteau")
    assert placed == (start, start + len("Dunand - Bénéteau"))
    assert text[placed[0]:placed[1]] == "Dunand - Bénéteau"


def test_spacing_difference_stores_the_text_slice():
    text = "A &W Root Beer is a brand"
    placed = place_mention(text, "0", "13", "A&W Root Beer")
    assert text[placed[0]:placed[1]] == "A &W Root Beer"


def test_two_equally_near_copies_are_dropped():
    text = "教授xx教授"
    # The offset sits equally far from both copies.
    assert place_mention(text, "2", "4", "教授") is None


def test_an_argument_uses_the_placed_entity_span():
    stats = Counter()
    rec = convert_row(_row(
        ["Ada", "met", "Bob", "."],
        entities={
            "T1": {"type": "PERSON", "start": "0", "end": "3", "text": "Ada"},
            "T2": {"type": "PERSON", "start": "8", "end": "11", "text": "Bob"},
        },
        triggers={"T3": {"type": "Contact_Meet", "start": "4", "end": "7", "text": "met"}},
        arguments=[{"trigger": "T3", "argument": "T1", "role": "Entity"}],
    ), stats)
    arg = rec["output"]["events"][0]["arguments"][0]
    assert arg["role"] == "Entity"
    assert rec["input"][arg["entity"]["start"]:arg["entity"]["end"]] == "Ada"


def test_a_sentence_with_no_mention_is_absent():
    stats = Counter()
    assert convert_row(_row(["Nothing", "here", "."]), stats) is None
    assert stats["row_empty"] == 1


def test_a_reordered_surface_is_not_stored():
    stats = Counter()
    rec = convert_row(_row(
        ["the", "southern", "half", "of", "the", "forest"],
        entities={"T1": {"type": "LOCATION", "start": "4", "end": "12;7", "text": "half southern"}},
    ), stats)
    assert rec is None
    assert stats["span_dropped"] == 1
