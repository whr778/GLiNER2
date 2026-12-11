"""AMWAL keeps a span as a slice of the cleaned text and does not emit GPE."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))

from convert_amwal import doc_to_record  # noqa: E402


def test_gpe_is_renamed_and_the_span_is_the_slice():
    text = "الأزمة المالية في القاهرة"
    gpe_text, city_text = "الأزمة المالية", "القاهرة"
    stats = Counter()
    rec = doc_to_record(text, [
        ("GPE", text.index(gpe_text), text.index(gpe_text) + len(gpe_text)),
        ("CITY", text.index(city_text), text.index(city_text) + len(city_text)),
    ], stats)
    assert rec["input"] == text
    gpe = rec["output"]["entities"]["AMWAL_GPE"][0]
    city = rec["output"]["entities"]["CITY"][0]
    assert "GPE" not in rec["output"]["entities"]
    assert rec["input"][gpe["start"]:gpe["end"]] == gpe["text"] == gpe_text
    assert rec["input"][city["start"]:city["end"]] == city["text"] == city_text
    assert stats["entity_kept"] == 2


def test_events_is_renamed_and_a_repeated_span_is_dropped():
    text = "تمويل تمويل"
    end = text.index(" ")
    stats = Counter()
    rec = doc_to_record(text, [("Events", 0, end), ("Events", 0, end)], stats)
    assert list(rec["output"]["entities"]) == ["AMWAL_Events"]
    assert "Events" not in rec["output"]["entities"]
    assert len(rec["output"]["entities"]["AMWAL_Events"]) == 1
    assert stats["entity_duplicate"] == 1


def test_a_document_with_no_entity_is_absent():
    stats = Counter()
    assert doc_to_record("لا شيء", [], stats) is None
    assert stats["doc_empty"] == 1


def test_an_unknown_label_is_not_stored():
    stats = Counter()
    assert doc_to_record("مترا", [("NOT_A_TYPE", 0, 4)], stats) is None
    assert stats["label_unknown"] == 1
