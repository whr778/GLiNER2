"""Vietnamese converters keep a gold span as a slice of the cleaned text."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))

from _span_clean import clean_with_index, place_span  # noqa: E402
from convert_bkee import convert_row as convert_bkee  # noqa: E402
from convert_phoner_covid import convert_row as convert_phoner  # noqa: E402
from convert_vietnamese_ecommerce_ner import convert_row as convert_ecom  # noqa: E402


def test_combining_mark_stays_one_slice():
    raw = "a\u0300 x"
    cleaned, index = clean_with_index(raw)
    assert cleaned == "à x"
    placed = place_span(raw, 0, 2, cleaned, index)
    assert placed == (0, 1, "à")
    assert cleaned[placed[0]:placed[1]] == "à"


def test_phoner_joins_a_syllable_run():
    rec = convert_phoner(
        {
            "words": ["Bộ", "Y", "tế", "."],
            "tags": ["B-ORGANIZATION", "I-ORGANIZATION", "I-ORGANIZATION", "O"],
        },
        Counter(),
    )
    assert rec["input"] == "Bộ Y tế ."
    assert rec["output"]["entities"]["ORGANIZATION"] == [
        {"text": "Bộ Y tế", "start": 0, "end": len("Bộ Y tế")}
    ]


def test_ecommerce_uses_the_slice_when_the_stored_text_is_empty():
    raw = "Bộ Đồ Bóng Đá"
    rec = convert_ecom(
        {
            "text": raw,
            "entities": [{"start_char": 0, "end_char": len(raw), "label": "PRODUCT_TYPE", "text": ""}],
        },
        Counter(),
    )
    span = rec["output"]["entities"]["PRODUCT_TYPE"][0]
    assert rec["input"][span["start"]:span["end"]] == raw


def test_bkee_places_the_second_copy_of_a_repeated_name():
    sentence = "Bộ Tài chính gặp Bộ Tài chính ."
    # tokens: Bộ | Tài chính | gặp | Bộ | Tài chính | .
    # second "Bộ Tài chính" starts at len("Bộ Tài chính gặp ")
    second = sentence.rindex("Bộ Tài chính")
    rec = convert_bkee(
        {
            "sentence": sentence,
            "entity_mentions": [
                {
                    "id": "e1",
                    "text": "Bộ Tài chính",
                    "entity_type": "ORG",
                    "start_char": second,
                    "end_char": second + len("Bộ Tài chính"),
                }
            ],
            "event_mentions": [
                {
                    "event_type": "Meet",
                    "trigger": {
                        "text": "gặp",
                        "start_char": sentence.index("gặp"),
                        "end_char": sentence.index("gặp") + len("gặp"),
                    },
                    "arguments": [{"entity_id": "e1", "role": "Org", "text": "Bộ Tài chính"}],
                }
            ],
        },
        Counter(),
    )
    arg = rec["output"]["events"][0]["arguments"][0]["entity"]
    assert rec["input"][arg["start"]:arg["end"]] == "Bộ Tài chính"
    assert arg["start"] == second
    assert arg["start"] != sentence.index("Bộ Tài chính")
