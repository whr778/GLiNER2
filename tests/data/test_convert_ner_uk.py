"""NER-UK keeps a gold span as a slice of the cleaned text."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))

from convert_ner_uk import convert_document, parse_split  # noqa: E402


def test_five_fields_and_a_newline_in_the_surface():
    text = "ПАТ «Укртрансгаз»\nНаші гроші.\nЗапоріжжя» далі"
    ann = (
        "T1\tORG\t0\t17\tПАТ «Укртрансгаз»\n"
        "T2\tART\t18\t39\tНаші гроші.\n"
        "Запоріжжя\n"
    )
    stats = Counter()
    rec = convert_document(text, ann, stats)
    assert stats["surface_joined"] == 1
    org = rec["output"]["entities"]["ORG"][0]
    art = rec["output"]["entities"]["ART"][0]
    assert rec["input"][org["start"]:org["end"]] == org["text"] == "ПАТ «Укртрансгаз»"
    assert rec["input"][art["start"]:art["end"]] == art["text"] == "Наші гроші.\nЗапоріжжя"


def test_nested_spans_stay_and_a_duplicate_is_dropped():
    text = "14-21 лютого"
    ann = (
        "T1\tPERIOD\t0\t12\t14-21 лютого\n"
        "T2\tDATE\t0\t2\t14\n"
        "T3\tDATE\t0\t2\t14\n"
    )
    stats = Counter()
    rec = convert_document(text, ann, stats)
    assert stats["entity_duplicate"] == 1
    assert rec["output"]["entities"]["PERIOD"] == [{"text": "14-21 лютого", "start": 0, "end": 12}]
    assert rec["output"]["entities"]["DATE"] == [{"text": "14", "start": 0, "end": 2}]
    assert rec["input"][0:2] == "14"


def test_numero_sign_is_the_cleaned_slice():
    text = "буд. № 5"
    ann = "T1\tLOC\t5\t6\t№\n"
    stats = Counter()
    rec = convert_document(text, ann, stats)
    span = rec["output"]["entities"]["LOC"][0]
    assert span["text"] == "No"
    assert rec["input"][span["start"]:span["end"]] == "No"


def test_dev_is_train_and_test_stays_test():
    split = parse_split("DEV\naaa\n\nTEST\nbbb\n")
    assert split == {"aaa": "train", "bbb": "test"}
