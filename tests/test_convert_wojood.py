"""Wojood nested BIO becomes offset-anchored entities, and leaked sentences leave train."""

import importlib.util
from collections import Counter
from pathlib import Path

_CONV = Path(__file__).resolve().parents[1] / "tools" / "data" / "convert_wojood.py"


def _load():
    spec = importlib.util.spec_from_file_location("convert_wojood", _CONV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = _load()


def test_nested_currency_inside_money():
    tokens = ["500", "ملز"]
    tags = [["B-MONEY"], ["I-MONEY", "B-CURR"]]
    rec = conv.sentence_record(tokens, tags, Counter())
    text = rec["input"]
    money = rec["output"]["entities"]["MONEY"][0]
    curr = rec["output"]["entities"]["CURR"][0]
    assert text[money["start"]:money["end"]] == "500 ملز"
    assert text[curr["start"]:curr["end"]] == "ملز"
    assert money["start"] <= curr["start"] and curr["end"] <= money["end"]


def test_fine_tab_columns_keep_subtype():
    line = "الجيش\tB-ORG\tB-GOV\t\t\nاللبناني\tI-ORG\tI-GOV\t\t\n"
    tokens, tags = conv.parse_sentences(line, tabbed=True)[0]
    rec = conv.sentence_record(tokens, tags, Counter())
    text = rec["input"]
    org = rec["output"]["entities"]["ORG"][0]
    gov = rec["output"]["entities"]["GOV"][0]
    assert text[org["start"]:org["end"]] == "الجيش اللبناني"
    assert org["start"] == gov["start"] and org["end"] == gov["end"]
    assert text[gov["start"]:gov["end"]] == "الجيش اللبناني"


def test_empty_sentence_is_dropped():
    rec = conv.sentence_record(["لا", "شيء"], [["O"], ["O"]], Counter())
    assert rec is None


def test_held_out_sentence_leaves_train_and_val():
    shared = {"input": "نفس الجملة", "output": {"entities": {"PERS": []}}}
    other = {"input": "جملة أخرى", "output": {"entities": {"PERS": []}}}
    kept, dropped = conv.assign_held_out({
        "train": [shared, other, other],
        "val": [shared],
        "test": [shared],
    })
    assert [r["input"] for r in kept["train"]] == ["جملة أخرى"]
    assert kept["val"] == []
    assert [r["input"] for r in kept["test"]] == ["نفس الجملة"]
    assert dropped["train held in test"] == 1
    assert dropped["val held in test"] == 1
    assert dropped["train duplicate"] == 1
