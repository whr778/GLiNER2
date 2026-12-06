"""Pile-NER-definition keys: e_N by default, the description phrase on --phrase-keys."""

import importlib.util
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CONV = _ROOT / "tools" / "data" / "convert_pile_ner_definition.py"


def _load():
    spec = importlib.util.spec_from_file_location("convert_pile_ner_definition", _CONV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = _load()

LONG = ("a physiological process that continues without truncation " * 12).strip()


def _conversation(text, pairs):
    turns = [
        {"value": f"Text: {text}"},
        {"value": "I've read this text."},
    ]
    for definition, spans in pairs:
        turns.append({"value": f"What describes {definition} in the text?"})
        turns.append({"value": json.dumps(spans, ensure_ascii=False)})
    return {"conversations": turns}


def test_default_mints_e_n_keys_and_does_not_merge():
    """Identical phrases stay two e_N keys. The definition is stored whole."""
    converted = conv.convert_record(_conversation(
        "alpha beta",
        [("same phrase", ["alpha"]), ("same phrase", ["beta", "alpha"])],
    ))
    assert list(converted["output"]["entities"]) == ["e_0", "e_1"]
    assert converted["output"]["entities"]["e_0"] == ["alpha"]
    assert converted["output"]["entities"]["e_1"] == ["beta", "alpha"]
    assert converted["output"]["entity_descriptions"] == {
        "e_0": "same phrase",
        "e_1": "same phrase",
    }

    assert len(LONG) > 200
    long_rec = conv.convert_record(_conversation("alpha", [(LONG, ["alpha"])]))
    assert list(long_rec["output"]["entities"]) == ["e_0"]
    assert long_rec["output"]["entity_descriptions"]["e_0"] == LONG


def test_phrase_keys_copy_the_description_exactly():
    """The phrase is the key and the description value, untruncated, case kept."""
    converted = conv.convert_record(_conversation(
        "bile flow elimination",
        [("physiological process", ["bile flow", "elimination"])],
    ), phrase_keys=True)
    assert list(converted["output"]["entities"]) == ["physiological process"]
    assert converted["output"]["entities"]["physiological process"] == ["bile flow", "elimination"]
    assert converted["output"]["entity_descriptions"] == {
        "physiological process": "physiological process",
    }
    assert "e_0" not in converted["output"]["entities"]

    long_rec = conv.convert_record(_conversation("alpha", [(LONG, ["alpha"])]), phrase_keys=True)
    assert list(long_rec["output"]["entities"]) == [LONG]
    assert long_rec["output"]["entities"][LONG] == ["alpha"]
    assert long_rec["output"]["entity_descriptions"][LONG] == LONG


def test_case_different_phrases_stay_two_keys():
    converted = conv.convert_record(_conversation(
        "Judge judge",
        [("Judge", ["Judge"]), ("judge", ["judge"])],
    ), phrase_keys=True)
    assert list(converted["output"]["entities"]) == ["Judge", "judge"]
    assert converted["output"]["entity_descriptions"]["Judge"] == "Judge"
    assert converted["output"]["entity_descriptions"]["judge"] == "judge"


def test_identical_phrases_merge_spans_without_dropping_any():
    converted = conv.convert_record(_conversation(
        "alpha beta",
        [("same phrase", ["alpha"]), ("same phrase", ["beta", "alpha"])],
    ), phrase_keys=True)
    assert list(converted["output"]["entities"]) == ["same phrase"]
    assert converted["output"]["entities"]["same phrase"] == ["alpha", "beta", "alpha"]
    assert converted["output"]["entity_descriptions"] == {"same phrase": "same phrase"}


def test_rekey_output_follows_e_n_order():
    """An existing e_N record rekeys the same way the flag does."""
    rewritten, merges = conv.rekey_output({
        "entities": {"e_0": ["bile flow", "elimination"]},
        "entity_descriptions": {"e_0": "physiological process"},
    })
    assert merges == 0
    assert rewritten["entities"] == {"physiological process": ["bile flow", "elimination"]}
    assert rewritten["entity_descriptions"] == {"physiological process": "physiological process"}

    rewritten, merges = conv.rekey_output({
        "entities": {"e_0": ["Judge"], "e_1": ["judge"]},
        "entity_descriptions": {"e_0": "Judge", "e_1": "judge"},
    })
    assert merges == 0
    assert list(rewritten["entities"]) == ["Judge", "judge"]

    rewritten, merges = conv.rekey_output({
        "entities": {"e_0": ["alpha"], "e_1": ["beta", "alpha"]},
        "entity_descriptions": {"e_0": "same phrase", "e_1": "same phrase"},
    })
    assert merges == 1
    assert rewritten["entities"]["same phrase"] == ["alpha", "beta", "alpha"]

    rewritten, _ = conv.rekey_output({
        "entities": {"e_0": ["alpha"]},
        "entity_descriptions": {"e_0": LONG},
    })
    assert list(rewritten["entities"]) == [LONG]
    assert rewritten["entity_descriptions"][LONG] == LONG


def test_run_all_converters_does_not_request_phrase_keys():
    text = (_ROOT / "tools" / "data" / "run_all_converters.sh").read_text(encoding="utf-8")
    line = next(row for row in text.splitlines() if "convert_pile_ner_definition.py" in row)
    assert "--phrase-keys" not in line
    assert "data/pile_ner_def.jsonl" in line
