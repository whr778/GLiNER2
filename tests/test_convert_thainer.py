"""Thai NER v2.2 rows keep character offsets through a space token and sara am."""

import importlib.util
import json
from pathlib import Path

_CONV = Path(__file__).resolve().parents[1] / "tools" / "data" / "convert_thainer.py"

# ClassLabel order on pythainlp/thainer-corpus-v2.2. There is no I-ZIP.
NAMES = [
    "B-PERSON", "I-PERSON", "O", "B-ORGANIZATION", "B-LOCATION",
    "I-ORGANIZATION", "I-LOCATION", "B-DATE", "I-DATE", "B-TIME", "I-TIME",
    "B-MONEY", "I-MONEY", "B-FACILITY", "I-FACILITY", "B-URL", "I-URL",
    "B-PERCENT", "I-PERCENT", "B-LEN", "I-LEN", "B-AGO", "I-AGO", "B-LAW",
    "I-LAW", "B-PHONE", "I-PHONE", "B-EMAIL", "I-EMAIL", "B-ZIP",
    "B-TEMPERATURE", "I-TEMPERATURE",
]


def _load():
    spec = importlib.util.spec_from_file_location("convert_thainer", _CONV)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


conv = _load()


def _written(rec):
    """The line dumps_record would write, then parsed back."""
    return json.loads(conv.dumps_record(rec))


def test_space_token_inside_an_entity_keeps_its_offsets():
    words = ["ทักษิณ", " ", "ชินวัตร"]
    rec = conv.convert_row({"words": words, "ner": [0, 1, 1]}, NAMES)
    written = _written(rec)
    assert written["input"] == "".join(words)
    span = written["output"]["entities"]["PERSON"][0]
    assert (span["start"], span["end"]) == (0, 14)
    assert written["input"][span["start"]:span["end"]] == "ทักษิณ ชินวัตร"
    assert span["text"] == "ทักษิณ ชินวัตร"


def test_single_dictionary_word_is_one_span():
    words = ["ไม่", "แปลกใจ", "ศาลปกครอง"]
    rec = conv.convert_row({"words": words, "ner": [2, 2, 3]}, NAMES)
    written = _written(rec)
    assert written["input"] == "".join(words)
    span = written["output"]["entities"]["ORGANIZATION"][0]
    prefix = len("".join(words[:2]))
    assert span["text"] == "ศาลปกครอง"
    assert (span["start"], span["end"]) == (prefix, prefix + len(span["text"]))
    assert written["input"][span["start"]:span["end"]] == "ศาลปกครอง"


def test_sara_am_offsets_address_the_cleaned_text():
    # U+0E33 expands under NFKC. Offsets are taken after that expansion.
    words = ["ไม่", "ทำ", "ศาล"]
    rec = conv.convert_row({"words": words, "ner": [2, 0, 2]}, NAMES)
    written = _written(rec)
    surface = conv.clean_text("ทำ")
    assert written["input"] == conv.clean_text("".join(words))
    span = written["output"]["entities"]["PERSON"][0]
    prefix = len(conv.clean_text(words[0]))
    assert span["text"] == surface
    assert (span["start"], span["end"]) == (prefix, prefix + len(surface))
    assert written["input"][span["start"]:span["end"]] == surface
    assert len(surface) == len("ทำ") + 1


def test_abbreviated_labels_receive_the_glossary_gloss():
    rec = conv.convert_row(
        {"words": ["อายุ", " ", "5", "กม.", "10110"], "ner": [21, 2, 19, 20, 29]},
        NAMES,
    )
    written = _written(rec)
    assert written["output"]["entity_descriptions"] == {
        "AGO": "age",
        "LEN": "length",
        "ZIP": "zip code",
    }
    assert set(written["output"]["entities"]) == {"AGO", "LEN", "ZIP"}


def test_every_label_on_the_record_is_glossed():
    rec = conv.convert_row({"words": ["ทักษิณ"], "ner": [0]}, NAMES)
    written = _written(rec)
    assert written["output"]["entity_descriptions"] == {"PERSON": "person name"}
    assert set(written["output"]["entities"]) == {"PERSON"}


def test_nonempty_description_is_kept():
    rec = conv.convert_row({"words": ["5", "กม."], "ner": [19, 20]}, NAMES)
    rec["output"]["entity_descriptions"]["LEN"] = "kept"
    written = _written(conv.attach_glosses(rec))
    assert written["output"]["entity_descriptions"] == {"LEN": "kept"}


def test_empty_description_is_filled():
    rec = conv.convert_row({"words": ["5", "กม."], "ner": [19, 20]}, NAMES)
    rec["output"]["entity_descriptions"]["LEN"] = "  "
    written = _written(conv.attach_glosses(rec))
    assert written["output"]["entity_descriptions"] == {"LEN": "length"}


def test_shared_text_leaves_train_and_val():
    rec = conv.convert_row({"words": ["ทักษิณ"], "ner": [0]}, NAMES)
    kept, dropped = conv.assign_splits({
        "train": [rec, rec], "val": [rec], "test": [rec],
    })
    assert kept["test"] == [rec]
    assert kept["val"] == []
    assert kept["train"] == []
    assert dropped["train held in test"] == 2
    assert dropped["val held in test"] == 1
