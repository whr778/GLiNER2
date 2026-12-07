"""Phrase heads map onto v4 entity labels. A phrase that is not an entity is omitted."""
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "train"))
import map_pile_phrases as M  # noqa: E402

_MAP = Path(__file__).resolve().parent.parent / "tools/train/config/labels/pile_phrase_to_entity.py"

# phrase, label or None when the phrase is not an entity
DECISIONS = [
    ("$62,700,000", "Money"),
    (".NET Framework version 4.7.2", "Software_Version"),
    ("16-year-old vocalist", "Person"),
    ("1927 musical film", "Film"),
    ("Belgian basketball player", "Person"),
    ("Belgian rail freight company", "Organization"),
    ("Bharatiya Janata Party, a political party in India", "Political_Party"),
    ("Barack Obama, the 44th President of the United States", "Person"),
    ("a nonprofit organization", "Organization"),
    ("security vulnerability", "Security_Vulnerability"),
    ("unit testing framework", "Framework"),
    ("Gram-negative bacteria", "Organism"),
    ("Parkinson's disease", "Disease"),
    ("16.08.2018", "Date"),
    ("12%", "Percent"),
    ("a collegiate athletic conference", "Organization"),
    ("a conference focused on national defense and security issues", "Event"),
    ("a fundraising method where individuals raise money from their peers", None),
    ("the process of shaping a laser beam within a resonator", None),
    ("10 of whom were asked to discuss trends in Western Classical music for the October 2009 edition of the magazine", None),
    ("'NotNull' attribute", None),
    ("cost of acquiring a player", None),
    ("conductive polymer film", None),
    ("the overall health of a person", None),
    ("a theoretical framework for unifying fundamental forces", None),
    ("a revised version of a previously published book", None),
    ("1 kilobyte, equal to 2 blocks on BSD version of du", None),
    ("symbol for percent", None),
]


def _load():
    spec = importlib.util.spec_from_file_location("pile_phrase_to_entity", _MAP)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PHRASE_TO_ENTITY


def test_head_decisions():
    for phrase, label in DECISIONS:
        assert M.classify(phrase) == label, phrase


def test_map_file_matches_the_classifier_and_v4():
    mapping = _load()
    assert set(mapping.values()) <= M.entity_labels()
    assert "Miscellaneous" not in mapping.values()
    assert mapping["$62,700,000"] == "Money"
    assert mapping[".NET Framework version 4.7.2"] == "Software_Version"
    absent = "10 of whom were asked to discuss trends in Western Classical music for the October 2009 edition of the magazine"
    assert absent not in mapping
    assert mapping == M.build()
