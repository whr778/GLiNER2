"""Indic and Urdu specs for SegmentingSplitter.

Brahmi-script codes call indic-nlp-library and are off until named. ``hi`` and
``mr`` share Devanagari, and ``bn`` and ``as`` share Bengali, so a pair uses
the sample language. ``ur`` calls urduhack ``word_tokenizer``. Named together
with ``ar`` or ``fa``, the sample language chooses. A cut is kept only when
every piece is a slice of the original word.
"""

import logging
import sys
import types

import pytest

from gliner2.processing import word_splitter as word_splitter_mod
from gliner2.processing.word_splitter import (
    INDIC_LANGUAGES,
    SegmentingSplitter,
    WhitespaceTokenSplitter,
    resolve_word_splitter,
)


def _surfaces(text, tokens):
    assert tokens
    assert tokens[0][1] == 0
    assert tokens[-1][2] == len(text)
    covered = []
    previous = 0
    for token, start, end in tokens:
        assert text[start:end] == token
        assert text[previous:start].strip() == ""
        previous = end
        covered.append(token)
    return covered


def _identity(run):
    return [run]


def test_indic_and_urdu_specs_name_their_libraries(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    splitter = resolve_word_splitter("segmented:hin,ben,urd")
    assert splitter.languages == ("hi", "bn", "ur")
    assert "hi -> indic-nlp-library trivial_tokenize" in caplog.text
    assert "bn -> indic-nlp-library trivial_tokenize" in caplog.text
    assert "ur -> urduhack word_tokenizer" in caplog.text
    assert "sample LID" not in caplog.text


def test_every_indic_code_is_accepted():
    splitter = resolve_word_splitter("segmented:" + ",".join(INDIC_LANGUAGES))
    assert splitter.languages == INDIC_LANGUAGES


def test_iso639_2_indic_codes_canonicalize():
    splitter = resolve_word_splitter(
        "segmented:asm,guj,kan,mal,mar,ory,pan,tam,tel"
    )
    assert splitter.languages == ("as", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")


def test_default_spec_leaves_an_indic_hyphen_whole():
    def lid(_text):
        raise AssertionError("lid")

    splitter = SegmentingSplitter(lid=lid)
    text = "मुंबई-पुणे"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]


def test_hindi_hyphen_is_three_slices_and_english_is_not_segmented():
    seen = []

    def segment(run):
        seen.append(run)
        return [run]

    splitter = SegmentingSplitter(languages=("hi", "en"), segmenters={"hi": segment})
    text = "Hello मुंबई-पुणे."
    assert _surfaces(text, list(splitter(text, lower=False))) == [
        "Hello", "मुंबई", "-", "पुणे", ".",
    ]
    assert seen == ["मुंबई", "पुणे"]


def test_one_script_one_language_does_not_call_lid():
    def lid(_text):
        raise AssertionError("lid")

    seen = []

    def segment(run):
        seen.append(run)
        return [run]

    splitter = SegmentingSplitter(
        languages=("bn",), segmenters={"bn": segment}, lid=lid
    )
    text = "কলকাতা-ঢাকা"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["কলকাতা", "-", "ঢাকা"]
    assert seen == ["কলকাতা", "ঢাকা"]


def test_different_indic_scripts_do_not_call_lid():
    def lid(_text):
        raise AssertionError("lid")

    seen = []

    def make(lang):
        def segment(run):
            seen.append((lang, run))
            return [run]
        return segment

    splitter = SegmentingSplitter(
        languages=("hi", "ta"),
        segmenters={"hi": make("hi"), "ta": make("ta")},
        lid=lid,
    )
    text = "मुंबई சென்னை"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["मुंबई", "சென்னை"]
    assert seen == [("hi", "मुंबई"), ("ta", "சென்னை")]


def test_shared_devanagari_uses_one_sample_lid(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    seen = []
    calls = []

    def make(lang):
        def segment(run):
            seen.append((lang, run))
            return [run]
        return segment

    def lid(text):
        calls.append(text)
        return "mar"

    splitter = SegmentingSplitter(
        languages=("hi", "mr"),
        segmenters={"hi": make("hi"), "mr": make("mr")},
        lid=lid,
    )
    text = "मुंबई पुणे"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["मुंबई", "पुणे"]
    assert calls == [text]
    assert seen == [("mr", "मुंबई"), ("mr", "पुणे")]
    assert "indic-script choice -> sample LID (devanagari hi/mr" in caplog.text


def test_shared_script_lid_miss_keeps_the_word_whole():
    def segment(run):
        raise AssertionError(run)

    splitter = SegmentingSplitter(
        languages=("bn", "as"),
        segmenters={"bn": segment, "as": segment},
        lid=lambda _text: "hi",
    )
    text = "কলকাতা"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]


def test_missing_indic_library_keeps_the_hyphenated_word(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")
    monkeypatch.setitem(word_splitter_mod._BUILTIN, "hi", lambda _run: None)
    splitter = resolve_word_splitter("segmented:hi")
    text = "मुंबई-पुणे"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "segmenter hi unavailable" in caplog.text


def test_indic_rewrite_keeps_the_whitespace_word(caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")

    def segment(_run):
        return ["Mumbai"]

    splitter = SegmentingSplitter(languages=("hi",), segmenters={"hi": segment})
    text = "मुंबई"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "segmenter hi returned a non-partition" in caplog.text


def test_real_indicnlp_splits_the_traced_hyphen():
    pytest.importorskip("indicnlp.tokenize.indic_tokenize")
    splitter = resolve_word_splitter("segmented:hi,bn,ta,te,gu,kn,ml,pa,or")
    traced = {
        "मुंबई-पुणे": ["मुंबई", "-", "पुणे"],
        "কলকাতা-ঢাকা": ["কলকাতা", "-", "ঢাকা"],
        "சென்னை-மதுரை": ["சென்னை", "-", "மதுரை"],
        "హైదరాబాద్-విజయవాడ": ["హైదరాబాద్", "-", "విజయవాడ"],
        "અમદાવાદ-સુરત": ["અમદાવાદ", "-", "સુરત"],
        "ಬೆಂಗಳೂರು-ಮೈಸೂರು": ["ಬೆಂಗಳೂರು", "-", "ಮೈಸೂರು"],
        "കൊച്ചി-തിരുവനന്തപുരം": ["കൊച്ചി", "-", "തിരുവനന്തപുരം"],
        "ਅੰਮ੍ਰਿਤਸਰ-ਲੁਧਿਆਣਾ": ["ਅੰਮ੍ਰਿਤਸਰ", "-", "ਲੁਧਿਆਣਾ"],
        "ଭୁବନେଶ୍ୱର-କଟକ": ["ଭୁବନେଶ୍ୱର", "-", "କଟକ"],
    }
    for text, expected in traced.items():
        assert _surfaces(text, list(splitter(text, lower=False))) == expected


def _install_urduhack(monkeypatch, word_tokenizer):
    pkg = types.ModuleType("urduhack")
    mod = types.ModuleType("urduhack.tokenization")
    mod.word_tokenizer = word_tokenizer
    monkeypatch.setitem(sys.modules, "urduhack", pkg)
    monkeypatch.setitem(sys.modules, "urduhack.tokenization", mod)


def test_urdu_calls_urduhack_and_keeps_slices(monkeypatch):
    called = []

    def word_tokenizer(text):
        called.append(text)
        return ["بغ", "داد"]

    _install_urduhack(monkeypatch, word_tokenizer)

    def lid(_text):
        raise AssertionError("lid")

    splitter = SegmentingSplitter(languages=("ur",), lid=lid)
    text = "بغداد"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["بغ", "داد"]
    assert called == ["بغداد"]


def test_urdu_and_arabic_use_sample_lid(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    seen = []

    def urdu(run):
        seen.append(("ur", run))
        return ["و", "الشرطة"] if run == "والشرطة" else [run]

    def arabic(run):
        seen.append(("ar", run))
        return ["و", "الشرطة"] if run == "والشرطة" else [run]

    urdu_splitter = SegmentingSplitter(
        languages=("ar", "ur"),
        segmenters={"ur": urdu, "ar": arabic},
        lid=lambda _text: "urd",
    )
    text = "والشرطة"
    assert _surfaces(text, list(urdu_splitter(text, lower=False))) == ["و", "الشرطة"]
    assert seen == [("ur", "والشرطة")]
    assert "arabic-script choice -> sample LID" in caplog.text

    seen.clear()
    arabic_splitter = SegmentingSplitter(
        languages=("ar", "ur"),
        segmenters={"ur": urdu, "ar": arabic},
        lid=lambda _text: "ar",
    )
    assert _surfaces(text, list(arabic_splitter(text, lower=False))) == ["و", "الشرطة"]
    assert seen == [("ar", "والشرطة")]


def test_urdu_only_does_not_run_camel(monkeypatch):
    def camel(_words):
        raise AssertionError("camel")

    monkeypatch.setattr(word_splitter_mod, "_camel_atbtok", camel)

    def word_tokenizer(text):
        return [text]

    _install_urduhack(monkeypatch, word_tokenizer)
    splitter = resolve_word_splitter("segmented:ur")
    text = "والشرطة"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]


def test_missing_urduhack_keeps_the_word(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")
    monkeypatch.setitem(word_splitter_mod._BUILTIN, "ur", lambda _run: None)
    splitter = resolve_word_splitter("segmented:ur")
    text = "بغداد"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "segmenter ur unavailable" in caplog.text


def test_urduhack_missing_model_keeps_the_word(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")

    def word_tokenizer(_text):
        raise FileNotFoundError("word tokenizer model")

    _install_urduhack(monkeypatch, word_tokenizer)
    splitter = resolve_word_splitter("segmented:ur")
    text = "بغداد"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "segmenter ur unavailable" in caplog.text


def test_urdu_rewrite_keeps_the_whitespace_word(caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")

    def urdu(_run):
        return ["Baghdad"]

    splitter = SegmentingSplitter(languages=("ur",), segmenters={"ur": urdu})
    text = "بغداد"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "segmenter ur returned a non-partition" in caplog.text


def test_indic_is_off_until_named_beside_urdu():
    def boom(_run):
        raise AssertionError("hi")

    splitter = SegmentingSplitter(languages=("ur",), segmenters={"ur": _identity, "hi": boom})
    text = "मुंबई-पुणे"
    assert list(splitter(text, lower=False)) == list(
        WhitespaceTokenSplitter()(text, lower=False)
    )
