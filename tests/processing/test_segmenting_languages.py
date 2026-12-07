"""Language specs for SegmentingSplitter.

``en`` stays on the whitespace splitter. ``ar`` keeps a CAMeL piece only when
it is a slice of the original word. ``fa`` splits on ZWNJ. Script chooses
inside one sample. Sample LID runs only when the spec names both ``ar`` and
``fa``.
"""

import logging

import pytest

from gliner2.processing.word_splitter import (
    REFINER_LANGUAGES,
    SegmentingSplitter,
    WhitespaceTokenSplitter,
    _align_camel_pieces,
    _camel_atbtok,
    resolve_word_splitter,
)


def _surfaces(text, tokens):
    assert tokens
    assert tokens[0][1] == 0
    assert tokens[-1][2] == len(text)
    for token, start, end in tokens:
        assert text[start:end] == token
    return [token for token, _, _ in tokens]


class _Scored:
    def __init__(self, atbtok):
        self.analysis = {"atbtok": atbtok}


class _Disambiguated:
    def __init__(self, atbtok):
        self.analyses = [] if atbtok is None else [_Scored(atbtok)]


class _Disambiguator:
    def __init__(self, table):
        self.table = table
        self.batches = []

    def disambiguate(self, words):
        self.batches.append(list(words))
        return [_Disambiguated(self.table[word]) for word in words]


ATBTOK = {
    "لبغداد": "ل_بغداد",
    "وقتل": "و_قتل",
    "والشرطة": "و_الشرطة",
    "واعتقلتها": "و_اعتقلت_ها",
    "للبيت": "ل_ال_بيت",
    "بغداد": "بغداد",
    "واشنطن": "واشنطن",
    "وزير": "وزير",
    "بَغداد": "بَ_غداد",
}


def test_align_camel_pieces_onto_the_surface():
    assert _align_camel_pieces("والشرطة", ["و", "الشرطة"]) == ["و", "الشرطة"]
    assert _align_camel_pieces("والشرطة", ["و_الشرطة"]) == ["و", "الشرطة"]
    assert _align_camel_pieces("والشرطة", ["وَ+_الشُّرْطَةِ"]) == ["و", "الشرطة"]
    assert _align_camel_pieces("لبغداد", ["لِ+_بَغْداد"]) == ["ل", "بغداد"]
    assert _align_camel_pieces("واعتقلتها", ["وَ+_اِعْتَقَلَت_+ها"]) == ["و", "اعتقلت", "ها"]
    assert _align_camel_pieces("للبيت", ["ل", "ال", "بيت"]) == ["ل", "ل", "بيت"]
    assert _align_camel_pieces("للبيت", ["لِ+_البَيْتِ"]) == ["ل", "لبيت"]
    assert _align_camel_pieces("بغداد", ["بغداد"]) == ["بغداد"]
    assert _align_camel_pieces("بغداد", ["بَغْداد"]) == ["بغداد"]
    assert _align_camel_pieces("وزير", ["وَزِيرُ"]) == ["وزير"]
    # و + زير is a real slice of وزير. The analyzer is what must not emit it.
    assert _align_camel_pieces("وزير", ["و", "زير"]) == ["و", "زير"]
    # Hamza is a different letter. CAMeL's أَنْتَعِش is not a slice of انتعش.
    assert _align_camel_pieces("انتعش", ["أَنْتَعِش"]) is None


def test_spec_names_each_splitter(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    splitter = resolve_word_splitter("segmented:ar,en,zh,th")
    assert splitter.languages == ("ar", "en", "zh", "th")
    assert "ar -> CAMeL MLE atbtok" in caplog.text
    assert "en -> WhitespaceTokenSplitter" in caplog.text
    assert "zh -> jieba3 cut_text" in caplog.text
    assert "th -> pythainlp newmm" in caplog.text
    assert "sample LID" not in caplog.text


def test_iso639_2_codes_and_duplicates_canonicalize():
    splitter = resolve_word_splitter("segmented:ara,eng,eng,zho,tha,fas")
    assert splitter.languages == ("ar", "en", "zh", "th", "fa")


def test_unknown_language_still_raises():
    with pytest.raises(ValueError, match="Unknown segment language"):
        resolve_word_splitter("segmented:xx")
    with pytest.raises(ValueError, match="language list"):
        resolve_word_splitter("segmented:")


def test_default_spec_does_not_add_arabic_or_call_lid():
    def lid(_text):
        raise AssertionError("lid")

    splitter = SegmentingSplitter(lid=lid)
    assert splitter.languages == REFINER_LANGUAGES
    text = "والشرطة"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    farsi = "کتاب\u200cهای فارسی"
    assert _surfaces(farsi, list(splitter(farsi, lower=False))) == ["کتاب", "های", "فارسی"]


def test_english_stays_on_whitespace_when_named():
    def boom(_run):
        raise AssertionError("segmenter")

    splitter = SegmentingSplitter(
        languages=("ar", "en", "zh", "th"),
        segmenters={"ar": boom, "zh": boom, "th": boom},
    )
    text = "Dr. Smith met Baghdad."
    assert list(splitter(text, lower=False)) == list(WhitespaceTokenSplitter()(text, lower=False))


def test_camel_batch_keeps_only_surface_slices(monkeypatch):
    engine = _Disambiguator(ATBTOK)
    monkeypatch.setattr(
        "gliner2.processing.word_splitter._arabic_disambiguator",
        lambda: engine,
    )
    splitter = SegmentingSplitter(languages=("ar", "en"))
    text = "لبغداد وقتل والشرطة واعتقلتها للبيت بغداد واشنطن وزير"
    tokens = list(splitter(text, lower=False))
    assert _surfaces(text, tokens) == [
        "ل", "بغداد",
        "و", "قتل",
        "و", "الشرطة",
        "و", "اعتقلت", "ها",
        "ل", "ل", "بيت",
        "بغداد",
        "واشنطن",
        "وزير",
    ]
    assert engine.batches == [[
        "لبغداد", "وقتل", "والشرطة", "واعتقلتها", "للبيت", "بغداد", "واشنطن", "وزير",
    ]]


def test_rewritten_camel_piece_keeps_the_whitespace_word(caplog):
    caplog.set_level(logging.WARNING)

    def segment(_run):
        return ["أَنْتَعِش"]

    splitter = SegmentingSplitter(languages=("ar",), segmenters={"ar": segment})
    text = "انتعش"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "non-partition" in caplog.text


def test_missing_camel_keeps_the_whitespace_word(monkeypatch, caplog):
    caplog.set_level(logging.WARNING)
    monkeypatch.setattr(
        "gliner2.processing.word_splitter._arabic_disambiguator",
        lambda: None,
    )
    splitter = SegmentingSplitter(languages=("ar",))
    text = "والشرطة"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]
    assert "unavailable" in caplog.text


def test_noan_stays_one_token(monkeypatch):
    engine = _Disambiguator({"واشنطن": "NOAN"})
    monkeypatch.setattr(
        "gliner2.processing.word_splitter._arabic_disambiguator",
        lambda: engine,
    )
    assert _camel_atbtok(["واشنطن"]) == [["واشنطن"]]
    splitter = SegmentingSplitter(languages=("ar",))
    text = "واشنطن"
    assert list(splitter(text, lower=False)) == [(text, 0, len(text))]


def test_only_ar_does_not_call_lid_and_splits_every_arabic_run():
    def lid(_text):
        raise AssertionError("lid")

    def segment(run):
        if run == "والشرطة":
            return ["و", "الشرطة"]
        return [run]

    splitter = SegmentingSplitter(languages=("ar", "en"), segmenters={"ar": segment}, lid=lid)
    text = "Hello والشرطة"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["Hello", "و", "الشرطة"]


def test_lid_chooses_camel_or_zwnj_or_whitespace():
    calls = []

    def segment(run):
        calls.append(run)
        if run == "والشرطة":
            return ["و", "الشرطة"]
        return [run]

    arabic = SegmentingSplitter(
        languages=("ar", "fa"),
        segmenters={"ar": segment},
        lid=lambda _text: "ar",
    )
    assert _surfaces("والشرطة", list(arabic("والشرطة", lower=False))) == ["و", "الشرطة"]
    assert calls == ["والشرطة"]

    farsi = SegmentingSplitter(
        languages=("ar", "fa"),
        segmenters={"ar": segment},
        lid=lambda _text: "fa",
    )
    text = "کتاب\u200cهای"
    assert _surfaces(text, list(farsi(text, lower=False))) == ["کتاب", "های"]
    assert calls == ["والشرطة"]

    other = SegmentingSplitter(
        languages=("ar", "fa"),
        segmenters={"ar": segment},
        lid=lambda _text: "ur",
    )
    assert list(other(text, lower=False)) == [(text, 0, len(text))]
    arabic = "والشرطة"
    assert list(other(arabic, lower=False)) == [(arabic, 0, len(arabic))]


def test_lid_is_one_call_per_sample_and_is_logged(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    seen = []

    def lid(text):
        seen.append(text)
        return "fas"

    splitter = SegmentingSplitter(languages=("ar", "fa", "en"), lid=lid)
    text = "کتاب\u200cهای فارسی"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["کتاب", "های", "فارسی"]
    assert seen == [text]
    assert "arabic-script choice -> sample LID" in caplog.text


def test_real_lid_routes_a_sample():
    """lumi is the sample identifier when the caller does not pass one."""
    seen = []

    def segment(run):
        seen.append(run)
        if run == "والشرطة":
            return ["و", "الشرطة"]
        return [run]

    splitter = SegmentingSplitter(languages=("ar", "fa"), segmenters={"ar": segment})
    arabic = "قتل والشرطة في بغداد"
    assert "و" in _surfaces(arabic, list(splitter(arabic, lower=False)))
    assert "والشرطة" in seen
    seen.clear()
    farsi = "کتاب\u200cهای فارسی در تهران"
    assert _surfaces(farsi, list(splitter(farsi, lower=False))) == ["کتاب", "های", "فارسی", "در", "تهران"]
    assert seen == []


def test_mixed_sample_uses_script_not_one_splitter():
    def thai(run):
        assert run == "สวัสดี"
        return ["สวั", "สดี"]

    def chinese(run):
        assert run == "中国"
        return ["中国"]

    def arabic(run):
        assert run == "والشرطة"
        return ["و", "الشرطة"]

    splitter = SegmentingSplitter(
        languages=("ar", "en", "zh", "th"),
        segmenters={"th": thai, "zh": chinese, "ar": arabic},
    )
    text = "Hello สวัสดี 中国 والشرطة"
    tokens = list(splitter(text, lower=True))
    assert [token for token, _, _ in tokens] == ["hello", "สวั", "สดี", "中国", "و", "الشرطة"]
    assert tokens[0][1] == 0
    assert tokens[-1][2] == len(text)
    for token, start, end in tokens:
        assert text[start:end].lower() == token
