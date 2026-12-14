"""Language specs for SegmentingSplitter.

``en`` stays on the whitespace splitter. ``ar`` keeps a CAMeL piece only when
it is a slice of the original word. ``fa`` splits on ZWNJ. ``vi`` joins spaced
syllables and is off until named. Script chooses inside one sample. Sample LID
runs only when two named languages share a script (``ar``+``fa``, or ``vi``
plus a whitespace language).
"""

import logging

import pytest

from gliner2.processing import word_splitter as word_splitter_mod
from gliner2.processing.word_splitter import (
    KNOWN_SEGMENT_LANGUAGES,
    REFINER_LANGUAGES,
    SegmentingSplitter,
    WhitespaceTokenSplitter,
    _align_camel_pieces,
    _align_spaced_pieces,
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
    with pytest.raises(ValueError, match="Unknown segment language"):
        resolve_word_splitter("segmented:*,hi")
    with pytest.raises(ValueError, match="language list"):
        resolve_word_splitter("segmented:")


def test_star_and_any_name_every_known_language(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    star = resolve_word_splitter("segmented:*")
    any_spec = resolve_word_splitter("segmented: ANY")
    assert star.languages == KNOWN_SEGMENT_LANGUAGES
    assert any_spec.languages == KNOWN_SEGMENT_LANGUAGES
    assert star._all_languages and any_spec._all_languages
    assert "word_splitter * -> every known segmenter" in caplog.text
    assert "han choice -> sample LID" in caplog.text
    assert "latin choice -> sample LID" in caplog.text
    assert resolve_word_splitter("segmented").languages == REFINER_LANGUAGES


def test_star_picks_the_sample_segmenter_and_keeps_whitespace_on_a_miss():
    calls = []
    lid_calls = []

    def make(lang):
        def segment(run):
            calls.append((lang, run))
            return [run]
        return segment

    def lid(text):
        lid_calls.append(text)
        if text.startswith("Hello"):
            return "en"
        if text == "中国":
            return "zh"
        if text == "日本":
            return "ja"
        if text == "漢字":
            return "ko"
        if "मुंबई" in text:
            return None
        if text == "thành phố":
            return "vi"
        if text == "สวัสดี":
            return "en"
        return None

    splitter = SegmentingSplitter(
        languages=KNOWN_SEGMENT_LANGUAGES,
        segmenters={code: make(code) for code in ("zh", "ja", "vi", "hi", "th")},
        lid=lid,
    )
    english = "Hello city"
    assert list(splitter(english, lower=False)) == list(
        WhitespaceTokenSplitter()(english, lower=False)
    )
    assert calls == []

    hindi = "मुंबई-पुणे"
    assert list(splitter(hindi, lower=False)) == [(hindi, 0, len(hindi))]
    assert calls == []

    vietnamese = "thành phố"
    assert _surfaces(vietnamese, list(splitter(vietnamese, lower=False))) == [vietnamese]
    assert calls == [("vi", vietnamese)]

    calls.clear()
    thai = "สวัสดี"
    assert _surfaces(thai, list(splitter(thai, lower=False))) == [thai]
    assert calls == [("th", thai)]

    calls.clear()
    assert _surfaces("中国", list(splitter("中国", lower=False))) == ["中国"]
    assert calls == [("zh", "中国")]

    calls.clear()
    assert _surfaces("日本", list(splitter("日本", lower=False))) == ["日本"]
    assert calls == [("ja", "日本")]

    calls.clear()
    assert _surfaces("漢字", list(splitter("漢字", lower=False))) == ["漢", "字"]
    assert calls == []
    assert lid_calls == [english, hindi, vietnamese, thai, "中国", "日本", "漢字"]


def test_chinese_alone_merges_han_without_calling_lid():
    def lid(_text):
        raise AssertionError("lid")

    def segment(run):
        assert run == "中国"
        return ["中国"]

    splitter = SegmentingSplitter(languages=("zh",), segmenters={"zh": segment}, lid=lid)
    assert _surfaces("中国", list(splitter("中国", lower=False))) == ["中国"]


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


def test_align_spaced_pieces_keeps_the_source_space():
    run = "Chàng trai 9x Quảng Trị khởi nghiệp từ nấm sò"
    pieces = ["Chàng", "trai", "9", "x", "Quảng Trị", "khởi nghiệp", "từ", "nấm", "sò"]
    rel = _align_spaced_pieces(run, pieces)
    assert rel is not None
    assert [run[start:end] for start, end in rel] == pieces
    assert _align_spaced_pieces("thành phố", ["thành_phố"]) == [(0, len("thành phố"))]
    assert _align_spaced_pieces("Hà Nội, Việt Nam", ["Hà Nội", ",", "Việt Nam"]) == [
        (0, len("Hà Nội")),
        (len("Hà Nội"), len("Hà Nội") + 1),
        (len("Hà Nội, "), len("Hà Nội, Việt Nam")),
    ]
    assert _align_spaced_pieces("thành phố", ["thanh pho"]) is None
    assert _align_spaced_pieces("thành phố", "thành_phố") is None


def test_vietnamese_joins_syllables_as_source_slices():
    def segment(run):
        assert run == "thành phố Hồ Chí Minh"
        return ["thành_phố", "Hồ Chí Minh"]

    splitter = SegmentingSplitter(languages=("vi",), segmenters={"vi": segment})
    text = "thành phố Hồ Chí Minh"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["thành phố", "Hồ Chí Minh"]


def test_vietnamese_rewrite_keeps_whitespace_tokens(caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")

    def segment(_run):
        return ["thanh pho"]

    splitter = SegmentingSplitter(languages=("vi",), segmenters={"vi": segment})
    text = "thành phố Hồ Chí Minh"
    assert list(splitter(text, lower=False)) == list(WhitespaceTokenSplitter()(text, lower=False))
    assert "segmenter vi returned a non-partition" in caplog.text


def test_vietnamese_is_off_until_named():
    def boom(_run):
        raise AssertionError("vi")

    splitter = SegmentingSplitter(segmenters={"vi": boom})
    text = "thành phố Hồ Chí Minh"
    assert splitter.languages == REFINER_LANGUAGES
    assert list(splitter(text, lower=False)) == list(WhitespaceTokenSplitter()(text, lower=False))


def test_vietnamese_alias_and_log(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    splitter = resolve_word_splitter("segmented:vie")
    assert splitter.languages == ("vi",)
    assert "vi -> underthesea word_tokenize" in caplog.text
    assert "sample LID" not in caplog.text


def test_vietnamese_and_english_use_sample_lid(caplog):
    caplog.set_level(logging.INFO, logger="gliner2.processing.word_splitter")
    seen = []

    def segment(run):
        seen.append(run)
        return ["thành phố"]

    def lid(text):
        return "en" if text.startswith("Hello") else "vie"

    splitter = SegmentingSplitter(
        languages=("vi", "en"), segmenters={"vi": segment}, lid=lid
    )
    assert "latin choice -> sample LID" in caplog.text
    english = "Hello city"
    assert list(splitter(english, lower=False)) == list(WhitespaceTokenSplitter()(english, lower=False))
    assert seen == []
    text = "thành phố"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["thành phố"]
    assert seen == [text]


def test_vietnamese_alone_does_not_call_lid():
    def lid(_text):
        raise AssertionError("lid")

    def segment(run):
        return ["thành phố"] if run == "thành phố" else [run]

    splitter = SegmentingSplitter(languages=("vi",), segmenters={"vi": segment}, lid=lid)
    text = "thành phố"
    assert _surfaces(text, list(splitter(text, lower=False))) == ["thành phố"]


def test_vietnamese_stops_at_a_newline_and_at_another_script():
    seen = []

    def segment(run):
        seen.append(run)
        return [run]

    splitter = SegmentingSplitter(languages=("vi",), segmenters={"vi": segment})
    lines = "thành phố\nHồ Chí Minh"
    assert _surfaces(lines, list(splitter(lines, lower=False))) == ["thành phố", "Hồ Chí Minh"]
    assert seen == ["thành phố", "Hồ Chí Minh"]
    seen.clear()
    mixed = "thành phố สวัสดี"
    tokens = list(splitter(mixed, lower=False))
    assert [token for token, _, _ in tokens] == ["thành phố", "สวัสดี"]
    assert seen == ["thành phố"]
    for token, start, end in tokens:
        assert mixed[start:end] == token


def test_vietnamese_unavailable_keeps_whitespace(monkeypatch, caplog):
    caplog.set_level(logging.WARNING, logger="gliner2.processing.word_splitter")
    monkeypatch.setitem(word_splitter_mod._BUILTIN, "vi", lambda _run: None)
    splitter = resolve_word_splitter("segmented:vi")
    text = "thành phố Hồ Chí Minh"
    assert list(splitter(text, lower=False)) == list(WhitespaceTokenSplitter()(text, lower=False))
    assert "segmenter vi unavailable" in caplog.text


def test_real_underthesea_matches_the_traced_sentences():
    pytest.importorskip("underthesea")
    splitter = resolve_word_splitter("segmented:vi")
    traced = {
        "Chàng trai 9x Quảng Trị khởi nghiệp từ nấm sò": [
            "Chàng",
            "trai",
            "9",
            "x",
            "Quảng Trị",
            "khởi nghiệp",
            "từ",
            "nấm",
            "sò",
        ],
        "Hà Nội, Việt Nam": ["Hà Nội", ",", "Việt Nam"],
        "thành phố Hồ Chí Minh": ["thành phố", "Hồ Chí Minh"],
        "Tôi đang học tiếng Việt.": ["Tôi", "đang", "học", "tiếng", "Việt", "."],
    }
    for text, expected in traced.items():
        assert _surfaces(text, list(splitter(text, lower=False))) == expected
