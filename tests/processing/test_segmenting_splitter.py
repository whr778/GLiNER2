"""Constructive and destructive cuts for every segmenter.

Constructive: the pieces are a finer partition of the original string, so the
inner gold span lands on token edges. Destructive: the pieces are a coarser
partition, still made of original slices, so the cut is kept and the inner
span does not land on an edge. A cut that rewrites the string is not a
partition; the whitespace tokens are kept instead.
"""

import importlib.util
import logging

import pytest

from gliner2.processing.word_splitter import (
    REFINER_LANGUAGES,
    SegmentingSplitter,
    WhitespaceTokenSplitter,
    _cover_spans,
    resolve_word_splitter,
)

# lang, text, fine pieces, coarse pieces, inner gold surface
CASES = [
    (
        "km",
        "ខ្ញុំទៅសាលារៀន",
        ["ខ្ញុំ", "ទៅ", "សាលា", "រៀន"],
        ["ខ្ញុំទៅ", "សាលារៀន"],
        "ទៅ",
    ),
    (
        "th",
        "สวัสดีครับวันนี้อากาศดี",
        ["สวัสดี", "ครับ", "วันนี้", "อากาศ", "ดี"],
        ["สวัสดีครับ", "วันนี้อากาศดี"],
        "ครับ",
    ),
    (
        "lo",
        "ສະບາຍດີມື້ນີ້ອາກາດດີ",
        ["ສະບາຍດີ", "ມື້ນີ້", "ອາກາດດີ"],
        ["ສະບາຍດີມື້ນີ້", "ອາກາດດີ"],
        "ມື້ນີ້",
    ),
    (
        "my",
        "မင်္ဂလာပါခင်ဗျာ",
        ["မင်္ဂလာ", "ပါ", "ခင်ဗျာ"],
        ["မင်္ဂလာပါ", "ခင်ဗျာ"],
        "ပါ",
    ),
    (
        "zh",
        "中国国家主席",
        ["中国", "国家", "主席"],
        ["中国国家", "主席"],
        "国家",
    ),
    (
        "ja",
        "東京に行く",
        ["東京", "に", "行く"],
        ["東京に", "行く"],
        "に",
    ),
    (
        "ko",
        "한국어문장",
        ["한국", "어", "문장"],
        ["한국어", "문장"],
        "어",
    ),
]

MERGERS = {"zh", "ja", "ko"}


def _offsets(text, parts):
    assert "".join(parts) == text
    pos = 0
    tokens = []
    for part in parts:
        tokens.append((part, pos, pos + len(part)))
        pos += len(part)
    return tokens


def _slices(text, tokens):
    for token, start, end in tokens:
        assert text[start:end] == token
    assert tokens[0][1] == 0
    assert tokens[-1][2] == len(text)


def _aligns(tokens, start, end):
    for i, (_, token_start, _) in enumerate(tokens):
        if token_start != start:
            continue
        for j in range(i, len(tokens)):
            if tokens[j][2] == end:
                return True
            if tokens[j][2] > end:
                break
    return False


def _cut(lang, text, parts):
    def segment(run, expected=text, pieces=parts):
        assert run == expected
        return pieces

    splitter = SegmentingSplitter(languages=(lang,), segmenters={lang: segment})
    return list(splitter(text, lower=False))


@pytest.mark.parametrize("lang,text,fine,coarse,inner", CASES, ids=[case[0] for case in CASES])
def test_constructive_cut_lands_inner_span(lang, text, fine, coarse, inner, caplog):
    caplog.set_level(logging.WARNING)
    tokens = _cut(lang, text, fine)
    _slices(text, tokens)
    assert tokens == _offsets(text, fine)
    start = text.index(inner)
    assert _aligns(tokens, start, start + len(inner))
    assert "segmenter" not in caplog.text


@pytest.mark.parametrize("lang,text,fine,coarse,inner", CASES, ids=[case[0] for case in CASES])
def test_destructive_cut_keeps_partition_and_drops_inner_span(lang, text, fine, coarse, inner, caplog):
    caplog.set_level(logging.WARNING)
    tokens = _cut(lang, text, coarse)
    _slices(text, tokens)
    assert tokens == _offsets(text, coarse)
    start = text.index(inner)
    assert not _aligns(tokens, start, start + len(inner))
    assert "segmenter" not in caplog.text
    whitespace = list(WhitespaceTokenSplitter()(text, lower=False))
    assert tokens != whitespace


@pytest.mark.parametrize("lang,text,fine,coarse,inner", CASES, ids=[case[0] for case in CASES])
def test_rewritten_cut_falls_back_to_whitespace(lang, text, fine, coarse, inner, caplog):
    caplog.set_level(logging.WARNING)

    def segment(run, expected=text):
        assert run == expected
        return [expected[:-1] + "X"]

    splitter = SegmentingSplitter(languages=(lang,), segmenters={lang: segment})
    with caplog.at_level(logging.WARNING):
        tokens = list(splitter(text, lower=False))
    whitespace = list(WhitespaceTokenSplitter()(text, lower=False))
    assert tokens == whitespace
    assert "returned a non-partition" in caplog.text
    start = text.index(inner)
    if lang in MERGERS:
        assert _aligns(tokens, start, start + len(inner))
    else:
        assert not _aligns(tokens, start, start + len(inner))


def test_khmer_does_not_cross_a_space():
    text = "ខ្ញុំ ទៅ"
    seen = []

    def segment(run):
        seen.append(run)
        return [run]

    tokens = list(SegmentingSplitter(languages=("km",), segmenters={"km": segment})(text, lower=False))
    assert seen == ["ខ្ញុំ", "ទៅ"]
    assert [token for token, _, _ in tokens] == ["ខ្ញុំ", "ទៅ"]
    assert tokens[0] == ("ខ្ញុំ", 0, len("ខ្ញុំ"))


def test_khmer_mixed_with_latin_splits_only_the_khmer_run():
    text = "Appleខ្ញុំ"

    def segment(run):
        assert run == "ខ្ញុំ"
        return ["ខ្ញុំ"]

    tokens = list(SegmentingSplitter(languages=("km",), segmenters={"km": segment})(text, lower=False))
    assert tokens == [("Apple", 0, 5), ("ខ្ញុំ", 5, len(text))]


def test_khmer_failed_cut_keeps_the_glued_parent_token():
    text = "Appleខ្ញុំ"

    def segment(run):
        return [run + "X"]

    tokens = list(SegmentingSplitter(languages=("km",), segmenters={"km": segment})(text, lower=False))
    assert tokens == [(text, 0, len(text))]


def test_khmer_non_partition_warns_once(caplog):
    caplog.set_level(logging.WARNING)

    def segment(run):
        return ["X"]

    splitter = SegmentingSplitter(languages=("km",), segmenters={"km": segment})
    with caplog.at_level(logging.WARNING):
        tokens = list(splitter("ខ្ញុំ ទៅ", lower=False))
    assert tokens == list(WhitespaceTokenSplitter()("ខ្ញុំ ទៅ", lower=False))
    assert caplog.text.count("returned a non-partition") == 1


def test_missing_segmenter_warns_and_matches_whitespace(caplog):
    caplog.set_level(logging.WARNING)

    def segment(run):
        return None

    text = "ខ្ញុំទៅសាលារៀន"
    splitter = SegmentingSplitter(languages=("km",), segmenters={"km": segment})
    with caplog.at_level(logging.WARNING):
        tokens = list(splitter(text, lower=False))
    assert tokens == [(text, 0, len(text))]
    assert "unavailable" in caplog.text


def test_lower_does_not_move_offsets():
    text = "NYC ខ្ញុំ"

    def segment(run):
        return [run]

    tokens = list(SegmentingSplitter(languages=("km",), segmenters={"km": segment})(text, lower=True))
    assert tokens[0] == ("nyc", 0, 3)
    assert text[tokens[1][1] : tokens[1][2]] == "ខ្ញុំ"


def test_farsi_zwnj_constructive_split():
    text = "کتاب\u200cهای فارسی"
    tokens = list(SegmentingSplitter(languages=("fa",))(text, lower=False))
    assert tokens == [
        ("کتاب", 0, 4),
        ("های", 5, 8),
        ("فارسی", 9, 14),
    ]
    assert _aligns(tokens, 0, 4)
    assert _aligns(tokens, 0, 8)


def test_farsi_destructive_segmenter_keeps_the_compound(caplog):
    caplog.set_level(logging.WARNING)
    text = "کتاب\u200cهای"

    def segment(run):
        return [run + "X"]

    splitter = SegmentingSplitter(languages=("fa",), segmenters={"fa": segment})
    with caplog.at_level(logging.WARNING):
        tokens = list(splitter(text, lower=False))
    assert tokens == [(text, 0, len(text))]
    assert not _aligns(tokens, 0, 4)
    assert "returned a non-partition" in caplog.text


def test_farsi_does_not_split_indic_zwnj():
    text = "र\u200cا"
    segmented = list(SegmentingSplitter(languages=("fa",))(text, lower=False))
    whitespace = list(WhitespaceTokenSplitter()(text, lower=False))
    assert segmented == whitespace
    assert segmented == [(text, 0, len(text))]


def test_default_does_not_merge_chinese_or_change_english():
    chinese = "中国国家主席"
    english = "Dr. Smith-Jones met @ann at foo@bar.com, https://x.org/a?b=1 (2024)!"
    splitter = resolve_word_splitter("segmented")
    assert splitter.languages == REFINER_LANGUAGES
    for text in (chinese, english):
        assert list(splitter(text, lower=True)) == list(WhitespaceTokenSplitter()(text, lower=True))


def test_segmented_spec_selects_languages():
    splitter = resolve_word_splitter("segmented:km,zh")
    assert splitter.languages == ("km", "zh")
    with pytest.raises(ValueError, match="Unknown segment language"):
        resolve_word_splitter("segmented:xx")
    with pytest.raises(ValueError, match="language list"):
        resolve_word_splitter("segmented:")


def test_korean_overlapping_analysis_collapses_to_the_surface():
    # 입니다 analyzed as 이 at [5, 6) and a rewritten ᆸ니다 at [5, 8).
    covered = _cover_spans([(0, 3), (3, 5), (5, 6), (5, 8)], 8)
    assert covered == [(0, 3), (3, 5), (5, 8)]
    assert _cover_spans([(0, 1), (2, 3)], 3) is None


def test_urls_stay_one_token_when_mergers_are_on():
    text = "visit https://example.com today foo@bar.com"
    splitter = SegmentingSplitter(languages=("zh", "ja", "ko", "km", "th", "lo", "my", "fa"))
    assert list(splitter(text, lower=True)) == list(WhitespaceTokenSplitter()(text, lower=True))


LIBRARY_CASES = [
    ("km", "khmernltk", "ខ្ញុំទៅសាលារៀន", "refiner"),
    ("th", "pythainlp", "สวัสดีครับวันนี้อากาศดี", "refiner"),
    ("lo", "laonlp", "ສະບາຍດີມື້ນີ້ອາກາດດີ", "refiner"),
    ("my", "pyidaungsu", "မင်္ဂလာပါခင်ဗျာ", "refiner"),
    ("zh", "jieba3", "中国国家主席访问美国", "merger"),
    ("ja", "janome", "東京に行く", "merger"),
    ("ko", "kiwipiepy", "한국어문장입니다", "merger"),
]


@pytest.mark.parametrize("lang,module,text,kind", LIBRARY_CASES, ids=[case[0] for case in LIBRARY_CASES])
def test_installed_segmenter_returns_a_partition(lang, module, text, kind):
    """The real dictionary, when installed, must cut the run and keep every character."""
    if importlib.util.find_spec(module) is None:
        pytest.skip(f"{module} is not installed")
    tokens = list(SegmentingSplitter(languages=(lang,))(text, lower=False))
    _slices(text, tokens)
    whitespace = list(WhitespaceTokenSplitter()(text, lower=False))
    if kind == "refiner":
        assert len(tokens) > len(whitespace)
    else:
        assert len(tokens) < len(whitespace)
