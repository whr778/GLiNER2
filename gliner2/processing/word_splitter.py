"""Word-boundary splitters used before subword tokenization.

A splitter is any callable with signature
``(text: str, lower: bool = True) -> Iterator[tuple[str, int, int]]``.
Each yield is ``(token, start, end)`` where ``start``/``end`` are exclusive-end
character offsets into the **original** ``text``. Lower-case only the token
value when ``lower=True``; never mutate the source string first, because
Unicode case folding can change length and corrupt offsets.
"""

from __future__ import annotations

import importlib
import logging
import re
import sys
import unicodedata
from typing import Any, Callable, Iterator, List, Optional, Pattern, Sequence, Tuple, Union

from gliner2._native import FAST_CORE, FAST_WHITESPACE_AVAILABLE

WordSplitter = Callable[[str, bool], Iterator[Tuple[str, int, int]]]
WordSplitterSpec = Union[str, WordSplitter, type]

# Precomputed compact Unicode combining-mark (General_Category M*) ranges for
# fast cold-start import without scanning all 1,114,112 code points. For any
# other Unicode database version, compact ranges are built once lazily.
_PRECOMPUTED_COMBINING_MARK_RANGES = {
    "15.0.0": (
        "\u0300-\u036f\u0483-\u0489\u0591-\u05bd\u05bf\u05c1-\u05c2\u05c4-\u05c5\u05c7"
        "\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e4\u06e7-\u06e8\u06ea-\u06ed"
        "\u0711\u0730-\u074a\u07a6-\u07b0\u07eb-\u07f3\u07fd\u0816-\u0819\u081b-\u0823"
        "\u0825-\u0827\u0829-\u082d\u0859-\u085b\u0898-\u089f\u08ca-\u08e1\u08e3-\u0903"
        "\u093a-\u093c\u093e-\u094f\u0951-\u0957\u0962-\u0963\u0981-\u0983\u09bc\u09be-\u09c4"
        "\u09c7-\u09c8\u09cb-\u09cd\u09d7\u09e2-\u09e3\u09fe\u0a01-\u0a03\u0a3c\u0a3e-\u0a42"
        "\u0a47-\u0a48\u0a4b-\u0a4d\u0a51\u0a70-\u0a71\u0a75\u0a81-\u0a83\u0abc\u0abe-\u0ac5"
        "\u0ac7-\u0ac9\u0acb-\u0acd\u0ae2-\u0ae3\u0afa-\u0aff\u0b01-\u0b03\u0b3c\u0b3e-\u0b44"
        "\u0b47-\u0b48\u0b4b-\u0b4d\u0b55-\u0b57\u0b62-\u0b63\u0b82\u0bbe-\u0bc2\u0bc6-\u0bc8"
        "\u0bca-\u0bcd\u0bd7\u0c00-\u0c04\u0c3c\u0c3e-\u0c44\u0c46-\u0c48\u0c4a-\u0c4d"
        "\u0c55-\u0c56\u0c62-\u0c63\u0c81-\u0c83\u0cbc\u0cbe-\u0cc4\u0cc6-\u0cc8\u0cca-\u0ccd"
        "\u0cd5-\u0cd6\u0ce2-\u0ce3\u0cf3\u0d00-\u0d03\u0d3b-\u0d3c\u0d3e-\u0d44\u0d46-\u0d48"
        "\u0d4a-\u0d4d\u0d57\u0d62-\u0d63\u0d81-\u0d83\u0dca\u0dcf-\u0dd4\u0dd6\u0dd8-\u0ddf"
        "\u0df2-\u0df3\u0e31\u0e34-\u0e3a\u0e47-\u0e4e\u0eb1\u0eb4-\u0ebc\u0ec8-\u0ece"
        "\u0f18-\u0f19\u0f35\u0f37\u0f39\u0f3e-\u0f3f\u0f71-\u0f84\u0f86-\u0f87\u0f8d-\u0f97"
        "\u0f99-\u0fbc\u0fc6\u102b-\u103e\u1056-\u1059\u105e-\u1060\u1062-\u1064\u1067-\u106d"
        "\u1071-\u1074\u1082-\u108d\u108f\u109a-\u109d\u135d-\u135f\u1712-\u1715\u1732-\u1734"
        "\u1752-\u1753\u1772-\u1773\u17b4-\u17d3\u17dd\u180b-\u180d\u180f\u1885-\u1886\u18a9"
        "\u1920-\u192b\u1930-\u193b\u1a17-\u1a1b\u1a55-\u1a5e\u1a60-\u1a7c\u1a7f\u1ab0-\u1ace"
        "\u1b00-\u1b04\u1b34-\u1b44\u1b6b-\u1b73\u1b80-\u1b82\u1ba1-\u1bad\u1be6-\u1bf3"
        "\u1c24-\u1c37\u1cd0-\u1cd2\u1cd4-\u1ce8\u1ced\u1cf4\u1cf7-\u1cf9\u1dc0-\u1dff"
        "\u20d0-\u20f0\u2cef-\u2cf1\u2d7f\u2de0-\u2dff\u302a-\u302f\u3099-\u309a\ua66f-\ua672"
        "\ua674-\ua67d\ua69e-\ua69f\ua6f0-\ua6f1\ua802\ua806\ua80b\ua823-\ua827\ua82c"
        "\ua880-\ua881\ua8b4-\ua8c5\ua8e0-\ua8f1\ua8ff\ua926-\ua92d\ua947-\ua953\ua980-\ua983"
        "\ua9b3-\ua9c0\ua9e5\uaa29-\uaa36\uaa43\uaa4c-\uaa4d\uaa7b-\uaa7d\uaab0\uaab2-\uaab4"
        "\uaab7-\uaab8\uaabe-\uaabf\uaac1\uaaeb-\uaaef\uaaf5-\uaaf6\uabe3-\uabea\uabec-\uabed"
        "\ufb1e\ufe00-\ufe0f\ufe20-\ufe2f\U000101fd\U000102e0\U00010376-\U0001037a"
        "\U00010a01-\U00010a03\U00010a05-\U00010a06\U00010a0c-\U00010a0f\U00010a38-\U00010a3a"
        "\U00010a3f\U00010ae5-\U00010ae6\U00010d24-\U00010d27\U00010eab-\U00010eac"
        "\U00010efd-\U00010eff\U00010f46-\U00010f50\U00010f82-\U00010f85\U00011000-\U00011002"
        "\U00011038-\U00011046\U00011070\U00011073-\U00011074\U0001107f-\U00011082"
        "\U000110b0-\U000110ba\U000110c2\U00011100-\U00011102\U00011127-\U00011134"
        "\U00011145-\U00011146\U00011173\U00011180-\U00011182\U000111b3-\U000111c0"
        "\U000111c9-\U000111cc\U000111ce-\U000111cf\U0001122c-\U00011237\U0001123e\U00011241"
        "\U000112df-\U000112ea\U00011300-\U00011303\U0001133b-\U0001133c\U0001133e-\U00011344"
        "\U00011347-\U00011348\U0001134b-\U0001134d\U00011357\U00011362-\U00011363"
        "\U00011366-\U0001136c\U00011370-\U00011374\U00011435-\U00011446\U0001145e"
        "\U000114b0-\U000114c3\U000115af-\U000115b5\U000115b8-\U000115c0\U000115dc-\U000115dd"
        "\U00011630-\U00011640\U000116ab-\U000116b7\U0001171d-\U0001172b\U0001182c-\U0001183a"
        "\U00011930-\U00011935\U00011937-\U00011938\U0001193b-\U0001193e\U00011940"
        "\U00011942-\U00011943\U000119d1-\U000119d7\U000119da-\U000119e0\U000119e4"
        "\U00011a01-\U00011a0a\U00011a33-\U00011a39\U00011a3b-\U00011a3e\U00011a47"
        "\U00011a51-\U00011a5b\U00011a8a-\U00011a99\U00011c2f-\U00011c36\U00011c38-\U00011c3f"
        "\U00011c92-\U00011ca7\U00011ca9-\U00011cb6\U00011d31-\U00011d36\U00011d3a"
        "\U00011d3c-\U00011d3d\U00011d3f-\U00011d45\U00011d47\U00011d8a-\U00011d8e"
        "\U00011d90-\U00011d91\U00011d93-\U00011d97\U00011ef3-\U00011ef6\U00011f00-\U00011f01"
        "\U00011f03\U00011f34-\U00011f3a\U00011f3e-\U00011f42\U00013440\U00013447-\U00013455"
        "\U00016af0-\U00016af4\U00016b30-\U00016b36\U00016f4f\U00016f51-\U00016f87"
        "\U00016f8f-\U00016f92\U00016fe4\U00016ff0-\U00016ff1\U0001bc9d-\U0001bc9e"
        "\U0001cf00-\U0001cf2d\U0001cf30-\U0001cf46\U0001d165-\U0001d169\U0001d16d-\U0001d172"
        "\U0001d17b-\U0001d182\U0001d185-\U0001d18b\U0001d1aa-\U0001d1ad\U0001d242-\U0001d244"
        "\U0001da00-\U0001da36\U0001da3b-\U0001da6c\U0001da75\U0001da84\U0001da9b-\U0001da9f"
        "\U0001daa1-\U0001daaf\U0001e000-\U0001e006\U0001e008-\U0001e018\U0001e01b-\U0001e021"
        "\U0001e023-\U0001e024\U0001e026-\U0001e02a\U0001e08f\U0001e130-\U0001e136\U0001e2ae"
        "\U0001e2ec-\U0001e2ef\U0001e4ec-\U0001e4ef\U0001e8d0-\U0001e8d6\U0001e944-\U0001e94a"
        "\U000e0100-\U000e01ef"
    ),
}

# Scripts written without whitespace word delimiters. Each character is its own token,
# because a run of them would otherwise become ONE token and no entity span inside it could
# ever align -- `_find_sublist` matches token SUBSEQUENCES, so `美国` cannot be found inside
# a single `中国国家主席访问美国` token. Defined once and interpolated; the ranges used to be
# repeated three times inside one pattern, which is how the extension blocks below came to be
# missing from it.
_CJK_RANGES = (
    "\u4e00-\u9fff"      # CJK Unified Ideographs
    "\u3400-\u4dbf"      # CJK Unified Ideographs Extension A
    "\uf900-\ufaff"      # CJK Compatibility Ideographs
    "\U00020000-\U0002a6df"  # Extension B -- outside the BMP
    "\U0002a700-\U0002ebef"  # Extensions C-F
    "\u3040-\u309f"      # Hiragana
    "\u30a0-\u30ff"      # Katakana
    "\u31f0-\u31ff"      # Katakana Phonetic Extensions
    "\uff66-\uff9d"      # Halfwidth Katakana
    "\u3100-\u312f"      # Bopomofo
    "\uac00-\ud7af"      # Hangul Syllables
    "\u1100-\u11ff"      # Hangul Jamo
    "\u3130-\u318f"      # Hangul Compatibility Jamo
)


def _build_combining_mark_ranges() -> str:
    cached = _PRECOMPUTED_COMBINING_MARK_RANGES.get(unicodedata.unidata_version)
    if cached is not None:
        return cached
    marks = [
        code
        for code in range(sys.maxunicode + 1)
        if unicodedata.category(chr(code)).startswith("M")
    ]
    if not marks:
        return ""
    parts = []
    start = end = marks[0]
    for code in marks[1:]:
        if code == end + 1:
            end = code
        else:
            parts.append(chr(start) if start == end else f"{chr(start)}-{chr(end)}")
            start = end = code
    parts.append(chr(start) if start == end else f"{chr(start)}-{chr(end)}")
    return "".join(parts)


class _LazyPattern:
    """Compile a regex pattern on first attribute access rather than at import."""

    __slots__ = ("_factory", "_compiled")

    def __init__(self, factory: Callable[[], Pattern[str]]):
        self._factory = factory
        self._compiled: Optional[Pattern[str]] = None

    def __get__(self, obj: Any, objtype: Any = None) -> Pattern[str]:
        compiled = self._compiled
        if compiled is None:
            compiled = self._factory()
            self._compiled = compiled
        return compiled


# Characters matching ``[a-z0-9._%+-]`` under Python's ``re.IGNORECASE`` (which
# also folds U+0130, U+0131, U+017F, and U+212A into ``[a-z]``).
_EMAIL_LOCAL_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-"
    "\u0130\u0131\u017f\u212a"
)


def _find_email_candidates(
    text: str, domain_pattern: Pattern[str]
) -> List[Tuple[int, int, int]]:
    """Return sorted ``(local_start, at_pos, end_pos)`` for every valid email in ``text``.

    Runs in O(len(text)): because ``@`` belongs to neither the local-part nor
    domain character classes, the left and right scans around distinct ``@``
    characters are strictly disjoint.
    """
    candidates: List[Tuple[int, int, int]] = []
    local_chars = _EMAIL_LOCAL_CHARS
    pos = 0
    while True:
        at = text.find("@", pos)
        if at < 0:
            break
        pos = at + 1
        if at == 0 or text[at - 1] not in local_chars:
            continue
        dom_match = domain_pattern.match(text, pos)
        if dom_match is None:
            continue
        local_start = at - 1
        while local_start > 0 and text[local_start - 1] in local_chars:
            local_start -= 1
        candidates.append((local_start, at, dom_match.end()))
    return candidates


def _compile_whitespace_pattern() -> Pattern[str]:
    # Combining marks (categories Mn, Mc, Me) plus ZWNJ/ZWJ stay attached to the
    # base character rather than stranding as separate tokens; CJK ranges stay
    # one character per token so sub-runs like `美国` align cleanly.
    marks = f"{_build_combining_mark_ranges()}\u200c\u200d"
    return re.compile(
        rf"""(?:https?://[^\s]+|www\.[^\s]+)
        |@[a-z0-9_]+
        |[{_CJK_RANGES}][{marks}]*
        |(?:[^\W{_CJK_RANGES}]|[{marks}])+
         (?:[-_](?:[^\W{_CJK_RANGES}]|[{marks}])+)*
        |\S""",
        re.VERBOSE | re.IGNORECASE,
    )


class WhitespaceTokenSplitter:
    """Fast regex-based tokenizer for text splitting.

    Characters from scripts without whitespace delimiters (Chinese, Japanese, Korean) are
    each matched as an individual token, so a span inside them can align. The non-CJK word
    alternation explicitly EXCLUDES those ranges, so adjacent Latin and CJK do not merge --
    ``Apple公司`` is ``['Apple', '公', '司']``, not one token.

    Combining marks stay attached to the character they modify rather than becoming separate
    tokens. ``CharLevelSplitter`` below remains available for fully character-level use, but
    note it fragments URLs and emails, which this splitter keeps intact.

    KNOWN LIMIT: Thai, Lao, Khmer and Myanmar are written without spaces but their words are
    multi-character, so a run still becomes a single token here. ``SegmentingSplitter`` cuts
    those runs with a dictionary. Marks are no longer severed from their base, which is the
    part a regex can get right.
    """

    __slots__ = ()

    _PATTERN = _LazyPattern(_compile_whitespace_pattern)
    _EMAIL_DOMAIN_PATTERN = _LazyPattern(
        lambda: re.compile(r"[a-z0-9.-]+\.[a-z]{2,}", re.IGNORECASE)
    )

    def split_lists(
        self, text: str, lower: bool = True
    ) -> Tuple[List[str], List[int], List[int]]:
        """Return ``(tokens, starts, ends)`` lists directly without tuple boxing."""
        if FAST_WHITESPACE_AVAILABLE:
            return FAST_CORE.split_whitespace(text, lower)
        tokens: List[str] = []
        starts: List[int] = []
        ends: List[int] = []
        if "@" not in text:
            pattern = self._PATTERN
            if lower:
                for m in pattern.finditer(text):
                    tokens.append(m.group().lower())
                    starts.append(m.start())
                    ends.append(m.end())
            else:
                for m in pattern.finditer(text):
                    tokens.append(m.group())
                    starts.append(m.start())
                    ends.append(m.end())
            return tokens, starts, ends
        for tok, start, end in self._iter_python(text, lower=lower):
            tokens.append(tok)
            starts.append(start)
            ends.append(end)
        return tokens, starts, ends

    def __call__(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        # Match against the original text (the pattern is already case-insensitive)
        # so offsets index the caller's string, then lower-case only the token
        # value. Lower-casing the text first is unsafe because Unicode case
        # folding can change length (e.g. "İ".lower() -> "i\u0307"), which would
        # corrupt the recorded start/end offsets.
        if FAST_WHITESPACE_AVAILABLE:
            tokens, starts, ends = FAST_CORE.split_whitespace(text, lower)
            return zip(tokens, starts, ends)
        return self._iter_python(text, lower)

    def _iter_python(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        pattern = self._PATTERN
        candidates = (
            _find_email_candidates(text, self._EMAIL_DOMAIN_PATTERN) if "@" in text else None
        )
        if not candidates:
            if lower:
                for m in pattern.finditer(text):
                    yield m.group().lower(), m.start(), m.end()
            else:
                for m in pattern.finditer(text):
                    yield m.group(), m.start(), m.end()
            return

        n = len(text)
        pos = 0
        cand_idx = 0
        num_cands = len(candidates)
        while pos < n:
            restarted = False
            for m in pattern.finditer(text, pos):
                start = m.start()
                while cand_idx < num_cands and candidates[cand_idx][1] <= start:
                    cand_idx += 1
                if cand_idx < num_cands:
                    local_start, at_pos, email_end = candidates[cand_idx]
                    if local_start <= start < at_pos and m.end() <= at_pos:
                        tok = text[start:email_end]
                        yield (tok.lower() if lower else tok), start, email_end
                        pos = email_end
                        cand_idx += 1
                        restarted = True
                        break
                tok = m.group()
                yield (tok.lower() if lower else tok), start, m.end()
            if not restarted:
                break


class CharLevelSplitter:
    """Keep Latin words together and treat every other non-space as a token.

    Suitable for languages without whitespace-delimited words, such as Chinese.
    ASCII words, emails, and similar ``[A-Za-z0-9@._-+]`` runs stay intact.
    """

    __slots__ = ()

    _PATTERN = _LazyPattern(lambda: re.compile(r"[A-Za-z0-9@._\-+]+|\S"))

    def split_lists(
        self, text: str, lower: bool = True
    ) -> Tuple[List[str], List[int], List[int]]:
        """Return ``(tokens, starts, ends)`` lists directly without tuple boxing."""
        if FAST_CORE is not None:
            return FAST_CORE.split_char(text, lower)
        tokens: List[str] = []
        starts: List[int] = []
        ends: List[int] = []
        if lower:
            for m in self._PATTERN.finditer(text):
                tokens.append(m.group().lower())
                starts.append(m.start())
                ends.append(m.end())
        else:
            for m in self._PATTERN.finditer(text):
                tokens.append(m.group())
                starts.append(m.start())
                ends.append(m.end())
        return tokens, starts, ends

    def __call__(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        if FAST_CORE is not None:
            tokens, starts, ends = FAST_CORE.split_char(text, lower)
            return zip(tokens, starts, ends)
        return self._iter_python(text, lower)

    def _iter_python(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        pattern = self._PATTERN
        if lower:
            for m in pattern.finditer(text):
                yield m.group().lower(), m.start(), m.end()
        else:
            for m in pattern.finditer(text):
                yield m.group(), m.start(), m.end()


logger = logging.getLogger(__name__)

# Dictionary cuts. Refiners split a whitespace token into smaller slices.
# Mergers join the character tokens WhitespaceTokenSplitter already emitted.
# Vietnamese joins syllables that are already separated by spaces. It is off
# until named. Farsi is a refiner with no dictionary: it only splits on ZWNJ.
# Arabic is off until named: CAMeL decides the clitics, and only slices of the
# original word are kept. Whitespace codes are accepted so a mixed spec can
# name them; they add no segmenter.
REFINER_LANGUAGES = ("th", "lo", "km", "my", "fa")
MERGER_LANGUAGES = ("zh", "ja", "ko")
VIETNAMESE_LANGUAGES = ("vi",)
# Brahmi-script languages. indic-nlp-library tokenizes them. Off until named.
# hi/mr share Devanagari and bn/as share Bengali, so those pairs use sample LID.
INDIC_LANGUAGES = ("as", "bn", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te")
WHITESPACE_LANGUAGES = ("en", "de", "fr", "es", "it", "nl", "pl", "pt", "tr", "kk")
SEGMENT_LANGUAGES = (
    REFINER_LANGUAGES + MERGER_LANGUAGES + ("ar", "ur") + VIETNAMESE_LANGUAGES + INDIC_LANGUAGES
)
KNOWN_SEGMENT_LANGUAGES = SEGMENT_LANGUAGES + WHITESPACE_LANGUAGES

_SPLITTER_LABEL = {
    "ar": "CAMeL MLE atbtok",
    "fa": "ZWNJ split",
    "zh": "jieba3 cut_text",
    "ja": "janome",
    "ko": "kiwipiepy",
    "th": "pythainlp newmm",
    "lo": "laonlp",
    "km": "khmernltk",
    "my": "pyidaungsu",
    "vi": "underthesea word_tokenize",
    "ur": "urduhack word_tokenizer",
}
_SPLITTER_LABEL.update({lang: "indic-nlp-library trivial_tokenize" for lang in INDIC_LANGUAGES})

# ISO 639-2 codes lumi and the corpus census emit, plus the bibliographic duplicates.
_LANG_ALIASES = {
    "ara": "ar",
    "eng": "en",
    "deu": "de",
    "ger": "de",
    "fra": "fr",
    "fre": "fr",
    "spa": "es",
    "ita": "it",
    "nld": "nl",
    "dut": "nl",
    "pol": "pl",
    "por": "pt",
    "tur": "tr",
    "kaz": "kk",
    "zho": "zh",
    "chi": "zh",
    "tha": "th",
    "fas": "fa",
    "per": "fa",
    "jpn": "ja",
    "kor": "ko",
    "lao": "lo",
    "khm": "km",
    "mya": "my",
    "bur": "my",
    "vie": "vi",
    "asm": "as",
    "ben": "bn",
    "guj": "gu",
    "hin": "hi",
    "kan": "kn",
    "mal": "ml",
    "mar": "mr",
    "ori": "or",
    "ory": "or",
    "pan": "pa",
    "tam": "ta",
    "tel": "te",
    "urd": "ur",
}

# Harakat CAMeL strips from atbtok. The slice we keep is still the original surface.
_CAMEL_DIACRITICS = dict.fromkeys(list(range(0x064B, 0x0656)) + [0x0670])
_LID_WARNED = False

_REFINER_FAMILY = {
    "khmer": "km",
    "thai": "th",
    "lao": "lo",
    "myanmar": "my",
}

_HAN = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2A6DF),
    (0x2A700, 0x2EBEF),
    (0x3100, 0x312F),  # Bopomofo, grouped with Han
)
_KANA = (
    (0x3040, 0x309F),
    (0x30A0, 0x30FF),
    (0x31F0, 0x31FF),
    (0xFF66, 0xFF9D),
)
_HANGUL = (
    (0x1100, 0x11FF),
    (0x3130, 0x318F),
    (0xAC00, 0xD7AF),
)
_THAI = ((0x0E00, 0x0E7F),)
_LAO = ((0x0E80, 0x0EFF),)
_KHMER = ((0x1780, 0x17FF), (0x19E0, 0x19FF))
_MYANMAR = ((0x1000, 0x109F), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F))
_ARABIC = (
    (0x0600, 0x06FF),
    (0x0750, 0x077F),
    (0x08A0, 0x08FF),
    (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFF),
)
_DEVANAGARI = ((0x0900, 0x097F),)
_BENGALI = ((0x0980, 0x09FF),)
_GURMUKHI = ((0x0A00, 0x0A7F),)
_GUJARATI = ((0x0A80, 0x0AFF),)
_ODIA = ((0x0B00, 0x0B7F),)
_TAMIL = ((0x0B80, 0x0BFF),)
_TELUGU = ((0x0C00, 0x0C7F),)
_KANNADA = ((0x0C80, 0x0CFF),)
_MALAYALAM = ((0x0D00, 0x0D7F),)

# One script, the languages that share it. A single named language wins.
# Two named languages of one script need the sample language.
_INDIC_BY_SCRIPT = {
    "devanagari": ("hi", "mr"),
    "bengali": ("bn", "as"),
    "gurmukhi": ("pa",),
    "gujarati": ("gu",),
    "odia": ("or",),
    "tamil": ("ta",),
    "telugu": ("te",),
    "kannada": ("kn",),
    "malayalam": ("ml",),
}
_ARABIC_CHOICES = ("ar", "fa", "ur")

_ENGINES: dict[str, Any] = {}


def _in_ranges(cp: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(start <= cp <= stop for start, stop in ranges)


def _script_family(ch: str) -> Optional[str]:
    cp = ord(ch)
    if _in_ranges(cp, _HAN):
        return "han"
    if _in_ranges(cp, _KANA):
        return "kana"
    if _in_ranges(cp, _HANGUL):
        return "hangul"
    if _in_ranges(cp, _THAI):
        return "thai"
    if _in_ranges(cp, _LAO):
        return "lao"
    if _in_ranges(cp, _KHMER):
        return "khmer"
    if _in_ranges(cp, _MYANMAR):
        return "myanmar"
    if _in_ranges(cp, _DEVANAGARI):
        return "devanagari"
    if _in_ranges(cp, _BENGALI):
        return "bengali"
    if _in_ranges(cp, _GURMUKHI):
        return "gurmukhi"
    if _in_ranges(cp, _GUJARATI):
        return "gujarati"
    if _in_ranges(cp, _ODIA):
        return "odia"
    if _in_ranges(cp, _TAMIL):
        return "tamil"
    if _in_ranges(cp, _TELUGU):
        return "telugu"
    if _in_ranges(cp, _KANNADA):
        return "kannada"
    if _in_ranges(cp, _MALAYALAM):
        return "malayalam"
    if _in_ranges(cp, _ARABIC):
        return "arabic"
    return None


def _is_attached(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M") or ch in ("\u200c", "\u200d")


def _keep_whole(token: str) -> bool:
    """URLs, emails, and mentions stay one token, as the parent splitter emitted them."""
    return (
        "://" in token
        or token.startswith("www.")
        or token.startswith("@")
        or ("@" in token and "." in token)
    )


def _token_family(token: str) -> Optional[str]:
    family = None
    for ch in token:
        if _is_attached(ch):
            continue
        found = _script_family(ch)
        if found is None:
            return None
        if family is None:
            family = found
        elif family != found:
            return None
    return family


def _partition_offsets(run: str, parts: Any) -> Optional[list[tuple[int, int]]]:
    """Accept ``parts`` only when they are a gap-free partition of ``run``."""
    if parts is None:
        return None
    try:
        pieces = list(parts)
    except TypeError:
        return None
    if not pieces or any(not isinstance(piece, str) or piece == "" for piece in pieces):
        return None
    if "".join(pieces) != run:
        return None
    offsets = []
    pos = 0
    for piece in pieces:
        offsets.append((pos, pos + len(piece)))
        pos += len(piece)
    return offsets


def _load(module: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError:
        return None


def _segment_zh(run: str) -> Optional[list[str]]:
    """jieba3 document mode. ``cut_query`` overlaps and is not a partition."""
    mod = _load("jieba3")
    if mod is None:
        return None
    engine = _ENGINES.get("zh")
    if engine is None:
        engine = mod.jieba3(model="base", use_hmm=False)
        _ENGINES["zh"] = engine
    return list(engine.cut_text(run))


def _segment_ja(run: str) -> Optional[list[str]]:
    mod = _load("janome.tokenizer")
    if mod is None:
        return None
    engine = _ENGINES.get("ja")
    if engine is None:
        engine = mod.Tokenizer()
        _ENGINES["ja"] = engine
    return [token.surface for token in engine.tokenize(run)]


def _cover_spans(spans: Sequence[tuple[int, int]], length: int) -> Optional[list[tuple[int, int]]]:
    """Collapse overlapping analysis spans onto the surface they cover.

    Kiwi analyzes ``입니다`` as ``이`` at ``[5, 6)`` and ``ᆸ니다`` at ``[5, 8)``.
    The second form is not a slice of the original, and the spans overlap, so
    they cannot be tokens. The union ``[5, 8)`` is ``입니다``. A gap is not a
    partition and returns ``None``.
    """
    if not spans:
        return None
    ordered = sorted(spans)
    covered = [ordered[0]]
    for start, end in ordered[1:]:
        if end <= start:
            return None
        prev_start, prev_end = covered[-1]
        if start < prev_end:
            covered[-1] = (prev_start, max(prev_end, end))
        elif start == prev_end:
            covered.append((start, end))
        else:
            return None
    if covered[0][0] != 0 or covered[-1][1] != length:
        return None
    return covered


_INLINE_SPACE = set(" \t\u00a0\u3000")


def _gap_is_inline_space(text: str, end: int, start: int) -> bool:
    return all(ch in _INLINE_SPACE for ch in text[end:start])


def _latin_run_token(token: str) -> bool:
    """A whitespace token underthesea may join: Latin, digits, or punctuation."""
    if not token or _keep_whole(token):
        return False
    return all(_script_family(ch) is None for ch in token)


def _align_spaced_pieces(run: str, parts: Any) -> Optional[list[tuple[int, int]]]:
    """Map underthesea pieces onto slices of ``run``.

    List form keeps the space inside a multi-syllable word. Text form writes
    an underscore there. Either may match the source. Spaces between words are
    not tokens. A piece that is not the next slice returns None.
    """
    if isinstance(parts, (str, bytes)) or parts is None:
        return None
    try:
        pieces = list(parts)
    except TypeError:
        return None
    if not pieces:
        return None
    i = 0
    out: list[tuple[int, int]] = []
    n = len(run)
    for raw in pieces:
        if not isinstance(raw, str) or raw == "":
            return None
        piece = raw.replace("_", " ")
        while i < n and run[i] in _INLINE_SPACE and not piece.startswith(run[i]):
            i += 1
        if i < n and run.startswith(piece, i):
            out.append((i, i + len(piece)))
            i += len(piece)
            continue
        return None
    while i < n and run[i] in _INLINE_SPACE:
        i += 1
    if i != n:
        return None
    return out


def _segment_vi(run: str) -> Optional[list[str]]:
    """underthesea word_tokenize. Pieces are aligned onto the source afterwards."""
    mod = _load("underthesea")
    if mod is None:
        return None
    return list(mod.word_tokenize(run, format="list"))


def _segment_indic(run: str, lang: str) -> Optional[list[str]]:
    """indic-nlp-library punctuation tokenizer. ``lang`` is the ISO 639-1 code."""
    mod = _load("indicnlp.tokenize.indic_tokenize")
    if mod is None:
        return None
    return list(mod.trivial_tokenize(run, lang))


def _bind_indic(lang: str) -> Callable[[str], Optional[list[str]]]:
    def segment(run: str) -> Optional[list[str]]:
        return _segment_indic(run, lang)
    return segment


def _segment_ur(run: str) -> Optional[list[str]]:
    """urduhack word_tokenizer. A missing model is the same as a missing library."""
    mod = _load("urduhack.tokenization")
    if mod is None:
        return None
    try:
        tokens = mod.word_tokenizer(run)
    except FileNotFoundError:
        return None
    return list(tokens)


def _segment_ko(run: str) -> Optional[list[str]]:
    """MeCab-ko via kiwipiepy. Token text is the original slice, not the analysis form."""
    mod = _load("kiwipiepy")
    if mod is None:
        return None
    engine = _ENGINES.get("ko")
    if engine is None:
        engine = mod.Kiwi()
        _ENGINES["ko"] = engine
    spans = []
    for token in engine.tokenize(run):
        end = token.end if token.end is not None else token.start + token.len
        spans.append((token.start, end))
    covered = _cover_spans(spans, len(run))
    if covered is None:
        return None
    return [run[start:end] for start, end in covered]


def _segment_th(run: str) -> Optional[list[str]]:
    mod = _load("pythainlp.tokenize")
    if mod is None:
        return None
    return list(mod.word_tokenize(run, engine="newmm", keep_whitespace=False))


def _segment_lo(run: str) -> Optional[list[str]]:
    mod = _load("laonlp.tokenize")
    if mod is None:
        return None
    return list(mod.word_tokenize(run))


def _segment_km(run: str) -> Optional[list[str]]:
    mod = _load("khmernltk")
    if mod is None:
        return None
    return list(mod.word_tokenize(run, return_tokens=True))


def _segment_my(run: str) -> Optional[list[str]]:
    mod = _load("pyidaungsu")
    if mod is None:
        return None
    tokenized = mod.tokenize(run)
    if isinstance(tokenized, str):
        return [part for part in tokenized.split(" ") if part]
    return list(tokenized)


def _canonical_lang(name: str) -> str:
    code = name.strip().lower()
    return _LANG_ALIASES.get(code, code)


def _camel_dediac(text: str) -> str:
    return text.translate(_CAMEL_DIACRITICS)


def _camel_surface(piece: str) -> str:
    """Drop CAMeL's ``+`` clitic mark and harakat. Neither is in the source word."""
    return _camel_dediac(piece.replace("+", ""))


def _flatten_camel(raw: Sequence[Any]) -> Optional[list[str]]:
    """Split CAMeL's underscore-joined atbtok field into piece strings."""
    flat: list[str] = []
    for piece in raw:
        if not isinstance(piece, str) or piece == "":
            return None
        parts = [part for part in piece.split("_") if part]
        if not parts:
            return None
        flat.extend(parts)
    return flat


def _align_camel_pieces(run: str, pieces: Sequence[Any]) -> Optional[list[str]]:
    """Map CAMeL pieces onto slices of ``run``.

    A piece is kept when it is the next slice. CAMeL writes ``+`` between
    clitics and stores short vowels on the letters; both are removed before
    matching. ``ل`` + ``البيت`` is written ``للبيت``: the article's alef is
    not in the source, so the second slice is ``لبيت``. Anything else returns
    None and the whitespace word stays whole.
    """
    flat = _flatten_camel(pieces)
    if not flat:
        return None
    cleaned = [_camel_surface(piece) for piece in flat]
    if any(piece == "" for piece in cleaned):
        return None
    out: list[str] = []
    i = 0
    for piece in cleaned:
        if run.startswith(piece, i):
            out.append(run[i : i + len(piece)])
            i += len(piece)
            continue
        # li + Al: the alef of ال is not written after the preposition lam.
        if (
            piece.startswith("ال")
            and out
            and _camel_dediac(out[-1]) == "ل"
            and run.startswith(piece[1:], i)
        ):
            take = piece[1:]
            out.append(run[i : i + len(take)])
            i += len(take)
            continue
        return None
    if i != len(run) or not out:
        return None
    return out


def _arabic_disambiguator() -> Any:
    """CAMeL MLE disambiguator, loaded on the first Arabic batch."""
    if "ar" in _ENGINES:
        return _ENGINES["ar"]
    mod = _load("camel_tools.disambig.mle")
    if mod is None:
        return None
    engine = mod.MLEDisambiguator.pretrained()
    _ENGINES["ar"] = engine
    return engine


def _camel_atbtok(words: list[str]) -> list[Any]:
    """One atbtok analysis per word, in order, aligned onto each surface."""
    dis = _arabic_disambiguator()
    if dis is None:
        return [None] * len(words)
    analyzed = dis.disambiguate(words)
    if len(analyzed) != len(words):
        return [None] * len(words)
    out: list[Any] = []
    for word, item in zip(words, analyzed):
        analyses = getattr(item, "analyses", None) or []
        if not analyses:
            out.append([word])
            continue
        tok = analyses[0].analysis.get("atbtok")
        if not tok or tok == "NOAN":
            out.append([word])
            continue
        aligned = _align_camel_pieces(word, str(tok).split("_"))
        out.append(aligned if aligned is not None else str(tok).split("_"))
    return out


def _detect_sample_lang(text: str) -> Optional[str]:
    """ISO 639-1 code for one sample, or None when LID is unavailable."""
    global _LID_WARNED
    mod = _load("lumi_language_id")
    if mod is None:
        if not _LID_WARNED:
            _LID_WARNED = True
            logger.warning(
                "sample LID unavailable; shared-script runs stay on whitespace"
            )
        return None
    lang, _score = mod.detect_language(text)
    if not lang:
        return None
    return _canonical_lang(str(lang))


_BUILTIN: dict[str, Callable[[str], Optional[Sequence[str]]]] = {
    "zh": _segment_zh,
    "ja": _segment_ja,
    "ko": _segment_ko,
    "th": _segment_th,
    "lo": _segment_lo,
    "km": _segment_km,
    "my": _segment_my,
    "vi": _segment_vi,
    "ur": _segment_ur,
}
_BUILTIN.update({lang: _bind_indic(lang) for lang in INDIC_LANGUAGES})


class SegmentingSplitter(WhitespaceTokenSplitter):
    """Dictionary cuts on top of :class:`WhitespaceTokenSplitter`.

    A result is kept only when every piece is a slice of the original run and
    the pieces concatenate back to that run.

    Constructive: the cut is finer, and a gold span that matches one piece
    lands on token edges. Destructive: the cut is coarser but still a
    partition, so it is kept, and a gold span inside a piece does not land on
    an edge. A result that rewrites, overlaps, or drops a character is
    discarded and the whitespace tokens are kept.

    ``languages`` defaults to the refiners ``th``, ``lo``, ``km``, ``my``, and
    ``fa``. Chinese, Japanese, and Korean merge characters into words and are
    off until named, because that changes spans a character-token model
    already learned. ``fa`` splits on ZWNJ only. There is no Farsi dictionary
    here: the usual ones rewrite the string before they cut it. ``ar`` runs
    CAMeL ``atbtok`` on Arabic-script words and keeps a piece only when it is
    a slice of the original word. Whitespace codes (``en``, ``de``, ``fr``,
    and the rest of :data:`WHITESPACE_LANGUAGES`) are logged and left on this
    parent splitter. Script chooses the splitter inside one sample. When the
    spec names both ``ar`` and ``fa``, the sample language chooses, because
    those two share the Arabic script.     ``vi`` joins spaced syllables with
    underthesea and is off until named. A multi-syllable word keeps the space
    that was in the source. When ``vi`` is named together with a whitespace
    language, the sample language chooses, because they share the Latin script.
    ``as``, ``bn``, ``gu``, ``hi``, ``kn``, ``ml``, ``mr``, ``or``, ``pa``,
    ``ta``, and ``te`` call indic-nlp-library and are off until named. ``hi``
    and ``mr`` share Devanagari, and ``bn`` and ``as`` share Bengali, so a
    pair uses the sample language. ``ur`` calls urduhack ``word_tokenizer``
    and is off until named. Named together with ``ar`` or ``fa``, the sample
    language chooses, because those three share the Arabic script. When both
    ``zh`` and ``ja`` are named, Han uses the sample language too: kana still
    selects Japanese, and a miss keeps the character tokens.
    ``segmented:*`` and ``segmented:any`` name every known segmenter and every
    whitespace language. A sample the detector does not place on a named
    shared script keeps its whitespace tokens.
    """

    def __init__(
        self,
        languages: Optional[tuple[str, ...]] = None,
        segmenters: Optional[dict[str, Callable[[str], Optional[Sequence[str]]]]] = None,
        lid: Optional[Callable[[str], Any]] = None,
        all_languages: bool = False,
    ) -> None:
        if languages is None:
            languages = REFINER_LANGUAGES
        chosen: list[str] = []
        seen: set[str] = set()
        for lang in languages:
            code = _canonical_lang(lang)
            if code in seen:
                continue
            seen.add(code)
            chosen.append(code)
        unknown = [lang for lang in chosen if lang not in KNOWN_SEGMENT_LANGUAGES]
        if unknown:
            segmenters_known = ", ".join(SEGMENT_LANGUAGES)
            whitespace = ", ".join(WHITESPACE_LANGUAGES)
            raise ValueError(
                f"Unknown segment language {unknown!r}. "
                f"Segmenters: {segmenters_known}. Whitespace: {whitespace}."
            )
        self.languages = tuple(chosen)
        self.segmenters = segmenters
        self._lid = lid
        self._all_languages = all_languages
        self._warned: set[tuple[str, str]] = set()
        self._log_splitters()

    def _log_splitters(self) -> None:
        if self._all_languages:
            logger.info(
                "word_splitter * -> every known segmenter; "
                "sample LID chooses a shared script, else whitespace"
            )
        for lang in self.languages:
            logger.info(
                "word_splitter %s -> %s",
                lang,
                _SPLITTER_LABEL.get(lang, "WhitespaceTokenSplitter"),
            )
        arabic_named = [code for code in _ARABIC_CHOICES if code in self.languages]
        if len(arabic_named) > 1:
            logger.info(
                "word_splitter arabic-script choice -> sample LID "
                "(ar CAMeL, fa ZWNJ, ur urduhack, else whitespace)"
            )
        shared = []
        for family, codes in _INDIC_BY_SCRIPT.items():
            named = [code for code in codes if code in self.languages]
            if len(named) > 1:
                shared.append(f"{family} {'/'.join(named)}")
        if shared:
            logger.info(
                "word_splitter indic-script choice -> sample LID (%s, else whitespace)",
                ", ".join(shared),
            )
        if "vi" in self.languages and set(self.languages) & set(WHITESPACE_LANGUAGES):
            logger.info(
                "word_splitter latin choice -> sample LID "
                "(vi underthesea, else whitespace)"
            )
        if "zh" in self.languages and "ja" in self.languages:
            logger.info(
                "word_splitter han choice -> sample LID "
                "(zh jieba3, ja janome, else character tokens)"
            )

    def _needs_sample_lid(self) -> bool:
        """True when more than one named language can claim a script."""
        arabic = [code for code in _ARABIC_CHOICES if code in self.languages]
        if len(arabic) > 1:
            return True
        for codes in _INDIC_BY_SCRIPT.values():
            if sum(code in self.languages for code in codes) > 1:
                return True
        if "vi" in self.languages and set(self.languages) & set(WHITESPACE_LANGUAGES):
            return True
        return "zh" in self.languages and "ja" in self.languages

    def _sample_code(self, text: str) -> Optional[str]:
        code = self._lid(text) if self._lid is not None else _detect_sample_lang(text)
        if code is None:
            return None
        return _canonical_lang(str(code))

    def _script_choices(
        self, sample: Optional[str]
    ) -> tuple[Optional[str], dict[str, Optional[str]]]:
        """Arabic-script language, and one Indic language per script, for this sample.

        A script with one named language does not call LID. A script with two
        uses ``sample``, and a miss stays on whitespace.
        """
        arabic_named = [code for code in _ARABIC_CHOICES if code in self.languages]
        fixed: dict[str, str] = {}
        shared: list[tuple[str, tuple[str, ...]]] = []
        for family, codes in _INDIC_BY_SCRIPT.items():
            named = tuple(code for code in codes if code in self.languages)
            if len(named) == 1:
                fixed[family] = named[0]
            elif len(named) > 1:
                shared.append((family, named))
        if not arabic_named:
            arabic = None
        elif len(arabic_named) == 1:
            arabic = arabic_named[0]
        else:
            arabic = sample if sample in arabic_named else None
        indic: dict[str, Optional[str]] = dict(fixed)
        for family, named in shared:
            indic[family] = sample if sample in named else None
        return arabic, indic

    def __call__(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        sample = self._sample_code(text) if self._needs_sample_lid() else None
        choice, indic = self._script_choices(sample)
        raw = list(super().__call__(text, lower=False))
        prepared = [
            self._prepare_token(text, token, start, end, choice, indic)
            for token, start, end in raw
        ]
        words = [
            atom
            for kind, payload in prepared
            if kind == "refine"
            for (atom, _start, _end, _family), lang in payload
            if lang == "ar"
        ]
        arabic_parts = self._segment_arabic_many(words) if words else []
        if len(arabic_parts) != len(words):
            self._warn("ar", "unavailable")
            arabic_parts = [None] * len(words)
        arabic = iter(arabic_parts)
        refined: list[tuple[str, int, int]] = []
        for (token, start, end), (kind, payload) in zip(raw, prepared):
            refined.extend(self._apply_token(token, start, end, kind, payload, arabic))
        merged = self._merge(text, refined, sample)
        for token, start, end in self._join_vietnamese(text, merged, sample):
            yield (token.lower() if lower else token), start, end

    def split_lists(
        self, text: str, lower: bool = True
    ) -> Tuple[List[str], List[int], List[int]]:
        """Return ``(tokens, starts, ends)`` after language-aware segmentation."""
        tokens: List[str] = []
        starts: List[int] = []
        ends: List[int] = []
        for tok, start, end in self(text, lower=lower):
            tokens.append(tok)
            starts.append(start)
            ends.append(end)
        return tokens, starts, ends

    def _warn(self, lang: str, reason: str) -> None:
        if (lang, reason) in self._warned:
            return
        self._warned.add((lang, reason))
        logger.warning(
            "segmenter %s %s; using whitespace tokens for that run",
            lang,
            reason,
        )

    def _lang_for(
        self,
        family: Optional[str],
        arabic_choice: Optional[str],
        indic_choice: dict[str, Optional[str]],
    ) -> Optional[str]:
        if family is None:
            return None
        code = _REFINER_FAMILY.get(family)
        if code is not None and code in self.languages:
            return code
        indic = indic_choice.get(family)
        if indic is not None:
            return indic
        if family == "arabic" and arabic_choice == "fa" and self._has_fa_segmenter():
            return "fa"
        if family == "arabic" and arabic_choice == "ur":
            return "ur"
        if family == "arabic" and arabic_choice == "ar":
            return "ar"
        return None

    def _has_fa_segmenter(self) -> bool:
        return self.segmenters is not None and "fa" in self.segmenters

    def _segment(self, lang: str, run: str) -> Any:
        if self.segmenters is not None and lang in self.segmenters:
            return self.segmenters[lang](run)
        fn = _BUILTIN.get(lang)
        if fn is None:
            return None
        return fn(run)

    def _segment_arabic_many(self, words: list[str]) -> list[Any]:
        """CAMeL over the sample's Arabic words, in order, so context is kept."""
        if self.segmenters is not None and "ar" in self.segmenters:
            fn = self.segmenters["ar"]
            out: list[Any] = []
            for word in words:
                raw = fn(word)
                if raw is None:
                    out.append(None)
                    continue
                try:
                    seq = list(raw)
                except TypeError:
                    out.append(None)
                    continue
                aligned = _align_camel_pieces(word, seq)
                out.append(aligned if aligned is not None else seq)
            return out
        return _camel_atbtok(words)

    def _prepare_token(
        self,
        text: str,
        token: str,
        start: int,
        end: int,
        arabic_choice: Optional[str],
        indic_choice: dict[str, Optional[str]],
    ) -> tuple[str, Any]:
        if _keep_whole(token) or not self.languages:
            return "keep", None
        atoms, dropped_zwnj = self._atoms(
            text, start, end, split_zwnj=(arabic_choice == "fa")
        )
        langs = [
            self._lang_for(family, arabic_choice, indic_choice) for *_, family in atoms
        ]
        if not dropped_zwnj and all(lang is None for lang in langs):
            return "keep", None
        if dropped_zwnj and all(lang is None for lang in langs):
            return "zwnj", atoms
        return "refine", list(zip(atoms, langs))

    def _apply_token(
        self,
        token: str,
        start: int,
        end: int,
        kind: str,
        payload: Any,
        arabic: Iterator[Any],
    ) -> list[tuple[str, int, int]]:
        if kind == "keep":
            return [(token, start, end)]
        if kind == "zwnj":
            return [(atom, atom_start, atom_end) for atom, atom_start, atom_end, _family in payload]
        local = [next(arabic) for (_atom, _s, _e, _family), lang in payload if lang == "ar"]
        pieces: list[tuple[str, int, int]] = []
        seen = 0
        for (atom, atom_start, atom_end, _family), lang in payload:
            if lang is None:
                pieces.append((atom, atom_start, atom_end))
                continue
            if lang == "ar":
                parts = local[seen]
                seen += 1
            else:
                parts = self._segment(lang, atom)
            rel = _partition_offsets(atom, parts)
            if rel is None:
                self._warn(lang, "unavailable" if parts is None else "returned a non-partition")
                return [(token, start, end)]
            for rel_start, rel_end in rel:
                pieces.append(
                    (atom[rel_start:rel_end], atom_start + rel_start, atom_start + rel_end)
                )
        return pieces

    def _atoms(
        self, text: str, start: int, end: int, split_zwnj: bool
    ) -> tuple[list[tuple[str, int, int, Optional[str]]], bool]:
        atoms: list[tuple[str, int, int, Optional[str]]] = []
        dropped_zwnj = False
        started = False
        buf_start = start
        buf_family: Optional[str] = None
        i = start
        while i < end:
            ch = text[i]
            if (
                split_zwnj
                and ch == "\u200c"
                and started
                and buf_family == "arabic"
                and i > buf_start
            ):
                atoms.append((text[buf_start:i], buf_start, i, "arabic"))
                dropped_zwnj = True
                i += 1
                started = False
                buf_family = None
                buf_start = i
                continue
            family = _script_family(ch)
            if family is None and _is_attached(ch) and started:
                i += 1
                continue
            if not started:
                buf_start = i
                buf_family = family
                started = True
                i += 1
                continue
            if family == buf_family:
                i += 1
                continue
            atoms.append((text[buf_start:i], buf_start, i, buf_family))
            buf_start = i
            buf_family = family
            started = True
            i += 1
        if started and buf_start < end:
            atoms.append((text[buf_start:end], buf_start, end, buf_family))
        return atoms, dropped_zwnj

    def _merge_lang(
        self, families: list[Optional[str]], han: Optional[str]
    ) -> Optional[str]:
        if not families or any(family is None for family in families):
            return None
        found = set(families)
        if "hangul" in found:
            if found == {"hangul"} and "ko" in self.languages:
                return "ko"
            return None
        if "kana" in found and "ja" in self.languages and found <= {"han", "kana"}:
            return "ja"
        if found == {"han"} and "zh" in self.languages and "ja" in self.languages:
            return han if han in ("zh", "ja") else None
        if found == {"han"} and "zh" in self.languages:
            return "zh"
        if found == {"han"} and "ja" in self.languages:
            return "ja"
        if found == {"kana"} and "ja" in self.languages:
            return "ja"
        return None

    def _merge(
        self,
        text: str,
        tokens: list[tuple[str, int, int]],
        sample: Optional[str],
    ) -> list[tuple[str, int, int]]:
        if not (set(self.languages) & set(MERGER_LANGUAGES)):
            return tokens
        han = sample if sample in ("zh", "ja") else None
        merged: list[tuple[str, int, int]] = []
        i = 0
        while i < len(tokens):
            families = [_token_family(tokens[i][0])]
            if self._merge_lang(families, han) is None:
                merged.append(tokens[i])
                i += 1
                continue
            j = i + 1
            while j < len(tokens) and tokens[j - 1][2] == tokens[j][1]:
                trial = families + [_token_family(tokens[j][0])]
                if self._merge_lang(trial, han) is None:
                    break
                families = trial
                j += 1
            group = tokens[i:j]
            lang = self._merge_lang(families, han)
            if lang is None or len(group) == 1:
                merged.extend(group)
                i = j
                continue
            run_start = group[0][1]
            run = text[run_start : group[-1][2]]
            parts = self._segment(lang, run)
            rel = _partition_offsets(run, parts)
            if rel is None:
                self._warn(lang, "unavailable" if parts is None else "returned a non-partition")
                merged.extend(group)
            else:
                for rel_start, rel_end in rel:
                    merged.append((run[rel_start:rel_end], run_start + rel_start, run_start + rel_end))
            i = j
        return merged

    def _use_vietnamese(self, sample: Optional[str]) -> bool:
        if "vi" not in self.languages:
            return False
        if not (set(self.languages) & set(WHITESPACE_LANGUAGES)):
            return True
        return sample == "vi"

    def _join_vietnamese(
        self,
        text: str,
        tokens: list[tuple[str, int, int]],
        sample: Optional[str],
    ) -> list[tuple[str, int, int]]:
        if not self._use_vietnamese(sample):
            return tokens
        joined: list[tuple[str, int, int]] = []
        i = 0
        while i < len(tokens):
            if not _latin_run_token(tokens[i][0]):
                joined.append(tokens[i])
                i += 1
                continue
            j = i + 1
            while (
                j < len(tokens)
                and _gap_is_inline_space(text, tokens[j - 1][2], tokens[j][1])
                and _latin_run_token(tokens[j][0])
            ):
                j += 1
            group = tokens[i:j]
            run_start = group[0][1]
            run = text[run_start : group[-1][2]]
            parts = self._segment("vi", run)
            rel = _align_spaced_pieces(run, parts)
            if rel is None:
                self._warn("vi", "unavailable" if parts is None else "returned a non-partition")
                joined.extend(group)
            else:
                for rel_start, rel_end in rel:
                    joined.append(
                        (run[rel_start:rel_end], run_start + rel_start, run_start + rel_end)
                    )
            i = j
        return joined


WORD_SPLITTERS = {
    "whitespace": WhitespaceTokenSplitter,
    "char": CharLevelSplitter,
    "segmented": SegmentingSplitter,
}
DEFAULT_WORD_SPLITTER = "whitespace"


def _segmenting_from_spec(spec: str) -> SegmentingSplitter:
    if spec == "segmented":
        return SegmentingSplitter()
    names = tuple(part.strip() for part in spec.split(":", 1)[1].split(",") if part.strip())
    if not names:
        raise ValueError('word_splitter "segmented:" needs a comma-separated language list.')
    if len(names) == 1 and names[0].lower() in ("*", "any"):
        return SegmentingSplitter(languages=KNOWN_SEGMENT_LANGUAGES, all_languages=True)
    return SegmentingSplitter(languages=names)


def configured_word_splitter(config: Any, explicit: Optional[WordSplitterSpec] = None):
    """Splitter spec a constructor should use.

    An explicit load option wins. Otherwise the spec stored on the checkpoint
    is used. A checkpoint with no ``word_splitter`` field returns ``None``,
    which :func:`resolve_word_splitter` reads as whitespace.
    """
    if explicit is not None:
        return explicit
    return getattr(config, "word_splitter", None)


def resolve_word_splitter(
    word_splitter: Optional[WordSplitterSpec] = None,
) -> WordSplitter:
    """Resolve a built-in name, class, or callable to a splitter instance."""
    if word_splitter is None:
        word_splitter = DEFAULT_WORD_SPLITTER
    if isinstance(word_splitter, str) and (
        word_splitter == "segmented" or word_splitter.startswith("segmented:")
    ):
        return _segmenting_from_spec(word_splitter)
    if isinstance(word_splitter, str):
        try:
            word_splitter = WORD_SPLITTERS[word_splitter]
        except KeyError:
            supported = ", ".join(repr(name) for name in sorted(WORD_SPLITTERS))
            raise ValueError(
                f"Unknown word_splitter {word_splitter!r}. "
                f"Supported names: {supported}."
            ) from None
    if isinstance(word_splitter, type):
        try:
            word_splitter = word_splitter()
        except TypeError as exc:
            raise TypeError(
                "word_splitter class must be instantiable with no arguments"
            ) from exc
    if callable(word_splitter):
        return word_splitter
    raise TypeError(
        "word_splitter must be a built-in name "
        f"{sorted(WORD_SPLITTERS)} or a callable, "
        f"got {type(word_splitter).__name__}"
    )


def word_splitter_from(owner: Any) -> Optional[WordSplitter]:
    """Return the active splitter on a model or facade, if one is attached."""
    processor = getattr(owner, "processor", None)
    if processor is None:
        model = getattr(owner, "model", None)
        processor = getattr(model, "processor", None)
    return getattr(processor, "word_splitter", None)
