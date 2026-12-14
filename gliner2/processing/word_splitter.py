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
from typing import Any, Callable, Iterator, Optional, Sequence, Tuple, Union

WordSplitter = Callable[[str, bool], Iterator[Tuple[str, int, int]]]
WordSplitterSpec = Union[str, WordSplitter, type]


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

# Combining marks are NOT word characters to `re`, so a bare `\w+` run breaks at every one of
# them and strands the mark as its own token: `สวัสดี` tokenized to ['สว', 'ั', 'สด', 'ี'], and
# Hindi, Bengali, Tamil, Telugu vowel signs and viramas cut words apart the same way. Every Unicode
# mark (categories Mn, Mc, Me) plus ZWNJ/ZWJ stays inside the word (upstream 56a736d). The list of
# per-script ranges this replaced missed Bengali, Tamil, Telugu and the other Indic blocks.
_MARK_RANGES = "".join(
    chr(code) for code in range(sys.maxunicode + 1) if unicodedata.category(chr(code)).startswith("M")
) + "\u200c\u200d"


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

    _PATTERN = re.compile(
        rf"""(?:https?://[^\s]+|www\.[^\s]+)
        |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{{2,}}
        |@[a-z0-9_]+
        |[{_CJK_RANGES}][{_MARK_RANGES}]*
        |(?:[^\W{_CJK_RANGES}]|[{_MARK_RANGES}])+
         (?:[-_](?:[^\W{_CJK_RANGES}]|[{_MARK_RANGES}])+)*
        |\S""",
        re.VERBOSE | re.IGNORECASE,
    )

    def __call__(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        # Match against the original text (the pattern is already case-insensitive)
        # so offsets index the caller's string, then lower-case only the token
        # value. Lower-casing the text first is unsafe because Unicode case
        # folding can change length (e.g. "İ".lower() -> "i\u0307"), which would
        # corrupt the recorded start/end offsets.
        for m in self._PATTERN.finditer(text):
            token = m.group()
            yield (token.lower() if lower else token), m.start(), m.end()


class CharLevelSplitter:
    """Keep Latin words together and treat every other non-space as a token.

    Suitable for languages without whitespace-delimited words, such as Chinese.
    ASCII words, emails, and similar ``[A-Za-z0-9@._-+]`` runs stay intact.
    """

    __slots__ = ()

    _PATTERN = re.compile(r"[A-Za-z0-9@._\-+]+|\S")

    def __call__(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        for m in self._PATTERN.finditer(text):
            token = m.group()
            yield (token.lower() if lower else token), m.start(), m.end()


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
