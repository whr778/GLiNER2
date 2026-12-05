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
# Farsi is a refiner with no dictionary: it only splits on ZWNJ.
REFINER_LANGUAGES = ("th", "lo", "km", "my", "fa")
MERGER_LANGUAGES = ("zh", "ja", "ko")
KNOWN_SEGMENT_LANGUAGES = REFINER_LANGUAGES + MERGER_LANGUAGES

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


_BUILTIN: dict[str, Callable[[str], Optional[Sequence[str]]]] = {
    "zh": _segment_zh,
    "ja": _segment_ja,
    "ko": _segment_ko,
    "th": _segment_th,
    "lo": _segment_lo,
    "km": _segment_km,
    "my": _segment_my,
}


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
    here: the usual ones rewrite the string before they cut it.
    """

    def __init__(
        self,
        languages: Optional[tuple[str, ...]] = None,
        segmenters: Optional[dict[str, Callable[[str], Optional[Sequence[str]]]]] = None,
    ) -> None:
        if languages is None:
            languages = REFINER_LANGUAGES
        chosen = tuple(languages)
        unknown = [lang for lang in chosen if lang not in KNOWN_SEGMENT_LANGUAGES]
        if unknown:
            known = ", ".join(KNOWN_SEGMENT_LANGUAGES)
            raise ValueError(f"Unknown segment language {unknown!r}. Known: {known}.")
        self.languages = chosen
        self.segmenters = segmenters
        self._warned: set[tuple[str, str]] = set()

    def __call__(self, text: str, lower: bool = True) -> Iterator[Tuple[str, int, int]]:
        refined: list[tuple[str, int, int]] = []
        for token, start, end in super().__call__(text, lower=False):
            refined.extend(self._refine_token(text, token, start, end))
        for token, start, end in self._merge(text, refined):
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

    def _refiner_lang(self, family: Optional[str]) -> Optional[str]:
        if family is None:
            return None
        code = _REFINER_FAMILY.get(family)
        if code is not None and code in self.languages:
            return code
        if family == "arabic" and "fa" in self.languages and self._has_fa_segmenter():
            return "fa"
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

    def _refine_token(
        self, text: str, token: str, start: int, end: int
    ) -> list[tuple[str, int, int]]:
        if _keep_whole(token) or not self.languages:
            return [(token, start, end)]
        atoms, dropped_zwnj = self._atoms(text, start, end)
        if not dropped_zwnj and not any(self._refiner_lang(family) for *_, family in atoms):
            return [(token, start, end)]
        if dropped_zwnj and not any(self._refiner_lang(family) for *_, family in atoms):
            return [(atom, atom_start, atom_end) for atom, atom_start, atom_end, _ in atoms]
        pieces: list[tuple[str, int, int]] = []
        for atom, atom_start, atom_end, family in atoms:
            lang = self._refiner_lang(family)
            if lang is None:
                pieces.append((atom, atom_start, atom_end))
                continue
            parts = self._segment(lang, atom)
            rel = _partition_offsets(atom, parts)
            if rel is None:
                self._warn(lang, "unavailable" if parts is None else "returned a non-partition")
                return [(token, start, end)]
            for rel_start, rel_end in rel:
                pieces.append((atom[rel_start:rel_end], atom_start + rel_start, atom_start + rel_end))
        return pieces

    def _atoms(
        self, text: str, start: int, end: int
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
                "fa" in self.languages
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

    def _merge_lang(self, families: list[Optional[str]]) -> Optional[str]:
        if not families or any(family is None for family in families):
            return None
        found = set(families)
        if "hangul" in found:
            if found == {"hangul"} and "ko" in self.languages:
                return "ko"
            return None
        if "kana" in found and "ja" in self.languages and found <= {"han", "kana"}:
            return "ja"
        if found == {"han"} and "zh" in self.languages:
            return "zh"
        if found == {"han"} and "ja" in self.languages:
            return "ja"
        if found == {"kana"} and "ja" in self.languages:
            return "ja"
        return None

    def _merge(
        self, text: str, tokens: list[tuple[str, int, int]]
    ) -> list[tuple[str, int, int]]:
        if not (set(self.languages) & set(MERGER_LANGUAGES)):
            return tokens
        merged: list[tuple[str, int, int]] = []
        i = 0
        while i < len(tokens):
            families = [_token_family(tokens[i][0])]
            if self._merge_lang(families) is None:
                merged.append(tokens[i])
                i += 1
                continue
            j = i + 1
            while j < len(tokens) and tokens[j - 1][2] == tokens[j][1]:
                trial = families + [_token_family(tokens[j][0])]
                if self._merge_lang(trial) is None:
                    break
                families = trial
                j += 1
            group = tokens[i:j]
            lang = self._merge_lang(families)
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
