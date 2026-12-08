"""Map a source span through ``clean_text`` without moving its edges.

``dumps_record`` runs ``clean_text`` on every string. Offsets taken on the raw
source then address a different string whenever NFKC composes a mark or expands
an ellipsis. Build the index on the raw text, then store the cleaned slice.
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, List, Optional, Tuple

from _split import clean_text, dumps_record, normalize_group_key

HELD_OUT_FIRST = ("test", "val", "train")


def _linear_index(text: str, cleaned: str) -> Optional[List[int]]:
    """Prefix lengths when ``clean_text`` of each character concatenates to ``cleaned``.

    That is the same map as ``len(clean_text(text[:i]))`` for NBSP, numero sign,
    ellipsis, and the other single-character folds in these corpora. A combining
    mark does not concatenate, and this returns None so the caller can build
    the prefix map directly.
    """
    index = [0]
    parts: List[str] = []
    for ch in text:
        piece = clean_text(ch)
        parts.append(piece)
        index.append(index[-1] + len(piece))
    if "".join(parts) != cleaned or index[-1] != len(cleaned):
        return None
    if any(index[i] > index[i + 1] for i in range(len(text))):
        return None
    return index


def _prefix_index(text: str, cleaned: str) -> Optional[List[int]]:
    index = [len(clean_text(text[:i])) for i in range(len(text) + 1)]
    if index[-1] != len(cleaned) or any(index[i] > index[i + 1] for i in range(len(text))):
        return None
    return index


def clean_with_index(text: str) -> Optional[Tuple[str, Optional[List[int]]]]:
    """``(cleaned, None)`` when the text is unchanged, else an ``old -> new`` index.

    Returns None when a prefix cleaning does not land on the cleaned string.
    """
    cleaned = clean_text(text)
    if cleaned == text:
        return cleaned, None
    index = _linear_index(text, cleaned)
    if index is None:
        index = _prefix_index(text, cleaned)
    if index is None:
        return None
    return cleaned, index


def place_span(
    text: str,
    start: int,
    end: int,
    cleaned: str,
    index: Optional[List[int]],
) -> Optional[Tuple[int, int, str]]:
    """One cleaned slice, or None when the source span is not on the cleaned text."""
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if not (0 <= start < end <= len(text)):
        return None
    if index is None:
        surface = cleaned[start:end]
        return (start, end, surface) if surface else None
    new_start, new_end = index[start], index[end]
    if not (0 <= new_start < new_end <= len(cleaned)):
        return None
    surface = cleaned[new_start:new_end]
    if clean_text(text[start:end]) != surface or not surface:
        return None
    return new_start, new_end, surface


def assign_held_out(
    by_split: Dict[str, List[dict]],
) -> Tuple[Dict[str, List[dict]], Counter]:
    """Drop a text from train, then val, when the same text is held out.

    Within one split, the first copy of a text is the one that stays.
    """
    owner: Dict[str, str] = {}
    for split in HELD_OUT_FIRST:
        for rec in by_split.get(split) or []:
            owner.setdefault(normalize_group_key(rec["input"]), split)
    kept = {split: [] for split in HELD_OUT_FIRST}
    dropped: Counter = Counter()
    for split in ("train", "val", "test"):
        seen = set()
        for rec in by_split.get(split) or []:
            key = normalize_group_key(rec["input"])
            if owner[key] != split:
                dropped[f"{split} held in {owner[key]}"] += 1
                continue
            if key in seen:
                dropped[f"{split} duplicate"] += 1
                continue
            seen.add(key)
            kept[split].append(rec)
    return kept, dropped


def assert_slices(rec: dict) -> None:
    """The line ``dumps_record`` writes still addresses the cleaned text."""
    written = json.loads(dumps_record(rec))
    text = written["input"]
    if clean_text(text) != text:
        raise ValueError("dumps_record changed input after clean_text")
    spans = []
    for group in (written["output"].get("entities") or {}).values():
        spans.extend(group)
    for ev in written["output"].get("events") or []:
        spans.extend(ev.get("triggers") or [])
        spans.extend(arg["entity"] for arg in ev.get("arguments") or [])
    for span in spans:
        covered = text[span["start"]:span["end"]]
        if covered != span["text"]:
            raise ValueError(
                f"span {span['start']}:{span['end']} covers {covered!r}, not {span['text']!r}"
            )
