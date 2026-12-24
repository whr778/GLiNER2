"""Repair MEE gold spans onto ``segmented:*`` token edges.

The source offsets are often one character off, or they include a neighbouring
space. The trainer keeps a span only when both ends sit on token edges, so those
mentions would otherwise be skipped.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

JA_PARTICLES = set("はがをにでとへもやのてしだ")

Token = Tuple[str, int, int]


def compact(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def token_edges(tokens: Sequence[Token]) -> Tuple[set, set]:
    return {start for _tok, start, _end in tokens}, {end for _tok, _start, end in tokens}


def aligned(start: int, end: int, starts: set, ends: set) -> bool:
    return start in starts and end in ends


def trim_span(text: str, start: int, end: int) -> Tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def junk_trigger(surface: str) -> bool:
    piece = compact(surface)
    if not piece:
        return True
    if all(not ch.isalnum() for ch in piece):
        return True
    return piece in JA_PARTICLES


def covering(tokens: Sequence[Token], start: int, end: int) -> List[Token]:
    return [(tok, ts, te) for tok, ts, te in tokens if te > start and ts < end]


def cover_fits(text: str, start: int, end: int, cover: Sequence[Token]) -> bool:
    """True when the gold covers nearly all of every covering token."""
    if not cover or start >= end:
        return False
    gold = compact(text[start:end])
    joined = compact(text[cover[0][1] : cover[-1][2]])
    if not gold or gold not in joined:
        return False
    for _tok, ts, te in cover:
        overlap = min(end, te) - max(start, ts)
        width = te - ts
        if overlap < max(1, width - 2):
            return False
        if width >= 3 and overlap < 2:
            return False
    return True


def next_content(tokens: Sequence[Token], end: int) -> Optional[Token]:
    for tok, start, stop in tokens:
        if start < end:
            continue
        piece = compact(tok)
        if not piece or all(not ch.isalnum() for ch in piece):
            continue
        return tok, start, stop
    return None


def repair_span(
    text: str,
    span: Dict[str, Any],
    tokens: Sequence[Token],
    starts: set,
    ends: set,
    *,
    trigger: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return a repaired span, or None when the gold cannot be placed."""
    start, end = int(span["start"]), int(span["end"])
    if not (0 <= start < end <= len(text)):
        return None
    if aligned(start, end, starts, ends):
        if trigger and junk_trigger(text[start:end]):
            return None
        return {"text": text[start:end], "start": start, "end": end}

    ts, te = trim_span(text, start, end)
    if ts < te and aligned(ts, te, starts, ends):
        if trigger and junk_trigger(text[ts:te]):
            return None
        return {"text": text[ts:te], "start": ts, "end": te}

    src_s, src_e = (ts, te) if ts < te else (start, end)
    cover = covering(tokens, src_s, src_e)
    if cover and cover_fits(text, src_s, src_e, cover):
        cs, ce = cover[0][1], cover[-1][2]
        if aligned(cs, ce, starts, ends):
            if trigger and junk_trigger(text[cs:ce]):
                return None
            return {"text": text[cs:ce], "start": cs, "end": ce}
    return None


def repair_record(
    rec: Dict[str, Any],
    splitter,
    *,
    keep_failed_triggers: bool = False,
) -> Optional[Dict[str, Any]]:
    """Repair every span in one converted record. Drop events with no trigger."""
    text = rec["input"]
    tokens = list(splitter(text, lower=False))
    starts, ends = token_edges(tokens)
    output = rec.get("output") or {}

    entities: Dict[str, List[Dict[str, Any]]] = {}
    kept_spans = {}
    for label, mentions in (output.get("entities") or {}).items():
        kept = []
        seen = set()
        for span in mentions:
            repaired = repair_span(text, span, tokens, starts, ends)
            if repaired is None:
                continue
            key = (repaired["start"], repaired["end"])
            kept_spans[(span["start"], span["end"])] = repaired
            if key in seen:
                continue
            seen.add(key)
            kept.append(repaired)
        if kept:
            entities[label] = kept

    events = []
    for event in output.get("events") or []:
        triggers = []
        for span in event.get("triggers") or []:
            repaired = repair_span(text, span, tokens, starts, ends, trigger=True)
            if repaired is not None:
                triggers.append(repaired)
            elif keep_failed_triggers:
                triggers.append(span)
        if not triggers:
            continue
        arguments = []
        seen_arg = set()
        for arg in event.get("arguments") or []:
            entity = arg.get("entity") or {}
            key = (entity.get("start"), entity.get("end"))
            repaired = kept_spans.get(key)
            if repaired is None and "start" in entity:
                repaired = repair_span(text, entity, tokens, starts, ends)
            if repaired is None:
                continue
            akey = (arg.get("role"), repaired["start"], repaired["end"])
            if akey in seen_arg:
                continue
            seen_arg.add(akey)
            arguments.append({"role": arg["role"], "entity": repaired})
        events.append({
            "event_type": event["event_type"],
            "triggers": triggers,
            "arguments": arguments,
        })

    if not entities and not events:
        return None
    out: Dict[str, Any] = {"events": events}
    if entities:
        out["entities"] = entities
    return {"input": text, "output": out}


def trigger_lexicon(records: Iterable[Dict[str, Any]], splitter=None) -> Dict[str, set]:
    lexicon: Dict[str, set] = defaultdict(set)
    for rec in records:
        text = rec["input"]
        starts = ends = None
        if splitter is not None:
            starts, ends = token_edges(list(splitter(text, lower=False)))
        for event in (rec.get("output") or {}).get("events") or []:
            etype = event.get("event_type")
            for span in event.get("triggers") or []:
                if starts is not None and not aligned(span["start"], span["end"], starts, ends):
                    continue
                piece = compact(text[span["start"] : span["end"]])
                if piece and not junk_trigger(piece):
                    lexicon[etype].add(piece)
    return lexicon


def shift_particle_triggers(
    rec: Dict[str, Any],
    splitter,
    lexicon: Dict[str, set],
) -> Optional[Dict[str, Any]]:
    """Move a Japanese particle or space trigger onto the next content token."""
    text = rec["input"]
    tokens = list(splitter(text, lower=False))
    starts, ends = token_edges(tokens)
    events = []
    for event in (rec.get("output") or {}).get("events") or []:
        etype = event.get("event_type")
        triggers = []
        for span in event.get("triggers") or []:
            surface = text[span["start"] : span["end"]]
            piece = compact(surface)
            if piece and piece not in JA_PARTICLES:
                triggers.append(span)
                continue
            nxt = next_content(tokens, span["end"])
            if nxt is None:
                continue
            tok, ns, ne = nxt
            nc = compact(tok)
            if nc in JA_PARTICLES or not aligned(ns, ne, starts, ends):
                continue
            if nc in lexicon.get(etype, set()) or (piece in JA_PARTICLES and len(nc) >= 2):
                triggers.append({"text": text[ns:ne], "start": ns, "end": ne})
        if not triggers:
            continue
        events.append({
            "event_type": etype,
            "triggers": triggers,
            "arguments": event.get("arguments") or [],
        })
    entities = (rec.get("output") or {}).get("entities") or {}
    if not entities and not events:
        return None
    out: Dict[str, Any] = {"events": events}
    if entities:
        out["entities"] = entities
    return {"input": text, "output": out}


def recover_fragment_triggers(
    rec: Dict[str, Any],
    splitter,
    lexicon: Dict[str, set],
) -> Optional[Dict[str, Any]]:
    """Move a Japanese fragment onto the covering lexicon word it prefixes."""
    text = rec["input"]
    tokens = list(splitter(text, lower=False))
    starts, ends = token_edges(tokens)
    events = []
    for event in (rec.get("output") or {}).get("events") or []:
        etype = event.get("event_type")
        triggers = []
        for span in event.get("triggers") or []:
            if aligned(span["start"], span["end"], starts, ends) and not junk_trigger(
                text[span["start"] : span["end"]]
            ):
                triggers.append(span)
                continue
            cover = covering(tokens, span["start"], span["end"])
            if not cover:
                triggers.append(span)
                continue
            tok, ns, ne = cover[-1]
            piece = compact(tok)
            gold = compact(text[span["start"] : span["end"]])
            if (
                piece in lexicon.get(etype, set())
                and len(piece) >= 2
                and gold
                and any(gold.endswith(piece[:k]) for k in range(1, min(len(gold), len(piece)) + 1))
                and aligned(ns, ne, starts, ends)
            ):
                triggers.append({"text": text[ns:ne], "start": ns, "end": ne})
            else:
                triggers.append(span)
        events.append({
            "event_type": etype,
            "triggers": triggers,
            "arguments": event.get("arguments") or [],
        })
    entities = (rec.get("output") or {}).get("entities") or {}
    if not entities and not events:
        return None
    out: Dict[str, Any] = {"events": events}
    if entities:
        out["entities"] = entities
    return {"input": text, "output": out}


def drop_junk_triggers(rec: Dict[str, Any], splitter=None) -> Optional[Dict[str, Any]]:
    text = rec["input"]
    events = []
    for event in (rec.get("output") or {}).get("events") or []:
        starts = ends = None
        if splitter is not None:
            starts, ends = token_edges(list(splitter(text, lower=False)))
        triggers = [
            span for span in event.get("triggers") or []
            if not junk_trigger(text[span["start"] : span["end"]])
            and (starts is None or aligned(span["start"], span["end"], starts, ends))
        ]
        if not triggers:
            continue
        events.append({
            "event_type": event["event_type"],
            "triggers": triggers,
            "arguments": event.get("arguments") or [],
        })
    entities = (rec.get("output") or {}).get("entities") or {}
    if not entities and not events:
        return None
    out: Dict[str, Any] = {"events": events}
    if entities:
        out["entities"] = entities
    return {"input": text, "output": out}


def repair_records(records: List[Dict[str, Any]], splitter, *, japanese: bool = False) -> List[Dict[str, Any]]:
    """Repair a converted split. Japanese particle triggers shift after the lexicon is known."""
    repaired = []
    for rec in records:
        got = repair_record(rec, splitter, keep_failed_triggers=japanese)
        if got is not None:
            repaired.append(got)
    if not japanese:
        return repaired
    lexicon = trigger_lexicon(repaired, splitter)
    shifted = []
    for rec in repaired:
        got = shift_particle_triggers(rec, splitter, lexicon)
        if got is None:
            continue
        got = recover_fragment_triggers(got, splitter, lexicon)
        if got is None:
            continue
        got = drop_junk_triggers(got, splitter)
        if got is not None:
            shifted.append(got)
    return shifted
