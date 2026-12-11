"""One graph per case, built after extraction.

Asserted edges are event-argument mentions. Each keeps the document id, the
character span, and the extractor score. Gold has no score, so that field is
null. The only derived predicates are corroboration and contradiction.

Corroboration: the same event type, role, and surface is asserted in two or
more documents of the case.

Contradiction: two event instances of the same type, in different documents,
share at least one role surface and, on another role, each asserts a surface
the other does not. A disagreement with no shared surface is a different
event, not a contradiction.

Spans on a raw WikiEvents document come from the argument's entity mention.
Token offsets are walked the same way as ``tools/data/add_coref_clusters.py``.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def surface_of(text: str) -> str:
    """Case-folded surface with collapsed whitespace."""
    return re.sub(r"\s+", " ", text.casefold()).strip()


def _char_offsets(text: str, tokens: List[str]) -> List[Tuple[int, int]]:
    out, pos = [], 0
    for token in tokens:
        start = text.index(token, pos)
        out.append((start, start + len(token)))
        pos = start + len(token)
    return out


def _unpack(entity: Any) -> Tuple[str, Optional[int], Optional[int], Optional[float]]:
    """A string argument, or a span dict from extraction."""
    if isinstance(entity, str):
        return entity, None, None, None
    if isinstance(entity, dict):
        text = entity.get("text") or entity.get("entity") or ""
        score = entity.get("confidence", entity.get("score"))
        return text, entity.get("start"), entity.get("end"), score
    raise TypeError(f"argument entity must be str or dict, got {type(entity).__name__}")


def _mention(
    doc_id: str,
    event_type: str,
    instance: str,
    role: str,
    text: str,
    start: Optional[int],
    end: Optional[int],
    score: Optional[float],
) -> Dict[str, Any]:
    return {
        "doc_id": doc_id,
        "event_type": event_type,
        "instance": instance,
        "role": role,
        "text": text,
        "surface": surface_of(text),
        "start": start,
        "end": end,
        "score": score,
    }


def mentions_from_events(doc_id: str, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Events shaped as ``{event_type, arguments: [{role, entity}]}``."""
    mentions = []
    for index, event in enumerate(events):
        instance = str(event.get("id") or index)
        event_type = event["event_type"]
        for argument in event.get("arguments") or []:
            text, start, end, score = _unpack(argument.get("entity", argument.get("text")))
            if argument.get("start") is not None:
                start = argument["start"]
            if argument.get("end") is not None:
                end = argument["end"]
            if argument.get("score") is not None:
                score = argument["score"]
            if not text:
                continue
            mentions.append(_mention(doc_id, event_type, instance, argument["role"], text, start, end, score))
    return mentions


def mentions_from_extraction(doc_id: str, block: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """The model's ``event_extraction`` block: ``{type: [{triggers, arguments}]}``."""
    mentions = []
    for event_type, instances in block.items():
        for index, instance in enumerate(instances or []):
            instance_id = f"{event_type}#{index}"
            for argument in instance.get("arguments") or []:
                text, start, end, score = _unpack(argument.get("entity"))
                if not text:
                    continue
                mentions.append(
                    _mention(doc_id, event_type, instance_id, argument["role"], text, start, end, score)
                )
    return mentions


def mentions_from_wikievents(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """One raw WikiEvents document: ``event_mentions`` plus token offsets."""
    offsets = _char_offsets(doc["text"], doc["tokens"]) if doc.get("tokens") else []
    spans: Dict[str, Tuple[int, int]] = {}
    for mention in doc.get("entity_mentions") or []:
        if not offsets:
            break
        spans[mention["id"]] = (offsets[mention["start"]][0], offsets[mention["end"] - 1][1])
    mentions = []
    for index, event in enumerate(doc.get("event_mentions") or []):
        instance = str(event.get("id") or index)
        for argument in event.get("arguments") or []:
            span = spans.get(argument.get("entity_id"))
            start, end = span if span else (None, None)
            text = argument.get("text") or ""
            if not text:
                continue
            mentions.append(
                _mention(doc["doc_id"], event["event_type"], instance, argument["role"], text, start, end, None)
            )
    return mentions


def document_mentions(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Mentions from a raw WikiEvents doc, a model prediction, or a plain event list."""
    if "event_mentions" in doc:
        return mentions_from_wikievents(doc)
    block = doc.get("event_extraction")
    if block is None and isinstance(doc.get("output"), dict):
        block = doc["output"].get("event_extraction")
    if block is not None:
        return mentions_from_extraction(doc["doc_id"], block)
    return mentions_from_events(doc["doc_id"], doc.get("events") or [])


def corroborate(mentions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Same type, role, and surface in two or more documents."""
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for mention in mentions:
        if not mention["surface"]:
            continue
        grouped[(mention["event_type"], mention["role"], mention["surface"])].append(mention)
    derived = []
    for (event_type, role, surface), support in sorted(grouped.items()):
        documents = sorted({item["doc_id"] for item in support})
        if len(documents) < 2:
            continue
        derived.append(
            {
                "predicate": "corroboration",
                "event_type": event_type,
                "role": role,
                "surface": surface,
                "documents": documents,
                "support": support,
            }
        )
    return derived


def _by_instance(mentions: List[Dict[str, Any]]) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for mention in mentions:
        grouped[(mention["doc_id"], mention["instance"], mention["event_type"])].append(mention)
    return grouped


def contradict(mentions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Shared anchor surface, and a role both instances fill differently."""
    instances = _by_instance(mentions)
    keys = sorted(instances)
    derived = []
    for left_index, left_key in enumerate(keys):
        left_doc, _, event_type = left_key
        left = instances[left_key]
        left_roles = _role_surfaces(left)
        for right_key in keys[left_index + 1 :]:
            right_doc, _, right_type = right_key
            if right_doc == left_doc or right_type != event_type:
                continue
            right = instances[right_key]
            right_roles = _role_surfaces(right)
            anchors = []
            for role in sorted(set(left_roles) & set(right_roles)):
                shared = left_roles[role] & right_roles[role]
                for surface in sorted(shared):
                    anchors.append({"role": role, "surface": surface})
            if not anchors:
                continue
            for role in sorted(set(left_roles) & set(right_roles)):
                only_left = left_roles[role] - right_roles[role]
                only_right = right_roles[role] - left_roles[role]
                if not only_left or not only_right:
                    continue
                derived.append(
                    {
                        "predicate": "contradiction",
                        "event_type": event_type,
                        "role": role,
                        "anchor": anchors,
                        "left": _side(left_doc, left_key[1], only_left, left, role),
                        "right": _side(right_doc, right_key[1], only_right, right, role),
                    }
                )
    return derived


def _role_surfaces(mentions: List[Dict[str, Any]]) -> Dict[str, set]:
    roles: Dict[str, set] = defaultdict(set)
    for mention in mentions:
        if mention["surface"]:
            roles[mention["role"]].add(mention["surface"])
    return roles


def _side(doc_id: str, instance: str, surfaces: set, mentions: List[Dict[str, Any]], role: str) -> Dict[str, Any]:
    return {
        "doc_id": doc_id,
        "instance": instance,
        "surfaces": sorted(surfaces),
        "support": [item for item in mentions if item["role"] == role and item["surface"] in surfaces],
    }


def build_case(docs: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """The graph for one case. ``docs`` are already the documents of that case."""
    docs = list(docs)
    mentions: List[Dict[str, Any]] = []
    for doc in docs:
        mentions.extend(document_mentions(doc))
    return {
        "doc_ids": [doc["doc_id"] for doc in docs],
        "asserted": mentions,
        "corroboration": corroborate(mentions),
        "contradiction": contradict(mentions),
    }


def summarize(graph: Dict[str, Any]) -> str:
    """One block: counts, then each derived predicate with its support."""
    lines = [
        f"docs {graph['doc_ids']}",
        f"asserted {len(graph['asserted'])}",
        f"corroboration {len(graph['corroboration'])}",
        f"contradiction {len(graph['contradiction'])}",
    ]
    for item in graph["corroboration"]:
        spans = ", ".join(
            f"{edge['doc_id']}[{edge['start']}:{edge['end']}] score={edge['score']}"
            for edge in item["support"]
        )
        lines.append(
            f"  CORR {item['event_type']} {item['role']}={item['surface']!r} {spans}"
        )
    for item in graph["contradiction"]:
        anchor = ", ".join(f"{a['role']}={a['surface']}" for a in item["anchor"])
        lines.append(
            f"  CONT {item['event_type']} {item['role']} "
            f"{item['left']['doc_id']} {item['left']['surfaces']} vs "
            f"{item['right']['doc_id']} {item['right']['surfaces']} anchor {anchor}"
        )
    return "\n".join(lines)


def load_raw(path: Path, doc_ids: List[str]) -> List[Dict[str, Any]]:
    """The named documents, in the order given, from a WikiEvents JSONL file."""
    wanted = set(doc_ids)
    found = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("doc_id") in wanted:
                found[row["doc_id"]] = row
    missing = [doc_id for doc_id in doc_ids if doc_id not in found]
    if missing:
        raise KeyError(f"missing {missing} in {path}")
    return [found[doc_id] for doc_id in doc_ids]


CASE_IDS = ["wiki_ied_bombings_1_news_4", "wiki_ied_bombings_1_news_3"]
CONTROL_IDS = ["road_ied_8", "suicide_ied_114"]
RAW_DEV = Path("/Volumes/Development/tmp/wikievents_raw/dev.jsonl")


def main() -> None:
    case = build_case(load_raw(RAW_DEV, CASE_IDS))
    control = build_case(load_raw(RAW_DEV, CONTROL_IDS))
    print("GOLD CASE")
    print(summarize(case))
    print("GOLD CONTROL")
    print(summarize(control))


if __name__ == "__main__":
    main()
