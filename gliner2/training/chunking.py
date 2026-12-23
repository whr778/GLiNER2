"""Sliding-window chunking for long training records.

When :class:`gliner2.training.trainer.TrainingConfig.sliding_window` is on, the
trainer expands every record whose tokenized length exceeds the window into a
sequence of overlapping chunks **before** the DataLoader sees the data. Each
chunk inherits a filtered copy of the gold annotations so the model only
trains on supervision that actually appears inside the chunk.

Per-task filtering rules:

* **Entities and relations** — use annotated occurrences when present, otherwise
  use verbatim surface membership.
* **Entity descriptions** — keep descriptions only for entity types that
  survived the entity filter in this chunk.
* **Classifications** — doc-level labels are inherited by every chunk
  (each chunk becomes its own "given this fragment, the parent doc is X"
  training example).
* **Relations** — emit only when **both** head and tail appear in the
  same chunk; drop split-across-chunks relations.
* **Events** — emit only when the trigger appears in the chunk; per-event
  arguments are independently filtered (so the same event may surface
  with fewer arguments in some chunks).
* **JSON structures** — passed through unchanged, together with their
  ``record_metadata`` declaration and ``field_dtypes``; the processor's
  existing verbatim filter handles missing-field cases at collation time.
  The declaration is deliberately NOT filtered by surface: it describes the
  record TYPE, not which instances landed in this window, so an anchor whose
  surface falls outside a chunk still yields its field query (the query comes
  from the gold keys, which pass through) and simply carries no mention —
  exactly what already happens for a short record whose anchor value is not
  verbatim in its text.

Window / stride are measured in **subword tokens** from the encoder's
tokenizer. Chunk character boundaries are snapped left/right to whitespace
so word tokens aren't broken across chunks. Records that fit within
``window_size`` subwords are emitted unchanged (no chunking).

With ``stride < window_size``, annotations whose surfaces fall in the
overlap region naturally repeat across multiple adjacent chunks — that's
intentional, it just gives the model slightly more supervision on those
spans.
"""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

# Supervision lost to window cuts, counted as it happens: whole events with no
# trigger in the chunk, individual trigger mentions cut away, and arguments
# whose entity fell outside the chunk. Read via `chunking_drop_counts()`.
_CHUNK_DROPS: "Counter[str]" = Counter()


def chunking_drop_counts() -> "Counter[str]":
    """Event supervision dropped by chunking, by kind, and how often."""
    return _CHUNK_DROPS


def chunk_text_by_subwords(
    text: str,
    tokenizer,
    window_size: int,
    stride: int,
) -> List[Tuple[int, int, str]]:
    """Split ``text`` into overlapping subword-token chunks.

    Args:
        text: The input string.
        tokenizer: A HuggingFace fast tokenizer (must support
            ``return_offsets_mapping=True``).
        window_size: Window length in subword tokens.
        stride: Step in subword tokens between consecutive chunks.

    Returns:
        A list of ``(char_start, char_end, chunk_text)`` tuples. If the
        whole text fits in ``window_size`` subwords, returns one item with
        the full text and ``(0, len(text), text)`` spans. Boundaries are
        snapped to whitespace so chunks never end mid-word.
    """
    if window_size <= 0 or stride <= 0:
        raise ValueError(
            f"window_size and stride must be positive, got {window_size}/{stride}"
        )

    # verbose=False suppresses the "Token indices sequence length is longer
    # than the specified maximum sequence length for this model" warning.
    # We only use the offset mapping to compute chunk boundaries — the long
    # sequence is never fed through the encoder, so the warning is harmless.
    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        verbose=False,
    )
    offsets = enc["offset_mapping"]
    n = len(offsets)

    if n <= window_size:
        return [(0, len(text), text)]

    chunks: List[Tuple[int, int, str]] = []
    start = 0
    n_text = len(text)
    while True:
        end = min(start + window_size, n)
        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]
        # Don't expand every window back to the whole document in unspaced scripts.
        margin = min(32, window_size)
        for pos in range(char_start, max(0, char_start - margin - 1), -1):
            if text[pos - 1].isspace():
                char_start = pos
                break
        for pos in range(char_end, min(n_text, char_end + margin + 1)):
            if text[pos].isspace():
                char_end = pos
                break
        chunks.append((char_start, char_end, text[char_start:char_end]))
        if end == n:
            break
        start += stride
    return chunks


# ---------------------------------------------------------------------------
# Per-task annotation filters
# ---------------------------------------------------------------------------

def _filter_entities(
    entities: Dict[str, List[str]],
    chunk_text: str,
) -> Dict[str, List[str]]:
    kept: Dict[str, List[str]] = {}
    for etype, surfaces in (entities or {}).items():
        if not isinstance(etype, str) or not isinstance(surfaces, list):
            continue
        in_chunk = [s for s in surfaces if isinstance(s, str) and s in chunk_text]
        if in_chunk:
            kept[etype] = in_chunk
    return kept


def _filter_relations(
    relations: List[Dict[str, Any]],
    chunk_text: str,
) -> List[Dict[str, Any]]:
    kept: List[Dict[str, Any]] = []
    for rel in relations or []:
        if not isinstance(rel, dict) or not rel:
            continue
        # Each rel dict is {name: {head, tail, ...}}.
        all_pass = True
        for _, fields in rel.items():
            if not isinstance(fields, dict):
                all_pass = False
                break
            head = fields.get("head")
            tail = fields.get("tail")
            if not (isinstance(head, str) and head and head in chunk_text):
                all_pass = False
                break
            if not (isinstance(tail, str) and tail and tail in chunk_text):
                all_pass = False
                break
        if all_pass:
            kept.append(rel)
    return kept


def _in_chunk(value: Any, chunk_text: str, c_start: int, c_end: int) -> Any:
    """``value`` as it reads in the chunk, or None if it is not there.

    A string survives if it occurs in the chunk text. Offset gold (``{text, start, end}``, TODO #26)
    survives only if its span lies inside ``[c_start, c_end)``, re-based to the chunk -- as
    ``_chunk_clusters`` does for coref. Dropping it (the old ``isinstance(str)`` filter) lost every
    offset-anchored event of a windowed document.
    """
    if isinstance(value, str):
        return value if value and value in chunk_text else None
    if isinstance(value, dict) and {"text", "start", "end"} <= value.keys():
        if c_start <= value["start"] and value["end"] <= c_end:
            return dict(value, start=value["start"] - c_start, end=value["end"] - c_start)
    return None


def _filter_events(
    events: List[Dict[str, Any]],
    chunk_text: str,
    c_start: int = 0,
    c_end: Optional[int] = None,
    *,
    document_events: bool = False,
) -> List[Dict[str, Any]]:
    """Document event IDs group independent mentions. Ordinary trigger phrases are indivisible."""
    c_end = c_start + len(chunk_text) if c_end is None else c_end
    kept: List[Dict[str, Any]] = []
    for ev in events or []:
        if not isinstance(ev, dict):
            continue
        triggers = ev.get("triggers")
        if not isinstance(triggers, list) or not triggers:
            continue
        placed_all = [_in_chunk(t, chunk_text, c_start, c_end) for t in triggers]
        placed = [t for t in placed_all if t is not None]
        # A multi-trigger event keeps the mentions that landed in this chunk:
        # dropping the whole event because one coreferent trigger fell outside
        # the window threw away the in-chunk trigger's argument supervision.
        # `document_events` (ACE) already behaved this way; ordinary events now
        # do too. Every loss is counted in `_CHUNK_DROPS`.
        if not placed:
            _CHUNK_DROPS["events_dropped_no_trigger_in_chunk"] += 1
            continue
        _CHUNK_DROPS["trigger_mentions_cut"] += len(placed_all) - len(placed)
        kept_args: List[Dict[str, Any]] = []
        for arg in ev.get("arguments") or []:
            if not isinstance(arg, dict):
                continue
            entity = _in_chunk(arg.get("entity"), chunk_text, c_start, c_end)
            if entity is not None:
                kept_args.append(dict(arg, entity=entity))
            else:
                _CHUNK_DROPS["arguments_cut"] += 1
        kept.append(dict(ev, triggers=placed, arguments=kept_args))
    return kept


def _filter_record_output(
    output: Dict[str, Any],
    chunk_text: str,
    c_start: int = 0,
    c_end: Optional[int] = None,
    *,
    document_events: bool = False,
) -> Dict[str, Any]:
    """Return a new ``output`` dict filtered to annotations present in ``chunk_text``."""
    new_out: Dict[str, Any] = {}

    ent = _filter_entities(output.get("entities") or {}, chunk_text)
    if ent:
        new_out["entities"] = ent

    descs = output.get("entity_descriptions") or {}
    if "entities" in new_out and isinstance(descs, dict):
        kept_descs = {t: d for t, d in descs.items() if t in new_out["entities"]}
        if kept_descs:
            new_out["entity_descriptions"] = kept_descs

    # Classifications: inherited unchanged on every chunk.
    if "classifications" in output:
        new_out["classifications"] = output["classifications"]

    rels = _filter_relations(output.get("relations") or [], chunk_text)
    if rels:
        new_out["relations"] = rels

    evs = _filter_events(output.get("events") or [], chunk_text, c_start, c_end,
                         document_events=document_events)
    if evs:
        new_out["events"] = evs
    if evs or output.get("absent_events"):
        if output.get("event_descriptions"):
            new_out["event_descriptions"] = output["event_descriptions"]
        if output.get("event_role_descriptions"):
            new_out["event_role_descriptions"] = output["event_role_descriptions"]

    # JSON structures pass through; the processor verbatim-filters fields.
    if output.get("json_structures"):
        new_out["json_structures"] = output["json_structures"]
        # The record DECLARATION rides with them, in full. It is schema, not gold: `mode`,
        # the anchor's NAME, per-field `cardinality`/`exclusive` and `occurrence_policy`
        # are properties of the record TYPE, and not one of them is chunk-dependent -- so
        # there is nothing here to filter by surface. Dropping it left every CHUNKED long
        # document carrying a structure the boundary record head cannot decode: it trains
        # nothing and raises nothing. Measured on text2json before the fix: 98 records
        # chunk, and all 235 of their chunks lost the declaration while keeping the gold.
        # `field_dtypes` is the sibling carrier `structure_field_dtypes` reads to decide
        # cardinality, and `Schema.build()` writes it, so it goes the same way.
        if output.get("record_metadata"):
            new_out["record_metadata"] = output["record_metadata"]
        if output.get("field_dtypes"):
            new_out["field_dtypes"] = output["field_dtypes"]
    if output.get("json_descriptions"):
        new_out["json_descriptions"] = output["json_descriptions"]

    return new_out


def _chunk_clusters(clusters, c_start: int, c_end: int) -> List[List[Dict[str, Any]]]:
    """The coref clusters inside ``[c_start, c_end)``, offsets re-based to the chunk."""
    out = []
    for cluster in clusters or []:
        kept = [dict(m, start=m["start"] - c_start, end=m["end"] - c_start)
                for m in cluster if c_start <= m["start"] and m["end"] <= c_end]
        if kept:
            out.append(kept)
    return out


def _chunk_mentions(record, output, text, start, end):
    """Rebuild the surface views from the exact mentions inside this window."""
    metadata = {}
    if "_entity_mentions" in record:
        mentions = [span for m in record["_entity_mentions"]
                    if (span := _in_chunk(m, text, start, end)) is not None]
        metadata["_entity_mentions"] = mentions
        entities = {}
        for mention in mentions:
            surfaces = entities.setdefault(mention["label"], [])
            if mention["text"] not in surfaces:
                surfaces.append(mention["text"])
        output.pop("entities", None)
        if entities:
            output["entities"] = entities
    if "_relation_mentions" in record:
        pairs, relations = [], []
        for pair in record["_relation_mentions"]:
            head = _in_chunk(pair["head"], text, start, end)
            tail = _in_chunk(pair["tail"], text, start, end)
            if head is not None and tail is not None:
                pairs.append(dict(pair, head=head, tail=tail))
                relation = {pair["label"]: {"head": head["text"], "tail": tail["text"]}}
                if relation not in relations:
                    relations.append(relation)
        metadata["_relation_mentions"] = pairs
        output.pop("relations", None)
        if relations:
            output["relations"] = relations
    return metadata


def _record_has_content(out: Dict[str, Any]) -> bool:
    return any(k in out for k in (
        "entities", "relations", "events", "classifications", "json_structures",
    ))


def chunk_records(
    records: List[Dict[str, Any]],
    tokenizer,
    window_size: int,
    stride: int,
    desc: Optional[str] = "chunking",
    show_progress: bool = True,
    use_coref_clusters: bool = True,
) -> List[Dict[str, Any]]:
    """Expand ``records`` into overlapping subword-window chunks.

    Records that fit within ``window_size`` subwords are passed through
    unchanged. Chunks with no usable supervision after filtering are
    dropped.

    A tqdm progress bar is shown by default (set ``show_progress=False``
    to silence it); the bar's ``postfix`` reports running counts of
    pass-through records, records actually chunked, and chunks emitted
    so the user can see the windowing pass making progress on long
    corpora.
    """
    expanded: List[Dict[str, Any]] = []
    n_chunked = 0
    n_passthrough = 0
    iterator = tqdm(
        records,
        desc=desc,
        disable=not show_progress,
        unit="rec",
    )
    for record in iterator:
        output = record.get("output")
        if not use_coref_clusters and isinstance(output, dict) and not _record_has_content(output) and record.get("coref_clusters"):
            continue
        text = record.get("input")
        if text is None:
            text = record.get("text")
        if not isinstance(text, str) or not text:
            expanded.append(
                {k: v for k, v in record.items() if k != "coref_clusters"}
                if not use_coref_clusters and "coref_clusters" in record
                else record
            )
            n_passthrough += 1
            continue
        chunks = chunk_text_by_subwords(text, tokenizer, window_size, stride)
        if len(chunks) == 1 and chunks[0][2] == text:
            expanded.append(
                {k: v for k, v in record.items() if k != "coref_clusters"}
                if not use_coref_clusters and "coref_clusters" in record
                else record
            )
            n_passthrough += 1
            continue
        if output is None:
            # Inference-shape records carry their schema under "schema";
            # pass them through unchunked (training never sees them).
            expanded.append(
                {k: v for k, v in record.items() if k != "coref_clusters"}
                if not use_coref_clusters and "coref_clusters" in record
                else record
            )
            n_passthrough += 1
            continue
        n_chunked += 1
        for c_start, c_end, chunk_text in chunks:
            new_out = _filter_record_output(output, chunk_text, c_start, c_end,
                                            document_events=record.get("_ace_document", False))
            mentions = _chunk_mentions(record, new_out, chunk_text, c_start, c_end)
            clusters = (
                _chunk_clusters(record.get("coref_clusters"), c_start, c_end)
                if use_coref_clusters
                else []
            )
            if not _record_has_content(new_out) and sum(map(len, clusters)) < 2:
                continue
            chunk = {"input": chunk_text, "output": new_out, **mentions}
            if clusters:
                chunk["coref_clusters"] = clusters
            # Carry provenance for the same reason record_metadata is carried: a chunk
            # that forgets which corpus it came from cannot be protected by
            # `partial_annotation`, and the loss of the tag would be silent.
            if record.get("_corpus"):
                chunk["_corpus"] = record["_corpus"]
            expanded.append(chunk)
        if show_progress:
            iterator.set_postfix(
                chunked=n_chunked,
                passthrough=n_passthrough,
                out=len(expanded),
            )
    if _CHUNK_DROPS:
        logger.info("chunking supervision drops: %s", dict(_CHUNK_DROPS))
    return expanded
