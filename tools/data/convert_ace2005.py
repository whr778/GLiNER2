"""Convert ACE 2005 (English, Arabic, Chinese) annotations to GLiNER2 JSONL.

Co-trains entities, relations, events, and entity coreference from a single ACE
document. ACE 2005 (LDC2006T06) ships English, Arabic, and Chinese under the
same ontology: 7 entity types (45 subtypes), 6 relation types (18 subtypes),
33 ``Type.Subtype`` event subtypes, and document-level entity & event coreference
clusters.

For each ``.apf.xml`` / ``.sgm`` pair in an ``adj/`` folder the converter emits
one record::

    {"input": "<doc headline + body>",
     "output": {
         "entities":  {"PER": ["John Smith", "He"], "ORG": ["AT&T Corp"]},
         "relations": [{"ORG-AFF": {"head": "John Smith", "tail": "AT&T Corp"}}],
         "events":    [{"event_type": "Conflict.Attack",
                        "triggers": ["attacked"],
                        "arguments": [{"role": "Attacker", "entity": "John Smith"}]}],
         "mention_types": {"John Smith": "NAM", "He": "PRO"}
     },
     "coref_clusters": [
         [{"text": "John Smith", "start": 0, "end": 10},
          {"text": "He", "start": 42, "end": 44}],
         [{"text": "AT&T Corp", "start": 21, "end": 30}]
     ]}

Taxonomy defaults match the standard ACE05 / OneIE benchmark and ``eb23a``'s
unified label space (``labels/unified-full-v4.yaml``):

* **Entities**: 7 top-level types (``PER``, ``ORG``, ``GPE``, ``LOC``, ``FAC``,
  ``VEH``, ``WEA`` -> mapped by ``unified-full-v4.yaml`` to ``Person``,
  ``Organization``, ``GPE``, ``Location``, ``Facility``, ``VEH``, ``WEA``). Pass
  ``--entity-subtypes`` for the 45 ``TYPE.SUBTYPE`` labels.
* **Relations**: 6 top-level types (``ART``, ``GEN-AFF``, ``ORG-AFF``,
  ``PART-WHOLE``, ``PER-SOC``, ``PHYS``). Pass ``--relation-subtypes`` for the
  18 ``TYPE.SUBTYPE`` labels.
* **Events**: 33 ``TYPE.SUBTYPE`` subtypes (``Conflict.Attack``, ``Life.Die``,
  etc.). Pass ``--no-event-subtypes`` for the 8 coarse types.

Pass ``--offsets`` to write event triggers and arguments as
``{"text": ..., "start": ..., "end": ...}`` character spans into the normalized
``input`` text (marking only the annotated occurrence during training while
remaining transparent to string-level evaluation). ``coref_clusters`` always
carries exact ``{"text", "start", "end"}`` mention spans per ``<entity>`` cluster.

Pass ``--merge-event-mentions`` to merge coreferent ``<event_mention>`` children
of the same ``<event>`` into a single multi-trigger event record (feeding
``record_coreferent_ownership`` and ``record_coref_link``). Default emits one
event dict per ``<event_mention>`` for OneIE / per-trigger comparability.
With both ``--offsets`` and ``--merge-event-mentions``, the document also
carries ``_entity_mentions`` and ``_relation_mentions``. These pin training
to typed mentions and directed Arg-1/Arg-2 pairs, while ``output`` retains
the surface lists used by existing consumers.
Document conversion requires exact offsets. An ambiguous occurrence stops
conversion before writing splits, with the APF file and mention ID.

Entity surfaces use each mention's **head** span by default (dropping
determiners and modifiers: "the vice president" -> "president"); pass
``--extent-offsets`` to keep full extents across entities, relations, event
arguments, and ``coref_clusters``.

Usage::

    # Convert all three ACE 2005 languages (English, Arabic, Chinese):
    uv run python tools/data/convert_ace2005.py \\
        --input /path/to/ace_2005_td_v7/data/English \\
        --out data/ace2005_eng.jsonl --offsets
    uv run python tools/data/convert_ace2005.py \\
        --input /path/to/ace_2005_td_v7/data/Arabic \\
        --out data/ace2005_ara.jsonl --offsets
    uv run python tools/data/convert_ace2005.py \\
        --input /path/to/ace_2005_td_v7/data/Chinese \\
        --out data/ace2005_zho.jsonl --offsets

    # Drop pronominal mentions (cascading to relations, event args, and clusters):
    uv run python tools/data/convert_ace2005.py \\
        --input /path/to/ace_2005_td_v7/data/English \\
        --out data/ace2005_eng.jsonl --offsets \\
        --filter-config tools/data/config/mention_filter_nam_nom.yaml
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_DATA_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _DATA_DIR.parents[1]
for _p in (str(_DATA_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from _ace_offsets import OffsetEvidence, project, scan_offsets  # noqa: E402
from _mention_filter import MentionFilter, load_mention_filter  # noqa: E402
from _split import clean_text, dumps_record  # noqa: E402
from _stratify import (  # noqa: E402
    coverage_summary,
    derive_split_paths,
    parse_ratios,
    stratified_split,
)
from gliner2.processing.word_splitter import WhitespaceTokenSplitter  # noqa: E402
from gliner2.training.ace_document import require_ace_document  # noqa: E402
from tools.data._ace_boundaries import BoundaryDiagnostics  # noqa: E402
from tools.data._ace_quarantine import Quarantine  # noqa: E402


SGM_TOKEN_RE = re.compile(r"<[^>]+>|&(?:#\d+|#x[0-9a-fA-F]+|\w+);|.", re.DOTALL)
BODY_RE = re.compile(r"<BODY\b[^>]*>(.*?)</BODY>", re.DOTALL | re.IGNORECASE)
TEXT_RE = re.compile(r"<TEXT\b[^>]*>(.*?)</TEXT>", re.DOTALL | re.IGNORECASE)
CJK_WRAP_RE = re.compile(r"(?<=[\u3400-\u9fff\uf900-\ufaff])[\r\n]+(?=[\u3400-\u9fff\uf900-\ufaff])")
WS_RE = re.compile(r"\s+")
_NO_SPACE = object()


def _is_cjk(ch: str) -> bool:
    return bool(ch) and ("\u3400" <= ch[-1] <= "\u9fff" or "\uf900" <= ch[-1] <= "\ufaff")


def _normalize_surface(raw: str) -> str:
    cleaned = clean_text(raw)
    cleaned = CJK_WRAP_RE.sub("", cleaned)
    return WS_RE.sub(" ", cleaned).strip()


# ---------------------------------------------------------------------------
# SGM / APF parsing and exact offset projection
# ---------------------------------------------------------------------------

def _counts_literal_escapes(sgm_text: str, root: ET.Element) -> bool:
    """Choose one offset convention per document using exact APF matches before normalization."""
    if "&" not in sgm_text:
        return False
    raw = re.sub(r"<[^>]+>", "", sgm_text)
    decoded = html.unescape(raw)
    if raw == decoded:
        return False
    literal_hits = decoded_hits = 0
    for cs in root.iter("charseq"):
        if not (cs.text and cs.get("START", "").isdigit() and cs.get("END", "").isdigit()):
            continue
        start, end = int(cs.get("START")), int(cs.get("END")) + 1
        literal_hits += html.unescape(raw[start:end]) == html.unescape(cs.text)
        decoded_hits += decoded[start:end] == cs.text
    return literal_hits > decoded_hits


def _extract_sgml_with_map(
    sgm_text: str, *, literal_escapes: bool = False,
) -> Tuple[str, Dict[int, Tuple[int, int]]]:
    """Extract normalized document text and map LDC tagless char indices into it.

    LDC ACE 2005 ``<charseq START="s" END="e">`` counts 0-indexed inclusive
    characters across the tag-stripped ``.sgm`` document. When offsets count
    literal escapes, advance over the whole escape but emit its decoded text.
    ``<BODY>`` (preferring ``<HEADLINE>`` + ``<TEXT>`` when ``<BODY>`` is
    present, falling back to ``<TEXT>``) is extracted, HTML entities are
    unescaped, whitespace is collapsed, and ``clean_text`` normalization is
    applied while recording each LDC character's ``(start, end)`` in the final
    string.
    """
    m = BODY_RE.search(sgm_text) or TEXT_RE.search(sgm_text)
    c_start, c_end = (m.start(1), m.end(1)) if m else (0, len(sgm_text))

    stream: List[Tuple[str, Optional[int]]] = []
    ldc_idx = 0
    for tok_match in SGM_TOKEN_RE.finditer(sgm_text):
        tok = tok_match.group(0)
        in_body = c_start <= tok_match.start() < c_end
        if tok.startswith("<"):
            if in_body:
                stream.append((" ", None))
            continue
        decoded = html.unescape(tok)
        for ch in decoded:
            if in_body:
                stream.append((ch, ldc_idx))
            ldc_idx += 1
        if literal_escapes:
            ldc_idx += len(tok) - len(decoded)

    # Group starter + combining marks before running clean_text so canonical
    # composition/reordering (e.g. Arabic Alef + hamza above -> 'أ') produces
    # the exact same string and offsets that whole-string dumps_record writes.
    tokens: List[Tuple[str, Any, Any]] = []
    for ch, pos in stream:
        norm = clean_text(ch)
        if not norm:
            continue
        if norm.isspace():
            tokens.append(("space", ch, pos))
            continue
        if unicodedata.combining(norm[0]) > 0 and tokens and tokens[-1][0] == "cluster":
            tokens[-1][1].append(norm)
            if pos is not None:
                tokens[-1][2].append(pos)
        else:
            tokens.append(("cluster", [norm], [pos] if pos is not None else []))

    out_parts: List[str] = []
    out_len = 0
    ldc_map: Dict[int, Tuple[int, int]] = {}
    pending_space: Any = _NO_SPACE
    pending_newline_only = True
    last_emitted = ""

    for kind, raw_part, positions in tokens:
        if kind == "space":
            ch, pos = raw_part, positions
            if out_len > 0:
                if ch not in ("\r", "\n"):
                    pending_newline_only = False
                if pending_space is _NO_SPACE or pos is not None:
                    pending_space = pos
            continue
        norm = clean_text("".join(raw_part))
        if not norm:
            continue
        if pending_space is not _NO_SPACE:
            if not (pending_newline_only and _is_cjk(last_emitted) and _is_cjk(norm[0])):
                out_parts.append(" ")
                if isinstance(pending_space, int):
                    ldc_map[pending_space] = (out_len, out_len + 1)
                out_len += 1
            pending_space = _NO_SPACE
            pending_newline_only = True
        out_parts.append(norm)
        last_emitted = norm
        for pos in positions:
            ldc_map[pos] = (out_len, out_len + len(norm))
        out_len += len(norm)

    result = "".join(out_parts)
    if clean_text(result) != result:
        raise ValueError("SGML stream normalization drifted from whole-string clean_text")
    return result, ldc_map


def _strip_sgml(sgm_text: str) -> str:
    """Return normalized document text from an ACE ``.sgm`` file."""
    text, _ = _extract_sgml_with_map(sgm_text)
    return text


def _unique_span(text: str, surface: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    """Accept exactly one occurrence, counting overlapping matches too."""
    pos = text.find(surface, start, end)
    if pos >= 0 and text.find(surface, pos + 1, end) == -1:
        return pos, pos + len(surface)
    return None


def _resolve_charseq(
    parent: ET.Element,
    sub_tag: str,
    text: str,
    ldc_map: Dict[int, Tuple[int, int]],
    *,
    document: bool = False,
) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """Return ``(surface, (start, end))`` in ``text`` for ``parent/<sub_tag>/charseq``."""
    sub = parent.find(sub_tag)
    if sub is None:
        return None, None
    cs = sub.find("charseq")
    if cs is None or cs.text is None:
        return None, None
    surface = _normalize_surface(cs.text)
    if not surface:
        return None, None

    _, projected = project(cs, text, ldc_map)
    if projected:
        cs_idx, ce_idx = projected
        if text[cs_idx:ce_idx] == surface:
            return surface, projected
        if not document:
            lo = max(0, cs_idx - 8)
            hi = min(len(text), cs_idx + len(surface) + 8)
            near = text.find(surface, lo, hi)
            if near != -1:
                return surface, (near, near + len(surface))

    if surface not in text:
        return None, None
    if document:
        if sub_tag in ("anchor", "head"):
            for tag in ("extent", "ldc_scope"):
                _, scope = _resolve_charseq(parent, tag, text, ldc_map, document=True)
                if scope:
                    return surface, _unique_span(text, surface, *scope)
        return surface, _unique_span(text, surface, 0, len(text))
    if cs.get("START") is None and text.count(surface) == 1:
        idx = text.index(surface)
        return surface, (idx, idx + len(surface))
    return surface, None


def _mention_span(
    emention: ET.Element,
    use_head: bool,
    text: str,
    ldc_map: Dict[int, Tuple[int, int]],
    *,
    document: bool = False,
) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
    """Surface text and ``(start, end)`` for an entity mention (head or extent)."""
    if use_head:
        head_text, head_span = _resolve_charseq(emention, "head", text, ldc_map, document=document)
        if head_text or (document and emention.find("head/charseq") is not None):
            return head_text, head_span
    return _resolve_charseq(emention, "extent", text, ldc_map, document=document)


def _as_gold_item(
    surface: str,
    span: Optional[Tuple[int, int]],
    offsets: bool,
    stats: Counter,
) -> Any:
    """Return ``{"text", "start", "end"}`` when ``offsets`` and ``span`` exist, else ``surface``."""
    if offsets:
        if span is not None:
            stats["offsets_placed"] += 1
            return {"text": surface, "start": span[0], "end": span[1]}
        stats["offsets_kept_as_string"] += 1
    return surface


def _pair_sgm(apf_path: Path) -> Optional[Path]:
    stem = apf_path.name
    if stem.endswith(".apf.xml"):
        sgm = apf_path.with_name(stem[:-len(".apf.xml")] + ".sgm")
    else:
        sgm = apf_path.with_suffix(".sgm")
    return sgm if sgm.is_file() else None


def parse_apf(
    apf_path: Path,
    keep_subtypes: Optional[bool] = None,
    mention_filter: Optional[MentionFilter] = None,
    stats: Optional[Counter] = None,
    use_head: bool = True,
    *,
    entity_subtypes: bool = False,
    relation_subtypes: bool = False,
    event_subtypes: bool = True,
    offsets: bool = False,
    merge_event_mentions: bool = False,
    offset_issues: Optional[list] = None,
    correct_offsets: bool = True,
) -> Optional[Dict[str, Any]]:
    """Parse one ``.apf.xml`` + ``.sgm`` pair into a single GLiNER2 record.

    When ``keep_subtypes`` is explicitly passed (True or False), it sets all
    three ``entity_subtypes`` / ``relation_subtypes`` / ``event_subtypes`` flags
    for backwards compatibility. Otherwise the canonical ACE05 defaults apply:
    top-level entities (7), top-level relations (6), subtyped events (33).
    """
    if keep_subtypes is not None:
        entity_subtypes = keep_subtypes
        relation_subtypes = keep_subtypes
        event_subtypes = keep_subtypes
    if mention_filter is None:
        mention_filter = MentionFilter(None)
    if stats is None:
        stats = Counter()

    sgm_path = _pair_sgm(apf_path)
    if sgm_path is None:
        return None
    try:
        tree = ET.parse(apf_path)
    except ET.ParseError:
        return None
    root = tree.getroot()

    try:
        sgm_text = sgm_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    document_offsets = offsets and merge_event_mentions
    literal_escapes = document_offsets and _counts_literal_escapes(sgm_text, root)
    if literal_escapes:
        for cs in root.iter("charseq"):
            if cs.text:
                cs.text = html.unescape(cs.text)
    text, ldc_map = _extract_sgml_with_map(sgm_text, literal_escapes=literal_escapes)
    if not text:
        return None

    evidence = OffsetEvidence(root, text, ldc_map, _normalize_surface)
    diagnostics = None
    first_issue = len(offset_issues) if offset_issues is not None else 0

    def invalid(kind):
        """An absent annotation field cannot be fixed by moving a character span."""
        if not document_offsets:
            return
        if offset_issues is None:
            raise ValueError(f"{apf_path.name}: invalid ACE {kind}")
        offset_issues.append(dict(kind=kind, applied=False))

    def recover(parent, tag, kind, description):
        """Collect all failures during an audit, but never return a partial document."""
        nonlocal diagnostics
        scope = None
        if tag in ("anchor", "head"):
            for context in ("extent", "ldc_scope"):
                _, scope = _resolve_charseq(parent, context, text, ldc_map, document=True)
                if scope:
                    break
        cs = parent.find(f"{tag}/charseq")
        issue = evidence.measure(cs, kind, scope)
        if issue["apf"] and issue["length"] and (issue["correction"] is None or not correct_offsets):
            if diagnostics is None:
                source = "".join(
                    tok if literal_escapes else html.unescape(tok)
                    for tok in SGM_TOKEN_RE.findall(sgm_text) if not tok.startswith("<")
                )
                diagnostics = BoundaryDiagnostics(source, literal_escapes, evidence)
            issue["boundary"] = diagnostics.measure(cs, issue)
            if issue["correction"] is None and issue["occurrences"]:
                evidence.boundary_correction(cs, issue, scope)
        issue["applied"] = correct_offsets and issue["correction"] is not None
        if offset_issues is not None:
            offset_issues.append(issue)
        if issue["applied"]:
            stats["offsets_corrected"] += 1
            return issue["correction"]
        if offset_issues is None:
            raise ValueError(f"{apf_path.name}: unresolved ACE {description}")
        return None

    # ----- entities & entity coreference clusters -----
    entity_mention_text: Dict[str, str] = {}
    entity_mention_span: Dict[str, Optional[Tuple[int, int]]] = {}
    placed_mentions: Dict[str, Dict[str, Any]] = {}
    entity_mentions: List[Dict[str, Any]] = []
    mention_types_out: Dict[str, str] = {}
    entity_mention_type: Dict[str, str] = {}
    filtered_mids: Set[str] = set()
    entities_by_type: Dict[str, List[str]] = {}
    clusters_out: List[List[Dict[str, Any]]] = []

    for entity in root.iter("entity"):
        etype = (entity.get("TYPE") or "").strip()
        esub = (entity.get("SUBTYPE") or "").strip()
        if not etype:
            invalid("entity_type")
            continue
        full_type = f"{etype}.{esub}" if entity_subtypes and esub else etype
        cluster_mentions: List[Dict[str, Any]] = []
        seen_cluster_spans: Set[Tuple[int, int]] = set()

        for emention in entity.iter("entity_mention"):
            mid = emention.get("ID")
            if not mid:
                invalid("entity_id")
                continue
            m_type = (emention.get("TYPE") or "").strip()
            entity_mention_type[mid] = m_type
            span_text, span_offs = _mention_span(
                emention, use_head, text, ldc_map, document=document_offsets,
            )
            if not mention_filter.allows(m_type):
                filtered_mids.add(mid)
                stats["filtered_mentions"] += 1
                continue
            if document_offsets and span_offs is None:
                tag = "head" if use_head and emention.find("head/charseq") is not None else "extent"
                span_offs = recover(emention, tag, "entity", f"entity mention {mid}")
                if span_offs is None:
                    continue
            if not span_text:
                continue
            entity_mention_text[mid] = span_text
            entity_mention_span[mid] = span_offs
            mention_types_out.setdefault(span_text, m_type)
            bucket = entities_by_type.setdefault(full_type, [])
            if span_text not in bucket:
                bucket.append(span_text)
            if span_offs is None:
                stats["coref_mentions_unplaced"] += 1
                continue
            mention = {"text": span_text, "start": span_offs[0], "end": span_offs[1]}
            if document_offsets:
                placed_mentions[mid] = mention
                entity_mentions.append({"label": full_type, **mention})
            if span_offs not in seen_cluster_spans:
                seen_cluster_spans.add(span_offs)
                cluster_mentions.append(mention)
                stats["coref_mentions_placed"] += 1

        if cluster_mentions:
            cluster_mentions.sort(key=lambda m: (m["start"], m["end"]))
            clusters_out.append(cluster_mentions)

    clusters_out.sort(key=lambda c: (c[0]["start"], c[0]["end"]))

    # ----- relations -----
    relations_out: List[Dict[str, Dict[str, str]]] = []
    relation_mentions: List[Dict[str, Any]] = []
    seen_rel: Set[Tuple[str, str, str]] = set()
    for rel in root.iter("relation"):
        rtype = (rel.get("TYPE") or "").strip()
        rsub = (rel.get("SUBTYPE") or "").strip()
        if not rtype:
            invalid("relation_type")
            continue
        rel_type = f"{rtype}.{rsub}" if relation_subtypes and rsub else rtype
        for rmention in rel.iter("relation_mention"):
            head_id = tail_id = None
            dropped_by_filter = False
            for ramg in rmention.iter("relation_mention_argument"):
                refid = ramg.get("REFID")
                role = (ramg.get("ROLE") or "").strip()
                if not refid:
                    continue
                if refid not in entity_mention_text:
                    if refid in filtered_mids:
                        dropped_by_filter = True
                    continue
                if role == "Arg-1":
                    head_id = refid
                elif role == "Arg-2":
                    tail_id = refid
            if dropped_by_filter and not (head_id and tail_id):
                stats["filtered_relations"] += 1
                continue
            if not head_id or not tail_id:
                invalid("relation_endpoints")
                continue
            head, tail = entity_mention_text[head_id], entity_mention_text[tail_id]
            head_span, tail_span = placed_mentions.get(head_id), placed_mentions.get(tail_id)
            if head_span and tail_span and head_span != tail_span:
                relation_mentions.append({"label": rel_type, "head": head_span, "tail": tail_span})
            elif head == tail:
                invalid("relation_endpoints")
                continue
            key = (rel_type, head, tail)
            if key in seen_rel:
                continue
            seen_rel.add(key)
            relations_out.append({rel_type: {"head": head, "tail": tail}})

    # ----- non-entity value / timex2 lookup (for event arguments) -----
    non_entity_spans: Dict[str, Tuple[str, Optional[Tuple[int, int]]]] = {}
    for tag, mtag in (("timex2", "timex2_mention"), ("value", "value_mention")):
        for item in root.iter(tag):
            for m_elem in item.iter(mtag):
                mid = m_elem.get("ID")
                if not mid:
                    continue
                s_txt, s_off = _resolve_charseq(m_elem, "extent", text, ldc_map, document=document_offsets)
                if s_txt:
                    non_entity_spans[mid] = (s_txt, s_off)

    # ----- events -----
    events_out: List[Dict[str, Any]] = []
    for evt in root.iter("event"):
        etype = (evt.get("TYPE") or "").strip()
        esub = (evt.get("SUBTYPE") or "").strip()
        if not etype:
            invalid("event_type")
            continue
        event_type = f"{etype}.{esub}" if event_subtypes and esub else etype
        merged_triggers: List[Any] = []
        seen_trigs: Set[Any] = set()
        merged_args: List[Dict[str, Any]] = []
        seen_merged_args: Set[Any] = set()

        for emention in evt.iter("event_mention"):
            anchor_text, anchor_span = _resolve_charseq(
                emention, "anchor", text, ldc_map, document=document_offsets,
            )
            if document_offsets and anchor_span is None:
                cs = emention.find("anchor/charseq")
                coords = f"START={cs.get('START')} END={cs.get('END')}" if cs is not None else "missing charseq"
                anchor_span = recover(
                    emention, "anchor", "trigger",
                    f"trigger {emention.get('ID')} (event {evt.get('ID')}, {coords})",
                )
            if not anchor_text and not document_offsets:
                continue

            arguments: List[Dict[str, Any]] = []
            seen_args: Set[Any] = set()
            for arg in emention.iter("event_mention_argument"):
                role = (arg.get("ROLE") or "").strip()
                if not role:
                    invalid("argument_role")
                    continue
                refid = arg.get("REFID")
                if refid in entity_mention_type and not mention_filter.allows(
                    entity_mention_type[refid]
                ):
                    stats["filtered_event_args"] += 1
                    continue

                arg_text: Optional[str] = None
                arg_span: Optional[Tuple[int, int]] = None
                if use_head and refid in entity_mention_text:
                    arg_text = entity_mention_text[refid]
                    arg_span = entity_mention_span.get(refid)
                elif refid in non_entity_spans:
                    arg_text, arg_span = non_entity_spans[refid]
                if not arg_text or (document_offsets and arg_span is None):
                    arg_text, arg_span = _resolve_charseq(
                        arg, "extent", text, ldc_map, document=document_offsets,
                    )
                if document_offsets and arg_span is None:
                    arg_span = recover(
                        arg, "extent", "argument",
                        f"argument {refid} (mention {emention.get('ID')}, role {role})",
                    )
                    if arg_span is None:
                        continue
                if not arg_text:
                    continue

                dedup_key = (role, arg_text, arg_span) if offsets and arg_span is not None else (role, arg_text)
                if dedup_key in seen_args:
                    continue
                seen_args.add(dedup_key)
                arg_item = _as_gold_item(arg_text, arg_span, offsets, stats)
                arguments.append({"role": role, "entity": arg_item})

            if document_offsets and anchor_span is None:
                continue
            trig_item = _as_gold_item(anchor_text, anchor_span, offsets, stats)
            trig_key = (anchor_text, anchor_span) if offsets and anchor_span is not None else anchor_text
            if merge_event_mentions:
                if trig_key not in seen_trigs:
                    seen_trigs.add(trig_key)
                    merged_triggers.append(trig_item)
                for a, dk in zip(arguments, [
                    (a["role"], a["entity"]["text"], (a["entity"]["start"], a["entity"]["end"]))
                    if isinstance(a["entity"], dict) else (a["role"], a["entity"])
                    for a in arguments
                ]):
                    if dk not in seen_merged_args:
                        seen_merged_args.add(dk)
                        merged_args.append(a)
            else:
                events_out.append({
                    "event_type": event_type,
                    "triggers": [trig_item],
                    "arguments": arguments,
                })

        if merge_event_mentions and merged_triggers:
            events_out.append({
                "event_id": evt.get("ID"),
                "event_type": event_type,
                "triggers": merged_triggers,
                "arguments": merged_args,
            })

    if offset_issues and any(not issue["applied"] for issue in offset_issues[first_issue:]):
        return None
    output: Dict[str, Any] = {}
    if entities_by_type:
        output["entities"] = entities_by_type
    if relations_out:
        output["relations"] = relations_out
    if events_out:
        output["events"] = events_out
    if mention_types_out:
        output["mention_types"] = mention_types_out

    if not output:
        return None
    record: Dict[str, Any] = {"input": text, "output": output}
    if document_offsets:
        record["_entity_mentions"] = entity_mentions
        record["_relation_mentions"] = relation_mentions
        record["_ace_document"] = True
    if clusters_out:
        record["coref_clusters"] = clusters_out
    if document_offsets:
        require_ace_document(record, apf_path.name)
    _verify_record_offsets(record)
    return record


def _verify_record_offsets(record: Dict[str, Any]) -> None:
    """Verify input is clean_text-idempotent and every offset span matches verbatim."""
    text = record["input"]
    if clean_text(text) != text:
        raise ValueError("record input is not clean_text-idempotent; dumps_record would shift offsets")
    for ev in record["output"].get("events") or []:
        for trig in ev.get("triggers") or []:
            if isinstance(trig, dict) and text[trig["start"]:trig["end"]] != trig["text"]:
                raise ValueError(f"trigger span {trig!r} covers {text[trig['start']:trig['end']]!r}")
        for arg in ev.get("arguments") or []:
            ent = arg.get("entity")
            if isinstance(ent, dict) and text[ent["start"]:ent["end"]] != ent["text"]:
                raise ValueError(f"argument span {ent!r} covers {text[ent['start']:ent['end']]!r}")
    for cluster in record.get("coref_clusters") or []:
        for m in cluster:
            if text[m["start"]:m["end"]] != m["text"]:
                raise ValueError(f"coref span {m!r} covers {text[m['start']:m['end']]!r}")


def iter_apf_files(root: Path):
    """Yield ``.apf.xml`` files from the adjudicated (``adj``) folders only."""
    for path in sorted(root.rglob("*.apf.xml")):
        if root.name == "adj" or "adj" in path.relative_to(root).parts:
            yield path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _stats(records: List[Dict[str, Any]]) -> str:
    n_ent = sum(len(r["output"].get("entities") or {}) for r in records)
    n_rel = sum(len(r["output"].get("relations") or []) for r in records)
    n_evt = sum(len(r["output"].get("events") or []) for r in records)
    n_clu = sum(len(r.get("coref_clusters") or []) for r in records)
    return (
        f"docs={len(records)} entity_types_sum={n_ent} "
        f"relations={n_rel} events={n_evt} coref_clusters={n_clu}"
    )


def alignment_summary(records: List[Dict[str, Any]], splitter=None) -> str:
    """Measure exact word-boundary alignment across entities, relations, events, and coref."""
    if splitter is None:
        splitter = WhitespaceTokenSplitter()
    c: Counter = Counter()
    mtype_tot: Counter = Counter()
    mtype_ok: Counter = Counter()
    trig_examples: List[str] = []
    ent_examples: List[str] = []

    for rec in records:
        text = rec["input"]
        out = rec["output"]
        w_spans = list(splitter(text, lower=True))
        words = [t for t, _, _ in w_spans]
        starts = {s for _, s, _ in w_spans}
        ends = {e for _, _, e in w_spans}
        mtypes = out.get("mention_types") or {}

        def _sub_ok(surface: str) -> bool:
            sub = [t for t, _, _ in splitter(surface, lower=True)]
            n = len(sub)
            return bool(n) and any(words[i:i + n] == sub for i in range(len(words) - n + 1))

        def _item_ok(item: Any) -> bool:
            if isinstance(item, dict):
                return item["start"] in starts and item["end"] in ends
            return _sub_ok(str(item))

        def _enclosing(item: Any) -> str:
            if isinstance(item, dict):
                s0, e0, surf = item["start"], item["end"], item["text"]
            else:
                surf = str(item)
                s0 = text.find(surf)
                e0 = s0 + len(surf) if s0 >= 0 else -1
            if s0 < 0:
                return f"{surf!r} (absent)"
            enc = [text[ws:we] for _, ws, we in w_spans if ws < e0 and we > s0]
            return f"{surf!r} in {' '.join(enc)!r}"

        for surfaces in (out.get("entities") or {}).values():
            for surf in surfaces:
                c["ent_tot"] += 1
                mt = mtypes.get(surf, "UNK")
                mtype_tot[mt] += 1
                if _sub_ok(surf):
                    c["ent_ok"] += 1
                    mtype_ok[mt] += 1
                elif len(ent_examples) < 3:
                    ent_examples.append(_enclosing(surf))

        for rel in out.get("relations") or []:
            body = next(iter(rel.values()))
            c["rel_tot"] += 1
            if _sub_ok(body["head"]) and _sub_ok(body["tail"]):
                c["rel_ok"] += 1

        for ev in out.get("events") or []:
            c["evt_tot"] += 1
            trig_aligned = False
            for trig in ev.get("triggers") or []:
                c["trig_tot"] += 1
                if _item_ok(trig):
                    c["trig_ok"] += 1
                    trig_aligned = True
                elif len(trig_examples) < 3:
                    trig_examples.append(_enclosing(trig))
            if trig_aligned:
                c["evt_anchor_ok"] += 1
            for arg in ev.get("arguments") or []:
                ent = arg["entity"]
                c["arg_tot"] += 1
                if _item_ok(ent):
                    c["arg_ok"] += 1
                    if trig_aligned:
                        c["arg_live"] += 1

        for cl in rec.get("coref_clusters") or []:
            for m in cl:
                c["coref_tot"] += 1
                if m["start"] in starts and m["end"] in ends:
                    c["coref_ok"] += 1

    def _fmt(ok_k: str, tot_k: str) -> str:
        tot = c[tot_k]
        ok = c[ok_k]
        pct = (100.0 * ok / tot) if tot else 100.0
        return f"{ok}/{tot} ({pct:.1f}%)"

    mt_parts = " ".join(
        f"{mt}={mtype_ok[mt]}/{mtype_tot[mt]}" for mt in sorted(mtype_tot)
    )
    lines = [
        f"[align] word_splitter={type(splitter).__name__}: "
        f"entities={_fmt('ent_ok', 'ent_tot')}" + (f" [{mt_parts}]" if mt_parts else "")
        + f" | relations={_fmt('rel_ok', 'rel_tot')}"
        f" | triggers={_fmt('trig_ok', 'trig_tot')}"
        f" | events_anchored={_fmt('evt_anchor_ok', 'evt_tot')}"
        f" | args_span={_fmt('arg_ok', 'arg_tot')} args_anchored={_fmt('arg_live', 'arg_tot')}"
        f" | coref={_fmt('coref_ok', 'coref_tot')}"
    ]
    if trig_examples:
        lines.append("  unaligned_triggers: " + "; ".join(trig_examples))
    if ent_examples:
        lines.append("  unaligned_entities: " + "; ".join(ent_examples))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", required=True, type=Path,
                        help="Root directory of the ACE 2005 corpus (typically "
                             "ace_2005_td_v7/data/English).")
    parser.add_argument("--offset-mode", choices=("diagnose", "audit", "correct"),
                        help="Scan all adjudicated documents: diagnose original offsets, audit "
                             "repairs in memory, or write verified corrected document splits.")
    parser.add_argument("--report", type=Path,
                        help="New text-free offset report (.json); otherwise print JSON.")
    parser.add_argument("--quarantine-invalid", action="store_true",
                        help="Audit or correct only: exclude entire annotation-invalid documents. "
                             "At the multilingual root, append _eng/_ara/_zho to the output base.")
    parser.add_argument("--out", type=Path,
                        help="Output JSONL base path. Stratified mode writes "
                             "<base>.train.jsonl / .test.jsonl / .val.jsonl; "
                             "with --no-stratify, --out is the single output file.")
    parser.add_argument("--max-records", type=int, default=-1,
                        help="Maximum documents to emit (-1 = all).")
    parser.add_argument("--entity-subtypes", action="store_true",
                        help="Emit 45 entity TYPE.SUBTYPE labels instead of the "
                             "canonical 7 top-level types (PER/ORG/GPE/LOC/FAC/VEH/WEA).")
    parser.add_argument("--relation-subtypes", action="store_true",
                        help="Emit 18 relation TYPE.SUBTYPE labels instead of the "
                             "canonical 6 top-level types.")
    parser.add_argument("--no-event-subtypes", action="store_true",
                        help="Drop SUBTYPE on events (8 coarse types instead of 33).")
    parser.add_argument("--all-subtypes", action="store_true",
                        help="Emit TYPE.SUBTYPE on entities, relations, and events.")
    parser.add_argument("--no-subtypes", action="store_true",
                        help="Drop SUBTYPE everywhere (entities, relations, and events).")
    parser.add_argument("--offsets", action="store_true",
                        help="Write event triggers and arguments as "
                             "{text, start, end} spans into the normalized input.")
    parser.add_argument("--merge-event-mentions", action="store_true",
                        help="Merge coreferent <event_mention> children of one "
                             "<event> into a single multi-trigger event record.")
    parser.add_argument("--extent-offsets", action="store_true",
                        help="Use each mention's full extent span instead of the "
                             "default syntactic head span.")
    parser.add_argument("--no-stratify", action="store_true",
                        help="Disable stratified split; write a single file at --out.")
    parser.add_argument("--split-ratios", type=parse_ratios, default=(0.8, 0.1, 0.1),
                        help="Comma-separated train,test,val ratios "
                             "(default: 0.8,0.1,0.1).")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="Seed for the deterministic stratified placement.")
    parser.add_argument("--filter-config", type=Path, default=None,
                        help="YAML mention-type filter (see "
                             "tools/data/config/mention_filter*.yaml). Default: keep all.")
    args = parser.parse_args()

    if args.quarantine_invalid and args.offset_mode not in ("audit", "correct"):
        parser.error("--quarantine-invalid requires --offset-mode audit or correct")
    if args.quarantine_invalid and args.out and args.out.suffix != ".jsonl":
        parser.error("Quarantine output must use a .jsonl base")
    if args.offset_mode in ("diagnose", "audit"):
        if args.out:
            parser.error("Use --report instead of --out for read-only offset scans.")
    elif not args.out:
        parser.error("--out is required for conversion")
    if args.report and (not args.offset_mode or args.report.suffix != ".json" or args.report == args.out):
        parser.error("--report requires --offset-mode and a separate .json file")
    if args.report and args.report.exists():
        parser.error("--report must name a new file")
    if args.offset_mode:
        if args.max_records != -1:
            parser.error("Offset modes require a complete scan; omit --max-records")
        args.offsets = args.merge_event_mentions = True
    if not args.input.is_dir():
        raise SystemExit("input directory not found")
    if args.all_subtypes and args.no_subtypes:
        raise SystemExit("cannot combine --all-subtypes and --no-subtypes")

    entity_subtypes = (args.entity_subtypes or args.all_subtypes) and not args.no_subtypes
    relation_subtypes = (args.relation_subtypes or args.all_subtypes) and not args.no_subtypes
    event_subtypes = (not args.no_event_subtypes or args.all_subtypes) and not args.no_subtypes
    use_head = not args.extent_offsets
    mention_filter = load_mention_filter(args.filter_config, "ace2005")
    stats: Counter = Counter()

    parse = partial(parse_apf, mention_filter=mention_filter, stats=stats, use_head=use_head,
                    entity_subtypes=entity_subtypes, relation_subtypes=relation_subtypes,
                    event_subtypes=event_subtypes, offsets=args.offsets,
                    merge_event_mentions=args.merge_event_mentions)
    paths = iter_apf_files(args.input)
    if args.offset_mode:
        quarantine = None
        if args.quarantine_invalid:
            quarantine = Quarantine(args.input, dict(entity=entity_subtypes, relation=relation_subtypes,
                                                     event=event_subtypes))
        report, records = scan_offsets(paths, parse, args.offset_mode, quarantine=quarantine)
        if quarantine:
            partitions = {code: _partition(rows, args) for code, rows in quarantine.rows.items()}
            quarantine.verify(report, partitions)
        result = json.dumps(report, indent=2, ensure_ascii=False)
        if args.report:
            with args.report.open("x", encoding="utf-8") as stream:
                stream.write(result + "\n")
            print(f"{report['status']}: documents={report['documents']} "
                  f"failed={report['failed_documents']} corrected={report['corrected']} "
                  f"unresolved={report['unresolved']} "
                  f"apf_minus_one={report['apf_minus_one']} apf_plus_one={report['apf_plus_one']} "
                  f"cluster_end={report['cluster_end']} local_plus_one={report['local_plus_one']}")
            if report["boundaries"]["annotations"]:
                print("Boundaries:", json.dumps(report["boundaries"], ensure_ascii=False))
            if quarantine:
                print("Quarantine:", json.dumps(report["quarantine"], ensure_ascii=False))
        else:
            print(result)
        if report["status"] not in ("PASS", "QUARANTINED"):
            return 1
        if args.offset_mode != "correct":
            return 0
        if quarantine:
            for code, splits in partitions.items():
                base = args.out.with_name(f"{args.out.stem}_{code}.jsonl") if quarantine.folders else args.out
                _write_splits(splits, base)
            return 0
        return _write_records(records, args)

    records = []
    skipped = 0
    for apf_path in paths:
        if 0 <= args.max_records <= len(records):
            break
        rec = parse(apf_path)
        if rec is None:
            skipped += 1
            continue
        records.append(rec)

    print(f"Parsed: {_stats(records)} skipped_no_content={skipped}")
    print(
        f"Coref mentions: placed={stats['coref_mentions_placed']} "
        f"unplaced={stats['coref_mentions_unplaced']}"
    )
    if args.offsets:
        print(
            f"[offsets] placed={stats['offsets_placed']} "
            f"corrected={stats['offsets_corrected']} "
            f"kept_as_string={stats['offsets_kept_as_string']}"
        )
    if mention_filter.active:
        print(
            f"Mention filter ({mention_filter.describe()}): "
            f"dropped_mentions={stats['filtered_mentions']} "
            f"dropped_relations={stats['filtered_relations']} "
            f"dropped_event_args={stats['filtered_event_args']}"
        )
    if records:
        print(alignment_summary(records))
    return _write_records(records, args)


def _partition(records, args):
    if args.no_stratify:
        return {"all": records}
    train, test, val = stratified_split(
        records, ratios=args.split_ratios, seed=args.split_seed,
    )
    return dict(train=train, test=test, val=val)


def _write_splits(splits, base):
    paths = {"all": base} if "all" in splits else derive_split_paths(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    for split_name, slice_records in splits.items():
        with paths[split_name].open("w", encoding="utf-8") as f:
            for rec in slice_records:
                f.write(dumps_record(rec) + "\n")
    return paths


def _write_records(records, args):
    splits = _partition(records, args)
    paths = _write_splits(splits, args.out)
    if args.offset_mode:
        return 0
    if args.no_stratify:
        print(f"Wrote {len(records)} records -> {args.out}")
        return 0
    train, test, val = splits["train"], splits["test"], splits["val"]
    print(
        f"Stratified split (ratios={args.split_ratios}): "
        f"train={len(train)} test={len(test)} val={len(val)}\n"
        f"  {coverage_summary(records, train, test, val)}\n"
        f"  -> {paths['train']}, {paths['test']}, {paths['val']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
