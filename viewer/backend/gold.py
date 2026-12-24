"""Gold vs prediction for one ``tools/infer.py --output`` row, in the viewer's result shape.

Gold stores bare surfaces; the viewer draws offsets. Surfaces are placed exactly as training
places them (``processor._find_sublist`` over the lowercased word split: every occurrence), and
every span carries ``match`` under the scorer's STRICT keys (``eval_metrics``), so a gold rim
agrees with the strict F1 the file scores.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Tuple

import diffs
from gliner2.inference.argument_coref import attach_argument_clusters
from gliner2.inference.argument_links import link_arguments, load_role_types
from gliner2.processing.word_splitter import WhitespaceTokenSplitter, resolve_word_splitter
from gliner2.training import eval_metrics as M


def _gold_splitter():
    """Place gold with the same unspaced-script cuts newer checkpoints train with.

    ``segmented:*`` keeps Latin tokens identical to whitespace and dictionary-cuts
    Thai, Lao, Khmer, and Myanmar. If those segmenters are missing, fall back.
    """
    try:
        return resolve_word_splitter("segmented:*")
    except Exception:  # noqa: BLE001 - a missing segment extra must not break English gold
        return WhitespaceTokenSplitter()


_split = _gold_splitter()
_ROLE_TYPES = load_role_types(str(Path(__file__).resolve().parents[2] / "tools/train/config/labels/role_types.json"))


def _office():
    """The office ACE adapter, matching tools/infer.py and tools/train/score_predictions.py."""
    data_dir = str(Path(__file__).resolve().parents[2] / "tools" / "data")
    if data_dir not in sys.path:
        sys.path.insert(0, data_dir)
    from adapt_ace2005_office import adapt_record, is_office_record
    return adapt_record, is_office_record


def _adapt_gold(row: Dict[str, Any], gold: Any, clusters_key: str = "gold_coref") -> Tuple[Dict[str, Any], Any]:
    """Return ``(gold_dict, clusters)``, adapting office ACE side lists when still present."""
    gold_dict = gold if isinstance(gold, dict) else {}
    record = {"input": row.get("input") or "", "output": gold_dict}
    if row.get("clusters"):
        record["clusters"] = row["clusters"]
    adapt_record, is_office_record = _office()
    if not is_office_record(record):
        return gold_dict, row.get(clusters_key)
    adapted = adapt_record(record)
    return adapted["output"], adapted.get("coref_clusters") or row.get(clusters_key)


def read_rows(path: str) -> List[Dict[str, Any]]:
    """The rows of an infer.py output file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=4)
def _cached_rows(path: str, mtime: float) -> List[Dict[str, Any]]:
    return read_rows(path)


def rows_of(path: str) -> List[Dict[str, Any]]:
    """The file's rows, re-read when it changes on disk."""
    return _cached_rows(path, os.path.getmtime(path))


def summary(path: str) -> Dict[str, Any]:
    """Per record: has gold, strict F1 per head -- what the pager shows and sorts by."""
    rows = rows_of(path)
    records = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise ValueError(f"row {i} is not a JSON object")
        text = r.get("input") or ""
        g, g_coref = _adapt_gold(r, r.get(gold_key(r)))
        pred = r.get("output") if isinstance(r.get("output"), dict) else {}
        records.append({
            "i": i,
            "chars": len(text),
            "has_gold": bool(g or g_coref),
            "f1": _f1(g, pred, g_coref),
        })
    return {"path": path, "count": len(rows), "gold_key": gold_key(rows[0]) if rows else None,
            "data_file": bool(rows) and is_data_row(rows[0]), "records": records}


def record(path: str, i: int) -> Dict[str, Any]:
    """Record ``i`` of the file as ``record_view``; the cached row is never mutated."""
    if i < 0:
        raise IndexError(i)
    return dict(record_view(copy.deepcopy(rows_of(path)[i])), i=i)


_verdicts: Dict[Tuple[str, float, int], Dict[str, Any] | None] = {}


def _has_extraction_spans(output: Any) -> bool:
    """True when non-coref extraction outputs carry span offsets (coref_clusters always carries spans)."""
    if isinstance(output, dict):
        output = {k: v for k, v in output.items() if k != "coref_clusters"}
    return '"start"' in json.dumps(output)


def _infer_output(path: str, mtime: float, size: int) -> Dict[str, Any] | None:
    """The picker entry when the file's first line is an infer.py row (input, output and gold), else None.
    Cached by (path, mtime, size): only new or changed files are read."""
    key = (path, mtime, size)
    if key not in _verdicts:
        try:
            with open(path, encoding="utf-8") as f:
                first = json.loads(f.readline() or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            first = {}
        _verdicts[key] = ({"path": path, "mtime": mtime, "size": size, "gold_mapped": "gold_mapped" in first,
                           "spans": _has_extraction_spans(first.get("output"))}
                          if isinstance(first, dict) and {"input", "output", "gold"} <= first.keys() else None)
    return _verdicts[key]


def list_files(root: str) -> List[Dict[str, Any]]:
    """Every infer.py output file under ``root``, newest first."""
    out = []
    for p in Path(root).rglob("*.jsonl"):
        st = p.stat()
        entry = _infer_output(str(p), st.st_mtime, st.st_size)
        if entry:
            out.append(dict(entry, name=str(p.relative_to(root))))
    return sorted(out, key=lambda e: -e["mtime"])


def gold_key(row: Dict[str, Any]) -> str:
    """``gold_mapped`` (gold in the model's spellings) when present, as the scorer reads it."""
    return "gold_mapped" if "gold_mapped" in row else "gold"


def is_data_row(row: Dict[str, Any]) -> bool:
    """A train/val/test JSONL row, not an infer.py row: no gold key, its ``output`` IS the gold."""
    return "gold" not in row and "gold_mapped" not in row


def locate(text: str, surface: str) -> List[Tuple[int, int]]:
    """Character spans of every token-run match of ``surface``, as training finds them."""
    words = list(_split(text, lower=True))
    sub = [t for t, _, _ in _split(surface, lower=True)]
    n = len(sub)
    if not n:
        return []
    return [(words[i][1], words[i + n - 1][2]) for i in range(len(words) - n + 1)
            if [t for t, _, _ in words[i:i + n]] == sub]


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _has_span(m: Any) -> bool:
    return isinstance(m, dict) and _is_int(m.get("start")) and _is_int(m.get("end"))


def _surface(x: Any) -> str:
    val = x.get("text") if isinstance(x, dict) else x
    return val.strip() if isinstance(val, str) else ""


def _spans(text: str, surface: str, missed: List[str]) -> List[Dict[str, Any]]:
    if not surface:
        return []
    found = locate(text, surface)
    if not found:
        missed.append(surface)
    return [{"text": text[s:e], "start": s, "end": e} for s, e in found]


def gold_entities(text: str, gold: Dict[str, Any], missed: List[str]) -> Dict[str, list]:
    ents = gold.get("entities")
    if not isinstance(ents, dict):
        return {}
    return {label: [sp for s in (surfaces or []) for sp in _placed(text, s, missed)]
            for label, surfaces in ents.items()}


def _placed(text: str, item: Any, missed: List[str]) -> List[Dict[str, Any]]:
    if _has_span(item) and "text" in item:
        return [{"text": str(item["text"]), "start": item["start"], "end": item["end"]}]
    s = _surface(item)
    return _spans(text, s, missed) if s else []


def gold_events(text: str, gold: Dict[str, Any], missed: List[str]) -> Dict[str, list]:
    out: Dict[str, list] = {}
    for ev in gold.get("events") or []:
        if not isinstance(ev, dict) or not isinstance(ev.get("event_type"), str):
            continue
        etype = ev["event_type"].strip()
        if not etype:
            continue
        triggers = [sp for t in ev.get("triggers") or [] for sp in _placed(text, t, missed)]
        args = [{"role": a["role"], "entity": sp}
                for a in ev.get("arguments") or []
                if isinstance(a, dict) and isinstance(a.get("role"), str)
                for sp in _placed(text, a.get("entity"), missed)]
        out.setdefault(etype, []).append(
            {"triggers": triggers, "arguments": args,
             "trigger_key": sorted(_surface(t) for t in ev.get("triggers") or [] if _surface(t))})
    return out


def gold_relations(text: str, gold: Dict[str, Any], missed: List[str]) -> Dict[str, list]:
    out: Dict[str, list] = {}
    rels = gold.get("relations") or []
    if not isinstance(rels, list):
        return out
    for rel in rels:
        if not isinstance(rel, dict):
            continue
        for name, f in rel.items():
            if not isinstance(f, dict):
                continue
            for h in _placed(text, f.get("head"), missed):
                for t in _placed(text, f.get("tail"), missed):
                    out.setdefault(name, []).append({"head": h, "tail": t})
    return out


def gold_structures(text: str, gold: Dict[str, Any], missed: List[str]) -> Dict[str, list]:
    """Place gold ``json_structures`` fields in text; keep unlocated values spanless so the table still shows them."""
    out: Dict[str, list] = {}
    for inst in gold.get("json_structures") or []:
        if not isinstance(inst, dict):
            continue
        for name, body in inst.items():
            if not isinstance(name, str) or not isinstance(body, dict):
                continue
            fields: Dict[str, List[Dict[str, Any]]] = {}
            for field, value in body.items():
                if not isinstance(field, str):
                    continue
                items = value if isinstance(value, list) else [value]
                spans: List[Dict[str, Any]] = []
                for item in items:
                    s = _surface(item)
                    if not s:
                        continue
                    placed = _placed(text, item, missed)
                    spans.extend(placed if placed else [{"text": s}])
                if spans:
                    fields[field] = spans
            if fields:
                out.setdefault(name, []).append(fields)
    return out


def _pred_struct_item(v: Any) -> Dict[str, Any] | None:
    if isinstance(v, dict):
        s = _surface(v)
        if not s:
            return None
        item: Dict[str, Any] = {"text": s}
        if _has_span(v):
            item["start"] = v["start"]
            item["end"] = v["end"]
        conf = v.get("confidence")
        if isinstance(conf, (int, float)) and not isinstance(conf, bool):
            item["confidence"] = conf
        return item
    if isinstance(v, str) and v.strip():
        return {"text": v.strip()}
    return None


def pred_structures(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, list]:
    """Normalize top-level predicted structures to ``{name: [{field: [item, ...]}]}``."""
    cls_tasks = {
        c["task"] for c in (gold.get("classifications") or [])
        if isinstance(c, dict) and isinstance(c.get("task"), str)
    }
    out: Dict[str, list] = {}
    for name, instances in pred.items():
        if not isinstance(name, str) or name in M._NON_STRUCTURE_KEYS or name in cls_tasks:
            continue
        if isinstance(instances, dict):
            if set(instances) <= {"label", "confidence"}:
                continue
            instances = [instances]
        if not isinstance(instances, list):
            continue
        norm_insts = []
        for body in instances:
            if not isinstance(body, dict) or set(body) <= {"label", "confidence"}:
                continue
            fields: Dict[str, List[Dict[str, Any]]] = {}
            for field, value in body.items():
                if not isinstance(field, str):
                    continue
                if field == "confidence" and isinstance(value, (int, float)) and not isinstance(value, bool):
                    continue
                vals = value if isinstance(value, list) else [value]
                items = [it for v in vals if (it := _pred_struct_item(v)) is not None]
                if items:
                    fields[field] = items
            if fields:
                norm_insts.append(fields)
        if norm_insts:
            out[name] = norm_insts
    return out


def _mark_structures(block: Dict[str, list], other: set) -> None:
    if not isinstance(block, dict):
        return
    for name, instances in block.items():
        for inst in instances or []:
            if not isinstance(inst, dict):
                continue
            for field, items in inst.items():
                for it in items or []:
                    if isinstance(it, dict):
                        it["match"] = (name, field, _surface(it)) in other


def _mark_entities(block: Dict[str, list], other: set) -> None:
    if not isinstance(block, dict):
        return
    for label, spans in block.items():
        for sp in spans or []:
            if isinstance(sp, dict):
                sp["match"] = (label, _surface(sp)) in other


def _mark_events(block: Dict[str, list], triggers: set, args: set) -> None:
    if not isinstance(block, dict):
        return
    for etype, mentions in block.items():
        for m in mentions or []:
            if not isinstance(m, dict):
                continue
            key = tuple(m.pop("trigger_key", None) or sorted(_surface(t) for t in m.get("triggers") or [] if _surface(t)))
            for t in m.get("triggers") or []:
                if isinstance(t, dict):
                    t["match"] = (etype, _surface(t)) in triggers
            for a in m.get("arguments") or []:
                if isinstance(a, dict) and isinstance(a.get("role"), str) and isinstance(a.get("entity"), dict):
                    a["entity"]["match"] = (etype, a["role"].strip(), _surface(a["entity"]), key) in args


def _mark_relations(block: Dict[str, list], other: set) -> None:
    if not isinstance(block, dict):
        return
    for name, items in block.items():
        for r in items or []:
            if isinstance(r, dict):
                h, t = r.get("head"), r.get("tail")
            elif isinstance(r, (list, tuple)) and len(r) >= 2:
                h, t = r[0], r[1]
            else:
                continue
            if isinstance(h, dict):
                hit = (name, _surface(h), _surface(t)) in other
                h["match"] = hit
                if isinstance(t, dict):
                    t["match"] = hit


def coref_view(clusters: Any) -> List[List[Dict[str, Any]]]:
    """Multi-mention clusters only (a singleton is the absence of a link, and would paint every
    candidate), each mention a fresh dict so ``match`` can be set on it."""
    out = []
    for c in clusters or []:
        if not isinstance(c, list):
            continue
        mentions = [{"text": str(m.get("text", "")), "start": m["start"], "end": m["end"]}
                    for m in c if _has_span(m)]
        if len(mentions) > 1:
            out.append(mentions)
    return out


def _mark_coref(block: List[List[Dict[str, Any]]], other: List[List[Dict[str, Any]]]) -> None:
    """A mention matches when MORE THAN HALF of its cluster-mates (those the other side mentions at all)
    share its cluster there. One intruder in a big cluster marks only the intruder; a merge of two
    entities marks the smaller side."""
    side = {(m["start"], m["end"]): ci for ci, c in enumerate(other) for m in c}
    for c in block:
        for m in c:
            mine = side.get((m["start"], m["end"]))
            mates = [side[k] for o in c if o is not m and (k := (o["start"], o["end"])) in side]
            m["match"] = mine is not None and sum(x == mine for x in mates) * 2 > len(mates)


def coref_pairs(clusters: Any) -> set:
    """Unordered mention-span pairs inside multi-mention clusters."""
    pairs = set()
    for c in clusters or []:
        if not isinstance(c, list):
            continue
        spans = [(m["start"], m["end"]) for m in c if _has_span(m)]
        for i, a in enumerate(spans):
            for b in spans[i + 1:]:
                pairs.add(tuple(sorted((a, b))))
    return pairs


def _classifications(gold: Dict[str, Any], pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    hits = M._pred_classification_pairs(pred, gold)
    rows = []
    for c in gold.get("classifications") or []:
        if not isinstance(c, dict) or not isinstance(c.get("task"), str):
            continue
        p = pred.get(c["task"])
        p = p.get("label") if isinstance(p, dict) else p
        gl = c.get("true_label")
        gl = gl if isinstance(gl, list) else [gl]
        gold_set = {g.strip() for g in gl if isinstance(g, str) and g.strip()}
        pred_set = {lbl for t, lbl in hits if t == c["task"]}
        rows.append({"task": c["task"], "gold": gl, "pred": p,
                     "match": bool(gold_set) and pred_set == gold_set})
    return rows


def record_view(row: Dict[str, Any]) -> Dict[str, Any]:
    """One row as {text, pred, gold, classifications, unlocated, f1, diffs}: both sides in the
    prediction shape, every span flagged ``match`` under the strict keys, every unmatched span
    given its ``why`` (diffs.py), every argument linked to its entity by span (argument_links.py)."""
    if is_data_row(row):
        return data_view(row)
    text = row.get("input") or ""
    pred = row.get("output") if isinstance(row.get("output"), dict) else {}
    gold, gold_coref = _adapt_gold(row, row.get(gold_key(row)))
    missed: List[str] = []
    g = {"entities": gold_entities(text, gold, missed),
         "event_extraction": gold_events(text, gold, missed),
         "relation_extraction": gold_relations(text, gold, missed),
         "structures": gold_structures(text, gold, missed)}
    p_structs = pred_structures(pred, gold)
    _mark_entities(pred.get("entities") or {}, M._gold_entity_set(gold))
    _mark_entities(g["entities"], M._pred_entity_set(pred))
    _mark_events(pred.get("event_extraction") or {}, M._gold_event_trigger_set(gold), M._gold_event_argument_set(gold))
    _mark_events(g["event_extraction"], M._pred_event_trigger_set(pred), M._pred_event_argument_set(pred))
    _mark_relations(pred.get("relation_extraction") or {}, M._gold_relation_set(gold))
    _mark_relations(g["relation_extraction"], M._pred_relation_set(pred))
    _mark_structures(p_structs, M._gold_structure_set(gold))
    _mark_structures(g["structures"], M._pred_structure_set(pred))
    # Score coref and structures BEFORE writing the view onto pred: a missing key must stay missing.
    # An empty list is a decode that found no multi-mention cluster and is scored.
    decoded = "coref_clusters" in pred
    f1 = _f1(gold, pred, gold_coref)
    if p_structs or g["structures"]:
        pred["structures"] = p_structs
    if decoded or gold_coref:
        g["coref_clusters"] = coref_view(gold_coref)
        if decoded:
            pred["coref_clusters"] = coref_view(pred.get("coref_clusters"))
            _mark_coref(pred["coref_clusters"], g["coref_clusters"])
            _mark_coref(g["coref_clusters"], pred["coref_clusters"])
    view = {"text": text, "pred": pred, "gold": g, "has_gold": bool(gold) or bool(g.get("coref_clusters")),
            "entity_coref_decoded": decoded,
            "classifications": _classifications(gold, pred),
            "unlocated": sorted(set(missed)), "f1": f1}
    view["diffs"] = diffs.annotate(view) if gold else []
    link_arguments(pred, _ROLE_TYPES)
    link_arguments(g, _ROLE_TYPES)
    attach_argument_clusters(pred, copy_mode="none")
    attach_argument_clusters(g, copy_mode="none")
    return view


def data_view(row: Dict[str, Any]) -> Dict[str, Any]:
    """A train/val/test row's stored annotations, placed as training places them and drawn as the
    record's own layer: no prediction, so no gold rim, F1 or differences."""
    text, missed = row.get("input") or "", []
    ann, clusters = _adapt_gold(row, row.get("output"), clusters_key="coref_clusters")
    shown = {"entities": gold_entities(text, ann, missed),
             "event_extraction": gold_events(text, ann, missed),
             "relation_extraction": gold_relations(text, ann, missed),
             "structures": gold_structures(text, ann, missed),
             "coref_clusters": coref_view(clusters)}
    for mentions in shown["event_extraction"].values():
        for m in mentions:
            m.pop("trigger_key", None)
    link_arguments(shown, _ROLE_TYPES)
    attach_argument_clusters(shown)
    return {"text": text, "pred": shown, "gold": {}, "has_gold": False, "data_row": True,
            "classifications": _classifications(ann, {}), "unlocated": sorted(set(missed)), "f1": {}, "diffs": []}


def _trigger_texts(triggers: Any) -> List[str]:
    out = []
    for trigger in triggers or []:
        if isinstance(trigger, dict):
            trigger = trigger.get("text")
        if isinstance(trigger, str) and trigger.strip():
            out.append(trigger.strip())
    return out


def _multi_trigger(gold: Dict[str, Any], pred: Dict[str, Any]) -> bool:
    """True when any gold or predicted event lists more than one trigger mention."""
    for ev in gold.get("events") or []:
        if isinstance(ev, dict) and len(_trigger_texts(ev.get("triggers"))) > 1:
            return True
    block = pred.get("event_extraction") or {}
    if isinstance(block, dict):
        for mentions in block.values():
            if not isinstance(mentions, list):
                continue
            for ev in mentions:
                if isinstance(ev, dict) and len(_trigger_texts(ev.get("triggers"))) > 1:
                    return True
    return False


def _cluster_f1(gold: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, float]:
    """Cluster F1 for one record, from the scorer's own cluster tally.

    Strict event-argument F1 keys the whole trigger set. Cluster F1 matches a
    predicted event to a gold event on one shared trigger, then scores arguments
    inside that pair. Added only when some event has more than one trigger.
    """
    ecl, ecla = M._counters(), M._counters()
    g_cl, p_cl = M._gold_event_clusters(gold), M._pred_event_clusters(pred)
    if not g_cl and not p_cl:
        return {}
    M._tally_event_clusters(g_cl, p_cl, ecl, ecla)
    out = {}
    for name, counters in (("event_cluster", ecl), ("event_cluster_argument", ecla)):
        tp, fp, fn = (sum(c.values()) for c in counters)
        if tp or fp or fn:
            out[name] = round(M._pr_f1(tp, fp, fn)[2], 4)
    return out


def _f1(gold: Dict[str, Any], pred: Dict[str, Any], gold_coref: Any = None) -> Dict[str, float]:
    """Strict micro F1 of this one record per head, from the scorer's own sets.

    ``coref`` is mention-pair F1, and only when ``pred`` actually contains
    ``coref_clusters`` (including an empty list). A missing key was not decoded.
    ``event_cluster`` and ``event_cluster_argument`` are cluster F1, added when
    any event has more than one trigger.
    """
    pairs = {"entity": (M._gold_entity_set(gold), M._pred_entity_set(pred)),
             "event_trigger": (M._gold_event_trigger_set(gold), M._pred_event_trigger_set(pred)),
             "event_argument": (M._gold_event_argument_set(gold), M._pred_event_argument_set(pred)),
             "relation": (M._gold_relation_set(gold), M._pred_relation_set(pred)),
             "structure": (M._gold_structure_set(gold), M._pred_structure_set(pred)),
             "classification": (M._gold_classification_pairs(gold), M._pred_classification_pairs(pred, gold))} if gold else {}
    if "coref_clusters" in pred and (gold_coref or pred.get("coref_clusters")):
        pairs["coref"] = (coref_pairs(gold_coref), coref_pairs(pred.get("coref_clusters")))
    out = {}
    for head, (g, p) in pairs.items():
        if g or p:
            tp = len(g & p)
            out[head] = round(2 * tp / (len(g) + len(p)), 4)
    if gold and _multi_trigger(gold, pred):
        out.update(_cluster_f1(gold, pred))
    return out
