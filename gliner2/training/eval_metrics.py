"""Evaluation metrics for the GLiNER2 trainer.

Provides a ready-to-use ``compute_metrics`` callable for
:class:`gliner2.training.trainer.GLiNER2Trainer` that scores entities,
relations, and classifications.

The trainer calls ``compute_metrics(model, eval_dataset)`` once per evaluation
pass and merges the returned dict into its own metrics. This module
reconstructs a per-example schema from each gold record, runs
``model.batch_extract`` to get predictions, then tallies per-label TP/FP/FN
and reports, for both a ``strict`` and a ``relaxed`` regime:

* ``eval_<category>_<regime>_micro_{precision,recall,f1}``
* ``eval_<category>_<regime>_macro_{precision,recall,f1}``
* ``eval_<category>_<regime>_support`` — total gold count
* ``eval_<category>_<regime>_classification_report`` — multi-line text table

where ``<category>`` is one of ``entity``, ``relation``, ``classification``,
``structure``, ``event_type``, ``event_trigger``, ``event_argument``, ``event`` and
``<regime>`` is ``strict`` or ``relaxed``. Categories absent from the eval set
are silently omitted.

Match semantics — **strict** is exact, **relaxed** keeps the discrete
type/label parts exact but lets surfaces partially overlap (one-to-one matched,
so relaxed never scores below strict):

* **Entities** — strict ``(label, surface)``; relaxed = label exact + surface
  overlap. (case-sensitive/exact for strict; normalized + overlap for relaxed.)
* **Relations** — strict ``(name, head, tail)``; relaxed = name exact + head and
  tail surfaces overlap.
* **Classifications** — strict ``(task, label)``; relaxed = task exact + label
  overlap. Multi-label predictions are unrolled and scored individually.
* **Structures** (``json_structures``) — strict ``(name, field, value)`` per filled
  field; relaxed = ``(name, field)`` exact + value overlap. Field-level because
  instances carry no identity, so aligning predicted to gold instances would need a
  heuristic that itself decides the score.
* **Event types** — ``(event_type,)`` presence. There is no surface to relax,
  so strict == relaxed.
* **Event triggers** — strict ``(event_type, trigger)``; relaxed = event_type
  exact + trigger surface overlap (consistent with entity/relation relaxed).
* **Event arguments** — strict ``(event_type, role, entity, trigger_key)``, where
  ``trigger_key`` is the mention's ``triggers`` sorted into a tuple; relaxed =
  ``(event_type, role)`` exact + entity overlap, dropping the trigger link.
  The separate ``eval_event_argument_offset_micro_f1`` diagnostic uses exact
  character offsets for both entity and triggers. It excludes documents with
  incomplete gold offsets and never enters the aggregates or head selection.
  ``eval_event_argument_coref_micro_f1`` uses the same documents and counts,
  but accepts another mention of the same gold entity, one-to-one. Event type,
  role and every trigger offset must still match. No cluster means exact only.
* **Arg-C** (``eval_argc_external_*``) — OneIE's argument criterion, for comparing
  this line to the event-extraction literature and NOTHING ELSE:
  ``(event_type, role, entity)`` lowercased, with **no trigger requirement**, and
  trigger-less events INCLUDED (counted separately as
  ``eval_argc_external_triggerless_{gold,pred}``). It is deliberately NOT a head
  and never enters the ``event_*`` aggregates or the ``overall_*`` selection
  metrics: dropping the trigger credits an argument bound to the WRONG INSTANCE
  of the right type, so it reads far higher than ``event_argument`` strict BY
  CONSTRUCTION on identical predictions. Quote it only inside its bracket —
  ``event_argument_strict <= argc_external <= event_argument_relaxed`` — and
  never as "our event-argument F1". See EVENT_ARGUMENT_DIAGNOSIS 4c-i.
* **Event (overall)** — one combined score over event types + triggers +
  arguments: their TP/FP/FN are summed (micro is the aggregate). Per-label rows
  are namespaced ``type:``/``trigger:``/``arg:`` so the report stays honest; the
  event type is counted in all three buckets at their respective granularities.

"Overlap" means substring containment or a shared non-stopword token after
lowercasing/whitespace-normalization.

Example::

    from gliner2.training import GLiNER2Trainer, TrainingConfig, make_compute_metrics

    trainer = GLiNER2Trainer(
        model, TrainingConfig(...),
        compute_metrics=make_compute_metrics(batch_size=16, threshold=0.5),
    )
"""

from __future__ import annotations

import copy
import math
from collections import Counter
from math import log2
from typing import Any, Callable, Dict, Iterable, List, Set, Tuple

_DEFAULT_STOPWORDS: frozenset = frozenset({
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and",
    "or", "by", "with", "from", "as", "is", "are", "was", "were",
})

# An extraction result puts each structure under its OWN name at the top level, alongside
# the fixed task keys. Anything not in this set is treated as a structure.
_NON_STRUCTURE_KEYS: frozenset = frozenset({
    "entities", "relations", "events", "classifications",
    "event_extraction", "relation_extraction", "coref_clusters", "derived_entities",
    "entity_descriptions", "event_descriptions", "event_role_descriptions",
    "text", "json_structures", "record_metadata",
})


def make_compute_metrics(
    batch_size: int = 8,
    threshold: float = 0.5,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    selection_schema: Optional[Dict] = None,
) -> Callable[[Any, Any], Dict[str, Any]]:
    """Return a ``compute_metrics`` callable bound to the given inference settings.

    The returned function has the signature ``(model, eval_dataset) -> dict``
    expected by :class:`GLiNER2Trainer`. ``chunk_size``/``chunk_overlap``/
    ``global_decode`` opt into windowed (long-doc) scoring; see ``compute_metrics``.
    ``selection_schema`` replaces per-document gold menus with one fixed menu.
    """
    def _hook(model, eval_dataset) -> Dict[str, Any]:
        return compute_metrics(
            model, eval_dataset,
            batch_size=batch_size, threshold=threshold, stopwords=stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            menus=[selection_schema] * len(eval_dataset) if selection_schema is not None else None,
        )
    return _hook


def _widen_with_absent(schema: Dict, menu: Dict, max_absent: int = 20,
                      index: int = 0) -> Dict:
    """Add every menu label this record does NOT have, as an ABSENT query.

    `_schema_from_gold` builds the menu from the document's own gold, so the model is asked
    "which of these are here?" where every option is there by construction. `event_type` has
    no span to get wrong, so its precision is pinned at 1.0000 and F1 = 2R/(1+R) exactly --
    verified on 12 of 12 readings. This widens the menu to the real taxonomy, which is what a
    deployment offers, so precision becomes a measurement rather than an identity.

    Kept OUT of the default path on purpose: every historical number is a gold-menu number,
    so the menu is part of a metric's identity and the widened figures get their own keys.
    """
    import hashlib
    import random as _random

    def pick(pool, have):
        """A DETERMINISTIC sample of absent labels, capped.

        The full taxonomy is not usable as-is: this project's incumbent carries 858 entity
        labels, and widening every document to all of them explodes the query axis. `max_absent`
        keeps the pass tractable AND keeps the menu a realistic size; the seed is derived from
        the record index so every model sees the SAME menu for the same document, which is what
        makes two checkpoints comparable.
        """
        cand = sorted(set(pool) - set(have))
        if max_absent is None or len(cand) <= max_absent:
            return cand
        seed = int.from_bytes(hashlib.sha256(str(index).encode()).digest()[:8], "little")
        return sorted(_random.Random(seed).sample(cand, max_absent))

    out = dict(schema)
    ents = menu.get("entities")
    if isinstance(ents, list) and isinstance(out.get("entities"), dict):
        chosen = pick(ents, out["entities"])
        out["entities"] = {**{e: "" for e in chosen}, **out["entities"]}
    evs = menu.get("events")
    if isinstance(evs, dict) and isinstance(out.get("events"), dict):
        chosen = pick(list(evs), out["events"])
        out["events"] = {**{t: list(evs[t]) for t in chosen}, **out["events"]}
    rels = menu.get("relations")
    if isinstance(rels, list) and isinstance(out.get("relations"), list):
        have = {n for r in out["relations"] if isinstance(r, dict) for n in r}
        out["relations"] = out["relations"] + [
            {n: {"head": "", "tail": ""}} for n in pick(rels, have)]
    return out


# ---------------------------------------------------------------------------
# MENUS (MENU_SPEC.md): the labels offered to the model for one document.
# ---------------------------------------------------------------------------

MENU_CAP = 64


def parse_menu(mode: str) -> Tuple[str, Optional[str]]:
    """``gold`` | ``widened:K`` | ``corpus_full`` | ``model_schema`` | ``app:<name>`` -> (kind, argument)."""
    kind, _, arg = (mode or "gold").partition(":")
    if (
        kind not in ("gold", "widened", "corpus_full", "model_schema", "app")
        or (kind in ("widened", "app") and not arg)
        or (kind in ("gold", "corpus_full", "model_schema") and arg)
    ):
        raise ValueError(
            f"menu {mode!r}: expected gold | widened:K | corpus_full | model_schema | app:<name>"
        )
    return kind, arg or None


def widen_from_pool(schema: Dict, pool: Dict, max_absent: int, index: int = 0) -> Dict:
    """Add up to ``max_absent`` absent labels per dimension from a CORPUS pool (deterministic per index).

    Unlike ``_widen_with_absent``, a dimension is offered whenever the corpus annotates it, even if this
    document's gold has none of it: an event-free news document is asked about events, so an event fired
    on it is a measured false positive rather than an unasked question.
    """
    import hashlib
    import random as _random
    seed = int.from_bytes(hashlib.sha256(str(index).encode()).digest()[:8], "little")

    def pick(labels, have):
        cand = sorted(set(labels) - set(have))
        return cand if len(cand) <= max_absent else sorted(_random.Random(seed).sample(cand, max_absent))

    out = dict(schema)
    if pool.get("entities"):
        have = dict(out.get("entities") or {})
        out["entities"] = {**{e: "" for e in pick(pool["entities"], have)}, **have}
    if pool.get("events"):
        have = dict(out.get("events") or {})
        out["events"] = {**{t: list(pool["events"][t]) for t in pick(list(pool["events"]), have)}, **have}
    if pool.get("relations"):
        have_rel = list(out.get("relations") or [])
        names = {n for r in have_rel if isinstance(r, dict) for n in r}
        out["relations"] = have_rel + [{n: {"head": "", "tail": ""}} for n in pick(pool["relations"], names)]
    return out


def project_gold(output: Dict, menu: Dict) -> Dict:
    """The part of a gold record an APP menu asks about: its entity types, its event types and their
    menu roles. Gold the menu never asks for (relations, classifications, structures here) is set aside,
    or every one of them would score as a miss for a question nobody asked."""
    ents = set(menu.get("entities") or ())
    evs = menu.get("events") or {}
    out: Dict[str, Any] = {}
    if ents and isinstance(output.get("entities"), dict):
        out["entities"] = {k: v for k, v in output["entities"].items() if k in ents}
    if evs and isinstance(output.get("events"), list):
        out["events"] = [dict(e, arguments=[a for a in e.get("arguments") or [] if a.get("role") in (evs[e["event_type"]] or [])])
                         for e in output["events"] if isinstance(e, dict) and e.get("event_type") in evs]
    return out


def build_menus(records: List[Dict], corpora: List[str], mode: str, pools: Optional[Dict] = None,
                app: Optional[Dict] = None, cap: int = MENU_CAP) -> Tuple[List[Dict], List[Dict], Dict]:
    """(records to score, their menus, report) for one menu mode.

    ``corpora[i]`` names ``records[i]``'s corpus. ``pools`` is ``{corpus: schema}`` (widened / corpus_full);
    ``app`` is ``{name, schema, exhaustive_for}``. An app menu REFUSES records from corpora it is not
    exhaustive for: they are skipped and counted, never scored against gold that was not asked its question.
    """
    kind, arg = parse_menu(mode)
    out_recs, menus, refused = [], [], Counter()
    for i, (rec, corpus) in enumerate(zip(records, corpora)):
        gold = rec.get("output") or {}
        if kind == "gold":
            menu = _schema_from_gold(gold)
        elif kind == "app":
            if corpus not in app["exhaustive_for"]:
                refused[corpus] += 1
                continue
            menu = copy.deepcopy(app["schema"])
            rec = dict(rec, output=project_gold(gold, app["schema"]))
        else:
            k = int(arg) if kind == "widened" else cap
            menu = widen_from_pool(_schema_from_gold(gold), (pools or {}).get(corpus) or {}, k, index=i)
        out_recs.append(rec)
        menus.append(menu)
    return out_recs, menus, {"mode": mode, "scored": len(out_recs), "refused": dict(refused)}


def menu_sizes(menus: List[Dict]) -> Dict[str, Tuple[int, float, int]]:
    """(min, median, max) labels offered per dimension -- the in-run proof of what a mode offered."""
    import statistics
    out = {}
    for dim in ("entities", "events", "relations", "classifications", "structures"):
        n = [len(m.get(dim) or ()) for m in menus]
        if any(n):
            out[dim] = (min(n), statistics.median(n), max(n))
    return out


def _declare_structure_records(input_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure every structure has ``mode``/``anchor`` when omitted, matching ``tools/infer.py``."""
    structures = input_schema.get("structures")
    if not isinstance(structures, dict):
        return input_schema
    out = dict(input_schema)
    out["structures"] = {}
    for name, spec in structures.items():
        if isinstance(spec, list):
            first = next((f if isinstance(f, str) else f.get("name") for f in spec if f), None)
            fields = [{"name": f} if isinstance(f, str) else f for f in spec]
            d: Dict[str, Any] = {"fields": fields, "mode": "natural"}
            if first:
                d["anchor"] = first
            out["structures"][name] = d
            continue
        if not isinstance(spec, dict) or spec.get("mode"):
            out["structures"][name] = spec
            continue
        fields = spec.get("fields") or []
        first = next(
            ((f if isinstance(f, str) else f.get("name")) for f in fields
             if (isinstance(f, str) and f) or (isinstance(f, dict) and f.get("name"))),
            None,
        )
        spec = dict(spec, mode="natural")
        if first and not spec.get("anchor"):
            spec["anchor"] = first
        out["structures"][name] = spec
    return out


def prepare_model_schema(config) -> Dict[str, Any]:
    """Runnable ``--model-schema`` dict from ``config.default_schema`` (minus ``open_vocab``)."""
    from gliner2.inference.label_map import apply_label_map

    shipped = copy.deepcopy(getattr(config, "default_schema", None) or {})
    shipped.pop("open_vocab", None)
    if not shipped:
        return {}
    schema = _declare_structure_records(shipped)
    label_map = getattr(config, "label_map", None)
    label_style = getattr(config, "label_style", None)
    if label_map or label_style:
        schema, _ = apply_label_map(schema, label_map, label_style)
    return schema


def model_schema_summary(schema: Dict[str, Any]) -> Dict[str, int]:
    """Non-zero concrete label/task counts per dimension in a prepared model schema."""
    counts = {}
    for dim in ("entities", "events", "relations", "structures", "classifications"):
        n = len(schema.get(dim) or ())
        if n:
            counts[dim] = n
    return counts


def should_score_model_schema(setting: Any, config, max_auto_labels: int = 128) -> bool:
    """Whether ``--model-schema`` evaluation should run under ``setting`` (``'auto'`` | bool)."""
    if setting is False or setting is None:
        return False
    raw = getattr(config, "default_schema", None) or {}
    schema = prepare_model_schema(config)
    if not schema:
        return False
    if setting is True:
        return True
    if setting != "auto":
        raise ValueError(f"eval.model_schema must be 'auto', true, or false; got {setting!r}")
    if raw.get("open_vocab"):
        return False
    total = (
        len(schema.get("entities") or ())
        + len(schema.get("events") or ())
        + len(schema.get("relations") or ())
        + len(schema.get("structures") or ())
        + sum(len((c or {}).get("labels") or ()) for c in (schema.get("classifications") or []))
    )
    return 1 <= total <= max_auto_labels


def compute_metrics(
    model,
    eval_dataset,
    batch_size: int = 8,
    threshold: float = 0.5,
    full_menu: Optional[Dict] = None,
    menu_negatives: int = 20,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    report: bool = True,
    menus: Optional[List[Dict]] = None,
    per_head_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Score ``eval_dataset`` and return a flat metrics dict.

    ``menus[i]``, when given, is the menu offered for ``eval_dataset[i]`` (``build_menus``) in place of
    the record's own gold labels; None keeps the gold menu.

    Args:
        model: A loaded :class:`GLiNER2` model (or ``Extractor`` subclass).
        eval_dataset: An indexable dataset where ``eval_dataset[i]`` yields
            ``(text, gold_output_dict)``. The trainer's ``ExtractorDataset``
            satisfies this contract.
        batch_size: Forwarded to the extraction call.
        threshold: Forwarded to the extraction call.
        chunk_size: When set, score long documents through the chunked long
            path (``model.batch_extract_long``) with overlapping windows of this
            word length instead of one whole-doc pass -- matches training's
            windowing and avoids the position-cap overflow on >512-token docs.
            ``None`` keeps today's single-pass behavior.
        chunk_overlap: Window overlap (words) when ``chunk_size`` is set.
        global_decode: When chunking, opt into OneIE-style document-level event
            assembly (reconnect events across windows) rather than the naive
            concatenate/dedupe merge. Requires ``chunk_size``.
        global_decode_config: Optional ``GlobalDecodeConfig``.

    Returns:
        Flat ``{metric_name: value}`` dict. Empty if the eval set has no
        records with usable gold structure.
    """
    golds, preds = _predict(model, eval_dataset, batch_size, threshold, full_menu, menu_negatives,
                            chunk_size, chunk_overlap, global_decode, global_decode_config, menus,
                            per_head_thresholds=per_head_thresholds)
    if not golds:
        return {}
    return score_predictions(golds, preds, stopwords=stopwords, report=report)


def score_model_schema(
    model,
    eval_dataset,
    *,
    batch_size: int = 8,
    threshold: float = 0.5,
    per_head_thresholds: Optional[Dict[str, float]] = None,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    report: bool = False,
) -> Dict[str, Any]:
    """Score ``eval_dataset`` offering ``model.config.default_schema`` on every record."""
    schema = prepare_model_schema(model.config)
    if not schema:
        return {}
    menus = [schema] * len(eval_dataset)
    metrics = compute_metrics(
        model,
        eval_dataset,
        batch_size=batch_size,
        threshold=threshold,
        stopwords=stopwords,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        global_decode=global_decode,
        global_decode_config=global_decode_config,
        report=report,
        menus=menus,
        per_head_thresholds=per_head_thresholds,
    ) or {}
    if metrics:
        metrics["schema_counts"] = model_schema_summary(schema)
        metrics["threshold"] = threshold
        if per_head_thresholds:
            metrics["per_head_thresholds"] = dict(per_head_thresholds)
    return metrics


def _eval_item(eval_dataset, index: int):
    """Read item ``index`` for evaluation with ``expand_argument_coref`` forced off.

    ``ExtractorDataset`` defaults to ``expand_argument_coref=True`` for training; letting
    evaluation read expanded outputs injects every cluster mention and pronoun across the
    document into the gold answer key, turning local predictions into false negatives.
    """
    if hasattr(eval_dataset, "expand_argument_coref") and eval_dataset.expand_argument_coref:
        prev = eval_dataset.expand_argument_coref
        eval_dataset.expand_argument_coref = False
        try:
            return eval_dataset[index]
        finally:
            eval_dataset.expand_argument_coref = prev
    return eval_dataset[index]


def _coref_readout_enabled(model, eval_dataset) -> bool:
    """Ignore arms strip training gold and save a null threshold for standalone eval."""
    settings = getattr(model, "boundary_settings", None)
    return (getattr(eval_dataset, "use_coref_clusters", True)
            and getattr(settings, "entity_coref_threshold", None) is not None)


def _predict(model, eval_dataset, batch_size, threshold, full_menu, menu_negatives, chunk_size, chunk_overlap,
             global_decode, global_decode_config, menus, per_head_thresholds=None) -> Tuple[List[Dict], List[Dict]]:
    """The decode half of :func:`compute_metrics`: ``(golds, preds)`` for the records with a usable gold
    structure, decoded at ONE threshold. The record filter does not depend on the threshold, so two calls
    at different thresholds return golds in the same order (what :func:`compute_metrics_per_head` splices)."""
    texts: List[str] = []
    golds: List[Dict] = []
    schemas: List[Dict] = []

    for i in range(len(eval_dataset)):
        text, output = _eval_item(eval_dataset, i)
        if not isinstance(text, str) or not isinstance(output, dict):
            continue
        schema = menus[i] if menus is not None else _schema_from_gold(output)
        if not schema:
            continue
        if full_menu:
            schema = _widen_with_absent(schema, full_menu,
                                        max_absent=menu_negatives, index=i)
        clusters = output.get("_coref_clusters") if isinstance(output, dict) else None
        if clusters:
            from gliner2.processing.argument_coref import added_argument_mentions
            mentions = added_argument_mentions(output, clusters, text)
            if mentions:
                output = dict(output, _argument_coref_opportunities=mentions)
        texts.append(text)
        golds.append(output)
        schemas.append(schema)

    if not texts:
        return [], []
    if menus is not None:
        print(f"[menu] offered per document (min, median, max): {menu_sizes(schemas)} over {len(schemas)} documents")

    ph_kw = {"per_head_thresholds": dict(per_head_thresholds)} if per_head_thresholds else {}
    document_mode = getattr(getattr(model, "config", None), "ace_document", False)
    if _coref_readout_enabled(model, eval_dataset) and (document_mode or any(g.get("_coref_clusters") for g in golds)):
        ph_kw.update(include_coref=True, include_spans=True)
    if any(g.get("events") and _gold_offset_bindings(g) is not None for g in golds):
        ph_kw["include_spans"] = True
    if chunk_size is not None:
        preds = model.batch_extract_long(
            texts, schemas, batch_size=batch_size, threshold=threshold,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            **ph_kw,
        )
    else:
        preds = model.batch_extract(
            texts, schemas, batch_size=batch_size, threshold=threshold, **ph_kw,
        )
    return golds, preds


def score_predictions(golds: List[Dict], preds: List[Dict], stopwords: frozenset = _DEFAULT_STOPWORDS,
                      report: bool = True) -> Dict[str, Any]:
    """Score predictions against gold, record by record: the scoring half of :func:`compute_metrics`.

    ``golds[i]`` is a record's gold ``output`` and ``preds[i]`` the model's prediction for it,
    as ``batch_extract_long`` returns it (spans and confidences are accepted). Lets a saved
    predictions file (``tools/infer.py --output``) be scored exactly as the blind test scores.
    """
    # strict (exact) and relaxed (partial-overlap) TP/FP/FN per category.
    ent_s, ent_r = _counters(), _counters()
    # fine-grained span error types + label confusions (diagnostic), for the
    # three span categories: entities, event triggers, event arguments.
    ent_err, ent_conf = Counter(), Counter()
    trig_err, trig_conf = Counter(), Counter()
    arg_err, arg_conf = Counter(), Counter()
    rel_s, rel_r = _counters(), _counters()
    cls_s, cls_r = _counters(), _counters()
    st_s, st_r = _counters(), _counters()
    ety_s, ety_r = _counters(), _counters()
    # Event identity by CLUSTER (COREFERENT_LINK_SPEC.md section 5): a predicted event matches a gold
    # event of the same type sharing ANY trigger mention. New keys; no existing key changes.
    ecl_s, ecla_s = _counters(), _counters()
    has_event_clusters = False
    et_s, et_r = _counters(), _counters()
    ea_s, ea_r = _counters(), _counters()
    ea_offset = _counters()
    coref_credit = Counter()
    coref_docs = 0
    offset_docs = offset_skipped = offset_missing_pred = 0
    has_anchored_events = False
    # Arg-C: EXTERNAL comparability only, never an internal head. See _gold_event_argc_set.
    argc_c = _counters()
    # Trig-I / Trig-C / Arg-I, OneIE's other event criteria. Same quarantine as Arg-C.
    argi_c, trigc_c, trigi_c = _counters(), _counters(), _counters()
    has_argc = False
    argc_gold_triggerless = argc_pred_triggerless = 0
    has_entities = has_relations = has_classifications = has_structures = False
    has_event_types = has_event_triggers = has_event_arguments = False
    evt_jaccard = evt_exact = 0.0
    evt_count = 0
    # Mentions training would add from coref clusters, and how many this decode emitted
    # as that event type and role. Not a head: see the keys emitted after primitive_heads.
    coref_opportunities = coref_emitted = 0

    for gold, pred in zip(golds, preds):
        g, p = _gold_entity_set(gold), _pred_entity_set(pred)
        if g or p:
            has_entities = True
            _tally(g, p, *ent_s, key=lambda x: x[0])
            _match_relaxed(_items_entity(g), _items_entity(p), *ent_r, stopwords=stopwords)
            e, c = _classify_span_errors(g, p, stopwords=stopwords)
            ent_err += e
            ent_conf += c

        g, p = _gold_relation_set(gold), _pred_relation_set(pred)
        if g or p:
            has_relations = True
            _tally(g, p, *rel_s, key=lambda x: x[0])
            _match_relaxed(_items_relation(g), _items_relation(p), *rel_r, stopwords=stopwords)

        g, p = _gold_classification_pairs(gold), _pred_classification_pairs(pred, gold)
        if g or p:
            has_classifications = True
            _tally(g, p, *cls_s, key=lambda x: x[0])
            _match_relaxed(_items_classification(g), _items_classification(p), *cls_r, stopwords=stopwords)

        g, p = _gold_structure_set(gold), _pred_structure_set(pred)
        if g or p:
            has_structures = True
            _tally(g, p, *st_s, key=lambda x: f"{x[0]}.{x[1]}")
            _match_relaxed(_items_structure(g), _items_structure(p), *st_r, stopwords=stopwords)

        # Events — score type detection, triggers, and arguments separately.
        # Relaxed drops the trigger link (trigger = event_type presence;
        # argument = type/role/entity).
        g_ety, p_ety = _gold_event_type_set(gold), _pred_event_type_set(pred)
        if g_ety or p_ety:
            has_event_types = True
            _tally(g_ety, p_ety, *ety_s, key=lambda x: x[0])
            _match_relaxed(_items_event_type(g_ety), _items_event_type(p_ety), *ety_r, stopwords=stopwords)

        g_trig, p_trig = _gold_event_trigger_set(gold), _pred_event_trigger_set(pred)
        if g_trig or p_trig:
            has_event_triggers = True
            _tally(g_trig, p_trig, *et_s, key=lambda x: x[0])
            _match_relaxed(_items_trigger(g_trig), _items_trigger(p_trig), *et_r, stopwords=stopwords)
            # trigger span: label = event type, surface = trigger.
            e, c = _classify_span_errors(g_trig, p_trig, stopwords=stopwords)
            trig_err += e
            trig_conf += c

        g_cl, p_cl = _gold_event_clusters(gold), _pred_event_clusters(pred)
        if g_cl or p_cl:
            has_event_clusters = True
            _tally_event_clusters(g_cl, p_cl, ecl_s, ecla_s)

        g_arg, p_arg = _gold_event_argument_set(gold), _pred_event_argument_set(pred)
        if g_arg or p_arg:
            has_event_arguments = True
            _tally(g_arg, p_arg, *ea_s, key=lambda x: x[1])
            _match_relaxed(_items_argument(g_arg), _items_argument(p_arg), *ea_r, stopwords=stopwords)
            # argument span: label = role, surface = entity (drop event_type /
            # trigger link, matching the relaxed argument aggregation per role).
            g_ae = {(role, ent) for _et, role, ent, _tk in g_arg}
            p_ae = {(role, ent) for _et, role, ent, _tk in p_arg}
            e, c = _classify_span_errors(g_ae, p_ae, stopwords=stopwords)
            arg_err += e
            arg_conf += c

        if "events" in gold or pred.get("event_extraction"):
            bindings = _gold_offset_bindings(gold)
            if bindings is None:
                offset_skipped += 1
            else:
                offset_docs += 1
                has_anchored_events |= bool(gold.get("events"))
                predicted, missing = _pred_offset_bindings(pred)
                _tally(bindings, predicted, *ea_offset, key=lambda x: x[1])
                _, false_positives, _ = ea_offset
                false_positives.update(missing)
                offset_missing_pred += sum(missing.values())
                clusters = gold.get("_coref_clusters") or gold.get("coref_clusters")
                if clusters:
                    coref_docs += 1
                    coref_credit.update(_argument_coref_credit(bindings, predicted, clusters))

        # Arg-C, scored from its OWN builders rather than projected off g_arg/p_arg --
        # those already dropped every trigger-less event before forming a key.
        g_sets, g_notrig = _gold_oneie_sets(gold)
        p_sets, p_notrig = _pred_oneie_sets(pred)
        argc_gold_triggerless += g_notrig
        argc_pred_triggerless += p_notrig
        if any(g_sets.values()) or any(p_sets.values()):
            has_argc = True
            # Per-label key differs per metric: Arg-C aggregates by ROLE, Arg-I by event
            # TYPE (it has no role), and both trigger metrics by event type / the trigger.
            _tally(g_sets["argc"], p_sets["argc"], *argc_c, key=lambda x: x[1])
            _tally(g_sets["argi"], p_sets["argi"], *argi_c, key=lambda x: x[0])
            _tally(g_sets["trigc"], p_sets["trigc"], *trigc_c, key=lambda x: x[0])
            _tally(g_sets["trigi"], p_sets["trigi"], *trigi_c, key=lambda x: x[0])
            j, x, n = _per_event_scores(g_arg, p_arg)
            evt_jaccard += j
            evt_exact += x
            evt_count += n

        opp = Counter(
            tuple(key) for key in (gold.get("_argument_coref_opportunities") or [])
            if isinstance(key, (list, tuple)) and len(key) == 3
        )
        if opp:
            have = _pred_argument_role_surfaces(pred)
            coref_opportunities += sum(opp.values())
            coref_emitted += sum(min(n, have[key]) for key, n in opp.items())

    # Overall event score: sum the type, trigger, and argument counters
    # (namespaced so the per-label report keeps distinct rows; micro is the
    # aggregate over all three).
    evt_s = _combine_counters({"type": ety_s, "trigger": et_s, "arg": ea_s})
    evt_r = _combine_counters({"type": ety_r, "trigger": et_r, "arg": ea_r})
    has_events = has_event_types or has_event_triggers or has_event_arguments

    metrics: Dict[str, Any] = {}
    for present, prefix, strict, relaxed in (
        (has_entities, "entity", ent_s, ent_r),
        (has_relations, "relation", rel_s, rel_r),
        (has_classifications, "classification", cls_s, cls_r),
        (has_structures, "structure", st_s, st_r),
        (has_event_types, "event_type", ety_s, ety_r),
        (has_event_triggers, "event_trigger", et_s, et_r),
        (has_event_arguments, "event_argument", ea_s, ea_r),
        (has_events, "event", evt_s, evt_r),
    ):
        if present:
            metrics.update(_finalize(prefix, "strict", *strict))
            metrics.update(_finalize(prefix, "relaxed", *relaxed))
    if has_event_clusters:
        metrics.update(_finalize("event_cluster", "strict", *ecl_s))
        metrics.update(_finalize("event_cluster_argument", "strict", *ecla_s))
    if offset_docs or offset_skipped:
        metrics["eval_event_argument_offset_documents"] = offset_docs
        metrics["eval_event_argument_offset_skipped_documents"] = offset_skipped
        metrics["eval_event_argument_offset_missing_predictions"] = offset_missing_pred
        if has_anchored_events:
            metrics.update(_finalize("event_argument", "offset", *ea_offset))
            tp, fp, fn = ea_offset
            metrics.update(_finalize("event_argument", "coref", tp + coref_credit,
                                     fp - coref_credit, fn - coref_credit))
            metrics["eval_event_argument_coref_cluster_documents"] = coref_docs
            metrics["eval_event_argument_coref_alternative_matches"] = sum(coref_credit.values())

    # ---- Arg-C: emitted here, and DELIBERATELY NOT a head ----
    #
    # It is absent from the loop above and from `primitive_heads` below ON PURPOSE. Arg-C
    # drops the trigger, so an argument bound to the WRONG INSTANCE of the right type
    # scores as CORRECT -- which is the very thing `event_records` exists to fix, since
    # type keys pool 69.7% of instances. It therefore reads far higher than
    # `event_argument` strict BY CONSTRUCTION, on identical predictions. Letting it into
    # the aggregates would lift `head_min` -- the metric eb17 SELECTS ITS CHECKPOINT ON --
    # for no change in the model.
    #
    # Its own name, `argc_external`, keeps it out of reach of anything that prefix-matches
    # `event_`. Quote it only beside the bracket it belongs to:
    #     event_argument_strict  <=  argc_external  <=  event_argument_relaxed
    # and never as "our event-argument F1".
    if has_argc:
        # ALL FOUR stay out of `primitive_heads` below. Each is looser than the one it
        # refines -- Trig-I >= Trig-C and Arg-I >= Arg-C BY CONSTRUCTION -- so letting any
        # of them into the aggregates would lift `head_min`, the metric eb17 selects its
        # checkpoint on, for no change in the model.
        metrics.update(_finalize("argc", "external", *argc_c))
        metrics.update(_finalize("argi", "external", *argi_c))
        metrics.update(_finalize("trigc", "external", *trigc_c))
        metrics.update(_finalize("trigi", "external", *trigi_c))
        # The denominators DIFFER from strict by exactly these, so they are reported rather
        # than left for someone to discover from a mismatched support column.
        metrics["eval_argc_external_triggerless_gold"] = argc_gold_triggerless
        metrics["eval_argc_external_triggerless_pred"] = argc_pred_triggerless
    # ---- OVERALL, across heads: the metric a general-purpose BASE should be selected on ----
    #
    # There was no aggregate metric, so a base could only be selected on ONE head or on
    # `eval_loss` -- and loss selection ships a different epoch per arm and has already voided
    # two verdicts in this programme. These three keys close that gap.
    #
    # `event` is EXCLUDED: it is already a roll-up of type/trigger/arg, so including it
    # alongside its own components would count every event key twice.
    #
    # THREE NUMBERS, because one of them cannot be trusted alone:
    #   micro     pools tp/fp/fn across heads. The honest "overall", but entity carries
    #             78,666 support against classification's 10,291, so a head can collapse and
    #             barely move it -- absneg2's -0.1977 on classification shows up here as
    #             roughly -0.015.
    #   head_macro  weights every head equally, so a single collapsing head is visible.
    #   head_min    the worst head. A guard: it cannot be improved by trading one head away.
    primitive_heads = (
        (has_entities, "entity", ent_s, ent_r),
        (has_relations, "relation", rel_s, rel_r),
        (has_classifications, "classification", cls_s, cls_r),
        (has_structures, "structure", st_s, st_r),
        (has_event_types, "event_type", ety_s, ety_r),
        (has_event_triggers, "event_trigger", et_s, et_r),
        (has_event_arguments, "event_argument", ea_s, ea_r),
    )
    for regime, which in (("strict", 2), ("relaxed", 3)):
        live = [row[which] for row in primitive_heads if row[0]]
        if len(live) < 2:
            continue
        pooled_tp = sum(sum(c[0].values()) for c in live)
        pooled_fp = sum(sum(c[1].values()) for c in live)
        pooled_fn = sum(sum(c[2].values()) for c in live)
        micro_p, micro_r, micro_f = _pr_f1(pooled_tp, pooled_fp, pooled_fn)
        per_head = [
            _pr_f1(sum(t.values()), sum(f.values()), sum(n.values()))[2]
            for t, f, n in live
        ]
        metrics[f"eval_overall_{regime}_micro_precision"] = micro_p
        metrics[f"eval_overall_{regime}_micro_recall"] = micro_r
        metrics[f"eval_overall_{regime}_micro_f1"] = micro_f
        metrics[f"eval_overall_{regime}_micro_support"] = pooled_tp + pooled_fn
        metrics[f"eval_overall_{regime}_head_macro_f1"] = sum(per_head) / len(per_head)
        metrics[f"eval_overall_{regime}_head_min_f1"] = min(per_head)
        metrics[f"eval_overall_{regime}_head_count"] = len(per_head)

    for present, prefix, err, conf in (
        (has_entities, "entity", ent_err, ent_conf),
        (has_event_triggers, "event_trigger", trig_err, trig_conf),
        (has_event_arguments, "event_argument", arg_err, arg_conf),
    ):
        if present:
            metrics.update(_finalize_span_errors(prefix, err, conf))
    if has_event_arguments and evt_count:
        # Per-EVENT completeness. A different aggregation UNIT from every key above:
        # those pool arguments corpus-wide, these weight every event equally.
        metrics["eval_event_argument_per_event_mean_jaccard"] = evt_jaccard / evt_count
        metrics["eval_event_argument_per_event_exact_set_rate"] = evt_exact / evt_count
        metrics["eval_event_argument_per_event_support"] = evt_count
    if coref_opportunities:
        # Recall of fillers the trainer would have added and the published argument F1
        # does not ask for. Kept out of primitive_heads: a hit here is a false positive
        # on event_argument strict, so folding it into head_min would reward that.
        metrics["eval_argument_coref_opportunities"] = coref_opportunities
        metrics["eval_argument_coref_emitted"] = coref_emitted
        metrics["eval_argument_coref_recall"] = coref_emitted / coref_opportunities
    from gliner2.inference.argument_coref import score_argument_cluster_identity
    metrics.update(score_argument_cluster_identity(golds, preds))
    if report:
        _print_micro_report(metrics)
    return metrics


def _print_micro_report(metrics: Dict[str, Any], label: str | None = None) -> None:
    """Print a compact micro precision/recall/F1 line per category, strict -> relaxed."""
    categories = ("entity", "relation", "classification", "structure", "event_type",
                  "event_trigger", "event_argument", "event")
    present = [c for c in categories if f"eval_{c}_strict_micro_f1" in metrics]
    if not present:
        return

    def val(cat: str, regime: str, metric: str) -> float:
        return metrics.get(f"eval_{cat}_{regime}_micro_{metric}", 0.0)

    header = "\n[eval] micro precision / recall / f1  (strict -> relaxed)"
    if label:
        header += f"  [{label}]"
    # stdout is block-buffered when it is not a tty (Slurm's log file). Without
    # flush the finished epoch stays in that buffer until a later write fills it,
    # so epoch N's table shows up only while epoch N+1 is evaluating.
    print(header, flush=True)
    for c in present:
        print(f"  {c:<15} "
              f"P={val(c, 'strict', 'precision'):.4f}->{val(c, 'relaxed', 'precision'):.4f}  "
              f"R={val(c, 'strict', 'recall'):.4f}->{val(c, 'relaxed', 'recall'):.4f}  "
              f"F1={val(c, 'strict', 'f1'):.4f}->{val(c, 'relaxed', 'f1'):.4f}",
              flush=True)

    if "eval_event_argument_offset_documents" in metrics:
        f1 = metrics.get("eval_event_argument_offset_micro_f1")
        score = "n/a" if f1 is None else f"{f1:.4f}"
        print(f"  event argument offset micro F1={score}  "
              f"documents={metrics['eval_event_argument_offset_documents']}  "
              f"skipped={metrics['eval_event_argument_offset_skipped_documents']}  "
              f"predictions missing offsets={metrics['eval_event_argument_offset_missing_predictions']}",
              flush=True)
    if "eval_event_argument_coref_micro_f1" in metrics:
        print(f"  event argument coref micro F1={metrics['eval_event_argument_coref_micro_f1']:.4f}  "
              f"documents with gold clusters={metrics['eval_event_argument_coref_cluster_documents']}  "
              f"alternative matches={metrics['eval_event_argument_coref_alternative_matches']}", flush=True)
    if "eval_argument_mention_cluster_graded_documents" in metrics:
        print(f"  argument mention clusters: graded={metrics['eval_argument_mention_cluster_graded_documents']}  "
              f"skipped={metrics['eval_argument_mention_cluster_skipped_documents']}", flush=True)

    # Fair regime (Ortmann 2022) exists only for span categories; show it as a
    # compact extra line rather than a column so the strict->relaxed table stays
    # aligned.
    fair = [c for c in categories if f"eval_{c}_fair_micro_f1" in metrics]
    if fair:
        print("  fair (Ortmann) micro F1:  "
              + "  ".join(f"{c}={val(c, 'fair', 'f1'):.4f}" for c in fair),
              flush=True)


# ---------------------------------------------------------------------------
# Schema reconstruction
# ---------------------------------------------------------------------------

def _schema_from_gold(output: Dict) -> Dict:
    """Build a schema dict the model can predict against, from a gold record."""
    schema: Dict[str, Any] = {}

    entities = output.get("entities")
    if isinstance(entities, dict) and entities:
        # Carry entity_descriptions through as its OWN key. Corpora like
        # pile_ner_def and nuner_full name their types e_0/e_1/... and put the
        # meaning in a parallel descriptions map. The processor reads that map
        # from schema["entity_descriptions"] (processor.py) -- the values under
        # schema["entities"] are label targets, not prompt text, so burying the
        # descriptions there changes nothing the model sees.
        schema["entities"] = {label: "" for label in entities.keys()}
        descs = output.get("entity_descriptions")
        if descs:
            schema["entity_descriptions"] = dict(descs)

    relations = output.get("relations")
    if isinstance(relations, list) and relations:
        names: List[str] = []
        for rel in relations:
            if isinstance(rel, dict):
                for name in rel.keys():
                    if name not in names:
                        names.append(name)
        if names:
            schema["relations"] = [{name: {"head": "", "tail": ""}} for name in names]

    classifications = output.get("classifications")
    if isinstance(classifications, list) and classifications:
        cls_schema = []
        for c in classifications:
            if not isinstance(c, dict):
                continue
            task = c.get("task")
            labels = c.get("labels")
            if isinstance(task, str) and isinstance(labels, list) and labels:
                entry = {"task": task, "labels": list(labels), "true_label": ["N/A"]}
                if c.get("multi_label"):
                    entry["multi_label"] = True
                cls_schema.append(entry)
        if cls_schema:
            schema["classifications"] = cls_schema

    # Events: derive {event_type: [role, ...]} from the union of gold mentions.
    events = output.get("events")
    if isinstance(events, list) and events:
        events_schema: Dict[str, List[str]] = {}
        for ev in events:
            if not isinstance(ev, dict):
                continue
            etype = ev.get("event_type")
            if not isinstance(etype, str) or not etype.strip():
                continue
            roles = events_schema.setdefault(etype, [])
            for arg in ev.get("arguments") or []:
                if not isinstance(arg, dict):
                    continue
                role = arg.get("role")
                if isinstance(role, str) and role.strip() and role not in roles:
                    roles.append(role)
        # Role-less event types are KEPT. Trigger-only corpora (MAVEN: 168 event
        # types, zero arguments) have no roles anywhere, so dropping them emptied
        # the schema for every record, compute_metrics skipped all of them and
        # returned {} -- which the trainer silently read as "metric absent" and
        # fell back to eval_loss for checkpoint selection.
        if events_schema:
            schema["events"] = events_schema
            if output.get("event_descriptions"):
                schema["event_descriptions"] = dict(output["event_descriptions"])
            if output.get("event_role_descriptions"):
                schema["event_role_descriptions"] = {
                    k: dict(v) for k, v in output["event_role_descriptions"].items()
                    if isinstance(v, dict)
                }

    # Structures. Without this a structures-ONLY corpus builds an empty schema, every
    # record is skipped, compute_metrics returns {}, and the trainer silently falls back
    # to eval_loss -- the same failure the event-type comment above records. Measured on
    # casualty_loc_split: a 36-minute run emitted exactly one metric key, `eval_loss`,
    # which then latched at epoch 1 and selected a 6-minute checkpoint.
    structs = output.get("json_structures")
    if isinstance(structs, list) and structs:
        meta = output.get("record_metadata") or {}
        fields_by_name: Dict[str, List[str]] = {}
        for inst in structs:
            if not isinstance(inst, dict):
                continue
            for name, body in inst.items():
                if not isinstance(name, str) or not isinstance(body, dict):
                    continue
                known = fields_by_name.setdefault(name, [])
                for field in body:
                    if isinstance(field, str) and field not in known:
                        known.append(field)
        struct_schema: Dict[str, Any] = {}
        for name, fields in fields_by_name.items():
            if not fields:
                continue
            spec: Dict[str, Any] = {"fields": [{"name": f, "dtype": "str"} for f in fields]}
            # Carry the declared Instance Formation mode through. On the boundary
            # architecture a structure schema without record_metadata silently decodes
            # nothing, so a schema rebuilt without it would score zero for the wrong reason.
            declared = meta.get(name) if isinstance(meta, dict) else None
            if isinstance(declared, dict):
                for key in ("mode", "anchor", "occurrence_policy"):
                    if declared.get(key):
                        spec[key] = declared[key]
            struct_schema[name] = spec
        if struct_schema:
            schema["structures"] = struct_schema

    return schema


# ---------------------------------------------------------------------------
# Gold / prediction extraction
# ---------------------------------------------------------------------------

def _entity_surface(item) -> Optional[str]:
    """Surface string of a gold or predicted entity.

    Gold corpora store either a bare string or ``{text, start, end}``. The
    decoder emits the dict form. A dict with no text is not an entity.
    """
    if isinstance(item, dict):
        item = item.get("text")
    return item.strip() if isinstance(item, str) and item.strip() else None


def _gold_entity_set(output: Dict) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    ents = output.get("entities") or {}
    if not isinstance(ents, dict):
        return out
    for label, surfaces in ents.items():
        if not isinstance(label, str) or not isinstance(surfaces, list):
            continue
        for s in surfaces:
            text = _entity_surface(s)
            if text:
                out.add((label, text))
    return out


def _pred_entity_set(pred: Dict) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    ents = pred.get("entities") or {}
    if not isinstance(ents, dict):
        return out
    for label, items in ents.items():
        if not isinstance(label, str) or not isinstance(items, list):
            continue
        for item in items:
            text = _entity_surface(item)
            if text:
                out.add((label, text))
    return out


def _gold_structure_set(output: Dict) -> Set[Tuple[str, str, str]]:
    """``(structure_name, field, value)`` per filled field across all instances.

    Field-level rather than whole-instance: instances carry no identity, so aligning
    a predicted instance to a gold one would need a matching heuristic that itself
    decides the score. Triples mirror how event arguments are scored and stay stable
    under multi-instance documents. Two instances filling a field identically collapse
    to one triple -- the same set semantics every other category here uses.
    """
    out: Set[Tuple[str, str, str]] = set()
    for inst in output.get("json_structures") or []:
        if not isinstance(inst, dict):
            continue
        for name, body in inst.items():
            if not isinstance(name, str) or not isinstance(body, dict):
                continue
            for field, value in body.items():
                if isinstance(field, str) and isinstance(value, str) and value.strip():
                    out.add((name, field, value.strip()))
    return out


def _pred_structure_set(pred: Dict) -> Set[Tuple[str, str, str]]:
    """Predictions come back keyed by structure name at the top level, each a list
    of instance dicts (a bare dict for a single instance is also accepted)."""
    out: Set[Tuple[str, str, str]] = set()
    for name, instances in pred.items():
        if not isinstance(name, str) or name in _NON_STRUCTURE_KEYS:
            continue
        if isinstance(instances, dict):
            instances = [instances]
        if not isinstance(instances, list):
            continue
        for body in instances:
            # A classification answer with --include-confidence is {"label", "confidence"}:
            # not a structure, or every one scores as a structure false positive.
            if not isinstance(body, dict) or set(body) <= {"label", "confidence"}:
                continue
            for field, value in body.items():
                if not isinstance(field, str):
                    continue
                # THREE shapes reach here, and a list used to be dropped in silence.
                # The greedy decode emits {"text": ...} per field; the JOINT decode emits
                # [{"text": ...}] -- a list, because a field can hold several fillers. The
                # old code had a dict branch and a str branch and no else, so every
                # correctly-extracted field from the joint arm was discarded BEFORE it was
                # compared to anything. Measured 2026-09-07: that alone accounted for the
                # entire "joint decode destroys structures" result (0.1208 -> 0.0343). The
                # decode was finding the same fields greedy found.
                for v in (value if isinstance(value, list) else [value]):
                    if isinstance(v, dict):          # {"text": ..., "confidence": ...}
                        v = v.get("text")
                    if isinstance(v, str) and v.strip():
                        out.add((name, field, v.strip()))
    return out


def _gold_relation_set(output: Dict) -> Set[Tuple[str, str, str]]:
    out: Set[Tuple[str, str, str]] = set()
    for rel in output.get("relations") or []:
        if not isinstance(rel, dict):
            continue
        for name, fields in rel.items():
            if not isinstance(name, str) or not isinstance(fields, dict):
                continue
            head, tail = fields.get("head"), fields.get("tail")
            if isinstance(head, str) and isinstance(tail, str) and head.strip() and tail.strip():
                out.add((name, head.strip(), tail.strip()))
    return out


def _rel_endpoint(v) -> str:
    """Coerce a relation head/tail to its surface string.

    The inference engine emits relation instances in several shapes depending on
    include_spans/include_confidence: a plain surface string, or a ``{"text": ...}``
    dict (with spans/confidence). Returns the stripped surface, or None.
    """
    if isinstance(v, dict):
        v = v.get("text")
    return v.strip() if isinstance(v, str) and v.strip() else None


def _pred_relation_set(pred: Dict) -> Set[Tuple[str, str, str]]:
    out: Set[Tuple[str, str, str]] = set()
    block = pred.get("relation_extraction") or {}
    if not isinstance(block, dict):
        return out
    for name, items in block.items():
        if not isinstance(name, str) or not isinstance(items, list):
            continue
        for item in items:
            # The engine's default output is a (head, tail) tuple; with
            # include_spans/confidence it's a {"head": ..., "tail": ...} dict.
            if isinstance(item, dict):
                head, tail = _rel_endpoint(item.get("head")), _rel_endpoint(item.get("tail"))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                head, tail = _rel_endpoint(item[0]), _rel_endpoint(item[1])
            else:
                head = tail = None
            if head and tail:
                out.add((name, head, tail))
    return out


def _gold_event_trigger_set(output: Dict) -> Set[Tuple[str, str]]:
    """Set of ``(event_type, trigger_surface)`` over the gold events.

    A mention's ``triggers`` list is flattened into one tuple per trigger
    span (same treatment as arguments/roles), so a two-trigger mention
    contributes two tuples here.
    """
    out: Set[Tuple[str, str]] = set()
    events = output.get("events") or []
    if not isinstance(events, list):
        return out
    for ev in events:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event_type")
        triggers = ev.get("triggers")
        if not isinstance(etype, str) or not isinstance(triggers, list):
            continue
        etype = etype.strip()
        if not etype:
            continue
        for trigger in triggers:
            if isinstance(trigger, dict):
                trigger = trigger.get("text")
            if isinstance(trigger, str) and trigger.strip():
                out.add((etype, trigger.strip()))
    return out


def _pred_event_trigger_set(pred: Dict) -> Set[Tuple[str, str]]:
    """Same shape as the gold trigger set, sourced from the ``event_extraction``
    block. Each mention's ``triggers`` list is flattened into one tuple per
    trigger span, matching ``_gold_event_trigger_set``."""
    out: Set[Tuple[str, str]] = set()
    block = pred.get("event_extraction") or {}
    if not isinstance(block, dict):
        return out
    for etype, mentions in block.items():
        if not isinstance(etype, str) or not isinstance(mentions, list):
            continue
        for ev in mentions:
            if not isinstance(ev, dict):
                continue
            triggers = ev.get("triggers")
            if not isinstance(triggers, list):
                continue
            for trigger in triggers:
                if isinstance(trigger, dict):
                    trigger = trigger.get("text")
                if isinstance(trigger, str) and trigger.strip():
                    out.add((etype, trigger.strip()))
    return out


def _event_cluster(etype, triggers, arguments):
    trig = {(t.get("text") if isinstance(t, dict) else t).strip().casefold() for t in triggers or []
            if isinstance(t if not isinstance(t, dict) else t.get("text"), str) and (t.get("text") if isinstance(t, dict) else t).strip()}
    args = set()
    for a in arguments or []:
        if isinstance(a, dict) and isinstance(a.get("role"), str):
            ent = a.get("entity")
            ent = ent.get("text") if isinstance(ent, dict) else ent
            if isinstance(ent, str) and ent.strip():
                args.add((a["role"], ent.strip().casefold()))
    return (etype.strip(), trig, args) if trig else None


def _gold_event_clusters(output: Dict) -> List[Tuple[str, set, set]]:
    """One entry per gold EVENT: (type, its trigger mentions, its (role, entity) arguments)."""
    out = []
    for ev in output.get("events") or [] if isinstance(output.get("events"), list) else []:
        if isinstance(ev, dict) and isinstance(ev.get("event_type"), str):
            c = _event_cluster(ev["event_type"], ev.get("triggers"), ev.get("arguments"))
            if c:
                out.append(c)
    return out


def _pred_event_clusters(pred: Dict) -> List[Tuple[str, set, set]]:
    """One entry per predicted event, from the ``event_extraction`` block."""
    out = []
    block = pred.get("event_extraction") or {}
    for etype, mentions in (block.items() if isinstance(block, dict) else []):
        for ev in mentions if isinstance(mentions, list) else []:
            if isinstance(ev, dict) and isinstance(etype, str):
                c = _event_cluster(etype, ev.get("triggers"), ev.get("arguments"))
                if c:
                    out.append(c)
    return out


def _tally_event_clusters(gold: list, pred: list, ev: Tuple[Counter, Counter, Counter],
                          arg: Tuple[Counter, Counter, Counter]) -> None:
    """Match each predicted event to an unmatched gold event of the same type sharing a trigger mention
    (largest overlap first), then score arguments WITHIN matched events by (role, entity). Unmatched
    predicted events are FPs with all their arguments; unmatched gold events are FNs likewise."""
    tp, fp, fn = ev
    atp, afp, afn = arg
    used = set()
    for etype, ptrig, pargs in pred:
        best = max((j for j, (gt, gtrig, _) in enumerate(gold) if j not in used and gt == etype and gtrig & ptrig),
                   key=lambda j: len(gold[j][1] & ptrig), default=None)
        if best is None:
            fp[etype] += 1
            for role, _ in pargs:
                afp[role] += 1
            continue
        used.add(best)
        tp[etype] += 1
        gargs = gold[best][2]
        for role, _ in pargs & gargs:
            atp[role] += 1
        for role, _ in pargs - gargs:
            afp[role] += 1
        for role, _ in gargs - pargs:
            afn[role] += 1
    for j, (etype, _, gargs) in enumerate(gold):
        if j not in used:
            fn[etype] += 1
            for role, _ in gargs:
                afn[role] += 1


def _gold_event_type_set(output: Dict) -> Set[Tuple[str]]:
    """Set of ``(event_type,)`` over gold events — event-type presence."""
    return {(et,) for et, _trig in _gold_event_trigger_set(output)}


def _pred_event_type_set(pred: Dict) -> Set[Tuple[str]]:
    """Set of ``(event_type,)`` over predicted events — event-type presence."""
    return {(et,) for et, _trig in _pred_event_trigger_set(pred)}


def _offset_span(value):
    if isinstance(value, dict):
        start, end = value.get("start"), value.get("end")
        if type(start) is int and type(end) is int and 0 <= start < end:
            return start, end
    return None


def _trigger_offsets(event):
    spans = [_offset_span(t) for t in event.get("triggers") or []]
    return tuple(sorted(spans)) if spans and None not in spans else None


def _gold_offset_bindings(gold):
    """All-or-nothing per document: partial gold cannot identify false positives."""
    bindings = set()
    for event in gold.get("events") or []:
        if not isinstance(event, dict) or not isinstance(event.get("event_type"), str):
            return None
        triggers = _trigger_offsets(event)
        if triggers is None:
            return None
        for arg in event.get("arguments") or []:
            if not isinstance(arg, dict) or not isinstance(arg.get("role"), str):
                return None
            entity = _offset_span(arg.get("entity"))
            if entity is None:
                return None
            bindings.add((event["event_type"].strip(), arg["role"].strip(), entity, triggers))
    return bindings


def _pred_offset_bindings(pred):
    """An unanchored prediction is a false positive, never a surface match."""
    bindings, missing = set(), Counter()
    block = pred.get("event_extraction") or {}
    if not isinstance(block, dict):
        return bindings, missing
    for name, events in block.items():
        if not isinstance(name, str) or not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict):
                continue
            triggers = _trigger_offsets(event)
            for arg in event.get("arguments") or []:
                if not isinstance(arg, dict) or not isinstance(arg.get("role"), str):
                    continue
                role = arg["role"].strip()
                entity = _offset_span(arg.get("entity"))
                if entity is None or triggers is None:
                    missing[role] += 1
                else:
                    bindings.add((name.strip(), role, entity, triggers))
    return bindings, missing


def _argument_coref_credit(gold, pred, clusters) -> Counter:
    """Match residual bindings by unambiguous gold cluster without collapsing extra predictions."""
    owners = {}
    for index, cluster in enumerate(clusters):
        for mention in cluster:
            span = _offset_span(mention)
            if span is not None and owners.setdefault(span, index) != index:
                owners[span] = None

    def keys(bindings):
        return Counter((etype, role, owners[entity], triggers)
                       for etype, role, entity, triggers in bindings
                       if owners.get(entity) is not None)

    shared = keys(gold - pred) & keys(pred - gold)
    credit = Counter()
    for (_, role, _, _), count in shared.items():
        credit[role] += count
    return credit


def _gold_event_argument_set(output: Dict) -> Set[Tuple[str, str, str, Tuple[str, ...]]]:
    """Set of ``(event_type, role, entity, trigger_key)`` over gold arguments.

    ``trigger_key`` is the mention's trigger set as a canonical
    (order-independent) sorted tuple, e.g. ``("bombed",)`` for a
    single-trigger mention. Repeated occurrences of the same trigger text
    collapse here; use the offset diagnostic to measure occurrence binding.
    """
    out: Set[Tuple[str, str, str, Tuple[str, ...]]] = set()
    events = output.get("events") or []
    if not isinstance(events, list):
        return out
    for ev in events:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event_type")
        triggers = ev.get("triggers")
        if not isinstance(etype, str) or not isinstance(triggers, list):
            continue
        etype = etype.strip()
        trigger_texts = []
        for t in triggers:
            if isinstance(t, dict):
                t = t.get("text")
            if isinstance(t, str) and t.strip():
                trigger_texts.append(t.strip())
        trigger_key = tuple(sorted(trigger_texts))
        if not etype or not trigger_key:
            continue
        for arg in ev.get("arguments") or []:
            if not isinstance(arg, dict):
                continue
            role = arg.get("role")
            entity = arg.get("entity")
            if isinstance(entity, dict):
                entity = entity.get("text")
            if not isinstance(role, str) or not isinstance(entity, str):
                continue
            role, entity = role.strip(), entity.strip()
            if role and entity:
                out.add((etype, role, entity, trigger_key))
    return out


def _gold_oneie_sets(output: Dict) -> Tuple[Dict[str, Set], int]:
    """OneIE's four event keys over gold, in one pass. EXTERNAL COMPARABILITY ONLY.

    Verbatim from the paper (section 4.2), and matched in their `scorer.py`:

      Trig-I  "a trigger is correctly identified if its OFFSETS match a reference trigger"
      Trig-C  "correctly classified if its EVENT TYPE also matches"
      Arg-I   "an argument is correctly identified if its OFFSETS AND EVENT TYPE match"
      Arg-C   "correctly classified if its ROLE LABEL also matches"

    THE DIFFERENCES ARE THE POINT, not the levels. `Trig-I - Trig-C` is trigger TYPE
    confusion with the span already right; `Arg-I - Arg-C` is ROLE confusion with the span
    and event type already right. Neither decomposition exists in our own metrics, which
    report each failure as one number.

    Three deviations from OneIE, each deliberate and each recorded in
    EVENT_ARGUMENT_DIAGNOSIS 4c-i: keyed on SURFACE not offsets (our gold stores surfaces,
    so this is more lenient only where a surface repeats), case-insensitive, and
    trigger-less events INCLUDED and counted.
    """
    out = {"argc": set(), "argi": set(), "trigc": set(), "trigi": set()}
    triggerless = 0
    events = output.get("events") or []
    if not isinstance(events, list):
        return out, 0
    for ev in events:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event_type")
        if not isinstance(etype, str) or not etype.strip():
            continue
        etype = etype.strip().lower()
        triggers = ev.get("triggers")
        texts = []
        if isinstance(triggers, list):
            for t in triggers:
                if isinstance(t, dict):
                    t = t.get("text")
                if isinstance(t, str) and t.strip():
                    texts.append(t.strip().lower())
        for t in texts:
            out["trigi"].add((t,))
            out["trigc"].add((etype, t))
        for arg in ev.get("arguments") or []:
            if not isinstance(arg, dict):
                continue
            role, entity = arg.get("role"), arg.get("entity")
            if isinstance(entity, dict):
                entity = entity.get("text")
            if not isinstance(role, str) or not isinstance(entity, str):
                continue
            role, entity = role.strip().lower(), entity.strip().lower()
            if not (role and entity):
                continue
            out["argi"].add((etype, entity))
            out["argc"].add((etype, role, entity))
            if not texts:
                triggerless += 1
    return out, triggerless


def _pred_oneie_sets(pred: Dict) -> Tuple[Dict[str, Set], int]:
    """The same four keys over predictions, from ``event_extraction``."""
    out = {"argc": set(), "argi": set(), "trigc": set(), "trigi": set()}
    triggerless = 0
    block = pred.get("event_extraction") or {}
    if not isinstance(block, dict):
        return out, 0
    for etype, mentions in block.items():
        if not isinstance(etype, str) or not etype.strip() or not isinstance(mentions, list):
            continue
        etype = etype.strip().lower()
        for ev in mentions:
            if not isinstance(ev, dict):
                continue
            texts = []
            for trigger in (ev.get("triggers") or []):
                if isinstance(trigger, dict):
                    trigger = trigger.get("text")
                if isinstance(trigger, str) and trigger.strip():
                    texts.append(trigger.strip().lower())
            for t in texts:
                out["trigi"].add((t,))
                out["trigc"].add((etype, t))
            for arg in ev.get("arguments") or []:
                if not isinstance(arg, dict):
                    continue
                role, entity = arg.get("role"), arg.get("entity")
                if isinstance(entity, dict):
                    entity = entity.get("text")
                if not isinstance(role, str) or not isinstance(entity, str):
                    continue
                role, entity = role.strip().lower(), entity.strip().lower()
                if not (role and entity):
                    continue
                out["argi"].add((etype, entity))
                out["argc"].add((etype, role, entity))
                if not texts:
                    triggerless += 1
    return out, triggerless


def _gold_event_argc_set(output: Dict) -> Tuple[Set[Tuple[str, str, str]], int]:
    """OneIE's Arg-C key over gold: ``(event_type, role, entity)``, lowercased.

    DELEGATES to :func:`_gold_oneie_sets`, which computes Arg-C alongside Trig-I/Trig-C/Arg-I
    in one pass. Kept as a name because tests and callers use it; kept as a
    DELEGATION because two implementations of one key is how they drift apart.
    """
    sets, triggerless = _gold_oneie_sets(output)
    return sets["argc"], triggerless

def _pred_event_argc_set(output: Dict) -> Tuple[Set[Tuple[str, str, str]], int]:
    """Arg-C key over predictions, from ``event_extraction``. See the gold twin.

    DELEGATES to :func:`_pred_oneie_sets`, which computes Arg-C alongside Trig-I/Trig-C/Arg-I
    in one pass. Kept as a name because tests and callers use it; kept as a
    DELEGATION because two implementations of one key is how they drift apart.
    """
    sets, triggerless = _pred_oneie_sets(output)
    return sets["argc"], triggerless

def _pred_argument_role_surfaces(pred: Dict) -> Counter:
    """``(event_type, role, surface)`` counts from ``event_extraction``.

    The trigger is not part of the key. A mention the argument-coref companion asks
    about can be emitted without the annotated trigger being present.
    """
    out: Counter = Counter()
    block = pred.get("event_extraction") or {}
    if not isinstance(block, dict):
        return out
    for etype, mentions in block.items():
        if not isinstance(etype, str) or not isinstance(mentions, list):
            continue
        etype = etype.strip()
        if not etype:
            continue
        for ev in mentions:
            if not isinstance(ev, dict):
                continue
            for arg in ev.get("arguments") or []:
                if not isinstance(arg, dict):
                    continue
                role = arg.get("role")
                entity = arg.get("entity")
                if isinstance(entity, dict):
                    entity = entity.get("text")
                if not isinstance(role, str) or not isinstance(entity, str):
                    continue
                role, entity = role.strip(), entity.strip()
                if role and entity:
                    out[(etype, role, entity)] += 1
    return out


def _pred_event_argument_set(pred: Dict) -> Set[Tuple[str, str, str, Tuple[str, ...]]]:
    """Same shape as the gold argument set, sourced from ``event_extraction``.

    The mention's ``triggers`` list is canonicalised into a sorted tuple,
    matching ``_gold_event_argument_set``'s ``trigger_key``.
    """
    out: Set[Tuple[str, str, str, Tuple[str, ...]]] = set()
    block = pred.get("event_extraction") or {}
    if not isinstance(block, dict):
        return out
    for etype, mentions in block.items():
        if not isinstance(etype, str) or not isinstance(mentions, list):
            continue
        for ev in mentions:
            if not isinstance(ev, dict):
                continue
            triggers = ev.get("triggers")
            if not isinstance(triggers, list):
                continue
            trigger_texts = []
            for trigger in triggers:
                if isinstance(trigger, dict):
                    trigger = trigger.get("text")
                if isinstance(trigger, str) and trigger.strip():
                    trigger_texts.append(trigger.strip())
            trigger_key = tuple(sorted(trigger_texts))
            if not trigger_key:
                continue
            for arg in ev.get("arguments") or []:
                if not isinstance(arg, dict):
                    continue
                role = arg.get("role")
                entity = arg.get("entity")
                if isinstance(entity, dict):
                    entity = entity.get("text")
                if not isinstance(role, str) or not isinstance(entity, str):
                    continue
                role, entity = role.strip(), entity.strip()
                if role and entity:
                    out.add((etype, role, entity, trigger_key))
    return out


def _gold_classification_pairs(output: Dict) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for c in output.get("classifications") or []:
        if not isinstance(c, dict):
            continue
        task = c.get("task")
        true_label = c.get("true_label")
        if not isinstance(task, str):
            continue
        if isinstance(true_label, str):
            if true_label.strip():
                out.add((task, true_label.strip()))
        elif isinstance(true_label, list):
            for lbl in true_label:
                if isinstance(lbl, str) and lbl.strip():
                    out.add((task, lbl.strip()))
    return out


def _pred_classification_pairs(pred: Dict, gold: Dict) -> Set[Tuple[str, str]]:
    """For each gold task, read pred[task] (str or list) and emit (task, label)."""
    out: Set[Tuple[str, str]] = set()
    tasks: Set[str] = set()
    for c in gold.get("classifications") or []:
        if isinstance(c, dict) and isinstance(c.get("task"), str):
            tasks.add(c["task"])
    for task in tasks:
        v = pred.get(task)
        if v is None:
            continue
        if isinstance(v, str):
            if v.strip():
                out.add((task, v.strip()))
        elif isinstance(v, list):
            for item in v:
                if isinstance(item, str) and item.strip():
                    out.add((task, item.strip()))
                elif isinstance(item, dict) and isinstance(item.get("label"), str):
                    out.add((task, item["label"].strip()))
        elif isinstance(v, dict) and isinstance(v.get("label"), str):
            out.add((task, v["label"].strip()))
    return out


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _tally(
    gold: Iterable,
    pred: Iterable,
    tp: Counter,
    fp: Counter,
    fn: Counter,
    key: Callable[[Tuple], str],
) -> None:
    g, p = set(gold), set(pred)
    for item in g & p:
        tp[key(item)] += 1
    for item in p - g:
        fp[key(item)] += 1
    for item in g - p:
        fn[key(item)] += 1


def _pr_f1(tp_n: int, fp_n: int, fn_n: int) -> Tuple[float, float, float]:
    p = tp_n / (tp_n + fp_n) if (tp_n + fp_n) > 0 else 0.0
    r = tp_n / (tp_n + fn_n) if (tp_n + fn_n) > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f


# ---------------------------------------------------------------------------
# Relaxed (partial-overlap) matching
# ---------------------------------------------------------------------------

def _counters() -> Tuple[Counter, Counter, Counter]:
    return Counter(), Counter(), Counter()


def _combine_counters(
    parts: Dict[str, Tuple[Counter, Counter, Counter]],
) -> Tuple[Counter, Counter, Counter]:
    """Sum several ``(tp, fp, fn)`` counter-triples into one.

    Each source's per-label keys are namespaced (``type:``/``trigger:``/``arg:``)
    so the merged report keeps distinct rows and never silently folds an
    event-type row into a same-named trigger row. Micro totals are unaffected.
    """
    tp, fp, fn = Counter(), Counter(), Counter()
    for ns, (t, f, n) in parts.items():
        for src, dst in ((t, tp), (f, fp), (n, fn)):
            for k, v in src.items():
                dst[f"{ns}:{k}"] += v
    return tp, fp, fn


def _normalize(s: str) -> str:
    """Lowercase and collapse whitespace."""
    return " ".join(s.lower().split())


def _overlap(a: str, b: str, stopwords: frozenset = _DEFAULT_STOPWORDS) -> bool:
    """Partial-surface match: substring containment, or a shared non-stopword
    token (length >= 2), so common words like 'the'/'of' don't create matches."""
    na, nb = _normalize(a), _normalize(b)
    if not na or not nb:
        return False
    if na == nb or na in nb or nb in na:
        return True
    ta = {t for t in na.split() if len(t) >= 2 and t not in stopwords}
    tb = {t for t in nb.split() if len(t) >= 2 and t not in stopwords}
    return bool(ta & tb)


def _match_relaxed(
    gold_items,
    pred_items,
    tp: Counter,
    fp: Counter,
    fn: Counter,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
) -> None:
    """One-to-one relaxed match, accumulating per-key TP/FP/FN.

    Each item is ``(discrete, surfaces, key)``: ``discrete`` (type/label parts)
    must match exactly; each ``surfaces`` component need only overlap. Two passes
    guarantee relaxed dominates strict: pass 1 pairs normalized-equal surfaces (a
    superset of the strict exact matches), pass 2 pairs the leftovers by overlap.
    Items with empty ``surfaces`` (e.g. relaxed triggers) match on ``discrete``
    alone. Inputs are pre-sorted by the caller for deterministic greedy order.
    """
    g_used = [False] * len(gold_items)
    p_done = [False] * len(pred_items)

    def run(match) -> None:
        for pi, (pd, ps, pk) in enumerate(pred_items):
            if p_done[pi]:
                continue
            for gi, (gd, gs, _gk) in enumerate(gold_items):
                if g_used[gi] or pd != gd or len(ps) != len(gs):
                    continue
                if all(match(x, y) for x, y in zip(ps, gs)):
                    g_used[gi] = p_done[pi] = True
                    tp[pk] += 1
                    break

    run(lambda x, y: _normalize(x) == _normalize(y))  # exact (normalized) first
    run(lambda x, y: _overlap(x, y, stopwords))       # then partial overlap

    for pi, (_pd, _ps, pk) in enumerate(pred_items):
        if not p_done[pi]:
            fp[pk] += 1
    for gi, (_gd, _gs, gk) in enumerate(gold_items):
        if not g_used[gi]:
            fn[gk] += 1


def _items_entity(s):
    return sorted(((label,), (surface,), label) for label, surface in s)


def _items_relation(s):
    return sorted(((name,), (head, tail), name) for name, head, tail in s)


def _items_classification(s):
    return sorted(((task,), (label,), task) for task, label in s)


def _items_structure(s):
    # Key on (name, field) and match the VALUE loosely: the field is a label, the value
    # is the extracted surface, so relaxed should forgive "Orleans, Ontario" for
    # "the community of Orleans, Ontario" exactly as it does for an entity surface.
    return sorted(((name, field), (value,), f"{name}.{field}") for name, field, value in s)


def _items_event_type(s):
    # event-type presence; no surface, so relaxed collapses to strict
    return sorted(((et,), (), et) for (et,) in s)


def _items_trigger(s):
    # relaxed trigger = event_type exact + trigger surface overlap
    return sorted(((et,), (trigger,), et) for et, trigger in s)


def _events_by_key(
    args: Set[Tuple[str, str, str, Tuple[str, ...]]],
) -> Dict[Tuple[str, Tuple[str, ...]], Set[Tuple[str, str]]]:
    """Group an argument set into events, keyed by ``(event_type, trigger_key)``.

    That pair is already the mention's identity inside the strict key, so it aligns
    predicted events to gold ones WITHOUT introducing a greedy matching step -- which
    would otherwise add exactly the kind of arbitrary tie-breaking that the relaxed
    matcher is already criticised for. The value is the mention's ``(role, entity)`` set.
    """
    events: Dict[Tuple[str, Tuple[str, ...]], Set[Tuple[str, str]]] = {}
    for etype, role, entity, trigger_key in args:
        events.setdefault((etype, trigger_key), set()).add((role, entity))
    return events


def _per_event_scores(
    gold: Set[Tuple[str, str, str, Tuple[str, ...]]],
    pred: Set[Tuple[str, str, str, Tuple[str, ...]]],
) -> Tuple[float, float, int]:
    """(summed Jaccard, summed exact-set hits, event count) over one document.

    Answers a question micro-F1 structurally cannot: how completely is a TYPICAL event
    recovered? Micro pools every argument corpus-wide, so an 8-argument mention counts
    eight times a 1-argument one; here every event counts once.

    The denominator is the UNION of gold and predicted event keys, so a hallucinated
    event scores 0 rather than being invisible -- averaging over gold events alone would
    make inventing events free.

    Jaccard rather than F1 per event is presentational only: for a single event the two
    are monotone transforms, F1 = 2J/(1+J), so nothing is ranked differently by it.
    """
    g_events, p_events = _events_by_key(gold), _events_by_key(pred)
    keys = set(g_events) | set(p_events)
    jaccard = exact = 0.0
    for key in keys:
        g, p = g_events.get(key, set()), p_events.get(key, set())
        union = g | p
        if union:
            jaccard += len(g & p) / len(union)
        exact += float(g == p and bool(g))
    return jaccard, exact, len(keys)


def _items_argument(s):
    # relaxed argument = (event_type, role, entity), dropping the trigger link
    triples = {(et, role, ent) for et, role, ent, _trig in s}
    return sorted(((et, role), (ent,), role) for et, role, ent in triples)


def load_with_overrides(checkpoint_dir, boundary_overrides: Dict[str, Any] = None, map_location=None):
    """Load a checkpoint and apply eval-time ``boundary_head`` overrides to the BUILT model.

    Shared by :func:`evaluate_checkpoint` and the per-language blind test, which loaded its
    own model and had no override path at all -- `eval.py` on a config with both
    `eval_by_language` and boundary-head eval keys died with a TypeError (2026-10-02).
    """
    # Imported here so this module stays importable without a model checkout.
    # AutoExtractor, not GLiNER2: GLiNER2 IS the span class and hardcodes the span
    # head, so loading a boundary checkpoint died on `config.max_width` (a span-only
    # field) AFTER training had fully completed and saved -- losing only the blind
    # test, but marking the whole job failed.
    from gliner2 import AutoExtractor

    model = AutoExtractor.from_pretrained(str(checkpoint_dir), map_location=map_location)
    apply_boundary_overrides(model, boundary_overrides)
    return model


def apply_boundary_overrides(model, boundary_overrides: Dict[str, Any] = None) -> None:
    """Apply eval-time ``boundary_head`` overrides to an already-loaded model, in place."""
    if not boundary_overrides:
        return
    # `from_pretrained` builds boundary_settings from the CHECKPOINT's config inside
    # __init__, so a plain setattr lands too late and is silently dropped. Rebuild the
    # settings and sync the HEAD's own reference, exactly as the training path does.
    # This is what makes decode_mode ("greedy" | "joint") an eval-time switch over ONE
    # trained model, which is the only way the two arms are the same model.
    from gliner2.configuration import BoundaryHeadSettings, validate_boundary_head
    # A PeftModel keeps the extractor underneath. Assigning boundary_settings
    # on the wrapper stores a new attribute there, and the decode path reads
    # self.boundary_settings on the extractor, so the override would print
    # and change nothing.
    target = model
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        base = get_base()
        if base is not None:
            target = base
    merged = dict(getattr(model.config, "boundary_head", None) or {})
    merged.update(boundary_overrides)
    model.config.boundary_head = merged
    if target is not model and target.config is not model.config:
        target.config.boundary_head = merged
    settings = BoundaryHeadSettings(**validate_boundary_head(merged))
    target.boundary_settings = settings
    head = getattr(target, "boundary_head", None)
    if head is not None:
        head.settings = settings
    # Settings DERIVED at construction do not follow the assignments above. The
    # proposer builds its ProposalSettings in __init__ and re-reads its own copy each
    # forward, so without this a candidate_budget / start_top_k override validates,
    # prints, and changes nothing.
    from gliner2.models.boundary.model import resync_derived_settings
    decoder = getattr(target, "record_decoder", None)
    prev_floor = (
        float(decoder.field_min_pair_logit)
        if decoder is not None and hasattr(decoder, "field_min_pair_logit")
        else None
    )
    n_resynced = resync_derived_settings(target, settings)
    # A decode_mode override must not move the field pool. `from_pretrained` leaves
    # the decoder at -inf; copying the settings floor on every override would make
    # `--decode-mode joint` score a different pool from a plain greedy load.
    if (
        prev_floor is not None
        and "record_field_min_pair_logit" not in boundary_overrides
    ):
        decoder.field_min_pair_logit = prev_floor
    print(f"[eval] boundary_head overrides applied: {boundary_overrides}"
          f"  (resynced {n_resynced} proposer(s))")


def evaluate_checkpoint(
    checkpoint_dir,
    test_data,
    batch_size: int = 8,
    threshold: float = 0.5,
    map_location: str = None,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    boundary_overrides: Dict[str, Any] = None,
    full_menu: Any = None,
    menu_negatives: int = 20,
) -> Dict[str, Any]:
    """Load a saved GLiNER2 checkpoint and run :func:`compute_metrics` on a test set.

    Use this for a blind final-test pass after ``trainer.train()`` returns,
    typically pointing at ``out/<run>/best``.

    Args:
        checkpoint_dir: Local path (or HF repo id) of a saved GLiNER2 checkpoint.
        test_data: Anything :class:`ExtractorDataset` accepts (JSONL paths, list
            of records, list of ``InputExample``). Materialised here so callers
            don't have to build the dataset themselves.
        batch_size: Inference batch size.
        threshold: Confidence threshold for prediction.
        map_location: Forwarded to ``AutoExtractor.from_pretrained``.

    Returns:
        Same metric dict as :func:`compute_metrics`, with keys namespaced
        under ``eval_<category>_…``. Empty if the test set has no records
        with usable gold structure.
    """
    from gliner2.training.trainer import ExtractorDataset

    model = load_with_overrides(checkpoint_dir, boundary_overrides, map_location)
    dataset = ExtractorDataset(test_data, shuffle=False, validate=False, expand_argument_coref=False)
    kw = dict(batch_size=batch_size, threshold=threshold, stopwords=stopwords,
              chunk_size=chunk_size, chunk_overlap=chunk_overlap,
              global_decode=global_decode, global_decode_config=global_decode_config)
    metrics = compute_metrics(model, dataset, **kw)
    return add_full_menu(metrics, model, dataset, full_menu, menu_negatives, **kw)


def add_full_menu(metrics, model, dataset, full_menu: Any, menu_negatives: int = 20, **kw) -> Dict[str, Any]:
    """With ``full_menu``, score ``dataset`` a SECOND time with the real taxonomy on the menu and
    add the result to ``metrics`` under ``eval_fullmenu_*`` keys. Never merged into the originals:
    every number this project has published is a gold-menu number, and silently changing what a
    key means would invalidate every comparison against them. ``kw`` is compute_metrics' decode."""
    if not full_menu or metrics is None:
        return metrics
    menu = full_menu if isinstance(full_menu, dict) else (
        getattr(model.config, "default_schema", None) or {})
    if menu:
        wide = compute_metrics(model, dataset, full_menu=menu, menu_negatives=menu_negatives,
                               report=False, **kw) or {}
        metrics.update({k.replace("eval_", "eval_fullmenu_", 1): v for k, v in wide.items()})
        metrics["fullmenu_sizes"] = {
            # The DOSE matters as much as the pool. Training injects
            # negative_labels_per_dim (1 per dimension on eb16); the gold menu offers 0
            # and this pass offers `menu_negatives` per dimension. All three are
            # different operating points, so record which one produced these keys.
            "menu_negatives": menu_negatives,
            "entities": len(menu.get("entities") or []),
            "events": len(menu.get("events") or {}),
            "relations": len(menu.get("relations") or []),
        }
    return metrics


DEFAULT_THRESHOLD_GRID: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)

# The three combined-event rows ("event") double-count event_type/trigger/
# argument, so they're excluded here -- each category should contribute once.
_SWEEP_CATEGORIES = (
    "entity", "relation", "classification", "structure",
    "event_type", "event_trigger", "event_argument",
)


# One decode head per threshold. ``event_argument`` is decoupled onto its own
# ``per_head_thresholds['event_argument']`` pass conditioned on ``per_head['event']``,
# so coupled argument recall at high thresholds cannot drag down the Stage-A trigger gate.
HEAD_CATEGORIES: Dict[str, Tuple[str, ...]] = {
    "entity": ("entity",), "relation": ("relation",), "classification": ("classification",),
    "structure": ("structure",), "event": ("event_type", "event_trigger"),
}
# The prediction key each span head writes; classification tasks and structures are keyed by their own names.
_HEAD_KEYS = {"entity": "entities", "relation": "relation_extraction", "event": "event_extraction"}


def _selection_score(metrics: Dict[str, Any], regime: str = "strict",
                     categories: Tuple[str, ...] = _SWEEP_CATEGORIES) -> float:
    """Support-weighted average micro-F1 across whatever ``categories`` are present.

    Weighting by support means a large, genuinely threshold-sensitive category
    (e.g. entities) drives the choice, while a small category can't swing the
    pick by an unweighted vote -- relevant here because not every category
    responds to the threshold the same way (see ``sweep_thresholds``).
    """
    total_support = 0
    weighted = 0.0
    for category in categories:
        support = metrics.get(f"eval_{category}_{regime}_support")
        f1 = metrics.get(f"eval_{category}_{regime}_micro_f1")
        if support and f1 is not None:
            weighted += f1 * support
            total_support += support
    return weighted / total_support if total_support else 0.0


def sweep_thresholds(
    model,
    eval_dataset,
    thresholds: Iterable[float] = DEFAULT_THRESHOLD_GRID,
    batch_size: int = 8,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    menus: Optional[List[Dict]] = None,
) -> Tuple[float, Dict[str, Any], Dict[float, Dict[str, Any]]]:
    """Score ``eval_dataset`` at each candidate threshold; return the best. ``menus`` as in
    :func:`compute_metrics` -- the menu the threshold is calibrated under (MENU_SPEC.md).

    "Best" maximizes a support-weighted average of strict micro-F1 across
    whichever categories are present (see ``_selection_score``).

    Each candidate re-runs the full model over ``eval_dataset`` (extraction
    is not threshold-cached), so keep the grid small -- this is a one-time
    post-training calibration step, not a fine search.

    Calibration raises the *measured* F1 by finding a better decision
    threshold; it does not make the underlying model stronger. It also only
    helps categories whose decode is threshold-filtered in the first place --
    a category whose instance count is set by ``count_pred`` (see
    ``Extractor.compute_struct_loss`` in ``gliner2/model.py``) is far less
    threshold-sensitive and may barely move regardless of the value chosen.

    Args:
        model: A loaded GLiNER2 model.
        eval_dataset: A pre-built ``ExtractorDataset`` (or anything
            ``compute_metrics`` accepts), evaluated once per candidate.
        thresholds: Candidate threshold values.
        batch_size: Forwarded to ``compute_metrics``.
        stopwords: Forwarded to ``compute_metrics``.

    Returns:
        ``(best_threshold, best_threshold's metrics dict, {threshold: metrics}
        for every candidate)``.
    """
    results: Dict[float, Dict[str, Any]] = {}
    for t in thresholds:
        results[t] = compute_metrics(
            model, eval_dataset, batch_size=batch_size, threshold=t, stopwords=stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config, menus=menus,
        ) or {}

    best_threshold = max(results, key=lambda t: _selection_score(results[t]))
    return best_threshold, results[best_threshold], results


def pick_per_head_thresholds(by_threshold: Dict[float, Dict[str, Any]], global_threshold: float) -> Dict[str, float]:
    """One threshold per decode head (:data:`HEAD_CATEGORIES`) from a sweep already run.

    A head moves off ``global_threshold`` only when some grid value scores its own categories'
    support-weighted strict micro-F1 STRICTLY higher than the global threshold does; a tie keeps
    the global pick, so a head is never read at a different operating point for zero measured
    gain (classification is argmax over the menu and never reads the decode threshold, so it is
    flat across the grid and always stays). Heads with no support are left out.
    """
    assert global_threshold in by_threshold, f"global threshold {global_threshold} is not on the swept grid"
    picks: Dict[str, float] = {}
    for head, cats in HEAD_CATEGORIES.items():
        scores = {t: _selection_score(m, categories=cats) for t, m in by_threshold.items()}
        if not any(m.get(f"eval_{c}_strict_support") for m in by_threshold.values() for c in cats):
            continue
        best = max(scores, key=scores.get)
        picks[head] = best if scores[best] > scores[global_threshold] else global_threshold
    return picks


def per_head_report(by_threshold: Dict[float, Dict[str, Any]], picks: Dict[str, float],
                    global_threshold: float) -> Dict[str, Dict[str, Any]]:
    """Per head: its pick, its score at that pick and at the global threshold, and whether it was flat."""
    out = {}
    for head, t in picks.items():
        cats = HEAD_CATEGORIES.get(head, (head,))
        scores = {u: _selection_score(m, categories=cats) for u, m in by_threshold.items()}
        out[head] = {"threshold": t, "f1_at_own": round(scores[t], 4), "f1_at_global": round(scores[global_threshold], 4),
                     "flat": len(set(scores.values())) == 1}
    return out


def splice_heads(gold: Dict, pred_by_threshold: Dict[float, Dict], thresholds: Dict[str, float], default: float) -> Dict:
    """One record's prediction assembled head by head from decodes at several thresholds.

    Entities, relations and events come from the run at their head's threshold; each gold
    classification task from the classification run; every remaining top-level key (the
    structures, named by the schema) from the structure run.
    """
    run = lambda head: pred_by_threshold[thresholds.get(head, default)]
    tasks = {c["task"] for c in gold.get("classifications") or [] if isinstance(c, dict) and isinstance(c.get("task"), str)}
    out = {k: v for k, v in run("structure").items() if k not in _HEAD_KEYS.values() and k not in tasks}
    for head, key in _HEAD_KEYS.items():
        if key in run(head):
            out[key] = run(head)[key]
    for task in tasks:
        if task in run("classification"):
            out[task] = run("classification")[task]
    return out


def sweep_event_argument_threshold(
    model,
    eval_dataset,
    event_threshold: float,
    base_per_head: Dict[str, float],
    thresholds: Iterable[float] = DEFAULT_THRESHOLD_GRID,
    *,
    batch_size: int = 8,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    menus: Optional[List[Dict]] = None,
    coupled_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[float, Dict[float, Dict[str, Any]]]:
    """Sweep ``per_head_thresholds['event_argument']`` holding event triggers at ``event_threshold``.

    Moves off ``event_threshold`` only when another grid point scores strictly higher
    ``eval_event_argument_strict_micro_f1``; ties keep ``event_threshold``.
    """
    grid = list(thresholds)
    if event_threshold not in grid:
        grid.append(event_threshold)
    results: Dict[float, Dict[str, Any]] = {}
    for t in grid:
        if t == event_threshold and coupled_metrics is not None:
            results[t] = coupled_metrics
            continue
        ph = dict(base_per_head)
        ph["event"] = float(event_threshold)
        ph["event_argument"] = float(t)
        results[t] = compute_metrics(
            model, eval_dataset, batch_size=batch_size, threshold=event_threshold,
            stopwords=stopwords, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            menus=menus, per_head_thresholds=ph, report=False,
        ) or {}
    scores = {t: _selection_score(m, categories=("event_argument",)) for t, m in results.items()}
    best = max(scores, key=scores.get)
    chosen = best if scores[best] > scores[event_threshold] else event_threshold
    return chosen, results


def sweep_min_field_pair_logit(
    model,
    eval_dataset,
    candidates: Iterable[float],
    *,
    threshold: float = 0.5,
    per_head: Optional[Dict[str, float]] = None,
    baseline_metrics: Optional[Dict[str, Any]] = None,
    batch_size: int = 8,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    menus: Optional[List[Dict]] = None,
) -> Tuple[float, Dict[float, Dict[str, Any]]]:
    """Sweep ``boundary_head.record_field_min_pair_logit`` on validation holding thresholds fixed.

    Moves off the model's current ``record_field_min_pair_logit`` only on strict
    ``eval_event_argument_strict_micro_f1`` improvement; restores the original setting on exit.
    """
    bh_settings = getattr(model, "boundary_settings", None)
    orig_val = float(getattr(bh_settings, "record_field_min_pair_logit", -10.0))
    decoder = getattr(model, "record_decoder", None)
    orig_decoder_floor = (
        float(decoder.field_min_pair_logit)
        if decoder is not None and hasattr(decoder, "field_min_pair_logit")
        else None
    )

    def _same_floor(a: float, b: float) -> bool:
        return a == b or (math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-9)

    grid: List[float] = []
    for raw_v in candidates:
        fv = float(raw_v)
        if not any(_same_floor(fv, existing) for existing in grid):
            grid.append(fv)
    if not any(_same_floor(orig_val, existing) for existing in grid):
        grid.append(orig_val)
    orig_key = next(existing for existing in grid if _same_floor(orig_val, existing))

    baseline_matches_decoder = (
        orig_decoder_floor is None or _same_floor(orig_decoder_floor, orig_val)
    )
    results: Dict[float, Dict[str, Any]] = {}
    try:
        for val in grid:
            if _same_floor(val, orig_val) and baseline_metrics is not None and baseline_matches_decoder:
                results[val] = baseline_metrics
                continue
            apply_boundary_overrides(model, {"record_field_min_pair_logit": float(val)})
            results[val] = compute_metrics(
                model, eval_dataset, batch_size=batch_size, threshold=threshold,
                stopwords=stopwords, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                global_decode=global_decode, global_decode_config=global_decode_config,
                menus=menus, per_head_thresholds=per_head, report=False,
            ) or {}
    finally:
        if bh_settings is not None:
            apply_boundary_overrides(model, {"record_field_min_pair_logit": orig_val})
        if orig_decoder_floor is not None:
            decoder.field_min_pair_logit = orig_decoder_floor

    scores = {v: _selection_score(m, categories=("event_argument",)) for v, m in results.items()}
    best = max(scores, key=scores.get)
    chosen = best if scores[best] > scores[orig_key] else orig_key
    return chosen, results


def _splice_dataset_predictions(
    model,
    eval_dataset,
    thresholds: Dict[str, float],
    default: float,
    batch_size: int = 8,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
) -> Tuple[List[Dict], List[Dict], List[int]]:
    """Return ``(golds, spliced_preds, kept_dataset_indices)`` across distinct head thresholds."""
    kept_indices: List[int] = []
    has_clusters = False
    for i in range(len(eval_dataset)):
        text, output = _eval_item(eval_dataset, i)
        if isinstance(text, str) and isinstance(output, dict) and _schema_from_gold(output):
            kept_indices.append(i)
            has_clusters |= bool(output.get("_coref_clusters"))
    separate_args = "event_argument" in thresholds and thresholds["event_argument"] != thresholds.get("event", default)
    document_mode = getattr(getattr(model, "config", None), "ace_document", False)
    if document_mode or separate_args or (has_clusters and _coref_readout_enabled(model, eval_dataset)):
        # MentionLink candidates span entity and event heads. Like decoupled trigger/argument
        # thresholds, they need a single native decode, not clusters from the structure run.
        golds, merged = _predict(
            model, eval_dataset, batch_size, default, None, 0,
            chunk_size, chunk_overlap, global_decode, global_decode_config, None,
            per_head_thresholds=thresholds,
        )
        if not golds:
            return [], [], []
        assert len(kept_indices) == len(golds), "kept dataset indices drifted from _predict filter"
        return golds, merged, kept_indices
    values = sorted(set(thresholds.values()) | {default})
    runs = {t: _predict(model, eval_dataset, batch_size, t, None, 0, chunk_size, chunk_overlap,
                        global_decode, global_decode_config, None) for t in values}
    golds = runs[default][0]
    if not golds:
        return [], [], []
    assert len(kept_indices) == len(golds), "kept dataset indices drifted from _predict filter"
    assert all(len(preds) == len(golds) for _, preds in runs.values()), "per-head decodes disagree on the record set"
    merged = [splice_heads(gold, {t: runs[t][1][i] for t in values}, thresholds, default) for i, gold in enumerate(golds)]
    return golds, merged, kept_indices


def compute_metrics_per_head(
    model,
    eval_dataset,
    thresholds: Dict[str, float],
    default: float,
    batch_size: int = 8,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    report: bool = True,
) -> Dict[str, Any]:
    """:func:`compute_metrics` with ONE threshold per decode head (``thresholds``, see
    :func:`pick_per_head_thresholds`); heads it does not name decode at ``default``.

    Independent heads are spliced from one decode per distinct value (:func:`splice_heads`).
    Coupled heads (MentionLink, separate argument threshold) decode together in the engine.
    The thresholds are stamped in as ``per_head_thresholds``.
    """
    golds, merged, _ = _splice_dataset_predictions(
        model, eval_dataset, thresholds, default,
        batch_size=batch_size, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        global_decode=global_decode, global_decode_config=global_decode_config,
    )
    if not golds:
        return {}
    metrics = score_predictions(golds, merged, stopwords=stopwords, report=report)
    metrics["per_head_thresholds"] = dict(thresholds)
    return metrics


def make_sweeping_compute_metrics(
    metric_key: str,
    thresholds: Iterable[float] = DEFAULT_THRESHOLD_GRID,
    greater_is_better: bool = True,
    batch_size: int = 8,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    selection_schema: Optional[Dict] = None,
) -> Callable[[Any, Any], Dict[str, Any]]:
    """A ``compute_metrics`` hook that sweeps the decision threshold each eval.

    Returns the metrics at the threshold that optimizes ``metric_key`` (max when
    ``greater_is_better`` else min), and raises if ``metric_key`` was never
    computed -- defaulting it to 0.0 scored every threshold identically and made
    the sweep silently pick the first grid point. This is the fix for checkpoint selection
    when the loss shifts the score distribution -- e.g. ``bce_posweight`` up-
    weights positives so a fixed 0.5 threshold over-fires and ``metric_for_best``
    at 0.5 collapses to near-zero noise for every epoch, making the saved "best"
    effectively random. Selecting at each epoch's own best threshold matches the
    operating point we actually deploy (the end-of-run sweep). The chosen
    threshold is stamped into the returned dict as ``eval_chosen_threshold``.

    ``selection_schema`` fixes the same menu for every document and grid point.
    Cost: one full eval pass per grid point, per epoch.
    """
    grid = tuple(thresholds)

    def _hook(model, eval_dataset) -> Dict[str, Any]:
        menus = [selection_schema] * len(eval_dataset) if selection_schema is not None else None
        by_t = {
            t: compute_metrics(
                model, eval_dataset, batch_size=batch_size, threshold=t,
                stopwords=stopwords, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                global_decode=global_decode, global_decode_config=global_decode_config,
                report=False, menus=menus,
            ) or {}
            for t in grid
        }
        for t, m in by_t.items():
            if metric_key not in m:
                raise ValueError(
                    f"metric_key={metric_key!r} is absent from the metrics at "
                    f"threshold {t}; available keys: {sorted(m)}"
                )
        score = lambda t: by_t[t][metric_key]
        best_t = (max if greater_is_better else min)(grid, key=score)
        best = dict(by_t[best_t])
        best["eval_chosen_threshold"] = best_t
        print(f"\n[eval sweep] {metric_key}={score(best_t):.4f} at threshold={best_t}  "
              f"(grid {list(grid)}; per-epoch checkpoint selection)", flush=True)
        _print_micro_report(best, label=f"swept@{best_t}")
        return best

    return _hook


# Small default grid for the global-decode config sweep. The decoder is
# model-free post-processing over windowed candidates, so it only moves the
# event metrics -- _selection_score (support-weighted strict micro-F1) argmaxes
# on those because every non-event category is byte-identical across configs.
DEFAULT_DECODE_CONFLICT_GRID: Tuple[float, ...] = (0.0, 0.5, 1.0)
DEFAULT_DECODE_TRIGGER_CONF_GRID: Tuple[float, ...] = (0.0, 0.2, 0.4)


def default_global_decode_grid(
    trigger_iou: float = 0.5,
    single_filler_roles: frozenset = frozenset(),
    beam_width: int = 8,
    conflict_penalties: Iterable[float] = DEFAULT_DECODE_CONFLICT_GRID,
    min_trigger_confs: Iterable[float] = DEFAULT_DECODE_TRIGGER_CONF_GRID,
) -> List[Any]:
    """Candidate ``GlobalDecodeConfig``s: the cross product of ``conflict_penalty``
    and ``min_trigger_conf``, holding the clustering/cardinality knobs fixed."""
    from gliner2.inference.global_decode import GlobalDecodeConfig
    return [
        GlobalDecodeConfig(
            trigger_iou=trigger_iou, beam_width=beam_width,
            conflict_penalty=cp, min_trigger_conf=mtc,
            single_filler_roles=single_filler_roles,
        )
        for cp in conflict_penalties
        for mtc in min_trigger_confs
    ]


def sweep_global_decode(
    model,
    eval_dataset,
    configs: Iterable[Any] = None,
    threshold: float = 0.5,
    batch_size: int = 8,
    stopwords: frozenset = _DEFAULT_STOPWORDS,
    chunk_size: int = None,
    chunk_overlap: int = 128,
) -> Tuple[Any, Dict[str, Any], List[Tuple[Any, Dict[str, Any]]]]:
    """Fit the global decoder's ``GlobalDecodeConfig`` on the validation set.

    Scores ``eval_dataset`` under each candidate config (global decode on,
    windowed) and returns the one maximizing ``_selection_score`` -- the
    "learned-lite" answer to the paper's heuristic-weights limitation: fit the
    decoder's knobs on held-out data, exactly as ``sweep_thresholds`` fits the
    decision threshold. It does not retrain the model; it only re-selects the
    post-hoc decode config.

    Like ``sweep_thresholds``, each candidate re-runs the full windowed model
    over ``eval_dataset`` (the decoder is model-free, but extraction is not
    cached here), so keep the grid small -- a one-time calibration. Requires
    ``chunk_size`` (global decode is only defined on windowed eval).

    Returns ``(best_config, best_config's metrics, [(config, metrics), ...])``.
    """
    if chunk_size is None:
        raise ValueError("sweep_global_decode requires chunk_size (windowed eval)")
    candidates = list(configs) if configs is not None else default_global_decode_grid()
    scored: List[Tuple[Any, Dict[str, Any]]] = []
    for cfg in candidates:
        metrics = compute_metrics(
            model, eval_dataset, batch_size=batch_size, threshold=threshold,
            stopwords=stopwords, chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=True, global_decode_config=cfg,
        ) or {}
        scored.append((cfg, metrics))

    best_cfg, best_metrics = max(scored, key=lambda cm: _selection_score(cm[1]))
    return best_cfg, best_metrics, scored


# Class-weighting schemes from Harbecke, Chen, Hennig and Alt (2022), "Why only
# Micro-F1? Class Weighting of Measures for Relation Classification", NLP Power!
# https://aclanthology.org/2022.nlppower-1.4/ -- Table 2.
#
# Micro and macro are the two ends of a spectrum, not a choice of two: micro pools
# instances and ignores class membership, macro weights every class equally however
# rare. Between them sit weightings that are monotonic in class size but degressive
# (a class twice as large gets more weight, but less than twice as much). Reporting
# the spectrum shows whether a model is good everywhere or only where the mass is --
# which a single averaged number cannot.
_WEIGHT_SCHEMES = {
    # w_i = n_i. The instance-proportional extreme; tracks micro closely.
    "weighted": lambda n, total: float(n),
    # w_i = n_i ** (3/4), from Cao et al. (2019)'s n^(-1/4) margin term carried into
    # weighting as n^(-1/4) * n. "Dodrans" is Latin for three-quarters.
    "dodrans": lambda n, total: float(n) ** 0.75,
    # w_i proportional to that class's term in the Shannon entropy of the label
    # distribution, which lifts classes that are hard to predict from frequency alone.
    "entropy": lambda n, total: -n * log2(n / total),
}


def _class_weighted_averages(per_label):
    """{scheme: (precision, recall, f1)} for each weighting in _WEIGHT_SCHEMES.

    Weights are computed over classes with POSITIVE GOLD SUPPORT (n_i > 0) and
    normalised to sum to 1, so the reported figure is the paper's sum(w_i * s_i).
    A label present only as false positives has n_i = 0 and no weight -- it is
    still charged against micro, and against macro, which counts every label.
    """
    rows = [(p, r, f, s) for _lbl, p, r, f, s in per_label if s > 0]
    total = sum(s for *_m, s in rows)
    out: Dict[str, Tuple[float, float, float]] = {}
    if not rows or total <= 0:
        return out
    for name, weight_of in _WEIGHT_SCHEMES.items():
        weights = [weight_of(s, total) for *_m, s in rows]
        z = sum(weights)
        # Entropy degenerates to all-zero when one class holds every instance
        # (log2(1) = 0). There is nothing to average across; leave it unreported
        # rather than emit a fabricated number.
        if z <= 0:
            continue
        out[name] = tuple(
            sum(w * row[i] for w, row in zip(weights, rows)) / z for i in range(3)
        )
    return out


def _finalize(prefix: str, regime: str, tp: Counter, fp: Counter, fn: Counter) -> Dict[str, Any]:
    labels = sorted(set(tp) | set(fp) | set(fn))
    if not labels:
        return {}

    total_tp = sum(tp.values())
    total_fp = sum(fp.values())
    total_fn = sum(fn.values())
    micro_p, micro_r, micro_f = _pr_f1(total_tp, total_fp, total_fn)

    per_label = []
    macro_p_sum = macro_r_sum = macro_f_sum = 0.0
    for lbl in labels:
        p, r, f = _pr_f1(tp[lbl], fp[lbl], fn[lbl])
        support = tp[lbl] + fn[lbl]
        per_label.append((lbl, p, r, f, support))
        macro_p_sum += p
        macro_r_sum += r
        macro_f_sum += f
    n = len(labels)
    macro_p = macro_p_sum / n
    macro_r = macro_r_sum / n
    macro_f = macro_f_sum / n

    lines = []
    lines.append(f"{'label':<40} {'precision':>10} {'recall':>10} {'f1':>10} {'support':>10}")
    lines.append("-" * 82)
    for lbl, p, r, f, sup in per_label:
        display = lbl if len(lbl) <= 40 else lbl[:38] + ".."
        lines.append(f"{display:<40} {p:>10.4f} {r:>10.4f} {f:>10.4f} {sup:>10d}")
    lines.append("-" * 82)
    overall_support = total_tp + total_fn
    lines.append(f"{'micro avg':<40} {micro_p:>10.4f} {micro_r:>10.4f} {micro_f:>10.4f} {overall_support:>10d}")
    weighted_schemes = _class_weighted_averages(per_label)
    for name in ("weighted", "dodrans", "entropy"):
        if name in weighted_schemes:
            wp, wr, wf = weighted_schemes[name]
            lines.append(f"{name + ' avg':<40} {wp:>10.4f} {wr:>10.4f} {wf:>10.4f} "
                         f"{overall_support:>10d}")
    lines.append(f"{'macro avg':<40} {macro_p:>10.4f} {macro_r:>10.4f} {macro_f:>10.4f} {overall_support:>10d}")
    report = "\n".join(lines)

    return {
        f"eval_{prefix}_{regime}_micro_precision": micro_p,
        f"eval_{prefix}_{regime}_micro_recall": micro_r,
        f"eval_{prefix}_{regime}_micro_f1": micro_f,
        f"eval_{prefix}_{regime}_macro_precision": macro_p,
        f"eval_{prefix}_{regime}_macro_recall": macro_r,
        f"eval_{prefix}_{regime}_macro_f1": macro_f,
        f"eval_{prefix}_{regime}_support": overall_support,
        **{f"eval_{prefix}_{regime}_{name}_{metric}": value
           for name, scores in weighted_schemes.items()
           for metric, value in zip(("precision", "recall", "f1"), scores)},
        f"eval_{prefix}_{regime}_classification_report": report,
    }


# ---------------------------------------------------------------------------
# Fine-grained labeled-span error analysis (Ortmann 2022, "Fine-Grained Error
# Analysis and Fair Evaluation of Labeled Spans", LREC).
#
# Additive diagnostic for entities and event spans (triggers, arguments).
# Strict/relaxed double-penalize a near-miss -- a right-span/wrong-label or
# right-label/wrong-boundary span becomes one FP AND one FN. This classifies
# each span into one typed error counted once, tracks which labels get swapped
# (confusions), and reports a "fair" P/R/F1 that charges a near-miss once rather
# than twice, on the reference tool's default weights (the paper's Eq. 6/7).
# Fair is a selectable regime (eval_<cat>_fair_micro_f1) and is what
# the event A/B configs select on; strict/relaxed are untouched and still
# reported, so a run is comparable against strict-scored literature.
#
# Surface approximation: gold spans carry no offsets, so positional boundary
# sub-types are impossible; substring containment is the only signal (BES/BEL/
# BEO). Counts are over distinct (label, surface) pairs, not mentions.
# ---------------------------------------------------------------------------

_SPAN_ERROR_TYPES = ("COR", "LE", "BES", "BEL", "BEO", "LBE", "FP", "FN")


def _boundary_subtype(pred_surface: str, gold_surface: str) -> str:
    """Classify a same-label, non-exact surface overlap into a boundary error:
    BES (system smaller: pred ⊂ gold), BEL (system larger: gold ⊂ pred), or
    BEO (overlap with no containment)."""
    np_, ng = _normalize(pred_surface), _normalize(gold_surface)
    if np_ in ng:
        return "BES"
    if ng in np_:
        return "BEL"
    return "BEO"


def _classify_span_errors(
    gold: Set[Tuple[str, str]],
    pred: Set[Tuple[str, str]],
    stopwords: frozenset = _DEFAULT_STOPWORDS,
) -> Tuple[Counter, Counter]:
    """Match predicted vs gold labeled spans across labels, one-to-one, tagging
    each pairing with a single typed error (Ortmann 2022). Returns
    ``(error_type_counts, confusion_counts)`` where confusion_counts is keyed by
    ``(gold_label, pred_label)`` for the label-swap errors (LE, LBE).

    Works for any ``{(label, surface)}`` set -- entities (label = entity type),
    event triggers (label = event type), or event arguments (label = role).

    Greedy priority so each annotation is counted once: COR (exact) first, then
    LE (right span, wrong label), then BE (right label, boundary off), then LBE
    (both off); unmatched predictions are FP and unmatched gold FN. The priority
    order is our adaptation. Given the fixed order and sorted inputs the result
    is deterministic. Relabeling an already-matched pair does not move the fair
    score (equal weights), but because the match is greedy, in rare records
    where one prediction overlaps several gold spans the order can change which
    pairs match -- and thus the counts.
    """
    gold_items = sorted(gold)
    pred_items = sorted(pred)
    g_used = [False] * len(gold_items)
    p_used = [False] * len(pred_items)
    counts: Counter = Counter()
    confusions: Counter = Counter()

    def run(pick: Callable[[str, str, str, str], str]) -> None:
        for pi, (pl, ps) in enumerate(pred_items):
            if p_used[pi]:
                continue
            for gi, (gl, gs) in enumerate(gold_items):
                if g_used[gi]:
                    continue
                etype = pick(pl, ps, gl, gs)
                if etype:
                    g_used[gi] = p_used[pi] = True
                    counts[etype] += 1
                    if etype in ("LE", "LBE"):
                        confusions[(gl, pl)] += 1
                    break

    run(lambda pl, ps, gl, gs: "COR" if pl == gl and _normalize(ps) == _normalize(gs) else "")
    run(lambda pl, ps, gl, gs: "LE" if pl != gl and _normalize(ps) == _normalize(gs) else "")
    run(lambda pl, ps, gl, gs: _boundary_subtype(ps, gs)
        if pl == gl and _overlap(ps, gs, stopwords) else "")
    run(lambda pl, ps, gl, gs: "LBE" if pl != gl and _overlap(ps, gs, stopwords) else "")

    counts["FP"] += sum(1 for used in p_used if not used)
    counts["FN"] += sum(1 for used in g_used if not used)
    return counts, confusions


def _finalize_span_errors(prefix: str, counts: Counter, confusions: Counter) -> Dict[str, Any]:
    """Turn typed span-error counts into diagnostic keys plus a report.

    Fair P/R/F1 uses the reference FairEval tool's default weights, which are the
    paper's Eq. 6/7 rather than its plainer Eq. 5. A near-miss is charged once
    instead of the two errors strict/relaxed charge, and a boundary error also
    earns partial TP credit because the system did find the span:

        LE  = 0.5 FP + 0.5 FN          (right span, wrong label -- no credit)
        LBE = 0.5 FP + 0.5 FN          (both wrong -- no credit)
        BES = 0.5 TP + 0.5 FN          (system span smaller: a recall miss)
        BEL = 0.5 TP + 0.5 FP          (system span larger: a precision miss)
        BEO = 0.5 TP + 0.25 FP + 0.25 FN

    Unlike Eq. 5 these weights move F1, not just P and R, because they add TP
    mass. Note the consequence for the surface approximation documented above:
    the BES/BEL/BEO split is inferred from substring containment, not offsets,
    and under these weights that split now changes the score (BES costs recall
    only, BEL precision only), where under Eq. 5 all three weighed the same.

    Emitted under the ``fair`` regime (``eval_<prefix>_fair_micro_*``), which the
    event A/B configs select on.
    """
    cor = counts.get("COR", 0)
    le = counts.get("LE", 0) + counts.get("LBE", 0)
    bes, bel, beo = (counts.get(t, 0) for t in ("BES", "BEL", "BEO"))
    tp = cor + 0.5 * (bes + bel + beo)
    fp = counts.get("FP", 0) + 0.5 * le + 0.5 * bel + 0.25 * beo
    fn = counts.get("FN", 0) + 0.5 * le + 0.5 * bes + 0.25 * beo
    fair_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fair_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fair_f = 2 * fair_p * fair_r / (fair_p + fair_r) if (fair_p + fair_r) > 0 else 0.0
    # Total gold spans: every near-miss consumed one gold annotation.
    support = cor + le + bes + bel + beo + counts.get("FN", 0)

    lines = [f"{prefix} error analysis (Ortmann 2022, fair evaluation)"]
    lines.append(f"{'type':<8} {'count':>8}")
    lines.append("-" * 17)
    for t in _SPAN_ERROR_TYPES:
        lines.append(f"{t:<8} {counts.get(t, 0):>8d}")
    lines.append("-" * 17)
    lines.append(f"fair P / R / F1: {fair_p:.4f} / {fair_r:.4f} / {fair_f:.4f}")
    if confusions:
        lines.append("")
        lines.append("label confusions (gold -> pred):")
        for (gl, pl), n in sorted(confusions.items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  {gl} -> {pl}: {n}")
    report = "\n".join(lines)

    out: Dict[str, Any] = {f"eval_{prefix}_error_{t}": counts.get(t, 0) for t in _SPAN_ERROR_TYPES}
    out[f"eval_{prefix}_fair_micro_precision"] = fair_p
    out[f"eval_{prefix}_fair_micro_recall"] = fair_r
    out[f"eval_{prefix}_fair_micro_f1"] = fair_f
    out[f"eval_{prefix}_fair_support"] = support
    out[f"eval_{prefix}_error_report"] = report
    return out
