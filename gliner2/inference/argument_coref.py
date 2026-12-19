"""Connect a predicted event argument to a predicted coreference cluster by span.

Supports both ``strict`` (exact ``[start, end)`` equality) and ``relaxed`` (exact first,
then character-overlap fallback when unambiguous) matching, as well as configurable
propagation modes (``all``, ``canonical``, ``gated``, ``none``).

Gold ``coref_clusters`` are not an input. They are only the reference for
:func:`score_argument_clusters`, and a document that has none is left out of that
score.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from gliner2.inference.entity_coref import AR_PRONOUNS, PRONOUNS, ZH_PRONOUNS

Span = Tuple[int, int]
Member = Tuple[str, str, Span]
RoleScoreMap = Dict[Tuple[str, Span, str, Span], float]


def attach_argument_clusters(
    pred: Dict[str, Any],
    *,
    match_mode: str = "strict",
    copy_mode: str = "all",
    min_member_score: float = 0.0,
    role_scores: Optional[RoleScoreMap] = None,
    include_canonical: bool = False,
) -> Dict[str, int]:
    """Write ``coref_cluster`` and copy the cluster's mentions onto the event.

    Args:
        pred: Prediction dict with ``event_extraction`` and ``coref_clusters``.
        match_mode: ``"strict"`` (exact ``[start, end)`` match) or ``"relaxed"``
            (exact first, then unambiguous character-overlap fallback).
        copy_mode:
            * ``"all"`` — copy all mentions of the matched cluster onto the role (default).
            * ``"canonical"`` — when the matched argument is a pronoun, copy only the
              longest non-pronoun mention of the cluster.
            * ``"gated"`` — copy only cluster mentions whose ``role_scores`` probability
              meets ``min_member_score``.
            * ``"none"`` — record ``coref_cluster`` on the matched argument without
              appending extra mentions.
        min_member_score: Minimum assignment probability for ``copy_mode="gated"``.
        role_scores: Optional ``{(event_type, trigger_span, role, cand_span): prob}`` map
            from ``RecordHead`` ( defaults to ``pred.get("_role_candidate_scores")``).

    Returns:
        ``{"linked": int, "ambiguous": int, "none": int}`` describing the arguments
        present at the start of the call. A second call does not append those mentions again.
    """
    if match_mode not in ("strict", "relaxed"):
        raise ValueError(f"unknown match_mode {match_mode!r}; expected 'strict' or 'relaxed'")
    if copy_mode not in ("all", "canonical", "gated", "none"):
        raise ValueError(
            f"unknown copy_mode {copy_mode!r}; expected 'all', 'canonical', 'gated', or 'none'"
        )
    counts = {"linked": 0, "ambiguous": 0, "none": 0}
    if not isinstance(pred, dict):
        return counts
    if role_scores is None:
        raw_scores = pred.get("_role_candidate_scores")
        if isinstance(raw_scores, dict):
            role_scores = raw_scores
    clusters = _clusters(pred)
    block = pred.get("event_extraction")
    if not isinstance(block, dict):
        return counts
    for etype, mentions in block.items():
        if not isinstance(mentions, list):
            continue
        for event in mentions:
            if not isinstance(event, dict):
                continue
            arguments = event.get("arguments")
            if not isinstance(arguments, list):
                continue
            trig_span = _first_trigger_span(event.get("triggers"))
            originals = [
                arg for arg in arguments
                if isinstance(arg, dict) and not arg.get("_copied_from_cluster")
            ]
            # Remove any previously copied cluster mentions so a second call is idempotent.
            if len(originals) != len(arguments):
                arguments[:] = originals
            present: Set[Tuple[str, Span]] = set()
            for arg in originals:
                span = _entity_span(arg.get("entity"))
                role = arg.get("role")
                if span is not None and isinstance(role, str) and role.strip():
                    present.add((role.strip(), span))
            for arg in originals:
                arg.pop("coref_cluster", None)
                arg.pop("coref_match", None)
                arg.pop("canonical_mention", None)
                span = _entity_span(arg.get("entity"))
                hits, matched_how = (
                    _hits_with_mode(span, clusters, match_mode)
                    if span is not None else ([], None)
                )
                if len(hits) == 1:
                    index = hits[0]
                    arg["coref_cluster"] = index
                    if match_mode == "relaxed" and matched_how is not None:
                        arg["coref_match"] = matched_how
                    if include_canonical:
                        canon_span, canon_text = _canonical_mention(clusters[index])
                        if canon_span is not None and canon_text is not None:
                            arg["canonical_mention"] = {
                                "text": canon_text,
                                "start": canon_span[0],
                                "end": canon_span[1],
                            }
                    counts["linked"] += 1
                    role = arg.get("role")
                    if isinstance(role, str) and role.strip() and copy_mode != "none":
                        _copy_members(
                            arguments,
                            role.strip(),
                            clusters[index],
                            index,
                            present,
                            copy_mode=copy_mode,
                            source_surface=_surface(arg.get("entity")),
                            etype=str(etype).strip(),
                            trig_span=trig_span,
                            min_member_score=min_member_score,
                            role_scores=role_scores,
                        )
                elif len(hits) > 1:
                    counts["ambiguous"] += 1
                else:
                    counts["none"] += 1
    return counts


def score_argument_clusters(golds: Sequence[Dict[str, Any]],
                            preds: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Strict and relaxed micro precision, recall and F1 of cluster mentions carried as arguments.

    Calls :func:`attach_argument_clusters` on each prediction (strict in-place on ``preds``,
    and relaxed on a copy). A gold argument whose surface sits in exactly one gold cluster
    requires every mention span in that cluster, under that role. Documents with no gold
    clusters are counted and excluded. When every document is excluded, the rates are omitted.
    """
    tp_s = fp_s = fn_s = 0
    tp_r = fp_r = fn_r = 0
    counts_s = {"linked": 0, "ambiguous": 0, "none": 0}
    counts_r = {"linked": 0, "ambiguous": 0, "none": 0}
    gold_documents = ungraded = 0
    for gold, pred in zip(golds, preds):
        pred = pred if isinstance(pred, dict) else {}
        pred_rel = copy.deepcopy(pred)
        got_s = attach_argument_clusters(pred, match_mode="strict")
        got_r = attach_argument_clusters(pred_rel, match_mode="relaxed")
        for key in counts_s:
            counts_s[key] += got_s[key]
            counts_r[key] += got_r[key]
        if not _gold_clusters(gold):
            ungraded += 1
            continue
        gold_documents += 1
        gold_spans, gold_texts = _pack(_gold_clusters(gold))
        required = _gold_members(gold, gold_texts, gold_spans)
        matched_s: Set[Member] = set()
        for member in _pred_members(pred):
            if member in required and member not in matched_s:
                matched_s.add(member)
                tp_s += 1
            else:
                fp_s += 1
        fn_s += len(required - matched_s)

        matched_r: Set[Member] = set()
        for etype, role, p_span in _pred_members(pred_rel):
            hit_gold = next(
                (
                    g_mem for g_mem in required
                    if g_mem not in matched_r
                    and g_mem[0] == etype
                    and g_mem[1] == role
                    and _spans_overlap(p_span, g_mem[2])
                ),
                None,
            )
            if hit_gold is not None:
                matched_r.add(hit_gold)
                tp_r += 1
            else:
                fp_r += 1
        fn_r += len(required - matched_r)

    out: Dict[str, Any] = {
        "eval_argument_cluster_link_support": tp_s + fn_s,
        "eval_argument_cluster_link_linked": counts_s["linked"],
        "eval_argument_cluster_link_ambiguous": counts_s["ambiguous"],
        "eval_argument_cluster_link_none": counts_s["none"],
        "eval_argument_cluster_link_relaxed_linked": counts_r["linked"],
        "eval_argument_cluster_link_relaxed_ambiguous": counts_r["ambiguous"],
        "eval_argument_cluster_link_relaxed_none": counts_r["none"],
        "eval_argument_cluster_link_gold_documents": gold_documents,
        "eval_argument_cluster_link_ungraded_documents": ungraded,
    }
    if gold_documents:
        p_s = tp_s / (tp_s + fp_s) if tp_s + fp_s else 0.0
        r_s = tp_s / (tp_s + fn_s) if tp_s + fn_s else 0.0
        f1_s = 2 * p_s * r_s / (p_s + r_s) if p_s + r_s else 0.0
        out["eval_argument_cluster_link_strict_micro_precision"] = p_s
        out["eval_argument_cluster_link_strict_micro_recall"] = r_s
        out["eval_argument_cluster_link_strict_micro_f1"] = f1_s

        p_r = tp_r / (tp_r + fp_r) if tp_r + fp_r else 0.0
        r_r = tp_r / (tp_r + fn_r) if tp_r + fn_r else 0.0
        f1_r = 2 * p_r * r_r / (p_r + r_r) if p_r + r_r else 0.0
        out["eval_argument_cluster_link_relaxed_micro_precision"] = p_r
        out["eval_argument_cluster_link_relaxed_micro_recall"] = r_r
        out["eval_argument_cluster_link_relaxed_micro_f1"] = f1_r
    return out


def score_argument_cluster_identity(
    golds: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, Any]],
    *,
    candidate_pools: Optional[Sequence[Set[Span]]] = None,
) -> Dict[str, Any]:
    """Strict exact-set and B3 micro P/R/F1 of predicted argument mention clusters.

    Gold and predicted arguments are paired per event. Events that carry trigger
    spans match on those spans (same span, in order), so two events that share a
    trigger word stay apart. Events with only trigger strings match that string
    in span order. A triggerless event's arguments are ungraded. Documents with no gold clusters
    are ignored (returning ``{}`` when no gold document carries clusters).
    ``"coref_clusters" not in pred`` counts as skipped (clustering did not run);
    ``pred["coref_clusters"] == []`` is graded with zero predicted clusters.
    When ``candidate_pools`` is provided, also reports in-pool B3 P/R/F1
    restricting each gold cluster to spans present in the candidate pool.
    """
    tp = fp = fn = ungraded = 0
    graded = skipped = 0
    b3_prec_sum = b3_rec_sum = 0.0
    in_pool_prec_sum = in_pool_rec_sum = 0.0
    in_pool_gold = in_pool_pred = 0
    total_gold = total_pred = 0
    canon_hits = canon_support = 0
    for idx, (gold, pred) in enumerate(zip(golds, preds)):
        gold = gold if isinstance(gold, dict) else {}
        pred = pred if isinstance(pred, dict) else {}
        raw = gold.get("_coref_clusters")
        if not (isinstance(raw, list) and any(isinstance(c, list) and c for c in raw)):
            raw = gold.get("coref_clusters")
        if not (isinstance(raw, list) and any(isinstance(c, list) and c for c in raw)):
            continue
        if "coref_clusters" not in pred or pred.get("coref_clusters") is None:
            skipped += 1
            continue
        pred_clusters = pred["coref_clusters"]
        if not isinstance(pred_clusters, list):
            skipped += 1
            continue
        graded += 1
        pool = (
            candidate_pools[idx]
            if candidate_pools is not None and idx < len(candidate_pools)
            else None
        )
        gold_events, doc_ungraded = _gold_cluster_items(gold, raw)
        pred_events = _pred_cluster_items(pred, pred_clusters)
        ungraded += doc_ungraded
        for g_items, p_items in _pair_trigger_events(gold_events, pred_events):
            total_gold += len(g_items)
            total_pred += len(p_items)
            if pool is not None:
                in_pool_gold += sum(1 for g_item in g_items if g_item[0] & pool)
                in_pool_pred += sum(1 for p_item in p_items if p_item[2] & pool)
            pairs = []
            for gi, g_item in enumerate(g_items):
                g_set, g_texts, _cs, _ct, _is_pro = g_item
                for pi, p_item in enumerate(p_items):
                    p_span, p_surf, p_set, _p_texts = p_item
                    eligible = (
                        (p_span is not None and p_span in g_set)
                        or (p_span is None and p_surf is not None and p_surf in g_texts)
                    )
                    if not eligible:
                        continue
                    exact = 1 if p_set == g_set else 0
                    inter = len(p_set & g_set)
                    pairs.append((exact, inter, -gi, -pi, gi, pi))
            pairs.sort(reverse=True)
            matched_g: Set[int] = set()
            matched_p: Set[int] = set()
            for exact, inter, _, _, gi, pi in pairs:
                if gi in matched_g or pi in matched_p:
                    continue
                matched_g.add(gi)
                matched_p.add(pi)
                g_set, _g_texts, canon_span, canon_text, is_pro = g_items[gi]
                _p_span, _p_surf, p_set, p_texts = p_items[pi]
                if exact:
                    tp += 1
                else:
                    fp += 1
                    fn += 1
                if p_set:
                    b3_prec_sum += inter / len(p_set)
                if g_set:
                    b3_rec_sum += inter / len(g_set)
                if pool is not None:
                    g_in = g_set & pool
                    p_in = p_set & pool
                    inter_in = len(p_in & g_in)
                    if p_in:
                        in_pool_prec_sum += inter_in / len(p_in)
                    if g_in:
                        in_pool_rec_sum += inter_in / len(g_in)
                if is_pro and canon_span is not None:
                    canon_support += 1
                    if canon_span in p_set or (canon_text and canon_text in p_texts):
                        canon_hits += 1
            for gi, g_item in enumerate(g_items):
                if gi not in matched_g:
                    fn += 1
                    if g_item[4] and g_item[2] is not None:
                        canon_support += 1
            fp += len(p_items) - len(matched_p)

    if graded == 0 and skipped == 0:
        return {}
    out: Dict[str, Any] = {
        "eval_argument_mention_cluster_ungraded": ungraded,
        "eval_argument_mention_cluster_graded_documents": graded,
        "eval_argument_mention_cluster_skipped_documents": skipped,
    }
    if not graded or total_gold + total_pred == 0:
        return out
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    b3_p = b3_prec_sum / total_pred if total_pred else 0.0
    b3_r = b3_rec_sum / total_gold if total_gold else 0.0
    b3_f1 = 2 * b3_p * b3_r / (b3_p + b3_r) if b3_p + b3_r else 0.0
    out.update({
        "eval_argument_mention_cluster_strict_micro_precision": precision,
        "eval_argument_mention_cluster_strict_micro_recall": recall,
        "eval_argument_mention_cluster_strict_micro_f1": f1,
        "eval_argument_mention_cluster_b3_precision": b3_p,
        "eval_argument_mention_cluster_b3_recall": b3_r,
        "eval_argument_mention_cluster_b3_f1": b3_f1,
        "eval_argument_mention_cluster_support": total_gold,
        "eval_argument_mention_cluster_tp": tp,
        "eval_argument_mention_cluster_fp": fp,
        "eval_argument_mention_cluster_fn": fn,
    })
    if candidate_pools is not None and (in_pool_gold or in_pool_pred):
        ip_p = in_pool_prec_sum / in_pool_pred if in_pool_pred else 0.0
        ip_r = in_pool_rec_sum / in_pool_gold if in_pool_gold else 0.0
        ip_f1 = 2 * ip_p * ip_r / (ip_p + ip_r) if ip_p + ip_r else 0.0
        out.update({
            "eval_argument_mention_cluster_in_pool_b3_precision": ip_p,
            "eval_argument_mention_cluster_in_pool_b3_recall": ip_r,
            "eval_argument_mention_cluster_in_pool_b3_f1": ip_f1,
        })
    if canon_support:
        out["eval_argument_mention_cluster_canonical_accuracy"] = canon_hits / canon_support
        out["eval_argument_mention_cluster_canonical_support"] = canon_support
    return out


def dedupe_cluster_arguments(
    pred: Dict[str, Any],
    role_scores: Optional[RoleScoreMap] = None,
) -> int:
    """Keep the highest-scoring accepted span for each role and cluster.

    Uses ``role_scores`` when provided, falling back to ``entity["confidence"]``,
    then the earlier span offset. Arguments with no cluster stay. Returns how
    many arguments were removed.
    """
    dropped = 0
    block = pred.get("event_extraction") if isinstance(pred, dict) else None
    if not isinstance(block, dict):
        return 0
    for etype, mentions in block.items():
        if not isinstance(mentions, list):
            continue
        et_key = str(etype).strip()
        for event in mentions:
            if not isinstance(event, dict) or not isinstance(event.get("arguments"), list):
                continue
            trig_span = _first_trigger_span(event.get("triggers"))
            args = event["arguments"]
            best: Dict[Tuple[str, int], Tuple[Tuple[float, int], Dict[str, Any]]] = {}
            for arg in args:
                key = _cluster_key(arg)
                if key is None:
                    continue
                span = _entity_span(arg.get("entity"))
                score = _arg_role_score(arg, et_key, trig_span, key[0], span, role_scores)
                rank = (score, -span[0])
                current = best.get(key)
                if current is None or rank > current[0]:
                    best[key] = (rank, arg)
            if not best:
                continue
            kept: Set[Tuple[str, int]] = set()
            rebuilt: List[Any] = []
            for arg in args:
                key = _cluster_key(arg)
                if key is None:
                    rebuilt.append(arg)
                    continue
                if id(best[key][1]) == id(arg) and key not in kept:
                    rebuilt.append(arg)
                    kept.add(key)
                else:
                    dropped += 1
            event["arguments"] = rebuilt
    return dropped


def pool_cluster_logits(
    pred: Dict[str, Any],
    role_scores: RoleScoreMap,
    field_threshold: float | Dict[str, float],
    *,
    method: str = "noisy_or",
    include_confidence: bool = False,
) -> int:
    """Rescue at most one member of an unfilled ``(event, role, cluster)``.

    Fires only when no member of the cluster cleared ``field_threshold`` and no
    member is already present on ``role``. Combines the top-2 member scores via
    ``"noisy_or"`` (``1 - (1 - p1)(1 - p2)``) or ``"logsumexp"`` and appends
    only the highest-scoring member if the pooled score clears ``field_threshold``.
    """
    if method not in ("noisy_or", "logsumexp"):
        raise ValueError(f"unknown pool method {method!r}; expected 'noisy_or' or 'logsumexp'")
    added = 0
    if not isinstance(pred, dict) or not role_scores:
        return 0
    clusters = _clusters(pred)
    span_cluster: Dict[Span, int] = {}
    mention_text: Dict[Span, str] = {}
    for index, cluster in enumerate(clusters):
        if not isinstance(cluster, list):
            continue
        for mention in cluster:
            span = _span(mention)
            if span is None:
                continue
            span_cluster[span] = index
            if isinstance(mention, dict) and isinstance(mention.get("text"), str):
                mention_text[span] = mention["text"]
    groups: Dict[Tuple[str, Span, str, int], List[Tuple[Span, float]]] = {}
    for (etype, trig, role, span), prob in role_scores.items():
        index = span_cluster.get(span)
        if index is None or not isinstance(prob, (int, float)):
            continue
        groups.setdefault((etype, trig, role, index), []).append((span, float(prob)))
    block = pred.get("event_extraction")
    if not isinstance(block, dict):
        return 0
    for (etype, trig, role, index), members in groups.items():
        cutoff = field_threshold[etype] if isinstance(field_threshold, dict) else field_threshold
        if len(members) < 2 or any(p >= cutoff for _, p in members):
            continue
        ranked = sorted(members, key=lambda item: (-item[1], item[0][0]))
        top_probs = [ranked[0][1], ranked[1][1]]
        if method == "noisy_or":
            pooled = 1.0 - (1.0 - top_probs[0]) * (1.0 - top_probs[1])
        else:
            pooled = _logsumexp_prob(top_probs)
        if pooled < cutoff:
            continue
        best_span, _best_prob = ranked[0]
        if best_span not in mention_text:
            continue
        events = block.get(etype)
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict) or _first_trigger_span(event.get("triggers")) != trig:
                continue
            arguments = event.setdefault("arguments", [])
            present = {
                (a["role"].strip(), sp)
                for a in arguments
                if isinstance(a, dict)
                and isinstance(a.get("role"), str)
                and a["role"].strip()
                and (sp := _entity_span(a.get("entity"))) is not None
            }
            if any((role, sp) in present for sp, _ in members):
                continue
            ent_dict: Dict[str, Any] = {
                "text": mention_text[best_span],
                "start": best_span[0],
                "end": best_span[1],
            }
            if include_confidence:
                ent_dict["confidence"] = pooled
            arguments.append({
                "role": role,
                "entity": ent_dict,
                "coref_cluster": index,
            })
            added += 1
    return added


def _logsumexp_prob(probs: Sequence[float]) -> float:
    logits = []
    for prob in probs:
        p = min(max(float(prob), 1e-6), 1.0 - 1e-6)
        logits.append(math.log(p / (1.0 - p)))
    peak = max(logits)
    pooled = peak + math.log(sum(math.exp(x - peak) for x in logits))
    return 1.0 / (1.0 + math.exp(-pooled))


def _is_pronoun(surface: str) -> bool:
    """English pronouns are case-insensitive. Chinese and Arabic pronouns are exact."""
    if surface.casefold() in PRONOUNS:
        return True
    return surface in ZH_PRONOUNS or surface in AR_PRONOUNS


def _trigger_parts(triggers: Any) -> Tuple[Tuple[str, ...], Tuple[Span, ...]]:
    """Sorted trigger strings and sorted character spans. Either side may be empty."""
    if not isinstance(triggers, list):
        return (), ()
    texts: List[str] = []
    spans: List[Span] = []
    for trig in triggers:
        if isinstance(trig, dict):
            text = trig.get("text")
            span = _span(trig)
        elif isinstance(trig, str):
            text, span = trig, None
        else:
            continue
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
        if span is not None:
            spans.append(span)
    return tuple(sorted(texts)), tuple(sorted(spans))


class _TrigGroup:
    """One event's gradable arguments, addressed by its trigger spans or strings."""

    def __init__(
        self,
        etype: str,
        role: str,
        texts: Tuple[str, ...],
        spans: Tuple[Span, ...],
        order: int,
        items: List[Any],
    ) -> None:
        self.etype = etype
        self.role = role
        self.texts = texts
        self.spans = spans
        self.order = order
        self.items = items


def _pair_trigger_events(
    gold_events: Sequence[_TrigGroup], pred_events: Sequence[_TrigGroup]
) -> List[Tuple[List[Any], List[Any]]]:
    """Pair events so a repeated trigger word is not one shared argument bucket.

    Span-bearing events match the same ``(type, role, spans)`` in order. That is
    what separates WikiEvents, CASIE, and CMNEE events that reuse a trigger word,
    and it keeps CMNEE's repeated identical spans in occurrence order. Events that
    have only trigger strings (RAMS, DuEE, the string-gold WikiEvents dev file)
    match that string within the role, with predictions ordered by span start.
    """
    pairs: List[Tuple[List[Any], List[Any]]] = []
    used_g: Set[int] = set()
    used_p: Set[int] = set()
    gold_by_span: Dict[Tuple[str, str, Tuple[Span, ...]], List[int]] = {}
    pred_by_span: Dict[Tuple[str, str, Tuple[Span, ...]], List[int]] = {}
    for gi, ev in enumerate(gold_events):
        if ev.spans:
            gold_by_span.setdefault((ev.etype, ev.role, ev.spans), []).append(gi)
    for pi, ev in enumerate(pred_events):
        if ev.spans:
            pred_by_span.setdefault((ev.etype, ev.role, ev.spans), []).append(pi)
    for key, gis in gold_by_span.items():
        pis = pred_by_span.get(key, [])
        for gi, pi in zip(gis, pis):
            used_g.add(gi)
            used_p.add(pi)
            pairs.append((gold_events[gi].items, pred_events[pi].items))
        for gi in gis[len(pis):]:
            used_g.add(gi)
            pairs.append((gold_events[gi].items, []))
        for pi in pis[len(gis):]:
            used_p.add(pi)
            pairs.append(([], pred_events[pi].items))
    text_g: Dict[Tuple[str, str, Tuple[str, ...]], List[int]] = {}
    text_p: Dict[Tuple[str, str, Tuple[str, ...]], List[int]] = {}
    for gi, ev in enumerate(gold_events):
        if gi not in used_g and not ev.spans and ev.texts:
            text_g.setdefault((ev.etype, ev.role, ev.texts), []).append(gi)
    for pi, ev in enumerate(pred_events):
        if pi not in used_p and ev.texts:
            text_p.setdefault((ev.etype, ev.role, ev.texts), []).append(pi)
    for key in set(text_g) | set(text_p):
        gis = text_g.get(key, [])
        pis = sorted(
            text_p.get(key, []),
            key=lambda pi: (
                pred_events[pi].spans[0][0] if pred_events[pi].spans else pred_events[pi].order,
                pred_events[pi].order,
            ),
        )
        for gi, pi in zip(gis, pis):
            used_g.add(gi)
            used_p.add(pi)
            pairs.append((gold_events[gi].items, pred_events[pi].items))
        for gi in gis[len(pis):]:
            used_g.add(gi)
            pairs.append((gold_events[gi].items, []))
        for pi in pis[len(gis):]:
            used_p.add(pi)
            pairs.append(([], pred_events[pi].items))
    for pi, ev in enumerate(pred_events):
        if pi not in used_p and ev.items:
            pairs.append(([], ev.items))
    for gi, ev in enumerate(gold_events):
        if gi not in used_g and ev.items:
            pairs.append((ev.items, []))
    return pairs


def _canonical_mention(cluster: Any) -> Tuple[Optional[Span], Optional[str]]:
    if not isinstance(cluster, list):
        return None, None
    non_pronouns = [
        m for m in cluster
        if isinstance(m, dict)
        and _span(m) is not None
        and isinstance(m.get("text"), str)
        and m["text"].strip()
        and not _is_pronoun(m["text"].strip())
    ]
    if not non_pronouns:
        return None, None
    best = max(non_pronouns, key=lambda m: (len(m["text"].strip()), -_span(m)[0]))
    return _span(best), best["text"].strip()


def _gold_cluster_items(gold: Dict[str, Any], clusters: Sequence[Any]):
    sets, texts = _pack(clusters)
    canons = [_canonical_mention(c) for c in clusters]
    by_span: Dict[Span, List[int]] = {}
    for index, spans in enumerate(sets):
        for span in spans:
            by_span.setdefault(span, []).append(index)
    groups: List[_TrigGroup] = []
    ungraded = 0
    events = gold.get("events") if isinstance(gold.get("events"), list) else []
    order = 0
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("event_type"), str):
            continue
        etype = event["event_type"].strip()
        if not etype:
            continue
        t_texts, t_spans = _trigger_parts(event.get("triggers"))
        args = [a for a in (event.get("arguments") or []) if isinstance(a, dict)]
        if not t_texts and not t_spans:
            for arg in args:
                if isinstance(arg.get("role"), str) and arg["role"].strip():
                    ungraded += 1
            continue
        by_role: Dict[str, List[Any]] = {}
        for arg in args:
            if not isinstance(arg.get("role"), str):
                continue
            role = arg["role"].strip()
            if not role:
                continue
            owners = _owners(arg.get("entity"), texts, by_span)
            if len(owners) != 1:
                ungraded += 1
                continue
            ci = owners[0]
            surf = _surface(arg.get("entity"))
            is_pro = bool(surf and _is_pronoun(surf))
            c_span, c_text = canons[ci]
            by_role.setdefault(role, []).append(
                (sets[ci], texts[ci], c_span, c_text, is_pro)
            )
        for role, items in by_role.items():
            groups.append(_TrigGroup(etype, role, t_texts, t_spans, order, items))
            order += 1
    return groups, ungraded


def _owners(entity: Any, texts: Sequence[set], by_span: Dict[Span, List[int]]) -> List[int]:
    span = _entity_span(entity)
    if span is not None:
        return list(by_span.get(span, ()))
    surface = _surface(entity)
    if surface is None:
        return []
    return [i for i, names in enumerate(texts) if surface in names]


def _pred_cluster_items(pred: Dict[str, Any], clusters: Sequence[Any]):
    sets, texts = _pack(clusters)
    groups: List[_TrigGroup] = []
    block = pred.get("event_extraction")
    if not isinstance(block, dict):
        return groups
    order = 0
    for etype, mentions in block.items():
        if not isinstance(etype, str) or not etype.strip() or not isinstance(mentions, list):
            continue
        et = etype.strip()
        for event in mentions:
            if not isinstance(event, dict):
                continue
            t_texts, t_spans = _trigger_parts(event.get("triggers"))
            if not t_texts and not t_spans:
                continue
            by_role: Dict[str, List[Any]] = {}
            for arg in event.get("arguments") or []:
                if not isinstance(arg, dict) or not isinstance(arg.get("role"), str):
                    continue
                role = arg["role"].strip()
                if not role:
                    continue
                index = arg.get("coref_cluster")
                if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(sets):
                    continue
                span = _entity_span(arg.get("entity"))
                surf = _surface(arg.get("entity"))
                if span is None and surf is None:
                    continue
                by_role.setdefault(role, []).append((span, surf, sets[index], texts[index]))
            for role, items in by_role.items():
                groups.append(_TrigGroup(et, role, t_texts, t_spans, order, items))
                order += 1
    return groups


def _cluster_key(arg: Any) -> Optional[Tuple[str, int]]:
    if not isinstance(arg, dict) or not isinstance(arg.get("role"), str):
        return None
    span = _entity_span(arg.get("entity"))
    index = arg.get("coref_cluster")
    if span is None or isinstance(index, bool) or not isinstance(index, int) or not arg["role"].strip():
        return None
    return arg["role"].strip(), index


def _arg_score(arg: Dict[str, Any]) -> float:
    entity = arg.get("entity")
    if isinstance(entity, dict) and isinstance(entity.get("confidence"), (int, float)) and not isinstance(entity.get("confidence"), bool):
        return float(entity["confidence"])
    return 0.0


def _arg_role_score(
    arg: Dict[str, Any],
    etype: str,
    trig_span: Optional[Span],
    role: str,
    span: Optional[Span],
    role_scores: Optional[RoleScoreMap],
) -> float:
    if role_scores is not None and trig_span is not None and span is not None:
        key = (etype, trig_span, role, span)
        if key in role_scores:
            return float(role_scores[key])
    return _arg_score(arg)


def _clusters(pred: Dict[str, Any]) -> List[Any]:
    clusters = pred.get("coref_clusters") if isinstance(pred, dict) else None
    return clusters if isinstance(clusters, list) else []


def _gold_clusters(gold: Dict[str, Any]) -> List[Any]:
    clusters = _clusters(gold if isinstance(gold, dict) else {})
    if any(isinstance(cluster, list) and cluster for cluster in clusters):
        return clusters
    return []


def _first_trigger_span(triggers: Any) -> Optional[Span]:
    if not isinstance(triggers, list):
        return None
    for trig in triggers:
        sp = _span(trig)
        if sp is not None:
            return sp
    return None


def _copy_members(
    arguments: List[Dict[str, Any]],
    role: str,
    cluster: Any,
    index: int,
    present: Set[Tuple[str, Span]],
    *,
    copy_mode: str = "all",
    source_surface: Optional[str] = None,
    etype: str = "",
    trig_span: Optional[Span] = None,
    min_member_score: float = 0.0,
    role_scores: Optional[RoleScoreMap] = None,
) -> None:
    if not isinstance(cluster, list) or copy_mode == "none":
        return
    if copy_mode == "canonical":
        if not source_surface or not _is_pronoun(source_surface):
            return
        non_pronouns = [
            m for m in cluster
            if isinstance(m, dict)
            and _span(m) is not None
            and isinstance(m.get("text"), str)
            and m["text"].strip()
            and not _is_pronoun(m["text"].strip())
        ]
        if not non_pronouns:
            return
        canonical = max(non_pronouns, key=lambda m: (len(m["text"].strip()), -_span(m)[0]))
        candidates = [canonical]
    else:
        candidates = cluster

    for mention in candidates:
        span = _span(mention)
        text = mention.get("text") if isinstance(mention, dict) else None
        if span is None or not isinstance(text, str) or (role, span) in present:
            continue
        if copy_mode == "gated":
            score = (
                role_scores.get((etype, trig_span, role, span), 0.0)
                if (role_scores is not None and trig_span is not None)
                else 0.0
            )
            if score < min_member_score:
                continue
        arguments.append({
            "role": role,
            "entity": {"text": text, "start": span[0], "end": span[1]},
            "coref_cluster": index,
            "_copied_from_cluster": True,
        })
        present.add((role, span))


def _span(mention: Any) -> Optional[Span]:
    if not isinstance(mention, dict):
        return None
    start, end = mention.get("start"), mention.get("end")
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    if isinstance(start, int) and isinstance(end, int):
        return start, end
    return None


def _entity_span(entity: Any) -> Optional[Span]:
    return _span(entity)


def _surface(entity: Any) -> Optional[str]:
    if isinstance(entity, dict):
        text = entity.get("text")
    else:
        text = entity
    if isinstance(text, str) and text.strip():
        return text.strip()
    return None


def _spans_overlap(a: Span, b: Span) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _hits(span: Span, clusters: Sequence[Any], match_mode: str = "strict") -> List[int]:
    return _hits_with_mode(span, clusters, match_mode)[0]


def _hits_with_mode(
    span: Span, clusters: Sequence[Any], match_mode: str = "strict"
) -> Tuple[List[int], Optional[str]]:
    exact = []
    for index, cluster in enumerate(clusters):
        if not isinstance(cluster, list):
            continue
        if any(_span(mention) == span for mention in cluster):
            exact.append(index)
    if exact or match_mode == "strict":
        return exact, ("strict" if len(exact) == 1 else None)
    relaxed = []
    for index, cluster in enumerate(clusters):
        if not isinstance(cluster, list):
            continue
        if any(
            (m_sp := _span(mention)) is not None and _spans_overlap(span, m_sp)
            for mention in cluster
        ):
            relaxed.append(index)
    return relaxed, ("relaxed" if len(relaxed) == 1 else None)


def _pack(clusters: Sequence[Any]) -> Tuple[List[frozenset], List[set]]:
    spans, texts = [], []
    for cluster in clusters:
        found_spans, found_texts = set(), set()
        if isinstance(cluster, list):
            for mention in cluster:
                span = _span(mention)
                if span is not None:
                    found_spans.add(span)
                if isinstance(mention, dict) and isinstance(mention.get("text"), str) and mention["text"].strip():
                    found_texts.add(mention["text"].strip())
        spans.append(frozenset(found_spans))
        texts.append(found_texts)
    return spans, texts


def _gold_members(gold: Dict[str, Any], texts: Sequence[set], spans: Sequence[frozenset]) -> Set[Member]:
    required: Set[Member] = set()
    events = gold.get("events") if isinstance(gold, dict) else None
    if not isinstance(events, list):
        return required
    for event in events:
        if not isinstance(event, dict) or not isinstance(event.get("event_type"), str):
            continue
        etype = event["event_type"].strip()
        if not etype:
            continue
        for arg in event.get("arguments") or []:
            if not isinstance(arg, dict) or not isinstance(arg.get("role"), str):
                continue
            role, surface = arg["role"].strip(), _surface(arg.get("entity"))
            if not role or not surface:
                continue
            hits = [i for i, names in enumerate(texts) if surface in names]
            if len(hits) == 1:
                for span in spans[hits[0]]:
                    required.add((etype, role, span))
    return required


def _pred_members(pred: Dict[str, Any]) -> Iterable[Member]:
    block = pred.get("event_extraction") if isinstance(pred, dict) else None
    if not isinstance(block, dict):
        return
    for etype, mentions in block.items():
        if not isinstance(etype, str) or not etype.strip() or not isinstance(mentions, list):
            continue
        for event in mentions:
            if not isinstance(event, dict):
                continue
            for arg in event.get("arguments") or []:
                if not isinstance(arg, dict) or not isinstance(arg.get("role"), str):
                    continue
                span = _entity_span(arg.get("entity"))
                index = arg.get("coref_cluster")
                if span is None or isinstance(index, bool) or not isinstance(index, int):
                    continue
                yield etype.strip(), arg["role"].strip(), span
