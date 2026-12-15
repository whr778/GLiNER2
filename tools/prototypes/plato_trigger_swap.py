"""Step-1 within-model self-swap ceilings for Plato's Key on GLiNER2 events.

Measures two distinct targets on a real validation split (default: CASIE val)
using the checkpoint's trained event schema, label map, and calibrated
``per_head_thresholds``, with zero edits to production model code:

Target A — Trigger-state self-swap in ``RecordHead``:
    Within each event group that decodes >= 2 disjoint triggers with non-empty,
    distinguishable argument sets (``only_a`` and ``only_b`` both non-empty),
    swap ONLY those two decoded trigger states (verified by exact span match)
    and score argument transfer strictly on that swapped pair (both directions).
    Compares:
      - ``identity`` (with LinkJunction geometry)
      - ``swap_with_geo`` (state swap, ``anchor_spans`` fixed)
      - ``identity_no_geo`` (``LinkJunction.geo = 0``)
      - ``swap_no_geo`` (state swap with ``LinkJunction.geo = 0``)
      - ``noise_with_geo`` / ``noise_no_geo`` (fixed-seed matched-norm noise)
      - ``other_doc_with_geo`` (real trigger states from another doc)
    Also logs ``LinkJunction`` mean ``|bilinear|`` vs ``|geo|`` and raw
    ``assign_logits`` flip rates.

Target B — Query-portion cross-document swap in ``BoundaryHead`` + ``RecordHead``:
    Because ``BoundaryHead`` is permutation-equivariant over queries within one
    doc, a same-doc query swap would be a tautology. Instead we swap query
    vectors across DIFFERENT documents (doc j -> doc i):
      - B1 (portability): replace doc i's ``query_states`` with doc j's
        ``query_states`` for the SAME schema slots (all, trigger-only, role-only),
        and score strict micro-F1 against identity and against val gold.
      - B2 (cross-role & cross-event transfer): replace doc i's query slot X
        with doc j's query slot Y (different doc AND different role/event), and
        measure whether slot X's predicted spans flip from X to Y vs noise and
        a random third slot Z.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F


def matched_norm_noise(state: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """A seeded random direction with the exact L2 norm of ``state``."""
    noise = torch.randn(
        state.shape, generator=generator, dtype=torch.float32
    ).to(device=state.device, dtype=state.dtype)
    denom = noise.norm().clamp(min=1e-8)
    return noise * (state.detach().norm() / denom)


def spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    """True when two half-open token spans overlap."""
    return a[0] < b[1] and b[0] < a[1]


def select_disjoint_decoded(decoded: Sequence[Any]) -> List[Any]:
    """Greedy non-overlapping decoded instances, ordered by descending score."""
    ordered = sorted(
        [rec for rec in decoded if rec.anchor_span is not None],
        key=lambda r: (-float(r.score), r.anchor_span),
    )
    kept: List[Any] = []
    for rec in ordered:
        if any(spans_overlap(rec.anchor_span, prev.anchor_span) for prev in kept):
            continue
        kept.append(rec)
    return kept


def record_arg_set(rec: Any, anchor_query_id: int) -> Set[Tuple[int, Tuple[int, int]]]:
    """Set of ``(role_query_id, (start, end))`` for one decoded event instance."""
    out: Set[Tuple[int, Tuple[int, int]]] = set()
    for qid, spans in rec.fields.items():
        if qid == anchor_query_id:
            continue
        for sp in spans:
            out.add((int(qid), (int(sp[0]), int(sp[1]))))
    return out


def directional_transfer_scores(
    out_a: Set[Any],
    out_b: Set[Any],
    id_a: Set[Any],
    id_b: Set[Any],
) -> Dict[str, float]:
    """Measure how much of each side's exclusive elements flipped vs stayed.

    Only elements in ``only_a = id_a - id_b`` and ``only_b = id_b - id_a``
    distinguish trigger A from trigger B; shared elements are excluded so they
    cannot masquerade as either retention or transfer.
    """
    only_a = id_a - id_b
    only_b = id_b - id_a
    if not only_a or not only_b:
        raise ValueError("Both sides must have at least one exclusive element.")
    adopt_a_to_b = len(out_a & only_b) / len(only_b)
    keep_a = len(out_a & only_a) / len(only_a)
    adopt_b_to_a = len(out_b & only_a) / len(only_a)
    keep_b = len(out_b & only_b) / len(only_b)
    adopt = 0.5 * (adopt_a_to_b + adopt_b_to_a)
    keep = 0.5 * (keep_a + keep_b)
    return {
        "adopt_other": adopt,
        "keep_own": keep,
        "net_flip": adopt - keep,
        "adopt_a": adopt_a_to_b,
        "keep_a": keep_a,
        "adopt_b": adopt_b_to_a,
        "keep_b": keep_b,
    }


def single_slot_transfer_scores(
    pred_x: Set[Any], id_x: Set[Any], id_y: Set[Any]
) -> Dict[str, float]:
    """Measure whether slot X flipped from ``only_x`` to ``only_y``."""
    only_x = id_x - id_y
    only_y = id_y - id_x
    if not only_x or not only_y:
        raise ValueError("Both slots must have at least one exclusive span.")
    adopt_y = len(pred_x & only_y) / len(only_y)
    keep_x = len(pred_x & only_x) / len(only_x)
    return {
        "adopt_other": adopt_y,
        "keep_own": keep_x,
        "net_flip": adopt_y - keep_x,
    }


def micro_f1(pred: Set[Any], gold: Set[Any]) -> Dict[str, float]:
    """Exact-match micro precision, recall, and F1 over sets."""
    tp = len(pred & gold)
    p = tp / len(pred) if pred else (1.0 if not gold else 0.0)
    r = tp / len(gold) if gold else (1.0 if not pred else 0.0)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"tp": tp, "pred": len(pred), "gold": len(gold), "p": p, "r": r, "f1": f1}


@contextlib.contextmanager
def link_junction_probe(link_module, *, zero_geo: bool = False):
    """Wrap ``LinkJunction.forward`` to log ``|bilinear|`` vs ``|geo|`` and optionally zero ``geo``."""
    stats = {"bilinear_abs_sum": 0.0, "geo_abs_sum": 0.0, "count": 0}
    if link_module is None:
        yield stats
        return
    orig_forward = link_module.forward

    def wrapped(inst_states, field_query_states, field_cand_states, inst_spans, field_spans):
        u = link_module.u(inst_states)
        out = []
        for f, cand in enumerate(field_cand_states):
            if cand.shape[0] == 0:
                out.append(None)
                continue
            gate = torch.sigmoid(link_module.gate(field_query_states[f]))
            bilinear = (u * gate) @ link_module.v(cand).t() / (link_module.dim ** 0.5)
            feats = link_module._geometry(inst_spans, field_spans[f]).to(cand.dtype)
            hidden = link_module.geom(feats)
            if link_module.geom_activation == "gelu":
                hidden = F.gelu(hidden)
            geo = hidden @ link_module.geom_q(field_query_states[f])
            stats["bilinear_abs_sum"] += float(bilinear.detach().abs().sum().item())
            stats["geo_abs_sum"] += float(geo.detach().abs().sum().item())
            stats["count"] += int(bilinear.numel())
            out.append(bilinear if zero_geo else (bilinear + geo))
        return out

    link_module.forward = wrapped
    try:
        yield stats
    finally:
        link_module.forward = orig_forward


def _raw_anchor_index(candidates, sample_index: int, anchor_qid: int, target_span: Tuple[int, int]) -> int:
    """Resolve a decoded anchor span back to its raw index in ``candidates.candidate_states``."""
    valid = candidates.valid_mask[sample_index, anchor_qid].cpu().tolist()
    spans = candidates.indices[sample_index, anchor_qid].cpu().tolist()
    for raw_i, (ok, sp) in enumerate(zip(valid, spans)):
        if ok and (int(sp[0]), int(sp[1])) == target_span:
            return raw_i
    raise KeyError(f"Decoded anchor span {target_span} not found in valid candidates for qid={anchor_qid}")


def _patched_candidates(candidates, anchor_qid: int, replacements: Dict[int, torch.Tensor]):
    """Shallow-copy ``candidates`` with cloned ``candidate_states`` patched at ``(0, anchor_qid, raw_idx)``."""
    from dataclasses import replace

    states = candidates.candidate_states.clone()
    for raw_idx, vec in replacements.items():
        states[0, anchor_qid, raw_idx] = vec.to(device=states.device, dtype=states.dtype)
    return replace(candidates, candidate_states=states)


def _decode_one(group, *, event_thr: float, field_thr: float, settings, doc_offset: int):
    from gliner2.models.boundary.records import decode_group

    return decode_group(
        group,
        anchor_threshold=event_thr,
        field_threshold=field_thr,
        object_threshold=event_thr,
        temperature=settings.record_temperature,
        merge_coreferent="off",
        max_field_tokens=getattr(settings, "record_field_max_tokens", 48),
        min_field_pair_logit=getattr(settings, "record_field_min_pair_logit", -10.0),
        doc_offset=doc_offset,
    )


def _assign_logit_for_span(group, inst_idx: int, qid: int, span: Tuple[int, int]) -> Optional[float]:
    """Read raw ``assign_logits[f_idx][inst_idx, 1 + cand_idx]`` for a given role query & span."""
    if qid not in group.field_query_ids:
        return None
    f_idx = group.field_query_ids.index(qid)
    spans = group.field_spans[f_idx].cpu().tolist()
    for c_i, sp in enumerate(spans):
        if (int(sp[0]), int(sp[1])) == span:
            return float(group.assign_logits[f_idx][inst_idx, 1 + c_i].detach().item())
    return None


def _logit_preference_margin(
    group,
    inst_idx: int,
    own_args: Set[Tuple[int, Tuple[int, int]]],
    other_args: Set[Tuple[int, Tuple[int, int]]],
) -> Optional[float]:
    """Mean logit on ``other_args`` minus mean logit on ``own_args`` for ``inst_idx``."""
    own_vals = [
        v for qid, sp in own_args
        if (v := _assign_logit_for_span(group, inst_idx, qid, sp)) is not None
    ]
    other_vals = [
        v for qid, sp in other_args
        if (v := _assign_logit_for_span(group, inst_idx, qid, sp)) is not None
    ]
    if not own_vals or not other_vals:
        return None
    return (sum(other_vals) / len(other_vals)) - (sum(own_vals) / len(own_vals))


def _spans_to_text_set(
    decoded: Sequence[Any],
    spec: Any,
    text: str,
    start_mapping: Sequence[int],
    end_mapping: Sequence[int],
    doc_offset: int,
    field_names: Dict[int, str],
) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str, str]]]:
    """Lowercased surface sets: triggers ``(event_type, text)`` and args ``(event_type, role, text)``."""
    triggers: Set[Tuple[str, str]] = set()
    args: Set[Tuple[str, str, str]] = set()
    n_words = len(start_mapping)

    def span_str(sp: Tuple[int, int]) -> Optional[str]:
        s = int(sp[0]) - doc_offset
        e = int(sp[1]) - doc_offset
        if s < 0 or e <= s or e > n_words:
            return None
        return text[start_mapping[s] : end_mapping[e - 1]].strip().lower()

    for rec in decoded:
        if rec.anchor_span is None:
            continue
        t_str = span_str(rec.anchor_span)
        if t_str:
            triggers.add((spec.task_name, t_str))
        for qid, sps in rec.fields.items():
            if qid == spec.anchor_query_id:
                continue
            rname = field_names.get(int(qid), str(qid))
            for sp in sps:
                a_str = span_str(sp)
                if a_str:
                    args.add((spec.task_name, rname, a_str))
    return triggers, args


def _gold_surface_sets(rec: Dict[str, Any], label_map, label_style) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str, str]]]:
    """Gold lowercased surface sets after applying the checkpoint's event/role label map."""
    from gliner2.inference.label_map import apply_label_map

    triggers: Set[Tuple[str, str]] = set()
    args: Set[Tuple[str, str, str]] = set()
    for ev in (rec.get("output") or {}).get("events") or []:
        et = ev.get("event_type")
        if not et:
            continue
        role_names = [a.get("role") for a in (ev.get("arguments") or []) if isinstance(a, dict) and a.get("role")]
        mapped, _ = apply_label_map({"events": {et: role_names}}, label_map, label_style)
        et_mapped = next(iter(mapped.get("events") or {et: []}))
        mapped_roles = mapped["events"][et_mapped]
        role_lookup = dict(zip(role_names, mapped_roles))
        for trig in ev.get("triggers") or []:
            s = trig.get("text", "") if isinstance(trig, dict) else str(trig)
            if s.strip():
                triggers.add((et_mapped, s.strip().lower()))
        for a in ev.get("arguments") or []:
            if not isinstance(a, dict):
                continue
            r = role_lookup.get(a.get("role"), a.get("role"))
            ent = a.get("entity")
            s = ent.get("text", "") if isinstance(ent, dict) else str(ent or "")
            if r and s.strip():
                args.add((et_mapped, r, s.strip().lower()))
    return triggers, args


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/Volumes/Development/tmp/gliner2-eb23a")
    parser.add_argument("--data", default="data/casie.val.jsonl")
    parser.add_argument("--max-docs", type=int, default=40)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out",
        default="/Volumes/Development/tmp/plato_step1_casie_val.json",
    )
    args = parser.parse_args()

    from gliner2 import AutoExtractor
    from gliner2.inference.label_map import apply_label_map
    from gliner2.models.boundary.engine import (
        resolve_record_field_threshold,
        resolve_record_threshold,
    )
    from gliner2.training.trainer import ExtractorCollator

    t0 = time.time()
    print(f"[plato-step1] loading {args.model} on {args.device}", flush=True)
    model = AutoExtractor.from_pretrained(args.model, map_location=args.device)
    model.eval()
    model.processor.change_mode(is_training=False)
    print(f"[plato-step1] loaded in {time.time() - t0:.1f}s", flush=True)

    cfg = model.config
    lm = getattr(cfg, "label_map", None)
    ls = getattr(cfg, "label_style", None)
    per_head = (cfg.inference_defaults or {}).get("per_head_thresholds") or {}
    thr = float((cfg.inference_defaults or {}).get("threshold", 0.5))
    settings = model.boundary_settings
    event_thr = resolve_record_threshold(settings, per_head.get("event", thr))
    field_thr = resolve_record_field_threshold(settings, per_head.get("event_argument", event_thr))
    print(
        f"[plato-step1] thresholds thr={thr} event_thr={event_thr} field_thr={field_thr}",
        flush=True,
    )

    all_recs = [json.loads(line) for line in open(args.data, encoding="utf-8")]
    recs = all_recs[: args.max_docs]

    # Build the corpus event schema mapped through the checkpoint's label_map.
    raw_events: Dict[str, Set[str]] = {}
    for rec in all_recs:
        for ev in (rec.get("output") or {}).get("events") or []:
            et = ev.get("event_type")
            if not et:
                continue
            roles = raw_events.setdefault(et, set())
            for a in ev.get("arguments") or []:
                if isinstance(a, dict) and a.get("role"):
                    roles.add(a["role"])
    raw_schema = {"events": {k: sorted(v) for k, v in sorted(raw_events.items())}}
    mapped_schema, _ = apply_label_map(raw_schema, lm, ls)
    schema = model.create_schema().events(mapped_schema["events"])
    schema_dicts, metadata_list = model._build_schema_dicts_and_metadata([schema])
    metadata_list[0]["_per_head_thresholds"] = {k: float(v) for k, v in per_head.items()}
    collator = ExtractorCollator(
        model.processor,
        is_training=False,
        architecture=model.architecture,
        event_records=model._event_records(),
    )

    # Pass 1: encode each doc ONCE and cache lightweight CPU/device artifacts needed by Targets A & B.
    cached = []
    t_enc = time.time()
    for doc_i, rec in enumerate(recs):
        batch = collator([(rec["input"], schema_dicts[0])])
        with torch.no_grad():
            fwd = model._forward_batch(batch, thr, metadata_list)
        core = fwd["core"]
        cands = fwd["out"].candidates
        event_qmask = model._event_query_mask(batch, core["query_mask"])
        cached.append({
            "doc_i": doc_i,
            "rec": rec,
            "batch": batch,
            "core": core,
            "cands": cands,
            "record_specs": fwd["record_specs"][0],
            "event_qmask": event_qmask,
            "doc_offset": core["word_offsets"][0],
            "start_mapping": batch.start_mappings[0],
            "end_mapping": batch.end_mappings[0],
        })
    print(f"[plato-step1] encoded {len(cached)} docs in {time.time() - t_enc:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # Target A: Trigger-state self-swap in RecordHead
    # ------------------------------------------------------------------
    head = model.record_decoder
    gen_a = torch.Generator().manual_seed(args.seed)

    # Collect one real trigger state per (doc, task_name) for the other_doc control.
    donor_pool_by_task: Dict[str, List[Tuple[int, torch.Tensor]]] = {}
    qualifying_pairs = []

    for item in cached:
        doc_i = item["doc_i"]
        q_states = item["core"]["query_states"][0]
        cands = item["cands"]
        doc_offset = item["doc_offset"]
        for task_idx, spec in item["record_specs"].items():
            if spec.mode != "natural":
                continue
            with torch.no_grad():
                group_id = head.forward_group(spec, q_states, cands, 0)
            decoded_id = _decode_one(
                group_id, event_thr=event_thr, field_thr=field_thr,
                settings=settings, doc_offset=doc_offset,
            )
            disjoint = select_disjoint_decoded(decoded_id)
            if disjoint:
                top_raw = _raw_anchor_index(cands, 0, spec.anchor_query_id, disjoint[0].anchor_span)
                donor_pool_by_task.setdefault(spec.task_name, []).append(
                    (doc_i, cands.candidate_states[0, spec.anchor_query_id, top_raw].detach().clone())
                )
            with_args = [
                (r, record_arg_set(r, spec.anchor_query_id))
                for r in disjoint
            ]
            with_args = [(r, a) for r, a in with_args if a]
            # Pick the highest-scoring disjoint pair whose exclusive arg sets are both non-empty.
            chosen = None
            for i1 in range(len(with_args)):
                for i2 in range(i1 + 1, len(with_args)):
                    r1, a1 = with_args[i1]
                    r2, a2 = with_args[i2]
                    if (a1 - a2) and (a2 - a1):
                        chosen = (r1, a1, r2, a2)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                r1, a1, r2, a2 = chosen
                raw1 = _raw_anchor_index(cands, 0, spec.anchor_query_id, r1.anchor_span)
                raw2 = _raw_anchor_index(cands, 0, spec.anchor_query_id, r2.anchor_span)
                inst1 = group_id.instance_spans.index(r1.anchor_span)
                inst2 = group_id.instance_spans.index(r2.anchor_span)
                qualifying_pairs.append({
                    "item": item,
                    "spec": spec,
                    "group_id": group_id,
                    "span_a": r1.anchor_span,
                    "span_b": r2.anchor_span,
                    "args_a": a1,
                    "args_b": a2,
                    "raw_a": raw1,
                    "raw_b": raw2,
                    "inst_a": inst1,
                    "inst_b": inst2,
                })

    print(f"[treatment-gate] target_A qualifying_disjoint_pairs={len(qualifying_pairs)}", flush=True)

    arm_names = (
        "identity",
        "swap_with_geo",
        "identity_no_geo",
        "swap_no_geo",
        "noise_with_geo",
        "noise_no_geo",
        "other_doc_with_geo",
    )
    a_results: Dict[str, List[Dict[str, float]]] = {k: [] for k in arm_names}
    a_logit_deltas: Dict[str, List[float]] = {k: [] for k in arm_names}
    geo_stats_total = {"bilinear_abs_sum": 0.0, "geo_abs_sum": 0.0, "count": 0}
    cos_swaps: List[float] = []
    span_dists: List[float] = []

    for pair in qualifying_pairs:
        item = pair["item"]
        spec = pair["spec"]
        q_states = item["core"]["query_states"][0]
        cands = item["cands"]
        doc_offset = item["doc_offset"]
        aqid = spec.anchor_query_id
        raw_a, raw_b = pair["raw_a"], pair["raw_b"]
        span_a, span_b = pair["span_a"], pair["span_b"]
        inst_a, inst_b = pair["inst_a"], pair["inst_b"]
        args_a, args_b = pair["args_a"], pair["args_b"]
        only_a, only_b = args_a - args_b, args_b - args_a

        vec_a = cands.candidate_states[0, aqid, raw_a].detach()
        vec_b = cands.candidate_states[0, aqid, raw_b].detach()
        cos_swaps.append(float(F.cosine_similarity(vec_a, vec_b, dim=0).item()))
        mid_a = 0.5 * (span_a[0] + span_a[1])
        mid_b = 0.5 * (span_b[0] + span_b[1])
        span_dists.append(abs(mid_a - mid_b))

        noise_a = matched_norm_noise(vec_a, gen_a)
        noise_b = matched_norm_noise(vec_b, gen_a)

        # Pick two donor trigger vectors from other docs for the same event type.
        others = [v for d_i, v in donor_pool_by_task.get(spec.task_name, []) if d_i != item["doc_i"]]
        if len(others) >= 2:
            other_a, other_b = others[0], others[1]
        elif len(others) == 1:
            other_a = other_b = others[0]
        else:
            other_a, other_b = noise_a, noise_b

        arm_specs = {
            "identity": (cands, False),
            "swap_with_geo": (_patched_candidates(cands, aqid, {raw_a: vec_b, raw_b: vec_a}), False),
            "identity_no_geo": (cands, True),
            "swap_no_geo": (_patched_candidates(cands, aqid, {raw_a: vec_b, raw_b: vec_a}), True),
            "noise_with_geo": (_patched_candidates(cands, aqid, {raw_a: noise_a, raw_b: noise_b}), False),
            "noise_no_geo": (_patched_candidates(cands, aqid, {raw_a: noise_a, raw_b: noise_b}), True),
            "other_doc_with_geo": (_patched_candidates(cands, aqid, {raw_a: other_a, raw_b: other_b}), False),
        }

        id_margin = None
        for arm, (arm_cands, zero_geo) in arm_specs.items():
            with torch.no_grad(), link_junction_probe(head.link, zero_geo=zero_geo) as stats:
                grp = head.forward_group(spec, q_states, arm_cands, 0)
            if arm == "identity":
                geo_stats_total["bilinear_abs_sum"] += stats["bilinear_abs_sum"]
                geo_stats_total["geo_abs_sum"] += stats["geo_abs_sum"]
                geo_stats_total["count"] += stats["count"]
            dec = _decode_one(
                grp, event_thr=event_thr, field_thr=field_thr,
                settings=settings, doc_offset=doc_offset,
            )
            by_span = {r.anchor_span: record_arg_set(r, aqid) for r in dec if r.anchor_span is not None}
            out_a = by_span.get(span_a, set())
            out_b = by_span.get(span_b, set())
            scores = directional_transfer_scores(out_a, out_b, args_a, args_b)
            a_results[arm].append(scores)

            ma = _logit_preference_margin(grp, inst_a, only_a, only_b)
            mb = _logit_preference_margin(grp, inst_b, only_b, only_a)
            if ma is not None and mb is not None:
                m = 0.5 * (ma + mb)
                if arm == "identity":
                    id_margin = m
                if id_margin is not None:
                    a_logit_deltas[arm].append(m - id_margin)

    # Also evaluate swap_no_geo against identity_no_geo's OWN argument sets on pairs where identity_no_geo has both exclusive sets.
    no_geo_self_scores = {"swap_no_geo_vs_id_no_geo": [], "noise_no_geo_vs_id_no_geo": []}
    for pair in qualifying_pairs:
        item = pair["item"]
        spec = pair["spec"]
        q_states = item["core"]["query_states"][0]
        cands = item["cands"]
        doc_offset = item["doc_offset"]
        aqid = spec.anchor_query_id
        raw_a, raw_b = pair["raw_a"], pair["raw_b"]
        span_a, span_b = pair["span_a"], pair["span_b"]
        vec_a = cands.candidate_states[0, aqid, raw_a].detach()
        vec_b = cands.candidate_states[0, aqid, raw_b].detach()

        with torch.no_grad(), link_junction_probe(head.link, zero_geo=True):
            grp_id0 = head.forward_group(spec, q_states, cands, 0)
        dec_id0 = _decode_one(grp_id0, event_thr=event_thr, field_thr=field_thr, settings=settings, doc_offset=doc_offset)
        by_span0 = {r.anchor_span: record_arg_set(r, aqid) for r in dec_id0 if r.anchor_span is not None}
        a0, b0 = by_span0.get(span_a, set()), by_span0.get(span_b, set())
        if not (a0 - b0) or not (b0 - a0):
            continue
        for key, repl in (
            ("swap_no_geo_vs_id_no_geo", {raw_a: vec_b, raw_b: vec_a}),
            ("noise_no_geo_vs_id_no_geo", {raw_a: matched_norm_noise(vec_a, gen_a), raw_b: matched_norm_noise(vec_b, gen_a)}),
        ):
            with torch.no_grad(), link_junction_probe(head.link, zero_geo=True):
                grp = head.forward_group(spec, q_states, _patched_candidates(cands, aqid, repl), 0)
            dec = _decode_one(grp, event_thr=event_thr, field_thr=field_thr, settings=settings, doc_offset=doc_offset)
            bs = {r.anchor_span: record_arg_set(r, aqid) for r in dec if r.anchor_span is not None}
            no_geo_self_scores[key].append(directional_transfer_scores(bs.get(span_a, set()), bs.get(span_b, set()), a0, b0))

    # ------------------------------------------------------------------
    # Target B1: Cross-document SAME-query portability (BoundaryHead + RecordHead)
    # ------------------------------------------------------------------
    gen_b = torch.Generator().manual_seed(args.seed + 100)
    n_docs = len(cached)
    ext_specs0 = cached[0]["core"]["ext_specs"][0]
    field_names_by_qid = {q_i: s["field_name"] for q_i, s in enumerate(ext_specs0)}
    trigger_qids = [q_i for q_i, s in enumerate(ext_specs0) if s["field_name"] == "trigger"]
    role_qids = [q_i for q_i, s in enumerate(ext_specs0) if s["field_name"] != "trigger"]
    role_qids_by_task: Dict[str, List[int]] = {}
    for q_i, s in enumerate(ext_specs0):
        if s["field_name"] != "trigger":
            role_qids_by_task.setdefault(s["task_name"], []).append(q_i)

    def _run_with_queries(item, q_override: torch.Tensor):
        core = item["core"]
        with torch.no_grad():
            out = model.boundary_head(
                core["text_states"],
                core["text_mask"],
                q_override,
                core["query_mask"],
                return_candidates=True,
                event_queries=item["event_qmask"],
                need_candidate_states=True,
            )
            cands = out.candidates
            trigs: Set[Tuple[str, str]] = set()
            rargs: Set[Tuple[str, str, str]] = set()
            spans_by_qid: Dict[int, Set[Tuple[int, int]]] = {}
            probs = torch.sigmoid(cands.pair_logits / settings.pair_temperature)
            valid = cands.valid_mask[0].cpu()
            inds = cands.indices[0].cpu()
            p0 = probs[0].cpu()
            for q_i in range(q_override.shape[1]):
                thr_q = event_thr if q_i in trigger_qids else field_thr
                keep = valid[q_i] & (p0[q_i] >= thr_q)
                spans_by_qid[q_i] = {
                    (int(sp[0]), int(sp[1])) for sp in inds[q_i][keep].tolist()
                }
            for task_idx, spec in item["record_specs"].items():
                if spec.mode != "natural":
                    continue
                grp = head.forward_group(spec, q_override[0], cands, 0)
                dec = _decode_one(
                    grp, event_thr=event_thr, field_thr=field_thr,
                    settings=settings, doc_offset=item["doc_offset"],
                )
                t_set, a_set = _spans_to_text_set(
                    dec, spec, item["rec"]["input"],
                    item["start_mapping"], item["end_mapping"],
                    item["doc_offset"], field_names_by_qid,
                )
                trigs |= t_set
                rargs |= a_set
        return trigs, rargs, spans_by_qid

    b1_arms = ("identity", "cross_doc_all", "cross_doc_triggers_only", "cross_doc_roles_only", "noise_all")
    b1_counts_gold = {arm: {"t_tp": 0, "t_p": 0, "t_g": 0, "a_tp": 0, "a_p": 0, "a_g": 0} for arm in b1_arms}
    b1_counts_id = {arm: {"t_tp": 0, "t_p": 0, "t_g": 0, "a_tp": 0, "a_p": 0, "a_g": 0} for arm in b1_arms}
    id_spans_per_doc: List[Dict[int, Set[Tuple[int, int]]]] = []
    q_cos_same: List[float] = []

    for i, item in enumerate(cached):
        donor = cached[(i + 1) % n_docs]
        q_own = item["core"]["query_states"]
        q_don = donor["core"]["query_states"]
        q_cos_same.append(float(F.cosine_similarity(q_own[0], q_don[0], dim=-1).mean().item()))

        q_trig = q_own.clone()
        q_trig[0, trigger_qids] = q_don[0, trigger_qids]
        q_role = q_own.clone()
        q_role[0, role_qids] = q_don[0, role_qids]
        q_noise = q_own.clone()
        for q_idx in range(q_own.shape[1]):
            q_noise[0, q_idx] = matched_norm_noise(q_own[0, q_idx], gen_b)

        gold_t, gold_a = _gold_surface_sets(item["rec"], lm, ls)
        id_t, id_a, id_sp = _run_with_queries(item, q_own)
        id_spans_per_doc.append(id_sp)

        for arm, q_mat in (
            ("identity", q_own),
            ("cross_doc_all", q_don),
            ("cross_doc_triggers_only", q_trig),
            ("cross_doc_roles_only", q_role),
            ("noise_all", q_noise),
        ):
            if arm == "identity":
                pt, pa = id_t, id_a
            else:
                pt, pa, _ = _run_with_queries(item, q_mat)
            for counts, (ref_t, ref_a) in ((b1_counts_gold[arm], (gold_t, gold_a)), (b1_counts_id[arm], (id_t, id_a))):
                counts["t_tp"] += len(pt & ref_t)
                counts["t_p"] += len(pt)
                counts["t_g"] += len(ref_t)
                counts["a_tp"] += len(pa & ref_a)
                counts["a_p"] += len(pa)
                counts["a_g"] += len(ref_a)

    # ------------------------------------------------------------------
    # Target B2: Cross-document DIFFERENT-query transfer (role X <- donor role Y, trigger X <- donor trigger Y)
    # ------------------------------------------------------------------
    b2_role = {"swap_cross_doc": [], "noise": [], "random_third_role": []}
    b2_trig = {"swap_cross_doc": [], "noise": [], "random_third_event": []}

    for i, item in enumerate(cached):
        donor = cached[(i + 1) % n_docs]
        q_own = item["core"]["query_states"]
        q_don = donor["core"]["query_states"]
        id_sp = id_spans_per_doc[i]

        # Role transfer: up to 1 qualifying pair per (doc, task) so docs are weighted evenly.
        for task_name, r_qids in role_qids_by_task.items():
            chosen_pair = None
            for idx1 in range(len(r_qids)):
                for idx2 in range(idx1 + 1, len(r_qids)):
                    qx, qy = r_qids[idx1], r_qids[idx2]
                    sx, sy = id_sp[qx], id_sp[qy]
                    if (sx - sy) and (sy - sx):
                        chosen_pair = (qx, qy)
                        break
                if chosen_pair is not None:
                    break
            if chosen_pair is None:
                continue
            qx, qy = chosen_pair
            thirds = [q for q in r_qids if q not in (qx, qy)]
            qz = thirds[0] if thirds else qx
            for arm, vec in (
                ("swap_cross_doc", q_don[0, qy]),
                ("noise", matched_norm_noise(q_own[0, qx], gen_b)),
                ("random_third_role", q_don[0, qz]),
            ):
                q_mod = q_own.clone()
                q_mod[0, qx] = vec
                _, _, sp_mod = _run_with_queries(item, q_mod)
                b2_role[arm].append(single_slot_transfer_scores(sp_mod[qx], id_sp[qx], id_sp[qy]))

        # Trigger transfer across two distinct event types in the same doc.
        chosen_ev = None
        for idx1 in range(len(trigger_qids)):
            for idx2 in range(idx1 + 1, len(trigger_qids)):
                qx, qy = trigger_qids[idx1], trigger_qids[idx2]
                sx, sy = id_sp[qx], id_sp[qy]
                if (sx - sy) and (sy - sx):
                    chosen_ev = (qx, qy)
                    break
            if chosen_ev is not None:
                break
        if chosen_ev is not None:
            qx, qy = chosen_ev
            thirds = [q for q in trigger_qids if q not in (qx, qy)]
            qz = thirds[0] if thirds else qx
            for arm, vec in (
                ("swap_cross_doc", q_don[0, qy]),
                ("noise", matched_norm_noise(q_own[0, qx], gen_b)),
                ("random_third_event", q_don[0, qz]),
            ):
                q_mod = q_own.clone()
                q_mod[0, qx] = vec
                _, _, sp_mod = _run_with_queries(item, q_mod)
                b2_trig[arm].append(single_slot_transfer_scores(sp_mod[qx], id_sp[qx], id_sp[qy]))

    def _agg_micro(c: Dict[str, int]) -> Dict[str, float]:
        def _f1(tp, p, g):
            pr = tp / p if p else 0.0
            rc = tp / g if g else 0.0
            return (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        return {
            "trigger_f1": _f1(c["t_tp"], c["t_p"], c["t_g"]),
            "arg_f1": _f1(c["a_tp"], c["a_p"], c["a_g"]),
            "trigger_tp": c["t_tp"],
            "trigger_pred": c["t_p"],
            "trigger_gold": c["t_g"],
            "arg_tp": c["a_tp"],
            "arg_pred": c["a_p"],
            "arg_gold": c["a_g"],
        }

    def _agg_transfer(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
        return {
            "n": len(rows),
            "adopt_other": _mean([r["adopt_other"] for r in rows]),
            "keep_own": _mean([r["keep_own"] for r in rows]),
            "net_flip": _mean([r["net_flip"] for r in rows]),
        }

    summary = {
        "model": args.model,
        "data": args.data,
        "docs": n_docs,
        "thresholds": {"thr": thr, "event_thr": event_thr, "field_thr": field_thr},
        "target_A_trigger_self_swap": {
            "n_pairs": len(qualifying_pairs),
            "mean_pair_cosine": _mean(cos_swaps),
            "mean_pair_token_distance": _mean(span_dists),
            "link_junction_mean_abs_bilinear": (
                geo_stats_total["bilinear_abs_sum"] / max(geo_stats_total["count"], 1)
            ),
            "link_junction_mean_abs_geo": (
                geo_stats_total["geo_abs_sum"] / max(geo_stats_total["count"], 1)
            ),
            "arms": {
                arm: {
                    **_agg_transfer(a_results[arm]),
                    "mean_logit_flip_delta": _mean(a_logit_deltas[arm]),
                }
                for arm in arm_names
            },
            "no_geo_vs_own_identity": {
                k: _agg_transfer(v) for k, v in no_geo_self_scores.items()
            },
        },
        "target_B1_query_portability": {
            "mean_cross_doc_same_query_cosine": _mean(q_cos_same),
            "vs_gold_surface_strict_micro_f1": {arm: _agg_micro(b1_counts_gold[arm]) for arm in b1_arms},
            "vs_identity_strict_micro_f1": {arm: _agg_micro(b1_counts_id[arm]) for arm in b1_arms},
        },
        "target_B2_query_cross_doc_transfer": {
            "role_query_swap": {k: _agg_transfer(v) for k, v in b2_role.items()},
            "trigger_query_swap": {k: _agg_transfer(v) for k, v in b2_trig.items()},
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"[plato-step1] DONE wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
