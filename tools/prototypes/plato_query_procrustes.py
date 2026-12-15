"""Step-2 cross-model Plato's Key on GLiNER2 event ``query_states``.

Tests whether a closed-form orthogonal Procrustes rotation + global Frobenius
scale (Stanford Hazy Research, "Plato's Key", Nov 2026) fit ONLY on non-CASIE
event/role queries transfers unseen CASIE event queries from a donor extractor
(same-family or cross-family) into a frozen ``BoundaryExtractor`` recipient.

Key methodological invariants:
  - Train / val / blind-test splits are verified 100% disjoint; blind test is
    never read for fitting or scoring.
  - Zero CASIE label leakage: every CASIE event name and every CASIE role name
    is excluded (case-insensitively) from the Procrustes fit set, asserted as a
    hard gate.
  - Fit queries are encoded on disjoint short texts from ``casie.train.jsonl``;
    evaluation runs on ``casie.val.jsonl``.
  - Every arm is paired with ``recipient_identity``, ``donor_standalone``,
    ``donor_unrotated``, ``shuffled_procrustes``, and ``random_rotation``
    controls, plus a deterministic geometric treatment gate.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import scipy.linalg
import torch
import torch.nn.functional as F

# Ensure sibling prototype helpers are importable when invoked as a script.
_PROTO_DIR = Path(__file__).resolve().parent
if str(_PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTO_DIR))

from plato_trigger_swap import (  # noqa: E402
    _decode_one,
    _gold_surface_sets,
    _spans_to_text_set,
    micro_f1,
)


@dataclass
class ProcrustesMap:
    """Closed-form orthogonal Procrustes alignment with Frobenius global scale.

    Maps donor row vectors ``z_a`` to recipient space via:
        ``z_hat = mu_b + scale * ((z_a - mu_a) [ @ V_k @ V_k.T ]) @ rotation.T``
    where ``rotation = U @ V.T`` from SVD of ``(Z_b - mu_b).T @ (Z_a - mu_a)``.
    """

    mu_a: torch.Tensor
    mu_b: torch.Tensor
    rotation: torch.Tensor
    scale: float
    pca_basis: Optional[torch.Tensor] = None

    def transform(self, z_a: torch.Tensor) -> torch.Tensor:
        """Apply the map to ``(..., d)`` donor states, preserving input dtype/device."""
        orig_dtype = z_a.dtype
        orig_device = z_a.device
        x = z_a.detach().cpu().to(torch.float64) - self.mu_a
        if self.pca_basis is not None:
            x = (x @ self.pca_basis) @ self.pca_basis.t()
        out = self.mu_b + self.scale * (x @ self.rotation.t())
        return out.to(dtype=orig_dtype).to(device=orig_device)


def fit_orthogonal_procrustes(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    *,
    pca_rank: Optional[int] = None,
) -> ProcrustesMap:
    """Fit exact closed-form orthogonal Procrustes ``R`` and Frobenius scale ``s``."""
    if z_a.ndim != 2 or z_b.ndim != 2 or z_a.shape != z_b.shape:
        raise ValueError(f"Expected matching 2D matrices, got {tuple(z_a.shape)} vs {tuple(z_b.shape)}")
    a = z_a.detach().cpu().to(torch.float64)
    b = z_b.detach().cpu().to(torch.float64)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Non-finite values in Procrustes fit matrices.")

    mu_a = a.mean(dim=0)
    mu_b = b.mean(dim=0)
    ac = a - mu_a
    bc = b - mu_b

    norm_a = float(torch.linalg.norm(ac, ord="fro").item())
    norm_b = float(torch.linalg.norm(bc, ord="fro").item())
    if norm_a <= 1e-12 or norm_b <= 1e-12:
        raise ValueError(f"Degenerate zero-variance fit matrix (norm_a={norm_a}, norm_b={norm_b}).")

    pca_basis: Optional[torch.Tensor] = None
    ac_fit = ac
    if pca_rank is not None:
        _, _, vh_np = scipy.linalg.svd(ac.numpy(), full_matrices=False, lapack_driver="gesvd")
        vh = torch.from_numpy(vh_np)
        k = min(int(pca_rank), vh.shape[0])
        pca_basis = vh[:k].t().contiguous()
        ac_fit = (ac @ pca_basis) @ pca_basis.t()
        norm_a = float(torch.linalg.norm(ac_fit, ord="fro").item())

    cross = bc.t() @ ac_fit
    u_np, _, vh_np = scipy.linalg.svd(cross.numpy(), full_matrices=True, lapack_driver="gesvd")
    rotation = torch.from_numpy(u_np @ vh_np)
    ortho_err = float(
        torch.linalg.norm(rotation.t() @ rotation - torch.eye(rotation.shape[0], dtype=torch.float64), ord="fro").item()
    )
    if ortho_err > 1e-8:
        raise RuntimeError(f"Procrustes R failed orthogonality check: err={ortho_err}")

    scale = norm_b / norm_a
    return ProcrustesMap(
        mu_a=mu_a,
        mu_b=mu_b,
        rotation=rotation,
        scale=scale,
        pca_basis=pca_basis,
    )


def random_orthogonal_map(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    *,
    seed: int,
) -> ProcrustesMap:
    """Control map with exact ``mu_a, mu_b, scale`` and a seeded Haar-orthogonal ``R``."""
    base = fit_orthogonal_procrustes(z_a, z_b)
    d = base.rotation.shape[0]
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn((d, d), generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(g)
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    r_rand = q * signs.unsqueeze(0)
    return ProcrustesMap(
        mu_a=base.mu_a,
        mu_b=base.mu_b,
        rotation=r_rand,
        scale=base.scale,
    )


def shuffled_procrustes_map(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    *,
    seed: int,
) -> ProcrustesMap:
    """Control Procrustes fit on randomly permuted ``(z_a, z_b)`` correspondences."""
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(z_a.shape[0], generator=gen)
    return fit_orthogonal_procrustes(z_a[perm], z_b)


def verify_split_disjointness(
    train_path: Path, val_path: Path, test_path: Path
) -> Dict[str, Any]:
    """Verify train/val/test JSONL splits have zero cross-split text overlap."""
    splits: Dict[str, Tuple[int, Set[str]]] = {}
    for name, path in (("train", train_path), ("val", val_path), ("test", test_path)):
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        texts = [r["input"].strip() for r in rows]
        splits[name] = (len(rows), set(texts))

    tv = len(splits["train"][1] & splits["val"][1])
    tt = len(splits["train"][1] & splits["test"][1])
    vt = len(splits["val"][1] & splits["test"][1])
    if tv or tt or vt:
        raise AssertionError(
            f"Cross-split contamination detected: train&val={tv}, train&test={tt}, val&test={vt}"
        )
    return {
        "train_rows": splits["train"][0],
        "train_unique": len(splits["train"][1]),
        "val_rows": splits["val"][0],
        "val_unique": len(splits["val"][1]),
        "test_rows": splits["test"][0],
        "test_unique": len(splits["test"][1]),
        "overlap_train_val": tv,
        "overlap_train_test": tt,
        "overlap_val_test": vt,
    }


def build_disjoint_fit_schema(
    default_events: Dict[str, Sequence[str]],
    heldout_events: Dict[str, Sequence[str]],
) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """Filter ``default_events`` to have ZERO event-name and ZERO role-name overlap with ``heldout_events``."""
    held_ev_lower = {k.lower() for k in heldout_events}
    held_role_lower = {
        r.lower() for roles in heldout_events.values() for r in roles
    }
    fit: Dict[str, List[str]] = {}
    for ev, roles in sorted(default_events.items()):
        if ev.lower() in held_ev_lower:
            continue
        clean_roles = [r for r in roles if r.lower() not in held_role_lower]
        if clean_roles:
            fit[ev] = clean_roles

    fit_ev_lower = {k.lower() for k in fit}
    fit_role_lower = {r.lower() for roles in fit.values() for r in roles}
    ev_overlap = len(fit_ev_lower & held_ev_lower)
    role_overlap = len(fit_role_lower & held_role_lower)
    if ev_overlap != 0 or role_overlap != 0:
        raise AssertionError(f"Label leakage in fit schema: ev={ev_overlap}, role={role_overlap}")

    n_triggers = len(fit)
    n_roles = sum(len(v) for v in fit.values())
    return fit, {
        "heldout_events": len(heldout_events),
        "heldout_roles_unique": len(held_role_lower),
        "heldout_queries": len(heldout_events) + sum(len(v) for v in heldout_events.values()),
        "fit_events": n_triggers,
        "fit_role_slots": n_roles,
        "fit_queries": n_triggers + n_roles,
        "event_overlap": ev_overlap,
        "role_overlap": role_overlap,
    }


def dark_memory_stats(
    arm_pred: Set[Any],
    recip_pred: Set[Any],
    donor_pred: Set[Any],
    gold: Set[Any],
) -> Dict[str, Any]:
    """Plato's Key §3 dark-memory recovery + recipient-gold retention counters."""
    recip_tp = gold & recip_pred
    donor_tp = gold & donor_pred
    dark = donor_tp - recip_tp
    both = donor_tp & recip_tp
    recip_only = recip_tp - donor_tp
    dark_recovered = dark & arm_pred
    recip_retained = recip_tp & arm_pred
    return {
        "gold": len(gold),
        "both_right": len(both),
        "dark_total": len(dark),
        "dark_recovered": len(dark_recovered),
        "recip_only": len(recip_only),
        "recip_tp": len(recip_tp),
        "recip_retained": len(recip_retained),
    }


def _agg_dark(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    tot = {k: sum(r[k] for r in rows) for k in ("gold", "both_right", "dark_total", "dark_recovered", "recip_only", "recip_tp", "recip_retained")}
    tot["dark_recovery_rate"] = (
        tot["dark_recovered"] / tot["dark_total"] if tot["dark_total"] else 0.0
    )
    tot["recip_retention_rate"] = (
        tot["recip_retained"] / tot["recip_tp"] if tot["recip_tp"] else 0.0
    )
    return tot


def _extract_query_matrix(
    model,
    text: str,
    event_schema: Dict[str, List[str]],
    *,
    device: str,
) -> Tuple[torch.Tensor, List[Tuple[str, str]]]:
    """Extract ``(Q, D)`` query vectors and ``(event_type, field_name)`` tags for Boundary or Span extractors."""
    from gliner2.training.trainer import ExtractorCollator

    schema = model.create_schema().events(event_schema)
    schema_dicts, _ = model._build_schema_dicts_and_metadata([schema])

    if model.architecture == "boundary":
        collator = ExtractorCollator(
            model.processor,
            is_training=False,
            architecture=model.architecture,
            event_records=model._event_records(),
        )
        batch = collator([(text, schema_dicts[0])])
        with torch.no_grad():
            core = model._encode_core(batch)
        q = core["query_states"][0].detach().cpu()
        tags = [(s["task_name"], s["field_name"]) for s in core["ext_specs"][0]]
        return q, tags

    collator = ExtractorCollator(model.processor, is_training=False)
    batch = collator([(text, schema_dicts[0])]).to(device)
    with torch.no_grad():
        _, all_schema_embs = model._encode_batch(batch)
    vecs: List[torch.Tensor] = []
    tags = []
    for (ev_name, roles), embs in zip(event_schema.items(), all_schema_embs[0]):
        # SpanExtractor schema_embs layout: [P] event_name, [V] trigger, [V] role_1, ...
        expected = 2 + len(roles)
        if len(embs) != expected:
            raise RuntimeError(
                f"SpanExtractor schema_embs mismatch for {ev_name}: got {len(embs)}, expected {expected}"
            )
        vecs.append(embs[1].detach().cpu())
        tags.append((ev_name, "trigger"))
        for r_idx, r_name in enumerate(roles):
            vecs.append(embs[2 + r_idx].detach().cpu())
            tags.append((ev_name, r_name))
    return torch.stack(vecs, dim=0), tags


def _collect_fit_pairs(
    donor,
    recipient,
    fit_schema: Dict[str, List[str]],
    anchor_texts: Sequence[str],
    *,
    chunk_size: int,
    device: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode non-CASIE fit queries in chunks on both models and verify exact tag alignment."""
    ev_items = list(fit_schema.items())
    chunks = [dict(ev_items[i : i + chunk_size]) for i in range(0, len(ev_items), chunk_size)]
    qa_list: List[torch.Tensor] = []
    qb_list: List[torch.Tensor] = []
    for text in anchor_texts:
        for ch in chunks:
            qa, tags_a = _extract_query_matrix(donor, text, ch, device=device)
            qb, tags_b = _extract_query_matrix(recipient, text, ch, device=device)
            if tags_a != tags_b:
                raise RuntimeError(f"Fit query tag mismatch: {tags_a[:3]} vs {tags_b[:3]}")
            qa_list.append(qa)
            qb_list.append(qb)
    return torch.cat(qa_list, dim=0), torch.cat(qb_list, dim=0)


def _extract_donor_standalone(
    donor,
    text: str,
    donor_schema: Dict[str, List[str]],
    ev_to_recip: Dict[str, str],
    role_to_recip: Dict[Tuple[str, str], str],
) -> Tuple[Set[Tuple[str, str]], Set[Tuple[str, str, str]]]:
    """Run donor's own ``extract_events`` and map surfaces into recipient's canonical label space."""
    defaults = getattr(donor.config, "inference_defaults", None)
    if defaults:
        res = donor.extract_events(text, donor_schema)
    else:
        res = donor.extract_events(text, donor_schema, threshold=0.5)
    ev_out = res.get("event_extraction") or {}
    trigs: Set[Tuple[str, str]] = set()
    args: Set[Tuple[str, str, str]] = set()
    for d_ev, instances in ev_out.items():
        r_ev = ev_to_recip.get(d_ev, d_ev)
        if not isinstance(instances, list):
            continue
        for inst in instances:
            if not isinstance(inst, dict):
                continue
            for item in inst.get("triggers") or []:
                s = item.get("text", "") if isinstance(item, dict) else str(item or "")
                if s.strip():
                    trigs.add((r_ev, s.strip().lower()))
            for a in inst.get("arguments") or []:
                if not isinstance(a, dict):
                    continue
                d_role = a.get("role")
                if not d_role:
                    continue
                r_role = role_to_recip.get((d_ev, d_role), d_role)
                ent = a.get("entity")
                s = ent.get("text", "") if isinstance(ent, dict) else str(ent or "")
                if s.strip():
                    args.add((r_ev, r_role, s.strip().lower()))
    return trigs, args


def _agg_micro_counts(c: Dict[str, int]) -> Dict[str, Any]:
    def _prf(tp: int, p: int, g: int) -> Tuple[float, float, float]:
        pr = tp / p if p else 0.0
        rc = tp / g if g else 0.0
        f1 = (2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0
        return pr, rc, f1

    tp_p, tp_r, tp_f1 = _prf(c["t_tp"], c["t_p"], c["t_g"])
    ap_p, ap_r, ap_f1 = _prf(c["a_tp"], c["a_p"], c["a_g"])
    return {
        "trigger_p": tp_p,
        "trigger_r": tp_r,
        "trigger_f1": tp_f1,
        "arg_p": ap_p,
        "arg_r": ap_r,
        "arg_f1": ap_f1,
        "trigger_tp": c["t_tp"],
        "trigger_pred": c["t_p"],
        "trigger_gold": c["t_g"],
        "arg_tp": c["a_tp"],
        "arg_pred": c["a_p"],
        "arg_gold": c["a_g"],
    }


def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", required=True, help="Donor checkpoint path or HF snapshot dir")
    parser.add_argument("--recipient", default="/Volumes/Development/tmp/gliner2-eb23a")
    parser.add_argument("--train-data", default="data/casie.train.jsonl")
    parser.add_argument("--val-data", default="data/casie.val.jsonl")
    parser.add_argument("--test-data", default="data/casie.test.jsonl")
    parser.add_argument("--max-docs", type=int, default=95, help="Number of val docs to evaluate")
    parser.add_argument("--fit-docs", type=int, default=2, help="Number of train anchor docs for Procrustes fit")
    parser.add_argument("--fit-chunk-size", type=int, default=10)
    parser.add_argument("--pca-rank", type=int, default=256)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    from gliner2 import AutoExtractor
    from gliner2.inference.label_map import apply_label_map
    from gliner2.models.boundary.engine import (
        resolve_record_field_threshold,
        resolve_record_threshold,
    )
    from gliner2.training.trainer import ExtractorCollator

    t0 = time.time()
    split_check = verify_split_disjointness(
        Path(args.train_data), Path(args.val_data), Path(args.test_data)
    )
    print(f"[split-gate] {json.dumps(split_check)}", flush=True)

    print(f"[plato-step2] loading recipient {args.recipient} on {args.device}", flush=True)
    recip = AutoExtractor.from_pretrained(args.recipient, map_location=args.device, local_files_only=True)
    recip.eval()
    recip.processor.change_mode(is_training=False)

    print(f"[plato-step2] loading donor {args.donor} on {args.device}", flush=True)
    donor = AutoExtractor.from_pretrained(args.donor, map_location=args.device, local_files_only=True)
    donor.eval()
    donor.processor.change_mode(is_training=False)

    r_cfg = recip.config
    r_lm = getattr(r_cfg, "label_map", None)
    r_ls = getattr(r_cfg, "label_style", None)
    d_cfg = donor.config
    d_lm = getattr(d_cfg, "label_map", None)
    d_ls = getattr(d_cfg, "label_style", None)

    per_head = (r_cfg.inference_defaults or {}).get("per_head_thresholds") or {}
    thr = float((r_cfg.inference_defaults or {}).get("threshold", 0.5))
    settings = recip.boundary_settings
    event_thr = resolve_record_threshold(settings, per_head.get("event", thr))
    field_thr = resolve_record_field_threshold(settings, per_head.get("event_argument", event_thr))

    # Build raw CASIE schema from val, then map cleanly for recipient AND donor (preserving 1-to-1 slot alignment).
    val_all = [json.loads(line) for line in open(args.val_data, encoding="utf-8")]
    val_recs = val_all[: args.max_docs]
    raw_events: Dict[str, Set[str]] = {}
    for rec in val_all:
        for ev in (rec.get("output") or {}).get("events") or []:
            et = ev.get("event_type")
            if not et:
                continue
            roles = raw_events.setdefault(et, set())
            for a in ev.get("arguments") or []:
                if isinstance(a, dict) and a.get("role"):
                    roles.add(a["role"])
    raw_schema = {"events": {k: sorted(v) for k, v in sorted(raw_events.items())}}
    recip_mapped, _ = apply_label_map(raw_schema, r_lm, r_ls)
    recip_casie_events: Dict[str, List[str]] = recip_mapped["events"]

    # Map each raw event/role into donor's native spelling in the EXACT SAME ORDER as recipient's slots.
    donor_casie_events: Dict[str, List[str]] = {}
    ev_to_recip: Dict[str, str] = {}
    role_to_recip: Dict[Tuple[str, str], str] = {}
    for raw_ev, raw_roles in raw_schema["events"].items():
        rm, _ = apply_label_map({"events": {raw_ev: raw_roles}}, r_lm, r_ls)
        r_ev = next(iter(rm["events"]))
        r_roles = rm["events"][r_ev]
        if d_lm is not None or d_ls is not None:
            dm, _ = apply_label_map({"events": {raw_ev: raw_roles}}, d_lm, d_ls)
            d_ev = next(iter(dm["events"]))
            d_roles = dm["events"][d_ev]
        else:
            d_ev = raw_ev
            d_roles = list(raw_roles)
        # Preserve recipient's exact role order for slot alignment.
        pair_map = dict(zip(r_roles, d_roles))
        ordered_d_roles = [pair_map[r] for r in recip_casie_events[r_ev]]
        donor_casie_events[d_ev] = ordered_d_roles
        ev_to_recip[d_ev] = r_ev
        for dr, rr in zip(ordered_d_roles, recip_casie_events[r_ev]):
            role_to_recip[(d_ev, dr)] = rr

    # Build zero-overlap non-CASIE fit schema from recipient's default_schema.
    default_events = (getattr(r_cfg, "default_schema", None) or {}).get("events") or {}
    fit_schema, leak_stats = build_disjoint_fit_schema(default_events, recip_casie_events)
    # Also ensure donor's raw CASIE spellings cannot sneak into fit_schema.
    _, donor_leak = build_disjoint_fit_schema(fit_schema, donor_casie_events)
    if donor_leak["event_overlap"] != 0 or donor_leak["role_overlap"] != 0:
        fit_schema, leak_stats = build_disjoint_fit_schema(
            fit_schema,
            {**recip_casie_events, **donor_casie_events},
        )
    print(f"[leakage-gate] {json.dumps(leak_stats)}", flush=True)

    # Pick shortest unique anchor docs from casie.train.jsonl for Procrustes fitting.
    train_rows = [json.loads(line) for line in open(args.train_data, encoding="utf-8")]
    train_sorted = sorted(train_rows, key=lambda r: len(r["input"].split()))
    anchor_texts = [r["input"] for r in train_sorted[: args.fit_docs]]
    print(
        f"[plato-step2] fitting Procrustes on {leak_stats['fit_events']} non-CASIE events "
        f"({leak_stats['fit_queries']} queries x {len(anchor_texts)} train anchor docs)...",
        flush=True,
    )
    t_fit = time.time()
    qa_fit, qb_fit = _collect_fit_pairs(
        donor,
        recip,
        fit_schema,
        anchor_texts,
        chunk_size=args.fit_chunk_size,
        device=args.device,
    )
    proc_full = fit_orthogonal_procrustes(qa_fit, qb_fit)
    proc_pc = fit_orthogonal_procrustes(qa_fit, qb_fit, pca_rank=args.pca_rank)
    proc_shuf = shuffled_procrustes_map(qa_fit, qb_fit, seed=args.seed + 1)
    proc_rand = random_orthogonal_map(qa_fit, qb_fit, seed=args.seed + 2)

    mu_b_fit = proc_full.mu_b.float()
    qb_fit_c = qb_fit.float() - mu_b_fit
    fit_cos_before = float(F.cosine_similarity(qa_fit.float(), qb_fit.float(), dim=-1).mean().item())
    fit_cos_after = float(F.cosine_similarity(proc_full.transform(qa_fit).float(), qb_fit.float(), dim=-1).mean().item())
    fit_cos_pc = float(F.cosine_similarity(proc_pc.transform(qa_fit).float(), qb_fit.float(), dim=-1).mean().item())
    fit_cos_shuf = float(F.cosine_similarity(proc_shuf.transform(qa_fit).float(), qb_fit.float(), dim=-1).mean().item())
    fit_ccos_after = float(F.cosine_similarity(proc_full.transform(qa_fit).float() - mu_b_fit, qb_fit_c, dim=-1).mean().item())
    fit_ccos_pc = float(F.cosine_similarity(proc_pc.transform(qa_fit).float() - mu_b_fit, qb_fit_c, dim=-1).mean().item())
    fit_ccos_shuf = float(F.cosine_similarity(proc_shuf.transform(qa_fit).float() - mu_b_fit, qb_fit_c, dim=-1).mean().item())
    print(
        f"[fit-gate] N={qa_fit.shape[0]} D={qa_fit.shape[1]} scale={proc_full.scale:.4f} "
        f"raw_cos={fit_cos_before:.4f} proc_cos={fit_cos_after:.4f} (centered={fit_ccos_after:.4f}) "
        f"pc{args.pca_rank}_cos={fit_cos_pc:.4f} (centered={fit_ccos_pc:.4f}) "
        f"shuf_cos={fit_cos_shuf:.4f} (centered={fit_ccos_shuf:.4f}) "
        f"({time.time() - t_fit:.1f}s)",
        flush=True,
    )

    # Prepare recipient evaluation pipeline on casie.val.jsonl.
    recip_schema_obj = recip.create_schema().events(recip_casie_events)
    schema_dicts, metadata_list = recip._build_schema_dicts_and_metadata([recip_schema_obj])
    metadata_list[0]["_per_head_thresholds"] = {k: float(v) for k, v in per_head.items()}
    recip_collator = ExtractorCollator(
        recip.processor,
        is_training=False,
        architecture=recip.architecture,
        event_records=recip._event_records(),
    )
    head = recip.record_decoder

    arm_names = (
        "recipient_identity",
        "donor_standalone",
        "donor_unrotated",
        "procrustes_heldout",
        "procrustes_pc256",
        "procrustes_roles_only",
        "procrustes_triggers_only",
        "shuffled_procrustes",
        "random_rotation",
    )
    counts_gold = {a: {"t_tp": 0, "t_p": 0, "t_g": 0, "a_tp": 0, "a_p": 0, "a_g": 0} for a in arm_names}
    counts_id = {a: {"t_tp": 0, "t_p": 0, "t_g": 0, "a_tp": 0, "a_p": 0, "a_g": 0} for a in arm_names}
    dark_trig: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}
    dark_arg: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arm_names}

    geom_arms = (
        "donor_unrotated",
        "procrustes_heldout",
        "procrustes_pc256",
        "shuffled_procrustes",
        "random_rotation",
    )
    geom_cos_all: Dict[str, List[float]] = {a: [] for a in geom_arms}
    geom_cos_trig: Dict[str, List[float]] = {a: [] for a in geom_arms}
    geom_cos_role: Dict[str, List[float]] = {a: [] for a in geom_arms}
    geom_ccos_all: Dict[str, List[float]] = {a: [] for a in geom_arms}
    geom_ccos_trig: Dict[str, List[float]] = {a: [] for a in geom_arms}
    geom_ccos_role: Dict[str, List[float]] = {a: [] for a in geom_arms}
    geom_err_sq: Dict[str, float] = {a: 0.0 for a in geom_arms}
    qb_centered_sq = 0.0

    def _run_recipient_with_queries(core, event_qmask, record_specs, rec, batch, q_override, field_names_by_qid):
        doc_offset = core["word_offsets"][0]
        with torch.no_grad():
            out = recip.boundary_head(
                core["text_states"],
                core["text_mask"],
                q_override,
                core["query_mask"],
                return_candidates=True,
                event_queries=event_qmask,
                need_candidate_states=True,
            )
            cands = out.candidates
            trigs: Set[Tuple[str, str]] = set()
            rargs: Set[Tuple[str, str, str]] = set()
            for _, spec in record_specs.items():
                if spec.mode != "natural":
                    continue
                grp = head.forward_group(spec, q_override[0], cands, 0)
                dec = _decode_one(
                    grp,
                    event_thr=event_thr,
                    field_thr=field_thr,
                    settings=settings,
                    doc_offset=doc_offset,
                )
                t_set, a_set = _spans_to_text_set(
                    dec,
                    spec,
                    rec["input"],
                    batch.start_mappings[0],
                    batch.end_mappings[0],
                    doc_offset,
                    field_names_by_qid,
                )
                trigs |= t_set
                rargs |= a_set
        return trigs, rargs

    t_eval = time.time()
    for doc_i, rec in enumerate(val_recs):
        text = rec["input"]
        gold_t, gold_a = _gold_surface_sets(rec, r_lm, r_ls)

        # Recipient encode
        batch = recip_collator([(text, schema_dicts[0])])
        with torch.no_grad():
            fwd = recip._forward_batch(batch, thr, metadata_list)
        core = fwd["core"]
        event_qmask = recip._event_query_mask(batch, core["query_mask"])
        record_specs = fwd["record_specs"][0]
        ext_specs = core["ext_specs"][0]
        field_names_by_qid = {q_i: s["field_name"] for q_i, s in enumerate(ext_specs)}
        trigger_qids = [q_i for q_i, s in enumerate(ext_specs) if s["field_name"] == "trigger"]
        role_qids = [q_i for q_i, s in enumerate(ext_specs) if s["field_name"] != "trigger"]
        recip_tags = [(s["task_name"], s["field_name"]) for s in ext_specs]

        q_b = core["query_states"]  # (1, Q, D) on device
        q_a_cpu, donor_tags = _extract_query_matrix(donor, text, donor_casie_events, device=args.device)
        mapped_donor_tags = [
            (ev_to_recip.get(e, e), "trigger" if f == "trigger" else role_to_recip.get((e, f), f))
            for e, f in donor_tags
        ]
        if mapped_donor_tags != recip_tags:
            raise RuntimeError(
                f"Val query alignment mismatch on doc {doc_i}: {mapped_donor_tags[:4]} vs {recip_tags[:4]}"
            )

        q_a = q_a_cpu.unsqueeze(0).to(device=q_b.device, dtype=q_b.dtype)
        q_proc = proc_full.transform(q_a)
        q_pc = proc_pc.transform(q_a)
        q_shuf = proc_shuf.transform(q_a)
        q_rand = proc_rand.transform(q_a)

        q_roles_only = q_b.clone()
        q_roles_only[0, role_qids] = q_proc[0, role_qids]
        q_trigs_only = q_b.clone()
        q_trigs_only[0, trigger_qids] = q_proc[0, trigger_qids]

        # Held-out geometric alignment stats (computed in float32 on CPU).
        qb0 = q_b[0].detach().cpu().float()
        mu_b32 = proc_full.mu_b.float()
        qb_centered_sq += float(((qb0 - mu_b32) ** 2).sum().item())
        for g_arm, q_hat in (
            ("donor_unrotated", q_a),
            ("procrustes_heldout", q_proc),
            ("procrustes_pc256", q_pc),
            ("shuffled_procrustes", q_shuf),
            ("random_rotation", q_rand),
        ):
            qh0 = q_hat[0].detach().cpu().float()
            cos = F.cosine_similarity(qh0, qb0, dim=-1)
            ccos = F.cosine_similarity(qh0 - mu_b32, qb0 - mu_b32, dim=-1)
            geom_cos_all[g_arm].append(float(cos.mean().item()))
            geom_cos_trig[g_arm].append(float(cos[trigger_qids].mean().item()))
            geom_cos_role[g_arm].append(float(cos[role_qids].mean().item()))
            geom_ccos_all[g_arm].append(float(ccos.mean().item()))
            geom_ccos_trig[g_arm].append(float(ccos[trigger_qids].mean().item()))
            geom_ccos_role[g_arm].append(float(ccos[role_qids].mean().item()))
            geom_err_sq[g_arm] += float(((qh0 - qb0) ** 2).sum().item())

        # Standalone predictions
        id_t, id_a = _run_recipient_with_queries(
            core, event_qmask, record_specs, rec, batch, q_b, field_names_by_qid
        )
        don_t, don_a = _extract_donor_standalone(
            donor, text, donor_casie_events, ev_to_recip, role_to_recip
        )

        arm_outputs: Dict[str, Tuple[Set[Tuple[str, str]], Set[Tuple[str, str, str]]]] = {
            "recipient_identity": (id_t, id_a),
            "donor_standalone": (don_t, don_a),
        }
        for arm, q_mat in (
            ("donor_unrotated", q_a),
            ("procrustes_heldout", q_proc),
            ("procrustes_pc256", q_pc),
            ("procrustes_roles_only", q_roles_only),
            ("procrustes_triggers_only", q_trigs_only),
            ("shuffled_procrustes", q_shuf),
            ("random_rotation", q_rand),
        ):
            arm_outputs[arm] = _run_recipient_with_queries(
                core, event_qmask, record_specs, rec, batch, q_mat, field_names_by_qid
            )

        for arm, (pt, pa) in arm_outputs.items():
            for counts, (ref_t, ref_a) in ((counts_gold[arm], (gold_t, gold_a)), (counts_id[arm], (id_t, id_a))):
                counts["t_tp"] += len(pt & ref_t)
                counts["t_p"] += len(pt)
                counts["t_g"] += len(ref_t)
                counts["a_tp"] += len(pa & ref_a)
                counts["a_p"] += len(pa)
                counts["a_g"] += len(ref_a)
            dark_trig[arm].append(dark_memory_stats(pt, id_t, don_t, gold_t))
            dark_arg[arm].append(dark_memory_stats(pa, id_a, don_a, gold_a))

        if (doc_i + 1) % 25 == 0 or (doc_i + 1) == len(val_recs):
            print(f"[plato-step2] evaluated {doc_i + 1}/{len(val_recs)} val docs ({time.time() - t_eval:.1f}s)", flush=True)

    # Emit deterministic treatment-applied gate showing held-out geometry across arms.
    heldout_geom = {
        a: {
            "mean_cos_all": _mean(geom_cos_all[a]),
            "mean_cos_triggers": _mean(geom_cos_trig[a]),
            "mean_cos_roles": _mean(geom_cos_role[a]),
            "centered_cos_all": _mean(geom_ccos_all[a]),
            "centered_cos_triggers": _mean(geom_ccos_trig[a]),
            "centered_cos_roles": _mean(geom_ccos_role[a]),
            "relative_frobenius_nrmse": (geom_err_sq[a] / max(qb_centered_sq, 1e-12)) ** 0.5,
        }
        for a in geom_arms
    }
    print(
        "[treatment-gate] heldout_centered_cos "
        + " ".join(f"{a}={heldout_geom[a]['centered_cos_all']:.4f}" for a in geom_arms),
        flush=True,
    )

    summary = {
        "donor": args.donor,
        "donor_arch": donor.architecture,
        "donor_encoder": getattr(donor.config, "model_name", None),
        "recipient": args.recipient,
        "recipient_arch": recip.architecture,
        "recipient_encoder": getattr(recip.config, "model_name", None),
        "val_data": args.val_data,
        "val_docs": len(val_recs),
        "fit_docs": len(anchor_texts),
        "pca_rank": args.pca_rank,
        "seed": args.seed,
        "noise_floor_single_run_f1": 0.02,
        "split_disjointness": split_check,
        "leakage_gate": leak_stats,
        "fit_geometry": {
            "n_fit_pairs": int(qa_fit.shape[0]),
            "hidden_dim": int(qa_fit.shape[1]),
            "frobenius_scale": proc_full.scale,
            "fit_cos_raw": fit_cos_before,
            "fit_cos_procrustes": fit_cos_after,
            "fit_cos_procrustes_pc": fit_cos_pc,
            "fit_cos_shuffled": fit_cos_shuf,
            "fit_centered_cos_procrustes": fit_ccos_after,
            "fit_centered_cos_procrustes_pc": fit_ccos_pc,
            "fit_centered_cos_shuffled": fit_ccos_shuf,
        },
        "heldout_query_geometry": heldout_geom,
        "vs_gold_surface_strict_micro_f1": {a: _agg_micro_counts(counts_gold[a]) for a in arm_names},
        "vs_recipient_identity_strict_micro_f1": {a: _agg_micro_counts(counts_id[a]) for a in arm_names},
        "dark_memory_triggers": {a: _agg_dark(dark_trig[a]) for a in arm_names},
        "dark_memory_arguments": {a: _agg_dark(dark_arg[a]) for a in arm_names},
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"[plato-step2] DONE wrote {out_path} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
