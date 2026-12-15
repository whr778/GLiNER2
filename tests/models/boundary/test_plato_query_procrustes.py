"""Unit tests for Step-2 Plato's Key cross-model query Procrustes alignment."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

_PROTO_DIR = Path(__file__).resolve().parents[3] / "tools" / "prototypes"
if str(_PROTO_DIR) not in sys.path:
    sys.path.insert(0, str(_PROTO_DIR))

from plato_query_procrustes import (  # noqa: E402
    build_disjoint_fit_schema,
    dark_memory_stats,
    fit_orthogonal_procrustes,
    random_orthogonal_map,
    shuffled_procrustes_map,
    verify_split_disjointness,
)


def _haar_orthogonal(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    return q * signs.unsqueeze(0)


def test_procrustes_recovers_exact_orthogonal_rotation_and_scale():
    d = 32
    gen = torch.Generator().manual_seed(7)
    r_true = _haar_orthogonal(d, seed=11)
    scale_true = 1.75
    mu_a_true = torch.randn((d,), generator=gen, dtype=torch.float64)
    mu_b_true = torch.randn((d,), generator=gen, dtype=torch.float64)

    z_a_fit = mu_a_true + torch.randn((128, d), generator=gen, dtype=torch.float64)
    z_b_fit = mu_b_true + scale_true * ((z_a_fit - mu_a_true) @ r_true.t())

    pmap = fit_orthogonal_procrustes(z_a_fit.float(), z_b_fit.float())
    ortho_err = torch.linalg.norm(pmap.rotation.t() @ pmap.rotation - torch.eye(d, dtype=torch.float64))
    assert ortho_err.item() < 1e-10
    assert abs(pmap.scale - scale_true) < 1e-5

    z_a_held = (mu_a_true + torch.randn((25, d), generator=gen, dtype=torch.float64)).float()
    z_b_held = (mu_b_true + scale_true * ((z_a_held.double() - mu_a_true) @ r_true.t())).float()
    z_hat = pmap.transform(z_a_held)
    assert z_hat.dtype == torch.float32
    assert torch.allclose(z_hat, z_b_held, atol=1e-4)


def test_pca_procrustes_and_controls_differ():
    d = 32
    gen = torch.Generator().manual_seed(13)
    r_true = _haar_orthogonal(d, seed=19)
    # Rank-8 latent structure + tiny isotropic noise.
    basis = _haar_orthogonal(d, seed=23)[:, :8]
    latent = torch.randn((120, 8), generator=gen, dtype=torch.float64)
    z_a = latent @ basis.t()
    z_b = 2.0 * (z_a @ r_true.t())

    p_full = fit_orthogonal_procrustes(z_a, z_b)
    p_pc8 = fit_orthogonal_procrustes(z_a, z_b, pca_rank=8)
    p_rand = random_orthogonal_map(z_a, z_b, seed=99)
    p_shuf = shuffled_procrustes_map(z_a, z_b, seed=99)

    z_a_test = (torch.randn((20, 8), generator=gen, dtype=torch.float64) @ basis.t())
    z_b_test = 2.0 * (z_a_test @ r_true.t())

    err_full = torch.linalg.norm(p_full.transform(z_a_test) - z_b_test).item()
    err_pc8 = torch.linalg.norm(p_pc8.transform(z_a_test) - z_b_test).item()
    err_rand = torch.linalg.norm(p_rand.transform(z_a_test) - z_b_test).item()
    err_shuf = torch.linalg.norm(p_shuf.transform(z_a_test) - z_b_test).item()

    assert err_full < 1e-6
    assert err_pc8 < 1e-6
    assert err_rand > 5.0
    assert err_shuf > 5.0


def test_build_disjoint_fit_schema_eliminates_all_heldout_labels():
    default_events = {
        "Cyber.Databreach": ["Attacker", "Victim"],
        "cyber.ransom": ["Tool", "Money"],
        "Conflict.Attack": ["Attacker", "Target", "Instrument"],
        "OnlyHeldoutRoles": ["victim", "ATTACKER"],
        "Life.Born": ["Person", "Place"],
    }
    heldout = {
        "Cyber.Databreach": ["Attacker", "Victim"],
        "Cyber.Ransom": ["Tool"],
    }
    fit, stats = build_disjoint_fit_schema(default_events, heldout)
    assert stats["event_overlap"] == 0
    assert stats["role_overlap"] == 0
    assert "Cyber.Databreach" not in fit
    assert "cyber.ransom" not in fit
    assert "OnlyHeldoutRoles" not in fit
    assert fit["Conflict.Attack"] == ["Target", "Instrument"]
    assert fit["Life.Born"] == ["Person", "Place"]
    assert stats["fit_events"] == 2
    assert stats["fit_queries"] == 2 + 4


def test_dark_memory_stats_partitions_gold_correctly():
    gold = {("E", "a"), ("E", "b"), ("E", "c"), ("E", "d")}
    recip = {("E", "a"), ("E", "b"), ("E", "fp_r")}
    donor = {("E", "b"), ("E", "c"), ("E", "fp_d")}
    # Arm recovers dark memory "c" and retains "b" (loses "a").
    arm = {("E", "b"), ("E", "c")}

    st = dark_memory_stats(arm, recip, donor, gold)
    assert st["gold"] == 4
    assert st["both_right"] == 1
    assert st["dark_total"] == 1
    assert st["dark_recovered"] == 1
    assert st["recip_only"] == 1
    assert st["recip_tp"] == 2
    assert st["recip_retained"] == 1


def test_verify_split_disjointness_catches_contamination(tmp_path: Path):
    def _write(name: str, texts):
        p = tmp_path / name
        p.write_text(
            "\n".join(json.dumps({"input": t}) for t in texts) + "\n",
            encoding="utf-8",
        )
        return p

    tr = _write("tr.jsonl", ["doc one", "doc two"])
    va = _write("va.jsonl", ["doc three"])
    te = _write("te.jsonl", ["doc four"])
    ok = verify_split_disjointness(tr, va, te)
    assert ok["overlap_train_val"] == 0
    assert ok["overlap_train_test"] == 0
    assert ok["overlap_val_test"] == 0

    va_bad = _write("va_bad.jsonl", ["doc two"])
    with pytest.raises(AssertionError, match="Cross-split contamination"):
        verify_split_disjointness(tr, va_bad, te)
