"""Unit tests for the Step-1 Plato self-swap prototype helpers."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools" / "prototypes"))
import plato_trigger_swap as pts  # noqa: E402


def test_matched_norm_noise_preserves_norm_and_is_seeded():
    state = torch.tensor([3.0, 4.0, 0.0, 0.0])
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    n1 = pts.matched_norm_noise(state, g1)
    n2 = pts.matched_norm_noise(state, g2)
    assert torch.equal(n1, n2)
    assert torch.allclose(n1.norm(), state.norm(), atol=1e-5)
    assert not torch.allclose(n1, state)


def test_select_disjoint_decoded_drops_overlapping_lower_scoring_spans():
    recs = [
        SimpleNamespace(anchor_span=(9, 10), score=0.95),
        SimpleNamespace(anchor_span=(9, 11), score=0.90),
        SimpleNamespace(anchor_span=(20, 21), score=0.80),
        SimpleNamespace(anchor_span=None, score=0.99),
    ]
    kept = pts.select_disjoint_decoded(recs)
    assert [r.anchor_span for r in kept] == [(9, 10), (20, 21)]


def test_directional_transfer_scores_ignores_shared_arguments():
    id_a = {(1, (0, 1)), (2, (5, 6))}
    id_b = {(1, (0, 1)), (2, (10, 11))}
    # Full flip: A gets B's exclusive arg, B gets A's exclusive arg.
    flipped = pts.directional_transfer_scores(id_b, id_a, id_a, id_b)
    assert flipped["adopt_other"] == pytest.approx(1.0)
    assert flipped["keep_own"] == pytest.approx(0.0)
    assert flipped["net_flip"] == pytest.approx(1.0)
    # No change: shared arg (1, (0, 1)) must NOT give adopt_other > 0.
    unchanged = pts.directional_transfer_scores(id_a, id_b, id_a, id_b)
    assert unchanged["adopt_other"] == pytest.approx(0.0)
    assert unchanged["keep_own"] == pytest.approx(1.0)
    assert unchanged["net_flip"] == pytest.approx(-1.0)


def test_directional_transfer_scores_rejects_subset_pairs():
    id_a = {(1, (0, 1))}
    id_b = {(1, (0, 1)), (2, (5, 6))}
    with pytest.raises(ValueError):
        pts.directional_transfer_scores(id_a, id_b, id_a, id_b)


def test_link_junction_probe_logs_terms_and_can_zero_geo():
    from gliner2.models.boundary.records import LinkJunction

    torch.manual_seed(0)
    link = LinkJunction(hidden_size=8, dim=4, geom_dim=16)
    # Initialize v and geom_q non-zero so both terms are measurable.
    with torch.no_grad():
        link.v.weight.fill_(0.5)
        link.geom_q.weight.fill_(0.5)
    inst = torch.randn(2, 8)
    fq = torch.randn(1, 8)
    cand = [torch.randn(3, 8)]
    inst_spans = torch.tensor([[0, 1], [10, 11]])
    field_spans = [torch.tensor([[1, 2], [5, 6], [11, 12]])]

    with pts.link_junction_probe(link, zero_geo=False) as stats_full:
        out_full = link(inst, fq, cand, inst_spans, field_spans)
    with pts.link_junction_probe(link, zero_geo=True) as stats_no_geo:
        out_no_geo = link(inst, fq, cand, inst_spans, field_spans)

    assert stats_full["count"] == 6
    assert stats_full["bilinear_abs_sum"] > 0
    assert stats_full["geo_abs_sum"] > 0
    assert stats_no_geo["count"] == 6
    assert not torch.allclose(out_full[0], out_no_geo[0])
