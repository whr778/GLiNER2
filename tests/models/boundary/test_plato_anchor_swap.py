"""The Plato trigger self-swap changes the two strongest states and can fail."""

import torch

from gliner2.models.boundary.records import RecordHead


def _head():
    head = RecordHead(hidden_size=4, record_dim=4, instance_queries=2)
    head._plato_anchor_swap = None
    return head


def test_unset_swap_returns_the_same_states():
    head = _head()
    states = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    logits = torch.tensor([0.2, 0.9])
    out = head._plato_anchor_states(states, logits)
    assert torch.equal(out, states)


def test_swap_exchanges_the_top_two_and_noise_does_not_copy_either():
    head = _head()
    states = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    logits = torch.tensor([0.1, 0.8, 0.4])
    head._plato_anchor_swap = "swap"
    swapped = head._plato_anchor_states(states, logits)
    assert head._plato_proof["changed"] is True
    assert head._plato_proof["pair"] == (1, 2)
    assert torch.equal(swapped[1], states[2])
    assert torch.equal(swapped[2], states[1])
    assert torch.equal(swapped[0], states[0])
    head._plato_anchor_swap = "noise"
    torch.manual_seed(0)
    noised = head._plato_anchor_states(states, logits)
    assert head._plato_proof["changed"] is True
    assert not torch.allclose(noised[1], states[1])
    assert not torch.allclose(noised[1], states[2])
    assert torch.allclose(noised[1].norm(), states[1].norm())


def test_swap_skips_a_single_trigger():
    head = _head()
    states = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    logits = torch.tensor([0.4])
    head._plato_anchor_swap = "swap"
    out = head._plato_anchor_states(states, logits)
    assert torch.equal(out, states)
    assert head._plato_proof == {"mode": "swap", "n": 1, "changed": False}
