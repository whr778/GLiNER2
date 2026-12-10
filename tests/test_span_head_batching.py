"""Numerical parity and correctness tests for batched count_embed and packed span scoring."""

from __future__ import annotations

import pytest
import torch

from gliner2.layers import CountLSTM, CountLSTMoE, CountLSTMv2, SpanMarkerV0


@pytest.mark.parametrize("cls", [CountLSTM, CountLSTMv2, CountLSTMoE])
def test_count_embed_forward_batched_matches_single(cls):
    torch.manual_seed(42)
    mod = cls(hidden_size=32).eval()
    batch = [torch.randn(5, 32) for _ in range(6)]
    counts = [1, 3, 2, 5, 1, 4]
    stacked = torch.stack(batch, dim=0)
    with torch.inference_mode():
        batched = mod.forward_batched(stacked, max(counts))
        for i, (emb, c) in enumerate(zip(batch, counts)):
            single = mod(emb, c)
            torch.testing.assert_close(batched[i, :c], single, rtol=1e-5, atol=1e-5)
            # Entity count=1 short-circuit parity
            torch.testing.assert_close(mod(emb, 1), single[:1], rtol=1e-5, atol=1e-5)


def test_span_marker_score_queries_packed_matches_padded():
    torch.manual_seed(17)
    layer = SpanMarkerV0(hidden_size=32, max_width=8, dropout=0.0).eval()
    lengths = [64, 5, 12, 3, 8, 19, 4, 7]
    q_counts = [5, 3, 5, 2, 5, 4, 5, 5]
    tokens = [torch.randn(L, 32) for L in lengths]
    queries = [torch.randn(Q, 32) for Q in q_counts]

    max_l = max(lengths)
    max_q = max(q_counts)
    padded_t = torch.zeros(len(lengths), max_l, 32)
    padded_q = torch.zeros(len(lengths), max_q, 32)
    for i, (t, q) in enumerate(zip(tokens, queries)):
        padded_t[i, : lengths[i]] = t
        padded_q[i, : q_counts[i]] = q

    with torch.inference_mode():
        ref = layer.score_queries(
            padded_t, padded_q, torch.tensor(lengths), mask_invalid=True
        )
        packed = layer.score_queries_packed(tokens, queries, mask_invalid=True)

    assert len(packed) == len(lengths)
    for i, (tl, ql) in enumerate(zip(lengths, q_counts)):
        torch.testing.assert_close(
            packed[i], ref[i, :ql, :tl, :], rtol=1e-5, atol=1e-5, equal_nan=False
        )


def test_sync_collapsed_preserves_events_and_per_head_thresholds():
    from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model

    model = build_tiny_span_model().eval()
    last = [m for m in model.count_pred.modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.weight.zero_()
        last.bias.fill_(-10.0)
        last.bias[1] = 10.0

    text = "Alice attacked Bob in Austin."
    schema = {"entities": ["person"], "events": {"attack": ["trigger", "attacker"]}}
    schema_dicts, meta_list = model._build_schema_dicts_and_metadata([schema])
    meta_list[0]["_per_head_thresholds"] = {"entity": 0.0, "event": 0.0}
    batch = model.processor.collate_fn_inference([(text, schema_dicts[0])], architecture="span")
    with torch.inference_mode():
        tok_embs, sch_embs = model.processor.extract_embeddings_from_batch(
            model.encode_tokens(batch), batch.input_ids, batch
        )
        raw_l, pred_c = model._compute_direct_span_logits_batched(batch, tok_embs, sch_embs)
        cpu_res = model._extract_sample(
            tok_embs[0], sch_embs[0], batch.schema_tokens_list[0], batch.task_types[0],
            batch.text_tokens[0], batch.original_texts[0], batch.original_schemas[0],
            batch.start_mappings[0], batch.end_mappings[0], 0.99, meta_list[0], False, True,
            raw_span_logits=raw_l[0], pred_counts=pred_c[0],
        )
        sc_res = model._extract_from_batch_sync_collapsed(
            batch, sch_embs, raw_l, pred_c, 0.99, meta_list, False, True
        )[0]

    assert sc_res == cpu_res
    assert len(sc_res["entities"][0]["person"]) > 0
    assert sc_res["attack"] and set(sc_res["attack"][0].keys()) == {"triggers", "arguments"}
