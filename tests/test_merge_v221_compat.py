"""Regression tests for v2.2.1 upstream merge compatibility with branch features."""

from __future__ import annotations

import pytest

from gliner2._native import FAST_WHITESPACE_AVAILABLE
from gliner2.processing.word_splitter import SegmentingSplitter, WhitespaceTokenSplitter
from gliner2.processor import SchemaTransformer
from tests.fixtures.tiny_boundary_checkpoint import build_tiny_boundary_model
from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer


def test_whitespace_cpp_disabled_and_cjk_per_char_preserved():
    assert FAST_WHITESPACE_AVAILABLE is False
    ws = WhitespaceTokenSplitter()
    expected = [
        ("apple", 0, 5),
        ("公", 5, 6),
        ("司", 6, 7),
        ("访", 7, 8),
        ("问", 8, 9),
        ("美", 9, 10),
        ("国", 10, 11),
    ]
    assert list(ws("Apple公司访问美国", lower=True)) == expected
    tokens, starts, ends = ws.split_lists("Apple公司访问美国", lower=True)
    assert list(zip(tokens, starts, ends)) == expected


def test_segmenting_splitter_split_lists_not_bypassed_by_processor():
    # Farsi ZWNJ refiner has zero optional dependencies and must run through
    # both __call__ and split_lists / SchemaTransformer._split_text_lists.
    seg = SegmentingSplitter(("fa",))
    text = "می\u200cخواهم"
    expected = list(seg(text, lower=True))
    assert len(expected) == 2
    tokens, starts, ends = seg.split_lists(text, lower=True)
    assert list(zip(tokens, starts, ends)) == expected

    proc = SchemaTransformer(tokenizer=build_tiny_tokenizer(), word_splitter=seg)
    p_toks, p_starts, p_ends = proc._split_text_lists(text, len(text))
    assert list(zip(p_toks, p_starts, p_ends)) == expected


def test_tokenize_cache_respects_strip_bare_space_subword():
    class _FakeMetaspaceTokenizer:
        def __init__(self):
            self.vocab = {"▁": 1, "2": 2, "0": 3, "6": 4, "俄": 5}
            self.unk_token_id = 0

        def add_special_tokens(self, d):
            for tok in d.get("additional_special_tokens", []):
                self.vocab.setdefault(tok, len(self.vocab) + 1)

        def tokenize(self, text):
            if text == "2026":
                return ["▁", "2", "0", "2", "6"]
            if text == "俄":
                return ["▁", "俄"]
            return [text]

        def convert_tokens_to_ids(self, toks):
            if isinstance(toks, str):
                return self.vocab.get(toks, 0)
            return [self.vocab.get(t, 0) for t in toks]

    proc_off = SchemaTransformer(tokenizer=_FakeMetaspaceTokenizer(), strip_bare_space_subword=False)
    proc_on = SchemaTransformer(tokenizer=_FakeMetaspaceTokenizer(), strip_bare_space_subword=True)

    assert proc_off._tokenize_cached("2026") == ["▁", "2", "0", "2", "6"]
    assert proc_off._default_tokenize_cached.get_ids("2026") == (1, 2, 3, 2, 4)
    assert proc_on._tokenize_cached("2026") == ["2", "0", "2", "6"]
    assert proc_on._default_tokenize_cached.get_ids("2026") == (2, 3, 2, 4)
    assert proc_on._tokenize_cached("俄") == ["俄"]
    assert proc_on._default_tokenize_cached.get_ids("俄") == (5,)


def test_fast_inference_collate_preserves_kept_indices_and_described_events():
    proc = SchemaTransformer(tokenizer=build_tiny_tokenizer(), token_pooling="first")
    schema = {
        "entities": {"Person": ""},
        "events": {"Attack": ["Attacker", "Target"]},
        "event_descriptions": {"Attack": "a violent physical assault"},
        "event_role_descriptions": {"Attack": {"Attacker": "who attacked"}},
    }
    texts = ["Alice attacked Bob.", "Charlie met Dana."]
    fast_batch = proc.collate_fn_inference(
        [(t, schema) for t in texts], architecture="boundary", event_records=True
    )
    assert fast_batch.kept_indices == [0, 1]

    # Compare against general _transform_record path by disabling fast inference
    # via a non-default tokenize wrapper.
    orig_cached = proc._tokenize_cached
    try:
        proc._tokenize_cached = lambda tok: orig_cached(tok)
        slow_batch = proc.collate_fn_inference(
            [(t, schema) for t in texts], architecture="boundary", event_records=True
        )
    finally:
        proc._tokenize_cached = orig_cached

    assert fast_batch.input_ids.tolist() == slow_batch.input_ids.tolist()
    assert fast_batch.schema_special_indices == slow_batch.schema_special_indices
    assert fast_batch.kept_indices == slow_batch.kept_indices


def test_batch_extract_num_workers_zero_forwards_event_records(monkeypatch):
    model = build_tiny_boundary_model()
    seen_event_records: list[bool] = []
    orig_collate = model.processor.collate_fn_inference

    def spy_collate(*args, **kwargs):
        seen_event_records.append(bool(kwargs.get("event_records", False)))
        return orig_collate(*args, **kwargs)

    monkeypatch.setattr(model, "_event_records", lambda: True)
    monkeypatch.setattr(model.processor, "collate_fn_inference", spy_collate)

    schema = {"events": {"Attack": ["Attacker"]}}
    model.batch_extract(["Alice attacked Bob."], schema, batch_size=1, num_workers=0)
    assert seen_event_records == [True]
