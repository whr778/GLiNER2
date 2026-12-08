"""Tests for the per-eval micro precision/recall/F1 summary printer."""

import io
import sys

from gliner2.training.metrics import _print_micro_report


def test_micro_report_prints_strict_and_relaxed(capsys):
    metrics = {
        "eval_entity_strict_micro_precision": 0.50,
        "eval_entity_strict_micro_recall": 0.25,
        "eval_entity_strict_micro_f1": 0.3333,
        "eval_entity_relaxed_micro_precision": 0.80,
        "eval_entity_relaxed_micro_recall": 0.40,
        "eval_entity_relaxed_micro_f1": 0.5333,
    }
    _print_micro_report(metrics)
    out = capsys.readouterr().out

    assert "strict -> relaxed" in out
    assert "entity" in out
    assert "P=0.5000->0.8000" in out
    assert "F1=0.3333->0.5333" in out
    # a category with no keys is not printed
    assert "relation" not in out


def test_micro_report_prints_nothing_when_empty(capsys):
    _print_micro_report({})
    assert capsys.readouterr().out == ""


def test_micro_report_label_appears_in_header(capsys):
    metrics = {
        "eval_entity_strict_micro_precision": 0.50,
        "eval_entity_strict_micro_recall": 0.25,
        "eval_entity_strict_micro_f1": 0.3333,
        "eval_entity_relaxed_micro_precision": 0.80,
        "eval_entity_relaxed_micro_recall": 0.40,
        "eval_entity_relaxed_micro_f1": 0.5333,
    }
    _print_micro_report(metrics, label="eng")
    out = capsys.readouterr().out

    assert "[eng]" in out
    assert "strict -> relaxed" in out


def test_micro_report_no_label_omits_bracket_tag(capsys):
    metrics = {
        "eval_entity_strict_micro_f1": 0.3333,
        "eval_entity_relaxed_micro_f1": 0.5333,
    }
    _print_micro_report(metrics)
    out = capsys.readouterr().out

    assert "[eng]" not in out


def test_micro_report_empty_metrics_prints_nothing_even_with_label(capsys):
    _print_micro_report({}, label="fra")
    assert capsys.readouterr().out == ""


def test_micro_report_reaches_a_block_buffered_stream_before_close():
    """Slurm's stdout is not a tty. The epoch table must leave the buffer when printed."""
    raw = io.BytesIO()
    blocked = io.TextIOWrapper(raw, encoding="utf-8", line_buffering=False, write_through=False)
    metrics = {
        "eval_entity_strict_micro_precision": 0.50,
        "eval_entity_strict_micro_recall": 0.25,
        "eval_entity_strict_micro_f1": 0.3333,
        "eval_entity_relaxed_micro_precision": 0.80,
        "eval_entity_relaxed_micro_recall": 0.40,
        "eval_entity_relaxed_micro_f1": 0.5333,
    }
    previous = sys.stdout
    sys.stdout = blocked
    try:
        _print_micro_report(metrics)
        landed = raw.getvalue()
    finally:
        sys.stdout = previous
        blocked.close()
    assert b"[eval] micro precision / recall / f1  (strict -> relaxed)" in landed
    assert b"F1=0.3333->0.5333" in landed
