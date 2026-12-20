"""Gates and matching for the event density-filter instrument."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "train"))
import probe_event_density_filter as P


def _row(**kwargs):
    base = {
        "split": "val", "doc": 0, "type": "Cyber.Ransom", "trigger": "pay",
        "trigger_conf": 0.9, "n_args": 2, "mean_arg_conf": 0.5, "max_arg_conf": 0.8,
        "trigger_len": 3, "gold": True, "relaxed_gold": True,
    }
    base.update(kwargs)
    return base


def test_offset_gold_trigger_text_and_relaxed_boundary():
    rec = {"output": {"events": [{
        "event_type": "Cyber.Ransom",
        "triggers": [{"text": "ransomware attacks", "start": 1, "end": 19}],
    }]}}
    gold = P.gold_triggers(rec, lambda s: s)
    assert gold == [("Cyber.Ransom", "ransomware attacks")]
    assert P.relaxed_match("Cyber.Ransom", "attacks", gold)
    assert not P.relaxed_match("Cyber.Phishing", "attacks", gold)


def test_fit_refuses_zero_gold():
    with pytest.raises(SystemExit, match="fit gold count is 0"):
        P.fit_type_models([_row(gold=False)], min_gold=2)


def test_fit_refuses_identical_per_type_means():
    rows = [
        _row(type="Cyber.Ransom", trigger="a"),
        _row(type="Cyber.Ransom", trigger="b"),
        _row(type="Cyber.Phishing", trigger="c"),
        _row(type="Cyber.Phishing", trigger="d"),
    ]
    with pytest.raises(SystemExit, match="identical"):
        P.fit_type_models(rows, min_gold=2)


def test_matched_recall_picks_the_closer_recall():
    rows = [
        _row(doc=0, trigger="g1", trigger_conf=0.95, gold=True),
        _row(doc=0, trigger="g2", trigger_conf=0.80, gold=True),
        _row(doc=0, trigger="f1", trigger_conf=0.40, gold=False, relaxed_gold=False),
        _row(doc=0, trigger="f2", trigger_conf=0.35, gold=False, relaxed_gold=False),
    ]
    gold = {P.gold_key("val", 0, "Cyber.Ransom", "g1"), P.gold_key("val", 0, "Cyber.Ransom", "g2")}
    scores = np.array([0.0, -1.0, -2.0, -3.0])
    eps, metrics = P.pick_density_matched(rows, scores, gold, target_recall=0.5)
    assert metrics["recall"] == 0.5
    kept = P.keys_kept_by_density(rows, scores, eps)
    assert P.instance_key(rows[0]) in kept
    assert P.instance_key(rows[1]) not in kept


def test_extract_test_refuses_without_score_test():
    with pytest.raises(SystemExit, match="without --score-test"):
        P.extract_main(type("A", (), {
            "out": "/Volumes/Development/tmp/event_density_filter_gate",
            "splits": "test",
            "score_test": False,
        })())
