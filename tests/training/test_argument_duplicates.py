"""A validation probe must count correct arguments removed, not just firings."""

import pytest

from tools.train.probe_argument_duplicates import measure, suppress


def _argument(start, confidence, role="Person", text="Ann"):
    entity = {"text": text, "start": start, "end": start + len(text), "confidence": confidence}
    return {"role": role, "entity": entity}


def _event(start, *args):
    return {"event_type": "Meeting", "triggers": [{"text": "met", "start": start, "end": start + 3}],
            "arguments": list(args)}


def test_suppression_is_local_to_the_event_role_and_text():
    early, late = _argument(0, .4), _argument(12, .9)
    other_role, other_name = _argument(0, .7, role="Host"), _argument(19, .8, text="Bob")
    first = _event(4, early, late, other_role, other_name)
    second = _event(24, early)
    pred = {"event_extraction": {"Meeting": [first, second]}}
    arm = suppress(pred, "confidence")["event_extraction"]["Meeting"]
    assert arm == [_event(4, late, other_role, other_name), second]
    assert first["arguments"] == [early, late, other_role, other_name]
    gold = {"events": arm}
    comparison = measure([gold, {"events": [_event(4, {"role": "Person", "entity": "Ann"})]}],
                         [pred, pred])
    assert comparison["documents"] == comparison["skipped"] == 1
    assert comparison["earliest"]["lost_exact"] == 1
    assert comparison["confidence"]["removed_false_positives"] == 1
    assert comparison["confidence"]["lost_exact"] == 0
    assert comparison["confidence"]["offset_micro_f1"] == 1
    assert comparison["unchanged"]["offset_micro_f1"] < 1
    assert comparison["unchanged"]["strict_micro_f1"] == comparison["earliest"]["strict_micro_f1"] == 1


def test_probe_rejects_vacuous_or_unscored_comparisons():
    arg = _argument(0, .8)
    event = _event(4, arg)
    gold = {"events": [event]}
    pred = {"event_extraction": {"Meeting": [event]}}
    with pytest.raises(ValueError, match="No duplicate"):
        measure([gold], [pred])
    del arg["entity"]["confidence"]
    with pytest.raises(ValueError, match="confidences"):
        measure([gold], [pred])
