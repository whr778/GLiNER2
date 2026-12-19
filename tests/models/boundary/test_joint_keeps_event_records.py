"""Joint decode must NOT silently drop event groups that the record head owns.

`decode_mode: joint` took an early return and never ran `_decode_records`, on the reasoning
that records come out of the beam via role edges. That holds for structures. It does NOT hold
for events under `event_records: true`, where events ARE records: measured on 60 cmnee
documents, the beam's role-edge path dropped 35 triggers, added ZERO, and was net -23 correct
items against greedy.

The decode-arms null that blessed joint mode was measured with `event_records` OFF, so the
interaction could not appear there -- which is why a passing aggregate comparison did not catch
this.

This pins the contract both ways: event groups come back, and the beam still owns everything
else.
"""

import pytest

from gliner2.inference.schema import Schema
from gliner2.training.eval_metrics import apply_boundary_overrides
from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model

TEXT = "Alice met Bob in Paris ."


@pytest.mark.parametrize("records", [True, False])
@pytest.mark.parametrize("mode", ["greedy", "joint"])
def test_schema_event_cutoffs_are_independent_and_per_type(mode, records):
    model = _build_tiny_records_model()
    apply_boundary_overrides(model, {"decode_mode": mode, "event_records": records})
    schema = Schema().events({
        "Meeting": {"roles": ["person"], "trigger_threshold": 0.0, "argument_threshold": 0.0},
        "Visit": {"roles": ["place"], "trigger_threshold": 0.0},
        "Move": {"roles": ["place"], "trigger_threshold": 1.0, "argument_threshold": 0.0},
    })
    for request in (schema, schema.to_dict()):
        events = model.extract(
            TEXT, request, threshold=0.9, per_head_thresholds={"event": 1.0, "event_argument": 1.0}
        )["event_extraction"]
        assert any(e["arguments"] for e in events["Meeting"])
        assert events["Visit"] and not any(e["arguments"] for e in events["Visit"])
        assert events["Move"] == []


def test_record_rejection_supersedes_beam_without_removing_other_outputs(monkeypatch):
    model = _build_tiny_records_model()
    apply_boundary_overrides(model, {"decode_mode": "joint", "event_records": True})
    stale = {"triggers": ["met"], "arguments": [{"role": "person", "entity": "Bob"}]}
    monkeypatch.setattr(model, "_decode_joint", lambda *args: {
        "Meeting": [stale], "entities": [{"person": ["Alice"]}], "trip": [{"place": "Paris"}]
    })
    schema = Schema().events({"Meeting": ["person"]})
    out = model.extract(TEXT, schema, threshold=1.0)
    assert out["event_extraction"]["Meeting"] == []
    assert out["entities"] == {"person": ["Alice"]}
    assert out["trip"] == [{"place": "Paris"}]

    accepted = model.extract(TEXT, schema, threshold=0.0)["event_extraction"]["Meeting"]
    assert accepted and accepted != [stale]
