"""Document-level event-type classifications follow the events in the record."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "data"))
from add_event_type_classification import add_event_type_classification


def _record(types):
    return {"input": "x", "output": {"events": [{"event_type": t, "triggers": ["t"]} for t in types]}}


def test_true_labels_are_the_document_types_in_menu_order():
    written = add_event_type_classification([
        _record(["Life.Die", "Conflict.Attack", "Life.Die"]),
        _record([]),
    ])
    first, second = (row["output"]["classifications"][0] for row in written)
    assert first["labels"] == ["Conflict.Attack", "Life.Die"]
    assert first["true_label"] == ["Conflict.Attack", "Life.Die"]
    assert first["multi_label"] is True
    assert second["true_label"] == []
    assert second["labels"] == first["labels"]
    assert written[0]["output"]["events"] == _record(["Life.Die", "Conflict.Attack", "Life.Die"])["output"]["events"]


def test_a_passed_menu_is_kept_and_an_unknown_value_is_refused():
    from add_event_type_classification import append_classification, event_types
    records = [_record(["Life.Die"])]
    written = append_classification(records, "event_type", event_types, labels=["Conflict.Attack", "Life.Die"])
    classification = written[0]["output"]["classifications"][0]
    assert classification["labels"] == ["Conflict.Attack", "Life.Die"]
    assert classification["true_label"] == ["Life.Die"]
    try:
        append_classification(records, "event_type", event_types, labels=["Conflict.Attack"])
    except ValueError as exc:
        assert "Life.Die" in str(exc)
    else:
        raise AssertionError("a gold type outside the menu was accepted")


def test_eval_schema_keeps_multi_label():
    from gliner2.training.eval_metrics import _schema_from_gold
    schema = _schema_from_gold({"classifications": [{
        "task": "event_type",
        "labels": ["Conflict.Attack", "Life.Die"],
        "true_label": ["Life.Die"],
        "multi_label": True,
    }]})
    assert schema["classifications"] == [{
        "task": "event_type",
        "labels": ["Conflict.Attack", "Life.Die"],
        "true_label": ["N/A"],
        "multi_label": True,
    }]


def test_a_role_classification_is_appended_beside_the_type_classification():
    from add_event_type_classification import append_classification, argument_roles
    base = add_event_type_classification([
        {"input": "x", "output": {"events": [
            {"event_type": "Attack", "triggers": ["t"], "arguments": [{"role": "Victim"}, {"role": "Place"}]},
            {"event_type": "Attack", "triggers": ["t"], "arguments": [{"role": "Victim"}]},
        ]}},
        {"input": "y", "output": {"events": [{"event_type": "Die", "triggers": ["t"], "arguments": []}]}},
    ])
    written = append_classification(base, "event_role", argument_roles)
    first, second = written
    assert [c["task"] for c in first["output"]["classifications"]] == ["event_type", "event_role"]
    role = first["output"]["classifications"][1]
    assert role["labels"] == ["Place", "Victim"]
    assert role["true_label"] == ["Place", "Victim"]
    assert second["output"]["classifications"][1]["true_label"] == []
    assert first["output"]["classifications"][0]["true_label"] == ["Attack"]
