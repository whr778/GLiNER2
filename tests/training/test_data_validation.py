"""Validation and sanitization of training examples."""

from __future__ import annotations

from gliner2.training.data import Event, EventArgument, InputExample, Structure


TEXT = "Pushkin street runs past the Pushkin monument."


def test_validate_accepts_a_gold_span():
    example = InputExample(
        text=TEXT,
        entities={"street": [{"text": "Pushkin", "start": 0, "end": 7}]},
        structures=[
            Structure("place", name={"text": "monument", "start": 37, "end": 45})
        ],
    )

    assert example.validate() == []
    warnings, is_valid = example.sanitize()
    assert (warnings, is_valid) == ([], True)
    assert example.entities == {"street": [{"text": "Pushkin", "start": 0, "end": 7}]}
    assert example.structures[0]._fields == {
        "name": {"text": "monument", "start": 37, "end": 45}
    }


def test_validate_rejects_a_span_whose_offsets_miss_its_text():
    example = InputExample(
        text=TEXT, entities={"street": [{"text": "Pushkin", "start": 1, "end": 8}]}
    )

    assert any("not found in text" in error for error in example.validate())
    warnings, is_valid = example.sanitize()
    assert any("dropping entity type" in warning for warning in warnings)
    assert not is_valid
    assert example.entities == {}


def test_sanitize_warns_when_dropping_a_duplicate_argument():
    example = InputExample(
        text="Ann met Bob. Ann left.",
        events=[Event(event_type="Meet", triggers=["met"], arguments=[
            EventArgument(role="person", entity="Ann"),
            EventArgument(role="person", entity="Ann"),
            EventArgument(role="person", entity="Bob"),
        ])],
    )
    assert any("duplicate argument" in error for error in example.validate())
    warnings, is_valid = example.sanitize()
    assert is_valid
    assert any("duplicate argument (person, Ann)" in warning for warning in warnings)
    assert [(a.role, a.entity) for a in example.events[0].arguments] == [
        ("person", "Ann"), ("person", "Bob"),
    ]
    assert len(example.events) == 1
