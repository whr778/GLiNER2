"""Add one document-level event-type classification to each train record.

The classification head is one question per document. ``labels`` is every event
type in the file, in sorted order. ``true_label`` is the set of types present
in that document, in the same order. A document with no events gets an empty
``true_label``. Events, offsets, and text are copied unchanged.

WikiEvents types were traced on 2026-12-17: the events label map and the
classifications label map send all 48 types to the same string, so the raw
spelling in this file is the spelling both heads train on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from _split import dumps_record

TASK = "event_type"


def event_types(record: dict) -> list:
    """Event types in document order, including repeats."""
    output = record.get("output") or {}
    return [
        event["event_type"]
        for event in output.get("events") or []
        if isinstance(event, dict) and isinstance(event.get("event_type"), str)
    ]


def argument_roles(record: dict) -> list:
    """Argument roles in document order, including repeats."""
    output = record.get("output") or {}
    roles = []
    for event in output.get("events") or []:
        if not isinstance(event, dict):
            continue
        for arg in event.get("arguments") or []:
            role = arg.get("role") if isinstance(arg, dict) else None
            if isinstance(role, str):
                roles.append(role)
    return roles


def append_classification(records: list, task: str, values_of) -> list:
    """Copy ``records`` and append one multi-label classification.

    Existing classifications are kept. ``labels`` is every value ``values_of``
    returns in the file, sorted. ``true_label`` is the set in that record.
    """
    labels = sorted({value for record in records for value in values_of(record)})
    out = []
    for record in records:
        present_set = set(values_of(record))
        copied = json.loads(json.dumps(record))
        output = copied.setdefault("output", {})
        output.setdefault("classifications", []).append({
            "task": task,
            "labels": list(labels),
            "true_label": [label for label in labels if label in present_set],
            "multi_label": True,
        })
        out.append(copied)
    return out


def add_event_type_classification(records: list) -> list:
    """Return copies of ``records`` with one ``event_type`` classification each."""
    return append_classification(records, TASK, event_types)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--task", choices=("event_type", "event_role"), default="event_type")
    args = parser.parse_args()
    records = [json.loads(line) for line in args.src.read_text(encoding="utf-8").splitlines() if line]
    extract = event_types if args.task == "event_type" else argument_roles
    written = append_classification(records, args.task, extract)
    args.dst.write_text("".join(dumps_record(record) + "\n" for record in written), encoding="utf-8")
    added = written[0]["output"]["classifications"][-1] if written else {"labels": []}
    empty = sum(1 for record in written if not record["output"]["classifications"][-1]["true_label"])
    print(f"docs {len(written)} task {args.task} labels {len(added['labels'])} empty {empty}")


if __name__ == "__main__":
    main()
