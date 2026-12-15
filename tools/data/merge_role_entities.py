"""Add namespaced CMNEE argument spans onto the CMNEE train records.

``cmnee_roles_ner`` is entity-only. Its val and test texts are the CMNEE eval
documents (1,604 of 1,606 val, 2,721 of 2,724 test), so those splits must not
enter an eval. This writes a train file only: each ``cmnee_ner_off`` train
record, events unchanged, plus the ``Event<Role>`` spans from the matching
``cmnee_roles_ner`` train record. Both inputs are the same 9,281 texts.

    uv run python tools/data/merge_role_entities.py
"""

from __future__ import annotations

import json
from pathlib import Path

from _split import dumps_record


def _load(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def merge(events_path: Path, roles_path: Path) -> list[dict]:
    """One record per events-file row, with that text's role spans added."""
    by_text: dict[str, dict] = {}
    for rec in _load(roles_path):
        text = rec.get("input") or ""
        if text in by_text:
            raise SystemExit(f"[roles4] duplicate roles text ({len(text)} chars)")
        by_text[text] = rec

    merged = []
    for rec in _load(events_path):
        text = rec.get("input") or ""
        roles = by_text.pop(text, None)
        if roles is None:
            raise SystemExit("[roles4] events record has no roles record")
        out = dict(rec.get("output") or {})
        entities = dict(out.get("entities") or {})
        extra = (roles.get("output") or {}).get("entities") or {}
        if not extra:
            raise SystemExit("[roles4] roles record has no entities")
        overlap = sorted(set(entities) & set(extra))
        if overlap:
            raise SystemExit(f"[roles4] role label already on the event record: {overlap}")
        entities.update(extra)
        out["entities"] = entities
        merged.append({"input": text, "output": out})
    if by_text:
        raise SystemExit(f"[roles4] {len(by_text)} roles records had no event record")
    return merged


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    events_path = root / "data" / "cmnee_ner_off.train.jsonl"
    roles_path = root / "data" / "cmnee_roles_ner.train.jsonl"
    out_path = root / "data" / "cmnee_roles4.train.jsonl"
    merged = merge(events_path, roles_path)
    out_path.write_text(
        "".join(dumps_record(rec) + "\n" for rec in merged),
        encoding="utf-8",
    )
    print(f"[roles4] wrote {out_path} ({len(merged)} records)")


if __name__ == "__main__":
    main()
