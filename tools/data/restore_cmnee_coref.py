"""Restore CMNEE clusters in existing splits without repartitioning or relabelling.

    uv run python tools/data/restore_cmnee_coref.py --source val data/scaling_joint/cmnee.val.jsonl

Use --mixed for historical replay files: only CMNEE event rows are updated.
Their CMNEE source split is train, even for replay validation/test files.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from _split import clean_text, dumps_record, normalize_record
from add_coref_clusters import _old_normalize, place
from convert_cmnee import convert_row


def index_rows(rows):
    """Keep all candidates: two raw documents can share text but disagree on events."""
    index = defaultdict(list)
    for row in rows:
        index[clean_text(row["text"])].append(row)
    return index


def gold_clusters(record, candidates):
    text = record["input"]
    events = normalize_record(record["output"]["events"])
    offsets = any(isinstance(span, dict) for event in events
                  for span in [*event["triggers"], *(arg["entity"] for arg in event["arguments"])])
    matches = []
    for raw in candidates:
        converted = convert_row(raw, offsets=offsets)
        if not converted or normalize_record(converted["output"]["events"]) != events:
            continue
        groups = converted["coref_clusters"]
        if text != clean_text(text):
            if _old_normalize(raw["text"]) != text:
                raise ValueError("Unknown legacy normalization")
            mentions = [[(m["text"], *m["offset"]) for m in c] for c in raw["coref_arguments"]]
            groups = place(text, mentions, _old_normalize, raw["text"], {"kept": 0, "dropped": 0})
        if sum(map(len, groups)) != sum(map(len, raw["coref_arguments"])):
            raise ValueError("Lost a raw CMNEE mention")
        matches.append(groups)
    if not matches or any(groups != matches[0] for groups in matches):
        raise ValueError("Missing or conflicting CMNEE gold for these events")
    return matches[0]


def restore(path: Path, index: dict, mixed: bool = False) -> None:
    """Check each serialized row against its original before replacing the file."""
    matched = changed = mentions = 0
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with path.open(encoding="utf-8") as src, staged.open("w", encoding="utf-8") as dst:
            for i, line in enumerate(src, 1):
                row = json.loads(line)
                if mixed and not row["output"].get("events"):
                    dst.write(line)
                    continue
                candidates = index.get(row["input"]) or index.get(clean_text(row["input"]))
                if mixed and not candidates:
                    dst.write(line)
                    continue
                if not candidates:
                    raise ValueError(f"{path}:{i}: no CMNEE text match")
                groups = gold_clusters(row, candidates)
                matched += 1
                mentions += sum(map(len, groups))
                if row.get("coref_clusters") == groups:
                    dst.write(line)
                    continue
                changed += 1
                expected = dict(row, coref_clusters=groups)
                written = dumps_record(expected)
                if row["input"] != clean_text(row["input"]) and "coref_clusters" not in row:
                    # Preserve legacy input bytes; only the appended field is new.
                    written = line.rstrip()[:-1] + ", " + dumps_record({"coref_clusters": groups})[1:]
                if json.loads(written) != expected:
                    raise ValueError(f"{path}:{i}: normalization changed existing data")
                dst.write(written + "\n")
        if not mentions:
            raise ValueError(f"{path}: no CMNEE mentions restored")
        if changed:
            staged.replace(path)
    print(f"{path}: CMNEE rows={matched} changed={changed} mentions={mentions}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("train", "val", "test"), required=True)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("paths", type=Path, nargs="+")
    args = parser.parse_args()
    split = "valid" if args.source == "val" else args.source
    with Path("data/cmnee/CMNEE", f"{split}.json").open(encoding="utf-8") as source:
        index = index_rows(json.load(source))
    for path in args.paths:
        restore(path, index, args.mixed)
