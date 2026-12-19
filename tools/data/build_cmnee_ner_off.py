"""Rebuild CMNEE offset train from raw gold and the deduplicated partial NER split.

    uv run python tools/data/build_cmnee_ner_off.py

The NER split owns membership, order and entities. The raw converter owns both
event offsets and coreference offsets: the older cmnee.train text can differ.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from _split import clean_text, dumps_record, normalize_group_key, normalize_record
from convert_cmnee import convert_row


def _rows(path: Path):
    with path.open(encoding="utf-8") as source:
        yield from map(json.loads, source)


def assemble(raw: list[dict], ner: list[dict]):
    """Join only unique cleaned texts and verify the original event labels."""
    wanted = {row["input"] for row in ner}
    if not wanted or len(wanted) != len(ner):
        raise ValueError("Empty or duplicate CMNEE NER training documents")
    by_text = {}
    for row in raw:
        text = clean_text(row["text"])
        if text in wanted:
            if text in by_text:
                raise ValueError("Ambiguous raw CMNEE training document")
            by_text[text] = row

    for i, base in enumerate(ner, 1):
        row = by_text.get(base["input"])
        if row is None:
            raise ValueError(f"Missing raw CMNEE document at train row {i}")
        gold = normalize_record(convert_row(row, offsets=True))
        if not gold or normalize_record(convert_row(row))["output"]["events"] != base["output"]["events"]:
            raise ValueError(f"Event labels changed at train row {i}")
        clusters = gold["coref_clusters"]
        if sum(map(len, clusters)) != sum(map(len, row["coref_arguments"])):
            raise ValueError(f"Lost coreference mention at train row {i}")
        yield dict(base, output={**base["output"], **gold["output"]}, coref_clusters=clusters)


def build(data: Path) -> None:
    """Validate the complete split before replacing the training file."""
    dest = data / "cmnee_ner_off.train.jsonl"
    ner = list(_rows(data / "cmnee_ner.train.jsonl"))
    seen = set()
    for split, records in (("train", ner), ("val", _rows(data / "cmnee.val.jsonl")),
                           ("test", _rows(data / "cmnee.test.jsonl"))):
        for row in records:
            key = normalize_group_key(row["input"])
            if key in seen:
                raise ValueError(f"Duplicate or overlapping CMNEE document in {split}")
            seen.add(key)

    with (data / "cmnee/CMNEE/train.json").open(encoding="utf-8") as source:
        raw = json.load(source)
    with TemporaryDirectory(dir=data) as tmp:
        staged = Path(tmp) / dest.name
        documents = clusters = mentions = 0
        with staged.open("w", encoding="utf-8") as out:
            for record in assemble(raw, ner):
                groups = record["coref_clusters"]
                documents += bool(groups)
                clusters += len(groups)
                mentions += sum(map(len, groups))
                out.write(dumps_record(record) + "\n")
        if not mentions:
            raise ValueError("No CMNEE coreference supervision")
        if dest.exists():
            for i, (old, new) in enumerate(zip(_rows(dest), _rows(staged), strict=True), 1):
                old.pop("coref_clusters", None)
                new.pop("coref_clusters")
                if old != new:
                    raise ValueError(f"Non-coreference data changed at train row {i}")
        staged.replace(dest)
    print(f"{dest}: rows={len(ner)} with_clusters={documents} clusters={clusters} mentions={mentions}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data"))
    build(parser.parse_args().data)
