"""Convert NER-UK 2.0 to GLiNER2 JSONL.

Each annotation line is five tab fields: id, type, start, end, surface.
Offsets address the tokenized ``.txt``. A surface that contains a newline is
split across physical lines in the ``.ann`` file; following lines are joined
back until the slice matches. Nested spans stay separate mentions. A repeated
``(type, start, end)`` is dropped.

``dev-test-split.txt`` is a DEV header, then ids, then a TEST header, then
ids. The README calls those 391 and 169 texts train and test. There is no
third split, so DEV is written as train and TEST as test. No val is invented.
A text that also appears in test is dropped from train.

The corpus is CC BY-NC-SA 4.0 (Chaplynskyi and Romanyshyn, UNLP 2024,
https://aclanthology.org/2024.unlp-1.4/). The converted splits are mirrored
privately at ``whr778/ner_uk``.

Usage::

    uv run python tools/data/convert_ner_uk.py --out data/ner_uk.jsonl
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

TARBALL = "https://codeload.github.com/lang-uk/ner-uk/tar.gz/refs/heads/master"


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def _find_data(cache: Path) -> Optional[Path]:
    direct = cache / "v2.0" / "data" / "dev-test-split.txt"
    if direct.is_file():
        return direct.parent
    for hit in cache.glob("*/v2.0/data/dev-test-split.txt"):
        return hit.parent
    return None


def ensure_release(cache: Path) -> Path:
    """The v2.0 ``data`` directory, downloading the GitHub tarball when absent."""
    found = _find_data(cache)
    if found is not None:
        return found
    tarball = cache / "ner-uk.tar.gz"
    _fetch(TARBALL, tarball)
    with tarfile.open(tarball, "r:gz") as tar:
        tar.extractall(cache, filter="data")
    found = _find_data(cache)
    if found is None:
        raise SystemExit(f"{TARBALL} did not contain v2.0/data/dev-test-split.txt")
    return found


def parse_split(text: str) -> Dict[str, str]:
    """Map a document id to ``train`` or ``test``.

    DEV is the README's train set. The file has no val section.
    """
    section = None
    out: Dict[str, str] = {}
    for line in text.splitlines():
        token = line.strip()
        if not token:
            continue
        if token == "DEV":
            section = "train"
            continue
        if token == "TEST":
            section = "test"
            continue
        if section is None:
            raise ValueError(f"id before a section header: {token}")
        if token in out:
            raise ValueError(f"duplicate id {token}")
        out[token] = section
    if not out or set(out.values()) != {"train", "test"}:
        raise ValueError("split file needs both a DEV section and a TEST section")
    return out


def iter_entities(text: str, ann: str, stats: Counter) -> Iterator[Tuple[str, int, int, str]]:
    """Entity rows, with a newline-split surface joined back onto its ``T`` line."""
    raw = ann.splitlines()
    i = 0
    while i < len(raw):
        line = raw[i]
        if not line.startswith("T"):
            stats["ann_skipped"] += 1
            i += 1
            continue
        bits = line.split("\t")
        if len(bits) < 5:
            stats["ann_bad"] += 1
            i += 1
            continue
        _tid, typ, start_s, end_s = bits[:4]
        surface = "\t".join(bits[4:])
        i += 1
        try:
            start, end = int(start_s), int(end_s)
        except ValueError:
            stats["span_bad"] += 1
            continue
        while not (0 <= start < end <= len(text) and text[start:end] == surface):
            if i >= len(raw) or raw[i].startswith("T"):
                break
            surface += "\n" + raw[i]
            stats["surface_joined"] += 1
            i += 1
        yield typ, start, end, surface


def convert_document(text: str, ann: str, stats: Counter) -> Optional[dict]:
    """One document, or None when nothing placeable remains."""
    prepared = clean_with_index(text)
    if prepared is None:
        stats["doc_unaligned"] += 1
        return None
    cleaned, index = prepared
    entities: Dict[str, List[dict]] = {}
    seen = set()
    for typ, start, end, surface in iter_entities(text, ann, stats):
        if not (0 <= start < end <= len(text)) or text[start:end] != surface:
            stats["span_bad"] += 1
            continue
        placed = place_span(text, start, end, cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, kept_surface = placed
        key = (typ, ns, ne)
        if key in seen:
            stats["entity_duplicate"] += 1
            continue
        seen.add(key)
        entities.setdefault(typ, []).append({"text": kept_surface, "start": ns, "end": ne})
        stats["entity_kept"] += 1
    if not entities:
        stats["doc_empty"] += 1
        return None
    stats["doc_kept"] += 1
    return {"input": cleaned, "output": {"entities": entities}}


def _write(out: Path, kept: dict) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    for split in ("train", "test"):
        rows = kept.get(split) or []
        path = Path(f"{stem}.{split}.jsonl")
        n_ent = 0
        with path.open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(dumps_record(rec) + "\n")
                n_ent += sum(len(v) for v in rec["output"]["entities"].values())
        keys[split] = {normalize_group_key(rec["input"]) for rec in rows}
        if len(keys[split]) != len(rows):
            raise SystemExit(f"{split} has duplicate texts after the held-out pass")
        print(f"  {split}: {len(rows)} records, entity mentions {n_ent} -> {path}")
    both = keys["train"] & keys["test"]
    print(f"cross-split overlap train&test: {len(both)}")
    if both:
        raise SystemExit(f"overlap train&test is {len(both)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("raw_data/ukrainian"))
    args = parser.parse_args()
    data = ensure_release(args.cache)
    print(f"NER-UK data: {data}")
    split_of = parse_split((data / "dev-test-split.txt").read_text(encoding="utf-8"))
    stats: Counter = Counter()
    converted: Dict[str, List[dict]] = {"train": [], "test": []}
    seen_ids = set()
    for folder in ("bruk", "ng"):
        for ann in sorted((data / folder).glob("*.ann")):
            text_path = ann.with_suffix(".txt")
            if not text_path.is_file():
                stats["unpaired"] += 1
                continue
            dest = split_of.get(ann.stem)
            if dest is None:
                stats["unsplit"] += 1
                continue
            seen_ids.add(ann.stem)
            rec = convert_document(
                text_path.read_text(encoding="utf-8"),
                ann.read_text(encoding="utf-8"),
                stats,
            )
            if rec:
                assert_slices(rec)
                converted[dest].append(rec)
            stats[f"source_{dest}"] += 1
    missing = sorted(set(split_of) - seen_ids)
    if missing or stats["unsplit"] or stats["unpaired"]:
        raise SystemExit(
            f"split ids missing a pair: {len(missing)}; "
            f"files outside the split: {stats['unsplit']}; unpaired: {stats['unpaired']}"
        )
    kept, dropped = assign_held_out(converted)
    _write(args.out, kept)
    print(
        "source train {source_train} test {source_test}; docs kept {doc_kept} "
        "empty {doc_empty} unaligned {doc_unaligned}; "
        "entity mentions {entity_kept} duplicate {entity_duplicate} "
        "bad slices {span_bad} unplaced {span_dropped} "
        "surfaces joined {surface_joined}; other ann lines {ann_skipped} "
        "bad ann lines {ann_bad}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
