"""Convert NEREL v1.1 to GLiNER2 JSONL.

Brat ``.ann``/``.txt`` pairs. A contiguous ``T`` span is kept as
``{text, start, end}``. A discontinuous span (semicolon offsets) is not one
slice and is dropped. ``R`` lines become relations: Arg1 is the head surface
and Arg2 is the tail surface, both strings. ``N`` lines are Wikidata links and
are skipped. Nested entities stay separate spans. ``EVENT`` is an entity type;
``annotation.conf`` has an empty events section.

Official train/dev/test are kept (dev is written as val). A text that also
appears in a held-out split is dropped from train, then val.

Wikinews text is CC BY 2.5. The paper (Loukachevitch et al., LRE 2023,
https://doi.org/10.1007/s10579-023-09674-z) is CC BY 4.0. The GitHub repo has
no LICENSE file. The converted splits are mirrored privately at
``whr778/nerel`` and restored by ``tools/data/restore_from_hf.py``.

Usage::

    uv run python tools/data/convert_nerel.py --out data/nerel.jsonl
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

TARBALL = "https://codeload.github.com/nerel-ds/NEREL/tar.gz/refs/heads/master"
SPLITS = (("train", "train"), ("dev", "val"), ("test", "test"))


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def _find_release(cache: Path) -> Optional[Path]:
    direct = cache / "NEREL-v1.1"
    if (direct / "train").is_dir():
        return direct
    for hit in cache.glob("*/NEREL-v1.1"):
        if (hit / "train").is_dir():
            return hit
    return None


def ensure_release(cache: Path) -> Path:
    """The v1.1 directory, downloading the GitHub tarball when the cache is empty."""
    found = _find_release(cache)
    if found is not None:
        return found
    tarball = cache / "NEREL-master.tar.gz"
    _fetch(TARBALL, tarball)
    with tarfile.open(tarball, "r:gz") as tar:
        tar.extractall(cache, filter="data")
    found = _find_release(cache)
    if found is None:
        raise SystemExit(f"{TARBALL} did not contain NEREL-v1.1")
    return found


def convert_document(text: str, ann: str, stats: Counter) -> Optional[dict]:
    """One document, or None when nothing placeable remains."""
    prepared = clean_with_index(text)
    if prepared is None:
        stats["doc_unaligned"] += 1
        return None
    cleaned, index = prepared
    by_id: Dict[str, dict] = {}
    entities: Dict[str, List[dict]] = {}
    seen = set()
    relations: List[dict] = []
    entity_lines: List[str] = []
    relation_lines: List[str] = []
    for line in ann.splitlines():
        if not line:
            continue
        if line[0] == "T":
            entity_lines.append(line)
        elif line[0] == "R":
            relation_lines.append(line)
        elif line.startswith("N"):
            stats["wikidata_skipped"] += 1
        elif not line.startswith(("#", "*")):
            stats["ann_skipped"] += 1

    for line in entity_lines:
        bits = line.split("\t", 2)
        if len(bits) != 3:
            stats["ann_skipped"] += 1
            continue
        tid, mid, surface = bits
        parts = mid.split(" ", 1)
        if len(parts) != 2:
            stats["ann_skipped"] += 1
            continue
        typ, offs = parts
        if ";" in offs or len(offs.split()) != 2:
            stats["discontinuous"] += 1
            continue
        start_s, end_s = offs.split()
        try:
            start, end = int(start_s), int(end_s)
        except ValueError:
            stats["span_bad"] += 1
            continue
        if not (0 <= start < end <= len(text)) or text[start:end] != surface:
            stats["span_bad"] += 1
            continue
        placed = place_span(text, start, end, cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, kept_surface = placed
        span = {"text": kept_surface, "start": ns, "end": ne}
        by_id[tid] = span
        key = (typ, ns, ne)
        if key in seen:
            stats["entity_duplicate"] += 1
            continue
        seen.add(key)
        entities.setdefault(typ, []).append(span)
        stats["entity_kept"] += 1

    for line in relation_lines:
        bits = line.split("\t", 2)
        if len(bits) < 2:
            stats["rel_dropped"] += 1
            continue
        fields = bits[1].split()
        if len(fields) < 3:
            stats["rel_dropped"] += 1
            continue
        rtype = fields[0]
        args = {}
        for field in fields[1:]:
            if ":" in field:
                name, value = field.split(":", 1)
                args[name] = value
        head = by_id.get(args.get("Arg1", ""))
        tail = by_id.get(args.get("Arg2", ""))
        if head is None or tail is None or not rtype:
            stats["rel_dropped"] += 1
            continue
        relations.append({rtype: {"head": head["text"], "tail": tail["text"]}})
        stats["rel_kept"] += 1

    if not entities and not relations:
        stats["doc_empty"] += 1
        return None
    stats["doc_kept"] += 1
    output: dict = {}
    if entities:
        output["entities"] = entities
    if relations:
        output["relations"] = relations
    return {"input": cleaned, "output": output}


def _write(out: Path, kept: dict, splits: Tuple[str, ...]) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    for split in splits:
        rows = kept.get(split) or []
        path = Path(f"{stem}.{split}.jsonl")
        n_ent = n_rel = 0
        with path.open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(dumps_record(rec) + "\n")
                n_ent += sum(len(v) for v in (rec["output"].get("entities") or {}).values())
                n_rel += len(rec["output"].get("relations") or [])
        keys[split] = {normalize_group_key(rec["input"]) for rec in rows}
        if len(keys[split]) != len(rows):
            raise SystemExit(f"{split} has duplicate texts after the held-out pass")
        print(f"  {split}: {len(rows)} records, entity mentions {n_ent}, relations {n_rel} -> {path}")
    names = list(splits)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            both = keys[left] & keys[right]
            print(f"cross-split overlap {left}&{right}: {len(both)}")
            if both:
                raise SystemExit(f"overlap {left}&{right} is {len(both)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("raw_data/russian/NEREL"))
    args = parser.parse_args()
    root = ensure_release(args.cache)
    print(f"NEREL root: {root}")
    stats: Counter = Counter()
    converted: Dict[str, List[dict]] = {}
    for src, dest in SPLITS:
        folder = root / src
        rows = []
        docs = 0
        for ann in sorted(folder.glob("*.ann")):
            text_path = ann.with_suffix(".txt")
            if not text_path.is_file():
                stats["unpaired"] += 1
                continue
            docs += 1
            rec = convert_document(
                text_path.read_text(encoding="utf-8"),
                ann.read_text(encoding="utf-8"),
                stats,
            )
            if rec:
                assert_slices(rec)
                rows.append(rec)
        stats[f"source_{dest}"] = docs
        converted[dest] = rows
    kept, dropped = assign_held_out(converted)
    _write(args.out, kept, ("train", "val", "test"))
    print(
        "source {source_train}/{source_val}/{source_test}; docs kept {doc_kept} "
        "empty {doc_empty} unaligned {doc_unaligned} unpaired {unpaired}; "
        "entity mentions {entity_kept} discontinuous {discontinuous} "
        "bad slices {span_bad} unplaced {span_dropped} duplicate {entity_duplicate}; "
        "relations {rel_kept} dropped {rel_dropped}; "
        "wikidata lines skipped {wikidata_skipped}; other ann lines {ann_skipped}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
