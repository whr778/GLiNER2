"""Convert RuNNE public JSONL to GLiNER2 JSONL.

Each ``ners`` entry is ``[start, end, TYPE]`` with ``end`` inclusive:
``sentences[start:end + 1]``. Nested spans are kept as separate
``{text, start, end}`` dicts. Train is labeled. Dev is unlabeled and is not
written. The labeled test is ``test_with_answers.jsonl`` joined to
``test.jsonl`` by ``id``.

The text is the same Wikinews source as NEREL (CC BY 2.5). The converted
splits are mirrored privately at ``whr778/runne`` and restored by
``tools/data/restore_from_hf.py``. There is no val split.

Usage::

    uv run python tools/data/convert_runne.py --out data/runne.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

SOURCE = "https://raw.githubusercontent.com/dialogue-evaluation/RuNNE/main/public_data"
FILES = {
    "train": "train.jsonl",
    "test": "test.jsonl",
    "answers": "test_with_answers.jsonl",
}
LEGACY = {
    "train": Path("raw_data/russian/runne_train_head.jsonl"),
    "test": Path("raw_data/russian/runne_test.jsonl"),
    "answers": Path("raw_data/russian/runne_test_with_answers.jsonl"),
}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def ensure_file(cache: Path, name: str) -> Path:
    """Cache path, else the file already stored under ``raw_data/russian/``, else download."""
    dest = cache / FILES[name]
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    legacy = LEGACY[name]
    if legacy.is_file() and legacy.stat().st_size > 0:
        return legacy
    _fetch(f"{SOURCE}/{FILES[name]}", dest)
    return dest


def _read_jsonl(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def convert_doc(row: dict, stats: Counter) -> Optional[dict]:
    """One labeled document, or None when no entity can be placed."""
    raw = row.get("sentences")
    if not isinstance(raw, str) or not raw.strip():
        stats["doc_bad"] += 1
        return None
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["doc_unaligned"] += 1
        return None
    cleaned, index = prepared
    entities: Dict[str, List[dict]] = {}
    seen = set()
    for ner in row.get("ners") or []:
        if not isinstance(ner, (list, tuple)) or len(ner) != 3:
            stats["span_bad"] += 1
            continue
        start, end, typ = ner
        if not isinstance(start, int) or not isinstance(end, int) or not isinstance(typ, str) or not typ:
            stats["span_bad"] += 1
            continue
        if start == end:
            stats["single_char"] += 1
        placed = place_span(raw, start, end + 1, cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, surface = placed
        key = (typ, ns, ne)
        if key in seen:
            stats["entity_duplicate"] += 1
            continue
        seen.add(key)
        entities.setdefault(typ, []).append({"text": surface, "start": ns, "end": ne})
        stats["entity_kept"] += 1
    if not entities:
        stats["doc_empty"] += 1
        return None
    stats["doc_kept"] += 1
    return {"input": cleaned, "output": {"entities": entities}}


def _write(out: Path, kept: dict, splits: Tuple[str, ...]) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    for split in splits:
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
    parser.add_argument("--cache", type=Path, default=Path("raw_data/russian/runne"))
    args = parser.parse_args()
    stats: Counter = Counter()
    train_rows = _read_jsonl(ensure_file(args.cache, "train"))
    test_rows = _read_jsonl(ensure_file(args.cache, "test"))
    answers = _read_jsonl(ensure_file(args.cache, "answers"))
    by_id = {}
    for row in test_rows:
        by_id[row.get("id")] = row
        by_id[str(row.get("id"))] = row
    labeled_test = []
    for ans in answers:
        doc = by_id.get(ans.get("id"))
        if doc is None:
            doc = by_id.get(str(ans.get("id")))
        if doc is None:
            stats["test_unjoined"] += 1
            continue
        labeled_test.append({"id": ans.get("id"), "sentences": doc.get("sentences"), "ners": ans.get("ners") or []})
    stats["source_train"] = len(train_rows)
    stats["source_test"] = len(labeled_test)
    stats["source_test_docs"] = len(test_rows)
    stats["source_answers"] = len(answers)
    converted = {
        "train": [rec for row in train_rows if (rec := convert_doc(row, stats))],
        "test": [rec for row in labeled_test if (rec := convert_doc(row, stats))],
    }
    for rows in converted.values():
        for rec in rows:
            assert_slices(rec)
    kept, dropped = assign_held_out(converted)
    _write(args.out, kept, ("train", "test"))
    print(
        "source train {source_train} test docs {source_test_docs} answers {source_answers} "
        "joined {source_test} unjoined {test_unjoined}; docs kept {doc_kept} "
        "empty {doc_empty} bad {doc_bad} unaligned {doc_unaligned}; "
        "entity mentions {entity_kept} single-char {single_char} "
        "bad {span_bad} unplaced {span_dropped} duplicate {entity_duplicate}. "
        "Dev is unlabeled and was not written.".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
