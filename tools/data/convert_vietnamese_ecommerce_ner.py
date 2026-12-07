"""Convert ViEcomNER product-title NER to GLiNER2 JSONL.

``tnhyen/vietnamese-ecommerce-ner`` is Vietnamese product titles with character
offsets and 24 labels (CC-BY-NC-SA-4.0). The converted splits are mirrored
privately at ``whr778/vietnamese_ecommerce_ner`` and restored by
``tools/data/restore_from_hf.py``. The stored entity text is ignored when
it disagrees with the slice: the slice is the gold. Official
train/validation/test are kept. A title that also appears in a held-out split
is dropped from train, then val.

Usage::

    uv run python tools/data/convert_vietnamese_ecommerce_ner.py \\
        --out data/vietnamese_ecommerce_ner.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record  # noqa: E402

SOURCE = "https://huggingface.co/datasets/tnhyen/vietnamese-ecommerce-ner/resolve/main"
FILES = {"train": "train.jsonl", "val": "validation.jsonl", "test": "test.jsonl"}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def convert_row(row: Dict[str, Any], stats: Counter) -> Optional[Dict[str, Any]]:
    """One title, or None when no entity slice can be placed."""
    raw = row.get("text")
    if not isinstance(raw, str) or not raw.strip():
        stats["row_empty"] += 1
        return None
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["row_unaligned"] += 1
        return None
    cleaned, index = prepared
    entities: Dict[str, List[Dict[str, Any]]] = {}
    seen = set()
    for ent in row.get("entities") or []:
        if not isinstance(ent, dict):
            continue
        label = ent.get("label")
        if not isinstance(label, str) or not label.strip():
            stats["span_dropped"] += 1
            continue
        placed = place_span(raw, ent.get("start_char"), ent.get("end_char"), cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, surface = placed
        key = (label, ns, ne)
        if key in seen:
            stats["span_duplicate"] += 1
            continue
        seen.add(key)
        stored = ent.get("text")
        if isinstance(stored, str) and stored and stored != raw[ent["start_char"]:ent["end_char"]]:
            stats["text_disagrees"] += 1
        entities.setdefault(label.strip(), []).append({"text": surface, "start": ns, "end": ne})
        stats["entity_kept"] += 1
    if not entities:
        stats["row_empty"] += 1
        return None
    stats["row_kept"] += 1
    return {"input": cleaned, "output": {"entities": entities}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="Output base path; writes <base>.{train,val,test}.jsonl.")
    parser.add_argument("--cache", type=Path, default=Path("raw_data/vietnamese/ecommerce"),
                        help="Where the source JSONL files are cached.")
    args = parser.parse_args()

    stats: Counter = Counter()
    converted: Dict[str, List[Dict[str, Any]]] = {}
    for split, name in FILES.items():
        path = args.cache / name
        _fetch(f"{SOURCE}/{name}", path)
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        stats[f"source_{split}"] = len(rows)
        converted[split] = [rec for row in rows if (rec := convert_row(row, stats))]
        for rec in converted[split]:
            assert_slices(rec)

    kept, dropped = assign_held_out(converted)
    stem = args.out.with_suffix("") if args.out.suffix == ".jsonl" else args.out
    stem.parent.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        out_path = Path(f"{stem}.{split}.jsonl")
        n_ent = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in kept[split]:
                fh.write(dumps_record(rec) + "\n")
                n_ent += sum(len(v) for v in rec["output"]["entities"].values())
        print(f"  {split}: {len(kept[split])} records, entities {n_ent} -> {out_path}")
    print(
        "source {source_train}/{source_val}/{source_test}; kept rows {row_kept} "
        "empty {row_empty} unaligned {row_unaligned}; entities {entity_kept} "
        "dropped {span_dropped} duplicate {span_duplicate} text disagrees {text_disagrees}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
