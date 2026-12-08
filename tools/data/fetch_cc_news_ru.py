"""Collect real Russian news from Common Crawl for annotation.

Source is ``hotchpotch/multilingual_cc_news`` config ``ru``, a parquet
repack of CloverSearch/cc-news-mutlilingual. The articles stay publisher
copyright. The output is a private research cache, the same rule as
``fetch_cc_news.py``.

Rows are ``{input, output: {}, source}``. ``--exclude`` skips documents
already collected, so a later pull appends instead of repeating.

    .venv/bin/python tools/data/fetch_cc_news_ru.py --count 1000 \\
        --out data/cc_news_ru_1000_raw.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Set

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _split import dumps_record, normalize_group_key  # noqa: E402

DATASET = "hotchpotch/multilingual_cc_news"
CONFIG = "ru"
RUSSIAN = {"ru", "rus"}


def load_keys(paths: List[Path]) -> Set[str]:
    """Document keys already collected."""
    keys: Set[str] = set()
    for path in paths:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                text = json.loads(line).get("input")
                if isinstance(text, str) and text.strip():
                    keys.add(normalize_group_key(text))
    return keys


def collect(count: int, min_chars: int, max_chars: int, seed: int,
            buffer_size: int, out: Path, exclude: Optional[Set[str]] = None) -> dict:
    """Stream the Russian config until ``count`` LID-checked documents are written."""
    from datasets import load_dataset
    from lumi_language_id import detect_language

    ds = load_dataset(DATASET, CONFIG, split="train", streaming=True)
    ds = ds.shuffle(seed=seed, buffer_size=buffer_size)
    stats = {"seen": 0, "empty": 0, "too_short": 0, "too_long": 0,
             "not_russian": 0, "duplicate": 0, "already_held": 0, "written": 0}
    already: Set[str] = exclude or set()
    seen_keys: Set[str] = set()

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in ds:
            stats["seen"] += 1
            text = (row.get("maintext") or "").strip()
            if not text:
                stats["empty"] += 1
                continue
            if len(text) < min_chars:
                stats["too_short"] += 1
                continue
            if len(text) > max_chars:
                stats["too_long"] += 1
                continue
            lang = detect_language(text[:1500])[0]
            if lang not in RUSSIAN:
                stats["not_russian"] += 1
                continue
            key = normalize_group_key(text)
            if key in already:
                stats["already_held"] += 1
                continue
            if key in seen_keys:
                stats["duplicate"] += 1
                continue
            seen_keys.add(key)
            fh.write(dumps_record({
                "input": text,
                "output": {},
                "source": {
                    "url": row.get("url"),
                    "title": row.get("title"),
                    "date": row.get("date_publish"),
                    "dataset": f"{DATASET}/{CONFIG}",
                },
            }) + "\n")
            stats["written"] += 1
            if stats["written"] >= count:
                break
            if stats["written"] % 100 == 0:
                print(f"  {stats['written']:,} written ({stats['seen']:,} seen)", flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--count", type=int, default=1000)
    ap.add_argument("--out", type=Path, default=Path("data/cc_news_ru_1000_raw.jsonl"))
    ap.add_argument("--min-chars", type=int, default=400)
    ap.add_argument("--max-chars", type=int, default=8000,
                    help="caps one document's annotation bill")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--buffer-size", type=int, default=10000)
    ap.add_argument("--exclude", type=Path, nargs="*", default=[],
                    help="JSONL already collected; skipped so a later pull appends")
    args = ap.parse_args()
    exclude = load_keys(args.exclude)
    if exclude:
        print(f"excluding {len(exclude):,} documents already held")
    print(f"streaming {DATASET}/{CONFIG} -> {args.out} (target {args.count:,})")
    stats = collect(args.count, args.min_chars, args.max_chars,
                    args.seed, args.buffer_size, args.out, exclude)
    print(f"wrote {stats['written']:,} documents to {args.out}")
    for key in ("seen", "empty", "too_short", "too_long",
                "not_russian", "duplicate", "already_held"):
        print(f"  {key:13s} {stats[key]:,}")
    return 0 if stats["written"] == args.count else 1


if __name__ == "__main__":
    raise SystemExit(main())
