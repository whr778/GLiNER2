"""Split the Grok 4.7 Russian CC-News annotation into train, val, and test.

Reads the 1,000-document pilot at ``data/cc_news_ru_grok47.jsonl`` and writes
``data/cc_news_ru_grok47.{train,val,test}.jsonl`` through ``SplitWriter``.
Each document is grouped on its input text, so one article cannot land in two
splits. This does not call the API.

    uv run python tools/data/split_cc_news_ru_grok47.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _split import SplitWriter, add_split_args  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data" / "cc_news_ru_grok47.jsonl"
OUT = REPO / "data" / "cc_news_ru_grok47.jsonl"


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=SRC)
    parser.add_argument("--out", type=Path, default=OUT)
    add_split_args(parser)
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.src.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len({row["input"] for row in rows}):
        raise SystemExit(f"{args.src} has duplicate inputs")
    with SplitWriter(args.out, ratios=args.split_ratios, seed=args.split_seed) as writer:
        for row in rows:
            writer.write(row)
        print(writer.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
