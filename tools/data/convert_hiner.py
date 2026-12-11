"""Convert cfilt/HiNER-original to GLiNER2 JSONL.

HiNER (Murthy et al., LREC 2022) is human-annotated Hindi NER. The public
files omit the ILCI portion. Official train/validation/test are kept. Source
tags stay in the JSONL (PERSON, LOCATION, ORGANIZATION, FESTIVAL, GAME,
LANGUAGE, LITERATURE, MISC, NUMEX, RELIGION, TIMEX). A text that also appears
in a held-out split is dropped from train, then val.

License: CC-BY-SA-4.0. The private mirror is whr778/hiner.

Usage::

    uv run python tools/data/convert_hiner.py --out data/hiner.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assign_held_out  # noqa: E402
from _split import dumps_record  # noqa: E402
from convert_hf_token_ner import bio_offset_record  # noqa: E402

HF = "https://huggingface.co/datasets/cfilt/HiNER-original/resolve/main/data"
FILES = {"train": "train.json", "val": "validation.json", "test": "test.json"}
LABELS = "labels_list.txt"


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        dest.write_bytes(resp.read())


def _names(path: Path) -> List[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tags(ids, names: List[str]) -> List[str]:
    out = []
    for tag in ids:
        if isinstance(tag, int) and 0 <= tag < len(names):
            out.append(names[tag])
        elif isinstance(tag, str):
            out.append(tag)
        else:
            out.append("O")
    return out


def convert(cache: Path) -> tuple[Dict[str, List[dict]], Counter]:
    """Official splits, source tags, held-out texts removed from train."""
    _fetch(f"{HF}/{LABELS}", cache / LABELS)
    names = _names(cache / LABELS)
    by_split: Dict[str, List[dict]] = {}
    stats: Counter = Counter()
    for split, filename in FILES.items():
        _fetch(f"{HF}/{filename}", cache / filename)
        rows = json.loads((cache / filename).read_text(encoding="utf-8"))
        kept = []
        for row in rows:
            stats[f"{split} read"] += 1
            rec = bio_offset_record(row.get("tokens") or [], _tags(row.get("ner_tags") or [], names))
            if rec is None:
                stats[f"{split} empty"] += 1
                continue
            kept.append(rec)
        by_split[split] = kept
    kept, dropped = assign_held_out(by_split)
    stats.update(dropped)
    row = kept["train"][0]
    span = next(iter(row["output"]["entities"].values()))[0]
    print(
        f"trace train[0] labels={sorted(row['output']['entities'])} "
        f"span={span['text']!r} slice={row['input'][span['start']:span['end']]!r}",
        flush=True,
    )
    return kept, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/Volumes/Development/tmp/hiner_raw"))
    args = parser.parse_args()
    by_split, stats = convert(args.cache)
    stem = args.out.with_suffix("") if args.out.suffix == ".jsonl" else args.out
    stem.parent.mkdir(parents=True, exist_ok=True)
    for split, rows in by_split.items():
        path = Path(f"{stem}.{split}.jsonl")
        path.write_text("".join(dumps_record(rec) + "\n" for rec in rows), encoding="utf-8")
        print(f"{split}: {len(rows)} -> {path}", flush=True)
    print(dict(stats), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
