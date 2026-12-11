"""Convert ai4bharat/naamapadam to per-language GLiNER2 JSONL.

Naamapadam (Mhaske et al., ACL 2023) is NER for 11 Indic languages. Train is
projected from Samanantar. Test sets for most languages are manual. Official
train/validation/test are kept. Source tags stay PER, ORG, and LOC. A text
that also appears in a held-out split is dropped from train, then val.

The dataset script states CC-BY-NC-4.0. The Hub card licenses the packaging
as CC0. The private mirrors are whr778/naamapadam_<lang>.

Usage::

    uv run python tools/data/convert_naamapadam.py --out data/naamapadam.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assign_held_out  # noqa: E402
from _split import dumps_record  # noqa: E402
from convert_hf_token_ner import bio_offset_record  # noqa: E402

HF_ID = "ai4bharat/naamapadam"
LANGS = {
    "as": "Assamese",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ml": "Malayalam",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
    "ta": "Tamil",
    "te": "Telugu",
}
SPLIT_FILE = {"train": "train", "val": "val", "test": "test"}
TAG_NAMES = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


def _download(lang: str, cache: Path) -> Path:
    from huggingface_hub import hf_hub_download
    name = f"data/{lang}_IndicNER_v1.0.zip"
    print(f"Downloading {HF_ID} {name}", flush=True)
    return Path(hf_hub_download(HF_ID, name, repo_type="dataset", local_dir=cache))


def _rows(zip_path: Path, lang: str, split: str) -> Iterable[dict]:
    inner = f"{lang}_{split}.json"
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(inner) as handle:
            for line in handle:
                if not line.strip():
                    continue
                yield json.loads(line)


def _tags(ner) -> List[str]:
    out = []
    for tag in ner or []:
        if isinstance(tag, int) and 0 <= tag < len(TAG_NAMES):
            out.append(TAG_NAMES[tag])
        elif isinstance(tag, str):
            out.append(tag)
        else:
            out.append("O")
    return out


def convert_lang(lang: str, cache: Path) -> tuple[Dict[str, List[dict]], Counter]:
    """One language. Official splits. Source tags. Held-out texts leave train."""
    zip_path = _download(lang, cache)
    by_split: Dict[str, List[dict]] = {}
    stats: Counter = Counter()
    for split, filename_split in SPLIT_FILE.items():
        kept = []
        for row in _rows(zip_path, lang, filename_split):
            stats[f"{split} read"] += 1
            rec = bio_offset_record(row.get("words") or [], _tags(row.get("ner")))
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
        f"trace {lang} train[0] labels={sorted(row['output']['entities'])} "
        f"span={span['text']!r} slice={row['input'][span['start']:span['end']]!r}",
        flush=True,
    )
    return kept, stats


def write_lang(stem: Path, lang: str, by_split: Dict[str, List[dict]]) -> None:
    for split, rows in by_split.items():
        path = Path(f"{stem}_{lang}.{split}.jsonl")
        with path.open("w", encoding="utf-8") as handle:
            for rec in rows:
                handle.write(dumps_record(rec) + "\n")
        print(f"  {lang} {split}: {len(rows)} -> {path}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="Base path. Writes <stem>_<lang>.{train,val,test}.jsonl.")
    parser.add_argument("--langs", default="all",
                        help="Comma-separated codes or 'all'.")
    parser.add_argument("--cache", type=Path,
                        default=Path("/Volumes/Development/tmp/naamapadam_raw"))
    args = parser.parse_args()
    if args.langs.strip().lower() == "all":
        langs = list(LANGS)
    else:
        langs = [code.strip() for code in args.langs.split(",") if code.strip()]
        unknown = [code for code in langs if code not in LANGS]
        if unknown:
            raise SystemExit(f"unknown language(s) {unknown}; choose from {sorted(LANGS)}")
    stem = args.out.with_suffix("") if args.out.suffix == ".jsonl" else args.out
    stem.parent.mkdir(parents=True, exist_ok=True)
    for lang in langs:
        print(f"{lang} {LANGS[lang]}", flush=True)
        by_split, stats = convert_lang(lang, args.cache)
        write_lang(stem, lang, by_split)
        print(f"  {lang} {dict(stats)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
