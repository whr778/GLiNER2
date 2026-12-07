"""Convert PhoNER COVID-19 syllable NER to GLiNER2 JSONL.

VinAI ships the annotation on syllable tokens (Truong, Dao, and Nguyen, NAACL
2021). The text is those syllables joined with a space, and each ``B-``/``I-``
run becomes ``{text, start, end}``. Official train/dev/test are kept. A text
that also appears in a held-out split is dropped from train, then val.

The release terms allow research and education and forbid redistribution.
The converted splits are mirrored privately at ``whr778/phoner_covid19`` so
``restore_from_hf.py`` can bring them back. That mirror is not a publication.

Usage::

    uv run python tools/data/convert_phoner_covid.py --out data/phoner_covid19.jsonl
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

SOURCE = "https://raw.githubusercontent.com/VinAIResearch/PhoNER_COVID19/main/data/syllable"
FILES = {
    "train": "train_syllable.json",
    "val": "dev_syllable.json",
    "test": "test_syllable.json",
}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def convert_row(row: Dict[str, Any], stats: Counter) -> Optional[Dict[str, Any]]:
    """One ``{words, tags}`` row, or None when it has no placeable entity."""
    words = row.get("words") or []
    tags = row.get("tags") or []
    if not words or len(words) != len(tags):
        stats["row_bad"] += 1
        return None
    words = [w if isinstance(w, str) else str(w) for w in words]
    tags = [t if isinstance(t, str) else str(t) for t in tags]
    raw = " ".join(words)
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["row_unaligned"] += 1
        return None
    cleaned, index = prepared
    offs: List[tuple] = []
    pos = 0
    for word in words:
        offs.append((pos, pos + len(word)))
        pos += len(word) + 1

    entities: Dict[str, List[Dict[str, Any]]] = {}
    i = 0
    while i < len(tags):
        tag = tags[i]
        if not tag.startswith("B-") or tag == "B-":
            i += 1
            continue
        typ = tag[2:]
        start, end = offs[i]
        i += 1
        while i < len(tags) and tags[i] == f"I-{typ}":
            end = offs[i][1]
            i += 1
        placed = place_span(raw, start, end, cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, surface = placed
        entities.setdefault(typ, []).append({"text": surface, "start": ns, "end": ne})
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
    parser.add_argument("--cache", type=Path, default=Path("raw_data/vietnamese/phoner_syllable"),
                        help="Where the syllable JSONL files are cached.")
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
        "empty {row_empty} bad {row_bad} unaligned {row_unaligned}; "
        "entities {entity_kept} spans dropped {span_dropped}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
