"""Convert Collection3 CoNLL NER to GLiNER2 JSONL.

``RCC-MSU/collection3`` is token and BIO (``token\\tB-PER``). ``<DOCSTART>``
separates documents and is skipped. A blank line separates sentences. Tokens
of one sentence are joined with a space, the same way
``convert_phoner_covid.py`` joins a syllable row, and each ``B-``/``I-`` run
becomes ``{text, start, end}``. Sentences with no entity are dropped.
Official train/validation/test are kept (validation is written as val).

The Hub card license is ``other``. The converted splits are mirrored privately
at ``whr778/collection3`` and restored by ``tools/data/restore_from_hf.py``.

Usage::

    uv run python tools/data/convert_collection3.py --out data/collection3.jsonl
"""

from __future__ import annotations

import argparse
import gzip
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

SOURCE = "https://huggingface.co/datasets/RCC-MSU/collection3/resolve/main/data"
FILES = {"train": "train.txt.gz", "val": "valid.txt.gz", "test": "test.txt.gz"}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def convert_sentence(tokens: Sequence[str], tags: Sequence[str], stats: Counter) -> Optional[dict]:
    """One sentence, or None when it has no placeable entity."""
    if not tokens or len(tokens) != len(tags):
        stats["sent_bad"] += 1
        return None
    raw = " ".join(tokens)
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["sent_unaligned"] += 1
        return None
    cleaned, index = prepared
    offs = []
    pos = 0
    for token in tokens:
        offs.append((pos, pos + len(token)))
        pos += len(token) + 1
    entities: Dict[str, List[dict]] = {}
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
        stats["sent_empty"] += 1
        return None
    stats["sent_kept"] += 1
    return {"input": cleaned, "output": {"entities": entities}}


def records_from_lines(lines: Sequence[str], stats: Counter) -> List[dict]:
    """Sentences in one CoNLL file. ``<DOCSTART>`` is not a token."""
    out: List[dict] = []
    sent: List[Tuple[str, str]] = []

    def flush() -> None:
        if not sent:
            return
        stats["source_sentences"] += 1
        rec = convert_sentence([tok for tok, _ in sent], [tag for _, tag in sent], stats)
        if rec:
            out.append(rec)
        sent.clear()

    for line in lines:
        line = line.rstrip("\r")
        if line.strip() == "<DOCSTART>":
            stats["docstart"] += 1
            flush()
            continue
        if not line.strip():
            flush()
            continue
        if "\t" not in line:
            stats["bad_line"] += 1
            continue
        tok, tag = line.split("\t", 1)
        sent.append((tok, tag))
    flush()
    return out


def _read_gz(path: Path) -> List[str]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return fh.read().splitlines()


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
    parser.add_argument("--cache", type=Path, default=Path("raw_data/russian/collection3"))
    args = parser.parse_args()
    stats: Counter = Counter()
    converted: Dict[str, List[dict]] = {}
    for split, name in FILES.items():
        path = args.cache / name
        _fetch(f"{SOURCE}/{name}", path)
        rows = records_from_lines(_read_gz(path), stats)
        for rec in rows:
            assert_slices(rec)
        converted[split] = rows
        stats[f"kept_before_leak_{split}"] = len(rows)
    kept, dropped = assign_held_out(converted)
    _write(args.out, kept, ("train", "val", "test"))
    print(
        "sentences {source_sentences}; docstart {docstart}; kept {sent_kept} "
        "empty {sent_empty} bad {sent_bad} unaligned {sent_unaligned} bad lines {bad_line}; "
        "entity mentions {entity_kept} spans dropped {span_dropped}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
