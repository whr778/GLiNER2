"""Convert pythainlp/thainer-corpus-v2.2 to GLiNER2 JSONL.

The corpus is already tokenized with PyThaiNLP newmm. ``words`` includes the
space token, so the text is ``"".join(words)`` with no extra spaces. Each
``B-`` span plus the following ``I-`` spans of the same type is written as
``{text, start, end}`` into the NFKC-cleaned input. Every label on the
record receives its Thai NER 2.2 glossary gloss under
``output.entity_descriptions``. Official
train/validation/test splits are kept. A text that also appears in a held-out
split is dropped from train, then val, so the test stays blind.

License: CC-BY-3.0. Zenodo https://doi.org/10.5281/zenodo.10795907.

Usage::

    uv run python tools/data/convert_thainer.py --out data/thainer_v2_2.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from _split import clean_text, dumps_record, normalize_group_key  # noqa: E402
from label_glossary import described  # noqa: E402

HF_ID = "pythainlp/thainer-corpus-v2.2"
SPLIT_MAP = {"train": "train", "validation": "val", "test": "test"}
HELD_OUT_FIRST = ("test", "val", "train")


def tag_names(features) -> List[str]:
    """ClassLabel names on the ``ner`` feature. The parquet metadata wins."""
    feat = features["ner"]
    inner = getattr(feat, "feature", None)
    names = getattr(inner, "names", None) or getattr(feat, "names", None)
    if not names:
        raise SystemExit("ner feature has no ClassLabel names")
    return list(names)


def _clean_index(text: str) -> Tuple[str, Optional[List[int]]]:
    """Map raw offsets onto ``clean_text`` output.

    Returns ``(cleaned, None)`` when the text is unchanged, else an index
    ``old -> new`` of length ``len(text) + 1``. Sara am (U+0E33) expands and
    BOM / zero-width space disappear, so offsets taken on the raw join would
    not address the line ``dumps_record`` writes.
    """
    cleaned = clean_text(text)
    if cleaned == text:
        return cleaned, None
    pos = [0] * (len(text) + 1)
    pieces: List[str] = []
    cur = 0
    i = 0
    n = len(text)
    while i < n:
        j = i + 1
        while j < n and unicodedata.combining(text[j]):
            j += 1
        piece = clean_text(text[i:j])
        for k in range(i, j):
            pos[k] = cur
        pieces.append(piece)
        cur += len(piece)
        i = j
    pos[n] = cur
    rebuilt = "".join(pieces)
    if rebuilt != cleaned:
        raise ValueError("clean_text changed cross-character boundaries")
    return rebuilt, pos


def convert_row(row: Dict[str, Any], names: Sequence[str]) -> Optional[Dict[str, Any]]:
    """One ``{words, ner}`` row to ``{input, output.entities}``, or None if it has no entity."""
    words = row.get("words") or []
    ids = row.get("ner") or []
    if not words or not ids:
        return None
    n = min(len(words), len(ids))
    words = [w if isinstance(w, str) else str(w) for w in words[:n]]
    ids = list(ids[:n])
    tags = [
        names[i] if isinstance(i, int) and 0 <= i < len(names) else "O"
        for i in ids
    ]
    offs: List[Tuple[int, int]] = []
    pos = 0
    for word in words:
        offs.append((pos, pos + len(word)))
        pos += len(word)
    raw = "".join(words)
    if not raw.strip():
        return None

    spans: List[Tuple[str, int, int]] = []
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
        spans.append((typ, start, end))
    if not spans:
        return None

    cleaned, index = _clean_index(raw)
    entities: Dict[str, List[Dict[str, Any]]] = {}
    for typ, start, end in spans:
        ns, ne = (start, end) if index is None else (index[start], index[end])
        if not (0 <= ns < ne <= len(cleaned)):
            continue
        surface = cleaned[ns:ne]
        if not surface:
            continue
        entities.setdefault(typ, []).append({"text": surface, "start": ns, "end": ne})
    if not entities:
        return None
    return attach_glosses({"input": cleaned, "output": {"entities": entities}})


def attach_glosses(record: Dict[str, Any]) -> Dict[str, Any]:
    """Fill empty ``entity_descriptions`` for every glossed label this record uses.

    The key is the raw label string. A label absent from the record is not
    added. A non-empty description already stored for that key is kept.
    """
    output = record.get("output")
    if not isinstance(output, dict):
        return record
    entities = output.get("entities")
    if not isinstance(entities, dict) or not entities:
        return record
    rows, _notes = described("thainer_v2_2", entities)
    if not rows:
        return record
    existing = output.get("entity_descriptions")
    descriptions = dict(existing) if isinstance(existing, dict) else {}
    for label, text in rows:
        if label not in entities:
            continue
        current = descriptions.get(label)
        if isinstance(current, str) and current.strip():
            continue
        descriptions[label] = text
    if descriptions:
        output["entity_descriptions"] = descriptions
    return record


def assign_splits(
    by_split: Dict[str, List[Dict[str, Any]]],
) -> Tuple[Dict[str, List[Dict[str, Any]]], Counter]:
    """Drop a text from train, then val, when the same text is held out.

    Within one split, the first copy of a text is the one that stays.
    """
    owner: Dict[str, str] = {}
    for split in HELD_OUT_FIRST:
        for rec in by_split.get(split) or []:
            owner.setdefault(normalize_group_key(rec["input"]), split)
    kept = {split: [] for split in HELD_OUT_FIRST}
    dropped: Counter = Counter()
    for split in ("train", "val", "test"):
        seen = set()
        for rec in by_split.get(split) or []:
            key = normalize_group_key(rec["input"])
            if owner[key] != split:
                dropped[f"{split} held in {owner[key]}"] += 1
                continue
            if key in seen:
                dropped[f"{split} duplicate"] += 1
                continue
            seen.add(key)
            kept[split].append(rec)
    return kept, dropped


def _check_record(rec: Dict[str, Any]) -> None:
    """The written line must still address the cleaned text."""
    written = json.loads(dumps_record(rec))
    text = written["input"]
    if clean_text(text) != text:
        raise ValueError("dumps_record changed input after clean_text")
    for spans in (written["output"].get("entities") or {}).values():
        for span in spans:
            if text[span["start"]:span["end"]] != span["text"]:
                raise ValueError(
                    f"span {span['start']}:{span['end']} covers "
                    f"{text[span['start']:span['end']]!r}, not {span['text']!r}"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="Output base path; writes <base>.{train,val,test}.jsonl.")
    parser.add_argument("--hf-id", default=HF_ID,
                        help=f"HuggingFace dataset id (default: {HF_ID}).")
    parser.add_argument("--max-records", type=int, default=-1,
                        help="Max records per split to read (-1 = all).")
    args = parser.parse_args()

    from datasets import load_dataset

    print(f"Loading {args.hf_id} ...")
    ds = load_dataset(args.hf_id)
    names = tag_names(ds["train"].features)
    print(f"ner ClassLabel names ({len(names)}): {names}")

    converted: Dict[str, List[Dict[str, Any]]] = {}
    stats: Counter = Counter()
    traced = False
    for hf_split, out_split in SPLIT_MAP.items():
        if hf_split not in ds:
            print(f"  (skip: no '{hf_split}' split)")
            converted[out_split] = []
            continue
        rows = ds[hf_split]
        stats[f"source_{out_split}"] = len(rows)
        kept_rows: List[Dict[str, Any]] = []
        for n_seen, row in enumerate(rows):
            if 0 <= args.max_records <= n_seen:
                break
            rec = convert_row(row, names)
            if rec is None:
                stats[f"no_entity_{out_split}"] += 1
                continue
            _check_record(rec)
            if not traced and out_split == "train":
                words = [w if isinstance(w, str) else str(w) for w in row["words"]]
                ids = list(row["ner"])
                tags = [names[i] for i in ids]
                hit = next(
                    (j for j, w in enumerate(words) if w == " " and tags[j].startswith("I-")),
                    None,
                )
                if hit is not None:
                    lo, hi = max(0, hit - 3), min(len(words), hit + 4)
                    print("TRACE words", words[lo:hi])
                    print("TRACE ner", ids[lo:hi])
                    print("TRACE tags", tags[lo:hi])
                    print("TRACE joined", "".join(words))
                    print("TRACE record", rec)
                    traced = True
            kept_rows.append(rec)
        converted[out_split] = kept_rows
        stats[f"converted_{out_split}"] = len(kept_rows)

    kept, dropped = assign_splits(converted)
    stem = args.out.with_suffix("") if args.out.suffix == ".jsonl" else args.out
    stem.parent.mkdir(parents=True, exist_ok=True)
    lengths: List[int] = []
    for split in ("train", "val", "test"):
        out_path = Path(f"{stem}.{split}.jsonl")
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in kept[split]:
                fh.write(dumps_record(rec) + "\n")
                lengths.append(len(rec["input"]))
        n_ent = sum(
            len(v) for rec in kept[split] for v in rec["output"]["entities"].values()
        )
        print(f"  {split}: wrote {len(kept[split])} entities={n_ent} -> {out_path}")
    if lengths:
        lengths.sort()
        def pct(p: float) -> int:
            return lengths[min(len(lengths) - 1, int(p * (len(lengths) - 1)))]
        print(f"chars min={lengths[0]} p50={pct(0.50)} p90={pct(0.90)} max={lengths[-1]}")
    print(f"source {dict(stats)}")
    print(f"dropped {dict(dropped) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
