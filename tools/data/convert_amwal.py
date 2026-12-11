"""Convert AMWAL Arabic financial NER to GLiNER2 JSONL.

The published files are spaCy DocBins, ``train_data.spacy`` and ``test.spacy``,
in https://github.com/Muhsabrys/AMWAL (Abdo, Hatekar, and Cavar, FinNLP 2025,
https://aclanthology.org/2025.finnlp-1.20/). There is no val split and no
LICENSE file. The articles are from Almal, Al-Sharq, and Aljazeera. The
converted splits are mirrored privately at ``whr778/amwal``.

Two spaCy labels are renamed before they are stored. ``GPE`` becomes
``AMWAL_GPE``: the spans are not geopolitical entities, and ``GPE`` is the
OntoNotes type kept for places such as Thailand. ``Events`` becomes
``AMWAL_Events``: the spans are words such as financing and import, not the
named events already stored as ``Events`` (pandemic, epidemic). ``Metrics``
is kept; its spans are names of measures (revenue, profit), the same kind of
mention as the existing ``metrics`` label. El-Haj (arXiv:2610.25854) discusses
this resource and does not release it.

Usage::

    uv run --with spacy python tools/data/convert_amwal.py --out data/amwal.jsonl
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

RAW = "https://github.com/Muhsabrys/AMWAL/raw/refs/heads/main"
FILES = {"train": "train_data.spacy", "test": "test.spacy"}
# The label strings in the published DocBins. A new one must be mapped before
# it is written, because the unified label file has to name every label.
SOURCE_LABELS = {
    "BANK", "CITY", "CORP", "COUNTRY", "CURRENCY", "Events", "FINANCIAL_INSTRUMENT",
    "FinMarket", "GOVERNMENT_ENTITY", "GPE", "MEDIA", "Metrics", "NATIONALITY",
    "OFFICIAL", "ORG", "PERSON", "PRODUCT_OR_SERVICE", "QUNATITY_OR_UNIT", "ROLE",
    "STOCK_EXCHANGE", "TIME",
}
# See the module docstring. These source labels already name a different concept.
RENAME = {"GPE": "AMWAL_GPE", "Events": "AMWAL_Events"}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def ensure_release(cache: Path) -> Path:
    """The two DocBins, downloaded into ``cache`` when they are not already there."""
    for name in FILES.values():
        _fetch(f"{RAW}/{name}", cache / name)
    return cache


def doc_to_record(
    text: str,
    spans: Sequence[Tuple[str, int, int]],
    stats: Counter,
) -> Optional[dict]:
    """One document. ``spans`` are ``(label, start, end)`` on ``text``.

    Returns None when the document has no usable entity. ``GPE`` is renamed
    before it is stored.
    """
    indexed = clean_with_index(text)
    if indexed is None:
        stats["doc_unaligned"] += 1
        return None
    cleaned, index = indexed
    entities: Dict[str, List[dict]] = {}
    seen = set()
    for label, start, end in spans:
        if label not in SOURCE_LABELS:
            stats["label_unknown"] += 1
            stats[f"unknown {label}"] += 1
            continue
        placed = place_span(text, start, end, cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, surface = placed
        stored = RENAME.get(label, label)
        key = (stored, ns, ne)
        if key in seen:
            stats["entity_duplicate"] += 1
            continue
        seen.add(key)
        entities.setdefault(stored, []).append({"text": surface, "start": ns, "end": ne})
        stats["entity_kept"] += 1
    if not entities:
        stats["doc_empty"] += 1
        return None
    stats["doc_kept"] += 1
    return {"input": cleaned, "output": {"entities": entities}}


def _load_split(path: Path, stats: Counter) -> List[dict]:
    import spacy
    from spacy.tokens import DocBin

    nlp = spacy.blank("ar")
    docs = DocBin().from_disk(path).get_docs(nlp.vocab)
    out = []
    for doc in docs:
        stats["source_docs"] += 1
        rec = doc_to_record(
            doc.text,
            [(ent.label_, ent.start_char, ent.end_char) for ent in doc.ents],
            stats,
        )
        if rec is None:
            continue
        assert_slices(rec)
        out.append(rec)
    return out


def _write(out: Path, kept: dict) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    for split in ("train", "test"):
        rows = kept.get(split) or []
        path = Path(f"{stem}.{split}.jsonl")
        mentions = 0
        with path.open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(dumps_record(rec) + "\n")
                mentions += sum(len(v) for v in rec["output"]["entities"].values())
        keys[split] = {normalize_group_key(rec["input"]) for rec in rows}
        if len(keys[split]) != len(rows):
            raise SystemExit(f"{split} has duplicate texts after the held-out pass")
        print(f"  {split}: {len(rows)} records, entity mentions {mentions} -> {path}")
    both = keys["train"] & keys["test"]
    print(f"cross-split overlap train&test: {len(both)}")
    if both:
        raise SystemExit(f"overlap train&test is {len(both)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("raw_data/arabic_financial/amwal"))
    args = parser.parse_args()
    cache = ensure_release(args.cache)
    stats: Counter = Counter()
    converted = {
        "train": _load_split(cache / FILES["train"], stats),
        "test": _load_split(cache / FILES["test"], stats),
    }
    if stats["doc_unaligned"] or stats["label_unknown"]:
        unknown = {k: v for k, v in stats.items() if str(k).startswith("unknown ")}
        raise SystemExit(
            f"unaligned docs {stats['doc_unaligned']}; unknown labels {unknown}"
        )
    kept, dropped = assign_held_out(converted)
    _write(args.out, kept)
    print(
        "source docs {source_docs}; kept {doc_kept}; empty {doc_empty}; "
        "mentions {entity_kept}; duplicate spans {entity_duplicate}; "
        "unplaced spans {span_dropped}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
