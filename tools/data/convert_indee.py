"""Convert the public Hindi and Bengali disaster-event XML to GLiNER2 JSONL.

The files are the unzipped Hindi and Bengali trees in
debajyotidasgupta/Multilingual-Event-Extraction. Each document is one record.
A NATURAL_EVENT or MAN_MADE_EVENT element is one event. Its type is the source
string ``TAG:TYPE`` (NATURAL_EVENT:COLD_WAVE). The trigger is the ``<W>`` text
inside that element. Argument elements (``PLACE-ARG``, ``CASUALTIES-ARG``, and
the rest) sit beside the event and attach by ``LINK EVENT_ARG``. Source
spellings stay in the JSONL. ``EVENT-COREF-LINK`` is not converted. A text
that also appears in a held-out split is dropped from train, then val.

Marathi, Tamil, and English are not in that public tree. The FIRE 2020 EDNIL
zips are encrypted and the decryption key is issued at task registration, so
those files are not converted here.

The GitHub repository license is MIT and covers the code. The news text has
no license in that repository. The private mirrors are whr778/indee_hi and
whr778/indee_bn.

Usage::

    uv run python tools/data/convert_indee.py --out data/indee.jsonl
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional
from urllib.request import urlretrieve

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record  # noqa: E402

ZIP_URL = (
    "https://github.com/debajyotidasgupta/Multilingual-Event-Extraction"
    "/archive/refs/heads/main.zip"
)
EVENT_TAGS = {"NATURAL_EVENT", "MAN_MADE_EVENT"}
TREES = {
    "hi": {
        "train": "hindi_ee/train",
        "val": "hindi_ee/valid",
        "test": "hindi_ee/test",
    },
    "bn": {
        "train": "beng_ee/train_bengali",
        "val": "beng_ee/valid_bengali",
        "test": "beng_ee/test_bengali",
    },
}


def _contiguous(ranges: List[tuple]) -> List[tuple]:
    if not ranges:
        return []
    ordered = sorted(ranges)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start == merged[-1][1]:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [tuple(pair) for pair in merged]


def document_to_record(xml_text: str, stats: Counter) -> Optional[dict]:
    """One document, or None when no trigger can be placed.

    The input is every ``<W>`` in document order, joined with no extra
    separator. A trigger is the ``<W>`` text of an event element, not the
    text of a nested argument. An argument is kept only when its LINK names
    an event that was kept. ``EVENT-COREF-LINK`` words stay in the input and
    are not a trigger or an argument.
    """
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        stats["xml_broken"] += 1
        return None
    parts: List[str] = []
    events: List[tuple] = []
    args: List[tuple] = []

    def pos() -> int:
        return sum(len(part) for part in parts)

    def walk(elem: ET.Element, into: Optional[List[tuple]]) -> None:
        if elem.tag == "W":
            text = elem.text or ""
            start = pos()
            parts.append(text)
            if text and into is not None:
                into.append((start, start + len(text)))
            return
        if elem.tag == "EVENT-COREF-LINK":
            stats["coref_skipped"] += 1
            for child in list(elem):
                walk(child, None)
            return
        if elem.tag in EVENT_TAGS:
            ranges: List[tuple] = []
            for child in list(elem):
                walk(child, ranges)
            events.append((elem, ranges))
            return
        if elem.tag.endswith("-ARG"):
            link = None
            ranges = []
            for child in list(elem):
                if child.tag == "LINK":
                    link = child.attrib.get("EVENT_ARG")
                    continue
                walk(child, ranges)
            args.append((elem.tag, link, ranges))
            return
        for child in list(elem):
            walk(child, into)

    walk(root, None)
    raw = "".join(parts)
    if not raw.strip():
        stats["empty"] += 1
        return None
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["unaligned"] += 1
        return None
    cleaned, index = prepared

    def placed_ranges(ranges: List[tuple]) -> List[dict]:
        spans = []
        for start, end in _contiguous(ranges):
            placed = place_span(raw, start, end, cleaned, index)
            if placed is None:
                stats["span_dropped"] += 1
                continue
            ns, ne, surface = placed
            spans.append({"text": surface, "start": ns, "end": ne})
        return spans

    events_out = []
    by_id = {}
    for elem, ranges in events:
        etype = (elem.attrib.get("TYPE") or "").strip()
        if not etype:
            stats["event_no_type"] += 1
            continue
        triggers = placed_ranges(ranges)
        if not triggers:
            stats["trigger_dropped"] += 1
            continue
        event = {
            "event_type": f"{elem.tag}:{etype}",
            "triggers": triggers,
            "arguments": [],
        }
        events_out.append(event)
        eid = elem.attrib.get("ID")
        if eid is not None:
            by_id[eid] = event
        stats["event_kept"] += 1
    for role, link, ranges in args:
        parent = by_id.get(link) if link else None
        spans = placed_ranges(ranges)
        if parent is None or not spans:
            stats["arg_unlinked"] += 1
            continue
        for span in spans:
            parent["arguments"].append({"role": role, "entity": span})
            stats["arg_kept"] += 1
    if not events_out:
        stats["no_event"] += 1
        return None
    rec = {"input": cleaned, "output": {"events": events_out}}
    assert_slices(rec)
    stats["doc_kept"] += 1
    return rec


def _ensure_tree(cache: Path) -> Path:
    marker = cache / "Multilingual-Event-Extraction-main"
    if marker.is_dir():
        return marker
    cache.mkdir(parents=True, exist_ok=True)
    zip_path = cache / "main.zip"
    if not zip_path.is_file():
        print(f"Downloading {ZIP_URL}", flush=True)
        urlretrieve(ZIP_URL, zip_path)
    print(f"Extracting {zip_path}", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache)
    if not marker.is_dir():
        raise SystemExit(f"expected {marker} after extracting the GitHub archive")
    return marker


def convert(cache: Path) -> Dict[str, Dict[str, List[dict]]]:
    root = _ensure_tree(cache) / "data" / "unzipped"
    out: Dict[str, Dict[str, List[dict]]] = {}
    for lang, splits in TREES.items():
        by_split: Dict[str, List[dict]] = {}
        stats: Counter = Counter()
        for split, folder in splits.items():
            directory = root / folder
            if not directory.is_dir():
                raise SystemExit(f"missing {directory}")
            rows = []
            files = sorted(directory.glob("*.xml"))
            print(f"{lang} {split}: {len(files)} xml files", flush=True)
            for path in files:
                stats[f"{split} read"] += 1
                text = path.read_text(encoding="utf-8", errors="replace")
                rec = document_to_record(text, stats)
                if rec is not None:
                    rows.append(rec)
            by_split[split] = rows
        kept, dropped = assign_held_out(by_split)
        stats.update(dropped)
        row = kept["train"][0]
        ev = row["output"]["events"][0]
        trig = ev["triggers"][0]
        print(
            f"trace {lang} train[0] type={ev['event_type']} "
            f"trigger={trig['text']!r} slice={row['input'][trig['start']:trig['end']]!r} "
            f"n_args={len(ev['arguments'])}",
            flush=True,
        )
        print(f"{lang} {dict(stats)}", flush=True)
        out[lang] = kept
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="Base path. Writes <stem>_<lang>.{train,val,test}.jsonl.")
    parser.add_argument("--cache", type=Path,
                        default=Path("/Volumes/Development/tmp/indee_raw"))
    args = parser.parse_args()
    stem = args.out.with_suffix("") if args.out.suffix == ".jsonl" else args.out
    stem.parent.mkdir(parents=True, exist_ok=True)
    for lang, by_split in convert(args.cache).items():
        for split, rows in by_split.items():
            path = Path(f"{stem}_{lang}.{split}.jsonl")
            with path.open("w", encoding="utf-8") as handle:
                for rec in rows:
                    handle.write(dumps_record(rec) + "\n")
            print(f"{lang} {split}: {len(rows)} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
