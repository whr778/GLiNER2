"""Convert Wojood, WojoodFine, and WojoodGaza nested NER to GLiNER2 JSONL.

The three releases are CoNLL from SinaLab (https://sina.birzeit.edu/wojood/).
Wojood and Gaza put the token and its tags on one space-separated line.
WojoodFine uses tabs: the token, then up to four tag columns. A tag cell can
hold more than one BIO tag (``I-ORG B-GPE``). Nested mentions stay separate
spans. Tokens are joined with a single space; the source files have no
character offsets.

A sentence with no entity is dropped. Official splits leak, and a few texts
repeat inside one split with two different tag sequences. Held-out copy wins,
test over val over train. The first copy of a repeated text is the one that
stays.

``CLUSTER`` and ``Cluster`` are both stored, as the Fine files spell them.
Gaza ships val and test only.

License: the release files say CC-BY-4.0 and also link CC-BY-ND-4.0, plus the
authors' limit to non-malicious, peaceful, and non-military use. Cite Jarrar,
Khalilia, and Ghanem (LREC 2022) for Wojood. The converted splits are mirrored
privately.

Usage::

    uv run python tools/data/convert_wojood.py --corpus wojood --out data/wojood.jsonl
    uv run python tools/data/convert_wojood.py --corpus wojood_fine --out data/wojood_fine.jsonl
    uv run python tools/data/convert_wojood.py --corpus wojood_gaza --out data/wojood_gaza.jsonl
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

DROPBOX = {
    "wojood": (
        "https://www.dropbox.com/scl/fo/q9f3s4wts53amot9wy5ix/"
        "AAOPAv9GItzunJyq4DwBt2M?rlkey=qpllgudw5cwcvpk6l6y8i1e7i&st=qoyvrrwh&dl=1"
    ),
    "wojood_fine": (
        "https://www.dropbox.com/scl/fo/64f99gix9x8wphzsww8zs/"
        "AAE6jGWdnxg6qdL4XXQI0I4?rlkey=5fa6y8cdmtqgkdmdwsn070zmf&st=0z9luvsa&dl=1"
    ),
    "wojood_gaza": (
        "https://www.dropbox.com/scl/fo/6m6tbe85cmgfeiypa003c/"
        "AGuU_vDRPb7U9Mao6Q1CjjU?rlkey=5z17ez5a8i55nc63c1cem9khm&st=3x2sohsw&dl=1"
    ),
}
# Nested files only. Flat copies share the sentences and drop the inner spans.
SPLIT_FILES = {
    "wojood": {
        "train": "Wojood1_1_nested/train.txt",
        "val": "Wojood1_1_nested/val.txt",
        "test": "Wojood1_1_nested/test.txt",
    },
    "wojood_fine": {
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
    },
    "wojood_gaza": {
        "val": "WojoodGaza_nested/split2K-val.txt",
        "test": "WojoodGaza_nested/split10K-test.txt",
    },
}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def _unzip(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zf:
        zf.extractall(dest)


def _unrar(src: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for cmd in (
        ["bsdtar", "-xf", str(src), "-C", str(dest)],
        ["7z", "x", f"-o{dest}", str(src)],
        ["unar", "-o", str(dest), str(src)],
    ):
        if shutil.which(cmd[0]) is None:
            continue
        subprocess.run(cmd, check=True)
        return
    raise SystemExit(f"no rar extractor for {src}; install bsdtar, 7z, or unar")


def _find_root(cache: Path, corpus: str) -> Optional[Path]:
    marker = next(iter(SPLIT_FILES[corpus].values()))
    direct = cache / marker
    if direct.is_file():
        return cache
    for hit in cache.rglob(Path(marker).name):
        root = hit
        for _ in Path(marker).parts:
            root = root.parent
        if (root / marker).is_file():
            return root
    return None


def ensure_release(cache: Path, corpus: str) -> Path:
    """Unpack the Dropbox folder into ``cache`` and return the corpus root."""
    found = _find_root(cache, corpus)
    if found is not None:
        return found
    archive = cache / f"{corpus}.zip"
    _fetch(DROPBOX[corpus], archive)
    unpacked = cache / "unpacked"
    _unzip(archive, unpacked)
    if corpus == "wojood":
        inner = next(unpacked.rglob("Wojood.zip"))
        _unzip(inner, unpacked / "inner")
    elif corpus == "wojood_fine":
        for rar in unpacked.rglob("*.rar"):
            _unrar(rar, unpacked / "inner")
    elif corpus == "wojood_gaza":
        inner = next(unpacked.rglob("WojoodGaza.zip"))
        _unzip(inner, unpacked / "inner")
    found = _find_root(cache, corpus)
    if found is None:
        raise SystemExit(f"{corpus} archive did not contain {SPLIT_FILES[corpus]}")
    return found


def parse_sentences(text: str, tabbed: bool) -> List[Tuple[List[str], List[List[str]]]]:
    """Sentences as token lists and per-token tag lists."""
    sentences = []
    tokens: List[str] = []
    tags: List[List[str]] = []
    for line in text.splitlines():
        if not line.strip():
            if tokens:
                sentences.append((tokens, tags))
                tokens, tags = [], []
            continue
        if tabbed:
            parts = line.split("\t")
            token = parts[0]
            pieces = []
            for cell in parts[1:]:
                pieces.extend(cell.split())
        else:
            parts = line.split()
            token = parts[0]
            pieces = parts[1:]
        tokens.append(token)
        tags.append(pieces)
    if tokens:
        sentences.append((tokens, tags))
    return sentences


def bio_spans(tokens: Sequence[str], tag_lists: Sequence[Sequence[str]]) -> List[Tuple[str, int, int]]:
    """Nested BIO tags to ``(label, start_char, end_char)`` on the space-joined text."""
    offsets = []
    pos = 0
    for i, tok in enumerate(tokens):
        if i:
            pos += 1
        start = pos
        pos += len(tok)
        offsets.append((start, pos))
    opens: List[List] = []
    spans: List[Tuple[str, int, int]] = []

    def close_until(end_tok: int, live: set) -> None:
        keep = []
        for span in opens:
            if id(span) in live:
                keep.append(span)
            else:
                s, e = offsets[span[1]][0], offsets[end_tok][1]
                spans.append((span[0], s, e))
        opens[:] = keep

    for i, tags in enumerate(tag_lists):
        live = set()
        for tag in tags:
            if tag in ("", "O"):
                continue
            if tag.startswith("B-") or tag.startswith("I-"):
                kind, label = tag[0], tag[2:]
            else:
                raise ValueError(f"unparsed tag {tag!r}")
            if kind == "I":
                found = None
                for span in reversed(opens):
                    if span[0] == label and id(span) not in live:
                        found = span
                        break
                if found is None:
                    span = [label, i]
                    opens.append(span)
                    live.add(id(span))
                else:
                    live.add(id(found))
            else:
                span = [label, i]
                opens.append(span)
                live.add(id(span))
        close_until(i - 1, live)
    if tokens:
        close_until(len(tokens) - 1, set())
    return spans


def sentence_record(
    tokens: Sequence[str],
    tag_lists: Sequence[Sequence[str]],
    stats: Counter,
) -> Optional[dict]:
    """One sentence, or None when it has no placeable entity."""
    raw = " ".join(tokens)
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["sent_unaligned"] += 1
        return None
    cleaned, index = prepared
    entities: Dict[str, List[dict]] = {}
    seen = set()
    for label, start, end in bio_spans(tokens, tag_lists):
        placed = place_span(raw, start, end, cleaned, index)
        if placed is None:
            stats["span_dropped"] += 1
            continue
        ns, ne, surface = placed
        key = (label, ns, ne)
        if key in seen:
            stats["entity_duplicate"] += 1
            continue
        seen.add(key)
        entities.setdefault(label, []).append({"text": surface, "start": ns, "end": ne})
        stats["entity_kept"] += 1
    if not entities:
        stats["sent_empty"] += 1
        return None
    stats["sent_kept"] += 1
    rec = {"input": cleaned, "output": {"entities": entities}}
    assert_slices(rec)
    return rec


def load_split(path: Path, tabbed: bool, stats: Counter) -> List[dict]:
    rows = []
    text = path.read_text(encoding="utf-8")
    for tokens, tags in parse_sentences(text, tabbed):
        stats["source_sents"] += 1
        rec = sentence_record(tokens, tags, stats)
        if rec is not None:
            rows.append(rec)
    return rows


def _write(out: Path, kept: dict, splits: Iterable[str]) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    present = [s for s in ("train", "val", "test") if s in splits]
    for split in present:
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
    names = list(keys)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            both = keys[a] & keys[b]
            print(f"cross-split overlap {a}&{b}: {len(both)}")
            if both:
                raise SystemExit(f"overlap {a}&{b} is {len(both)}")


def convert_corpus(root: Path, corpus: str, out: Path) -> None:
    tabbed = corpus == "wojood_fine"
    stats: Counter = Counter()
    converted: Dict[str, List[dict]] = {}
    for split, rel in SPLIT_FILES[corpus].items():
        path = root / rel
        if not path.is_file():
            raise SystemExit(f"input not found: {path}")
        converted[split] = load_split(path, tabbed, stats)
        stats[f"source_{split}"] = stats["source_sents"]
        stats["source_sents"] = 0
    kept, dropped = assign_held_out(converted)
    _write(out, kept, converted)
    print(
        "kept {sent_kept}; empty {sent_empty}; unaligned {sent_unaligned}; "
        "mentions {entity_kept}; duplicate spans {entity_duplicate}; "
        "unplaced {span_dropped}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", required=True, choices=sorted(SPLIT_FILES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--input", type=Path, help="Unpacked corpus root. Downloads when omitted.")
    parser.add_argument("--cache", type=Path, default=Path("raw_data/arabic_wojood"))
    args = parser.parse_args()
    root = args.input if args.input is not None else ensure_release(args.cache / args.corpus, args.corpus)
    print(f"{args.corpus} root: {root}")
    convert_corpus(root, args.corpus, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
