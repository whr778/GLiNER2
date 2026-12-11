"""Convert ArBanking77 and the AraFinNLP 2024 split to classification JSONL.

Both corpora are the CSVs in https://github.com/SinaLab/ArBanking77 (CC-BY-SA-4.0).
Arabic intent names are stored as the English names in ``Banking77_intents.csv``.
Every record offers the same 77-intent menu. The task name is ``banking intent``.

``arbanking77`` is the 2023 release: MSA and Palestinian train, val, and test
(Jarrar et al., ArabicNLP 2023, https://aclanthology.org/2023.arabicnlp-1.22/).

``arafinnlp2024`` is that release plus the Moroccan, Saudi, and Tunisian test
files used by the shared task (Malaysha et al., ArabicNLP 2024,
https://aclanthology.org/2024.arabicnlp-1.34/). A query that also appears in
one of those test files is dropped from this corpus's train. It stays in
``arbanking77`` train, whose test does not contain it. Do not train both
train splits in one mix.

A text that carries two different intents is dropped from every split. El-Haj
(arXiv:2610.25854) discusses both resources and does not release them.

Usage::

    uv run python tools/data/convert_arbanking77.py --corpus arbanking77 \\
        --out data/arbanking77.jsonl
    uv run python tools/data/convert_arbanking77.py --corpus arafinnlp2024 \\
        --out data/arafinnlp2024.jsonl
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assign_held_out  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402

RAW = "https://raw.githubusercontent.com/SinaLab/ArBanking77/main/data"
INTENTS = "Banking77_intents.csv"
TASK = "banking intent"
SPLITS = {
    "arbanking77": {
        "train": ["Banking77_Arabized_MSA_PAL_train.csv"],
        "val": ["Banking77_Arabized_MSA_PAL_val.csv"],
        "test": [
            "Banking77_Arabized_MSA_test.csv",
            "Banking77_Arabized_PAL_test.csv",
        ],
    },
    "arafinnlp2024": {
        "train": ["Banking77_Arabized_MSA_PAL_train.csv"],
        "val": ["Banking77_Arabized_MSA_PAL_val.csv"],
        "test": [
            "Banking77_Arabized_MSA_test.csv",
            "Banking77_Arabized_PAL_test.csv",
            "Banking77_Arabized_Moroccan_test.csv",
            "Banking77_Arabized_Saudi_test.csv",
            "Banking77_Arabized_Tunisian_test.csv",
        ],
    },
}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def ensure_release(cache: Path, names: List[str]) -> None:
    for name in names:
        _fetch(f"{RAW}/{name}", cache / name)


def load_intents(path: Path) -> Dict[str, str]:
    """Arabic intent name to the English name. Both columns are unique."""
    out: Dict[str, str] = {}
    english = set()
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            ar = (row.get("label_ar") or "").strip()
            en = (row.get("label_en") or "").strip()
            if not ar or not en:
                raise SystemExit(f"blank intent row in {path}")
            if ar in out or en in english:
                raise SystemExit(f"duplicate intent {ar!r} / {en!r}")
            out[ar] = en
            english.add(en)
    if len(out) != 77:
        raise SystemExit(f"{path} has {len(out)} intents, expected 77")
    return out


def read_rows(path: Path, ar_to_en: Dict[str, str]) -> List[Tuple[str, str]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            text = row.get("text") or ""
            label = (row.get("label") or "").strip()
            if not text.strip():
                continue
            if label not in ar_to_en:
                raise SystemExit(f"unmapped label {label!r} in {path}")
            rows.append((text, ar_to_en[label]))
    return rows


def convert(cache: Path, corpus: str) -> Tuple[Dict[str, List[dict]], Counter]:
    """Official splits for one corpus. Conflicting intents are removed first."""
    spec = SPLITS[corpus]
    ar_to_en = load_intents(cache / INTENTS)
    menu = sorted(set(ar_to_en.values()))
    stats: Counter = Counter()
    raw: Dict[str, List[Tuple[str, str]]] = {}
    labels_for: Dict[str, set] = defaultdict(set)
    for split, names in spec.items():
        rows: List[Tuple[str, str]] = []
        for name in names:
            rows.extend(read_rows(cache / name, ar_to_en))
        raw[split] = rows
        stats[f"source_{split}"] = len(rows)
        for text, label in rows:
            labels_for[normalize_group_key(text)].add(label)
    conflicts = {key for key, labels in labels_for.items() if len(labels) > 1}
    stats["intent_conflicts"] = len(conflicts)
    converted: Dict[str, List[dict]] = {}
    for split, rows in raw.items():
        kept = []
        for text, label in rows:
            if normalize_group_key(text) in conflicts:
                stats[f"conflict_{split}"] += 1
                continue
            kept.append({"input": text, "output": {"classifications": [{
                "task": TASK,
                "labels": menu,
                "true_label": [label],
            }]}})
        converted[split] = kept
    kept, dropped = assign_held_out(converted)
    for key, count in dropped.items():
        stats[f"held_out {key}"] = count
    return kept, stats


def _write(out: Path, kept: dict) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    for split in ("train", "val", "test"):
        rows = kept.get(split) or []
        if not rows:
            raise SystemExit(f"{split} is empty")
        path = Path(f"{stem}.{split}.jsonl")
        with path.open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(dumps_record(rec) + "\n")
        keys[split] = {normalize_group_key(rec["input"]) for rec in rows}
        if len(keys[split]) != len(rows):
            raise SystemExit(f"{split} has duplicate texts after the held-out pass")
        print(f"  {split}: {len(rows)} records -> {path}")
    overlap = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        both = keys[a] & keys[b]
        overlap.append(f"{a}&{b}={len(both)}")
        if both:
            raise SystemExit(f"overlap {a}&{b} is {len(both)}")
    print("cross-split overlap " + " ".join(overlap))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", required=True, choices=sorted(SPLITS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("raw_data/arabic_financial/arbanking77"))
    args = parser.parse_args()
    names = [INTENTS]
    for group in SPLITS[args.corpus].values():
        names.extend(group)
    ensure_release(args.cache, names)
    kept, stats = convert(args.cache, args.corpus)
    print(
        f"{args.corpus}: source train {stats['source_train']} val {stats['source_val']} "
        f"test {stats['source_test']}; intent conflicts {stats['intent_conflicts']}"
    )
    _write(args.out, kept)
    held = {k: v for k, v in stats.items() if str(k).startswith("held_out ")}
    if held:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(held.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
