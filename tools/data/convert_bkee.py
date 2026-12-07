"""Convert BKEE Vietnamese event extraction to GLiNER2 JSONL.

Nguyen et al. (LREC-COLING 2024) annotate sentence-level triggers and arguments
with character offsets. An argument is placed by its ``entity_id``, because the
same surface can occur twice in one sentence. Entity mentions are kept as well.
Sentences with no placeable trigger are dropped. Official train/dev/test are
kept. A sentence that also appears in a held-out split is dropped from train,
then val.

License: CC-BY-NC-4.0. Cite the paper when the corpus is used. The converted
splits are mirrored privately at ``whr778/bkee`` and restored by
``tools/data/restore_from_hf.py``.

Usage::

    uv run python tools/data/convert_bkee.py --out data/bkee.jsonl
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

SOURCE = "https://raw.githubusercontent.com/nhungnt7/BKEE/main/processed"
FILES = {"train": "train.json", "val": "dev.json", "test": "test.json"}


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def _span(raw: str, start: Any, end: Any, cleaned: str, index, stats: Counter) -> Optional[Dict[str, Any]]:
    placed = place_span(raw, start, end, cleaned, index)
    if placed is None:
        stats["span_dropped"] += 1
        return None
    ns, ne, surface = placed
    return {"text": surface, "start": ns, "end": ne}


def convert_row(row: Dict[str, Any], stats: Counter) -> Optional[Dict[str, Any]]:
    """One sentence, or None when no trigger can be placed."""
    raw = row.get("sentence")
    if not isinstance(raw, str) or not raw.strip():
        stats["row_empty"] += 1
        return None
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["row_unaligned"] += 1
        return None
    cleaned, index = prepared
    mentions = {
        ent["id"]: ent
        for ent in row.get("entity_mentions") or []
        if isinstance(ent, dict) and isinstance(ent.get("id"), str)
    }

    entities: Dict[str, List[Dict[str, Any]]] = {}
    seen_ent = set()
    for ent in mentions.values():
        label = ent.get("entity_type")
        if not isinstance(label, str) or not label.strip():
            stats["span_dropped"] += 1
            continue
        span = _span(raw, ent.get("start_char"), ent.get("end_char"), cleaned, index, stats)
        if span is None:
            continue
        key = (label, span["start"], span["end"])
        if key in seen_ent:
            continue
        seen_ent.add(key)
        entities.setdefault(label.strip(), []).append(span)
        stats["entity_kept"] += 1

    events_out: List[Dict[str, Any]] = []
    for ev in row.get("event_mentions") or []:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("event_type")
        trigger = ev.get("trigger") or {}
        if not isinstance(etype, str) or not etype.strip() or not isinstance(trigger, dict):
            stats["event_dropped"] += 1
            continue
        span = _span(raw, trigger.get("start_char"), trigger.get("end_char"), cleaned, index, stats)
        if span is None:
            stats["event_dropped"] += 1
            continue
        arguments: List[Dict[str, Any]] = []
        seen_arg = set()
        for arg in ev.get("arguments") or []:
            if not isinstance(arg, dict):
                continue
            role = arg.get("role")
            mention = mentions.get(arg.get("entity_id"))
            if not isinstance(role, str) or not role.strip() or mention is None:
                stats["arg_unlinked"] += 1
                continue
            arg_span = _span(
                raw, mention.get("start_char"), mention.get("end_char"), cleaned, index, stats
            )
            if arg_span is None:
                stats["arg_unlinked"] += 1
                continue
            key = (role.strip(), arg_span["start"], arg_span["end"])
            if key in seen_arg:
                stats["arg_duplicate"] += 1
                continue
            seen_arg.add(key)
            arguments.append({"role": role.strip(), "entity": arg_span})
            stats["arg_kept"] += 1
        events_out.append({
            "event_type": etype.strip(),
            "triggers": [span],
            "arguments": arguments,
        })
        stats["event_kept"] += 1
    if not events_out:
        stats["row_empty"] += 1
        return None
    stats["row_kept"] += 1
    output: Dict[str, Any] = {"events": events_out}
    if entities:
        output["entities"] = entities
    return {"input": cleaned, "output": output}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="Output base path; writes <base>.{train,val,test}.jsonl.")
    parser.add_argument("--cache", type=Path, default=Path("raw_data/vietnamese/bkee"),
                        help="Where the processed JSONL files are cached.")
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
        n_ev = n_arg = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in kept[split]:
                fh.write(dumps_record(rec) + "\n")
                n_ev += len(rec["output"]["events"])
                n_arg += sum(len(ev["arguments"]) for ev in rec["output"]["events"])
        print(f"  {split}: {len(kept[split])} records, events {n_ev}, arguments {n_arg} -> {out_path}")
    print(
        "source {source_train}/{source_val}/{source_test}; kept rows {row_kept} "
        "empty {row_empty} unaligned {row_unaligned}; events {event_kept} dropped {event_dropped}; "
        "args {arg_kept} unlinked {arg_unlinked} duplicate {arg_duplicate}; "
        "entities {entity_kept} spans dropped {span_dropped}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
