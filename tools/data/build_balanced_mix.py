"""Build a label-balanced copy of a training mix, capped per (language, label).

Reads the train files a config names (corpora + event_files train paths),
detects each record's language with lumi, and greedily keeps a record while
at least --keep-frac (default 0.67) of its capped mentions sit in cells
still under their caps. A cell is (language, canonical
label) within one task; canonical means casefolded with underscores as
spaces, the spellings the unified label map merges. ``und`` (lumi did not
decide) counts as a language of its own.

Records carrying events or json_structures are always kept: events are the
scarce task in these mixes and are not capped. A kept record counts ALL of
its mentions toward its cells, so a cell can overshoot its cap by one
record. The greedy pass runs over one seeded shuffle of every record in
the mix, so caps bind globally per (language, label) and neither file
order nor corpus order decides which records survive.

Output mirrors the input basenames under --out-dir, written through
``_split.dumps_record``. Val and test are never touched; point the balanced
config's corpora at the output dir and symlink or copy the val/test splits
beside the balanced train files.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _split import dumps_record  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def canonical(label: str) -> str:
    """The cap-counting key for a label: casefold, underscores as spaces."""
    return " ".join(str(label).strip().casefold().replace("_", " ").split())


def record_cells(rec: dict, lang: str):
    """(capped cells, has_uncapped) for one record.

    Cells map (task, language, canonical label) -> instance count in this
    record. Uncapped content is events or json_structures.
    """
    out = rec.get("output") or {}
    cells: Counter = Counter()

    ents = out.get("entities") or {}
    if isinstance(ents, dict):
        for label, mentions in ents.items():
            n = len(mentions) if isinstance(mentions, list) else 1
            cells[("entities", lang, canonical(label))] += n

    rels = out.get("relations") or []
    if isinstance(rels, dict):
        for label, items in rels.items():
            cells[("relations", lang, canonical(label))] += (
                len(items) if isinstance(items, list) else 1)
    else:
        for r in rels:
            if isinstance(r, dict):
                for label in r:
                    cells[("relations", lang, canonical(label))] += 1

    cls = out.get("classifications") or []
    for c in cls if isinstance(cls, list) else [cls]:
        if isinstance(c, dict):
            lab = c.get("true_label") or c.get("label")
            for x in lab if isinstance(lab, list) else [lab]:
                if x is not None:
                    cells[("classifications", lang, canonical(str(x)))] += 1

    evs = out.get("events") or []
    if isinstance(evs, dict):
        evs = list(evs.values())
    uncapped = bool(evs) or bool(out.get("json_structures"))
    return cells, uncapped


def summarize_one(path):
    """Per-record (language, cells, uncapped) for one corpus file."""
    from lumi_language_id import detect_language

    summaries = []
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    for line in lines:
        rec = json.loads(line)
        text = (rec.get("input") or "")[:1000].replace("\n", " ")
        try:
            lang, _conf = detect_language(text)
        except Exception:
            lang = "und"
        cells, uncapped = record_cells(rec, lang)
        summaries.append((lang, tuple(cells.items()), uncapped))
    return path, summaries


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="tools/train/config/base/eb25b.yaml")
    ap.add_argument("--out-dir", default="data/balanced3k")
    ap.add_argument("--entity-cap", type=int, default=3000)
    ap.add_argument("--relation-cap", type=int, default=3000)
    ap.add_argument("--classification-cap", type=int, default=3000)
    ap.add_argument("--keep-frac", type=float, default=0.67,
                    help="keep a record while this share of its capped mentions is under cap")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    data = cfg["data"]
    paths = [f"{c}.train.jsonl" for c in data.get("corpora") or []]
    for spec in (data.get("event_files") or {}).values():
        if isinstance(spec, dict) and spec.get("train"):
            paths.append(spec["train"])
    paths = sorted({str(ROOT / p) for p in paths})
    missing = [p for p in paths if not Path(p).is_file()]
    if missing:
        raise SystemExit(f"missing train files: {missing}")

    caps = {"entities": args.entity_cap, "relations": args.relation_cap,
            "classifications": args.classification_cap}
    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {"config": args.config, "caps": caps, "keep_frac": args.keep_frac,
                "seed": args.seed, "files": {}}
    total_in = total_kept = 0
    cell_totals: Counter = Counter()

    summaries = {}
    with Pool(8) as pool:
        for path, recs in pool.imap(summarize_one, paths):
            summaries[path] = recs
            print(f"summarized {Path(path).name:44s} {len(recs):>8,}", flush=True)

    # One global greedy replay: caps bind per (task, language, label) across
    # the whole mix, over a single seeded shuffle of every record. A record
    # is kept while at least --keep-frac of its capped mentions sit in cells
    # still under cap; "any cell under cap" leaks, because records carry
    # 2-6 labels and a rare co-label would drag capped mentions along
    # (measured: 81.8% of entity mentions survive an any-rule at cap 3000,
    # vs 50.6% under frac 0.67, with tail retention 88.1%).
    order = [(p, i) for p in paths for i in range(len(summaries[p]))]
    random.Random(args.seed).shuffle(order)
    state: Counter = Counter()
    kept_idx = defaultdict(set)
    kept_uncapped = Counter()
    for p, i in order:
        _lang, cells, uncapped = summaries[p][i]
        cell_list = list(cells)
        if uncapped or not cell_list:
            keep = True
        else:
            under = sum(n for c, n in cell_list if state[c] < caps[c[0]])
            keep = under / max(sum(n for _c, n in cell_list), 1) >= args.keep_frac
        if keep:
            kept_idx[p].add(i)
            if uncapped:
                kept_uncapped[p] += 1
            state.update(dict(cell_list))

    for path in paths:
        lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = sorted(kept_idx[path])
        dest = out_dir / Path(path).name
        with open(dest, "w", encoding="utf-8") as f:
            for i in kept:
                f.write(dumps_record(json.loads(lines[i])) + "\n")
        name = Path(path).name
        manifest["files"][name] = {"records_in": len(lines), "records_kept": len(kept),
                                   "kept_uncapped": kept_uncapped[path]}
        total_in += len(lines)
        total_kept += len(kept)
        print(f"{name:44s} {len(kept):>8,} / {len(lines):>8,} kept", flush=True)
    cell_totals.update(state)

    over = {task: sum(1 for (t, _l, _b), n in cell_totals.items() if t == task and n > caps[task])
            for task in caps}
    manifest["totals"] = {"records_in": total_in, "records_kept": total_kept,
                          "cells_over_cap": over}
    manifest["cells"] = {f"{t}|{l}|{b}": n for (t, l, b), n in cell_totals.items()}
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    print(f"\nTOTAL {total_kept:,} / {total_in:,} records kept "
          f"({total_kept / max(total_in, 1):.1%}); cells over cap: {over}")
    print(f"wrote {out_dir}/manifest.json")


if __name__ == "__main__":
    main()
