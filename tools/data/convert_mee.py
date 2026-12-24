"""Convert MEE multilingual event extraction to GLiNER2 JSONL.

Pouran Ben Veyseh, Ebrahimi, Dernoncourt, and Nguyen (EMNLP 2022,
https://aclanthology.org/2022.emnlp-main.652/, arXiv:2211.05955) release
English, Spanish, Portuguese, Polish, Turkish, Hindi, Japanese, and Korean
Wikipedia sentences with entity mentions, event triggers, and argument roles.
Official train/dev/test are kept. Dev is written as val.

Offsets are character positions in the space-joined tokens. A span is stored
only when a slice of that text equals the annotated surface, or equals it
after spacing is ignored. The stored text is the slice. A span that cannot
be placed is dropped. A trigger that cannot be placed drops the event. An
argument whose entity cannot be placed is dropped.

After placement, spans are repaired onto ``segmented:*`` token edges: edge
spaces are trimmed, a near-complete partial word is expanded onto its covering
tokens, and a Japanese particle or space trigger is moved onto the next
content word when that word is a known trigger of the same event type, or when
the gold is a particle and the next word is at least two characters. A
Japanese fragment whose compact form ends with a prefix of the covering
lexicon word is moved onto that word. A span that still misses a token edge
is dropped.

The official zip URL timed out. The converter tries that URL, then the
Internet Archive copy of the same zip. The zip has no LICENSE file. The
converted splits are mirrored privately at ``whr778/mee``.

Usage::

    uv run python tools/data/convert_mee.py --out data/mee.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _mee_repair import repair_records  # noqa: E402
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record  # noqa: E402

OFFICIAL = "http://nlp.uoregon.edu/download/MEE/MEE.zip"
ARCHIVE = (
    "https://web.archive.org/web/20231117062854id_/"
    "http://nlp.uoregon.edu/download/MEE/MEE.zip"
)
LANGS = (
    "english", "spanish", "portuguese", "polish",
    "turkish", "hindi", "japanese", "korean",
)
SOURCE_SPLITS = {"train": "train", "dev": "val", "test": "test"}
SHIFT = 20


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _compact(text: str) -> str:
    return "".join(ch for ch in text if not ch.isspace())


def _exact(text: str, start: int, end: int, surface: str) -> bool:
    return 0 <= start < end <= len(text) and text[start:end] == surface


def _compact_slice(text: str, start: int, surface: str) -> Optional[Tuple[int, int]]:
    """Slice from ``start`` whose non-space characters equal those of ``surface``."""
    want = _compact(surface)
    if not want or start < 0 or start >= len(text):
        return None
    if not surface[:1].isspace():
        while start < len(text) and text[start].isspace():
            start += 1
    got: List[str] = []
    end = start
    while end < len(text) and len(got) < len(want):
        if not text[end].isspace():
            got.append(text[end])
        end += 1
    if "".join(got) != want:
        return None
    if not surface[-1:].isspace():
        while end > start and text[end - 1].isspace():
            end -= 1
    if start < end and _compact(text[start:end]) == want:
        return start, end
    return None


def _unique_find(text: str, surface: str) -> Optional[Tuple[int, int]]:
    first = text.find(surface)
    if first < 0 or text.find(surface, first + 1) >= 0:
        return None
    return first, first + len(surface)


def _unique_compact(text: str, surface: str) -> Optional[Tuple[int, int]]:
    want = _compact(surface)
    if not want:
        return None
    hay = _compact(text)
    first = hay.find(want)
    if first < 0 or hay.find(want, first + 1) >= 0:
        return None
    seen = 0
    start = end = None
    for i, ch in enumerate(text):
        if ch.isspace():
            continue
        if seen == first and start is None:
            start = i
        seen += 1
        if seen == first + len(want):
            end = i + 1
            break
    if start is None or end is None:
        return None
    return start, end


def _nearest(hits: List[Tuple[int, int, int, int]]) -> Tuple[Optional[Tuple[int, int]], bool]:
    """``(span, ambiguous)``. ``ambiguous`` is true when two nearest spans tie."""
    if not hits:
        return None, False
    best_abs = min(hit[0] for hit in hits)
    best = {(hit[2], hit[3]) for hit in hits if hit[0] == best_abs}
    if len(best) != 1:
        return None, True
    return next(iter(best)), False


def _trim(text: str, start: int, end: int, surface: str) -> Optional[Tuple[int, int]]:
    if not surface[:1].isspace():
        while start < end and text[start].isspace():
            start += 1
    if not surface[-1:].isspace():
        while end > start and text[end - 1].isspace():
            end -= 1
    if start < end:
        return start, end
    return None


def place_mention(text: str, start_raw: Any, end_raw: Any, surface: Any) -> Optional[Tuple[int, int]]:
    """Raw offsets of one mention, or None when no slice can be trusted."""
    if not isinstance(surface, str) or not surface:
        return None
    start = _as_int(start_raw)
    end = _as_int(end_raw)
    if start is not None and end is not None and _exact(text, start, end, surface):
        return start, end
    if start is not None:
        hits = []
        for delta in range(-SHIFT, SHIFT + 1):
            s = start + delta
            if end is not None:
                e = end + delta
                if _exact(text, s, e, surface):
                    hits.append((abs(delta), delta, s, e))
            elif _exact(text, s, s + len(surface), surface):
                hits.append((abs(delta), delta, s, s + len(surface)))
        found, ambiguous = _nearest(hits)
        if ambiguous:
            return None
        if found is not None:
            return found
        compact_hits = []
        for delta in range(-SHIFT, SHIFT + 1):
            got = _compact_slice(text, start + delta, surface)
            if got is not None:
                compact_hits.append((abs(delta), delta, got[0], got[1]))
        found, ambiguous = _nearest(compact_hits)
        if ambiguous:
            return None
        if found is not None:
            return found
    found = _unique_find(text, surface)
    if found is None:
        found = _unique_compact(text, surface)
    if found is None:
        return None
    return _trim(text, found[0], found[1], surface)


def _cleaned_span(
    raw: str,
    placed: Tuple[int, int],
    cleaned: str,
    index,
    stats: Counter,
) -> Optional[Dict[str, Any]]:
    mapped = place_span(raw, placed[0], placed[1], cleaned, index)
    if mapped is None:
        stats["span_unaligned"] += 1
        return None
    start, end, surface = mapped
    return {"text": surface, "start": start, "end": end}


def convert_row(row: Dict[str, Any], stats: Counter) -> Optional[Dict[str, Any]]:
    """One sentence, or None when no entity and no event can be placed."""
    tokens = row.get("tokens")
    if not isinstance(tokens, list) or not tokens:
        stats["row_empty"] += 1
        return None
    raw = " ".join(str(tok) for tok in tokens)
    prepared = clean_with_index(raw)
    if prepared is None:
        stats["row_unaligned"] += 1
        return None
    cleaned, index = prepared

    placed: Dict[str, Dict[str, Any]] = {}
    entities: Dict[str, List[Dict[str, Any]]] = {}
    seen_ent = set()
    for mid, item in (row.get("entities") or {}).items():
        if not isinstance(item, dict):
            stats["span_dropped"] += 1
            continue
        label = item.get("type")
        raw_span = place_mention(raw, item.get("start"), item.get("end"), item.get("text"))
        if not isinstance(label, str) or not label.strip() or raw_span is None:
            stats["span_dropped"] += 1
            continue
        span = _cleaned_span(raw, raw_span, cleaned, index, stats)
        if span is None:
            stats["span_dropped"] += 1
            continue
        placed[mid] = span
        key = (label.strip(), span["start"], span["end"])
        if key in seen_ent:
            stats["entity_duplicate"] += 1
            continue
        seen_ent.add(key)
        entities.setdefault(label.strip(), []).append(span)
        stats["entity_kept"] += 1

    args_by_trigger: Dict[str, List[Dict[str, Any]]] = {}
    for arg in row.get("arguments") or []:
        if not isinstance(arg, dict):
            stats["arg_unlinked"] += 1
            continue
        role = arg.get("role")
        trigger_id = arg.get("trigger")
        entity_id = arg.get("argument")
        if not isinstance(role, str) or not role.strip():
            stats["arg_unlinked"] += 1
            continue
        args_by_trigger.setdefault(trigger_id, []).append(arg)

    events: List[Dict[str, Any]] = []
    for mid, item in (row.get("triggers") or {}).items():
        if not isinstance(item, dict):
            stats["event_dropped"] += 1
            continue
        etype = item.get("type")
        raw_span = place_mention(raw, item.get("start"), item.get("end"), item.get("text"))
        if not isinstance(etype, str) or not etype.strip() or raw_span is None:
            stats["event_dropped"] += 1
            continue
        span = _cleaned_span(raw, raw_span, cleaned, index, stats)
        if span is None:
            stats["event_dropped"] += 1
            continue
        placed[mid] = span
        arguments: List[Dict[str, Any]] = []
        seen_arg = set()
        for arg in args_by_trigger.get(mid, []):
            role = arg["role"].strip()
            entity = placed.get(arg.get("argument"))
            if entity is None or arg.get("argument") not in (row.get("entities") or {}):
                stats["arg_unlinked"] += 1
                continue
            key = (role, entity["start"], entity["end"])
            if key in seen_arg:
                stats["arg_duplicate"] += 1
                continue
            seen_arg.add(key)
            arguments.append({"role": role, "entity": entity})
            stats["arg_kept"] += 1
        events.append({
            "event_type": etype.strip(),
            "triggers": [span],
            "arguments": arguments,
        })
        stats["event_kept"] += 1

    if not entities and not events:
        stats["row_empty"] += 1
        return None
    stats["row_kept"] += 1
    output: Dict[str, Any] = {"events": events}
    if entities:
        output["entities"] = entities
    return {"input": cleaned, "output": output}


def _fetch_zip(dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for url, timeout in ((OFFICIAL, 30), (ARCHIVE, 180)):
        req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
        print(f"Downloading {url}")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                dest.write_bytes(resp.read())
            if dest.stat().st_size > 0:
                return
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            print(f"Download failed: {exc}")
    raise SystemExit(f"could not download MEE.zip: {last_error}")


def _extract(zip_path: Path, dest: Path) -> Path:
    marker = dest / "english" / "train.jsonl"
    if marker.is_file():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest.parent)
    if marker.is_file():
        return dest
    nested = dest.parent / "MEE" / "english" / "train.jsonl"
    if nested.is_file():
        return dest.parent / "MEE"
    raise SystemExit(f"MEE.zip did not contain english/train.jsonl under {dest}")


def _source_root(cache: Path, source: Optional[Path]) -> Path:
    if source is not None:
        if (source / "english" / "train.jsonl").is_file():
            return source
        if (source / "MEE" / "english" / "train.jsonl").is_file():
            return source / "MEE"
        raise SystemExit(f"no MEE language files under {source}")
    zip_path = cache / "MEE.zip"
    _fetch_zip(zip_path)
    return _extract(zip_path, cache / "MEE")


def _read_split(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def convert_language(root: Path, lang: str, out_base: Path) -> Counter:
    from gliner2.processing.word_splitter import resolve_word_splitter

    stats: Counter = Counter()
    converted: Dict[str, List[Dict[str, Any]]] = {}
    splitter = resolve_word_splitter("segmented:*")
    for src_split, split in SOURCE_SPLITS.items():
        path = root / lang / f"{src_split}.jsonl"
        rows = _read_split(path)
        stats[f"source_{split}"] = len(rows)
        placed = [rec for row in rows if (rec := convert_row(row, stats))]
        converted[split] = repair_records(placed, splitter, japanese=(lang == "japanese"))
        stats[f"repaired_{split}"] = len(converted[split])
        for rec in converted[split]:
            assert_slices(rec)
    kept, dropped = assign_held_out(converted)
    stem = out_base.parent / f"mee_{lang}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        out_path = Path(f"{stem}.{split}.jsonl")
        n_ent = n_ev = n_arg = 0
        with out_path.open("w", encoding="utf-8") as fh:
            for rec in kept[split]:
                fh.write(dumps_record(rec) + "\n")
                n_ent += sum(len(v) for v in (rec["output"].get("entities") or {}).values())
                n_ev += len(rec["output"].get("events") or [])
                n_arg += sum(len(ev["arguments"]) for ev in rec["output"].get("events") or [])
        print(
            f"  {lang} {split}: {len(kept[split])} records, "
            f"entities {n_ent}, events {n_ev}, arguments {n_arg} -> {out_path}"
        )
    if dropped:
        print(f"  {lang} leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    print(
        f"  {lang} source {{source_train}}/{{source_val}}/{{source_test}}; "
        f"kept {{row_kept}} empty {{row_empty}} unaligned {{row_unaligned}}; "
        f"entities {{entity_kept}} spans dropped {{span_dropped}} unaligned {{span_unaligned}}; "
        f"events {{event_kept}} dropped {{event_dropped}}; "
        f"args {{arg_kept}} unlinked {{arg_unlinked}} duplicate {{arg_duplicate}}; "
        f"entity duplicate {{entity_duplicate}}".format_map(stats)
    )
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path,
                        help="Output base path. Writes data/mee_<language>.{train,val,test}.jsonl beside it.")
    parser.add_argument("--cache", type=Path, default=Path("raw_data/mee"),
                        help="Where MEE.zip and the extracted files are cached.")
    parser.add_argument("--source", type=Path,
                        help="Already extracted MEE directory, if the zip is local.")
    parser.add_argument("--lang", action="append", choices=LANGS,
                        help="Convert only these languages. Repeat the flag. Default: all.")
    args = parser.parse_args()
    root = _source_root(args.cache, args.source)
    for lang in args.lang or LANGS:
        convert_language(root, lang, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
