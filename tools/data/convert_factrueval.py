"""Convert FactRuEval-2016 to GLiNER2 JSONL.

``devset`` is the training collection and is written as train. ``testset`` is
test. There is no official val, and none is invented. ``testset/list.txt`` is
a filename index, not a document, and is skipped because it has no spans.

A mention is the outer slice of its spans when every character in that slice
that no span covers is not a letter or digit (whitespace or punctuation,
including a space-only gap, and a span that contains the others). A letter or
digit in the gap drops the mention. Entity gold is ``{text, start, end}``.
Coreference uses those same placed mentions, including singletons. Repeated
spans count once; spans assigned to multiple clusters cannot train a link.

Occupation uses the Position or Job span as the trigger and Who/Where as
arguments. The argument mention is the cluster mention closest to the trigger.
Ownership is Owner to Property. isPartOf is Part to Whole; two Company lines
are that same pair in file order (part, then whole). Deal and Meeting emit one
relation per Participant pair, the first listed participant with each later
one, using the earliest placeable mention of each cluster. Relation head and
tail are strings. Type, Сложность, Модальность, and Фаза are not spans.

The repository LICENSE is MIT and covers the software. The news text has no
license in that file. The converted splits are mirrored privately at
``whr778/factrueval`` and restored by ``tools/data/restore_from_hf.py``.

Usage::

    uv run python tools/data/convert_factrueval.py --out data/factrueval.jsonl
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _span_clean import assert_slices, assign_held_out, clean_with_index, place_span  # noqa: E402
from _split import dumps_record, normalize_group_key  # noqa: E402
from add_coref_clusters import unique_clusters  # noqa: E402

TARBALL = (
    "https://codeload.github.com/dialogue-evaluation/factRuEval-2016/tar.gz/refs/heads/master"
)
META_ROLES = {"Type", "Сложность", "Модальность", "Фаза"}
Ref = Tuple[str, str]
Span = Dict[str, int]


def _fetch(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
    print(f"Downloading {url}")
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def _find_root(cache: Path) -> Optional[Path]:
    if (cache / "devset").is_dir() and (cache / "testset").is_dir():
        return cache
    for hit in cache.glob("*/devset"):
        root = hit.parent
        if (root / "testset").is_dir():
            return root
    return None


def ensure_root(cache: Path) -> Path:
    """The repo root, downloading the GitHub tarball when the cache is empty."""
    found = _find_root(cache)
    if found is not None:
        return found
    tarball = cache / "factRuEval-2016-master.tar.gz"
    _fetch(TARBALL, tarball)
    with tarfile.open(tarball, "r:gz") as tar:
        tar.extractall(cache, filter="data")
    found = _find_root(cache)
    if found is None:
        raise SystemExit(f"{TARBALL} did not contain devset and testset")
    return found


def outer_char_span(text: str, ranges: Sequence[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """Outer ``[start, end)`` when every uncovered character is not a letter or digit.

    Returns None when a letter or digit sits in a gap, or the ranges are not
    inside ``text``. A space-only gap and a span that contains the others both
    pass.
    """
    if not ranges:
        return None
    start = min(item[0] for item in ranges)
    end = max(item[1] for item in ranges)
    if not (0 <= start < end <= len(text)):
        return None
    covered = bytearray(end - start)
    for left, right in ranges:
        if not (start <= left <= right <= end):
            return None
        for i in range(left, right):
            covered[i - start] = 1
    for i, flag in enumerate(covered):
        if not flag and text[start + i].isalnum():
            return None
    return start, end


def _body(line: str) -> str:
    return line.split("#", 1)[0].strip()


def parse_spans(text: str) -> Dict[str, Tuple[int, int]]:
    spans = {}
    for line in text.splitlines():
        main = _body(line)
        if not main:
            continue
        bits = main.split()
        if len(bits) < 4:
            continue
        spans[bits[0]] = (int(bits[2]), int(bits[2]) + int(bits[3]))
    return spans


def parse_objects(text: str) -> List[Tuple[str, str, List[str]]]:
    objects = []
    for line in text.splitlines():
        main = _body(line)
        if not main:
            continue
        bits = main.split()
        if len(bits) < 3:
            continue
        objects.append((bits[0], bits[1], bits[2:]))
    return objects


def parse_coref(text: str) -> Dict[str, List[str]]:
    """Cluster id to mention ids (or span ids) from the first line of each block."""
    clusters: Dict[str, List[str]] = {}
    for block in text.split("\n\n"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        bits = lines[0].split()
        clusters[bits[0]] = bits[1:]
    return clusters


def _role_refs(line: str, stats: Counter) -> Optional[Tuple[str, List[Ref]]]:
    parts = line.split()
    if not parts:
        return None
    role = parts[0]
    if role in META_ROLES or len(parts) < 2:
        stats["fact_meta"] += 1
        return None
    token = parts[1]
    if token.startswith("span"):
        refs: List[Ref] = []
        rest = line.split(None, 1)[1]
        for alt in rest.split("|"):
            tok = alt.split()
            if tok and tok[0].startswith("span"):
                refs.append(("span", tok[0][4:]))
        if not refs:
            stats["fact_meta"] += 1
            return None
        return role, refs
    if token.startswith("obj"):
        extra = [tok for tok in parts[2:] if tok.startswith("obj") or tok.startswith("span")]
        if extra:
            stats["alias_extra_id"] += 1
        return role, [("obj", token[3:])]
    stats["fact_meta"] += 1
    return None


def parse_facts(text: str, stats: Counter) -> List[Tuple[str, List[Tuple[str, List[Ref]]]]]:
    facts = []
    for block in text.split("\n\n"):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        head = lines[0].split()
        if len(head) < 2:
            stats["fact_bad"] += 1
            continue
        roles = []
        for line in lines[1:]:
            parsed = _role_refs(line, stats)
            if parsed is not None:
                roles.append(parsed)
        facts.append((head[1], roles))
        stats[f"fact_{head[1]}"] += 1
    return facts


def _gap(left: Span, right: Span) -> int:
    if left["end"] <= right["start"]:
        return right["start"] - left["end"]
    if right["end"] <= left["start"]:
        return left["start"] - right["end"]
    return 0


def convert_document(
    text: str,
    spans_text: str,
    objects_text: str,
    coref_text: str,
    facts_text: str,
    stats: Counter,
) -> Optional[dict]:
    """One document, or None when no mention, relation, or triggered event remains."""
    prepared = clean_with_index(text)
    if prepared is None:
        stats["doc_unaligned"] += 1
        return None
    cleaned, index = prepared
    raw_spans = parse_spans(spans_text)
    span_placed: Dict[str, Span] = {}
    for sid, (start, end) in raw_spans.items():
        placed = place_span(text, start, end, cleaned, index)
        if placed is None:
            stats["span_unplaced"] += 1
            continue
        ns, ne, surface = placed
        span_placed[sid] = {"text": surface, "start": ns, "end": ne}

    object_placed: Dict[str, Span] = {}
    entities: Dict[str, List[dict]] = {}
    seen = set()
    for oid, typ, sids in parse_objects(objects_text):
        ranges = []
        missing = False
        for sid in sids:
            if sid not in raw_spans:
                missing = True
                break
            ranges.append(raw_spans[sid])
        if missing or not ranges:
            stats["mention_missing_span"] += 1
            continue
        outer = outer_char_span(text, ranges)
        if outer is None:
            stats["mention_gap_dropped"] += 1
            continue
        placed = place_span(text, outer[0], outer[1], cleaned, index)
        if placed is None:
            stats["mention_unplaced"] += 1
            continue
        ns, ne, surface = placed
        span = {"text": surface, "start": ns, "end": ne}
        object_placed[oid] = span
        stats["mention_kept"] += 1
        key = (typ, ns, ne)
        if key in seen:
            stats["entity_duplicate"] += 1
            continue
        seen.add(key)
        entities.setdefault(typ, []).append(span)

    clusters = parse_coref(coref_text)

    def candidates(ref: Ref) -> List[Span]:
        kind, ident = ref
        if kind == "span":
            span = span_placed.get(ident)
            return [span] if span else []
        found = []
        members = clusters.get(ident)
        if members is None:
            span = object_placed.get(ident)
            stats["cluster_miss"] += 1
            return [span] if span else []
        for member in members:
            if member in object_placed:
                found.append(object_placed[member])
            elif member in span_placed:
                found.append(span_placed[member])
                stats["coref_direct_span"] += 1
        return found

    def choose(ref: Ref, mode: str, trigger: Optional[Span]) -> Optional[Span]:
        found = candidates(ref)
        if not found:
            return None
        if mode == "closest" and trigger is not None:
            return min(found, key=lambda span: (_gap(span, trigger), span["start"], span["end"]))
        return min(found, key=lambda span: (span["start"], span["end"]))

    relations: List[dict] = []
    events: List[dict] = []
    seen_rel = set()

    def add_rel(rtype: str, head: Optional[Span], tail: Optional[Span]) -> None:
        if head is None or tail is None or not head["text"] or not tail["text"]:
            stats["rel_unlinked"] += 1
            return
        key = (rtype, head["text"], tail["text"])
        if key in seen_rel:
            stats["rel_duplicate"] += 1
            return
        seen_rel.add(key)
        relations.append({rtype: {"head": head["text"], "tail": tail["text"]}})
        stats["rel_kept"] += 1

    for ftype, roles in parse_facts(facts_text, stats):
        if ftype == "Occupation":
            triggers = [
                ref for role, refs in roles if role in ("Position", "Job") for ref in refs
            ]
            trigger = None
            for ref in triggers:
                trigger = choose(ref, "earliest", None)
                if trigger is not None:
                    break
            if trigger is None:
                stats["event_no_trigger"] += 1
                continue
            arguments = []
            seen_arg = set()
            for role in ("Who", "Where"):
                for ref in (ref for name, refs in roles if name == role for ref in refs):
                    span = choose(ref, "closest", trigger)
                    if span is None:
                        stats["arg_unlinked"] += 1
                        continue
                    key = (role, span["start"], span["end"])
                    if key in seen_arg:
                        continue
                    seen_arg.add(key)
                    arguments.append({"role": role, "entity": span})
                    stats["arg_kept"] += 1
            events.append({"event_type": ftype, "triggers": [trigger], "arguments": arguments})
            stats["event_kept"] += 1
            continue
        if ftype == "Ownership":
            owners = [ref for role, refs in roles if role == "Owner" for ref in refs]
            props = [ref for role, refs in roles if role == "Property" for ref in refs]
            for owner in owners:
                for prop in props:
                    add_rel(ftype, choose(owner, "earliest", None), choose(prop, "earliest", None))
            continue
        if ftype == "isPartOf":
            parts = [ref for role, refs in roles if role == "Part" for ref in refs]
            wholes = [ref for role, refs in roles if role == "Whole" for ref in refs]
            if not parts or not wholes:
                companies = [ref for role, refs in roles if role == "Company" for ref in refs]
                if len(companies) >= 2:
                    parts, wholes = [companies[0]], [companies[1]]
                    stats["ispartof_company"] += 1
            if parts and wholes:
                add_rel(ftype, choose(parts[0], "earliest", None), choose(wholes[0], "earliest", None))
            else:
                stats["rel_unlinked"] += 1
            continue
        if ftype in ("Deal", "Meeting"):
            people = [ref for role, refs in roles if role == "Participant" for ref in refs]
            placed = [choose(ref, "earliest", None) for ref in people]
            anchor = next((span for span in placed if span is not None), None)
            if anchor is None:
                stats["rel_unlinked"] += 1
                continue
            started = False
            for span in placed:
                if not started:
                    if span is anchor:
                        started = True
                    continue
                if span is None:
                    stats["rel_unlinked"] += 1
                    continue
                add_rel(ftype, anchor, span)
            continue
        stats["fact_unknown"] += 1

    if not entities and not relations and not events:
        stats["doc_empty"] += 1
        return None
    stats["doc_kept"] += 1
    output: dict = {}
    if entities:
        output["entities"] = entities
    if relations:
        output["relations"] = relations
    if events:
        output["events"] = events
    record = {"input": cleaned, "output": output}
    if clusters:
        groups = [candidates(("obj", key)) for key in clusters]
        stats["coref_unplaced"] += sum(map(len, clusters.values())) - sum(map(len, groups))
        record["coref_clusters"] = unique_clusters(groups, stats)
    return record


def _write(out: Path, kept: dict, splits: Tuple[str, ...]) -> None:
    stem = out.with_suffix("") if out.suffix == ".jsonl" else out
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys: Dict[str, set] = {}
    for split in splits:
        rows = kept.get(split) or []
        path = Path(f"{stem}.{split}.jsonl")
        n_ent = n_rel = n_ev = n_arg = 0
        with path.open("w", encoding="utf-8") as fh:
            for rec in rows:
                fh.write(dumps_record(rec) + "\n")
                n_ent += sum(len(v) for v in (rec["output"].get("entities") or {}).values())
                n_rel += len(rec["output"].get("relations") or [])
                events = rec["output"].get("events") or []
                n_ev += len(events)
                n_arg += sum(len(ev["arguments"]) for ev in events)
        keys[split] = {normalize_group_key(rec["input"]) for rec in rows}
        if len(keys[split]) != len(rows):
            raise SystemExit(f"{split} has duplicate texts after the held-out pass")
        print(
            f"  {split}: {len(rows)} records, entity mentions {n_ent}, "
            f"relations {n_rel}, events {n_ev}, event arguments {n_arg} -> {path}"
        )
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
    parser.add_argument("--cache", type=Path, default=Path("raw_data/russian/factRuEval-2016"))
    args = parser.parse_args()
    root = ensure_root(args.cache)
    print(f"FactRuEval root: {root}")
    stats: Counter = Counter()
    converted: Dict[str, List[dict]] = {}
    for src, dest in (("devset", "train"), ("testset", "test")):
        folder = root / src
        rows = []
        docs = 0
        for txt in sorted(folder.glob("*.txt")):
            spans_path = folder / f"{txt.stem}.spans"
            objects_path = folder / f"{txt.stem}.objects"
            if not spans_path.is_file() or not objects_path.is_file():
                stats["skipped_no_spans"] += 1
                print(f"skip {src}/{txt.name}: no spans")
                continue
            docs += 1
            coref_path = folder / f"{txt.stem}.coref"
            facts_path = folder / f"{txt.stem}.facts"
            rec = convert_document(
                txt.read_text(encoding="utf-8"),
                spans_path.read_text(encoding="utf-8"),
                objects_path.read_text(encoding="utf-8"),
                coref_path.read_text(encoding="utf-8") if coref_path.is_file() else "",
                facts_path.read_text(encoding="utf-8") if facts_path.is_file() else "",
                stats,
            )
            if rec:
                assert_slices(rec)
                rows.append(rec)
        stats[f"source_{dest}"] = docs
        converted[dest] = rows
    kept, dropped = assign_held_out(converted)
    _write(args.out, kept, ("train", "test"))
    print(
        "source train {source_train} test {source_test}; skipped without spans {skipped_no_spans}; "
        "docs kept {doc_kept} empty {doc_empty} unaligned {doc_unaligned}; "
        "mentions kept {mention_kept} gap-dropped {mention_gap_dropped} "
        "missing span {mention_missing_span} unplaced {mention_unplaced} "
        "duplicate entities {entity_duplicate}; "
        "relations {rel_kept} unlinked {rel_unlinked} duplicate {rel_duplicate}; "
        "events {event_kept} no trigger {event_no_trigger}; "
        "arguments {arg_kept} unlinked {arg_unlinked}; "
        "coreference mentions unplaced {coref_unplaced} duplicate {coref_duplicate} "
        "ambiguous {coref_ambiguous}; "
        "isPartOf via Company {ispartof_company}; alias extra ids {alias_extra_id}; "
        "cluster miss {cluster_miss}; unknown facts {fact_unknown}; "
        "facts Occupation {fact_Occupation} Ownership {fact_Ownership} "
        "Deal {fact_Deal} Meeting {fact_Meeting} isPartOf {fact_isPartOf}".format_map(stats)
    )
    if dropped:
        print("split leakage dropped: " + ", ".join(f"{k}={v}" for k, v in sorted(dropped.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
