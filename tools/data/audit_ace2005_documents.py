"""Audit reconstructed ACE 2005 splits locally, without training or scoring a model.

    uv run python tools/data/audit_ace2005_documents.py --out ace-audit.json

Optional --apf-root points to the licensed English/Arabic/Chinese directories.
Optional --tokenizer points to a local checkpoint directory, never a Hub ID.
"""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import combinations
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gliner2.inference.chunking import split_text_into_chunks
from gliner2.processing.word_splitter import resolve_word_splitter
from gliner2.training.chunking import chunk_text_by_subwords
from gliner2.training.split_hygiene import document_key
from tools.data._ace_offsets import check_record
from tools.data._ace_quarantine import LANGUAGES, can_quarantine
from tools.data._split import dumps_record
from tools.data.convert_ace2005 import iter_apf_files, parse_apf
from tools.train import train

DEFAULT_CONFIG = ROOT / "tools/train/config/ace2005/ace2005-eb25a-doc-coref-enable.yaml"
SPLITS = ("train", "val", "test")
SENTENCE_END = re.compile(r"[。！？؟]|[.!?](?:\s|$)")


def source_documents(folder, errors, warnings, quarantined=None):
    """Reconvert locally without writing splits; compare the complete normalized records."""
    docs = {}
    for path in iter_apf_files(folder):
        issues = [] if quarantined is not None else None
        try:
            row = parse_apf(path, offsets=True, merge_event_mentions=True, offset_issues=issues)
        except ValueError as exc:
            errors.append(f"{folder.name}: {exc}")
            continue
        if row is None:
            if quarantined is None:
                warnings.append(f"{path.name}: converter produced no document")
            elif can_quarantine(issues):
                quarantined[folder.name] += 1
            else:
                errors.append(f"{folder.name}: converter produced no document")
            continue
        apf = ET.parse(path)
        owners = {event.get("ID"): len(event.findall("event_mention"))
                  for event in apf.iter("event") if event.find("event_mention") is not None}
        if owners != {e["event_id"]: len(e["triggers"]) for e in row["output"].get("events", [])}:
            warnings.append(f"{path.name}: event owners or trigger counts changed during conversion")
        for tag, field in (("entity_mention", "_entity_mentions"), ("relation_mention", "_relation_mentions")):
            raw = sum(1 for _ in apf.iter(tag))
            if raw != len(row[field]):
                warnings.append(f"{path.name}: {tag} count {raw} -> {len(row[field])}")
        key = document_key(row["input"])
        expected = json.loads(dumps_record(row))
        if docs.setdefault(key, expected) != expected:
            errors.append(f"{folder.name}: conflicting APF annotations for the same document")
    if not docs:
        errors.append(f"{folder.name}: no usable APF documents under adj/")
    return docs


def span(mention):
    return mention["start"], mention["end"]


def targets(row):
    """Each tuple must fit together in a window. Count each annotated occurrence once."""
    for entity in row["_entity_mentions"]:
        yield "entities", (span(entity),)
    for relation in row["_relation_mentions"]:
        yield "relations", (span(relation["head"]), span(relation["tail"]))
    for cluster in row.get("coref_clusters", []):
        yield from (("coref_pairs", pair) for pair in combinations(map(span, cluster), 2))
    for event in row["output"].get("events", []):
        triggers = [span(t) for t in event["triggers"]]
        for trigger in triggers:
            yield "triggers", (trigger,)
        yield from (("trigger_pairs", pair) for pair in combinations(triggers, 2))
        for arg in event["arguments"]:
            for trigger in triggers:
                yield "argument_links", (trigger, span(arg["entity"]))


def coverage(row, counts, cfg, splitter, tokenizer):
    """Measure geometric coverage, not model accuracy or collator recall."""
    text = row["input"]
    words = list(splitter(text, lower=True))
    starts, ends = {w[1] for w in words}, {w[2] for w in words}
    training, ev = cfg["training"], cfg["eval"]
    size = training["max_len"]
    inference = split_text_into_chunks(
        text, ev.get("chunk_size", size), ev.get("chunk_overlap", 0), word_splitter=splitter,
    )
    windows = {"inference": [(c.start_char, c.end_char) for c in inference]}
    if tokenizer is not None:
        chunks = chunk_text_by_subwords(text, tokenizer, size, training["window_stride"])
        windows["training"] = [(start, end) for start, end, _ in chunks]
    for mode, ranges in windows.items():
        counts[f"{mode}_windows"] += len(ranges)
    events = row["output"].get("events", [])
    counts["events"] += len(events)
    counts["multi_trigger_events"] += sum(len(e["triggers"]) > 1 for e in events)
    counts["arguments"] += sum(len(e["arguments"]) for e in events)
    counts["clusters"] += len(row.get("coref_clusters", []))
    for kind, spans in targets(row):
        counts[kind] += 1
        counts[f"unaligned_{kind}"] += any(s not in starts or e not in ends for s, e in spans)
        left, right = min(s for s, _ in spans), max(e for _, e in spans)
        if len(spans) == 2:
            a, b = sorted(spans)
            counts[f"estimated_cross_sentence_{kind}"] += bool(SENTENCE_END.search(text, a[1], b[0]))
        for mode, ranges in windows.items():
            counts[f"{mode}_uncovered_{kind}"] += not any(s <= left and right <= e for s, e in ranges)


def read_split(path, seen, source, errors):
    """Check document uniqueness across all languages, including within each split."""
    if not path.is_file():
        errors.append(f"{path.name}: missing file")
        return
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            location = f"{path.name}:{number}"
            try:
                row = json.loads(line)
                key = document_key(row["input"])
                if key in seen:
                    errors.append(f"{location}: duplicate of {seen[key]}")
                else:
                    seen[key] = location
                check_record(row)
            except ValueError as exc:
                errors.append(f"{location}: {exc}")
                continue
            except (KeyError, TypeError, AttributeError, IndexError):
                errors.append(f"{location}: malformed document fields")
                continue
            if source is not None and source.pop(key, None) != row:
                errors.append(f"{location}: missing or different in APF reconstruction")
            yield row


def audit(data_dir, config=DEFAULT_CONFIG, apf_root=None, tokenizer=None, *, quarantine_invalid=False):
    if quarantine_invalid and not apf_root:
        raise ValueError("--quarantine-invalid requires --apf-root")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    if not cfg["data"].get("ace_document") or cfg["data"].get("office_ace"):
        raise ValueError("Use an ACE document config, not a mention-level recipe")
    fns = train._category_fns(train.load_labels_cfg(cfg, config))
    splitter = resolve_word_splitter(cfg["model"]["word_splitter"])
    seen, files, errors, warnings = {}, {}, [], []
    menus = {split: set() for split in SPLITS}
    totals = Counter()
    quarantined = Counter() if quarantine_invalid else None
    for code, language in LANGUAGES.items():
        source = source_documents(apf_root / language, errors, warnings, quarantined) if apf_root else None
        for split in SPLITS:
            path = data_dir / f"ace2005_doc_{code}.{split}.jsonl"
            counts = Counter(documents=0)
            for row in read_split(path, seen, source, errors):
                counts["documents"] += 1
                mapped = train.transform_record(row, fns)
                coverage(mapped, counts, cfg, splitter, tokenizer)
                schema = train.derive_schema([mapped])
                for dim in ("entities", "relations", "events"):
                    menus[split].update(f"{dim}:{name}" for name in schema.get(dim, []))
                for event, roles in schema.get("events", {}).items():
                    menus[split].update(f"roles:{event}:{role}" for role in roles)
            if not counts["documents"] and path.is_file():
                errors.append(f"{path.name}: no valid documents")
            for metric, count in counts.items():
                if count and ("_uncovered_" in metric or metric.startswith("unaligned_")):
                    warnings.append(f"{path.name}: {metric}={count}")
            files[path.name] = dict(counts)
            totals.update(counts)
        if source:
            errors.append(f"{language}: {len(source)} APF documents absent from the splits")
    for field in ("entities", "relations", "triggers", "arguments", "trigger_pairs", "coref_pairs"):
        if totals["documents"] and not totals[field]:
            errors.append(f"no {field} across the audited corpus")
    return {
        "status": "FAIL" if errors else "REVIEW" if warnings else "PASS",
        "config": config.name,
        "apf_comparison": "requested" if apf_root else "not checked",
        "quarantined_documents": quarantined,
        "training_windows": "requested" if tokenizer is not None else "not checked",
        "unique_documents": len(seen), "files": files, "totals": dict(totals),
        "validation_labels_not_in_train": sorted(menus["val"] - menus["train"]),
        "test_labels_outside_dataset_menu": sorted(menus["test"] - menus["train"] - menus["val"]),
        "errors": errors, "warnings": warnings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--apf-root", type=Path)
    parser.add_argument("--quarantine-invalid", action="store_true",
                        help="Recheck APF sources and exclude only annotation-invalid documents.")
    parser.add_argument("--tokenizer", type=Path, help="Local fast tokenizer or checkpoint directory")
    parser.add_argument("--out", type=Path, help="New JSON report file; default: print JSON")
    args = parser.parse_args()
    if args.quarantine_invalid and not args.apf_root:
        parser.error("--quarantine-invalid requires --apf-root")
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer.resolve()), local_files_only=True)
        if not tokenizer.is_fast:
            parser.error("Training-window coverage requires a fast tokenizer")
    report = audit(args.data_dir, args.config, args.apf_root, tokenizer,
                   quarantine_invalid=args.quarantine_invalid)
    result = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(result + "\n")
        print(f"{report['status']}: {report['unique_documents']} unique documents, "
              f"{len(report['errors'])} errors, {len(report['warnings'])} warnings. Report: {args.out}")
    else:
        print(result)
    return {"PASS": 0, "FAIL": 1, "REVIEW": 2}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
