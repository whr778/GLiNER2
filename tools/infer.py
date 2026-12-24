"""Command-line inference for GLiNER2, with optional document-level global decoding.

Runs extraction over one or more texts through the long-document path, so long
inputs are windowed automatically. Pass --global-decode to reconnect events
across windows (OneIE-style, see tools/events_working_papers/PAPER_0_FOUNDATION.md sec 9).

Examples:
  uv run python tools/infer.py --model fastino/gliner2-base-v1 \
      --input document.txt --entities person,organization,location

  uv run python tools/infer.py --model out/fastino/gliner2-base-v1-wikievents/best \
      --input data/wikievents.test.jsonl \
      --events '{"Attack": ["Attacker", "Target", "Place"]}' \
      --global-decode --chunk-size 384 --chunk-overlap 128 --include-spans

  uv run python tools/infer.py --model whr778/gliner2-eb18-balanced \
      --input document.txt --model-schema --tasks events --entities Person,Location

  uv run python tools/infer.py --model whr778/gliner2-eb18-balanced \
      --input data/casie.test.jsonl --gold-schema --output preds.jsonl

  uv run python tools/infer.py --model ./out/cmnee-lora-eb23a/best \
      --input data/cmnee.test.jsonl --gold-schema --output cmnee_test.preds.jsonl

  uv run python tools/infer.py --model whr778/gliner2-eb24a \
      --input document.txt --model-schema --word-splitter 'segmented:*'

A directory (or Hub repo) with adapter_config.json and no model.safetensors is a LoRA
adapter. AutoExtractor loads the base named in that file, then the adapter. The
extractor config.json beside the adapter supplies label_map and inference_defaults.

An office ACE ``.jsonl`` or ``.json`` file keeps spans on ``event_facts`` and a
string summary in ``output.events``. A record that still has those side lists is
adapted with ``adapt_ace2005_office`` before the schema is built and before gold
is written. Document ACE checkpoints instead require merged gold and request
in-engine MentionLink when enabled.

Like the viewer: --model-schema starts from the schema the checkpoint ships (config.json
default_schema), every decode setting not passed falls back to the checkpoint's
inference_defaults, and the checkpoint's label_map is applied to the schema. See
tools/train/INFER.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


_OMIT = object()


def prediction_row(rec: Dict[str, Any], pred: Dict[str, Any], gold_mapped: Any = _OMIT) -> Dict[str, Any]:
    """One ``--output`` line. The viewer lists a file only when ``input``, ``output`` and ``gold`` are present."""
    row = {"input": rec["input"], "output": pred, "gold": rec.get("output")}
    if rec.get("coref_clusters") is not None:
        row["gold_coref"] = rec["coref_clusters"]
    if gold_mapped is not _OMIT:
        row["gold_mapped"] = gold_mapped
    return row


def _office():
    """The office ACE adapter. Imported lazily so a plain text run does not load it."""
    import sys
    data_dir = str(Path(__file__).resolve().parent / "data")
    if data_dir not in sys.path:
        sys.path.insert(0, data_dir)
    from adapt_ace2005_office import adapt_record, is_office_record, load_records
    return adapt_record, is_office_record, load_records


def _read_records(inp: str, *, ace_document: bool = False) -> List[Dict[str, Any]]:
    """A literal string, a ``.txt`` file (one document), or a ``.jsonl`` / ``.json`` file.

    JSONL is one record per line. JSON is one object or a list, the same way
    ``adapt_ace2005_office`` reads it. A record that still has the office side
    lists is adapted before it is returned. A GLiNER2 record is returned as written.
    """
    path = Path(inp)
    if path.is_file() and path.suffix in {".jsonl", ".json"}:
        adapt_record, is_office_record, load_records = _office()
        records: List[Dict[str, Any]] = []
        adapted = 0
        for record in load_records(path):
            if ace_document and (record.get("output") or is_office_record(record)):
                from gliner2.training.ace_document import require_ace_document
                require_ace_document(record, f"{path}:{len(records) + 1}")
            elif is_office_record(record):
                record = adapt_record(record)
                adapted += 1
            records.append(record)
        if adapted:
            print(f"[office_ace] {path}: records={len(records)} adapted={adapted}")
        return records
    if path.is_file():
        return [{"input": path.read_text(encoding="utf-8")}]
    return [{"input": inp}]


def _read_texts(inp: str) -> List[str]:
    """The document texts of ``_read_records``."""
    return [r["input"] for r in _read_records(inp)]


def _gold_schema(record: Dict[str, Any]) -> Dict[str, Any]:
    """The schema eval offers this record: only its OWN gold labels (`eval_metrics._schema_from_gold`)."""
    from gliner2.training.eval_metrics import _schema_from_gold
    return _schema_from_gold(record.get("output") or {})


def _labels_file(path: str):
    """(category label fns, the file's labels block) from a unified labels YAML, as train.py builds them."""
    import sys
    import yaml
    sys.path.insert(0, str(Path(__file__).resolve().parent / "train"))
    import train as T
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    block = dict(data.get("labels", data))
    if data.get("style"):
        block["style"] = data["style"]
    return T._category_fns(block), block, T.transform_record


def _map_mismatch(block: Dict[str, Any], label_map: Dict[str, Any]) -> Dict[str, int]:
    """Per category, how many map entries differ between a labels file and a checkpoint's label_map."""
    out = {}
    for cat in set(block) | set(label_map or {}):
        a, b = (block.get(cat) or {}).get("map") or {}, ((label_map or {}).get(cat) or {}).get("map") or {}
        diff = sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))
        if diff:
            out[cat] = diff
    return out


def _model_schema(config, tasks: str = None) -> Dict[str, Any]:
    """The checkpoint's shipped schema, minus the ``open_vocab`` marker, optionally narrowed
    to ``tasks`` (comma-separated: entities, relations, events, classifications, structures)."""
    shipped = dict(getattr(config, "default_schema", None) or {})
    if not shipped:
        raise SystemExit("--model-schema: this checkpoint ships no default_schema.")
    open_vocab = shipped.pop("open_vocab", None) or []
    if tasks:
        keep = {t.strip() for t in tasks.split(",") if t.strip()}
        if "entities" in keep and "entities" in open_vocab and "entities" not in shipped:
            shipped["entities"] = ["*"]
        shipped = {k: v for k, v in shipped.items() if k in keep}
    return shipped


def _declare_records(input_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Give every structure an explicit ``mode``/``anchor`` when it has none, matching the viewer."""
    structures = input_schema.get("structures")
    if not isinstance(structures, dict):
        return input_schema
    out = dict(input_schema)
    out["structures"] = {}
    for name, spec in structures.items():
        if isinstance(spec, list):
            first = next((f if isinstance(f, str) else f.get("name") for f in spec if f), None)
            fields = [{"name": f} if isinstance(f, str) else f for f in spec]
            d: Dict[str, Any] = {"fields": fields, "mode": "natural"}
            if first:
                d["anchor"] = first
            out["structures"][name] = d
            continue
        if not isinstance(spec, dict) or spec.get("mode"):
            out["structures"][name] = spec
            continue
        fields = spec.get("fields") or []
        first = next(
            ((f if isinstance(f, str) else f.get("name")) for f in fields
             if (isinstance(f, str) and f) or (isinstance(f, dict) and f.get("name"))),
            None,
        )
        spec = dict(spec, mode="natural")
        if first and not spec.get("anchor"):
            spec["anchor"] = first
        out["structures"][name] = spec
    return out


def _split_model_subfolder(spec: str):
    """Split ``repo@subfolder`` or ``repo:subfolder`` into ``(repo, {'subfolder': sub})``."""
    if not Path(spec).exists():
        for sep in ("@", ":"):
            if sep in spec:
                repo, sub = spec.split(sep, 1)
                if repo and sub and "/" in repo:
                    return repo, {"subfolder": sub}
    return spec, {}


def _build_schema(args: argparse.Namespace, config=None) -> Dict[str, Any]:
    """Assemble a raw schema dict from CLI options; --entities/--events/--relations/--structures add to --model-schema."""
    if args.schema_json:
        data = json.loads(Path(args.schema_json).read_text(encoding="utf-8"))
        # An application menu file (tools/train/config/menus/*.json, MENU_SPEC.md) carries its schema
        # under "schema" beside its name and the corpora it is exhaustive for.
        raw = data["schema"] if "schema" in data and "exhaustive_for" in data else data
        return _declare_records(raw)
    schema: Dict[str, Any] = _model_schema(config, args.tasks) if args.model_schema else {}
    if args.entities:
        schema["entities"] = [e.strip() for e in args.entities.split(",") if e.strip()]
    if getattr(args, "relations", None):
        schema["relations"] = [r.strip() for r in args.relations.split(",") if r.strip()]
    if args.events:
        schema["events"] = json.loads(args.events)
    if getattr(args, "structures", None):
        schema["structures"] = json.loads(args.structures)
    if not schema:
        raise SystemExit("Provide --entities, --relations, --events, --structures, --schema-json, or --model-schema.")
    return _declare_records(schema)


def _decode_settings(args: argparse.Namespace, model) -> Dict[str, Any]:
    """Each setting: the flag if passed, else the checkpoint's inference_defaults, else the
    script's fallback (threshold 0.5, the model's own window, overlap 0, no global decode)."""
    stored = getattr(model.config, "inference_defaults", None) or {}
    pick = lambda name, fallback: (getattr(args, name) if getattr(args, name) is not None
                                   else stored.get(name, fallback))
    per_head = None
    if getattr(args, "per_head_thresholds", None) is not None:
        raw_ph = args.per_head_thresholds
        per_head = json.loads(raw_ph) if isinstance(raw_ph, str) else raw_ph
    elif getattr(args, "threshold", None) is None and not getattr(args, "no_per_head_thresholds", False):
        per_head = stored.get("per_head_thresholds")
    out: Dict[str, Any] = {
        "threshold": pick("threshold", 0.5),
        "chunk_size": resolve_model_window(model, pick("chunk_size", 0)),
        "chunk_overlap": pick("chunk_overlap", 0),
        "global_decode": bool(pick("global_decode", False)),
    }
    if per_head:
        out["per_head_thresholds"] = dict(per_head)
    if getattr(args, "head_spans", False):
        out["head_spans"] = True
    if getattr(args, "include_coref", False) or (
        getattr(model.config, "ace_document", False)
        and getattr(args, "entity_coref", None) is None
        and getattr(model.boundary_settings, "entity_coref_threshold", None) is not None
    ):
        out["include_coref"] = True
    return out


def _parse_args(argv: List[str] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GLiNER2 inference with optional global event decoding.")
    p.add_argument("--model", required=True,
                   help="HF repo id (optionally repo@subfolder or repo:subfolder), a local "
                        "checkpoint path, or a LoRA adapter directory (adapter_config.json and "
                        "no model.safetensors).")
    p.add_argument("--input", required=True,
                   help="Literal text, a .txt file, or a .jsonl with an 'input' field per line.")
    p.add_argument("--entities", help="Comma-separated entity types.")
    p.add_argument("--relations", help="Comma-separated relation types.")
    p.add_argument("--events", help='JSON mapping event type -> [roles], e.g. \'{"Attack":["Target"]}\'.')
    p.add_argument("--structures", help='JSON mapping structure name -> [fields] or {fields, mode, anchor}.')
    p.add_argument("--schema-json", help="Path to a full schema JSON, or an application menu file "
                                         "(tools/train/config/menus/*.json); overrides every other schema option.")
    p.add_argument("--model-schema", action="store_true",
                   help="Start from the schema the checkpoint ships (config.json default_schema).")
    p.add_argument("--tasks", help="With --model-schema: keep only these task types, comma-separated "
                                   "(entities, relations, events, classifications, structures).")
    p.add_argument("--gold-schema", action="store_true",
                   help="Each .jsonl record gets the schema of its OWN gold labels, as eval scores it. "
                        "Excludes every other schema option.")
    p.add_argument("--labels-file",
                   help="A unified labels YAML (e.g. tools/train/config/labels/unified-full.yaml). Adds "
                        "`gold_mapped` -- the gold with labels transformed as training does -- to every "
                        "--output line, and with --gold-schema builds each schema from that mapped gold, "
                        "exactly eval's path.")
    p.add_argument("--output", help="Write predictions here as JSONL, one line per input record: "
                                    "{input, output: prediction, gold: the record's output}. "
                                    "Written as it goes. Default: print a JSON array.")
    p.add_argument("--docs-per-write", type=int, default=64,
                   help="With --output: documents decoded per flush to the file.")
    p.add_argument("--no-label-map", action="store_true",
                   help="Send labels as typed instead of through the checkpoint's label_map.")
    p.add_argument("--global-decode", action=argparse.BooleanOptionalAction, default=None,
                   help="OneIE-style document-level event assembly across windows. "
                        "Default: the checkpoint's inference_defaults, else off.")
    p.add_argument("--chunk-size", type=int, default=None,
                   help="Word window for long docs. Default: the checkpoint's inference_defaults, "
                        "else 0 = the MODEL's own configured window: one window everywhere.")
    p.add_argument("--chunk-overlap", type=int, default=None,
                   help="Word overlap. Default: the checkpoint's inference_defaults, else 0: the "
                        "stride is a TRAINING device and double-counts spans anywhere else.")
    p.add_argument("--beam-width", type=int, default=8, help="Global-decode beam width.")
    p.add_argument("--include-spans", action="store_true")
    p.add_argument("--include-confidence", action="store_true")
    p.add_argument("--threshold", type=float, default=None,
                   help="Span threshold. Default: the checkpoint's inference_defaults, else 0.5.")
    p.add_argument("--per-head-thresholds", default=None,
                   help='Optional JSON mapping head -> threshold, e.g. \'{"entity":0.9,"event":0.7}\'. '
                        "Default: the checkpoint's inference_defaults.per_head_thresholds when --threshold is omitted.")
    p.add_argument("--no-per-head-thresholds", action="store_true",
                   help="Ignore per_head_thresholds from config.json and use a single scalar threshold across all heads.")
    p.add_argument("--head-spans", action="store_true",
                   help="Strip leading stopwords/articles from extracted spans so extent predictions normalize to head spans.")
    p.add_argument("--merge-coreferent", choices=["off", "args", "link"], default=None,
                   help="Merge same-type events whose triggers are coreferent mentions of one event. "
                        "`link` needs a checkpoint trained with record_coref_link (eb20+) and raises "
                        "otherwise. Default: the checkpoint's record_merge_coreferent.")
    p.add_argument("--coref-threshold", type=float, default=None,
                   help="With --merge-coreferent link: merge when sigmoid(link score) >= this. Pick it "
                        "on VAL. Default: the checkpoint's record_coref_link_threshold.")
    p.add_argument("--link-arguments", nargs="?", const="", default=None, metavar="ROLE_TYPES_JSON",
                   help="Give every event argument the entity_id of the entity on its exact span; arguments "
                        "with none get a derived entity under derived_entities (typed from the optional "
                        "role_types JSON). Needs --include-spans. See gliner2/inference/argument_links.py.")
    coref = p.add_mutually_exclusive_group()
    coref.add_argument("--include-coref", action="store_true",
                        help="Request in-engine MentionLink clusters from the same forward pass as validation. "
                             "Requires a checkpoint with mention_link and entity_coref_threshold enabled.")
    coref.add_argument("--entity-coref", type=float, default=None, metavar="LINK_THRESHOLD",
                        help="Re-encode separately to cluster predicted entities, event arguments and pronouns "
                             "at a validation-selected link-logit threshold. Needs --include-spans and a "
                             "checkpoint with mention_link. Writes multi-mention output['coref_clusters'] "
                             "and attaches arguments according to --argument-coref-copy.")
    p.add_argument("--argument-coref-match", choices=["strict", "relaxed"], default=None,
                   help="How event arguments join coref_clusters: 'strict' (exact [start, end) match) or "
                        "'relaxed' (exact first, then unambiguous character overlap). "
                        "Default: the checkpoint's record_argument_coref_match, else 'strict'.")
    p.add_argument("--argument-coref-copy", choices=["all", "canonical", "gated", "none"], default=None,
                   help="Which cluster mentions are copied onto a linked event argument's role: "
                        "'all' (every mention in the cluster), 'canonical' (longest non-pronoun mention when the "
                        "argument is a pronoun), 'gated' (only mentions >= --argument-coref-min-score), or 'none'. "
                        "Default: the checkpoint's record_argument_coref_copy, else 'all'.")
    p.add_argument("--argument-coref-min-score", type=float, default=None,
                   help="Minimum RecordHead assignment probability for --argument-coref-copy gated. "
                        "Default: the checkpoint's record_argument_coref_min_score, else 0.0.")
    p.add_argument("--word-splitter", default=None,
                   help="Override the checkpoint's word_splitter. Same strings as the training yaml: "
                        "whitespace, char, segmented, segmented:zh, segmented:*. Quote segmented:* so the "
                        "shell does not expand it. Default: config.json word_splitter, else whitespace.")
    p.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto",
                   help="auto (default) picks cuda, else mps, else cpu. On Apple silicon prefer "
                        "cpu for a long file: MPS keeps memory for every new input length and never returns it "
                        "(~100 MB per document measured), so a long run grows until the OS kills it.")
    p.add_argument("--batch-size", type=int, default=8)
    return p.parse_args(argv)


def _coref_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    """The boundary_head overrides the coreference flags ask for; empty keeps the checkpoint's."""
    out = {}
    if args.merge_coreferent is not None:
        out["record_merge_coreferent"] = args.merge_coreferent
    if args.coref_threshold is not None:
        out["record_coref_link_threshold"] = args.coref_threshold
    if getattr(args, "argument_coref_match", None) is not None:
        out["record_argument_coref_match"] = args.argument_coref_match
    if getattr(args, "argument_coref_copy", None) is not None:
        out["record_argument_coref_copy"] = args.argument_coref_copy
    if getattr(args, "argument_coref_min_score", None) is not None:
        out["record_argument_coref_min_score"] = args.argument_coref_min_score
    return out


def _argument_coref_settings(args: argparse.Namespace, model) -> tuple[str, str, float]:
    """Resolve (match_mode, copy_mode, min_score): CLI flag > checkpoint boundary_settings > fallback."""
    settings = getattr(model, "boundary_settings", None)
    match_mode = getattr(args, "argument_coref_match", None)
    if match_mode is None:
        match_mode = getattr(settings, "record_argument_coref_match", "strict")
    copy_mode = getattr(args, "argument_coref_copy", None)
    if copy_mode is None:
        copy_mode = getattr(settings, "record_argument_coref_copy", "all")
    min_score = getattr(args, "argument_coref_min_score", None)
    if min_score is None:
        min_score = getattr(settings, "record_argument_coref_min_score", 0.0)
    return str(match_mode), str(copy_mode), float(min_score or 0.0)



def resolve_model_window(model, requested=None, *, tokens_per_word: float = 1.5):
    """Words per window for a model whose window is configured in TOKENS.

    ONE WINDOW EVERYWHERE, STRIDE ONLY IN TRAINING. Training, eval, blind test and
    inference all read the model's configured sliding-window SIZE; only training uses the
    STRIDE, whose overlapping views are a training device and which double-counts spans
    anywhere else.

    THE UNIT DIFFERS AND THAT IS NOT COSMETIC. The model's window is `max_len` TOKENS;
    `extract_long` chunks by WORDS. Sizing words at the token count would silently
    truncate whatever did not fit, so the count is divided by a deliberately pessimistic
    tokens-per-word factor. 1.5 is above English subword rates and well above the
    whitespace-poor scripts in this corpus, so the window under-fills rather than
    truncates. It is a CONVERSION, not a measurement -- a corpus that tokenises harder
    than 1.5 tokens/word will still under-fill, which is the safe direction.
    """
    if requested:
        return int(requested)
    max_len = getattr(getattr(model, "config", None), "max_len", None)
    if not max_len:
        return 384
    return max(64, int(int(max_len) / tokens_per_word))

def _word_splitter_report(model, requested: str | None) -> str:
    """The spec this run will tokenize with.

    An explicit ``--word-splitter`` is what was passed to ``from_pretrained``.
    Otherwise the label is the splitter attached to the loaded processor, which
    came from the checkpoint's ``config.json`` or is whitespace.
    """
    if requested is not None:
        return requested
    from gliner2.processing.word_splitter import (
        CharLevelSplitter,
        SegmentingSplitter,
        WhitespaceTokenSplitter,
        word_splitter_from,
    )
    splitter = word_splitter_from(model)
    if isinstance(splitter, SegmentingSplitter):
        if splitter._all_languages:
            return "segmented:* (checkpoint)"
        return "segmented:" + ",".join(splitter.languages) + " (checkpoint)"
    if isinstance(splitter, CharLevelSplitter):
        return "char (checkpoint)"
    if isinstance(splitter, WhitespaceTokenSplitter) or splitter is None:
        return "whitespace (checkpoint)"
    return type(splitter).__name__ + " (checkpoint)"


def main(argv: List[str] = None) -> None:
    args = _parse_args(argv)

    # AutoExtractor, not GLiNER2: GLiNER2 IS the span class, so a boundary checkpoint
    # died on `config.max_width` -- the same defect the viewer and eval already fixed.
    from gliner2 import AutoExtractor
    from gliner2.inference.argument_links import link_arguments, load_role_types
    from gliner2.inference.global_decode import GlobalDecodeConfig
    from gliner2.inference.label_map import apply_label_map
    from gliner2.training.eval_metrics import apply_boundary_overrides

    if args.link_arguments is not None and not args.include_spans:
        raise SystemExit("--link-arguments links by span and needs --include-spans.")
    if args.entity_coref is not None and not args.include_spans:
        raise SystemExit("--entity-coref clusters predicted spans and needs --include-spans.")
    role_types = load_role_types(args.link_arguments) if args.link_arguments else None
    model_id, load_extra = _split_model_subfolder(args.model)
    word_splitter = (args.word_splitter or "").strip() or None
    load_kwargs = {
        "map_location": None if args.device == "auto" else args.device,
        **load_extra,
    }
    if word_splitter is not None:
        load_kwargs["word_splitter"] = word_splitter
    model = AutoExtractor.from_pretrained(model_id, **load_kwargs)
    ace_document = getattr(model.config, "ace_document", False)
    records = _read_records(args.input, ace_document=ace_document)
    print(f"[infer] device {getattr(model, 'device', args.device)}")
    print(f"[infer] word_splitter {_word_splitter_report(model, word_splitter)}")
    if args.entity_coref is not None and getattr(model, "mention_link", None) is None:
        raise SystemExit(f"--entity-coref: {args.model} has no trained entity coref link (mention_link).")
    # Decode reads the merge from boundary_settings, so it is applied the way eval applies overrides.
    apply_boundary_overrides(model, _coref_overrides(args))
    s = getattr(model, "boundary_settings", None)
    if ace_document and args.entity_coref is not None and s.entity_coref_threshold is None:
        raise SystemExit("--entity-coref cannot re-enable MentionLink on an ACE document ignore checkpoint.")
    if s is not None:
        print(f"[infer] coreferent merge {s.record_merge_coreferent} (link threshold "
              f"{s.record_coref_link_threshold}, link {'trained' if s.record_coref_link else 'absent'})")
    label_map = None if args.no_label_map else getattr(model.config, "label_map", None)
    label_style = None if args.no_label_map else getattr(model.config, "label_style", None)
    rewrites: Dict[str, Dict[str, str]] = {}

    def mapped(schema):
        out, applied = apply_label_map(schema, label_map, label_style)
        for cat, m in applied.items():
            rewrites.setdefault(cat, {}).update(m)
        return out

    fns = transform = None
    if args.labels_file:
        fns, block, transform = _labels_file(args.labels_file)
        diff = _map_mismatch(block, getattr(model.config, "label_map", None))
        print(f"[infer] labels file {args.labels_file}: "
              + (f"DIFFERS from the checkpoint's label_map (entries per category: {diff}) -- "
                 "is this the file the model trained with?" if diff else "matches the checkpoint's label_map"))
    gold_mapped = [transform(r, fns).get("output") for r in records] if fns is not None else None

    if args.gold_schema:
        if args.model_schema or args.schema_json or args.entities or args.events:
            raise SystemExit("--gold-schema excludes --model-schema, --schema-json, --entities and --events.")
        # With a labels file this is eval's path exactly: transform the gold, then build the schema.
        schemas = ([_gold_schema({"output": g}) for g in gold_mapped] if gold_mapped is not None
                   else [mapped(_gold_schema(r)) for r in records])
        empty = sum(1 for sc in schemas if not sc)
        print(f"[infer] gold schema per record: {len(records)} records, {empty} with no gold labels (predicted as {{}})")
    else:
        schema = mapped(_build_schema(args, model.config))
        schemas = [schema] * len(records)
        print(f"[infer] schema {', '.join(f'{k}={len(v)}' for k, v in schema.items())}")
    print(f"[infer] label_map rewrites: {json.dumps(rewrites, ensure_ascii=False) if rewrites else 'none'}")
    decode = _decode_settings(args, model)
    if decode.get("include_coref") and (getattr(model, "mention_link", None) is None
                                        or getattr(s, "entity_coref_threshold", None) is None):
        raise SystemExit("--include-coref needs a checkpoint with mention_link and an enabled entity_coref_threshold.")
    print(f"[infer] decode {decode} (model max_len {getattr(model.config, 'max_len', '?')} tokens; "
          f"checkpoint inference_defaults {getattr(model.config, 'inference_defaults', None)})")

    def predict(recs, scs):
        keep = [i for i, sc in enumerate(scs) if sc]
        got = model.batch_extract_long(
            [recs[i]["input"] for i in keep], [scs[i] for i in keep],
            batch_size=args.batch_size, **decode,
            include_spans=args.include_spans, include_confidence=args.include_confidence,
            global_decode_config=GlobalDecodeConfig(beam_width=args.beam_width),
        ) if keep else []
        out = [{} for _ in recs]
        for i, r in zip(keep, got):
            out[i] = link_arguments(r, role_types) if args.link_arguments is not None else r
        if args.entity_coref is not None:
            from gliner2.inference.entity_coref import candidate_mentions, resolve
            from gliner2.inference.head_spans import strip_leading_stopwords_from_results
            for rec, r in zip(recs, out):
                mentions = candidate_mentions(rec["input"], r.get("entities"), r.get("event_extraction"))
                r["coref_clusters"] = [c for c in resolve(model, rec["input"], mentions, args.entity_coref) if len(c) > 1]
                if getattr(args, "head_spans", False) and r.get("coref_clusters"):
                    r["coref_clusters"] = strip_leading_stopwords_from_results(
                        {"coref_clusters": r["coref_clusters"]}
                    )["coref_clusters"]
        if args.include_spans and not decode.get("include_coref"):
            from gliner2.inference.argument_coref import attach_argument_clusters
            match_mode, copy_mode, min_score = _argument_coref_settings(args, model)
            totals = {"linked": 0, "ambiguous": 0, "none": 0}
            for r in out:
                for key, value in attach_argument_clusters(
                    r, match_mode=match_mode, copy_mode=copy_mode, min_member_score=min_score
                ).items():
                    totals[key] += value
            print(f"[infer] argument clusters (match={match_mode} copy={copy_mode} min_score={min_score}) "
                  f"linked={totals['linked']} ambiguous={totals['ambiguous']} none={totals['none']}", flush=True)
        return out

    try:
        if not args.output:
            print(json.dumps(predict(records, schemas), ensure_ascii=False, indent=2))
            return
        step = max(1, args.docs_per_write)
        with open(args.output, "w", encoding="utf-8") as f:
            for start in range(0, len(records), step):
                chunk = records[start:start + step]
                for i, (rec, pred) in enumerate(zip(chunk, predict(chunk, schemas[start:start + step]))):
                    mapped = gold_mapped[start + i] if gold_mapped is not None else _OMIT
                    f.write(json.dumps(prediction_row(rec, pred, mapped), ensure_ascii=False) + "\n")
                f.flush()
                print(f"[infer] {min(start + step, len(records))}/{len(records)} records -> {args.output}", flush=True)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
