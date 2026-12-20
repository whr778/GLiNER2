"""Derive per-corpus NEGATIVE LABEL POOLS — the labels a document must learn to reject.

WHY POOLS ARE PER-CORPUS, AND WHY THAT IS THE WHOLE DESIGN. The corpora annotate different
things: cmnee carries zero entity gold, biored zero events. Sampling ``Organization`` as a
negative into a cmnee document would teach the model that a real organisation is not one --
at loss weight, thousands of times. A global taxonomy is therefore unusable as a negative
pool. Two rules make it safe, and both are encoded here:

    within-corpus    sample only from labels THIS corpus annotates
    within-dimension only offer entity negatives to records that carry entity gold, etc.

BOTH RULES INFER ANNOTATION FROM THE PRESENCE OF GOLD, AND THAT INFERENCE CAN BE WRONG.
A corpus DERIVED from another dimension -- event argument spans reframed as typed entities,
say -- carries entity gold for the spans it derived and nothing for the entities it never
looked at. Inferred naively it qualifies as an entity annotator and starts drawing entity
negatives against unlabelled gold: the within-dimension rule violated at the scale of the
derivation. A negatives pool has no natural correctness signal, so that damage is silent and
persists into every model trained afterwards.

Declare such a corpus PARTIAL in the training config and it contributes POSITIVES to the
dimension while being refused as a source of NEGATIVES for it:

    data:
      partial_annotation:
        cmnee_roles: [entities]     # has entity gold, but only for derived argument spans

POOLS ARE DERIVED AFTER LABEL UNIFICATION. If a pool held a pre-map alias (``LOC``) of a
label present under its canonical name (``Location``), the injected negative would contradict
the gold directly. This uses the training pipeline's transforms and corpus-level
``labels_passthrough`` so each pool uses the same spellings as its training records.

AND FROM RECORDS, NOT FROM ``default_schema``. The persisted schema is capped:
``_OPEN_VOCAB_LIMIT = 1000`` drops a whole dimension past the limit, which is why the
event-records checkpoint carries ``open_vocab: ["entities"]`` and no entity list at all.
That copy is for inference and the viewer; training needs the real thing.

    uv run python tools/data/build_negative_pools.py \\
        --config tools/train/config/base/eb16-eventrecords-tr.yaml \\
        --out tools/train/config/labels/negative_pools.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter
from pathlib import Path

import yaml

DIMENSIONS = ("entities", "events", "relations", "structures")


def _train_helpers():
    """Load `tools/train/train.py` by PATH, under a name that shadows nothing.

    `sys.path.insert(0, "tools/")` plus `from train.train import ...` made the bare name
    `train` resolve to the PACKAGE `tools/train/`, which broke every sibling test that does
    `from train import ...` after adding `tools/train` to the path -- two collection errors,
    and only in a full-suite run where this module is imported first. Loading by file
    location under a unique module name has no such side effect.
    """
    path = Path(__file__).resolve().parents[1] / "train" / "train.py"
    spec = importlib.util.spec_from_file_location("_gliner2_train_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _partial_annotation(cfg: dict) -> dict:
    """``{corpus_name: {dims}}`` declared PARTIAL — positives only, never negatives."""
    raw = (cfg.get("data") or {}).get("partial_annotation") or {}
    out = {}
    for name, dims in raw.items():
        if isinstance(dims, str):
            dims = [dims]
        unknown = sorted(set(dims) - set(DIMENSIONS))
        if unknown:
            raise SystemExit(
                f"[pools] partial_annotation[{name}] names unknown dimension(s) {unknown}; "
                f"valid: {list(DIMENSIONS)}"
            )
        out[name] = set(dims)
    return out


def _corpus_train_paths(cfg: dict) -> dict:
    """``{corpus_name: train_path}`` from a config's corpora and event_files.

    The corpus name is always the train file's stem (`data/cmnee_ner_off.train.jsonl`
    -> `cmnee_ner_off`), because that is the provenance stamped onto records at load
    (`train.py:_corpus_of`, `training/data.py`). The `event_files` key is only a
    logical split label: keying pools by it (`cmnee`) left every record from
    `cmnee_ner_off` with no matching pool and made a `partial_annotation` declared
    under the record's real name look like a typo.
    """
    data = cfg.get("data") or {}
    out: dict = {}
    for prefix in data.get("corpora") or []:
        out.setdefault(Path(prefix).name, f"{prefix}.train.jsonl")
    for spec in (data.get("event_files") or {}).values():
        if isinstance(spec, dict) and spec.get("train"):
            out.setdefault(Path(spec["train"]).name.split(".")[0], spec["train"])
    return out


def _office_helpers():
    """Load the office ACE adapter helpers by path."""
    path = Path(__file__).resolve().parent / "adapt_ace2005_office.py"
    spec = importlib.util.spec_from_file_location("_gliner2_office_ace_helpers", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.adapt_record, mod.is_office_record


def scan(path: Path, fns: dict, limit: int, transform=None, *, office_ace: bool = False,
         ace_document: bool = False) -> dict:
    """Label sets per dimension, plus which dimensions this corpus annotates at all."""
    if ace_document:
        from gliner2.training.ace_document import require_ace_document

    entities: set = set()
    events: dict = {}
    relations: set = set()
    structures: dict = {}
    seen = Counter()
    n = 0
    adapt_record, is_office_record = _office_helpers() if office_ace else (None, None)
    with path.open(encoding="utf-8") as f:
        for line in f:
            if limit and n >= limit:
                break
            if not line.strip():
                continue
            n += 1
            rec = json.loads(line)
            if ace_document:
                require_ace_document(rec, f"{path}:{n}")
            if office_ace and is_office_record(rec):
                rec = adapt_record(rec)
            if fns:
                rec = transform(rec, fns)
            out = rec.get("output") or {}
            ents = out.get("entities")
            if isinstance(ents, dict) and ents:
                seen["entities"] += 1
                entities.update(ents.keys())
            evs = out.get("events")
            if isinstance(evs, list) and evs:
                seen["events"] += 1
                for ev in evs:
                    if isinstance(ev, dict) and ev.get("event_type"):
                        roles = events.setdefault(ev["event_type"], set())
                        for a in ev.get("arguments") or []:
                            if isinstance(a, dict) and a.get("role"):
                                roles.add(a["role"])
            rels = out.get("relations")
            if isinstance(rels, list) and rels:
                seen["relations"] += 1
                for r in rels:
                    if isinstance(r, dict):
                        relations.update(r.keys())
            structs = out.get("json_structures")
            if isinstance(structs, list) and structs:
                seen["structures"] += 1
                for inst in structs:
                    if isinstance(inst, dict):
                        for sname, body in inst.items():
                            fields = structures.setdefault(sname, set())
                            if isinstance(body, dict):
                                fields.update(body.keys())
    return {
        "records_scanned": n,
        # A dimension is ANNOTATED only if this corpus actually carries gold for it. This is
        # the within-dimension rule: a corpus that never annotates entities must never be
        # offered an entity negative, because absence there means "not labelled", not "not
        # present".
        "annotates": {d: bool(seen[d]) for d in DIMENSIONS},
        "records_with": {d: seen[d] for d in DIMENSIONS},
        "entities": sorted(entities),
        "events": {t: sorted(r) for t, r in sorted(events.items())},
        "relations": sorted(relations),
        "structures": {k: sorted(v) for k, v in sorted(structures.items())},
    }


def build_pools(cfg: dict, config_path: Path, limit: int = 0, log=print) -> dict:
    """Derive every pool this config's corpora can supply, applying `partial_annotation`.

    Importable so the TRAINER can derive pools for whatever corpora a config names, instead
    of depending on a committed JSON that silently omits any newly added dataset. Option 4's
    derived corpus was absent from the static file, so 300 of 300 of its records were
    `no_candidate` and it received no negatives at all -- the static list is why.
    """
    train = _train_helpers()
    fns = train._category_fns(train.load_labels_cfg(cfg, config_path))
    passthrough = train.labels_passthrough(cfg)
    partial = _partial_annotation(cfg)
    known = _corpus_train_paths(cfg)
    unknown = sorted(set(partial) - set(known))
    if unknown:
        raise SystemExit(f"[pools] partial_annotation names corpora not in this config: {unknown}")

    office_ace = bool((cfg.get("data") or {}).get("office_ace"))
    ace_document = bool((cfg.get("data") or {}).get("ace_document"))
    pools: dict = {}
    for name, path in sorted(known.items()):
        p = Path(path)
        if not p.is_file():
            log(f"[pools] {name}: train file ABSENT at {path}")
            continue
        transforms = {} if train._corpus_of(path) in passthrough else fns
        info = scan(p, transforms, limit, train.transform_record,
                    office_ace=office_ace, ace_document=ace_document)
        # PARTIAL wins over the inferred value, and only in the safe direction: it can turn
        # annotation OFF, never on.
        for dim in sorted(partial.get(name, ())):
            if info["annotates"][dim]:
                info["annotates"][dim] = False
                info.setdefault("partial", []).append(dim)
        pools[name] = info
    return pools


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="tools/train/config/labels/negative_pools.json")
    ap.add_argument("--limit", type=int, default=0, help="records per corpus (0 = all)")
    args = ap.parse_args()

    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train = _train_helpers()
    fns = train._category_fns(train.load_labels_cfg(cfg, config_path))
    print(f"[pools] label transforms active for: {sorted(fns) or 'NONE'}")
    if passthrough := train.labels_passthrough(cfg):
        print(f"[pools] unmapped corpora: {sorted(passthrough)}")
    for nm, dims in sorted(_partial_annotation(cfg).items()):
        print(f"[pools] PARTIAL {nm}: {sorted(dims)} — positives only, refused as negatives")

    pools = build_pools(cfg, config_path, args.limit)

    print(f"\n{'corpus':22s}{'records':>9}{'ent':>7}{'evt':>6}{'rel':>6}{'struct':>8}   annotates")
    for name, info in sorted(pools.items()):
        ann = ",".join(d for d, v in info["annotates"].items() if v) or "-"
        if info.get("partial"):
            ann += f"  [PARTIAL: {','.join(info['partial'])} positives only]"
        print(f"{name:22s}{info['records_scanned']:>9,}{len(info['entities']):>7}"
              f"{len(info['events']):>6}{len(info['relations']):>6}"
              f"{len(info['structures']):>8}   {ann}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": str(config_path), "pools": pools},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[pools] wrote {out} ({out.stat().st_size:,} bytes, {len(pools)} corpora)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
