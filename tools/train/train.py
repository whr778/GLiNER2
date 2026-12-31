"""Train a fresh GLiNER2 from a YAML config.

Run::

    uv run python tools/train/train.py --config tools/train/config/base/archive/mmbert-small-focal.yaml

The config has four sections:

* ``model``    - either ``encoder`` (a raw HF encoder bootstrapped with fresh
  heads via ``AutoExtractor.from_encoder``; remaining keys like ``max_width`` /
  ``struct_loss`` are forwarded to it) or ``pretrained`` (a saved GLiNER2
  checkpoint continued via ``AutoExtractor.from_pretrained``; remaining keys override
  the loaded ``model.config``). Exactly one of the two must be set.
  Optional ``architecture`` picks the head stack: ``span`` (default, unchanged
  behaviour) or ``boundary``. Boundary configs take a ``boundary_head:`` block
  and must NOT set ``max_width`` -- that is a span-head field, and removing the
  span width cap is the point of the boundary architecture. On the ``pretrained``
  path a declared ``architecture`` is checked against the checkpoint, so warm
  starting the wrong architecture fails loudly instead of silently.
* ``training`` - fields forwarded verbatim to :class:`TrainingConfig`. Multi-GPU is
  DistributedDataParallel and there is NO config flag for it -- it is enabled by how
  you launch::

      uv run torchrun --standalone --nproc_per_node=N tools/train/train.py --config ...

  ``LOCAL_RANK`` is read from the environment into ``config.local_rank``, and the
  trainer's distributed path engages on ``local_rank >= 0``. ``batch_size`` is then
  PER GPU, so halve ``gradient_accumulation_steps`` to keep the effective batch --
  moving such a config back to one GPU without restoring accumulation silently halves
  it. ``data_parallel`` is a DEPRECATED NO-OP: the single-process ``nn.DataParallel``
  path is gone, and setting it true does nothing at all. See TRAINING.md section 4.
* ``eval``     - ``batch_size`` / ``threshold`` for the metrics hook and the
  blind test pass. Optional ``stopword_languages`` (list of ISO 639-2 codes)
  enables multilingual stopword filtering in relaxed metrics; defaults to the
  English-only built-in set. Optional ``stopword_yaml`` (relative path, default
  ``stopwords.yaml``) supplements stopwordsiso with a user-maintained YAML file.
  Optional ``threshold_sweep`` calibrates the decision threshold against the
  val set after training: ``true`` uses a default 5-point grid (0.1/0.3/0.5/
  0.7/0.9), or give an explicit list of candidates. The chosen threshold
  replaces ``threshold`` for the blind test and is recorded in
  ``best/threshold_sweep.json`` and the model card. Unset/false keeps
  ``threshold`` as-is (today's behavior). Each candidate is a full forward
  pass over the val set, so keep the grid small.
* ``data``     - ``corpora`` base paths (``<name>.{train,val,test}.jsonl``) and
  an ``event_files`` map of ``{name: {train,val,test}}``. Event splits are
  included only if the file exists on disk, so a config runs with any subset
  present. ``office_ace: true`` reads the office ACE side lists
  (``entity_facts``, ``relation_facts``, ``event_facts``, ``clusters``) into
  the GLiNER2 record as each split is loaded. A record already in the GLiNER2
  shape is left as it is. See ``tools/train/config/`` for examples.
* ``labels``   - optional per-category label transforms, applied identically to
  train, val, and test. Each category (``entities``, ``relations``, ``events``,
  ``classifications``, ``structures``) has its own ``rollup`` / ``separator`` /
  ``map``::

      labels:
        entities:
          rollup: true        # ORG.Media -> ORG (keep the parent segment)
          separator: "."      # split character for roll-up (default ".")
          map:                # rename labels after roll-up
            ORG: ORGANIZATION
        events:
          rollup: true
          separator: "."
          map: {}

  Per category, roll-up runs first then ``map``. ``entities`` also covers
  ``entity_descriptions`` keys; ``structures`` covers ``json_structures`` names
  AND their field names, carrying ``record_metadata`` keys and ``anchor`` with
  the rename; ``events`` covers both event types and argument
  roles. Labels colliding after transform are merged, not dropped. Omit a
  category (or the whole section) to leave it untouched.

Results land in ``<output_dir>/train_results.json`` and the blind-test metrics
in ``<output_dir>/test_metrics.json``. The best checkpoint's eval metrics are
written to ``<output_dir>/eval_metrics.json`` and ``<output_dir>/best/``; the
blind-test metrics are also copied into ``<output_dir>/best/test_metrics.json``,
so each metrics file sits alongside the model it describes. A human-readable
``<output_dir>/best/MODEL_CARD.md`` is generated at the end of training,
covering the base model, training procedure and date, the datasets actually
used (with per-dataset licenses), the best metrics, and an effective-license
determination sourced from ``tools/train/dataset_registry.yaml``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import os
from pathlib import Path
from pprint import pprint
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from gliner2.configuration import unreachable_config_keys
from gliner2 import AutoExtractor
from gliner2.inference.schema import derive_schema, merge_schemas, order_default_schema
from gliner2.training import estimate_eta, evaluate_checkpoint, make_compute_metrics, sweep_thresholds
from gliner2.training.metrics import DEFAULT_THRESHOLD_GRID, _selection_score, make_sweeping_compute_metrics
from gliner2.training.eval_metrics import compute_metrics_per_head, per_head_report, pick_per_head_thresholds
from gliner2.training.trainer import ExtractorDataset, GLiNER2Trainer, TrainingConfig


def _dataset_counts(corpora: List[str], event_files: Dict[str, Dict[str, str]]) -> Dict[str, Dict[str, int]]:
    """Count non-empty lines per split for each dataset."""
    def _count(path: str) -> int:
        try:
            with open(path, encoding="utf-8") as f:
                return sum(1 for line in f if line.strip())
        except OSError:
            return 0

    # Key by the SAME canonical key the card resolves datasets under, or the lookup
    # misses and the count columns render blank: `sentence_rex.j10k` is credited to
    # `sentence_rex`, and an event_files label like `synthetic_coerced` to its registry
    # name. Counts for slices/aliases of one dataset are summed rather than overwritten.
    from model_card import canonical_dataset_key

    counts: Dict[str, Dict[str, int]] = {}

    def _add(key: str, split: str, n: int) -> None:
        counts.setdefault(key, {})
        counts[key][split] = counts[key].get(split, 0) + n

    for c in (corpora or []):
        key = canonical_dataset_key(Path(c).name)
        counts.setdefault(key, {})
        for split in ("train", "val", "test"):
            p = f"{c}.{split}.jsonl"
            if Path(p).is_file():
                _add(key, split, _count(p))
    for name, by_split in (event_files or {}).items():
        key = canonical_dataset_key(name)
        counts.setdefault(key, {})
        for split, path in (by_split or {}).items():
            if path and Path(path).is_file():
                _add(key, split, _count(path))
    return counts


ABSENT_SPLIT = object()   # the Hub answered: this corpus has no such split


def _split_files(corpora: List[str], suffix: str,
                 train_only: Optional[Set[str]] = None) -> List[str]:
    """Resolve one split for every corpus, dropping the ones that legitimately lack it.

    Not every corpus has all three splits: DuEE's HF mirror ships train + validation
    only, which ``convert_duee.py`` documents and the model card records as an em-dash.
    Building ``data/duee.test.jsonl`` unconditionally made every ``--split test`` on any
    duee-listing config die on a 404 from a repo that exists.

    A split that is absent is NAMED and dropped, never dropped in silence -- the same
    rule ``_event_split`` already follows, and for the same reason: a blind test that
    quietly scores fewer corpora than it claims is worse than one that fails.

    ``train_only`` names corpora that must contribute to TRAIN and to nothing else. An A/B
    whose treatment adds a corpus otherwise evaluates the two arms on DIFFERENT test sets:
    roles2 scored 20,602 records against 23,326 and entity support 79,912 against 96,306,
    because the added corpus brought its own test split. Comparing F1 across different gold
    is void, and it went unnoticed through two runs until `eval_provenance` let
    `compare_runs.py` refuse it.
    """
    skip = {Path(c).name for c in (train_only or ())}
    paths = []
    for c in corpora:
        if suffix != "train" and Path(c).name in skip:
            print(f"[data] {c} is train_only; it contributes nothing to {suffix}.")
            continue
        p = f"{c}.{suffix}.jsonl"
        if _fetch_if_missing(p) is ABSENT_SPLIT:
            print(f"[data] {c} has no {suffix} split; it contributes nothing to it.")
            continue
        paths.append(p)
    return paths


def _fetch_if_missing(path: str):
    """Pull ``path`` from the Hub when it is absent locally and the registry says where.

    A corpus entry may carry ``hf_jsonl: <repo>``, a dataset repo holding the
    GLiNER2 JSONL splits under their exact local basenames. This is deliberately
    NOT the registry's ``hf_id``, which is upstream attribution for the model card
    and for most corpora points at raw parquet or BIO tags, not converted records.

    Private repos work as-is: huggingface_hub reads HF_TOKEN from the environment.
    """
    p = Path(path)
    if p.is_file():
        return
    from model_card import canonical_dataset_key, load_registry
    registry = load_registry()
    # A directory that holds its own JSONL wins over the per-corpus repo. Resolving by
    # basename alone is ambiguous across directories: scaling_joint/chfinann.val.jsonl is
    # a 150-record slice, and whr778/chfinann would answer with the 3,204-record val.
    repo = (registry.get("jsonl_dirs") or {}).get(p.parent.name)
    if not repo:
        if p.parent.name != "data":
            # A file in a SUBDIRECTORY is a slice, and its basename is shared with the
            # parent corpus: data/scaling/casie.val.jsonl and data/casie.val.jsonl are
            # different files. Falling back to the corpus repo returns the parent's full
            # split with no error. Refuse instead, and say what would fix it.
            print(f"[data] {path} is under data/{p.parent.name}/ with no 'jsonl_dirs' "
                  f"entry; NOT fetching by basename, which would return the parent "
                  f"corpus's file. Add {p.parent.name} to jsonl_dirs in "
                  f"dataset_registry.yaml.")
            return
        key = canonical_dataset_key(p.name.rsplit(".", 2)[0])
        repo = (registry.get("datasets", {}).get(key) or {}).get("hf_jsonl")
    if not repo:
        return
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import RemoteEntryNotFoundError
    print(f"[data] {path} missing; fetching {p.name} from {repo}")
    try:
        hf_hub_download(repo_id=repo, filename=p.name, repo_type="dataset",
                        local_dir=str(p.parent))
    except RemoteEntryNotFoundError:
        # The repo resolved and holds no such file: this corpus HAS no such split.
        # DuEE's mirror ships train + validation only. Distinct from a repo that is
        # missing or unauthorised, which still raises -- that is a broken setup, not a
        # corpus that ships two splits. Only this positive answer drops a corpus; a file
        # that is merely absent keeps the old contract and reaches the reader.
        #
        # REMOTE specifically, not its EntryNotFoundError base: LocalEntryNotFoundError
        # is the offline-mode sibling, meaning "could not ask", and treating that as
        # "the split does not exist" would drop corpora on a box with no network.
        print(f"[data] {repo} has no {p.name}; that split does not exist for this corpus.")
        return ABSENT_SPLIT
    key = canonical_dataset_key(p.name.rsplit(".", 2)[0])
    from annotation_notice import download_notice, is_annotated, notice_filename
    if is_annotated(key):
        try:
            download_notice(repo, key, p.parent)
            print(f"[data] notice {p.parent / notice_filename(key)}")
        except RemoteEntryNotFoundError:
            print(f"[data] {repo} has no {notice_filename(key)}")


def _dedupe_paths(paths: List[str], split: str) -> List[str]:
    """Drop repeats of the SAME path, preserving order, and say what was dropped.

    `corpora` and `event_files` are resolved independently and concatenated, and nine
    corpora are named in BOTH -- casie, chfinann, cmnee, docee, docfee, duee,
    events_biotech, maven, text2json. Each therefore contributed its train file TWICE per
    epoch: measured on eb16-eventrecords-tr, 26 file entries holding 274,015 records against
    17 unique files holding 175,369, a 1.56x inflation that silently doubled the weight of
    those nine and of nothing else. No config declares that as intent, `task_loss_weights`
    already exists for deliberate weighting, and the standing rule is that aggregated splits
    are verified unique.

    Only EXACT path repeats are dropped. `data/cmnee.val.jsonl` and
    `data/scaling_joint/cmnee.val.jsonl` are different slices and both survive -- that is
    `event_files` doing its job of pinning a smaller val, not a duplicate.
    """
    seen, out, dropped = set(), [], []
    for path in paths:
        if path in seen:
            dropped.append(path)
            continue
        seen.add(path)
        out.append(path)
    if dropped:
        names = ", ".join(sorted({Path(d).name for d in dropped}))
        effect = ("train them twice per epoch" if split == "train"
                  else f"count their records twice in {split}")
        print(f"[data] {split}: dropped {len(dropped)} duplicate file entr"
              f"{'y' if len(dropped) == 1 else 'ies'} ({names}) -- named in BOTH `corpora` "
              f"and `event_files`, which would {effect}")
    return out


def _event_split(event_files: Dict[str, Dict[str, str]], suffix: str) -> List[str]:
    """Resolve the event-file paths for one split, fetching what is absent.

    This used to silently drop any path that was not already on disk, while the
    `corpora` path (`_split_files`) fetched from the Hub. On a fresh box that meant a
    blind test quietly scored ONLY the corpora -- 3 files instead of 11 -- and reported
    the subset as if it were the whole test set. A missing corpus is now fetched, and
    one that still cannot be resolved is named rather than dropped in silence.
    """
    paths: List[str] = []
    for name, by_split in event_files.items():
        # A malformed entry is not the same as an absent split, and YAML makes the two
        # look identical. `{train:data/x.jsonl}` -- one missing space -- parses as the
        # single key "train:data/x.jsonl" with value None, so .get("train") is None and
        # the corpus is skipped as though the config never asked for it. That is how a
        # run ends up reporting entity and relation metrics with no event metrics at all,
        # while the data sits on disk. Name the keys we actually saw.
        if not isinstance(by_split, dict) or not (
            {"train", "val", "test"} & set(by_split)
        ):
            raise SystemExit(
                f"[data] event_files.{name} declares no train/val/test key "
                f"(got {sorted(by_split) if isinstance(by_split, dict) else type(by_split).__name__}); "
                f"check for a missing space after a colon."
            )
        p = by_split.get(suffix)
        if not p:
            continue
        _fetch_if_missing(p)
        if Path(p).is_file():
            paths.append(p)
        else:
            # A declared split file that cannot be read must stop the run: the
            # old print-and-continue silently unscored a blind test split.
            raise SystemExit(
                f"[data] event_files path {p} unavailable and not fetchable; "
                f"refusing to continue with a declared split missing."
            )
    return paths


def _build_streaming_data(hf_streaming: Dict, config: TrainingConfig):
    """Resolve a ``data.hf_streaming`` block into a streaming train dataset and
    bounded in-memory val/test lists. Nothing is written to disk.

    Returns ``(train_dataset, val_records, test_records)`` where the train set is
    a ``StreamingExtractorDataset`` (lazy, low-memory) and val/test are lists
    capped by label class via ``eval_min_per_class``.
    """
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from hf_stream import SOURCES, cap_by_class
    from gliner2.training.trainer import StreamingExtractorDataset

    name = hf_streaming.get("source")
    if name not in SOURCES:
        raise ValueError(f"unknown hf_streaming source {name!r}; have {sorted(SOURCES)}")
    if config.max_steps <= 0:
        raise ValueError("data.hf_streaming requires training.max_steps > 0 "
                         "(a streaming dataset has no length to derive epochs from).")

    src = SOURCES[name]
    langs = hf_streaming.get("langs", "all")
    cap = int(hf_streaming.get("eval_min_per_class", 0) or 0)
    buf = int(hf_streaming.get("shuffle_buffer", 10000) or 10000)
    classes = set(src.classes)

    train_ds = StreamingExtractorDataset(
        make_iter=lambda: src.records(langs, "train"), shuffle_buffer=buf)
    val = list(cap_by_class(src.records(langs, "validation"), cap, src.classes_of, classes))
    test = list(cap_by_class(src.records(langs, "test"), cap, src.classes_of, classes))
    print(f"[hf_streaming] source={name} langs={langs} eval_min_per_class={cap} "
          f"-> val={len(val)} test={len(test)} records (train streams lazily; "
          f"nothing written to disk)")
    return train_ds, val, test


def _write_model_card(
    cfg, config, corpora, event_files, results, test_metrics, best: Path,
    threshold: float, threshold_calibrated: bool, per_head_thresholds: Dict[str, float] = None,
) -> None:
    """Generate MODEL_CARD.md in the best checkpoint folder. Never fatal -- a
    card bug must not lose a model that already trained for hours."""
    try:
        from datetime import datetime
        from model_card import build_model_card

        eval_metrics = None
        ev = best / "eval_metrics.json"
        if ev.is_file():
            eval_metrics = json.loads(ev.read_text())
        # Datasets actually used: every corpus, plus event sets whose files exist.
        # Scaling slices (sentence_rex.j10k) are credited to the parent dataset, so
        # the card reports the real corpus and its real license.
        from model_card import canonical_dataset_key
        dataset_keys = [canonical_dataset_key(Path(c).name) for c in corpora] + [
            canonical_dataset_key(name) for name, by_split in (event_files or {}).items()
            if any(p and Path(p).is_file() for p in by_split.values())
        ]
        # A streamed source (data.hf_streaming) is a real training dataset too;
        # add it and override its registry language with the run's actual langs.
        registry = None
        hf_streaming = (cfg.get("data") or {}).get("hf_streaming")
        if hf_streaming and hf_streaming.get("source"):
            from model_card import load_registry
            src_key = hf_streaming["source"]
            dataset_keys.append(src_key)
            registry = load_registry()
            entry = (registry.get("datasets") or {}).get(src_key)
            langs = hf_streaming.get("langs", "all")
            if entry is not None and isinstance(langs, list) and langs:
                registry["datasets"][src_key] = {**entry, "language": [str(x) for x in langs]}
        model_cfg = cfg.get("model") or {}
        card = build_model_card(
            model_name=getattr(config, "experiment_name", None) or Path(config.output_dir).name,
            base_model=model_cfg.get("encoder") or model_cfg.get("pretrained"),
            cfg=cfg, config=config, dataset_keys=dataset_keys, results=results,
            eval_metrics=eval_metrics, test_metrics=test_metrics or None,
            generated_at=datetime.now().strftime("%Y-%m-%d"), registry=registry,
            dataset_counts=_dataset_counts(corpora, event_files),
            threshold=threshold, threshold_calibrated=threshold_calibrated,
            per_head_thresholds=per_head_thresholds,
        )
        path = best / "MODEL_CARD.md"
        path.write_text(card, encoding="utf-8")
        print(f"[model card] Wrote {path}")
    except Exception as e:  # noqa: BLE001 - never let a card bug abort the run
        print(f"[model card] Skipped (generation failed): {e}")


# ---------------------------------------------------------------------------
# Label transforms (optional ``labels`` config section)
# ---------------------------------------------------------------------------

def _label_fn(rollup: bool, separator: str, mapping: Dict[str, str], style=None):
    """Roll a label up to its parent (first ``separator`` segment), remap it, then style it.

    A label mapped to ``null`` comes back ``None``: the transform DROPS it (relations only), e.g.
    professorbob_re's ``no relation``, a non-relation the model was trained to extract (TODO #40).
    """
    def fn(label: str) -> Optional[str]:
        if rollup and separator in label:
            label = label.split(separator, 1)[0]
        label = mapping.get(label, label)
        if label is None:
            return None
        return style(label) if style else label
    return fn


def _dedup(seq: List) -> List:
    """Order-preserving dedup.

    Gold values are surface strings or ``{text, start, end}`` dicts. A dict
    is not hashable, so it is keyed by its items.
    """
    out, seen = [], set()
    for x in seq:
        key = tuple(sorted(x.items())) if isinstance(x, dict) else x
        if key not in seen:
            out.append(x)
            seen.add(key)
    return out


def _transform_entities(entities: Dict, fn) -> Dict:
    """Re-key entities by transformed label, MERGING collisions.

    Gold values are surface lists (merged + deduped); schema values are
    description strings (first non-empty wins). Collapsing e.g.
    ORG.Media + ORG.Government -> ORG keeps every surface.
    """
    out: Dict = {}
    for label, value in entities.items():
        new = fn(label)
        if isinstance(value, list):
            out.setdefault(new, []).extend(value)
        elif not out.get(new):
            out[new] = value
    return {k: (_dedup(v) if isinstance(v, list) else v) for k, v in out.items()}


def _transform_descriptions(desc: Dict, fn) -> Dict:
    """Re-key entity_descriptions, keeping the first non-empty on collision."""
    out: Dict = {}
    for label, text in desc.items():
        new = fn(label)
        if not out.get(new):
            out[new] = text
    return out


def _transform_relations(relations: List, fn) -> List:
    out = []
    for rel in relations:
        if isinstance(rel, dict):
            kept = {fn(name): fields for name, fields in rel.items() if fn(name) is not None}
            if kept:
                out.append(kept)
        else:
            out.append(rel)
    return out


def _transform_events(events: List, fn) -> List:
    out = []
    for ev in events:
        if not isinstance(ev, dict):
            out.append(ev)
            continue
        new = dict(ev)
        if isinstance(ev.get("event_type"), str):
            new["event_type"] = fn(ev["event_type"])
        if "arguments" in ev:
            args = []
            for arg in ev.get("arguments") or []:
                if isinstance(arg, dict) and isinstance(arg.get("role"), str):
                    a = dict(arg)
                    a["role"] = fn(arg["role"])
                    args.append(a)
                else:
                    args.append(arg)
            new["arguments"] = args
        out.append(new)
    return out


def _transform_structures(structures: List, meta: Dict, fn):
    """Re-key json_structures names AND their field names, carrying record_metadata.

    ``record_metadata`` is keyed by structure name and its ``anchor`` names a field, so a
    rename that misses either leaves a structure the boundary head cannot decode -- it
    returns {} with no error (gliner2/processor.py). Both move with the rename.
    """
    out = []
    for entry in structures:
        if not isinstance(entry, dict):
            out.append(entry)
            continue
        renamed = {}
        for name, body in entry.items():
            new_name = fn(name)
            if isinstance(body, dict):
                fields = renamed.setdefault(new_name, {})
                for field, value in body.items():
                    new_field = fn(field)
                    if not fields.get(new_field):
                        fields[new_field] = value
            elif new_name not in renamed:
                renamed[new_name] = body
        out.append(renamed)

    new_meta = {}
    for name, block in (meta or {}).items():
        new_block = dict(block) if isinstance(block, dict) else block
        if isinstance(new_block, dict):
            if isinstance(new_block.get("anchor"), str):
                new_block["anchor"] = fn(new_block["anchor"])
            if isinstance(new_block.get("fields"), dict):
                new_block["fields"] = {fn(fk): fv for fk, fv in new_block["fields"].items()}
        new_meta.setdefault(fn(name), new_block)
    return out, new_meta


def _transform_struct_nested_dict(mapping: Dict, fn) -> Dict:
    out: Dict = {}
    for name, body in (mapping or {}).items():
        new_name = fn(name)
        if isinstance(body, dict):
            sub = out.setdefault(new_name, {})
            for field, val in body.items():
                new_field = fn(field)
                if new_field not in sub:
                    sub[new_field] = val
        elif new_name not in out:
            out[new_name] = body
    return out


def _transform_classifications(cls_list: List, fn) -> List:
    out = []
    for c in cls_list:
        if not isinstance(c, dict):
            out.append(c)
            continue
        nc = dict(c)
        if isinstance(c.get("labels"), list):
            nc["labels"] = _dedup([fn(x) if isinstance(x, str) else x for x in c["labels"]])
        tl = c.get("true_label")
        if isinstance(tl, str):
            nc["true_label"] = fn(tl)
        elif isinstance(tl, list):
            nc["true_label"] = _dedup([fn(x) if isinstance(x, str) else x for x in tl])
        out.append(nc)
    return out


LABEL_CATEGORIES = ("entities", "relations", "events", "classifications", "structures")


def _resolve_beside_config(ref: str, config_path, *, required: bool):
    """Find a config-relative asset, searching the config dir then its ANCESTORS.

    Shared assets -- ``labels/unified.yaml``, ``stopwords.yaml`` -- live at the ROOT of
    ``tools/train/config/`` while the configs themselves sit in purpose subfolders
    (base/, span/, warmstart/, casualty/, gate/, probe/, tier2/, ab/). Resolving only
    against the config's own directory therefore fails for every nested config: measured
    2026-09-06 after the reorganisation, 31 configs raised on ``labels_file`` and 29 more
    lost their ``stopword_yaml`` SILENTLY -- the worse half, since a warm start against a
    label space the base never learned is the exact failure the shared file prevents.

    Walking up means a config can move between subfolders without being edited.
    """
    if not ref:
        return None
    path = Path(ref)
    if path.is_absolute():
        return path if path.exists() else None
    tried = []
    if config_path:
        here = Path(config_path).resolve().parent
        for parent in [here, *here.parents]:
            cand = parent / path
            tried.append(cand)
            if cand.exists():
                return cand
            if parent.name == "config":       # stop at the config tree root
                break
    tried.append(path.resolve())
    if path.exists():
        return path
    if required:
        raise FileNotFoundError(
            f"{ref!r} not found; looked in " + ", ".join(str(t) for t in tried))
    return None


def load_labels_cfg(cfg: Dict, config_path: str = "") -> Dict:
    """Return the ``labels`` section, merging a shared ``labels_file`` underneath it.

    Every model warm-started from one base has to present that base's label space, so the
    unified maps live in ONE file that each config references rather than 25 copies that
    drift. A category given inline in the config wins over the shared file, which is how a
    run opts out of one category without forking the whole map.
    """
    shared: Dict = {}
    ref = cfg.get("labels_file")
    if ref:
        path = _resolve_beside_config(ref, config_path, required=True)
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        shared = dict(doc.get("labels", doc))
        # A label STYLE (LABEL_STYLE_SPEC.md) sits beside `labels:` in the file and travels with it,
        # so every reader of this config -- training, eval, calibration -- styles the same way.
        if doc.get("style"):
            shared["style"] = doc["style"]
    merged = dict(shared)
    for cat, val in (cfg.get("labels") or {}).items():
        if isinstance(val, dict) and not val and shared.get(cat):
            # An EMPTY inline category (`events: {}`) used to replace the shared
            # file's whole category, silently disabling its map for that category.
            print(f"[labels] inline labels.{cat} is empty; keeping the labels_file "
                  f"category instead of overriding it with nothing")
            continue
        merged[cat] = val
    return merged


def _category_fns(labels_cfg: Dict) -> Dict:
    """Build ``{category: label_fn}`` from a nested ``labels`` config section.

    Each category (``entities``, ``relations``, ``events``, ``classifications``)
    has its own ``rollup`` / ``separator`` / ``map``. A category with neither an
    active rollup nor a map is skipped -- unless the labels carry a ``style``, which then
    applies to EVERY label of every category, after the map. ``events`` covers both event types and
    argument roles; the ``entities`` fn also applies to ``entity_descriptions``.
    """
    if any(k in labels_cfg for k in ("rollup", "separator", "map")):
        raise ValueError(
            "labels: uses the removed flat form. Nest rollup/separator/map under a "
            f"category, one of {LABEL_CATEGORIES}."
        )
    from gliner2.inference.label_style import styler
    style = styler(labels_cfg.get("style"))
    fns: Dict = {}
    for cat in LABEL_CATEGORIES:
        block = labels_cfg.get(cat) or {}
        rollup = bool(block.get("rollup", False))
        separator = block.get("separator", ".")
        mapping = block.get("map") or {}
        if rollup or mapping or style:
            fns[cat] = _label_fn(rollup, separator, mapping, style)
    return fns


def checkpoint_fields(labels_cfg: Dict, ev: Dict):
    """``(label_map, inference_defaults)`` for config.json: the label transform training
    applied and the decode settings it evaluated with. One definition, shared by training
    and ``backfill_model_config.py``, so a backfilled checkpoint matches a trained one."""
    fns = _category_fns(labels_cfg)
    label_map = {cat: {k: block[k] for k in ("rollup", "separator", "map") if k in block}
                 for cat, block in labels_cfg.items() if cat in fns and isinstance(block, dict)}
    defaults = {"threshold": ev["threshold"], "chunk_size": ev["chunk_size"],
                "chunk_overlap": ev["chunk_overlap"], "global_decode": bool(ev["global_decode"])}
    return label_map or None, defaults


def _transform_container(container: Dict, fns: Dict) -> Dict:
    """Apply each category's fn to its label-bearing fields in a gold/schema dict."""
    out = dict(container)
    ent = fns.get("entities")
    if ent:
        if isinstance(container.get("entities"), dict):
            out["entities"] = _transform_entities(container["entities"], ent)
        if isinstance(container.get("entity_descriptions"), dict):
            out["entity_descriptions"] = _transform_descriptions(container["entity_descriptions"], ent)
    rel = fns.get("relations")
    if rel and isinstance(container.get("relations"), list):
        out["relations"] = _transform_relations(container["relations"], rel)
    ev = fns.get("events")
    if ev:
        if isinstance(container.get("events"), list):
            out["events"] = _transform_events(container["events"], ev)
        if isinstance(container.get("event_descriptions"), dict):
            out["event_descriptions"] = _transform_descriptions(container["event_descriptions"], ev)
        if isinstance(container.get("event_role_descriptions"), dict):
            out["event_role_descriptions"] = _transform_struct_nested_dict(
                container["event_role_descriptions"], ev
            )
    cls = fns.get("classifications")
    if cls and isinstance(container.get("classifications"), list):
        out["classifications"] = _transform_classifications(container["classifications"], cls)
    st = fns.get("structures")
    if st and isinstance(container.get("json_structures"), list):
        out["json_structures"], meta = _transform_structures(
            container["json_structures"], container.get("record_metadata") or {}, st)
        if meta:
            out["record_metadata"] = meta
        if isinstance(container.get("json_descriptions"), dict):
            out["json_descriptions"] = _transform_struct_nested_dict(container["json_descriptions"], st)
        if isinstance(container.get("field_dtypes"), dict):
            out["field_dtypes"] = _transform_struct_nested_dict(container["field_dtypes"], st)
    return out


def transform_record(record: Dict, fns: Dict) -> Dict:
    """Return a copy of ``record`` with per-category label transforms applied.

    Handles both the training (``output``) and schema (``schema``) formats.
    """
    rec = dict(record)
    for key in ("output", "schema"):
        if isinstance(record.get(key), dict):
            rec[key] = _transform_container(record[key], fns)
    for key, category in (("_entity_mentions", "entities"), ("_relation_mentions", "relations")):
        fn = fns.get(category)
        if fn and key in record:
            rec[key] = [
                dict(mention, label=label) for mention in record[key]
                if (label := fn(mention["label"])) is not None
            ]
    return rec


def _corpus_of(path: str) -> str:
    """Corpus name of a split file: `data/nuner_full.train.jsonl` -> `nuner_full`."""
    return Path(path).name.split(".")[0]


def labels_passthrough(cfg: Dict) -> Set[str]:
    """Corpora whose labels reach the model exactly as written, never mapped.

    Zero-shot corpora (Pile-NER's ~328k type definitions, NuNER's ~200k labels) exist to
    teach open-vocabulary types, so the taxonomy map must not touch them: measured on
    20,000 NuNER records it renamed 9.8% of label uses (person -> Person, City -> city).
    A name matching no corpus in the config is refused, like `train_only`, because a typo
    would silently protect nothing.
    """
    data = cfg.get("data") or {}
    names = set(data.get("labels_passthrough") or ())
    if names:
        known = ({Path(c).name for c in data.get("corpora") or []}
                 | set((data.get("event_files") or {})))
        unknown = sorted(names - known)
        if unknown:
            raise SystemExit(f"[labels] labels_passthrough names corpora this config does "
                             f"not load: {unknown}. A typo here would silently map them.")
    return names


_OFFICE_ACE = False
_ACE_DOCUMENT = False


def bind_data_flags(cfg: Dict) -> None:
    """Select the ACE input contract for every split read in this process."""
    global _OFFICE_ACE, _ACE_DOCUMENT
    data = cfg.get("data") or {}
    _OFFICE_ACE = bool(data.get("office_ace"))
    _ACE_DOCUMENT = bool(data.get("ace_document"))
    if _OFFICE_ACE and _ACE_DOCUMENT:
        raise ValueError("data.office_ace splits mentions; it cannot be used with data.ace_document")


def _is_office_ace(record: Dict) -> bool:
    """True when the record still carries the office side lists."""
    import sys as _sys
    data_dir = str(Path(__file__).resolve().parents[1] / "data")
    if data_dir not in _sys.path:
        _sys.path.insert(0, data_dir)
    from adapt_ace2005_office import is_office_record
    return is_office_record(record)


def read_transformed(paths: List[str], fns: Dict, passthrough: Set[str]) -> List[Dict]:
    """Read records, applying the label map except to corpora in `passthrough`, each tagged with its
    `_corpus` -- the provenance the negatives injector needs (partial dimensions, the record's own
    pool) and that ExtractorDataset only attached when it read the files itself."""
    records: List[Dict] = []
    for p in paths:
        corpus = _corpus_of(p)
        batch = _read_records([p])
        for r in (batch if corpus in passthrough else [transform_record(r, fns) for r in batch]):
            r.setdefault("_corpus", corpus)
            records.append(r)
    return records


def coref_calibration_data(cfg: Dict, config_path: str) -> Tuple[List[str], List[Dict], List[str], List[Dict]]:
    """(files, records, control_files, control_records) for the coreference threshold sweep: the VAL
    split of each corpus in ``eval.coref_calibration`` (coreferent gold; may be train_only) and of each
    in ``eval.coref_control`` (one trigger per event, where a merge can only cost), labels transformed
    exactly as training transforms them."""
    bind_data_flags(cfg)
    ev = cfg.get("eval") or {}
    fns = _category_fns(load_labels_cfg(cfg, config_path))
    passthrough = labels_passthrough(cfg)

    def read(corpora):
        files = [f"{c}.val.jsonl" for c in corpora or []]
        return files, (read_transformed(files, fns, passthrough) if fns else _read_records(files))

    return (*read(ev.get("coref_calibration")), *read(ev.get("coref_control")))


def check_coref_calibration(cfg: Dict, config_path: str = "") -> None:
    """Refuse at STARTUP a coref calibration that could only fail after training."""
    ev = cfg.get("eval") or {}
    corpora = ev.get("coref_calibration") or []
    if not corpora:
        return
    if not ((cfg.get("model") or {}).get("boundary_head") or {}).get("record_coref_link"):
        raise SystemExit("[coref sweep] eval.coref_calibration needs model.boundary_head.record_coref_link: "
                         "true -- there is no link to calibrate, and it would fail AFTER training.")
    for c in corpora + (ev.get("coref_control") or []):
        if _fetch_if_missing(f"{c}.val.jsonl") is ABSENT_SPLIT:
            raise SystemExit(f"[coref sweep] {c} has no val split to calibrate on.")
    if ev.get("coref_control"):
        from gliner2.training.coref_calibration import multi_trigger_events
        n = multi_trigger_events(coref_calibration_data(cfg, config_path)[3])
        if n:
            raise SystemExit(f"[coref sweep] eval.coref_control has {n} gold events with several triggers; "
                             "a control must be one trigger per event, or a right merge reads as a cost.")
    print(f"[coref sweep] after training: merge threshold calibrated on {corpora} val, "
          f"control {ev.get('coref_control') or 'NONE -- the merge is unchecked on one-trigger corpora'}")


def corpus_pools(cfg: Dict, config_path: str) -> Dict[str, Dict]:
    """``{corpus: menu schema}`` for the ``widened`` / ``corpus_full`` menus (MENU_SPEC.md): every label each
    corpus's TRAIN split annotates, after the labels transform. Event types WITHOUT roles are kept (MAVEN's
    168 are trigger-only), and a dimension declared in ``data.partial_annotation`` is left out: an absent
    label from a partial dimension may be an unannotated truth."""
    bind_data_flags(cfg)
    d = cfg.get("data") or {}
    fns, passthrough = _category_fns(load_labels_cfg(cfg, config_path)), labels_passthrough(cfg)
    partial = d.get("partial_annotation") or {}
    pools: Dict[str, Dict] = {}
    for f in _dedupe_paths(_split_files(d.get("corpora") or [], "train") + _event_split(d.get("event_files") or {}, "train"), "train"):
        corpus = _corpus_of(f)
        ents, evs, rels = set(), {}, set()
        for rec in (read_transformed([f], fns, passthrough) if fns else _read_records([f])):
            out = rec.get("output") or {}
            ents.update(out.get("entities") or {})
            for ev in out.get("events") or []:
                if isinstance(ev, dict) and ev.get("event_type"):
                    evs.setdefault(ev["event_type"], set()).update(a["role"] for a in ev.get("arguments") or []
                                                                     if isinstance(a, dict) and a.get("role"))
            for rel in out.get("relations") or []:
                rels.update(rel or {})
        skip = set(partial.get(corpus) or [])
        pool = pools.setdefault(corpus, {})
        if ents and "entities" not in skip:
            pool["entities"] = sorted(set(pool.get("entities", [])) | ents)
        if evs and "events" not in skip:
            merged = {t: set(r) for t, r in (pool.get("events") or {}).items()}
            for t, r in evs.items():
                merged.setdefault(t, set()).update(r)
            pool["events"] = {t: sorted(r) for t, r in sorted(merged.items())}
        if rels and "relations" not in skip:
            pool["relations"] = sorted(set(pool.get("relations", [])) | rels)
    return pools


def load_app_menu(name: str, cfg: Dict, config_path: str) -> Dict:
    """An application menu (``eval.app_menus: {name: path}``, or a path), its schema mapped through this run's
    labels config -- map AND style -- so it asks in the spellings the model trains on."""
    from gliner2.inference.label_map import apply_label_map
    ref = ((cfg.get("eval") or {}).get("app_menus") or {}).get(name, name)
    menu = json.loads(_resolve_beside_config(ref, config_path, required=True).read_text(encoding="utf-8"))
    labels_cfg = load_labels_cfg(cfg, config_path)
    menu["schema"], _ = apply_label_map(menu["schema"], {c: labels_cfg[c] for c in LABEL_CATEGORIES if c in labels_cfg},
                                        labels_cfg.get("style"))
    return menu


def menu_split(cfg: Dict, config_path: str, mode: str, split: str):
    """(records, menus, report) to score one split under one menu mode.

    ``app:<name>`` reads the menu's OWN exhaustive corpora's split -- often train_only in the config, as
    sonnet55 is, so they are not in the config's val/test -- and projects their gold onto the menu.
    ``widened:K`` / ``corpus_full`` read the config's split (train_only excluded, exact duplicates dropped)
    and widen each document from its corpus pool."""
    bind_data_flags(cfg)
    from gliner2.training.eval_metrics import build_menus, parse_menu
    from gliner2.training.split_hygiene import _record_key
    d = cfg.get("data") or {}
    fns, passthrough = _category_fns(load_labels_cfg(cfg, config_path)), labels_passthrough(cfg)
    kind, arg = parse_menu(mode)
    app = load_app_menu(arg, cfg, config_path) if kind == "app" else None
    if app:
        files = [f"data/{c}.{split}.jsonl" for c in app["exhaustive_for"]]
        for f in files:
            if _fetch_if_missing(f) is ABSENT_SPLIT:
                raise SystemExit(f"[menu] {f}: the menu's exhaustive corpus has no {split} split")
    else:
        files = _dedupe_paths(_split_files(d.get("corpora") or [], split, set(d.get("train_only") or ()))
                              + _event_split(d.get("event_files") or {}, split), split)
    records, corpora, seen = [], [], set()
    for f in files:
        for rec in (read_transformed([f], fns, passthrough) if fns else _read_records([f])):
            k = _record_key(rec)
            if k not in seen:
                seen.add(k)
                records.append(rec)
                corpora.append(_corpus_of(f))
    pools = corpus_pools(cfg, config_path) if kind in ("widened", "corpus_full") else None
    return build_menus(records, corpora, mode, pools=pools, app=app)


def score_under_menu(model, cfg: Dict, config_path: str, mode: str, split: str, batch_size: int,
                     threshold: float, gd_kwargs: Dict) -> Dict:
    """One pass of ``split`` under menu ``mode``: the metrics, with what was scored and refused."""
    from gliner2.training.eval_metrics import compute_metrics
    from gliner2.training.trainer import ExtractorDataset
    records, menus, report = menu_split(cfg, config_path, mode, split)
    print(f"[menu] {mode} on {split}: scoring {report['scored']} records; refused {report['refused'] or 'none'}")
    metrics = compute_metrics(
        model,
        ExtractorDataset(records, shuffle=False, validate=False, expand_argument_coref=False),
        batch_size=batch_size,
        threshold=threshold,
        menus=menus,
        **gd_kwargs,
    ) or {}
    metrics["menu_report"] = report
    return metrics


def _selection_menu(cfg: Dict) -> str:
    """Match model-schema calibration unless selection explicitly requests gold."""
    ev = cfg.get("eval") or {}
    default = "model_schema" if ev.get("calibration_menu") == "model_schema" else "gold"
    mode = ev.get("selection_menu", default)
    if mode not in ("gold", "model_schema"):
        raise ValueError(f"eval.selection_menu must be gold or model_schema, got {mode!r}")
    return mode


def _needs_model_schema(cfg: Dict) -> bool:
    ev = cfg.get("eval") or {}
    return _selection_menu(cfg) == "model_schema" or (
        bool(ev.get("threshold_sweep")) and ev.get("calibration_menu") == "model_schema"
    )


def _selection_schema(cfg: Dict, model_config) -> Optional[Dict]:
    """Check the checkpoint menu before training, including calibration-only use."""
    from gliner2.training.eval_metrics import prepare_model_schema

    if not _needs_model_schema(cfg):
        return None
    schema = prepare_model_schema(model_config)
    if not schema:
        raise SystemExit("[menu] model_schema requires a non-empty checkpoint default_schema")
    metric = (cfg.get("training") or {}).get("metric_for_best", "")
    if metric.startswith("eval_event_") and not schema.get("events"):
        raise SystemExit(f"[menu] model_schema has no event types for {metric}")
    return schema if _selection_menu(cfg) == "model_schema" else None


def check_menus(cfg: Dict, config_path: str) -> None:
    """Refuse at STARTUP a menu setting that could only fail after training: an unknown mode, or an app
    menu whose file or exhaustive corpora are missing."""
    from gliner2.training.eval_metrics import parse_menu
    ev = cfg.get("eval") or {}
    print(f"[menu] eval.selection_menu: {_selection_menu(cfg)}")
    for key in ("menu", "calibration_menu"):
        mode = ev.get(key)
        if not mode:
            continue
        if key == "calibration_menu" and mode == "gold_menu":
            mode = "gold"
        kind, arg = parse_menu(mode)
        if kind == "model_schema" and key == "menu":
            raise SystemExit(
                "[menu] eval.menu=model_schema is not supported; use eval.model_schema: true "
                "(and eval.calibration_menu: model_schema for threshold calibration)."
            )
        if kind == "app":
            app = load_app_menu(arg, cfg, config_path)
            for c in app["exhaustive_for"]:
                for split in ("val", "test"):
                    if _fetch_if_missing(f"data/{c}.{split}.jsonl") is ABSENT_SPLIT:
                        raise SystemExit(f"[menu] eval.{key} {mode}: data/{c}.{split}.jsonl does not exist")
        print(f"[menu] eval.{key}: {mode}")


def calibrate_coref(best: Path, cfg: Dict, config_path: str, batch_size: int, decode: Dict) -> None:
    """Sweep the coreference merge threshold on the calibration val set (gated also on the control
    set) and write the choice into ``best/config.json`` (``gliner2.training.coref_calibration``)."""
    from gliner2 import AutoExtractor
    from gliner2.training import coref_calibration as CC
    from gliner2.training.eval_metrics import prepare_model_schema
    files, records, cfiles, control = coref_calibration_data(cfg, config_path)
    model = AutoExtractor.from_pretrained(str(best))
    menu, menus = (cfg.get("eval") or {}).get("calibration_menu") or "gold", None
    if menu.startswith("app:"):
        # MENU_SPEC.md: calibrate under the application's menu, on the corpora it is exhaustive for.
        records, menus, report = menu_split(cfg, config_path, menu, "val")
        files = [f"{menu} ({report['scored']} records)"]
    elif menu == "model_schema":
        schema = prepare_model_schema(model.config)
        if not schema:
            raise SystemExit("[coref sweep] eval.calibration_menu=model_schema requires non-empty default_schema")
        menus = [schema] * len(records)
    print(f"\n[coref sweep] {best} over {len(records)} records from {files}, control {len(control)} from "
          f"{cfiles}, grid {CC.COREF_THRESHOLD_GRID}, calibration menu {menu}")
    rows = CC.sweep(model, records, decode, batch_size=batch_size,
                    control=control or None, menus=menus)
    CC.write(best, rows, *CC.choose(rows), source=files, control=cfiles)


def merge_shipped(best: Path) -> bool:
    """True when best/config.json decodes with the coreference merge on."""
    bh = json.loads((Path(best) / "config.json").read_text(encoding="utf-8")).get("boundary_head") or {}
    return bh.get("record_merge_coreferent", "off") not in ("off", False, None)


def _check_ace_coref(model, mode: str) -> None:
    """Check the live warm start after applying the document arm's overrides."""
    settings = model.boundary_settings
    if (not settings.record_coref_link or settings.record_coref_link_weight <= 0
            or settings.record_merge_coreferent != "link"):
        raise ValueError("ACE document gold requires TriggerLink training and link decoding")
    weight = settings.entity_coref_link_weight
    threshold = settings.entity_coref_threshold
    if mode == "enable":
        if getattr(model, "mention_link", None) is None or weight <= 0 or threshold is None:
            raise ValueError("ACE enable requires MentionLink, a positive loss weight and a decode threshold")
    elif weight != 0 or threshold is not None:
        raise ValueError("ACE ignore requires MentionLink loss and decoding to be disabled")
    print(f"[ACE document] TriggerLink=link MentionLink={mode} weight={weight} threshold={threshold}")


def _read_records(paths: List[str]) -> List[Dict]:
    """Read JSONL records. With ``data.office_ace``, office ACE side lists become GLiNER2 spans first."""
    from collections import Counter
    from gliner2.training.ace_document import require_ace_document

    adapt = None
    if _OFFICE_ACE:
        import sys as _sys
        data_dir = str(Path(__file__).resolve().parents[1] / "data")
        if data_dir not in _sys.path:
            _sys.path.insert(0, data_dir)
        from adapt_ace2005_office import adapt_record
        adapt = adapt_record
    records: List[Dict] = []
    for p in paths:
        stats: Counter = Counter()
        adapted = 0
        seen = 0
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                seen += 1
                if _ACE_DOCUMENT:
                    require_ace_document(rec, f"{p}:{seen}")
                if adapt is not None and isinstance(rec, dict) and _is_office_ace(rec):
                    rec = adapt(rec, stats)
                    adapted += 1
                records.append(rec)
        if _OFFICE_ACE:
            print(
                f"[office_ace] {p}: records={seen} adapted={adapted} "
                f"event_facts={stats['event_facts']} clusters={stats['clusters_in']} "
                f"coref_mentions={stats['coref_mentions']}"
            )
    return records


def _detect_lang(text: str) -> str:
    """Return 3-char ISO 639-2 code for text using lumi_language_id + langcodes."""
    from lumi_language_id import detect_language as _lid
    import langcodes
    lang2, _ = _lid(text)
    return langcodes.Language.get(lang2).to_alpha3()


def _annotate_languages(records: List[Dict]) -> List[Dict]:
    """Stamp each record dict with '_lang' (ISO 639-2) in-place; returns the list."""
    need = [rec for rec in records if "_lang" not in rec]
    if not need:
        return records
    print("[lang] Detecting language for each sample (this may take a moment)...")
    for rec in need:
        text = rec.get("input") or rec.get("text") or ""
        rec["_lang"] = _detect_lang(text.strip()) if text.strip() else "und"
    return records


"""Boundary-head keys that are baked into the saved weights. Overriding one on
the ``pretrained`` path cannot work -- the modules are already built -- so we
refuse rather than apply half of it."""
_STRUCTURAL_BOUNDARY_KEYS = frozenset({
    "enable_records", "enable_relations", "boundary_dim", "pair_dim",
    "boundary_refinement_layers", "boundary_ffn_multiplier",
    # `candidate_pool` WAS HERE AND DID NOT BELONG. It sat in this hand-written
    # first group, above the "Measured 2026-09-05" block -- i.e. it was assumed
    # structural and never checked. Measured 2026-09-17 by building the head both
    # ways: 340 tensors under `per_query`, 340 under `shared`, ZERO added, ZERO
    # removed, ZERO reshaped. model.py:246 builds `shared_pool_builder`
    # UNCONDITIONALLY and says so -- "present for checkpoint transparency even
    # while the default per-query path is selected". The flag selects a forward
    # path at runtime; it sizes nothing.
    #
    # The cost of the mistake: a three-arm candidate_pool A/B on 2026-09-17 had
    # both treatment arms refused at startup by this guard, leaving a control that
    # re-measured the baseline. The guard was doing its job on a key that should
    # never have been in its list.
    #
    # ONE REAL COMBINATION IS NOW REACHABLE and is not defended against here: a
    # config using BOTH `compile: true` (a `from_pretrained` load kwarg) AND a
    # candidate_pool override gets the shared modules UNCOMPILED, because
    # model.py:1407 decides what to compile from the CHECKPOINT's setting inside
    # `from_pretrained`, which runs before these overrides. Correctness is
    # unaffected; throughput and any samples/s comparison are not. No config in
    # the tree sets `compile`.
    "multihead_pair_compat_heads", "relation_heads_per_type",
    "relation_tails_per_type", "directional_relation_states",
    "relation_biaffine_content",
    # Measured 2026-09-05 by diffing state_dict keys across each flag: these eight
    # ADD OR REMOVE parameter tensors and were unguarded. Unguarded is worse than
    # refusing, because the override still lands on `model.config` and is SAVED --
    # so the run trains the checkpoint's architecture while writing a config that
    # describes a different one, and the next `from_pretrained` builds the modules
    # the config asks for and dies on a state-dict mismatch. It poisons the
    # checkpoint rather than the run. `from_pretrained` already names most of these
    # in its own load error (models/boundary/model.py); that list and this set had
    # drifted apart.
    "enable_abstention", "enable_count_head", "enable_span_content",
    "boundary_attention_layers", "candidate_attention_layers",
    "query_attention_layers", "endpoint_difference_features",
    "query_conditioned_inside_weight",
    # Adds event_proposer + event_pair_scorer (28 tensors, measured 2026-10-21); a warm start onto a checkpoint
    # built without it has no weights for them.
    "separate_event_scorer",
    # record_link_geom_dim: measured 2026-10-22 by building the head both ways -- 4 tensors reshaped
    # (geom.weight/bias, geom_q.weight/bias), none added or removed; the junction term is 0 at init either way.
    "record_link_geom_dim",
    # coref_link_distance: "mlp" replaces dist.{weight,bias} with dist.0.* / dist.2.* (new names, new shapes).
    "coref_link_distance", "coref_link_distance_dim",
    # A key diff cannot see a flag that RESIZES an always-built module -- the
    # tensor names are identical and only the shapes move. Re-measured comparing
    # shapes: these three. `record_dim` and `record_instance_queries` are named
    # nowhere in the loader's error either, so they would have failed a warm start
    # with a bare shape-mismatch traceback.
    "enable_rotary_endpoints", "record_dim", "record_instance_queries",
    # The remainder of what `from_pretrained` itself declares incompatible. The
    # guard is now a superset of that list: whatever the loader refuses to LOAD,
    # the trainer refuses to SAVE.
    "candidate_attention_heads", "pool_boundary_top_k", "pool_size",
})

# The record gate's operating point joins the eval-time set on the same test as
# abstention_threshold: it adds and removes no tensors and is read at decode. It takes
# THREE keys, not one, and all three are load-bearing:
#   record_anchor_threshold          the value
#   record_anchor_threshold_wins     without it the record gate is the SPAN gate and
#                                    the value changes nothing (traced 2026-09-29)
#   record_anchor_proposal_threshold validate_boundary_head enforces proposal <= anchor,
#                                    so any anchor below the 0.2 default is REFUSED
# Anything not in this tuple is filtered out two lines down in silence, which is how a
# decorative override happens.
_EVAL_TIME_BOUNDARY_KEYS = ("decode_mode", "joint_beam_width", "abstention_threshold",
                            "record_anchor_threshold", "record_anchor_threshold_wins",
                            "record_anchor_proposal_threshold",
                            # The ARGUMENT gate (TODO 22): sizes nothing. `record_field_max_tokens`
                            # caps non-anchor candidate token width in both `forward_group` and
                            # `decode_group`; `record_field_min_pair_logit` filters in both
                            # `decode_group` and the training field pool.
                            "record_field_threshold", "record_field_threshold_wins",
                            "record_field_max_tokens", "record_field_min_pair_logit",
                            "record_merge_coreferent", "record_coref_link_threshold",
                            "record_within_instance_role_exclusive",
                            "record_role_seed_from_entities",
                            "record_role_entity_seed_min_logit",
                            "record_role_entity_seed_top_k",
                            "entity_coref_threshold",
                            "record_argument_coref_match", "record_argument_coref_copy",
                            "record_argument_coref_min_score", "record_argument_coref_boost",
                            "record_argument_coref_emit", "record_argument_coref_pool",
                            "record_argument_coref_canonical", "entity_coref_candidates",
                            # PROPOSAL WIDTH is an operating point: it adds and removes no
                            # tensors and is read at decode. It is also the binding
                            # constraint on long documents -- gold coverage at a 4096
                            # window is 8.1% at the shipped 16/16/128 and 18.7% at
                            # 128/128/384 with boundary_top_k_alpha on, measured with
                            # ProposalStats.gold_hit_without_injection. `candidate_budget`
                            # must stay <= training_candidate_budget and
                            # validate_boundary_head enforces that, so decoding wider than
                            # the model trained is refused rather than silently allowed.
                            "candidate_budget", "start_top_k", "end_top_k",
                            "boundary_top_k_alpha", "boundary_top_k_max",
                            "max_span_width", "proposal_max_span_width")



def _apply_boundary_head_overrides(model, overrides: Dict) -> None:
    """Apply a config's ``model.boundary_head`` block to an already-loaded model.

    ``from_pretrained`` builds ``boundary_settings`` from the CHECKPOINT's config
    inside ``__init__``, so the plain ``setattr(model.config, ...)`` the other
    overrides use lands too late and is silently dropped -- the model keeps the
    checkpoint's values. Measured: a config setting
    ``boundary_head.task_loss_weights`` produced ``task_loss_weights=None`` on the
    built model, i.e. a treatment arm that is a silent duplicate of its control.

    Loss-related keys are merged and ``boundary_settings`` is rebuilt. Structural
    keys raise, because the modules they size were already constructed.
    """
    from gliner2.configuration import BoundaryHeadSettings, validate_boundary_head

    current = dict(getattr(model.config, "boundary_head", None) or {})
    conflicting = sorted(
        k for k, v in overrides.items()
        if k in _STRUCTURAL_BOUNDARY_KEYS and current.get(k) != v
    )
    if conflicting:
        raise SystemExit(
            f"[config] boundary_head keys {conflicting} are structural and cannot be "
            f"overridden on the `pretrained` path -- the checkpoint's modules are "
            f"already built. Retrain from `encoder:`, or drop these keys."
        )
    current.update(overrides)
    model.config.boundary_head = current
    settings = BoundaryHeadSettings(**validate_boundary_head(current))
    model.boundary_settings = settings

    # The HEAD holds its own reference to a settings object, built in its __init__
    # from the checkpoint's config. Rebuilding only `model.boundary_settings` left
    # every knob the head reads through `self.settings` -- boundary_negative_weight,
    # the soft_iou/rerank/proposal/count weights, negative_query_ratio,
    # task_loss_weight_scope -- silently at its checkpoint value. Measured: a config
    # setting task_loss_weight_scope="all" produced scope="all" on the model and
    # "span" on the head, i.e. a treatment arm inert in exactly the way dfaaa2a was
    # meant to end.
    head = getattr(model, "boundary_head", None)
    if head is not None:
        head.settings = settings
        # Two values are COPIED at construction rather than read live, so assigning
        # settings does not move them.
        head.hard_negatives_per_positive = settings.hard_negatives_per_positive
        head.minimum_hard_negatives = settings.minimum_hard_negatives
        # A third, found 2026-09-05. `use_inside_evidence` adds no parameters, so it
        # is exactly the kind of behavioural knob this function exists to support --
        # but it is copied into TWO places at construction (the head, and the pair
        # scorer it is passed to as a constructor argument) and BOTH are what the
        # forward pass reads. Measured on fastino/gliner2.5-multi-v1: overriding it
        # to False left config and settings at False and both readers at True, i.e.
        # a treatment arm identical to its control, reported as applied.
        head.use_inside_evidence = settings.use_inside_evidence
        head.pair_scorer.use_inside_evidence = settings.use_inside_evidence
        if hasattr(head, "_sync_candidate_pool_grad"):
            head._sync_candidate_pool_grad()

    # THE JUNCTION ADDS PARAMETERS, so a checkpoint saved without it cannot simply be loaded into a
    # model built with it (strict load). On a warm start the loaded head gets the junction ADDED here,
    # zero-initialised -- scores unchanged at step 0 -- and before the trainer builds its optimizer.
    decoder = getattr(model, "record_decoder", None)
    if decoder is not None:
        decoder.max_field_tokens = settings.record_field_max_tokens
        # Train/decode symmetry for the argument veto: the resolved setting
        # (default -10.0) floors the training field pool the same way decode_group
        # floors decode. Eval overrides copy the same floor in
        # `resync_derived_settings`.
        floor = float(settings.record_field_min_pair_logit)
        if floor > float("-inf"):
            decoder.field_min_pair_logit = floor
    if decoder is not None and settings.record_link_mode == "junction":
        decoder.enable_link()
    if decoder is not None and settings.record_link_structural_geom:
        decoder.enable_link_structural_geom()
    if decoder is not None and settings.record_link_between_context:
        decoder.enable_link_between_context(settings.record_span_content_dim)
    if decoder is not None and settings.record_candidate_span_content:
        decoder.enable_candidate_span_content(settings.record_span_content_dim)
    # Same for the coreference link (COREFERENT_LINK_SPEC.md): added on a warm start, initialised from
    # inst_proj, before the optimizer exists. Nothing else reads it, so every other score is unchanged.
    if decoder is not None and settings.record_coref_link:
        decoder.enable_coref_link()
    if decoder is not None and settings.coref_link_sentence_feature:
        decoder.enable_coref_sentence_feature()
    if decoder is not None and settings.record_cluster_context:
        decoder.enable_cluster_context()
    if decoder is not None and settings.record_role_entity_compat:
        decoder.enable_role_entity_compat()
    if settings.entity_coref_link:
        model.enable_mention_link()
    rel_gen = getattr(model, "relation_pair_generator", None)
    if rel_gen is not None:
        from gliner2.models.boundary.relations import RelationProposalSettings
        rel_gen.settings = RelationProposalSettings(
            heads_per_relation=settings.relation_heads_per_type,
            tails_per_relation=settings.relation_tails_per_type,
            pair_cap=settings.relation_pair_cap,
            argument_threshold=settings.relation_argument_proposal_threshold,
        )
    if hasattr(model, "modules"):
        from gliner2.models.boundary.model import resync_derived_settings
        resync_derived_settings(model, settings)


def _auto_negative_pools(cfg: dict, config_path, output_dir: str) -> str:
    """Derive the negative-label pools from THIS config's corpora, and refuse gaps.

    `negative_pools: auto` instead of a committed JSON. The static file is keyed by corpus
    name and silently omits anything added since it was generated: option 4's derived corpus
    `cmnee_roles_ner` was absent from it, so `_candidates` matched no pool and 300 of 300 of
    its records were skipped as `no_candidate`. The arm trained on pure positive entity
    supervision and over-proposed -- entity FP +18,373 against COR +12,365 -- and the A/B was
    read as a refutation of the idea rather than of the regime.

    Every corpus the config trains on must end up with an entry, or the run refuses to start:
    a silently absent pool is the failure this replaces.
    """
    import importlib.util
    from pathlib import Path as _Path

    spec = importlib.util.spec_from_file_location(
        "_gliner2_pool_builder",
        _Path(__file__).resolve().parents[1] / "data" / "build_negative_pools.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # FETCH BEFORE DERIVING. A fresh box has no data/ -- train.py pulls each corpus when it
    # builds the datasets, which is AFTER this point, so deriving here saw every train file
    # as absent and the gate below refused two boxes on 2026-09-20. Restoring first is the
    # same step bootstrap_box.sh runs when it is given CFG, via the same tool, so there is no
    # second copy of the fetch logic to drift.
    want = {p for p in mod._corpus_train_paths(cfg).values() if not _Path(p).is_file()}
    if want:
        print(f"[negatives] {len(want)} train file(s) absent locally; restoring before deriving pools")
        import subprocess
        subprocess.run([sys.executable, "tools/data/restore_from_hf.py", "--config", str(config_path)],
                       check=False)

    pools = mod.build_pools(cfg, _Path(config_path))
    wanted = set(mod._corpus_train_paths(cfg))
    missing = sorted(wanted - set(pools))
    if missing:
        raise SystemExit(
            f"[negatives] auto pools could not be derived for {missing} -- their train files "
            f"are missing. Every corpus in the mix must have a pool or its records silently "
            f"receive no negatives. Refusing to start."
        )

    out = _Path(output_dir) / "negative_pools.auto.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"config": str(config_path), "pools": pools},
                              ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[negatives] derived pools for {len(pools)} corpora -> {out}")
    for name, info in sorted(pools.items()):
        dims = [d for d, v in info["annotates"].items() if v]
        note = ""
        if info.get("partial"):
            note = f"  PARTIAL on {','.join(info['partial'])}: RECEIVES NO NEGATIVES there"
        print(f"[negatives]   {name:24s} can draw from: {dims or 'NOTHING'}"
              f"  (entities={len(info['entities'])}, events={len(info['events'])}){note}")
    return str(out)


def _seed_model_init(cfg: Dict) -> int:
    """Seed torch with the config's training seed BEFORE the model is built, and return it.

    The trainer seeds in _setup_seed, which runs after train.py has built the model, so every head
    initialisation used to be a fresh random draw: `seed` covered data order and training steps but never the
    starting weights, and no run's init could be reproduced (measured 2026-10-21: two builds of one config gave
    pair_scorer.query_gate sums 1.3157 and -0.0729)."""
    import torch

    from gliner2.training.trainer import TrainingConfig
    seed = int((cfg.get("training") or {}).get("seed", TrainingConfig.seed))
    torch.manual_seed(seed)
    return seed


def _build_model(model_cfg: Dict):
    """Build the model from the ``model`` config section.

    ``pretrained`` loads a saved checkpoint (continue/fine-tune its trained heads
    via ``from_pretrained``); ``encoder`` bootstraps fresh heads on a raw HF
    encoder via ``from_encoder``. Exactly one must be set.

    ``architecture`` selects the head stack (``"span"`` default, ``"boundary"``
    for the boundary head). Both paths dispatch through ``AutoExtractor``: on the
    ``pretrained`` path a declared ``architecture`` is passed through, so a config
    asking for ``boundary`` against a span checkpoint fails loudly instead of
    silently training the wrong architecture.

    On the ``pretrained`` path, ``map_location`` / ``quantize`` / ``compile`` go
    to ``from_pretrained``. ``word_splitter``, when the yaml sets it, is applied
    to the processor and stored on the config so eval reload uses the same
    splitter. A checkpoint with no stored field stays whitespace. Any remaining
    keys (e.g. ``struct_loss``) override the loaded ``model.config`` -- use only
    loss-related overrides, not structural ones like ``max_width`` that are
    baked into the saved weights.
    """
    model_cfg = dict(model_cfg)
    architecture = model_cfg.pop("architecture", None)
    pretrained = model_cfg.pop("pretrained", None)
    if pretrained is not None:
        load_kwargs = {k: model_cfg.pop(k) for k in ("map_location", "quantize", "compile") if k in model_cfg}
        if architecture is not None:
            load_kwargs["architecture"] = architecture
        model = AutoExtractor.from_pretrained(pretrained, **load_kwargs)
        for key, value in model_cfg.items():
            if key == "boundary_head":
                continue                      # needs more than setattr; see below
            setattr(model.config, key, value)
            if key == "strip_bare_space_subword" and hasattr(model, "processor"):
                model.processor.strip_bare_space_subword = bool(value)
        if "word_splitter" in model_cfg and hasattr(model, "set_word_splitter"):
            # setattr lands after the processor is built, so the yaml spec
            # would sit on config and never cut a token. Apply it here.
            model.set_word_splitter(model_cfg["word_splitter"])
        if "boundary_head" in model_cfg:
            _apply_boundary_head_overrides(model, model_cfg["boundary_head"])
        _sync_training_pair_logit_floor(model)
        return model
    encoder = model_cfg.pop("encoder")
    model = AutoExtractor.from_encoder(
        encoder, architecture=architecture or "span", **model_cfg
    )
    _sync_training_pair_logit_floor(model)
    return model


def _sync_training_pair_logit_floor(model) -> None:
    """Copy the resolved decode floor onto the training field pool.

    ``from_pretrained`` leaves ``record_decoder.field_min_pair_logit`` at
    ``-inf``. Decode reads ``boundary_settings.record_field_min_pair_logit``
    (default ``-10.0``). A pretrained YAML that omits ``boundary_head`` never
    enters ``_apply_boundary_head_overrides``, so this copy has to run on
    every warm start.
    """
    decoder = getattr(model, "record_decoder", None)
    settings = getattr(model, "boundary_settings", None)
    if decoder is None or settings is None:
        return
    floor = float(settings.record_field_min_pair_logit)
    if floor > float("-inf"):
        decoder.field_min_pair_logit = floor


def abstention_configs(config: TrainingConfig, phase: Dict) -> Tuple[TrainingConfig, TrainingConfig]:
    """(main, abstention phase) configs for ``training.abstention_phase: {epochs: N, main_dose: D}``.

    The main phase is the config with every negatives dose set to ``main_dose`` (default 1), writing to
    ``<output_dir>/main``.
    The abstention phase runs ``epochs`` (default 1) at the configured dose from the main phase's best,
    writing to ``output_dir`` itself, so ``best/`` -- what the blind test scores and the box pushes -- is
    the phase's. With epochs > 1 the phase selects its best on ``metric_for_best`` like any run.
    """
    if config.negative_labels_schedule:
        raise SystemExit("[abstention] abstention_phase and negative_labels_schedule both set the dose; use one")
    if not config.negative_labels_per_dim:
        raise SystemExit("[abstention] abstention_phase needs negative_labels_per_dim (the phase's dose)")
    main = copy.copy(config)
    main.output_dir = str(Path(config.output_dir) / "main")
    main.negative_labels_per_dim = {dim: int(phase.get("main_dose", 1)) for dim in config.negative_labels_per_dim}
    after = copy.copy(config)
    after.num_epochs = int(phase.get("epochs", 1))
    return main, after


def _collect_lang_codes(data) -> set:
    """Collect unique ISO 639-2 _lang codes from training records.

    Accepts a list of file-path strings (JSONL) or already-materialised dicts.
    Skips undetermined ('und') and missing values.
    """
    codes: set = set()
    for item in data:
        if isinstance(item, str):
            try:
                with open(item, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            lang = json.loads(line).get("_lang")
                            if lang and lang != "und":
                                codes.add(lang)
                        except (json.JSONDecodeError, AttributeError):
                            pass
            except OSError:
                pass
        elif isinstance(item, dict):
            lang = item.get("_lang")
            if lang and lang != "und":
                codes.add(lang)
    return codes


def _print_stopword_report(codes: list, yaml_path) -> None:
    """Print a per-language table: code, name, word count, source."""
    try:
        import langcodes
        import stopwordsiso
    except ImportError:
        print(f"[stopwords] {len(codes)} languages: {', '.join(codes)}")
        return

    yaml_data: dict = {}
    if yaml_path and yaml_path.exists():
        with open(yaml_path, encoding="utf-8") as fh:
            yaml_data = yaml.safe_load(fh) or {}

    print(f"\n[stopwords] Building stopword set from {len(codes)} languages:")
    print(f"  {'Code':<6}  {'Language':<30}  {'Words':>5}  Source")
    print(f"  {'-'*6}  {'-'*30}  {'-'*5}  {'-'*20}")

    total = 0
    for code in codes:
        try:
            lang = langcodes.Language.get(code)
            alpha2 = lang.language
        except Exception:
            print(f"  {code:<6}  {'(unknown)':<30}  {'0':>5}  none")
            continue

        try:
            name = lang.display_name("en") or code
        except Exception:
            name = code

        iso_words: set = set(stopwordsiso.stopwords(alpha2)) if stopwordsiso.has_lang(alpha2) else set()
        yaml_words: set = set(str(w) for w in (yaml_data.get(code) or []))
        n = len(iso_words | yaml_words)
        total += n

        if iso_words and yaml_words:
            source = "stopwordsiso + yaml"
        elif iso_words:
            source = "stopwordsiso"
        elif yaml_words:
            source = "yaml"
        else:
            source = "none"

        print(f"  {code:<6}  {name:<30}  {n:>5}  {source}")

    print(f"  {'':6}  {'':30}  {'-----':>5}")
    print(f"  {'total':<6}  {'':30}  {total:>5}\n")


def _build_eval_stopwords(eval_cfg: Dict, config_path: str, corpus_data=None):
    """Build the stopword set for eval, augmented from training corpus _lang codes.

    Unions ``eval.stopword_languages`` (config list) with language codes found
    in corpus_data records (via ``_lang`` field). Falls back to the English-only
    default when neither source produces any codes.
    """
    from gliner2.training.metrics import _DEFAULT_STOPWORDS

    config_codes: set = set(eval_cfg.get("stopword_languages") or [])

    detected_codes: set = set()
    if corpus_data:
        detected_codes = _collect_lang_codes(corpus_data)
        if detected_codes:
            print(f"[stopwords] Detected {len(detected_codes)} language codes in corpus")

    lang_codes = sorted(config_codes | detected_codes)

    if not lang_codes:
        return _DEFAULT_STOPWORDS

    from gliner2.training.stopwords import build_stopwords

    yaml_name = eval_cfg.get("stopword_yaml", "stopwords.yaml")
    extra = _resolve_beside_config(yaml_name, config_path, required=False)

    _print_stopword_report(lang_codes, extra)

    return build_stopwords(lang_codes, extra_yaml=extra)


def _print_blind_test(metrics: Dict) -> None:
    """Print the detailed blind-test report followed by a compact micro summary."""
    from gliner2.training.metrics import _print_micro_report

    if not metrics:
        return

    print("\n===== Blind test metrics =====")
    for key in sorted(metrics):
        val = metrics[key]
        if isinstance(val, float):
            print(f"  {key}: {val:.4f}")
        elif isinstance(val, int):
            print(f"  {key}: {val}")

    for category in ("entity", "relation", "classification", "event_type",
                     "event_trigger", "event_argument", "event"):
        for regime in ("strict", "relaxed"):
            report_key = f"eval_{category}_{regime}_classification_report"
            if report_key in metrics:
                print(f"\n--- {category} {regime} classification report ---")
                print(metrics[report_key])

    print("\n===== Blind test summary =====")
    _print_micro_report(metrics)


# Below this, a per-language bucket is a language-ID artefact rather than a language;
# see the note in _blind_test_by_language. Module-level so a caller (or a test with
# small fixtures) can set it.
MIN_LANG_RECORDS = 25


def language_groups(records: List[Dict]) -> Tuple[Dict[str, List[Dict]], Dict[str, int]]:
    """({language: records}, {folded language: count}) as the blind test buckets them.

    A tiny bucket is a language-ID artefact, not a language. Measured 2026-09-06 on
    stage1-docee-3lang: ONE record of docee_zh -- 516 Han characters, zero Hangul --
    was called `kor` at confidence 0.598, and got its own report reading
    "entity F1 0.0000", which looks like a model that fails at Korean rather than a
    misdetection on a corpus with no Korean in it. An F1 over one record is noise
    whatever the label says.

    Folded, not dropped: the records stay in the combined pass, and the languages that
    were folded are NAMED, so a genuinely rare language shows up as something to look
    at rather than vanishing.
    """
    from collections import defaultdict
    _annotate_languages(records)
    by_lang: Dict[str, List[Dict]] = defaultdict(list)
    for rec in records:
        by_lang[rec.get("_lang", "und")].append(rec)
    tiny = {lg: len(rs) for lg, rs in by_lang.items() if len(rs) < MIN_LANG_RECORDS}
    if tiny:
        for lg in tiny:
            del by_lang[lg]
        detail = ", ".join(f"{lg}={n}" for lg, n in sorted(tiny.items()))
        print(f"[blind test] not reporting per-language for buckets under "
              f"{MIN_LANG_RECORDS} records: {detail} "
              f"(still scored in the combined pass)")
    return dict(by_lang), tiny


def by_language_block(per_lang: Dict[str, Dict], tiny: Dict[str, int]) -> Dict:
    """The ``by_language`` keys of test_metrics.json.

    KEEP the per-language numbers. eval_by_language doubles the cost of the blind test
    -- everything is scored once overall and again per language -- and until now the
    second pass bought stdout only: the per-language dicts were printed and dropped, so
    nothing downstream (test_metrics.json, the model card) ever saw them.

    Compact projection, not the raw dicts: each language's metrics carry a full
    per-class `classification_report` string, and embedding those would multiply the
    size of test_metrics.json for numbers nobody reads there.
    """
    out = {"by_language": {lang: {k: v for k, v in m.items()
                                  if k.startswith("eval_") and not k.endswith("classification_report")}
                           for lang, m in per_lang.items()}}
    if tiny:
        out["by_language_folded"] = tiny
    return out


def _blind_test_by_language(
    best: Path,
    test_data,
    eval_bs: int,
    eval_thr: float,
    chunk_size: int = None,
    chunk_overlap: int = 128,
    global_decode: bool = False,
    global_decode_config=None,
    boundary_overrides: Dict = None,
    full_menu=None,
    menu_negatives: int = 20,
) -> Dict:
    """Run the blind test per language then over all data; return aggregate metrics.
    ``full_menu`` adds the ``eval_fullmenu_*`` pass to each, as ``evaluate_checkpoint`` does."""
    from gliner2.training.eval_metrics import add_full_menu, load_with_overrides
    from gliner2.training.metrics import compute_metrics, _print_micro_report
    from gliner2.training.trainer import ExtractorDataset

    # Materialise file paths to dicts so we can annotate and filter.
    if test_data and isinstance(test_data[0], str):
        test_data = _read_records(test_data)

    gd = dict(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        global_decode=global_decode, global_decode_config=global_decode_config,
    )
    by_lang, tiny = language_groups(test_data)

    print(f"\n[blind test] Loading {best} for per-language evaluation...")
    model = load_with_overrides(best, boundary_overrides)

    per_lang: Dict[str, Dict] = {}
    for lang in sorted(by_lang):
        subset = by_lang[lang]
        print(f"\n[blind test] Processing language: {lang}  ({len(subset)} samples)")
        ds = ExtractorDataset(subset, shuffle=False, validate=False, expand_argument_coref=False)
        lang_metrics = compute_metrics(model, ds, batch_size=eval_bs, threshold=eval_thr, **gd) or {}
        add_full_menu(lang_metrics, model, ds, full_menu, menu_negatives, batch_size=eval_bs, threshold=eval_thr, **gd)
        per_lang[lang] = lang_metrics
        _print_blind_test(lang_metrics)

    print(f"\n[blind test] All languages combined ({len(test_data)} samples)")
    ds_all = ExtractorDataset(test_data, shuffle=False, validate=False, expand_argument_coref=False)
    all_metrics = compute_metrics(model, ds_all, batch_size=eval_bs, threshold=eval_thr, **gd) or {}
    add_full_menu(all_metrics, model, ds_all, full_menu, menu_negatives, batch_size=eval_bs, threshold=eval_thr, **gd)
    _print_blind_test(all_metrics)

    print("\n===== Blind test summary by language =====")
    for lang in sorted(per_lang):
        _print_micro_report(per_lang[lang], label=lang)
    _print_micro_report(all_metrics, label="all")

    all_metrics.update(by_language_block(per_lang, tiny))
    return all_metrics


def _parse_eval_settings(cfg: Dict, config_path: str, corpus_data, overrides: Dict = None) -> Dict:
    """Resolve the ``eval:`` block into inference settings, applying any CLI
    ``overrides`` (threshold / chunk_size / chunk_overlap / global_decode).
    Shared by training's end-of-run blind test and the standalone eval CLI."""
    overrides = overrides or {}
    eval_cfg = cfg.get("eval") or {}
    chunk_explicit = "chunk_size" in overrides

    # ONE WINDOW EVERYWHERE. Training, eval, blind test and inference all read the
    # model's configured sliding-window SIZE, taken from `training.max_len` rather than a
    # constant so it cannot drift from the model it measures. An eval reading a different
    # width measures a regime the model never ships in. Before this, eval defaulted to
    # WHOLE-DOCUMENT, so no published event number was read at the model's own window --
    # numbers produced after this change are NOT comparable with those before it.
    #
    # THE OVERLAP IS PROVISIONAL, NOT SETTLED. The training STRIDE is a training device
    # and does not belong here. But the inference OVERLAP is a different thing wearing the
    # same name: it buys boundary coverage, and it does NOT double-count, because
    # `compute_metrics` scores through `model.batch_extract_long` (eval_metrics.py:225) --
    # literally the inference path, whose merge concatenates and DEDUPES. So 0 is one arm
    # of an open experiment, not an answer. Our own corpora cannot settle it (median
    # 406-596 tokens, ~1% over the window); `cc_news_long` can (median 9,697 tokens, 100%
    # multi-window, 4.1% of gold within ~128 tokens of a cut).
    default_window = (cfg.get("training") or {}).get("max_len")
    chunk_size = overrides.get("chunk_size", eval_cfg.get("chunk_size", default_window))
    chunk_overlap = overrides.get("chunk_overlap", eval_cfg.get("chunk_overlap", 0))
    gd_raw = overrides.get("global_decode", eval_cfg.get("global_decode", False))
    global_decode = bool(gd_raw)
    global_decode_config = None
    if isinstance(gd_raw, dict):
        from gliner2.inference.global_decode import GlobalDecodeConfig
        gd_params = {**gd_raw}
        if "single_filler_roles" in gd_params:
            gd_params["single_filler_roles"] = frozenset(gd_params["single_filler_roles"])
        global_decode_config = GlobalDecodeConfig(**gd_params)
    # Kept for the case where `training.max_len` is itself absent: global_decode cannot
    # run whole-document. The general default above now covers every other path.
    if global_decode and chunk_size is None and not chunk_explicit:
        chunk_size = (cfg.get("training") or {}).get("max_len", 384)

    by_language = eval_cfg.get("eval_by_language", False)
    if by_language:
        # FAIL NOW, NOT IN FOUR HOURS. `_detect_lang` imports lumi_language_id lazily at
        # BLIND-TEST time, so a box without it trains to completion and then dies with
        # ModuleNotFoundError, taking the measurement with it. That cost a 3h34m stage-1
        # run on 2026-09-06: the model pushed, the blind test did not exist.
        import importlib.util
        missing = [m for m in ("lumi_language_id", "langcodes")
                   if importlib.util.find_spec(m) is None]
        if missing:
            raise SystemExit(
                f"[eval] eval_by_language needs {', '.join(missing)}, which is not "
                f"installed. Install it or set `eval.eval_by_language: false`. Failing "
                f"now rather than after training.")

    raw_min_logit = overrides.get(
        "calibrate_min_field_pair_logit",
        eval_cfg.get("calibrate_min_field_pair_logit"),
    )
    cal_min_logit: Optional[List[float]] = None
    if raw_min_logit:
        import math as _math
        if not isinstance(raw_min_logit, (list, tuple)):
            raise ValueError(
                f"eval.calibrate_min_field_pair_logit must be a list of floats, got {raw_min_logit!r}"
            )
        cal_min_logit = [float(x) for x in raw_min_logit]
        if any(not _math.isfinite(x) for x in cal_min_logit):
            raise ValueError(
                f"eval.calibrate_min_field_pair_logit values must be finite, got {cal_min_logit!r}"
            )

    raw_arg_sweep = overrides.get(
        "event_argument_threshold_sweep",
        eval_cfg.get("event_argument_threshold_sweep"),
    )
    arg_threshold_sweep: Optional[List[float]] = None
    if raw_arg_sweep is not None and raw_arg_sweep is not False:
        import math as _math
        if not isinstance(raw_arg_sweep, (list, tuple)) or not raw_arg_sweep:
            raise ValueError(
                f"eval.event_argument_threshold_sweep must be a non-empty list of floats, got {raw_arg_sweep!r}"
            )
        arg_threshold_sweep = [float(x) for x in raw_arg_sweep]
        if any((not _math.isfinite(x)) or x <= 0.0 or x >= 1.0 for x in arg_threshold_sweep):
            raise ValueError(
                f"eval.event_argument_threshold_sweep values must be finite floats in (0, 1), got {arg_threshold_sweep!r}"
            )

    return {
        "batch_size": overrides.get("batch_size", eval_cfg.get("batch_size", 8)),
        "threshold": overrides.get("threshold", eval_cfg.get("threshold", 0.5)),
        "by_language": by_language,
        "threshold_sweep": eval_cfg.get("threshold_sweep"),
        "event_argument_threshold_sweep": arg_threshold_sweep,
        # Score the blind test once more at one threshold per decode head (picked on val by the sweep),
        # BESIDE the global-threshold keys. Costs one extra test decode per distinct pick.
        "threshold_per_head": bool(eval_cfg.get("threshold_per_head", True)),
        "metric_sweep": eval_cfg.get("metric_sweep", False),
        "stopwords": _build_eval_stopwords(eval_cfg, config_path, corpus_data=corpus_data),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "global_decode": global_decode,
        "global_decode_config": global_decode_config,
        "model_schema": overrides.get("model_schema", eval_cfg.get("model_schema", "auto")),
        "calibrate_min_field_pair_logit": cal_min_logit,
    }


def training_splits(cfg: Dict, config_path: str) -> Tuple[List[Dict], List[Dict]]:
    """``(val, test)`` records exactly as ``main`` builds them for a non-streaming config: each corpus's split
    with ``train_only`` excluded (matched by bare name), the ``event_files`` splits, duplicate files dropped, the
    label map applied, every record tagged with its ``_corpus``, then the cross-split hygiene against TRAIN.
    For tools that pick or score on a trained config's own splits; reading train is what the hygiene needs."""
    bind_data_flags(cfg)
    data = cfg.get("data") or {}
    corpora, event_files = data.get("corpora") or [], data.get("event_files") or {}
    train_only = set(data.get("train_only") or ())
    files = {s: _dedupe_paths(_split_files(corpora, s, train_only) + _event_split(event_files, s), s)
             for s in ("train", "val", "test")}
    fns = _category_fns(load_labels_cfg(cfg, config_path))
    passthrough = labels_passthrough(cfg)
    read = lambda paths: read_transformed(paths, fns, passthrough)   # an empty map transforms nothing, and still tags _corpus
    policy = str((cfg.get("training") or {}).get("split_hygiene", "drop"))
    _, val, test = _enforce_split_hygiene(read(files["train"]), read(files["val"]), read(files["test"]), policy, True)
    return val, test


def _eval_provenance(*, threshold, full_menu, menu_negatives, split, records,
                     checkpoint, config_path, per_head_thresholds=None,
                     model_schema: bool = False, calibration_menu: str = "gold") -> dict:
    """The operating point behind a metrics file, so two numbers can be compared.

    ONE helper for BOTH writers on purpose. A `<split>_metrics.json` used to carry 314
    numbers and nothing about the threshold or menu, and when this was first fixed only the
    `eval` subcommand's writer got it -- so every file the TRAINING path produced, which is
    what the Lambda runners publish, still carried 314 bare numbers. The roles A/B verdict
    on 2026-09-20 had to reconstruct its operating point by diffing configs.
    """
    from model_card import git_commit
    return {
        "commit": git_commit(),
        "threshold": threshold,
        "full_menu": bool(full_menu),
        "menu_negatives": int(menu_negatives) if full_menu else 0,
        "model_schema": bool(model_schema),
        "calibration_menu": calibration_menu or "gold",
        "split": split,
        "records": records,
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "per_head_thresholds": per_head_thresholds,
    }


def _ship_thresholds(
    best: Path,
    threshold: float,
    per_head: Dict[str, float],
    calibration_menu: Optional[str] = None,
    *,
    chosen_min_field_pair_logit: Optional[float] = None,
) -> None:
    """Record the swept operating point in ``best/config.json`` ``inference_defaults``: the global
    threshold the model card quotes, and the per-head picks. Until this, ``inference_defaults`` kept
    the config's PRE-sweep threshold (eb18/eb19 shipped 0.3 while their cards quoted the swept value).
    The library ignores ``inference_defaults`` (CHECKPOINT_DEFAULTS_SPEC.md); it is a record."""
    path = best / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    defaults = dict(cfg.get("inference_defaults") or {})
    defaults["threshold"] = threshold
    defaults["per_head_thresholds"] = dict(per_head)
    if calibration_menu:
        defaults["calibration_menu"] = calibration_menu
    cfg["inference_defaults"] = defaults
    if chosen_min_field_pair_logit is not None:
        bh = dict(cfg.get("boundary_head") or {})
        if bh.get("record_field_min_pair_logit") != float(chosen_min_field_pair_logit):
            bh["record_field_min_pair_logit"] = float(chosen_min_field_pair_logit)
            cfg["boundary_head"] = bh
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[threshold sweep] shipped inference_defaults {defaults} -> {path}")


def _read_per_head_picks(best: Path, menu: Optional[str] = None) -> Dict[str, float]:
    """The per-head thresholds training wrote beside the checkpoint, or {} when the sweep never ran."""
    path = best / "threshold_sweep.json"
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if menu:
        block_key = "gold_menu_calibration" if menu in ("gold", "gold_menu") else f"{menu}_calibration"
        if isinstance(payload.get(block_key), dict):
            return dict(payload[block_key].get("per_head_thresholds") or {})
    return dict(payload.get("per_head_thresholds") or {})


def _read_menu_calibration(best: Path, menu: str) -> Optional[Dict[str, Any]]:
    """Return menu-specific calibration summary from ``threshold_sweep.json`` when present."""
    path = best / "threshold_sweep.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    block_key = "gold_menu_calibration" if menu in ("gold", "gold_menu") else f"{menu}_calibration"
    block = payload.get(block_key)
    if isinstance(block, dict) and "chosen_threshold" in block:
        return block
    cal_menu = payload.get("calibration_menu") or "gold"
    if (menu in ("gold", "gold_menu") and cal_menu in ("gold", "gold_menu")) or cal_menu == menu:
        if "chosen_threshold" in payload:
            return {
                "menu": cal_menu,
                "chosen_threshold": payload["chosen_threshold"],
                "per_head_thresholds": dict(payload.get("per_head_thresholds") or {}),
                "chosen_min_field_pair_logit": payload.get("chosen_min_field_pair_logit"),
            }
    return None


def _calibrate_threshold(
    sweep_model,
    sweep_ds,
    *,
    thresholds,
    eval_bs: int,
    eval_stopwords,
    chunk_size,
    chunk_overlap: int,
    global_decode: bool,
    global_decode_config=None,
    menus=None,
    menu_label: str = "gold",
    threshold_per_head: bool = True,
    calibrate_min_field_pair_logit: Optional[List[float]] = None,
    event_argument_thresholds: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Run 1D threshold sweep, decoupled event_argument 2D sweep, and optional min_pair_logit sweep."""
    from gliner2.training.eval_metrics import (
        per_head_report,
        pick_per_head_thresholds,
        sweep_event_argument_threshold,
        sweep_min_field_pair_logit,
        sweep_thresholds,
    )

    eval_thr, sweep_best_metrics, sweep_all = sweep_thresholds(
        sweep_model, sweep_ds, thresholds=thresholds, batch_size=eval_bs, stopwords=eval_stopwords,
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        global_decode=global_decode, global_decode_config=global_decode_config, menus=menus,
    )
    print(f"[threshold sweep:{menu_label}] Chose threshold={eval_thr} "
          f"(support-weighted strict micro-F1={_selection_score(sweep_best_metrics):.4f}); "
          f"this only recalibrates the decision cutoff, it does not retrain the model.")
    per_head = pick_per_head_thresholds(sweep_all, eval_thr)
    head_report = per_head_report(sweep_all, per_head, eval_thr)
    arg_sweep_all = None
    best_arg_metrics = None
    has_arg_support = any(m.get("eval_event_argument_strict_support") for m in sweep_all.values())
    if threshold_per_head and "event" in per_head and has_arg_support:
        ev_t = per_head["event"]
        reuse = sweep_all.get(ev_t) if per_head.get("entity", ev_t) == ev_t else None
        arg_grid = event_argument_thresholds if event_argument_thresholds is not None else thresholds
        arg_thr, arg_sweep_all = sweep_event_argument_threshold(
            sweep_model, sweep_ds, ev_t, per_head, thresholds=arg_grid,
            batch_size=eval_bs, stopwords=eval_stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            menus=menus, coupled_metrics=reuse,
        )
        arg_scores = {
            t: _selection_score(m, categories=("event_argument",))
            for t, m in arg_sweep_all.items()
        }
        head_report["event_argument"] = {
            "threshold": arg_thr,
            "f1_at_own": round(arg_scores[arg_thr], 4),
            "f1_at_event": round(arg_scores[ev_t], 4),
            "f1_at_global": round(_selection_score(sweep_all[eval_thr], categories=("event_argument",)), 4),
            "flat": len(set(arg_scores.values())) == 1,
        }
        per_head["event_argument"] = arg_thr
        best_arg_metrics = arg_sweep_all.get(arg_thr)

    for head, row in head_report.items():
        ref = (
            f"vs {row['f1_at_event']:.4f} at event={per_head['event']}"
            if "f1_at_event" in row
            else f"vs {row['f1_at_global']:.4f} at the global {eval_thr}"
        )
        print(f"[threshold sweep:{menu_label}] per-head {head}: {row['threshold']} "
              f"(strict micro-F1 {row['f1_at_own']:.4f} {ref}{'; flat across the grid' if row['flat'] else ''})")

    chosen_min_logit: Optional[float] = None
    min_logit_by_val: Optional[Dict[str, Any]] = None
    if calibrate_min_field_pair_logit and has_arg_support:
        eff_ph = per_head if threshold_per_head and per_head else None
        base_m = best_arg_metrics if eff_ph is not None else sweep_all.get(eval_thr)
        chosen_min_logit, raw_min_by_val = sweep_min_field_pair_logit(
            sweep_model, sweep_ds, calibrate_min_field_pair_logit,
            threshold=eval_thr, per_head=eff_ph, baseline_metrics=base_m,
            batch_size=eval_bs, stopwords=eval_stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            menus=menus,
        )
        min_logit_by_val = {str(k): m for k, m in raw_min_by_val.items()}
        logit_scores = {
            k: round(_selection_score(m, categories=("event_argument",)), 4)
            for k, m in raw_min_by_val.items()
        }
        print(f"[threshold sweep:{menu_label}] record_field_min_pair_logit={chosen_min_logit} "
              f"(event_argument strict micro-F1 by candidate={logit_scores})")

    out: Dict[str, Any] = {
        "menu": menu_label,
        "chosen_threshold": eval_thr,
        "per_head_thresholds": dict(per_head),
        "per_head_report": head_report,
        "by_threshold": {str(t): m for t, m in sweep_all.items()},
    }
    if arg_sweep_all is not None:
        out["event_argument_by_threshold"] = {str(t): m for t, m in arg_sweep_all.items()}
    if chosen_min_logit is not None:
        out["chosen_min_field_pair_logit"] = chosen_min_logit
        out["min_field_pair_logit_by_value"] = min_logit_by_val
    return out


def _calibration_summary(cal: Dict[str, Any]) -> Dict[str, Any]:
    """Compact summary block safe to embed in test_metrics.json beside full threshold_sweep.json."""
    summary: Dict[str, Any] = {
        "menu": cal["menu"],
        "chosen_threshold": cal["chosen_threshold"],
        "per_head_thresholds": dict(cal.get("per_head_thresholds") or {}),
        "per_head_report": cal.get("per_head_report") or {},
    }
    if "chosen_min_field_pair_logit" in cal:
        summary["chosen_min_field_pair_logit"] = cal["chosen_min_field_pair_logit"]
    return summary


def _per_head_pass(best: Path, records, ev: Dict, picks: Dict[str, float], gd_kwargs: Dict) -> Dict:
    """Score the blind test at ONE val-picked threshold per decode head (combined, plus per-language
    slicing when ``ev["by_language"]`` is True) without extra decodes, stored under ``test_metrics["per_head"]``."""
    from gliner2.training.eval_metrics import (
        _splice_dataset_predictions,
        load_with_overrides,
        score_predictions,
    )
    from gliner2.training.metrics import _print_micro_report
    from gliner2.training.trainer import ExtractorDataset
    if set(picks.values()) == {ev["threshold"]}:
        print(f"\n[blind test] per-head thresholds {picks} all equal the global {ev['threshold']}; not decoding again")
        return {"thresholds": dict(picks), "identical_to_global": True}
    if records and isinstance(records[0], str):
        records = _read_records(records)
    gd = {k: gd_kwargs[k] for k in ("chunk_size", "chunk_overlap", "global_decode", "global_decode_config") if k in gd_kwargs}
    scope = "per-language + combined" if ev.get("by_language") else "combined, all languages"
    print(f"\n[blind test] scoring again at per-head thresholds {picks} (default {ev['threshold']}; {scope})")
    golds, merged, kept_idx = _splice_dataset_predictions(
        load_with_overrides(best, gd_kwargs.get("boundary_overrides")),
        ExtractorDataset(records, shuffle=False, validate=False, expand_argument_coref=False),
        picks, ev["threshold"], batch_size=ev["batch_size"], **gd,
    )
    if not golds:
        return {"thresholds": dict(picks), "metrics": {}}
    metrics = score_predictions(golds, merged, stopwords=ev["stopwords"], report=False)
    metrics["per_head_thresholds"] = dict(picks)
    out: Dict[str, Any] = {"thresholds": dict(picks), "metrics": metrics}
    if ev.get("by_language"):
        by_lang, tiny = language_groups(records)
        per_lang: Dict[str, Dict] = {}
        for lang in sorted(by_lang):
            pairs = [
                (g, p) for g, p, idx in zip(golds, merged, kept_idx)
                if records[idx].get("_lang") == lang
            ]
            if not pairs:
                continue
            lg_golds, lg_preds = zip(*pairs)
            lg_m = score_predictions(list(lg_golds), list(lg_preds), stopwords=ev["stopwords"], report=False)
            lg_m["per_head_thresholds"] = dict(picks)
            per_lang[lang] = lg_m
            _print_micro_report(lg_m, label=f"per-head:{lang}")
        out.update(by_language_block(per_lang, tiny))
    _print_micro_report(metrics, label="per-head")
    return out


def _run_blind_test(best, split_data, batch_size, threshold, by_language, gd_kwargs) -> Dict:
    """Score ``split_data`` against the ``best`` checkpoint (per-language or
    combined) and return the metrics dict. Shared by train and eval."""
    if by_language:
        return _blind_test_by_language(best, split_data, batch_size, threshold, **gd_kwargs)
    # split_data is a list of RECORDS only when label transforms ran; otherwise it
    # is the list of split FILES, and calling those "samples" reads as a corpus of 1.
    unit = "records" if split_data and isinstance(split_data[0], dict) else "files"
    print(f"\n[blind test] Loading {best} and scoring against {len(split_data)} {unit}...")
    metrics = evaluate_checkpoint(best, split_data, batch_size=batch_size, threshold=threshold, **gd_kwargs) or {}
    _print_blind_test(metrics)
    return metrics


def _model_schema_pass(
    best: Path,
    records,
    ev: Dict,
    per_head: Dict[str, float],
    gd_kwargs: Dict,
    *,
    threshold_overridden: bool = False,
    split_label: str = "blind test",
) -> Optional[Dict]:
    """Score ``records`` offering ``model.config.default_schema`` on every document."""
    from gliner2.training.eval_metrics import (
        load_with_overrides,
        prepare_model_schema,
        score_model_schema,
        should_score_model_schema,
    )
    from gliner2.training.metrics import _print_micro_report
    from gliner2.training.trainer import ExtractorDataset

    setting = ev.get("model_schema", "auto")
    if setting is False or setting is None:
        return None
    # Joint decode is an eval-time switch. `--decode-mode joint` is a boundary
    # override, and that override currently drops the calibrated per-head
    # argument gate, so a joint model_schema pass is not the published
    # operating point. Skip it on every config.
    if (gd_kwargs.get("boundary_overrides") or {}).get("decode_mode") == "joint":
        print(f"[{split_label}] model_schema skipped: decode_mode=joint")
        return None
    ms_cal = None if threshold_overridden else _read_menu_calibration(Path(best), "model_schema")
    eff_overrides = dict(gd_kwargs.get("boundary_overrides") or {})
    user_boundary_overrides = bool(eff_overrides)
    if (
        ms_cal is not None
        and ms_cal.get("chosen_min_field_pair_logit") is not None
        and "record_field_min_pair_logit" not in eff_overrides
    ):
        eff_overrides["record_field_min_pair_logit"] = float(ms_cal["chosen_min_field_pair_logit"])
    model = load_with_overrides(best, eff_overrides or None)
    if getattr(model.boundary_settings, "decode_mode", "greedy") == "joint":
        print(f"[{split_label}] model_schema skipped: decode_mode=joint")
        return None
    if not should_score_model_schema(setting, model.config):
        return None
    if records and isinstance(records[0], str):
        records = _read_records(records)
    stored = getattr(model.config, "inference_defaults", None) or {}
    if threshold_overridden:
        thr = ev["threshold"]
    elif ms_cal is not None:
        thr = ms_cal["chosen_threshold"]
    else:
        thr = stored.get("threshold", ev["threshold"])
    ph = None
    if not threshold_overridden and ev.get("threshold_per_head", True) and not user_boundary_overrides:
        if ms_cal is not None:
            ph = ms_cal.get("per_head_thresholds") or None
        else:
            ph = per_head or stored.get("per_head_thresholds") or None
    gd = {k: gd_kwargs[k] for k in ("chunk_size", "chunk_overlap", "global_decode", "global_decode_config") if k in gd_kwargs}
    schema = prepare_model_schema(model.config)
    summary = ", ".join(f"{k}={len(v)}" for k, v in schema.items() if v)
    print(f"\n[{split_label}] scoring under --model-schema ({summary}; threshold={thr}, per_head={ph})")
    ms = score_model_schema(
        model,
        ExtractorDataset(records, shuffle=False, validate=False, expand_argument_coref=False),
        batch_size=ev["batch_size"],
        threshold=thr,
        per_head_thresholds=ph,
        stopwords=ev["stopwords"],
        report=False,
        **gd,
    )
    if ms:
        _print_micro_report(ms, label="model-schema")
    return ms or None


def _eval_split_records(cfg: Dict, config_path: str, split: str) -> List[Dict]:
    """Resolve and clean ``val`` or ``test`` records identically to ``main``.

    Excludes ``data.train_only`` corpora by bare name and runs ``check_and_clean``
    with ``test`` authoritative over ``val`` (``PRIORITY = ('test', 'val', 'train')``),
    so ``evaluate_config`` scores the exact same 19,286 val / 20,602 test records
    that in-run evaluation and ``training_splits`` score.
    """
    bind_data_flags(cfg)
    data = cfg.get("data") or {}
    corpora, event_files = data.get("corpora") or [], data.get("event_files") or {}
    train_only = set(data.get("train_only") or ())
    suffix = "val" if split == "val" else "test"
    fns = _category_fns(load_labels_cfg(cfg, config_path))
    passthrough = labels_passthrough(cfg)

    def _load(sfx: str) -> List[Dict]:
        paths = _dedupe_paths(
            _split_files(corpora, sfx, train_only) + _event_split(event_files, sfx), sfx
        )
        if not paths:
            return []
        return read_transformed(paths, fns, passthrough) if fns else _read_records(paths)

    split_data = _load(suffix)
    if not split_data:
        return []
    policy = str((cfg.get("training") or {}).get("split_hygiene", "drop"))
    if policy != "off":
        from gliner2.training.split_hygiene import check_and_clean
        # Load train as well: with train=None the standalone eval path never
        # checked train<->test contamination, so a leaked test record scored
        # here looked clean.
        train_records = _load("train")
        if suffix == "val":
            test_records = _load("test")
            _, split_data, _, report = check_and_clean(train_records or None, split_data, test_records or None, policy=policy)
        else:
            _, _, split_data, report = check_and_clean(train_records or None, None, split_data, policy=policy)
        print(report.format())
    return split_data


def evaluate_config(config_path: str, split: str = "test", checkpoint: str = None,
                    overrides: Dict = None) -> Dict:
    """Load a saved checkpoint for ``config_path`` and score its ``val`` or
    ``test`` split without retraining, writing ``<split>_metrics.json`` next to
    the checkpoint. Reuses the same blind-test path as training."""
    cfg = yaml.safe_load(Path(config_path).read_text())
    split_data = _eval_split_records(cfg, config_path, split)
    if not split_data:
        print(f"[eval] config has no {split} split; nothing to score.")
        return {}

    ev = _parse_eval_settings(cfg, config_path, corpus_data=split_data, overrides=overrides)
    best = Path(checkpoint) if checkpoint else Path(cfg["training"]["output_dir"]) / "best"
    if not best.is_dir():
        raise SystemExit(f"[eval] no checkpoint directory: {best}")

    gd_kwargs = dict(
        chunk_size=ev["chunk_size"], chunk_overlap=ev["chunk_overlap"],
        global_decode=ev["global_decode"], global_decode_config=ev["global_decode_config"],
    )
    # decode_mode is the switch the research programme's combinatorial arm turns on:
    # "greedy" is the shipped per-query decode, "joint" routes entities and relations
    # through the joint_ie typed-constraint beam over the CANDIDATE SCORES. It is an
    # EVAL-time setting over one trained model on purpose -- training two arms would make
    # them different models and void the comparison.
    bh = dict(((cfg.get("model") or {}).get("boundary_head") or {}))
    # abstention_threshold joins the eval-time set for the same reason decode_mode is in it:
    # it is an OPERATING POINT over one trained model, adds and removes no tensors, and is
    # read at decode (engine.py:390, 965). Sweeping it is the cheapest way to ask whether a
    # trained abstention gate is merely mis-calibrated -- the stage-0 gate in this programme
    # ran its whole life at 0.5 and needed 0.998.
    bh.update({k: v for k, v in (overrides or {}).items()
               if k in _EVAL_TIME_BOUNDARY_KEYS})
    bh = {k: v for k, v in bh.items() if k in _EVAL_TIME_BOUNDARY_KEYS}
    # Calibration owns the pair-logit floor. The YAML keeps the training default;
    # the checkpoint stores the chosen floor. Copying the YAML value here made
    # eval.py score EV36 model_schema at -10 instead of the calibrated -2, and
    # skip per-head because a boundary override was present.
    if "record_field_min_pair_logit" not in (overrides or {}):
        bh.pop("record_field_min_pair_logit", None)
    ckpt_cfg_path = best / "config.json"
    if ckpt_cfg_path.is_file():
        ckpt_bh = json.loads(ckpt_cfg_path.read_text(encoding="utf-8")).get("boundary_head") or {}
        bh = {k: v for k, v in bh.items() if ckpt_bh.get(k) != v}
    conflicting = sorted(k for k in bh if k in _STRUCTURAL_BOUNDARY_KEYS)
    if conflicting:
        raise SystemExit(f"[eval] boundary_head keys {conflicting} are structural; "
                         f"they cannot be changed after the checkpoint was built.")
    if bh:
        gd_kwargs["boundary_overrides"] = bh
    # FULL-MENU PASS. Offers the model's own `default_schema` -- the taxonomy it was trained
    # on -- instead of a menu built from each document's gold, and emits the result under
    # `eval_fullmenu_*` keys BESIDE the originals. The gold menu cannot express a wrong
    # answer, so `event_type` precision is 1.0000 by construction there; this is the pass
    # where precision is a measurement. Never merged into the original keys: every published
    # number is a gold-menu number.
    if (overrides or {}).get("full_menu"):
        gd_kwargs["full_menu"] = True
        # The DOSE is part of the operating point. Training injects 1 absent label per
        # dimension; this pass defaults to 20. Neither is the other, and a number read at
        # one dose is not comparable to a number read at the other.
        gd_kwargs["menu_negatives"] = int((overrides or {}).get("menu_negatives", 20))
    # Log what is being scored, for the same reason training does: a <split>_metrics.json
    # records the numbers and nothing about the corpus behind them. Per-field coverage is
    # the part that matters -- a metric computed over a split with no `location` gold says
    # nothing about location, and reads identically to one that does.
    _log_composition(None, split_data if split == "val" else None,
                     split_data if split != "val" else None, streaming=False)
    gold_cal_eval = (
        None if "threshold" in (overrides or {}) else _read_menu_calibration(Path(best), "gold_menu")
    )
    gold_eval_thr = gold_cal_eval["chosen_threshold"] if gold_cal_eval is not None else ev["threshold"]
    gold_gd_kwargs = dict(gd_kwargs)
    if (
        gold_cal_eval is not None
        and gold_cal_eval.get("chosen_min_field_pair_logit") is not None
    ):
        gold_over = dict(gold_gd_kwargs.get("boundary_overrides") or {})
        gold_over.setdefault(
            "record_field_min_pair_logit",
            float(gold_cal_eval["chosen_min_field_pair_logit"]),
        )
        gold_gd_kwargs["boundary_overrides"] = gold_over
    metrics = _run_blind_test(best, split_data, ev["batch_size"], gold_eval_thr, ev["by_language"], gold_gd_kwargs)
    menu_mode = (overrides or {}).get("menu") or "gold"
    if metrics and menu_mode != "gold":
        from gliner2.training.eval_metrics import load_with_overrides
        gd = {k: v for k, v in gd_kwargs.items() if k != "boundary_overrides"}
        metrics["by_menu"] = {menu_mode: score_under_menu(
            load_with_overrides(best, gd_kwargs.get("boundary_overrides")), cfg, config_path, menu_mode, split,
            ev["batch_size"], ev["threshold"], gd)}
    per_head = (
        dict(gold_cal_eval.get("per_head_thresholds") or {})
        if gold_cal_eval is not None
        else _read_per_head_picks(Path(best))
    )
    if metrics and per_head and ev["threshold_per_head"]:
        if "boundary_overrides" in gd_kwargs:
            print(f"[eval] per-head thresholds {per_head} not scored: boundary overrides change the decode they were picked under")
        else:
            metrics["per_head"] = _per_head_pass(
                Path(best), split_data, dict(ev, threshold=gold_eval_thr), per_head, gold_gd_kwargs
            )
    if metrics:
        ms_ph = _read_per_head_picks(Path(best), menu="model_schema") or per_head
        ms = _model_schema_pass(
            Path(best), split_data, ev, ms_ph, gd_kwargs,
            threshold_overridden=("threshold" in (overrides or {})),
            split_label="eval",
        )
        if ms:
            metrics["model_schema"] = ms
    if metrics:
        # RECORD THE OPERATING POINT. A <split>_metrics.json used to carry 314 numbers and
        # nothing about the threshold or menu behind them, so establishing that a published
        # baseline was read at 0.3 under --full-menu meant grepping the runner script that
        # produced it. Two numbers are only comparable at the same operating point; store it.
        metrics["eval_provenance"] = _eval_provenance(
            threshold=ev["threshold"],
            full_menu=(overrides or {}).get("full_menu"),
            menu_negatives=(overrides or {}).get("menu_negatives", 20),
            split=split,
            records=len(split_data),
            checkpoint=best,
            config_path=config_path,
            per_head_thresholds=per_head or None,
            model_schema=bool(metrics.get("model_schema")),
            calibration_menu=(cfg.get("eval") or {}).get("calibration_menu") or "gold",
        )
        fname = f"{split}_metrics.json"
        out_dir = Path(cfg["training"]["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / fname).write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        (best / fname).write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"[eval] wrote {out_dir / fname} and {best / fname}")
    else:
        print("[eval] no metrics produced (empty split?).")
    return metrics


def _log_composition(train_data, eval_data, test_data, streaming: bool) -> None:
    """Print the FINAL composition of each split, just before train() is called.

    The log is the only durable record of what a run actually trained on: configs get
    edited, corpora get regenerated, and a model card weeks later shows metrics without
    the mixture behind them. Two failures this exists to make visible, both of which cost
    real GPU time here:

      * `casualty_docee` carries ZERO location supervision -- 25,154 records, not one
        `location` field. Four dose arms trained on it before anyone noticed, and the
        resulting inability to bind English locations was misread first as Turkish
        diluting English and then as an architecture regression.
      * A structure with no `record_metadata` cannot be decoded on the BOUNDARY path and
        fails SILENTLY -- extraction returns {} with no error.

    Per-FIELD coverage is what surfaces the first; the metadata line surfaces the second.
    Neither is visible in a record count.
    """
    import json as _json
    from collections import Counter, defaultdict

    if streaming:
        print("[composition] streaming train set -- no bounded record list to summarise")

    def summarise(name, data):
        if data and isinstance(data[0], str):
            records = _read_records(data)
        else:
            records = data or []
        if not records:
            print(f"[composition] {name}: empty")
            return
        tasks = Counter()
        struct_n = Counter()
        struct_f = defaultdict(Counter)
        cards = defaultdict(Counter)
        anchors = defaultdict(Counter)
        for r in records:
            out = r.get("output") or {}
            for k in out:
                tasks[k] += 1
            for s in out.get("json_structures") or []:
                for rec_name, fields in (s or {}).items():
                    struct_n[rec_name] += 1
                    for f, v in (fields or {}).items():
                        if v not in (None, ""):
                            struct_f[rec_name][f] += 1
            for rec_name, meta in (out.get("record_metadata") or {}).items():
                anchors[rec_name][f"{meta.get('mode')}/{meta.get('anchor')}"] += 1
                # Per-field CARDINALITY, counted over the CORPUS rather than over one
                # batch. The first version of this check logged the compiled cardinality
                # of whichever batch a worker happened to see first, which is neither
                # deterministic nor per-arm -- and with eval_strategy: epoch it could fire
                # from the EVAL collate, where `_schema_from_gold` rebuilds schemas and
                # carries no cardinality at all. Two arms then print identical counts
                # whether or not they differ, which is exactly what happened on
                # 2026-09-14 and read as "the treatment did not apply".
                for fname, fcfg in (meta.get("fields") or {}).items():
                    card = (fcfg or {}).get("cardinality")
                    if card:
                        cards[rec_name][card] += 1
        print(f"[composition] {name}: {len(records):,} records | "
              + "  ".join(f"{k}={v:,}" for k, v in tasks.most_common()))
        for rec_name, n in sorted(struct_n.items()):
            fields = struct_f.get(rec_name, {})
            ranked = sorted(fields.items(), key=lambda kv: -kv[1])
            cov = "  ".join(f"{f}={c/n:.0%}" for f, c in ranked[:8])
            if len(ranked) > 8:
                cov += f"  (+{len(ranked) - 8} more)"
            print(f"[composition]   structure {rec_name}: {n:,} records  {cov}")
            zero = [f for f in ("location", "dead", "injured", "missing") if f not in fields]
            if zero and rec_name == "casualty_report":
                print(f"[composition]   WARNING {rec_name}: NO SUPERVISION for "
                      f"{', '.join(zero)} -- the model cannot learn "
                      f"{'them' if len(zero) > 1 else 'it'}")
            if not anchors.get(rec_name):
                print(f"[composition]   WARNING {rec_name}: no record_metadata -- a "
                      f"BOUNDARY model cannot decode this and returns {{}} silently")
            declared = cards.get(rec_name)
            # Cardinality selects the record head's LOSS (scalar softmax over candidates
            # plus ABSENT, against independent BCE per candidate), so an A/B on it must be
            # able to show that its arms actually differ. Printed for every run, because a
            # line that only appears in the treatment proves nothing about the control.
            print(f"[composition]   cardinality {rec_name}: "
                  + ("  ".join(f"{k}={v:,}" for k, v in sorted(declared.items()))
                     if declared else
                     "NONE DECLARED -- every non-anchor field trains as ZERO_OR_MORE"))

    for name, data in (("train", train_data), ("val", eval_data), ("test", test_data)):
        if data is not None:
            summarise(name, data)


def _enforce_split_hygiene(train_data, eval_data, test_data, policy, is_main,
                           *, streaming: bool = False):
    """Drop cross-split contamination and exact duplicates before training.

    Splits arrive as file-path lists; they are materialised here so the check sees
    documents rather than filenames, and the cleaned lists are passed on directly
    (the trainer accepts records as readily as paths).
    """
    from gliner2.training.split_hygiene import check_and_clean

    if policy == "off":
        return train_data, eval_data, test_data

    def materialise(data):
        if not data:
            return data
        return _read_records(data) if isinstance(data[0], str) else list(data)

    # A streaming train source is a lazy iterator with no length; it cannot be
    # materialised, so gate val against test and leave train alone.
    train, val, test, report = check_and_clean(
        None if streaming else materialise(train_data),
        materialise(eval_data), materialise(test_data),
        policy=policy,
    )
    if streaming:
        train = train_data
    if is_main:
        print(report.format())
    return train, val, test


def _is_replay_file(path: str, declared_replay: Set[str]) -> bool:
    stem = Path(path).name.rsplit(".", 2)[0]
    return stem in declared_replay or stem.startswith("replay_") or stem == "replay"


def apply_event_descriptions_file(
    cfg: Dict,
    config_path: str,
    splits: Tuple[List[Dict], ...],
    event_fn=None,
) -> Optional[Tuple[int, int]]:
    """Stamp ontology ``event_descriptions`` and ``event_role_descriptions`` from ``event_descriptions_file``."""
    ref = cfg.get("event_descriptions_file")
    if not ref:
        return None
    path = _resolve_beside_config(ref, config_path, required=True)
    raw = json.loads(path.read_text(encoding="utf-8")) if path.suffix == ".json" else (yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    ed_in = raw.get("event_descriptions") or {}
    erd_in = raw.get("event_role_descriptions") or {}
    ed: Dict[str, str] = {}
    for etype, desc in ed_in.items():
        if isinstance(etype, str) and isinstance(desc, str) and desc.strip():
            key = event_fn(etype) if callable(event_fn) else etype
            if key:
                ed[key] = desc.strip()
    erd: Dict[str, Dict[str, str]] = {}
    for etype, rmap in erd_in.items():
        if not isinstance(etype, str) or not isinstance(rmap, dict):
            continue
        ekey = event_fn(etype) if callable(event_fn) else etype
        if not ekey:
            continue
        dst = erd.setdefault(ekey, {})
        for role, desc in rmap.items():
            if isinstance(role, str) and isinstance(desc, str) and desc.strip():
                rkey = event_fn(role) if callable(event_fn) else role
                if rkey:
                    dst[rkey] = desc.strip()
    erd = {k: v for k, v in erd.items() if v}
    for recs in splits:
        if not recs or not isinstance(recs, list):
            continue
        for rec in recs:
            if not isinstance(rec, dict):
                continue
            out = rec.setdefault("output", {})
            if ed:
                cur_ed = dict(ed)
                cur_ed.update(out.get("event_descriptions") or {})
                out["event_descriptions"] = cur_ed
            if erd:
                cur_erd = {k: dict(v) for k, v in erd.items()}
                for k, rmap in (out.get("event_role_descriptions") or {}).items():
                    if isinstance(rmap, dict):
                        cur_erd.setdefault(k, {}).update(rmap)
                out["event_role_descriptions"] = cur_erd
    n_roles = sum(len(v) for v in erd.values())
    return len(ed), n_roles


def resolve_default_schema(
    mode: str,
    *,
    train_recs: List[Dict],
    target_train_recs: Optional[List[Dict]] = None,
    eval_recs: Optional[List[Dict]] = None,
    partial_annotation: Optional[Dict[str, List[str]]] = None,
    base_schema: Optional[Dict] = None,
) -> Optional[Dict]:
    """Build ``config.json`` ``default_schema`` under ``dataset`` | ``train`` | ``union_base``.

    Task groups are stored in eval build order. Training shuffle does not apply.
    """
    if mode == "train":
        return order_default_schema(derive_schema(train_recs)) or None
    if mode == "union_base":
        return order_default_schema(merge_schemas(base_schema, derive_schema(train_recs))) or None
    if mode != "dataset":
        raise ValueError(f"Unknown default_schema_mode: {mode!r}")

    recs = target_train_recs if target_train_recs is not None else train_recs
    schema = (
        merge_schemas(derive_schema(recs), derive_schema(eval_recs))
        if eval_recs else derive_schema(recs)
    )
    if partial_annotation and eval_recs:
        eval_schema = derive_schema(eval_recs)
        eval_present = set(eval_schema) | set(eval_schema.get("open_vocab") or ())
        partial_dims = {
            dim for dims in partial_annotation.values() for dim in (dims or [])
        }
        for dim in sorted(partial_dims):
            if dim not in eval_present:
                schema.pop(dim, None)
                if "open_vocab" in schema:
                    ov = [d for d in schema["open_vocab"] if d != dim]
                    if ov:
                        schema["open_vocab"] = ov
                    else:
                        schema.pop("open_vocab", None)
    return order_default_schema(schema) or None


def _build_training_config(cfg: Dict) -> TrainingConfig:
    """Build ``TrainingConfig`` bridging top-level ``data.coref_clusters`` and
    ``negative_sampling.k_sampling`` aliases into ``TrainingConfig`` without conflict."""
    training_dict = dict(cfg.get("training") or {})
    training_dict.pop("split_hygiene", None)
    training_dict.pop("abstention_phase", None)

    data_cfg = cfg.get("data") or {}
    if "coref_clusters" in data_cfg and data_cfg["coref_clusters"] is not None:
        dc = str(data_cfg["coref_clusters"])
        if "coref_clusters" in training_dict and str(training_dict["coref_clusters"]) != dc:
            raise ValueError(
                f"Conflicting coref_clusters settings: data.coref_clusters={dc!r} vs "
                f"training.coref_clusters={training_dict['coref_clusters']!r}"
            )
        training_dict["coref_clusters"] = dc

    neg_cfg = cfg.get("negative_sampling") or {}
    if "k_sampling" in neg_cfg and neg_cfg["k_sampling"] is not None:
        ks = str(neg_cfg["k_sampling"])
        if "negative_k_sampling" in training_dict and str(training_dict["negative_k_sampling"]) != ks:
            raise ValueError(
                f"Conflicting k_sampling settings: negative_sampling.k_sampling={ks!r} vs "
                f"training.negative_k_sampling={training_dict['negative_k_sampling']!r}"
            )
        training_dict["negative_k_sampling"] = ks
    if "k_sampling" in training_dict:
        ks2 = str(training_dict.pop("k_sampling"))
        if "negative_k_sampling" in training_dict and str(training_dict["negative_k_sampling"]) != ks2:
            raise ValueError(
                f"Conflicting k_sampling settings: training.k_sampling={ks2!r} vs "
                f"training.negative_k_sampling={training_dict['negative_k_sampling']!r}"
            )
        training_dict["negative_k_sampling"] = ks2

    config = TrainingConfig(**training_dict)
    config._explicit_boundary_head_keys = frozenset(((cfg.get("model") or {}).get("boundary_head") or {}).keys())
    return config


_CAMEL_PROBE = "والشرطة"
_CAMEL_PROBE_TOKENS = ["و", "الشرطة"]
_ALL_SEGMENT_SPEC = {"*", "any"}


def _segment_spec_names(spec: str, codes: set) -> bool:
    """True when ``spec`` names one of ``codes``, or is ``segmented:*`` / ``segmented:any``."""
    names = {part.strip().lower() for part in spec.split(":", 1)[1].split(",") if part.strip()}
    if names & _ALL_SEGMENT_SPEC:
        return True
    return bool(names & codes)


def prove_camel_splitter(model) -> None:
    """Print one line showing CAMeL split a real word, or refuse to train.

    The startup log names the splitter even when every analysis is rejected
    and the words stay whole. This calls the splitter and exits unless
    ``والشرطة`` comes back as ``و`` + ``الشرطة``.
    """
    spec = getattr(getattr(model, "config", None), "word_splitter", None)
    if not isinstance(spec, str) or not spec.startswith("segmented:"):
        return
    if not _segment_spec_names(spec, {"ar", "ara"}):
        return
    splitter = model.processor.word_splitter
    tokens = [tok for tok, _, _ in splitter(_CAMEL_PROBE, lower=False)]
    line = f"[treatment-gate] word_splitter={spec} {_CAMEL_PROBE} -> {tokens}"
    print(line, flush=True)
    if tokens != _CAMEL_PROBE_TOKENS:
        raise SystemExit(f"{line} -- refusing to train")


_VI_PROBE = "thành phố Hồ Chí Minh"
_VI_PROBE_TOKENS = ["thành phố", "Hồ Chí Minh"]
_INDIC_PROBE = "मुंबई-पुणे"
_INDIC_PROBE_TOKENS = ["मुंबई", "-", "पुणे"]
_DEVANAGARI_CODES = {"hi", "hin", "mr", "mar"}


def prove_vietnamese_splitter(model) -> None:
    """Print one line showing underthesea joined a real phrase, or refuse to train.

    Call this only after ``GLiNER2Trainer`` has run ``_setup_logging``. A line
    emitted earlier is not evidence the live splitter joined anything. The
    startup log names ``segmented:vi`` even when underthesea is missing and
    the syllables stay separate. This calls the live splitter and exits unless
    ``thành phố Hồ Chí Minh`` comes back as ``thành phố`` + ``Hồ Chí Minh``.
    """
    spec = getattr(getattr(model, "config", None), "word_splitter", None)
    if not isinstance(spec, str) or not spec.startswith("segmented:"):
        return
    if not _segment_spec_names(spec, {"vi", "vie"}):
        return
    splitter = model.processor.word_splitter
    tokens = [tok for tok, _, _ in splitter(_VI_PROBE, lower=False)]
    line = f"[treatment-gate] word_splitter={spec} {_VI_PROBE} -> {tokens}"
    logging.getLogger(__name__).info(line)
    print(line, flush=True)
    if tokens != _VI_PROBE_TOKENS:
        raise SystemExit(f"{line} -- refusing to train")


def prove_indic_splitter(model) -> None:
    """Print one line showing an Indic hyphen landed on token edges, or refuse to train.

    Call this only after ``GLiNER2Trainer`` has run ``_setup_logging``. The
    startup log names ``segmented:hi`` even when indic-nlp-library is missing
    and ``मुंबई-पुणे`` stays one whitespace word. This calls the live splitter
    and exits unless that word comes back as ``मुंबई`` + ``-`` + ``पुणे``.
    A spec that does not name Hindi or Marathi is left alone.
    """
    spec = getattr(getattr(model, "config", None), "word_splitter", None)
    if not isinstance(spec, str) or not spec.startswith("segmented:"):
        return
    if not _segment_spec_names(spec, _DEVANAGARI_CODES):
        return
    splitter = model.processor.word_splitter
    tokens = [tok for tok, _, _ in splitter(_INDIC_PROBE, lower=False)]
    line = f"[treatment-gate] word_splitter={spec} {_INDIC_PROBE} -> {tokens}"
    logging.getLogger(__name__).info(line)
    print(line, flush=True)
    if tokens != _INDIC_PROBE_TOKENS:
        raise SystemExit(f"{line} -- refusing to train")


def _line_buffer_stdout() -> None:
    """Line-buffer stdout when it is not a tty.

    Slurm sends stdout to a file. Python then block-buffers it, and a finished
    epoch's eval print stays invisible until the next chunk fills the buffer.
    """
    stream = sys.stdout
    if stream is None or stream.isatty():
        return
    reconfigure = getattr(stream, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(line_buffering=True)


def main(config_path: str) -> None:
    _line_buffer_stdout()
    # Under torchrun (DDP) only rank 0 estimates ETA and writes results/blind-test;
    # all ranks run trainer.train(). LOCAL_RANK is unset (-> -1) for single-process.
    is_main = int(os.environ.get("LOCAL_RANK", -1)) <= 0

    cfg = yaml.safe_load(Path(config_path).read_text())
    bind_data_flags(cfg)

    # Refuse a config whose keys this architecture cannot read, BEFORE any GPU spend.
    # These keys round-trip and read back with the value you set while changing nothing,
    # so a null result is unreadable: a treatment that did not work and one that never
    # applied look identical. eb17-best shipped `struct_pos_weight: 4.0` through a full
    # run with no reader anywhere on the boundary path.
    dead_keys = unreachable_config_keys(cfg.get("model") or {})
    if dead_keys:
        architecture = (cfg.get("model") or {}).get("architecture") or "span"
        raise SystemExit(
            f"{config_path}: model config sets {len(dead_keys)} key(s) that the "
            f"{architecture!r} architecture has no reader for: {', '.join(dead_keys)}.\n"
            "Their only reader is _struct_loss_term in gliner2/models/span/model.py, a "
            "method this architecture does not inherit, so they are silently inert.\n"
            "Delete them from the config. For a per-task positive weight on boundary use "
            "`boundary_head.task_pos_weights` (span BCE), which is live."
        )

    print(f"[seed] model init seeded with {_seed_model_init(cfg)} before the build", flush=True)
    model = _build_model(cfg["model"])
    prove_camel_splitter(model)
    base_default_schema = copy.deepcopy(getattr(model.config, "default_schema", None))

    # Popped before TrainingConfig: it is a data-pipeline gate, not a trainer field.
    split_hygiene = str((cfg.get("training") or {}).get("split_hygiene", "drop"))
    abstention = (cfg.get("training") or {}).get("abstention_phase", None)

    config = _build_training_config(cfg)
    if getattr(config, "coref_clusters", "enable") == "ignore":
        from gliner2.training.trainer import apply_coref_clusters_mode
        applied_coref = apply_coref_clusters_mode(model, config)
        print(f"[coref] coref_clusters=ignore -> disabled training coref_clusters + decode overrides {applied_coref}", flush=True)
    if _ACE_DOCUMENT:
        _check_ace_coref(model, config.coref_clusters)

    # `partial_annotation` is declared under `data:` but is consumed by the TRAINER, via
    # the negatives injector. Until 2026-09-22 nothing carried it across that gap, so the
    # key was read only by build_negative_pools.py and declaring it protected nothing at
    # training time -- eb17-best declared it for cmnee_ner and paid for a guard that did
    # not exist. Carry it explicitly, and say so when it is on.
    config.partial_annotation = (cfg.get("data") or {}).get("partial_annotation") or None
    if config.partial_annotation:
        print(f"[data] partial_annotation: {config.partial_annotation} -- these corpora "
              f"contribute POSITIVES to those dimensions and are refused as a target for "
              f"injected negatives there")

    # `negative_pools: auto` derives the pools from this config's own corpora, so a dataset
    # added to the mix cannot silently miss out on negatives the way cmnee_roles_ner did.
    if str(config.negative_pools or "").strip().lower() == "auto":
        config.negative_pools = _auto_negative_pools(cfg, config_path, config.output_dir)

    # DDP auto-detect: torchrun sets LOCAL_RANK per process; copy it into the
    # config so the trainer's distributed path (config.local_rank >= 0) engages.
    # Absent (single-process) -> config keeps its default -1 -> single-device.
    if "LOCAL_RANK" in os.environ:
        config.local_rank = int(os.environ["LOCAL_RANK"])

    phase_config = None
    if abstention:
        if "LOCAL_RANK" in os.environ:
            raise SystemExit("[abstention] abstention_phase is single-process only (no rank sync at the handoff)")
        config, phase_config = abstention_configs(config, abstention)
        print(f"[abstention] main phase: {config.num_epochs} epoch(s) at dose {config.negative_labels_per_dim} "
              f"-> {config.output_dir}; then {phase_config.num_epochs} epoch(s) at dose "
              f"{phase_config.negative_labels_per_dim} -> {phase_config.output_dir}")

    data = cfg.get("data") or {}
    corpora = data.get("corpora") or []
    event_files = data.get("event_files") or {}
    train_only = set((cfg.get("data") or {}).get("train_only") or ())
    if train_only:
        unknown = sorted(train_only - {Path(c).name for c in corpora})
        if unknown:
            raise SystemExit(
                f"[data] train_only names corpora this config does not train on: {unknown}. "
                f"A typo here would silently protect nothing."
            )
        print(f"[data] train_only (excluded from val and test): {sorted(train_only)}")
    check_coref_calibration(cfg, config_path)
    check_menus(cfg, config_path)
    train_files = _dedupe_paths(
        _split_files(corpora, "train", train_only) + _event_split(event_files, "train"), "train")
    train_data = list(train_files)
    eval_data = _dedupe_paths(
        _split_files(corpora, "val", train_only) + _event_split(event_files, "val"), "val")
    test_data = _dedupe_paths(
        _split_files(corpora, "test", train_only) + _event_split(event_files, "test"), "test")

    declared_replay = {Path(c).name for c in (data.get("replay_corpora") or [])}
    non_replay_train_files = [p for p in train_files if not _is_replay_file(p, declared_replay)]

    # Optional per-category label transforms, applied identically to train/val/test.
    labels_cfg = load_labels_cfg(cfg, config_path)
    fns = _category_fns(labels_cfg)
    passthrough = labels_passthrough(cfg)
    if fns:
        train_data = read_transformed(train_data, fns, passthrough)
        eval_data = read_transformed(eval_data, fns, passthrough)
        test_data = read_transformed(test_data, fns, passthrough)
        if passthrough:
            print(f"[labels] passthrough (labels NOT mapped): {sorted(passthrough)}")
        print(f"[labels] transforms: {', '.join(sorted(fns))}; "
              f"transformed {len(train_data)}/{len(eval_data)}/{len(test_data)} train/val/test records")
    elif _OFFICE_ACE or _ACE_DOCUMENT:
        train_data = _read_records(train_data)
        eval_data = _read_records(eval_data)
        test_data = _read_records(test_data)

    # Streaming source (data.hf_streaming): the train set streams lazily from HF
    # (never written to disk, never fully resident), val/test are bounded in-memory
    # lists capped by label class. Replaces any disk train corpora for this run.
    streaming = bool(data.get("hf_streaming"))
    if streaming:
        if corpora or event_files:
            print("[hf_streaming] note: disk corpora/event_files are ignored for the "
                  "train stream (streaming replaces the train source).")
        train_data, eval_data, test_data = _build_streaming_data(data["hf_streaming"], config)

    # GATE, before a single step: train/val/test must be mutually disjoint.
    # Measured 2026-08-15 these configs were NOT -- joint-boundary-mmbert-137k shared
    # 1,080 documents between train and test (7.03% of the blind set), warmstart-natural
    # 299 (1.95%), every one a corpus leaking into its own splits through row-wise
    # SplitWriter routing. A blind test scored partly on trained documents is not a
    # measurement, so this runs by default; `training.split_hygiene: warn` reproduces a
    # pre-gate run unchanged, and `off` skips it. Placed after the streaming branch
    # because that REPLACES the lists; a streaming train set has no bounded document
    # set to compare, so only its val/test are gated.
    train_data, eval_data, test_data = _enforce_split_hygiene(
        train_data, eval_data, test_data, split_hygiene, is_main, streaming=streaming,
    )
    desc_counts = apply_event_descriptions_file(
        cfg, config_path,
        (() if streaming else (train_data,)) + (eval_data, test_data),
        event_fn=fns.get("events"),
    )
    if desc_counts is not None and is_main:
        print(
            f"[event_descriptions] loaded {cfg.get('event_descriptions_file')}: "
            f"{desc_counts[0]} event descriptions, {desc_counts[1]} role descriptions",
            flush=True,
        )

    # Co-locate the schema on the model so it ships in config.json (best/final
    # checkpoints + HF Hub) and every consumer -- the extractor, the viewer --
    # gets the intended ontology (`default_schema_mode`: dataset | train | union_base).
    # Skipped for streaming (no bounded record set to union over).
    # Every DDP rank runs epoch evaluation and needs the same selection schema.
    if (is_main or _needs_model_schema(cfg)) and not streaming and train_data:
        recs = train_data if isinstance(train_data[0], dict) else _read_records(train_data)
        eval_recs = (
            (eval_data if isinstance(eval_data[0], dict) else _read_records(eval_data))
            if eval_data else None
        )
        target_recs = None
        if config.default_schema_mode == "dataset" and 0 < len(non_replay_train_files) < len(train_files):
            target_recs = (
                read_transformed(non_replay_train_files, fns, passthrough)
                if fns else _read_records(non_replay_train_files)
            )
            apply_event_descriptions_file(cfg, config_path, (target_recs,), event_fn=fns.get("events"))
        model.config.default_schema = resolve_default_schema(
            config.default_schema_mode,
            train_recs=recs,
            target_train_recs=target_recs,
            eval_recs=eval_recs,
            partial_annotation=config.partial_annotation,
            base_schema=base_default_schema,
        )
        sch = model.config.default_schema or {}
        ov = sch.get("open_vocab") or []
        print(f"[schema] mode={config.default_schema_mode} co-located schema -> config.json: "
              f"{len(sch.get('entities') or [])} entity types, "
              f"{len(sch.get('events') or {})} event types, "
              f"{len(sch.get('relations') or [])} relations, "
              f"{len(sch.get('structures') or {})} structures, "
              f"{len(sch.get('classifications') or [])} classification tasks"
              + (f"; open-vocab: {', '.join(ov)}" if ov else ""))

    # Resolve the eval: block (threshold_sweep, windowed chunk_size/chunk_overlap,
    # global_decode, stopwords) into inference settings. See the eval CLI in
    # tools/train/eval.py for scoring a checkpoint without retraining.
    corpus_data = (eval_data + test_data) if streaming else (train_data + eval_data + test_data)
    ev = _parse_eval_settings(cfg, config_path, corpus_data=corpus_data)
    eval_bs = ev["batch_size"]
    eval_thr = ev["threshold"]
    eval_by_language = ev["by_language"]
    threshold_sweep_cfg = ev["threshold_sweep"]
    chunk_size = ev["chunk_size"]
    chunk_overlap = ev["chunk_overlap"]
    global_decode = ev["global_decode"]
    global_decode_config = ev["global_decode_config"]
    eval_stopwords = ev["stopwords"]
    metric_sweep_cfg = ev["metric_sweep"]

    # Ship the label transform and the eval settings in config.json, beside default_schema:
    # labels are an INPUT, so a consumer (viewer, pipeline) must replay the map training
    # applied, and decode the way this model was evaluated.
    model.config.label_map, model.config.inference_defaults = checkpoint_fields(labels_cfg, ev)
    if _ACE_DOCUMENT or getattr(model.config, "ace_document", False):
        model.config.ace_document = _ACE_DOCUMENT
    model.config.label_style = labels_cfg.get("style")
    selection_schema = _selection_schema(cfg, model.config) if eval_data else None
    if is_main:
        print(f"[config] label_map for {sorted(model.config.label_map or {})} and "
              f"inference_defaults {model.config.inference_defaults} -> config.json")

    # metric_sweep: sweep the decision threshold each epoch and select the best
    # checkpoint at its own best threshold. Needed when the loss (bce_posweight)
    # shifts the score distribution so a fixed threshold no longer reflects the
    # model's operating point (metric_for_best at 0.5 becomes near-zero noise).
    if metric_sweep_cfg and eval_data:
        sweep_grid = DEFAULT_THRESHOLD_GRID if metric_sweep_cfg is True else list(metric_sweep_cfg)
        print(f"[metric sweep] per-epoch checkpoint selection sweeps threshold over "
              f"{list(sweep_grid)}, maximizing {config.metric_for_best}")
        compute_metrics_hook = make_sweeping_compute_metrics(
            metric_key=config.metric_for_best,
            thresholds=sweep_grid,
            greater_is_better=config.greater_is_better,
            batch_size=eval_bs, stopwords=eval_stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            selection_schema=selection_schema,
        )
    else:
        compute_metrics_hook = make_compute_metrics(
            batch_size=eval_bs, threshold=eval_thr, stopwords=eval_stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            selection_schema=selection_schema,
        )

    trainer = GLiNER2Trainer(
        model, config,
        eval_data=eval_data,
        compute_metrics=compute_metrics_hook,
    )
    if is_main:
        from gliner2.training.trainer import format_treatment_gate
        gate_msg = format_treatment_gate(trainer.model, trainer.config)
        logging.getLogger(__name__).info(gate_msg)
        print(gate_msg, flush=True)
    prove_vietnamese_splitter(trainer.model)
    prove_indic_splitter(trainer.model)
    if is_main and not streaming:
        # ETA counts records up front; a streaming source has no length.
        from gliner2.training.eta import _count_records as _eta_count
        in_loop_decodes = (
            (len(sweep_grid) if metric_sweep_cfg else 1) if eval_data else 0
        )
        n_val = _eta_count(eval_data)
        n_test = _eta_count(test_data)
        post_passes = 0.0
        if eval_data and threshold_sweep_cfg:
            t_grid = DEFAULT_THRESHOLD_GRID if threshold_sweep_cfg is True else list(threshold_sweep_cfg)
            post_passes += float(len(t_grid))
            if ev.get("event_argument_threshold_sweep") and ev["threshold_per_head"]:
                post_passes += float(len(ev["event_argument_threshold_sweep"]))
        if test_data and n_val > 0 and n_test > 0:
            test_equiv = n_test / n_val
            blind_mult = 2.0 if eval_by_language else 1.0
            if threshold_sweep_cfg and ev["threshold_per_head"]:
                blind_mult += 2.0
            if ev.get("model_schema") not in (False, None):
                blind_mult += 1.0
            post_passes += blind_mult * test_equiv
        estimate_eta(
            model,
            train_data,
            config,
            trainer=trainer,
            eval_data=eval_data,
            eval_batch_size=eval_bs,
            eval_decode_passes=in_loop_decodes,
            post_eval_passes=post_passes,
            global_decode=global_decode,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if is_main:
        _log_composition(train_data, eval_data, test_data, streaming)

    results = trainer.train(train_data=train_data)
    # pprint(results)

    if phase_config is not None:
        main_best = Path(config.output_dir) / "best"
        print(f"[abstention] phase from {main_best}: {phase_config.num_epochs} epoch(s) at dose "
              f"{phase_config.negative_labels_per_dim}, fresh optimizer and LR schedule")
        load = {k: cfg["model"][k] for k in ("architecture", "map_location", "quantize", "compile") if k in cfg["model"]}
        model = _build_model({**load, "pretrained": str(main_best)})
        config = phase_config
        trainer = GLiNER2Trainer(model, config, eval_data=eval_data, compute_metrics=compute_metrics_hook)
        prove_vietnamese_splitter(trainer.model)
        prove_indic_splitter(trainer.model)
        results = trainer.train(train_data=train_data)

    # Only rank 0 writes results and runs the blind test; other ranks are done.
    if not is_main:
        return

    results_path = Path(config.output_dir) / "train_results.json"
    results_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False,
                   default=lambda o: o.to_dict() if hasattr(o, "to_dict") else str(o))
    )
    print(f"[train] Wrote results to {results_path}")

    best = Path(config.output_dir) / "best"
    if not best.is_dir():
        print(f"\n[blind test] No 'best' checkpoint at {best}; skipping.")
        return

    raw_cal_menu = (cfg.get("eval") or {}).get("calibration_menu") or "gold"
    cal_menu = "gold" if raw_cal_menu == "gold_menu" else raw_cal_menu
    cal_min_logit_cfg = ev.get("calibrate_min_field_pair_logit")
    cal_arg_grid_cfg = ev.get("event_argument_threshold_sweep")
    gold_cal: Optional[Dict[str, Any]] = None
    ms_cal: Optional[Dict[str, Any]] = None
    # Assigned only inside the sweep. The model card reads it either way, and a
    # run with no threshold_sweep died here after the blind test was already written.
    per_head: Optional[Dict[str, float]] = None
    if threshold_sweep_cfg and not eval_data:
        print("\n[threshold sweep] No val data; skipping, keeping threshold="
              f"{eval_thr}.")
    elif threshold_sweep_cfg:
        from gliner2.training.eval_metrics import (
            model_schema_summary,
            prepare_model_schema,
            should_score_model_schema,
        )
        thresholds = DEFAULT_THRESHOLD_GRID if threshold_sweep_cfg is True else list(threshold_sweep_cfg)
        print(f"\n[threshold sweep] Loading {best} to calibrate against "
              f"{len(eval_data)} val samples over {thresholds}...")
        sweep_model = AutoExtractor.from_pretrained(str(best))
        base_records = _read_records(eval_data) if eval_data and isinstance(eval_data[0], str) else eval_data
        gold_ds = ExtractorDataset(base_records, shuffle=False, validate=False, expand_argument_coref=False)

        primary_ds = gold_ds
        primary_menus = None
        if cal_menu != "gold" and cal_menu != "model_schema":
            # MENU_SPEC.md: pick the threshold under the menu production will send, not the gold menu.
            menu_records, primary_menus, report = menu_split(cfg, config_path, cal_menu, "val")
            print(f"[threshold sweep] calibrating under menu {cal_menu}: {report}")
            primary_ds = ExtractorDataset(menu_records, shuffle=False, validate=False, expand_argument_coref=False)
        elif cal_menu == "model_schema":
            schema = prepare_model_schema(sweep_model.config)
            if not schema:
                raise SystemExit(
                    "[threshold sweep] eval.calibration_menu=model_schema requires a non-empty "
                    "checkpoint default_schema (e.g. training.default_schema_mode: dataset)."
                )
            primary_menus = [schema] * len(primary_ds)
            print(
                f"[threshold sweep] calibrating under menu model_schema: "
                f"{model_schema_summary(schema)} over {len(primary_ds)} val records"
            )

        primary_cal = _calibrate_threshold(
            sweep_model, primary_ds,
            thresholds=thresholds, eval_bs=eval_bs, eval_stopwords=eval_stopwords,
            chunk_size=chunk_size, chunk_overlap=chunk_overlap,
            global_decode=global_decode, global_decode_config=global_decode_config,
            menus=primary_menus, menu_label=cal_menu,
            threshold_per_head=bool(ev["threshold_per_head"]),
            calibrate_min_field_pair_logit=cal_min_logit_cfg,
            event_argument_thresholds=cal_arg_grid_cfg,
        )
        eval_thr = primary_cal["chosen_threshold"]
        per_head = dict(primary_cal["per_head_thresholds"])

        if cal_menu == "model_schema":
            ms_cal = primary_cal
            print(
                f"[threshold sweep] calibrating menu-matched gold_menu thresholds on "
                f"{len(gold_ds)} val records for gold_menu blind-test passes..."
            )
            gold_cal = _calibrate_threshold(
                sweep_model, gold_ds,
                thresholds=thresholds, eval_bs=eval_bs, eval_stopwords=eval_stopwords,
                chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                global_decode=global_decode, global_decode_config=global_decode_config,
                menus=None, menu_label="gold",
                threshold_per_head=bool(ev["threshold_per_head"]),
                calibrate_min_field_pair_logit=cal_min_logit_cfg,
                event_argument_thresholds=cal_arg_grid_cfg,
            )
        elif cal_menu == "gold":
            gold_cal = primary_cal
            if (
                ev.get("model_schema") not in (False, None)
                and should_score_model_schema(ev.get("model_schema", "auto"), sweep_model.config)
            ):
                schema = prepare_model_schema(sweep_model.config)
                if schema:
                    print(
                        f"[threshold sweep] calibrating menu-matched model_schema thresholds "
                        f"({model_schema_summary(schema)}) on {len(gold_ds)} val records..."
                    )
                    ms_cal = _calibrate_threshold(
                        sweep_model, gold_ds,
                        thresholds=thresholds, eval_bs=eval_bs, eval_stopwords=eval_stopwords,
                        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
                        global_decode=global_decode, global_decode_config=global_decode_config,
                        menus=[schema] * len(gold_ds), menu_label="model_schema",
                        threshold_per_head=bool(ev["threshold_per_head"]),
                        calibrate_min_field_pair_logit=cal_min_logit_cfg,
                        event_argument_thresholds=cal_arg_grid_cfg,
                    )

        sweep_path = best / "threshold_sweep.json"
        sweep_payload: Dict[str, Any] = {
            "chosen_threshold": eval_thr,
            "calibration_menu": cal_menu,
            "per_head_thresholds": per_head,
            "per_head_report": primary_cal["per_head_report"],
            "by_threshold": primary_cal["by_threshold"],
        }
        if "event_argument_by_threshold" in primary_cal:
            sweep_payload["event_argument_by_threshold"] = primary_cal["event_argument_by_threshold"]
        if "chosen_min_field_pair_logit" in primary_cal:
            sweep_payload["chosen_min_field_pair_logit"] = primary_cal["chosen_min_field_pair_logit"]
            sweep_payload["min_field_pair_logit_by_value"] = primary_cal["min_field_pair_logit_by_value"]
        if gold_cal is not None:
            sweep_payload["gold_menu_calibration"] = gold_cal
        if ms_cal is not None:
            sweep_payload["model_schema_calibration"] = ms_cal
        sweep_path.write_text(json.dumps(sweep_payload, indent=2, ensure_ascii=False))
        print(f"[threshold sweep] Wrote {sweep_path}")
        _ship_thresholds(
            best, eval_thr, per_head,
            calibration_menu=cal_menu if cal_menu != "gold" else None,
            chosen_min_field_pair_logit=primary_cal.get("chosen_min_field_pair_logit"),
        )
        del sweep_model

    gd_kwargs = dict(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap,
        global_decode=global_decode, global_decode_config=global_decode_config,
    )
    # BEFORE the blind test, so the test scores the merge setting that ships in config.json.
    if (cfg.get("eval") or {}).get("coref_calibration"):
        calibrate_coref(best, cfg, config_path, eval_bs, dict(threshold=eval_thr, **gd_kwargs))

    gold_test_thr = gold_cal["chosen_threshold"] if gold_cal is not None else eval_thr
    gold_test_per_head = (
        dict(gold_cal["per_head_thresholds"]) if gold_cal is not None else _read_per_head_picks(best)
    )
    gold_gd_kwargs = dict(gd_kwargs)
    if gold_cal is not None and gold_cal.get("chosen_min_field_pair_logit") is not None:
        gold_gd_kwargs["boundary_overrides"] = {
            "record_field_min_pair_logit": float(gold_cal["chosen_min_field_pair_logit"])
        }

    test_metrics = _run_blind_test(best, test_data, eval_bs, gold_test_thr, eval_by_language, gold_gd_kwargs)
    menu_mode = (cfg.get("eval") or {}).get("menu") or "gold"
    if test_metrics and menu_mode != "gold":
        # MENU_SPEC.md: the gold keys stay (every published number is gold-menu); the configured menu's
        # numbers go beside them, under by_menu.
        print(f"\n[blind test] scoring again under menu {menu_mode}")
        test_metrics["by_menu"] = {menu_mode: score_under_menu(
            AutoExtractor.from_pretrained(str(best)), cfg, config_path, menu_mode, "test", eval_bs, eval_thr, gd_kwargs)}
    if test_metrics and not _ACE_DOCUMENT and merge_shipped(best):
        # The shipped merge changes event identity, so these numbers are not comparable with a base that
        # decoded one event per mention. Score the SAME test once more with the merge off, beside them.
        print("\n[blind test] coreference merge ships in config.json: scoring again with it OFF (comparable to eb19)")
        off_overrides = dict(gold_gd_kwargs.get("boundary_overrides") or {})
        off_overrides["record_merge_coreferent"] = "off"
        test_metrics["coref_merge_off"] = _run_blind_test(
            best, test_data, eval_bs, gold_test_thr, eval_by_language,
            dict(gd_kwargs, boundary_overrides=off_overrides))
    if test_metrics and gold_test_per_head and ev["threshold_per_head"]:
        test_metrics["per_head"] = _per_head_pass(
            best, test_data, dict(ev, threshold=gold_test_thr), gold_test_per_head, gold_gd_kwargs
        )
    if test_metrics:
        ms_test_thr = ms_cal["chosen_threshold"] if ms_cal is not None else eval_thr
        ms_test_per_head = (
            dict(ms_cal["per_head_thresholds"])
            if ms_cal is not None
            else (_read_per_head_picks(best, menu="model_schema") or gold_test_per_head)
        )
        ms_test = _model_schema_pass(
            best, test_data, dict(ev, threshold=ms_test_thr), ms_test_per_head, gd_kwargs,
            threshold_overridden=False, split_label="blind test",
        )
        if ms_test:
            test_metrics["model_schema"] = ms_test
        if gold_cal is not None:
            test_metrics["gold_menu_calibration"] = _calibration_summary(gold_cal)
        if ms_cal is not None:
            test_metrics["model_schema_calibration"] = _calibration_summary(ms_cal)

    if test_metrics:
        # The runners publish THIS file, so it is the one an A/B verdict is read from.
        test_metrics["eval_provenance"] = _eval_provenance(
            threshold=gold_test_thr, full_menu=False, menu_negatives=0, split="test",
            records=len(test_data), checkpoint=best, config_path=config_path,
            per_head_thresholds=gold_test_per_head or None,
            model_schema=bool(test_metrics.get("model_schema")),
            calibration_menu=cal_menu,
        )
        metrics_path = Path(config.output_dir) / "test_metrics.json"
        metrics_path.write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False))
        best_metrics_path = best / "test_metrics.json"
        best_metrics_path.write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False))
        print(f"\n[blind test] Wrote metrics to {metrics_path} and {best_metrics_path}")
    else:
        print("[blind test] No metrics produced (empty test set?).")

    # ----- model card (best/ exists at this point) -----
    _write_model_card(
        cfg, config, corpora, event_files, results, test_metrics, best,
        threshold=eval_thr, threshold_calibrated=bool(threshold_sweep_cfg), per_head_thresholds=per_head,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GLiNER2 from a YAML config.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    args = parser.parse_args()
    main(args.config)
