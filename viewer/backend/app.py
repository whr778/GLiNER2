"""FastAPI backend for the GLiNER2 extraction viewer.

Loads a GLiNER2 model and exposes extraction over the long-document path so the
frontend can render entities, relations, events, classifications, and
structures. Reuses gliner2's ``Schema.from_dict`` + ``batch_extract_long`` (the
same call as ``tools/infer.py``); the library itself is untouched.

Run: ``uv run uvicorn app:app --reload --port 8000`` (from viewer/backend/).
The default model and the data/model roots are read from ``viewer/config.yaml``
(see ``config.py`` / ``viewer/config.example.yaml``); ``GLINER2_MODEL`` overrides
the default model.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import socket
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

import config

# Log through uvicorn's configured logger so lines like "Loaded model ... on
# device mps" actually surface in the server console (a bare getLogger has no
# handler under uvicorn and is swallowed).
logger = logging.getLogger("uvicorn.error")

DEFAULT_MODEL = config.default_model()

# Loaded models cached by id (loading torch weights is expensive), bounded LRU.
_models: "OrderedDict[Any, Any]" = OrderedDict()
_MODEL_LOCK = threading.Lock()
MAX_LOADED_MODELS = max(1, int(os.environ.get("GLINER2_MAX_LOADED_MODELS", "4")))


def _map_location(requested: Optional[str]) -> Optional[str]:
    """Requested device -> from_pretrained map_location. ``None``/``auto`` lets the
    library pick (CUDA -> MPS -> CPU); an unavailable accelerator falls back to
    auto rather than erroring. Note: for many-label event models MPS is markedly
    slower than CPU (per-op sync overhead), so 'cpu' is often the fast choice."""
    import torch

    if requested in (None, "", "auto"):
        return None
    if requested == "cuda" and not torch.cuda.is_available():
        return None
    if requested == "mps" and not torch.backends.mps.is_available():
        return None
    return requested


def get_model(model_id: str, device: Optional[str] = None, word_splitter: Optional[str] = None):
    # AutoExtractor, not GLiNER2: `GLiNER2` IS the span class, so loading a
    # boundary checkpoint through it dies on `config.max_width` -- a span-only
    # field -- long after the download succeeded. The error names the config and
    # reads like a bad repo id, which it is not. `ekf.py` already used
    # AutoExtractor; this loader was the last span-only path in the viewer.
    from gliner2 import AutoExtractor

    from models import hub_load_kwargs, resolve_local_checkpoint

    map_location = _map_location(device)
    extra = hub_load_kwargs(model_id)
    ws = (word_splitter or "").strip()
    if ws:
        extra["word_splitter"] = ws
    repo = model_id.split("@", 1)[0] if "@" in model_id else model_id
    repo = resolve_local_checkpoint(repo)
    key = (repo, extra.get("subfolder", ""), extra.get("word_splitter", ""), map_location or "auto")
    with _MODEL_LOCK:
        if key in _models:
            _models.move_to_end(key)
            return _models[key]
        model = AutoExtractor.from_pretrained(repo, map_location=map_location, **extra)
        dev = next(model.parameters()).device
        logger.info(
            "Loaded model %s subfolder=%s on device %s (requested %s)",
            model_id, extra.get("subfolder") or "<root>", dev, device or "auto",
        )
        while len(_models) >= MAX_LOADED_MODELS:
            _models.popitem(last=False)
        _models[key] = model
        return model


@asynccontextmanager
async def _lifespan(_app):
    import jobs

    jobs.load()
    jobs.start(_run_inference_job)
    yield
    jobs.stop()


app = FastAPI(title="GLiNER2 Viewer API", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    # The frontend proxies /api/* to this backend same-origin (see the viewer's
    # next.config.mjs), so browser calls need no CORS. This localhost allowlist
    # only covers pointing a browser directly at the backend during local dev;
    # it deliberately does NOT allow arbitrary cross-origin reads of this
    # unauthenticated API.
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Options(BaseModel):
    # ``model`` collides with pydantic's protected ``model_`` namespace; allow it.
    model_config = ConfigDict(protected_namespaces=())
    # None = the checkpoint's inference_defaults, else the viewer fallback.
    threshold: Optional[float] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    global_decode: Optional[bool] = None
    beam_width: int = 8
    model: Optional[str] = None
    device: Optional[str] = None  # auto | cpu | mps | cuda (unavailable -> auto)
    word_splitter: Optional[str] = None
    include_coref: bool = False
    link_arguments: bool = False
    no_label_map: bool = False
    tasks: Optional[str] = None
    # TODO 19/22: the record (instance) gate and the argument (field) gate, separate from
    # the span threshold. None = the model's own setting (its checkpoint config).
    record_threshold: Optional[float] = None
    argument_threshold: Optional[float] = None
    # None keeps the checkpoint. Same fields as infer.py --merge-coreferent / --coref-threshold.
    merge_coreferent: Optional[Literal["off", "args", "link"]] = None
    coref_threshold: Optional[float] = None
    # None keeps the checkpoint's entity_coref_threshold. A number replaces it for
    # this request, including in-engine cluster context.
    entity_coref_threshold: Optional[float] = None
    # None keeps the checkpoint's argument-coref match, copy, and minimum score.
    argument_coref_match: Optional[Literal["strict", "relaxed"]] = None
    argument_coref_copy: Optional[Literal["all", "canonical", "gated", "none"]] = None
    argument_coref_min_score: Optional[float] = None
    # Per-head operating thresholds from config.json (entity, relation, classification, structure, event).
    per_head_thresholds: Optional[Dict[str, float]] = None
    # Strip leading stopwords/articles from extracted spans.
    head_spans: bool = False


class ExtractRequest(BaseModel):
    # Accept the JSON key ``schema`` without shadowing BaseModel.schema.
    model_config = ConfigDict(populate_by_name=True)
    text: str
    input_schema: Dict[str, Any] = Field(alias="schema")
    options: Options = Field(default_factory=Options)


class UrlRequest(BaseModel):
    url: str


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "default_model": DEFAULT_MODEL,
        "data_root": str(config.data_root()),
        "models_root": str(config.models_root()),
        "loaded_models": list(_models),
    }


def _declare_records(input_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Give every structure an explicit ``mode``/``anchor`` when it has none.

    On the BOUNDARY architecture a structure without record metadata cannot be decoded,
    and the failure is SILENT -- the extraction returns ``{}`` with no error, which in the
    viewer reads as "this model found nothing" rather than "this schema was undecodable".
    Measured on `whr778/gliner2-tr-dose-15000`, same text and threshold:

        without mode/anchor -> {}
        with mode/anchor    -> {'casualty_report': [{'dead': '22', 'injured': '40', ...}]}

    Declaring it is safe on span models, whose legacy structure path ignores the metadata
    -- `build_casualty_schema` records that plain and declared schemas give byte-identical
    output there. So this defaults rather than asking the user to know which architecture
    they loaded. An explicit mode in the request is always left alone.
    """
    structures = input_schema.get("structures")
    if not isinstance(structures, dict):
        return input_schema
    out = dict(input_schema)
    out["structures"] = {}
    for name, spec in structures.items():
        if not isinstance(spec, dict) or spec.get("mode"):
            out["structures"][name] = spec
            continue
        fields = spec.get("fields") or []
        first = next((f.get("name") for f in fields if isinstance(f, dict) and f.get("name")), None)
        spec = dict(spec, mode="natural")
        if first and not spec.get("anchor"):
            spec["anchor"] = first
        out["structures"][name] = spec
    return out



_GATE_LOCK = threading.Lock()
# apply_boundary_overrides only writes keys. A checkpoint that omitted one
# has to have that key removed again, or the override stays on the cached model.
_DROP = object()


def _resolved_decode(model, options: "Options") -> Dict[str, Any]:
    """Each setting: the request if set, else the checkpoint, else the viewer fallback.

    An omitted threshold also takes ``per_head_thresholds`` from the checkpoint,
    matching ``tools/infer.py``. An explicit threshold leaves per-head off unless
    the request sent them.
    """
    stored = getattr(getattr(model, "config", None), "inference_defaults", None) or {}
    omitted = options.threshold is None
    per_head = options.per_head_thresholds
    if per_head is None and omitted:
        stored_heads = stored.get("per_head_thresholds")
        per_head = dict(stored_heads) if stored_heads else None
    return {
        "threshold": stored.get("threshold", 0.5) if omitted else options.threshold,
        "chunk_size": options.chunk_size if options.chunk_size is not None else stored.get("chunk_size", 384),
        "chunk_overlap": options.chunk_overlap if options.chunk_overlap is not None else stored.get("chunk_overlap", 128),
        "global_decode": bool(stored.get("global_decode", False) if options.global_decode is None else options.global_decode),
        "per_head_thresholds": per_head,
    }


def _narrow_schema(schema: Dict[str, Any], tasks: Optional[str]) -> Dict[str, Any]:
    if not tasks:
        return schema
    keep = {t.strip() for t in tasks.split(",") if t.strip()}
    if "events" in keep:
        keep.update({"event_descriptions", "event_role_descriptions"})
    if "entities" in keep:
        keep.add("entity_attributes")
    return {k: v for k, v in schema.items() if k in keep}


@lru_cache(maxsize=1)
def _role_types() -> Dict[str, Dict[str, List[str]]]:
    from pathlib import Path
    from gliner2.inference.argument_links import load_role_types

    return load_role_types(str(Path(__file__).resolve().parents[2] / "tools/train/config/labels/role_types.json"))


def _maybe_link_arguments(result: Dict[str, Any], enabled: bool) -> Dict[str, Any]:
    if not enabled:
        return result
    from gliner2.inference.argument_links import link_arguments

    return link_arguments(result, _role_types())


def _gate_overrides(options: "Options") -> Dict[str, Any]:
    """Boundary-head overrides for this request's record and argument gates (TODO 19/22).

    Merge fields match ``infer.py --merge-coreferent`` and ``--coref-threshold``.
    None leaves the checkpoint's ``record_merge_coreferent`` and threshold.
    A set entity-coref cutoff and argument-coref match, copy, and minimum score
    are written the same way, so decode and the post-pass share one request.
    """
    ov: Dict[str, Any] = {}
    if options.record_threshold is not None:
        ov.update(record_anchor_threshold=options.record_threshold,
                  record_anchor_proposal_threshold=options.record_threshold,
                  record_anchor_threshold_wins=True)
    if options.argument_threshold is not None:
        ov.update(record_field_threshold=options.argument_threshold, record_field_threshold_wins=True)
    if options.merge_coreferent is not None:
        ov["record_merge_coreferent"] = options.merge_coreferent
    if options.coref_threshold is not None:
        ov["record_coref_link_threshold"] = options.coref_threshold
    if options.entity_coref_threshold is not None:
        ov["entity_coref_threshold"] = options.entity_coref_threshold
    if options.argument_coref_match is not None:
        ov["record_argument_coref_match"] = options.argument_coref_match
    if options.argument_coref_copy is not None:
        ov["record_argument_coref_copy"] = options.argument_coref_copy
    if options.argument_coref_min_score is not None:
        ov["record_argument_coref_min_score"] = options.argument_coref_min_score
    return ov


def _argument_coref_modes(options: "Options", model) -> tuple:
    """Match, copy, and minimum score: the request, then the checkpoint."""
    settings = getattr(model, "boundary_settings", None)
    match_mode = options.argument_coref_match or getattr(settings, "record_argument_coref_match", "strict")
    copy_mode = options.argument_coref_copy or getattr(settings, "record_argument_coref_copy", "all")
    if options.argument_coref_min_score is not None:
        min_score = float(options.argument_coref_min_score)
    else:
        min_score = float(getattr(settings, "record_argument_coref_min_score", 0.0) or 0.0)
    return str(match_mode), str(copy_mode), min_score


def _attach_entity_coref(
    model,
    text: str,
    result: Dict[str, Any],
    threshold: float,
    *,
    match_mode: Optional[str] = None,
    copy_mode: Optional[str] = None,
    min_score: Optional[float] = None,
) -> Dict[str, Any]:
    """Cluster predicted mentions when decode did not already write ``coref_clusters``.

    The same call as ``infer.py --entity-coref``. Copy mode decides which cluster
    mentions are added onto a linked argument: all, the canonical mention, the
    gated mentions, or none.
    """
    if getattr(model, "mention_link", None) is None:
        raise HTTPException(
            status_code=422,
            detail="entity mention clusters need a checkpoint with a trained mention link",
        )
    from gliner2.inference.entity_coref import candidate_mentions, resolve

    mentions = candidate_mentions(text, result.get("entities"), result.get("event_extraction"))
    result["coref_clusters"] = [
        c for c in resolve(model, text, mentions, threshold) if len(c) > 1
    ]
    from gliner2.inference.argument_coref import attach_argument_clusters
    settings = getattr(model, "boundary_settings", None)
    if match_mode is None:
        match_mode = getattr(settings, "record_argument_coref_match", "strict")
    if copy_mode is None:
        copy_mode = getattr(settings, "record_argument_coref_copy", "all")
    if min_score is None:
        min_score = float(getattr(settings, "record_argument_coref_min_score", 0.0) or 0.0)
    attach_argument_clusters(
        result, match_mode=match_mode, copy_mode=copy_mode, min_member_score=min_score
    )
    return result


def _coref_from_boundary(bh: Dict[str, Any]) -> Dict[str, Any]:
    """Coreference fields the model row and the controls read from config.json.

    Absent match, copy, and minimum score are the head's own defaults. An absent
    entity cutoff is null, which leaves clustering to whatever the checkpoint stored.
    """
    raw = bh.get("entity_coref_threshold")
    threshold = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else None
    return {
        "record_merge_coreferent": bh.get("record_merge_coreferent") or "off",
        "record_coref_link": bool(bh.get("record_coref_link")),
        "record_coref_link_threshold": float(bh.get("record_coref_link_threshold", 0.5)),
        "entity_coref_link": bool(bh.get("entity_coref_link")),
        "entity_coref_threshold": threshold,
        "record_argument_coref_match": bh.get("record_argument_coref_match") or "strict",
        "record_argument_coref_copy": bh.get("record_argument_coref_copy") or "all",
        "record_argument_coref_min_score": float(bh.get("record_argument_coref_min_score") or 0.0),
        "record_cluster_context": bool(bh.get("record_cluster_context")),
    }


def _requested_coref_cutoff(options: "Options", model) -> Optional[float]:
    """The cutoff for a post-pass, or None when this request should not add one.

    A cutoff override is that number. A match, copy, or minimum-score override
    with no cutoff uses the checkpoint's, so copy mode ``none`` still records
    clusters when the engine left them off. No override leaves the decode result.
    """
    if options.entity_coref_threshold is not None:
        return options.entity_coref_threshold
    if (
        options.argument_coref_match is None
        and options.argument_coref_copy is None
        and options.argument_coref_min_score is None
    ):
        return None
    settings = getattr(model, "boundary_settings", None)
    cutoff = getattr(settings, "entity_coref_threshold", None)
    return float(cutoff) if cutoff is not None else None


def _finish_entity_coref(model, texts, results, options: "Options"):
    """Cluster only when this request asked for it and decode left ``coref_clusters`` off.

    The cutoff is applied to the model before decode, so a checkpoint that already
    clusters uses that cutoff and writes the key itself. A second attach would
    replace those clusters. Copy mode ``none`` with the other in-engine switches
    off leaves the key unset, and this pass writes it at the same cutoff.
    """
    threshold = _requested_coref_cutoff(options, model)
    if threshold is None:
        return results
    match_mode, copy_mode, min_score = _argument_coref_modes(options, model)
    finished = []
    for text, result in zip(texts, results):
        if isinstance(result, dict) and "coref_clusters" in result:
            finished.append(result)
            continue
        attached = _attach_entity_coref(
            model, text, result, threshold,
            match_mode=match_mode, copy_mode=copy_mode, min_score=min_score,
        )
        if options.head_spans:
            from gliner2.inference.head_spans import strip_leading_stopwords_from_results
            attached = strip_leading_stopwords_from_results(attached)
        finished.append(attached)
    return finished


def _apply_gates(model, gates: Dict[str, Any]) -> Dict[str, Any]:
    """Apply gates to a boundary model; return the overrides that restore its prior state.

    A key the checkpoint did not have is returned as ``_DROP``. The restore call
    removes it and rebuilds the head, because ``apply_boundary_overrides`` cannot
    delete a key it just wrote.
    """
    current = getattr(model.config, "boundary_head", None)
    if not gates or not current:
        return {}
    from gliner2.training.eval_metrics import apply_boundary_overrides
    drops = [k for k, v in gates.items() if v is _DROP]
    present = {k: v for k, v in gates.items() if v is not _DROP}
    if drops:
        current = {k: v for k, v in current.items() if k not in drops}
        model.config.boundary_head = current
    restore = {k: current[k] if k in current else _DROP for k in present}
    if present:
        apply_boundary_overrides(model, present)
    elif drops and current:
        key = next(iter(current))
        apply_boundary_overrides(model, {key: current[key]})
    return restore


def _run_inference_job(job) -> None:
    """Decode one queued job on the cached model. The gate lock is held for the whole job."""
    import jobs
    from gliner2.inference.global_decode import GlobalDecodeConfig
    from gliner2.inference.schema import Schema

    opts = Options(**(job.options or {}))
    model = get_model(job.model, opts.device, opts.word_splitter)
    decode = _resolved_decode(model, opts)
    job.label_map = None if opts.no_label_map else getattr(model.config, "label_map", None)
    job.label_style = None if opts.no_label_map else getattr(model.config, "label_style", None)
    job.ran_on = str(next(model.parameters()).device)
    if opts.merge_coreferent == "link":
        bh = getattr(model.config, "boundary_head", None) or {}
        if not bh.get("record_coref_link"):
            raise RuntimeError("trigger merge link needs a checkpoint trained with record_coref_link")

    def predict(texts, schemas):
        narrowed = [_narrow_schema(schema, opts.tasks) for schema in schemas]
        active = [i for i, schema in enumerate(narrowed) if schema]
        if not active:
            return [{} for _ in texts]
        active_texts = [texts[i] for i in active]
        prepared = [Schema.from_dict(_declare_records(narrowed[i])) for i in active]
        got = model.batch_extract_long(
            active_texts,
            prepared,
            batch_size=len(active),
            threshold=decode["threshold"],
            chunk_size=decode["chunk_size"],
            chunk_overlap=decode["chunk_overlap"],
            include_spans=True,
            include_confidence=True,
            global_decode=decode["global_decode"],
            global_decode_config=GlobalDecodeConfig(beam_width=opts.beam_width),
            per_head_thresholds=decode["per_head_thresholds"],
            head_spans=opts.head_spans,
            include_coref=opts.include_coref,
        )
        got = [_maybe_link_arguments(row, opts.link_arguments) for row in got]
        got = _finish_entity_coref(model, active_texts, got, opts)
        out: List[Dict[str, Any]] = [{} for _ in texts]
        for i, row in zip(active, got):
            out[i] = row
        return out

    with _GATE_LOCK:
        restore = _apply_gates(model, _gate_overrides(opts))
        try:
            jobs.execute(job, predict)
        finally:
            _apply_gates(model, restore)


@app.post("/extract")
def extract(req: ExtractRequest) -> Dict[str, Any]:
    from gliner2.inference.global_decode import GlobalDecodeConfig
    from gliner2.inference.label_map import apply_label_map
    from gliner2.inference.schema import Schema

    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text is empty")

    # Strip stray whitespace/newlines (a trailing \r from a shell pipeline makes
    # os.path.isdir False -> gliner2 treats it as an HF id -> cryptic
    # HFValidationError on a path that otherwise looks correct).
    model_id = (req.options.model or DEFAULT_MODEL).strip()
    from models import touch_model
    touch_model(model_id)
    try:
        model = get_model(model_id, req.options.device, req.options.word_splitter)
    except Exception as e:  # noqa: BLE001 - surface the real load error, not a bare 500
        raise HTTPException(
            status_code=502,
            detail=(
                f"could not load model '{model_id}': {e}. Pass a local checkpoint "
                "directory that exists in the server (see GET /models for valid "
                "paths) or a HuggingFace repo id 'namespace/name'."
            ),
        ) from e
    # Labels are an INPUT: send the spellings this model trained on (its config.label_map).
    decode = _resolved_decode(model, req.options)
    label_map = None if req.options.no_label_map else getattr(model.config, "label_map", None)
    label_style = None if req.options.no_label_map else getattr(model.config, "label_style", None)
    input_schema, label_map_applied = apply_label_map(req.input_schema, label_map, label_style)
    narrowed_schema = _narrow_schema(input_schema, req.options.tasks)
    if req.options.tasks and not narrowed_schema:
        raise HTTPException(status_code=422, detail="tasks filter left no schema sections")
    try:
        schema = Schema.from_dict(_declare_records(narrowed_schema))
    except Exception as e:  # noqa: BLE001 - surface schema errors to the client
        raise HTTPException(status_code=422, detail=f"invalid schema: {e}") from e
    gates = _gate_overrides(req.options)
    if req.options.merge_coreferent == "link":
        bh = getattr(model.config, "boundary_head", None) or {}
        if not bh.get("record_coref_link"):
            raise HTTPException(
                status_code=422,
                detail="trigger merge link needs a checkpoint trained with record_coref_link",
            )
    try:
        # The cached model is shared across requests: apply this request's gates, extract,
        # and restore, under one lock so a concurrent request never sees another's gates.
        with _GATE_LOCK:
            restore = _apply_gates(model, gates)
            try:
                result = model.batch_extract_long(
                    [req.text],
                    schema,
                    threshold=decode["threshold"],
                    chunk_size=decode["chunk_size"],
                    chunk_overlap=decode["chunk_overlap"],
                    include_spans=True,
                    include_confidence=True,
                    global_decode=decode["global_decode"],
                    global_decode_config=GlobalDecodeConfig(beam_width=req.options.beam_width),
                    per_head_thresholds=decode["per_head_thresholds"],
                    head_spans=req.options.head_spans,
                    include_coref=req.options.include_coref,
                )[0]
                result = _maybe_link_arguments(result, req.options.link_arguments)
                result = _finish_entity_coref(model, [req.text], [result], req.options)[0]
            finally:
                _apply_gates(model, restore)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - surface extraction errors to the client
        raise HTTPException(status_code=500, detail=f"extraction failed: {e}") from e
    device = str(next(model.parameters()).device)
    return {"text": req.text, "result": result, "device": device,
            "label_map_applied": label_map_applied}


def _validate_import_url(url: str) -> str:
    """Allow only public http(s) URLs; refuse local, private, link-local, or non-HTTP targets."""
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise HTTPException(status_code=400, detail="url must be an http or https URL with a hostname")
    try:
        infos = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"could not resolve host '{parsed.hostname}': {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
            raise HTTPException(status_code=400, detail=f"refused non-public target address: {parsed.hostname}")
    return url.strip()


@app.post("/import-url")
def import_url(req: UrlRequest) -> Dict[str, str]:
    import trafilatura

    target = _validate_import_url(req.url)
    downloaded = trafilatura.fetch_url(target)
    if not downloaded:
        raise HTTPException(status_code=400, detail=f"could not fetch: {target}")
    text = trafilatura.extract(downloaded, include_comments=False, include_tables=False)
    if not text or not text.strip():
        raise HTTPException(status_code=422, detail="no extractable text at that url")
    return {"text": text}


@app.get("/presets")
def presets() -> Dict[str, Any]:
    from presets import list_presets

    return {"presets": list_presets()}


class ModelEntry(BaseModel):
    path: str
    label: Optional[str] = None


@app.get("/models")
def get_models() -> Dict[str, Any]:
    from models import list_models

    return {"models": list_models(DEFAULT_MODEL), "default_model": DEFAULT_MODEL}


@app.post("/models/used")
def mark_model_used(entry: ModelEntry) -> Dict[str, Any]:
    from models import list_models, touch_model

    if not entry.path.strip():
        raise HTTPException(status_code=400, detail="path is empty")
    touch_model(entry.path)
    return {"models": list_models(DEFAULT_MODEL)}


@app.get("/model-schema")
def model_schema(model: str) -> Dict[str, Any]:
    """The extraction schema co-located in a model's config, if any.

    Read from config.json only (no weights loaded) so the frontend can offer the
    model's own ontology the instant a model is selected. ``None`` for models
    saved before schemas were co-located; the frontend then falls back to
    corpus-name matching.
    """
    from gliner2.configuration import ExtractorConfig
    from models import hub_load_kwargs, resolve_local_checkpoint

    repo = model.split("@", 1)[0] if "@" in model else model
    repo = resolve_local_checkpoint(repo)
    try:
        cfg = ExtractorConfig.from_pretrained(repo, **hub_load_kwargs(model))
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail=f"could not read config.json for '{model}' (resolved '{repo}'): {exc}",
        ) from exc
    bh = getattr(cfg, "boundary_head", None) or {}
    shipped = getattr(cfg, "default_schema", None)
    runnable, fit = shipped, {"max_len": getattr(cfg, "max_len", None), "schema_tokens": None, "fits": True, "dropped": []}
    if shipped:
        from gliner2.inference.schema_fit import fit_schema
        scaffolded = dict(shipped)
        open_vocab = list(scaffolded.pop("open_vocab", None) or [])
        if "entities" in open_vocab and "entities" not in scaffolded:
            scaffolded["entities"] = ["*"]
        runnable, fit = fit_schema(cfg, scaffolded, repo, hub_load_kwargs(model))
        if open_vocab:
            runnable = dict(runnable or {})
            runnable["open_vocab"] = open_vocab
    return {"model": model, "schema": shipped,
            "runnable_schema": runnable,
            "schema_fit": fit,
            # The model's own gates; None means "follows the span threshold".
            "record_defaults": {
                "record_threshold": bh.get("record_anchor_threshold") if bh.get("record_anchor_threshold_wins") else None,
                "argument_threshold": bh.get("record_field_threshold") if bh.get("record_field_threshold_wins") else None,
                "boundary": bool(bh)},
            "coref": _coref_from_boundary(bh),
            "inference_defaults": getattr(cfg, "inference_defaults", None),
            "has_label_map": bool(getattr(cfg, "label_map", None))}


@app.get("/model-card")
def model_card(model: str) -> Dict[str, Any]:
    """Metrics stored with a checkpoint.

    ``card`` is the same text as tools/train/format_metrics.py. ``view`` is
    those same fields for the popup. Reads the JSON files only. Does not load
    weights.
    """
    import sys
    from pathlib import Path

    train = Path(__file__).resolve().parents[2] / "tools" / "train"
    if str(train) not in sys.path:
        sys.path.insert(0, str(train))
    import format_metrics
    from models import hub_load_kwargs, resolve_local_checkpoint

    raw = (model or "").strip()
    repo = raw.split("@", 1)[0] if "@" in raw else raw
    repo = resolve_local_checkpoint(repo)
    extra = hub_load_kwargs(raw)
    try:
        title, files = format_metrics.load(repo, subfolder=extra.get("subfolder"))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "model": model,
        "card": format_metrics.format_card(title, files),
        "view": format_metrics.structure_card(title, files),
    }


@app.post("/models")
def create_model(entry: ModelEntry) -> Dict[str, Any]:
    from catalog import upsert
    from models import add_model, entry_id, list_models, resolve_local_checkpoint

    if not entry.path.strip():
        raise HTTPException(status_code=400, detail="path is empty")
    try:
        add_model(entry.path, entry.label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"could not save models.json: {exc}") from exc
    models = list_models(DEFAULT_MODEL)
    raw = entry.path.strip()
    repo, sep, sub = raw.partition("@")
    resolved = resolve_local_checkpoint(repo)
    key = entry_id({"path": resolved, "subfolder": sub.strip()}) if sep else resolved
    match = next((m for m in models if m["id"] == key or m["id"] == raw), None)
    if match is None and not sep:
        by_path = [m for m in models if m["path"] == resolved]
        if len(by_path) == 1:
            match = by_path[0]
    upsert(match["id"] if match else key, label=(match or {}).get("label") or entry.label, source=(match or {}).get("source"))
    return {"models": models}


@app.delete("/models")
def delete_model(path: str) -> Dict[str, Any]:
    from catalog import drop
    from models import list_models, remove_model

    remove_model(path)
    models = list_models(DEFAULT_MODEL)
    if not any((m.get("id") or m["path"]) == path.strip() for m in models):
        drop(path)
    return {"models": models}


class RefreshRequest(BaseModel):
    path: Optional[str] = None
    hub: bool = False
    owner: str = "whr778"


@app.get("/catalog")
def get_catalog(q: str = "", language: str = "", task: str = "") -> Dict[str, Any]:
    from catalog import search
    from models import list_models

    models = list_models(DEFAULT_MODEL)
    return {"models": search(models, q=q, language=language, task=task)}


@app.post("/models/refresh")
def refresh_models(req: Optional[RefreshRequest] = None) -> Dict[str, Any]:
    """Re-read one model card, or the whole list. ``hub`` also syncs published Hub ids."""
    req = req or RefreshRequest()
    from catalog import refresh_listed, upsert
    from models import _load_saved, add_model, list_models

    hub = None
    if req.hub:
        from sync_hub_models import sync_owner
        try:
            hub = sync_owner(req.owner, write=False, saved=_load_saved())
        except Exception as exc:  # noqa: BLE001 - surface the Hub error, keep local refresh
            raise HTTPException(status_code=502, detail=f"Hub refresh failed: {exc}") from exc
        for entry in hub.get("added") or []:
            add_model(entry["path"], entry.get("label"))
    models = list_models(DEFAULT_MODEL)
    if req.path:
        key = req.path.strip()
        match = next((m for m in models if (m.get("id") or m["path"]) == key), None)
        if match is None and "@" not in key:
            by_path = [m for m in models if m["path"] == key]
            if len(by_path) == 1:
                match = by_path[0]
        if match is None:
            raise HTTPException(status_code=404, detail=f"model is not registered: {key}")
        row = upsert(match.get("id") or match["path"], label=match.get("label"), source=match.get("source"))
        return {"models": models, "catalog": [row], "hub": hub}
    catalog = refresh_listed(models)
    return {"models": models, "catalog": catalog, "hub": hub}

# --------------------------------------------------------------------------- #
# EKF tracking (news feed -> observations -> tracked timeline)
# --------------------------------------------------------------------------- #
class EkfRequest(BaseModel):
    """A tracking run. Defaults mirror tools/ekf_showcase/run_pipeline.py."""
    model_config = ConfigDict(protected_namespaces=())

    feed: str
    truth: Optional[str] = None
    gate_model: str = "fastino/gliner2-base-v1"
    casualty_model: str = "whr778/gliner2-base-v1-casualty-docee"
    event_model: Optional[str] = None
    window: str = "article"          # article | lead | event | long
    normalizer: str = "hybrid"
    gate_threshold: float = 0.5
    event_threshold: float = 0.3
    grid_step: float = 6.0
    device: Optional[str] = "cpu"
    limit: int = 0
    # Everything below was READ by ekf.py and never DECLARED here, so model_dump() dropped
    # it and the runner silently used its fallback. `associate` was the worst case: the
    # viewer could not associate at all, which is the failure association exists to fix
    # (multi-event nRMSE 102 -> 27.975). Declared 2026-08-20.
    associate: str = "none"          # none | type | type+location | envelope | record
    rollup: Optional[str] = None     # None resolves one beside the feed; "" disables
    lead_chars: int = 1100
    envelope_margin: int = 60
    chunk_size: int = 200            # --window long: the framing curve's band, not 384
    chunk_overlap: int = 50
    # Drop observations above the largest credible toll for THIS event, before tracking.
    # 0 disables. On Helene a ceiling of 2,000 removes a 94,000 that is Asheville's
    # POPULATION and takes ungated per-place error 378.809 -> 18.190.
    max_plausible: float = 0.0
    # Reject casualty figures whose nearest date predates this year. 0 disables. Needed by
    # Turkiye: without it the 1999 Izmit toll was tracked as a 2023 figure in every
    # configuration. Read but never declared until 2026-08-30, so it silently did nothing.
    event_year: int = 0


class JobRequest(BaseModel):
    """A text extraction or a JSONL evaluation. The response is the ticket, not the result."""
    model_config = ConfigDict(populate_by_name=True)
    kind: Literal["text", "jsonl"]
    text: Optional[str] = None
    path: Optional[str] = None
    schema_mode: Literal["gold", "panel"] = "panel"
    input_schema: Dict[str, Any] = Field(default_factory=dict, alias="schema")
    options: Options = Field(default_factory=Options)
    limit: int = 0


@app.get("/datasets")
def datasets(q: str = "") -> Dict[str, Any]:
    """JSONL files under data_root. ``q`` matches the repo-relative path."""
    import jobs

    return {"datasets": jobs.list_datasets(q)}


@app.post("/jobs")
def create_job(req: JobRequest) -> Dict[str, Any]:
    import jobs

    model = (req.options.model or DEFAULT_MODEL).strip()
    from models import touch_model
    touch_model(model)
    try:
        job = jobs.create(
            req.kind, req.text, req.path, req.schema_mode, req.input_schema,
            req.options.model_dump(), req.limit, model,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return job.public()


@app.get("/jobs")
def get_jobs() -> Dict[str, Any]:
    import jobs

    return {"jobs": [job.public() for job in jobs.list_jobs()]}


@app.get("/jobs/{job_id}")
def get_job(job_id: str) -> Dict[str, Any]:
    import jobs

    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    return job.public(full=True)


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> Dict[str, Any]:
    import jobs

    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    return job.public()


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str) -> Dict[str, Any]:
    import jobs

    job = jobs.delete(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    return job.public()


def _prediction_file(path: str):
    """A JSONL under predictions_root, data_root, models_root, or active jobs predictions_dir."""
    from pathlib import Path
    import jobs

    if not path or not str(path).strip():
        raise HTTPException(status_code=400, detail="path is empty")
    raw = Path(path).expanduser()
    candidate = raw if raw.is_absolute() else (config.REPO / raw)
    try:
        candidate = candidate.resolve()
    except OSError as exc:
        raise HTTPException(status_code=400, detail=f"invalid path: {path}") from exc
    roots = [config.predictions_root(), jobs.predictions_dir(), config.data_root(), config.models_root()]
    allowed = False
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            continue
        if candidate == resolved or resolved in candidate.parents:
            allowed = True
            break
    if not allowed:
        raise HTTPException(status_code=403, detail="predictions path must stay inside predictions_root, data_root, or models_root")
    if not candidate.is_file():
        raise HTTPException(status_code=404, detail=f"no such file: {path}")
    return candidate


@app.get("/predictions")
def predictions(path: str) -> Dict[str, Any]:
    """Open a ``tools/infer.py --output`` file: per-record strict F1 for the pager."""
    import gold

    target = _prediction_file(path)
    try:
        return gold.summary(str(target))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid predictions file: {exc}")


@app.get("/predictions/files")
def prediction_files() -> Dict[str, Any]:
    """The infer.py output files under the configured ``predictions_root``, newest first."""
    import gold
    import jobs

    root = jobs.predictions_dir()
    return {"root": str(root), "files": gold.list_files(str(root)) if root.is_dir() else []}


@app.get("/predictions/record")
def prediction_record(path: str, i: int) -> Dict[str, Any]:
    """One record of an infer.py output file: prediction and gold, every span flagged ``match``."""
    import gold

    if i < 0:
        raise HTTPException(status_code=404, detail=f"record index {i} out of range")
    target = _prediction_file(path)
    try:
        return gold.record(str(target), i)
    except IndexError:
        raise HTTPException(status_code=404, detail=f"record index {i} out of range")
    except (UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"invalid predictions file: {exc}")


@app.get("/ekf-feeds")
def ekf_feeds() -> Dict[str, Any]:
    import ekf

    return {"feeds": ekf.list_feeds()}


@app.post("/ekf-track")
def ekf_track(req: EkfRequest) -> Dict[str, Any]:
    """Start a run. Returns a job id immediately -- a run is minutes long, well
    past any sensible request timeout, so the frontend polls /ekf-track/{id}."""
    import ekf

    try:
        ekf.resolve_feed(req.feed)
        if req.rollup:
            ekf.resolve_repo_path(req.rollup, kind="rollup", must_exist=False)
        if req.truth:
            ekf.resolve_repo_path(req.truth, kind="truth", must_exist=False)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    job = ekf.start(req.model_dump())
    return job.public()


@app.get("/ekf-track/{job_id}")
def ekf_status(job_id: str) -> Dict[str, Any]:
    import ekf

    job = ekf.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"unknown job {job_id}")
    return job.public()
