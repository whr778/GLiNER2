"""Measure whether a schema prompt fits the encoder, and narrow it when it does not.

``max_len`` truncates text words only. The schema prefix is kept in full, so a
union menu such as 518 structures can build a sequence far past the cap.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

_PROBE_TEXT = "Hello."
_DROP_ORDER = ("structures", "events", "relations", "classifications")


def schema_limit(config, repo: str, extra: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """Same cap as inference: ``config.max_len``, else encoder positions."""
    limit = getattr(config, "max_len", None)
    if limit:
        return int(limit)
    from transformers import AutoConfig
    from gliner2.models.loading import checkpoint_file

    path = checkpoint_file(repo, "encoder_config/config.json", extra or {})
    encoder = AutoConfig.from_pretrained(path)
    limit = getattr(encoder, "max_position_embeddings", None)
    return int(limit) if limit else None


def measure_schema_tokens(
    config,
    schema: Optional[Dict[str, Any]],
    repo: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    """Subword length of ``schema`` plus a short probe text. ``None`` if unreadable."""
    if not schema:
        return 0
    from gliner2.inference.schema import Schema
    from gliner2.models.base import load_extractor_tokenizer
    from gliner2.processor import SchemaTransformer

    extra = dict(extra or {})
    tokenizer = load_extractor_tokenizer(repo, **extra)
    transformer = SchemaTransformer(
        tokenizer=tokenizer,
        word_splitter=getattr(config, "word_splitter", None),
        strip_bare_space_subword=bool(getattr(config, "strip_bare_space_subword", False)),
    )
    record = transformer.transform_record(_PROBE_TEXT, Schema.from_dict(schema), max_len=None)
    return len(record.input_ids)


def fit_schema(
    config,
    schema: Optional[Dict[str, Any]],
    repo: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """Return ``(runnable_schema, report)``.

    ``runnable_schema`` is ``schema`` when it fits. Otherwise task groups are
    dropped in ``_DROP_ORDER`` until the prompt fits, and the report names what
    was dropped.
    """
    report: Dict[str, Any] = {
        "max_len": None,
        "schema_tokens": None,
        "fits": True,
        "dropped": [],
    }
    if not schema:
        return schema, report
    try:
        limit = schema_limit(config, repo, extra)
        tokens = measure_schema_tokens(config, schema, repo, extra)
    except Exception as exc:  # noqa: BLE001 - a fit check must not hide the schema
        report["error"] = str(exc)
        return schema, report
    report["max_len"] = limit
    report["schema_tokens"] = tokens
    if not limit or tokens is None or tokens <= int(limit):
        return schema, report

    report["fits"] = False
    narrowed = dict(schema)
    dropped = []
    for key in _DROP_ORDER:
        if key not in narrowed:
            continue
        narrowed.pop(key)
        dropped.append(key)
        try:
            tokens = measure_schema_tokens(config, narrowed, repo, extra)
        except Exception as exc:  # noqa: BLE001
            report["error"] = str(exc)
            break
        report["schema_tokens"] = tokens
        if tokens is not None and tokens <= int(limit):
            report["fits"] = True
            break
    report["dropped"] = dropped
    return narrowed, report
