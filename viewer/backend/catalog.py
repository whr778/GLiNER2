"""Searchable catalog of registered viewer models.

Each row is filled from ``config.json`` and the metrics files the model card
already reads. Weights are not loaded. Languages are the codes stored under
``by_language`` on the scored split, not a claim that the model can only read
those languages.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

_STORE = Path(__file__).resolve().parent / "catalog.json"
_FALLBACK_STORE = Path("/tmp/gliner2-viewer-catalog.json")
_LOCK = threading.Lock()

SCHEMA_TASKS = (
    "entities",
    "relations",
    "events",
    "classifications",
    "structures",
)
METRIC_TASK = {
    "entity": "entities",
    "relation": "relations",
    "classification": "classifications",
    "structure": "structures",
    "event": "events",
    "event_type": "events",
    "event_trigger": "events",
    "event_argument": "events",
    "event_cluster": "events",
    "event_cluster_argument": "events",
}


def _store_path() -> Path:
    if _STORE.exists():
        if os.access(_STORE, os.W_OK):
            return _STORE
    elif os.access(_STORE.parent, os.W_OK):
        return _STORE
    return _FALLBACK_STORE


def _atomic_write(target: Path, payload: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load() -> Dict[str, Dict[str, Any]]:
    path = _store_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if isinstance(data, dict):
        return {str(k): v for k, v in data.items() if isinstance(v, dict)}
    if isinstance(data, list):
        out: Dict[str, Dict[str, Any]] = {}
        for row in data:
            if isinstance(row, dict) and row.get("id"):
                out[str(row["id"])] = row
        return out
    return {}


def _save(rows: Dict[str, Dict[str, Any]]) -> None:
    target = _store_path()
    payload = json.dumps(rows, ensure_ascii=False, indent=2)
    try:
        _atomic_write(target, payload)
    except OSError:
        if target != _FALLBACK_STORE:
            _atomic_write(_FALLBACK_STORE, payload)
        else:
            raise


def _format_metrics():
    train = Path(__file__).resolve().parents[2] / "tools" / "train"
    if str(train) not in sys.path:
        sys.path.insert(0, str(train))
    import format_metrics
    return format_metrics


def _schema_tasks(schema: Any) -> List[str]:
    if not isinstance(schema, dict):
        return []
    found = [name for name in SCHEMA_TASKS if name in schema]
    for name in schema.get("open_vocab") or []:
        if name in SCHEMA_TASKS and name not in found:
            found.append(name)
    return found


def _metric_tasks(files: Dict[str, Any]) -> List[str]:
    found: List[str] = []
    for name in ("test_metrics.json", "eval_metrics.json", "val_metrics.json"):
        metrics = files.get(name)
        if not isinstance(metrics, dict):
            continue
        for key, value in metrics.items():
            if not (isinstance(key, str) and key.startswith("eval_") and key.endswith("_strict_micro_f1")):
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            cat = key[len("eval_"):-len("_strict_micro_f1")]
            if cat.startswith("fullmenu_"):
                continue
            task = METRIC_TASK.get(cat)
            if task and task not in found:
                found.append(task)
    return found


def _languages(files: Dict[str, Any]) -> List[str]:
    for name in ("test_metrics.json", "eval_metrics.json", "val_metrics.json"):
        metrics = files.get(name)
        if not isinstance(metrics, dict):
            continue
        block = metrics.get("by_language")
        if isinstance(block, dict) and block:
            return [str(k) for k in block]
        if isinstance(block, list) and block:
            return [str(k) for k in block]
    return []


def _ordered_tasks(*groups: Iterable[str]) -> List[str]:
    found: List[str] = []
    for group in groups:
        for name in group:
            if name in SCHEMA_TASKS and name not in found:
                found.append(name)
    return [name for name in SCHEMA_TASKS if name in found]


def read_row(model_id: str, label: Optional[str] = None, source: Optional[str] = None) -> Dict[str, Any]:
    """One catalog row from the checkpoint files. Does not load weights."""
    from gliner2.configuration import ExtractorConfig
    from models import entry_id, hub_load_kwargs, resolve_local_checkpoint

    raw = (model_id or "").strip()
    repo = raw.split("@", 1)[0] if "@" in raw else raw
    repo = resolve_local_checkpoint(repo)
    extra = hub_load_kwargs(raw)
    resolved_id = raw
    if extra.get("subfolder") and "@" not in raw:
        resolved_id = entry_id({"path": repo, "subfolder": extra["subfolder"]})
    row: Dict[str, Any] = {
        "id": resolved_id,
        "path": repo,
        "label": label or raw,
        "source": source,
        "architecture": None,
        "word_splitter": None,
        "tasks": [],
        "languages": [],
        "open_vocab": [],
        "inference_defaults": None,
        "card_title": None,
        "parent": None,
        "encoder": None,
        "warm_start": False,
        "error": None,
    }
    if extra.get("subfolder"):
        row["subfolder"] = extra["subfolder"]
    try:
        cfg = ExtractorConfig.from_pretrained(repo, **extra)
        schema = getattr(cfg, "default_schema", None) or {}
        row["architecture"] = getattr(cfg, "architecture", None) or "span"
        row["word_splitter"] = getattr(cfg, "word_splitter", None)
        row["open_vocab"] = list(schema.get("open_vocab") or []) if isinstance(schema, dict) else []
        row["inference_defaults"] = getattr(cfg, "inference_defaults", None)
        row["encoder"] = getattr(cfg, "model_name", None)
        schema_tasks = _schema_tasks(schema)
    except Exception as exc:  # noqa: BLE001 - catalog keeps the row and records the read error
        row["error"] = f"config.json: {exc}"
        schema_tasks = []
    try:
        fmt = _format_metrics()
        title, files = fmt.load(repo, subfolder=extra.get("subfolder"))
        row["card_title"] = title
        row["languages"] = _languages(files)
        row["tasks"] = _ordered_tasks(schema_tasks, _metric_tasks(files))
        if not files:
            row["error"] = row["error"] or "no metrics file"
    except Exception as exc:  # noqa: BLE001
        row["tasks"] = _ordered_tasks(schema_tasks)
        row["error"] = row["error"] or f"model card: {exc}"
    row["parent"] = _card_parent(repo, extra)
    encoder = row.get("encoder")
    row["warm_start"] = bool(row["parent"] and encoder and row["parent"] != encoder)
    return row


def _card_parent(repo: str, extra: Dict[str, Any]) -> Optional[str]:
    """``base_model`` from the checkpoint model card, or ``None`` if unread."""
    text = _card_text(repo, extra)
    if not text:
        return None
    parent = _frontmatter_value(text, "base_model")
    if parent:
        return parent
    marker = "fine-tuned from `"
    start = text.find(marker)
    if start < 0:
        return None
    start += len(marker)
    end = text.find("`", start)
    return text[start:end].strip() or None if end > start else None


def _frontmatter_value(text: str, key: str) -> Optional[str]:
    if not text.startswith("---"):
        return None
    end = text.find("\n---", 3)
    if end < 0:
        return None
    prefix = f"{key}:"
    for line in text[3:end].splitlines():
        if line.startswith(prefix):
            value = line[len(prefix):].strip().strip("'\"")
            return value or None
    return None


def _card_text(repo: str, extra: Dict[str, Any]) -> Optional[str]:
    local = Path(repo)
    if local.is_dir():
        for name in ("MODEL_CARD.md", "README.md"):
            path = local / name
            if path.is_file():
                return path.read_text(encoding="utf-8")
        return None
    try:
        from huggingface_hub import hf_hub_download
        sub = extra.get("subfolder")
        names = ("README.md", "MODEL_CARD.md")
        for name in names:
            try:
                path = hf_hub_download(repo, name, subfolder=sub) if sub else hf_hub_download(repo, name)
                return Path(path).read_text(encoding="utf-8")
            except Exception:
                if sub:
                    try:
                        path = hf_hub_download(repo, name)
                        return Path(path).read_text(encoding="utf-8")
                    except Exception:
                        continue
        return None
    except Exception:
        return None


def upsert(model_id: str, label: Optional[str] = None, source: Optional[str] = None) -> Dict[str, Any]:
    row = read_row(model_id, label=label, source=source)
    with _LOCK:
        rows = _load()
        rows[row["id"]] = row
        _save(rows)
    return row


def drop(model_id: str) -> None:
    key = (model_id or "").strip()
    with _LOCK:
        rows = _load()
        if key in rows:
            del rows[key]
            _save(rows)


def refresh_listed(entries: List[Dict[str, Any]], max_workers: int = 8) -> List[Dict[str, Any]]:
    """Re-read every listed model and drop catalog rows that are no longer listed."""
    def _one(entry: Dict[str, Any]) -> Dict[str, Any]:
        mid = entry.get("id") or entry.get("path")
        return read_row(mid, label=entry.get("label"), source=entry.get("source"))

    if len(entries) <= 1 or max_workers <= 1:
        out = [_one(entry) for entry in entries]
    else:
        with ThreadPoolExecutor(max_workers=min(max_workers, len(entries))) as pool:
            out = list(pool.map(_one, entries))
    rows = {row["id"]: row for row in out}
    with _LOCK:
        _save(rows)
    return out


def listed(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Catalog rows for the current model list. A model not yet refreshed has empty tasks."""
    stored = _load()
    out = []
    for entry in entries:
        mid = entry.get("id") or entry.get("path")
        row = stored.get(mid)
        if row is None:
            row = {
                "id": mid,
                "path": entry.get("path"),
                "label": entry.get("label") or mid,
                "source": entry.get("source"),
                "architecture": None,
                "word_splitter": None,
                "tasks": [],
                "languages": [],
                "open_vocab": [],
                "inference_defaults": None,
                "card_title": None,
                "parent": None,
                "encoder": None,
                "warm_start": False,
                "error": "not refreshed",
            }
            if entry.get("subfolder"):
                row["subfolder"] = entry["subfolder"]
        else:
            row = dict(row)
            row["label"] = entry.get("label") or row.get("label")
            row["source"] = entry.get("source") or row.get("source")
        out.append(row)
    return out


def search(
    entries: List[Dict[str, Any]],
    q: str = "",
    language: str = "",
    task: str = "",
) -> List[Dict[str, Any]]:
    rows = listed(entries)
    query = (q or "").strip().lower()
    lang = (language or "").strip().lower()
    want = (task or "").strip().lower()
    out = []
    for row in rows:
        if lang and lang not in [str(x).lower() for x in row.get("languages") or []]:
            continue
        if want and want not in [str(x).lower() for x in row.get("tasks") or []]:
            continue
        if query:
            hay = " ".join([
                str(row.get("id") or ""),
                str(row.get("label") or ""),
                str(row.get("path") or ""),
                str(row.get("architecture") or ""),
                str(row.get("word_splitter") or ""),
                str(row.get("parent") or ""),
                str(row.get("encoder") or ""),
                " ".join(str(x) for x in row.get("tasks") or []),
                " ".join(str(x) for x in row.get("languages") or []),
            ]).lower()
            if query not in hay:
                continue
        out.append(row)
    return out
