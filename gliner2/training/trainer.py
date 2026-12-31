"""
GLiNER2 World-Class Trainer
===========================

Production-grade training infrastructure with flexible data input.

Supported Data Formats:
-----------------------
1. Single JSONL file path (str or Path)
2. List of JSONL file paths
3. List of InputExample objects
4. TrainingDataset object
5. List of raw dict records ({"input": ..., "output": ...} format)

Basic Examples:
--------------
    >>> from gliner2.training.data import InputExample, TrainingDataset
    >>> from gliner2.training.trainer import TrainingConfig, GLiNER2Trainer
    >>>
>>> # 1. From list of InputExample
    >>> examples = [
    ...     InputExample(text="John works at Google.", entities={"person": ["John"], "company": ["Google"]}),
    ...     InputExample(text="Apple released iPhone.", entities={"company": ["Apple"], "product": ["iPhone"]}),
    ... ]
    >>> trainer = GLiNER2Trainer(model, config)
    >>> trainer.train(train_data=examples)
    >>>
>>> # 2. From JSONL file(s)
    >>> trainer.train(train_data="train.jsonl")
    >>> trainer.train(train_data=["train1.jsonl", "train2.jsonl"])
>>>
>>> # 3. From TrainingDataset
>>> dataset = TrainingDataset.load("train.jsonl")
>>> trainer.train(train_data=dataset)
"""

from __future__ import annotations

import contextlib
import gc
import hashlib
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, fields as dataclass_fields, is_dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torch.nn.parallel import DistributedDataParallel
import torch.distributed as dist
from tqdm.auto import tqdm

from gliner2.processor import SchemaTransformer, SamplingConfig
from gliner2.processing import coref
from gliner2.utils.device_errors import is_fatal_device_error
from gliner2.utils.sync_probe import count_cuda_syncs

# Import training data classes
from gliner2.training.config import TrainingConfig
from gliner2.training.data import (
    InputExample, TrainingDataset, DataValidationError,
    DataFormat, detect_data_format, DataLoader_Factory, TrainDataInput
)
from gliner2.training.sampler import (
    DistributedLengthGroupedSampler,
    LengthGroupedSampler,
)
from gliner2.training.row_order import ConsumedRowOrder

logger = logging.getLogger(__name__)


def _probe_cpu_tensor_ipc(num_workers: int) -> None:
    """Verify CPU shared-memory tensor IPC works before spawning DataLoader workers.

    Worker processes serialize collated CPU tensors inside Python's background
    ``multiprocessing.Queue._feed`` thread via ``reduce_storage``. If shared
    memory is blocked (e.g. ``torch_shm_manager`` or ``shm_open`` denied by a
    sandbox or container policy), ``Queue._feed`` catches the ``RuntimeError``,
    drops the batch without closing the queue or exiting the worker, and leaves
    the main process blocked forever in ``DataLoader._try_get_data``.
    """
    if num_workers <= 0:
        return
    storage = torch.empty(1, dtype=torch.uint8).untyped_storage()
    try:
        if torch.multiprocessing.get_sharing_strategy() == "file_system":
            storage._share_filename_cpu_()
        else:
            storage._share_fd_cpu_()
    except RuntimeError as exc:
        raise RuntimeError(
            f"DataLoader requested num_workers={num_workers}, but PyTorch CPU "
            f"shared-memory IPC failed ({exc}). Pass num_workers=0 or grant "
            f"shared-memory permissions."
        ) from exc


# =============================================================================
# Dataset
# =============================================================================


# Scripts without whitespace break a word-count length proxy completely, and the failure
# is silent: `len(text.split())` on Chinese returns ~1 regardless of the document. Measured
# on data/gate3.train.jsonl against mmBERT's own tokenizer:
#
#            word count (sorted on)        true tokens
#            p10  median   p90              median   p90
#   en       158     454   965                 603  1281
#   tr        77     196   497                 452  1150
#   zh         1       3    21                 690  1776
#
# So Chinese documents are the LONGEST in tokens and the sampler believed they were the
# shortest. Two consequences, both bad and both invisible: every Chinese document landed in
# one length bucket together, which is de-facto grouping by LANGUAGE; and within that bucket
# real lengths spanned 317-1776 tokens, so it padded to the max and delivered none of the
# efficiency the sort exists for. It was sorting on noise.
#
# CJK characters are counted individually because they tokenize at roughly one token each
# (measured 1.42 chars/token for Chinese against 4.55 for English). This stays a cheap
# proxy rather than a real tokenizer call: it runs over every record at dataset build and
# the result is cached, and the sampler only needs a monotone ordering, not exact counts.
_CJK_RANGES = (
    (0x3040, 0x30FF),    # kana
    (0x3400, 0x4DBF),    # CJK ext A
    (0x4E00, 0x9FFF),    # CJK unified
    (0xF900, 0xFAFF),    # compatibility ideographs
    (0xAC00, 0xD7AF),    # hangul syllables
)


def _is_cjk(ch: str) -> bool:
    code = ord(ch)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


# Set from TrainingConfig at trainer init. A module global rather than a constructor
# argument because `lengths` is computed inside ExtractorDataset.__init__, before any
# attribute could be assigned to the instance. Safe here: only the TRAINING dataloader
# groups by length (eval passes is_training=False), so a stale value cannot reach eval.
_LENGTH_PROXY_MODE = "charclass"


def _length_proxy(text: str) -> int:
    """Approximate token count from character classes. Script-aware, tokenizer-free.

    Tokens-per-character is stable WITHIN a script but not across one -- measured against
    mmBERT's own tokenizer: ~4.55 chars/token English, 3.40 Turkish, 1.42 Chinese. Counting
    WORDS instead is what broke: Chinese has no whitespace (~150x understated) and Turkish
    is agglutinative, packing 2.35 tokens per whitespace word against English's 1.31, so an
    intermediate word+CJK fix still left a 3.01x cross-language spread.

    Character classes cut that to 1.37x (en 0.87 / tr 1.18 / zh 1.16 tokens per proxy unit),
    which is inside what a length SORT needs -- it wants monotone ordering, not exact counts.
    """
    cjk = sum(1 for ch in text if _is_cjk(ch))
    return max(1, int((len(text) - cjk) / 4.0 + cjk / 1.42))

def apply_schema_dropout(sampling_config, setting) -> Dict[str, float]:
    """Apply `training.schema_dropout` to the processor's SamplingConfig; returns {field: new value} for what changed.

    False zeroes every `*_prob` field. A dict sets exactly the named fields (each must be a `*_prob` field of
    SamplingConfig, or the config is wrong and this raises). True changes nothing.
    """
    import dataclasses as _dc
    probs = {f.name for f in _dc.fields(sampling_config) if f.name.endswith("_prob")}
    if setting is True:
        return {}
    if setting is False:
        wanted = {name: 0.0 for name in probs if getattr(sampling_config, name)}
    elif isinstance(setting, dict):
        unknown = sorted(set(setting) - probs)
        if unknown:
            raise ValueError(f"schema_dropout names unknown SamplingConfig probabilities {unknown}; known: {sorted(probs)}")
        wanted = {name: float(value) for name, value in setting.items()}
    else:
        raise ValueError(f"schema_dropout must be true, false or a dict of *_prob values, got {setting!r}")
    for name, value in wanted.items():
        setattr(sampling_config, name, value)
    return wanted


def describe_links(model) -> List[str]:
    """One line per link module AS BUILT (not as configured): the in-run proof for the geometry / distance arms."""
    m = model.module if hasattr(model, "module") else model
    dec = getattr(m, "record_decoder", None)
    lines = []
    link = getattr(dec, "link", None)
    if link is not None:
        lines.append(f"[junction] geometry channel: width {link.geom.weight.shape[0]}, activation {link.geom_activation}")
        if getattr(link, "struct_geom", None) is not None:
            lines.append(
                f"[junction] structural geometry: 4 features -> width {link.struct_geom.weight.shape[0]}"
            )
        if getattr(link, "between_in", None) is not None:
            lines.append(
                f"[junction] between-span context: prefix-sum width {link.between_in.out_features} (directional)"
            )
    span_content = getattr(dec, "span_content", None)
    if span_content is not None:
        lines.append(
            f"[record decoder] candidate span content: prefix-sum width {span_content.content_dim}"
        )
    if getattr(dec, "seed_roles_from_entities", False):
        lines.append(
            f"[record decoder] entity-to-role seeding: min_logit {dec.role_entity_seed_min_logit}, top_k {dec.role_entity_seed_top_k}"
        )
    compat = getattr(dec, "role_entity_compat", None)
    if compat is not None:
        lines.append(f"[record decoder] role_entity_compat: dim {compat.role_q.out_features}")
    for name, mod in (("coref link (trigger)", getattr(dec, "coref", None)), ("mention link (entity)", getattr(m, "mention_link", None))):
        if mod is not None:
            if isinstance(mod.dist, nn.Sequential):
                lines.append(f"[{name}] distance mlp, width {mod.dist[0].weight.shape[0]}")
            else:
                lines.append(f"[{name}] distance scalar")
            if getattr(mod, "sent_dist", None) is not None:
                lines.append(
                    f"[{name}] sentence feature: mlp width {mod.sent_dist[0].weight.shape[0]}"
                )
    scorer = getattr(m, "relation_scorer", None)
    if scorer is not None and isinstance(getattr(scorer, "mlp", None), nn.Sequential) and len(scorer.mlp) > 1:
        act = scorer.mlp[1]
        lines.append(f"[relation scorer] activation {type(act).__name__}({act.extra_repr()}) at width {scorer.mlp[0].out_features}")
    return lines


class ExtractorDataset(Dataset):
    """
    Dataset for GLiNER2 training with multi-format support.

    Supports all formats through DataLoader_Factory:
    - JSONL file path(s)
    - List of InputExample objects
    - TrainingDataset object
    - List of raw dict records
    
    Examples
    --------
    >>> # From JSONL
    >>> dataset = ExtractorDataset("train.jsonl")
    
    >>> # From multiple JSONL files
    >>> dataset = ExtractorDataset(["train1.jsonl", "train2.jsonl"])
    
    >>> # From InputExample list
    >>> dataset = ExtractorDataset(examples)
    """

    def __init__(
            self,
            data: TrainDataInput,
            max_samples: int = -1,
            shuffle: bool = True,
            seed: int = 42,
            validate: bool = False,
            guide_scores=None,
            rivals_per_record: int = 3,
            negatives=None,
            expand_argument_coref: bool = False,
            use_coref_clusters: bool = True,
    ):
        """
        Initialize dataset from various input formats.

        Parameters
        ----------
        data : TrainDataInput
            Training data in any supported format.
        max_samples : int, default=-1
            Maximum samples to use (-1 = all).
        shuffle : bool, default=True
            Whether to shuffle the data.
        seed : int, default=42
            Random seed for shuffling.
        validate : bool, default=False
            Whether to validate the data. Validation is always strict:
            checks that entity spans, relation values, and structure
            field values exist in the text.
        guide_scores : GuideScores, optional
            Cached frozen-guide scores. When given, each record's cached
            cross-record rivals are injected into its schema as absent entity
            queries -- the cells the GIST veto acts on, which a record's own
            schema never contains.
        rivals_per_record : int, default=3
            How many cached rivals to inject. The cache retains more; every one
            added widens the query axis for the whole batch.
        """
        self.guide_scores = guide_scores
        self.rivals_per_record = rivals_per_record
        self.negatives = negatives
        self.use_coref_clusters = bool(use_coref_clusters)
        self.expand_argument_coref = bool(expand_argument_coref) and self.use_coref_clusters
        self.data, self.source_indices = DataLoader_Factory.load_indexed(
            data=data,
            max_samples=max_samples,
            shuffle=shuffle,
            seed=seed,
            validate=validate,
        )
        if not self.use_coref_clusters and self.data:
            from gliner2.training.chunking import _record_has_content
            kept_records = []
            kept_sources = []
            for record, source_index in zip(self.data, self.source_indices):
                if (
                    isinstance(record, dict)
                    and record.get("coref_clusters")
                    and isinstance(record.get("output"), dict)
                    and not _record_has_content(record["output"])
                ):
                    continue
                kept_records.append(record)
                kept_sources.append(source_index)
            self.data = kept_records
            self.source_indices = kept_sources
        self.coref_attach_stats = {"attached": 0, "ambiguous": 0, "coref_only": 0}
        self.lengths = self._load_or_compute_lengths(data)
        self.track_row_ordinals = False

    @staticmethod
    def _record_text(record: Dict[str, Any]) -> str:
        return str(record.get("input", record.get("text", "")))

    def _length_fingerprint(self) -> str:
        digest = hashlib.sha256()
        for record in self.data:
            text = self._record_text(record)
            digest.update(len(text).to_bytes(8, "little"))
            digest.update(text.encode("utf-8"))
        return digest.hexdigest()

    def _load_or_compute_lengths(self, source: TrainDataInput) -> Tuple[int, ...]:
        """Return cached inexpensive token-count estimates for bucketing.

        A single JSONL source gets a ``.lengths.npy`` sidecar plus fingerprint
        metadata. In-memory and multi-source datasets are cached only for the
        lifetime of this object. Sidecar failures are deliberately non-fatal.
        """
        fingerprint = self._length_fingerprint()
        source_path = (
            Path(source).expanduser()
            if isinstance(source, (str, Path))
            else None
        )
        cache_path = (
            source_path.with_suffix(source_path.suffix + ".lengths.npy")
            if source_path is not None else None
        )
        fingerprint_path = (
            source_path.with_suffix(source_path.suffix + ".lengths.json")
            if source_path is not None else None
        )
        if cache_path is not None and fingerprint_path is not None:
            try:
                metadata = json.loads(fingerprint_path.read_text())
                cached = np.load(cache_path, allow_pickle=False)
                if (
                    metadata.get("fingerprint") == fingerprint
                    and cached.ndim == 1
                    and cached.shape[0] == len(self.data)
                ):
                    return tuple(int(value) for value in cached)
            except (OSError, ValueError, json.JSONDecodeError):
                pass

        mode = _LENGTH_PROXY_MODE
        fn = (lambda t: len(t.split())) if mode == "words" else _length_proxy
        lengths = tuple(
            max(1, fn(self._record_text(record)))
            for record in self.data
        )
        if cache_path is not None and fingerprint_path is not None:
            try:
                np.save(cache_path, np.asarray(lengths, dtype=np.int32))
                fingerprint_path.write_text(json.dumps({"fingerprint": fingerprint}))
            except OSError:
                logger.debug("Could not persist dataset length cache", exc_info=True)
        return lengths

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[str, Dict]:
        record = self.data[idx]
        # Handle both formats
        if "input" in record:
            text, schema = record["input"], record["output"]
        else:
            text, schema = record["text"], record["schema"]
        if self.guide_scores is not None:
            schema = self.guide_scores.inject(text, schema, self.rivals_per_record)
        if self.negatives is not None:
            # ABSENT label queries. Here rather than in the collator because this is where
            # GIST already injects absent entity queries, and because __getitem__ runs per
            # item per epoch in the worker -- so negatives resample across epochs while
            # staying deterministic in (seed, epoch, index), which is what DDP ranks and
            # dataloader workers need to agree.
            schema = self.negatives.inject(schema, idx, record.get("_corpus"))
        if self.use_coref_clusters:
            from gliner2.processing.argument_coref import expand_argument_coreferents
            if self.expand_argument_coref:
                schema = expand_argument_coreferents(schema, record.get("coref_clusters"), text)
            pair = (text, coref.attach(schema, record.get("coref_clusters")))
        else:
            pair = (text, schema)
        return (*pair, idx) if self.track_row_ordinals else pair

    # Factory methods for explicit creation
    @classmethod
    def from_jsonl(cls, paths: Union[str, Path, List], **kwargs) -> 'ExtractorDataset':
        """Create from JSONL file(s)."""
        return cls(paths, **kwargs)

    @classmethod
    def from_examples(cls, examples: List[InputExample], **kwargs) -> 'ExtractorDataset':
        """Create from list of InputExample."""
        return cls(examples, **kwargs)

    @classmethod
    def from_training_dataset(cls, dataset: TrainingDataset, **kwargs) -> 'ExtractorDataset':
        """Create from TrainingDataset."""
        return cls(dataset, **kwargs)

    @classmethod
    def from_dicts(cls, dicts: List[Dict], **kwargs) -> 'ExtractorDataset':
        """Create from list of dicts."""
        return cls(dicts, **kwargs)


# =============================================================================
# Collator
# =============================================================================

class ExtractorCollator:
    """Data collator that converts raw records to model inputs."""

    def __init__(
            self, processor: SchemaTransformer, is_training: bool = True,
            max_len=None, architecture: str = "span",
            max_gold_per_query: Optional[int] = 32,
            build_targets: Optional[bool] = None,
            on_capacity_exceeded: str = "raise",
            error_policy: str = "raise",
            event_records: bool = False,
            allow_invalid_samples: bool = False,
            ignore_missing_entities: bool = False,
            suppress_orphaned_queries: bool = False,


            dedupe_contained_entity_spans: bool = True,
            relation_gold_pairs: str = "all",
            track_row_ordinals: bool = False,
    ):
        self.processor = processor
        # Tier 2: compile event groups as records so the record head can separate
        # multiple instances of one event type. Off unless the head config asks.
        self.event_records = event_records
        # Drop an entity label from a document's menu when EVERY one of its gold surfaces
        # fails to align. Off by default: it changes what the model is supervised on, so
        # the default reproduces the older numbers.
        self.suppress_orphaned_queries = suppress_orphaned_queries
        self.is_training = is_training
        self.max_len = max_len
        self.architecture = architecture
        self.max_gold_per_query = max_gold_per_query
        # For an eval collator (``is_training=False``) set ``build_targets=True``
        # so a supervised eval loss can be computed while the model runs in eval
        # mode. Defaults to ``is_training`` (plain inference builds no targets).
        self.build_targets = build_targets
        # Gold-capacity overflow policy (raise | truncate_with_warning |
        # skip_sample); defaults to the no-silent-loss "raise".
        self.on_capacity_exceeded = on_capacity_exceeded
        # Malformed-record policy; "skip" drops unalignable records. Skips are
        # counted and logged rather than silently swallowed.
        self.error_policy = error_policy
        self.skipped_records = 0
        self.allow_invalid_samples = allow_invalid_samples
        # Skip an entity mention that is not a whole word. Off by default, so a
        # training collate with error_policy="raise" still aborts on it.
        self.ignore_missing_entities = ignore_missing_entities
        # Filter phantom contained-span entity matches (see
        # gliner2.processing.boundary_preprocessing._dedupe_contained_spans);
        # defaults to the corrected behavior.
        self.dedupe_contained_entity_spans = dedupe_contained_entity_spans
        self.relation_gold_pairs = relation_gold_pairs
        self.track_row_ordinals = track_row_ordinals

    def __call__(self, batch: List[Tuple[str, Dict]]):
        """
        Convert batch of (text, schema) tuples to PreprocessedBatch.

        Args:
            batch: List of (text, schema) tuples from dataset

        Returns:
            PreprocessedBatch ready for model.forward()
        """
        ordinals = None
        if self.track_row_ordinals:
            ordinals = tuple(item[2] for item in batch)
            batch = [(item[0], item[1]) for item in batch]
        if self.is_training:
            kwargs = dict(
                max_len=self.max_len, architecture=self.architecture,
                max_gold_per_query=self.max_gold_per_query,
                on_capacity_exceeded=self.on_capacity_exceeded,
                error_policy=self.error_policy,
                event_records=self.event_records,
                suppress_orphaned_queries=self.suppress_orphaned_queries,


                dedupe_contained_entity_spans=self.dedupe_contained_entity_spans,
                relation_gold_pairs=self.relation_gold_pairs,
            )
            if self.ignore_missing_entities:
                kwargs["ignore_missing_entities"] = True
            if self.allow_invalid_samples:
                kwargs.update(
                    error_policy="skip",
                    ignore_missing_entities=True,
                )
            processed = self.processor.collate_fn_train(batch, **kwargs)
            if ordinals is not None:
                if len(processed) != len(ordinals):
                    raise ValueError("row-order receipt cannot attest skipped training rows")
                processed._source_ordinals = ordinals
            return processed
        else:
            # error_policy is deliberately NOT forwarded here: collate_fn_inference
            # already defaults to "fallback", and passing the training default
            # ("raise") would flip eval from tolerant to aborting. That tolerance
            # now actually reaches surface alignment too -- it did not before, so
            # eval aborted on any unalignable val mention regardless of policy.
            kwargs = dict(
                max_len=self.max_len, architecture=self.architecture,
                build_targets=self.build_targets,
                max_gold_per_query=self.max_gold_per_query,
                on_capacity_exceeded=self.on_capacity_exceeded,
                event_records=self.event_records,


                dedupe_contained_entity_spans=self.dedupe_contained_entity_spans,
                relation_gold_pairs=self.relation_gold_pairs,
            )
            if self.allow_invalid_samples:
                kwargs.update(
                    error_policy="skip",
                    ignore_missing_entities=True,
                )
            return self.processor.collate_fn_inference(batch, **kwargs)


# =============================================================================
# Metrics
# =============================================================================

@dataclass
class TrainingMetrics:
    """Container for training metrics."""
    loss: float = 0.0
    classification_loss: float = 0.0
    structure_loss: float = 0.0
    count_loss: float = 0.0
    learning_rate: float = 0.0
    epoch: float = 0.0
    step: int = 0
    samples_seen: int = 0
    throughput: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


# =============================================================================
# Scheduler Factory
# =============================================================================

def get_scheduler(optimizer, scheduler_type, num_training_steps, num_warmup_steps, num_cycles=0.5, last_epoch=-1):
    """Create learning rate scheduler."""
    def lr_lambda_linear(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        return max(0.0, float(num_training_steps - step) / float(max(1, num_training_steps - num_warmup_steps)))

    def lr_lambda_cosine(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    def lr_lambda_cosine_restarts(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        progress = float(step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * ((num_cycles * progress) % 1.0))))

    def lr_lambda_constant(step):
        if step < num_warmup_steps:
            return float(step) / float(max(1, num_warmup_steps))
        return 1.0

    schedulers = {
        "linear": lr_lambda_linear,
        "cosine": lr_lambda_cosine,
        "cosine_restarts": lr_lambda_cosine_restarts,
        "constant": lr_lambda_constant,
    }

    if scheduler_type not in schedulers:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")

    return LambdaLR(optimizer, schedulers[scheduler_type], last_epoch=last_epoch)


# =============================================================================
# Main Trainer
# =============================================================================

def apply_coref_clusters_mode(model: nn.Module, config: TrainingConfig) -> Dict[str, Any]:
    """When ``config.coref_clusters == "ignore"``, disable MentionLink loss and inherited
    in-engine entity-coref decode (unless explicitly overridden on ``model.boundary_head``)
    on both the live boundary settings and ``model.config.boundary_head`` so saved
    checkpoints decode identically."""
    if getattr(config, "coref_clusters", "enable") != "ignore":
        return {}
    unwrap = model.module if hasattr(model, "module") else model
    explicit = getattr(config, "_explicit_boundary_head_keys", frozenset()) or frozenset()
    defaults = {
        "entity_coref_link_weight": 0.0,
        "entity_coref_threshold": None,
        "record_argument_coref_copy": "none",
        "record_argument_coref_boost": 0.0,
        "record_argument_coref_emit": "all",
        "record_argument_coref_pool": "off",
        "record_argument_coref_canonical": False,
        "entity_coref_candidates": "default",
    }
    overrides = {k: v for k, v in defaults.items() if k not in explicit}
    applied: Dict[str, Any] = {}
    if hasattr(unwrap, "boundary_settings") and hasattr(unwrap, "config"):
        current = getattr(unwrap.config, "boundary_head", None)
        if isinstance(current, dict):
            from gliner2.configuration import BoundaryHeadSettings, validate_boundary_head
            merged = dict(current)
            for k, v in overrides.items():
                if merged.get(k) != v:
                    applied[k] = v
                merged[k] = v
            unwrap.config.boundary_head = merged
            settings = BoundaryHeadSettings(**validate_boundary_head(merged))
            unwrap.boundary_settings = settings
            if getattr(unwrap, "boundary_head", None) is not None:
                unwrap.boundary_head.settings = settings
            if hasattr(unwrap, "modules"):
                from gliner2.models.boundary.model import resync_derived_settings
                resync_derived_settings(unwrap, settings)
    bs = getattr(unwrap, "boundary_settings", None)
    if (
        bs is not None
        and float(getattr(bs, "entity_coref_link_weight", 0.0) or 0.0) == 0.0
        and getattr(unwrap, "mention_link", None) is not None
    ):
        for p in unwrap.mention_link.parameters():
            p.requires_grad_(False)
    return applied


def format_treatment_gate(
    model: nn.Module,
    config: TrainingConfig,
    train_dataset: Any = None,
) -> str:
    """Deterministic post-logging gate reading live boundary-head, proposer, and dataset settings."""
    unwrap = model.module if hasattr(model, "module") else model
    get_base = getattr(unwrap, "get_base_model", None)
    if callable(get_base):
        base = get_base()
        if base is not None:
            unwrap = base
    head = getattr(unwrap, "boundary_head", None)
    bh = getattr(head, "settings", None) or getattr(unwrap, "boundary_settings", None)
    prop = getattr(getattr(head, "boundary_proposer", None), "settings", None)
    neg = getattr(train_dataset, "negatives", None)
    k_samp = getattr(neg, "k_sampling", None) or getattr(config, "negative_k_sampling", "fixed")
    use_coref = getattr(train_dataset, "use_coref_clusters", None)
    rec_dec = getattr(unwrap, "record_decoder", None) or getattr(head, "record_decoder", None)
    junc = getattr(rec_dec, "link", None)
    trig_link = getattr(rec_dec, "coref", None)
    def_sch = getattr(getattr(unwrap, "config", None), "default_schema", None) or {}
    proc_cfg = getattr(getattr(unwrap, "processor", None), "sampling_config", None)
    return (
        "[treatment-gate] "
        f"max_negative_queries_per_batch={getattr(bh, 'max_negative_queries_per_batch', None)} "
        f"(pair_query_mask_in_global={getattr(bh, 'pair_query_mask_in_global', False)}) | "
        f"k_sampling={k_samp} | "
        f"record_empty_role_weight={getattr(bh, 'record_empty_role_weight', None)} | "
        f"proposer_max_span_width={getattr(prop, 'max_span_width', None)} "
        f"(cfg_max_span_width={getattr(bh, 'max_span_width', None)}, "
        f"cfg_proposal_max_span_width={getattr(bh, 'proposal_max_span_width', None)}) | "
        f"record_field_min_pair_logit={getattr(bh, 'record_field_min_pair_logit', None)} "
        f"(decoder={getattr(rec_dec, 'field_min_pair_logit', None)}) | "
        f"coref_clusters={getattr(config, 'coref_clusters', 'enable')} "
        f"(dataset_use_coref_clusters={use_coref}) | "
        f"entity_coref_link_weight={getattr(bh, 'entity_coref_link_weight', None)} | "
        f"entity_coref_threshold={getattr(bh, 'entity_coref_threshold', None)} | "
        f"role_seed_from_entities={bool(getattr(rec_dec, 'seed_roles_from_entities', False))} | "
        f"role_entity_compat={getattr(rec_dec, 'role_entity_compat', None) is not None} | "
        f"link_structural_geom={getattr(junc, 'struct_geom', None) is not None} | "
        f"coref_sentence_feature={getattr(trig_link, 'sent_dist', None) is not None} | "
        f"candidate_span_content={getattr(rec_dec, 'span_content', None) is not None} | "
        f"link_between_context={getattr(junc, 'between_in', None) is not None} | "
        f"within_instance_role_exclusive={getattr(bh, 'record_within_instance_role_exclusive', False)} | "
        f"schema_event_descs={len(def_sch.get('event_descriptions') or {})} | "
        f"remove_event_descriptions_prob={getattr(proc_cfg, 'remove_event_descriptions_prob', 0.0)}"
    )


class ExtractorTrainer:
    """
    World-class trainer for GLiNER2 with flexible multi-format data input.

    Architecture-neutral: drives both the span and boundary architectures. The
    legacy name ``GLiNER2Trainer`` is preserved as an alias.

    Parameters
    ----------
    model : nn.Module
        The GLiNER2 model to train.
    config : TrainingConfig
        Training configuration.
    processor : SchemaTransformer, optional
        Schema processor. If None, uses model.processor.
    train_data : TrainDataInput, optional
        Training data (can be provided here or in train()).
    eval_data : TrainDataInput, optional
        Evaluation data.
    compute_metrics : Callable, optional
        Custom metrics function.

    Supported Data Formats
    ----------------------
    - Single JSONL file path (str or Path)
    - List of JSONL file paths
    - List of InputExample objects
    - TrainingDataset object
    - List of raw dict records

    Examples
    --------
    >>> # With InputExample list
    >>> examples = [InputExample(...), InputExample(...)]
    >>> trainer = GLiNER2Trainer(model, config)
    >>> trainer.train(train_data=examples)

    >>> # With JSONL file
    >>> trainer.train(train_data="train.jsonl")

    >>> # With multiple JSONL files
    >>> trainer.train(train_data=["train1.jsonl", "train2.jsonl"])

    >>> # With TrainingDataset
    >>> dataset = TrainingDataset.load("train.jsonl")
    >>> trainer.train(train_data=dataset)
    """

    def __init__(
            self,
            model: nn.Module,
            config: TrainingConfig,
            processor: SchemaTransformer = None,
            train_data: TrainDataInput = None,
            eval_data: TrainDataInput = None,
            compute_metrics: Optional[Callable] = None,
    ):
        self.model = model
        self.config = config
        self._row_order_receipt: ConsumedRowOrder | None = None
        self._row_source_indices: tuple[int, ...] = ()
        if config.bf16 and not torch.cuda.is_bf16_supported():
            raise RuntimeError("bf16 was requested but this CUDA device does not support it")
        if (
            getattr(model, "architecture", "span") == "boundary"
            and not getattr(config, "_precision_explicit", True)
        ):
            config.fp16 = False
            config.bf16 = True
            logger.info("Boundary architecture defaulting to bf16 (fp16 disabled)")
            if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
                raise RuntimeError(
                    "The boundary architecture defaults to bf16, but this CUDA "
                    "device does not support it; choose fp32 explicitly."
                )
        torch.set_float32_matmul_precision(config.float32_matmul_precision)
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
            torch.backends.cudnn.allow_tf32 = config.allow_tf32
        self.processor = processor or getattr(model, 'processor', None)
        if self.processor is None:
            raise ValueError("Processor must be provided or model must have .processor attribute")

        self.train_data = train_data
        self.eval_data = eval_data
        self.compute_metrics = compute_metrics

        self._setup_seed()
        self._setup_device()
        self._setup_output_dir()
        self._setup_logging()
        # cuDNN SDPA compiles a fused kernel through NVRTC for EVERY new sequence length, and training lengths change
        # every batch. On an H100 (where torch prefers that backend) one boundary-attention forward+backward cost
        # 1.2-1.5 s per new length vs 0.001 s without it, and eb22c trained at 2.9 samples/s with the GPU 2% busy
        # (2026-10-20). The memory-efficient and math backends take the same bool mask.
        torch.backends.cuda.enable_cudnn_sdp(False)
        logger.info("[sdpa] cuDNN SDPA backend disabled (per-shape NVRTC compiles): cudnn_sdp_enabled=%s",
                    torch.backends.cuda.cudnn_sdp_enabled())
        # AFTER _setup_logging, deliberately. This block sat 21 lines above it, so the
        # zeroing HAPPENED but its confirmation went to an unconfigured logger and vanished --
        # a gate that silently cannot report is the third ordering bug of this family in this
        # feature (a once-only flag capturing a pre-injector forward; a composition line read
        # before __getitem__ had run). Anything that PROVES a treatment applied must be
        # emitted after logging exists.
        setting = getattr(config, "schema_dropout", True)
        if setting is not True and self.processor is not None:
            changed = apply_schema_dropout(self.processor.sampling_config, setting)
            logger.info("schema_dropout: %s -- set %d removal probabilities (%s)", setting, len(changed),
                        ", ".join(f"{k}={v}" for k, v in sorted(changed.items())) or "none changed")
        if self.processor is not None:
            # Always print the RESOLVED probabilities, including when the config
            # omits `schema_dropout` entirely (default True leaves remove_events_prob
            # at 0.2, silently dropping whole event types from training menus).
            import dataclasses as _dc

            _probs = {
                f.name: getattr(self.processor.sampling_config, f.name)
                for f in _dc.fields(self.processor.sampling_config)
                if f.name.endswith("_prob")
            }
            logger.info(
                "schema_dropout resolved: setting=%s probabilities=%s",
                setting,
                ", ".join(f"{k}={v}" for k, v in sorted(_probs.items())),
            )
        enabled = bool(getattr(config, "shuffle_task_order", True))
        self.processor.sampling_config.shuffle_task_order = enabled
        logger.info("shuffle_task_order: %s", enabled)
        self._log_span_residual_init()
        coref_applied = apply_coref_clusters_mode(self.model, config)
        if coref_applied:
            logger.info(
                "[argument-coref] coref_clusters=ignore applied boundary_head overrides: %s",
                coref_applied,
            )

        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf') if not config.greater_is_better else float('-inf')
        self.best_epoch = None
        self.best_step = None
        self.patience_counter = 0
        self.train_metrics_history = []
        self.eval_metrics_history = []

        self.optimizer = None
        self.scheduler = None
        self.scaler = None
        self.wandb_run = None
        self.progress_bar = None
        
        # Most recent successful micro-batch outputs / grad norm, for logging.
        self._last_train_outputs = None
        self._last_grad_norm = None
        self._skip_counter = None
        # Which loss terms went non-finite, and how often (reported on flush).
        self._nonfinite_terms: Dict[str, int] = {}
        self._loss_accum = None
        self._loss_finite_flag = None
        self._finite_grad_hook_handles = []

        # LoRA state
        self.lora_layers = {}
        self._setup_lora()
        base_model = self.model
        self._setup_gradient_checkpointing()
        if config.compile_model:
            compile_method = getattr(base_model, "compile", None)
            if compile_method is None:
                raise ValueError("model does not support compile_model=True")
            compile_method(dynamic=True)
        self._install_finite_grad_hooks()

        self._setup_distributed()

    def _install_finite_grad_hooks(self) -> None:
        """Zero gradients from a device-detected non-finite loss before DDP."""
        def sanitize(gradient):
            flag = self._loss_finite_flag
            if flag is None:
                return gradient
            return torch.where(flag, gradient, torch.zeros_like(gradient))

        self._finite_grad_hook_handles = [
            parameter.register_hook(sanitize)
            for parameter in getattr(self.model, "parameters", lambda: ())()
            if parameter.requires_grad
        ]

    def _setup_seed(self):
        global _LENGTH_PROXY_MODE
        _LENGTH_PROXY_MODE = getattr(self.config, "length_proxy", "charclass")
        if _LENGTH_PROXY_MODE == "words":
            logger.warning("length_proxy='words' -- the pre-2026-09-05 proxy, which reads "
                           "every Chinese document as ~1 unit. Selected only for A/B.")
        seed = self.config.seed
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if self.config.deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # Enforce deterministic CUDA kernels too (scatter/gather in the
            # boundary head are non-deterministic by default and otherwise make
            # a seeded run non-reproducible). warn_only keeps ops without a
            # deterministic impl from raising.
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.backends.cudnn.benchmark = True
            torch.use_deterministic_algorithms(False)

    def _setup_device(self):
        if self.config.local_rank >= 0:
            self.is_distributed = True
            # nccl on CUDA; gloo on CPU (portable, no-GPU path used by the tests).
            if torch.cuda.is_available():
                torch.cuda.set_device(self.config.local_rank)
                self.device = torch.device("cuda", self.config.local_rank)
                backend = "nccl"
            else:
                self.device = torch.device("cpu")
                backend = "gloo"
            if not dist.is_initialized():
                dist.init_process_group(backend=backend, init_method="env://")
                logger.info(f"Initialized distributed training: rank {dist.get_rank()}/{dist.get_world_size()}")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            self.is_distributed = False
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
            self.is_distributed = False
            if self.config.bf16:
                logger.warning("bf16 disabled on MPS (sdpa bf16 is the NaN path).")
                self.config.bf16 = False
            if self.config.fp16:
                logger.info("fp16 autocast on MPS")
            if self.config.pin_memory:
                logger.info("pin_memory is ignored on MPS (not supported).")
        else:
            self.device = torch.device("cpu")
            self.is_distributed = False
            if self.config.fp16 or self.config.bf16:
                logger.warning("Mixed precision disabled on CPU")
                self.config.fp16 = False
                self.config.bf16 = False
        self.model.to(self.device)
        if not self.config.fp16 and not self.config.bf16:
            # Some encoder backends preserve a reduced parameter dtype when
            # loaded from a checkpoint. Full-precision training must normalize
            # every module before its activations reach FP32 task heads.
            self.model.float()
        logger.info(f"Using device: {self.device}")

    def _setup_output_dir(self):
        self.output_dir = Path(self.config.output_dir)
        self.logs_dir = self.output_dir / "logs"
        if self.is_main_process:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            self.logs_dir.mkdir(exist_ok=True)
            self.config.save(str(self.output_dir / "training_config.json"))

    def _setup_logging(self):
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
            level=logging.INFO if self.is_main_process else logging.WARNING,
        )
        
        # W&B setup (HuggingFace style)
        self.wandb_run = None
        if self.config.report_to_wandb and self.is_main_process:
            try:
                import wandb
                self.wandb_run = wandb.init(
                    project=self.config.wandb_project or self.config.experiment_name,
                    entity=self.config.wandb_entity,
                    name=self.config.wandb_run_name or f"{self.config.experiment_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                    config=asdict(self.config),
                    tags=self.config.wandb_tags,
                    notes=self.config.wandb_notes,
                    dir=str(self.output_dir),
                )
                logger.info(f"W&B run: {self.wandb_run.url}")
            except ImportError:
                logger.warning("wandb not installed. Run: pip install wandb")
                self.config.report_to_wandb = False

    def _setup_lora(self):
        """Setup LoRA for parameter-efficient fine-tuning if enabled."""
        if not self.config.use_lora:
            logger.info("LoRA is disabled")
            return
        from gliner2.training.lora import PeftModel, _PeftLoraLayer

        if isinstance(self.model, PeftModel):
            from gliner2.training.session_adapters import validate_loaded_adapter
            validate_loaded_adapter(self.model, self.config)
            self.lora_layers = {n: m for n, m in self.model.named_modules() if isinstance(m, _PeftLoraLayer)}
            self.model._lora_layers = self.lora_layers
            return
        for p in self.model.parameters():
            p.requires_grad = False
        logger.info("Froze all model parameters for LoRA training")

        self.model = self.model.apply_lora(
            r=self.config.lora_r, alpha=self.config.lora_alpha,
            dropout=self.config.lora_dropout,
            targets=self.config.lora_target_modules,
            use_dora=self.config.lora_use_dora,
        )
        self.lora_layers = {n: m for n, m in self.model.named_modules() if isinstance(m, _PeftLoraLayer)}
        self.model._lora_layers = self.lora_layers

        lora_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        pct = (lora_params / total_params * 100) if total_params > 0 else 0.0
        logger.info(f"LoRA setup complete: {lora_params:,} trainable / {total_params:,} total ({pct:.2f}%)")

    def _setup_gradient_checkpointing(self) -> None:
        """Enable gradient checkpointing on the encoder when configured.

        Recomputes activations in the backward pass instead of storing them,
        cutting training-activation memory. Disables the KV cache (incompatible
        with checkpointing) and prefers non-reentrant checkpointing. Called from
        __init__ and re-applied by load_checkpoint (from_pretrained returns a
        fresh model with checkpointing off, so a resume would otherwise silently
        lose the activation-memory fix and re-OOM).
        """
        if not getattr(self.config, "gradient_checkpointing", False):
            return
        encoder = getattr(self.model, "encoder", None)
        enable = getattr(encoder, "gradient_checkpointing_enable", None)
        if enable is None:
            raise ValueError("encoder does not support gradient checkpointing")
        if hasattr(encoder, "config"):
            encoder.config.use_cache = False  # KV cache is incompatible with checkpointing
        try:
            enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:  # older transformers without the kwargs argument
            enable()

    def _find_resume_checkpoint(self) -> Optional[Path]:
        """Pick a resumable checkpoint per ``config.checkpoint_restart``.

        Considers numbered ``checkpoint-*`` dirs carrying a ``training_state.pt``
        (``best``/``final`` are excluded, being model-only). ``highest`` = largest
        trailing number, ``last`` = newest by mtime. Returns None (with a warning)
        when the mode is set but nothing resumable exists.
        """
        mode = getattr(self.config, "checkpoint_restart", None)
        if not mode:
            return None
        candidates = [
            d for d in self.output_dir.glob("checkpoint-*")
            if d.is_dir() and (d / "training_state.pt").is_file()
        ]
        if not candidates:
            logger.warning(
                "checkpoint_restart=%r but no resumable checkpoint (with "
                "training_state.pt) found in %s; starting a fresh run.",
                mode, self.output_dir,
            )
            return None
        if mode == "last":
            return max(candidates, key=lambda d: d.stat().st_mtime)
        if mode == "highest":
            def _num(d: Path) -> int:
                m = re.search(r"(\d+)$", d.name)
                return int(m.group(1)) if m else -1
            return max(candidates, key=_num)
        logger.warning(
            "Unknown checkpoint_restart=%r (use 'highest' or 'last'); starting fresh.", mode
        )
        return None

    def _save_training_state(self, checkpoint_dir: Path) -> None:
        """Save optimizer/scheduler/counters/RNG for mid-run resume.

        Written only into numbered ``checkpoint-*`` dirs (not ``best``/``final``,
        which stay model-only and publishable). For Adam this roughly doubles a
        checkpoint's size (two moments per parameter). No-op without an optimizer.
        """
        if self.optimizer is None:
            return
        state = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "best_step": self.best_step,
            "patience_counter": self.patience_counter,
            "tail_origin_step": getattr(self, "_tail_origin_step", None),
            "optimizer": self.optimizer.state_dict(),
            "param_names": self._optimizer_param_names(),
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        torch.save(state, checkpoint_dir / "training_state.pt")

    def _optimizer_param_names(self) -> List[List[str]]:
        """Each optimizer group's parameter names, in the optimizer's own order (DDP's `module.` prefix dropped)."""
        names = {id(p): n.removeprefix("module.") for n, p in self.model.named_parameters()}
        return [[names[id(p)] for p in g["params"]] for g in self.optimizer.param_groups]

    def _load_optimizer_state(self, state: dict) -> None:
        """Load optimizer state matched to the CURRENT parameters BY NAME, not by position.

        `optimizer.load_state_dict` assigns saved moments by position. A warm-started run adds the junction, trigger
        link and mention link AFTER loading (they register last), while a reload of its checkpoint builds them in
        __init__ (in place): 46 of eb22c's 330 positions move, 28 change shape. Positional restore then hands
        parameters other parameters' moments -- the fused CUDA AdamW rejects it ("params, grads, exp_avgs,
        exp_avg_sqs must have the same dtype, device and layout"), the fused CPU kernel segfaults, and the 18
        same-shape swaps would be silently wrong (2026-10-22). Checkpoints saved without names are restored
        positionally only if every moment matches its parameter's shape; otherwise they are refused."""
        saved, saved_names = state["optimizer"], state.get("param_names")
        groups = self.optimizer.param_groups
        if saved_names is None:
            flat = [p for g in groups for p in g["params"]]
            order = [i for g in saved["param_groups"] for i in g["params"]]
            bad = [k for k, i in enumerate(order) if k < len(flat) and "exp_avg" in saved["state"].get(i, {})
                   and saved["state"][i]["exp_avg"].shape != flat[k].shape]
            if bad or len(order) != len(flat):
                raise RuntimeError(
                    f"training_state.pt has no parameter names and its optimizer moments do not line up with this "
                    f"model ({len(bad)} shape mismatches, {len(order)} saved vs {len(flat)} parameters): the run that "
                    f"saved it registered its parameters in a different order. Resume weights-only (fresh optimizer).")
            logger.warning("training_state.pt has no parameter names; restored by position (shapes all match, "
                           "order cannot be verified)")
            self.optimizer.load_state_dict(saved)
            return
        index = {n: i for names, g in zip(saved_names, saved["param_groups"]) for n, i in zip(names, g["params"])}
        current = self._optimizer_param_names()
        if len(current) != len(saved["param_groups"]):
            raise RuntimeError(f"optimizer has {len(current)} parameter groups, training_state.pt {len(saved['param_groups'])}")
        remapped, new_groups, k, fresh = {}, [], 0, []
        cfg = getattr(self, "config", None)
        reset_lrs = bool(getattr(cfg, "resume_reset_scheduler", False))
        for names, g, sg in zip(current, groups, saved["param_groups"]):
            ids = []
            for n, p in zip(names, g["params"]):
                i = index.get(n)
                if i is not None and i in saved["state"]:
                    moments = saved["state"][i]
                    if "exp_avg" in moments and moments["exp_avg"].shape != p.shape:
                        raise RuntimeError(f"{n}: saved moment shape {tuple(moments['exp_avg'].shape)} != {tuple(p.shape)}")
                    remapped[k] = moments
                elif i is None:
                    fresh.append(n)
                ids.append(k)
                k += 1
            grp = dict(sg, params=ids)
            if reset_lrs:
                grp["lr"] = g["lr"]
                grp["initial_lr"] = g["lr"]
            new_groups.append(grp)
        dropped = set(index) - {n for names in current for n in names}
        if fresh or dropped:
            logger.warning("optimizer restore by name: %d parameters start fresh (%s), %d saved ones unused (%s)",
                           len(fresh), fresh[:3], len(dropped), sorted(dropped)[:3])
        self.optimizer.load_state_dict({"state": remapped, "param_groups": new_groups})

    def _restore_training_state(self, state: dict, max_steps: Optional[int] = None) -> int:
        """Restore optimizer/scheduler/counters/RNG; return the epoch to resume at."""
        self._load_optimizer_state(state)
        # Optimizer tensors were loaded on CPU; move them to the training device.
        for opt_state in self.optimizer.state.values():
            for k, v in opt_state.items():
                if isinstance(v, torch.Tensor):
                    opt_state[k] = v.to(self.device)
        self.global_step = int(state.get("global_step", 0))
        cfg = getattr(self, "config", None)
        if getattr(cfg, "resume_reset_scheduler", False) and max_steps is not None:
            saved_origin = state.get("tail_origin_step")
            origin = int(saved_origin) if saved_origin is not None else self.global_step
            self._tail_origin_step = origin
            remaining = max(max_steps - origin, 1)
            tail_warmup = cfg.warmup_steps or int(remaining * cfg.warmup_ratio)
            elapsed_tail = max(self.global_step - origin, 0)
            for grp in self.optimizer.param_groups:
                grp["lr"] = grp["initial_lr"]
            self.scheduler = get_scheduler(
                self.optimizer, cfg.scheduler_type, remaining, tail_warmup,
                cfg.num_cycles, last_epoch=elapsed_tail - 1 if elapsed_tail > 0 else -1,
            )
            if getattr(self, "is_main_process", True):
                fn = self.scheduler.lr_lambdas[0]
                pts = {f"{int(f*100)}%": round(fn(min(int(f * remaining), max(remaining - 1, 0))), 3)
                       for f in (0.0, 0.25, 0.5, 0.75, 1.0)}
                logger.info(
                    "[lr-resume] resume_reset_scheduler=True origin_step=%d current_step=%d "
                    "remaining=%d warmup=%d base_lrs=%s -> multiplier %s",
                    origin, self.global_step, remaining, tail_warmup,
                    [g["initial_lr"] for g in self.optimizer.param_groups], pts,
                )
        elif self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])
        self.best_metric = state.get("best_metric", self.best_metric)
        self.best_epoch = state.get("best_epoch", self.best_epoch)
        self.best_step = state.get("best_step", self.best_step)
        self.patience_counter = int(state.get("patience_counter", 0))
        if state.get("torch_rng") is not None:
            torch.set_rng_state(state["torch_rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        return int(state.get("epoch", -1)) + 1

    def _setup_distributed(self):
        """Setup distributed training if enabled."""
        if self.is_distributed:
            # CUDA DDP pins the rank's GPU via device_ids; CPU/gloo DDP takes none.
            on_cuda = self.device.type == "cuda"
            self.model = DistributedDataParallel(
                self.model,
                device_ids=[self.config.local_rank] if on_cuda else None,
                output_device=self.config.local_rank if on_cuda else None,
                find_unused_parameters=self.config.ddp_find_unused_parameters,
                static_graph=self.config.ddp_static_graph,
                gradient_as_bucket_view=True,
                broadcast_buffers=False,
            )
            logger.info("Wrapped model in DistributedDataParallel")

    def _cleanup_distributed(self):
        if self.is_distributed and dist.is_initialized():
            dist.destroy_process_group()
        if self.is_distributed and hasattr(self.model, "module"):
            self.model = self.model.module
        self.is_distributed = False

    @property
    def is_main_process(self) -> bool:
        return not self.is_distributed or dist.get_rank() == 0

    @staticmethod
    def _safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
        """Safely divide two numbers, returning default if denominator is zero."""
        if denominator == 0:
            return default
        return numerator / denominator

    def _record_failed_batch(
        self,
        batch: Any,
        *,
        data_loader_step: int,
        error: BaseException,
    ) -> None:
        """Persist CPU-side sample contents without touching a failed device."""
        try:
            texts = list(getattr(batch, "original_texts", ()) or ())
            schemas = list(getattr(batch, "original_schemas", ()) or ())
            samples = []
            for sample_index in range(max(len(texts), len(schemas))):
                text = texts[sample_index] if sample_index < len(texts) else None
                schema = schemas[sample_index] if sample_index < len(schemas) else None
                canonical = json.dumps(
                    {"text": text, "schema": schema},
                    ensure_ascii=False,
                    sort_keys=True,
                    default=repr,
                )
                samples.append({
                    "sample_index": sample_index,
                    "sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                    "text": text,
                    "schema": schema,
                })

            rank = dist.get_rank() if self.is_distributed else 0
            record = {
                "timestamp": datetime.now().isoformat(),
                "rank": rank,
                "epoch": self.epoch,
                "global_step": self.global_step,
                "data_loader_step": data_loader_step,
                "error_type": type(error).__name__,
                "error": str(error),
                "samples": samples,
            }
            path = self.output_dir / (
                "failed_batches.jsonl"
                if not self.is_distributed
                else f"failed_batches.rank-{rank}.jsonl"
            )
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, default=repr))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            logger.error(
                "Recorded failing batch with %d sample(s) in %s",
                len(samples),
                path,
            )
        except Exception:
            # Diagnostics must never replace the original training exception.
            logger.exception("Could not record failing batch diagnostics")

    @classmethod
    def _diagnostic_json_value(cls, value: Any) -> Any:
        """Convert nested batch state, including tensors, to lossless JSON data."""
        if isinstance(value, torch.Tensor):
            tensor = value.detach().cpu()
            return {
                "__type__": "tensor",
                "dtype": str(tensor.dtype),
                "shape": list(tensor.shape),
                "values": tensor.tolist(),
            }
        if isinstance(value, np.ndarray):
            return {
                "__type__": "ndarray",
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "values": value.tolist(),
            }
        if isinstance(value, np.generic):
            return value.item()
        if is_dataclass(value) and not isinstance(value, type):
            result = {"__type__": type(value).__name__}
            result.update({
                item.name: cls._diagnostic_json_value(getattr(value, item.name))
                for item in dataclass_fields(value)
            })
            return result
        if isinstance(value, dict):
            return {
                str(key): cls._diagnostic_json_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [cls._diagnostic_json_value(item) for item in value]
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if hasattr(value, "__dict__"):
            result = {"__type__": type(value).__name__}
            result.update({
                str(key): cls._diagnostic_json_value(item)
                for key, item in vars(value).items()
            })
            return result
        return repr(value)

    def _record_debug_batch(
        self,
        batch: Any,
        *,
        data_loader_step: int,
        micro_batch_in_window: int,
        is_last_micro: bool,
    ) -> None:
        """Dump a complete pre-GPU batch for a configured diagnostic step."""
        try:
            rank = dist.get_rank() if self.is_distributed else 0
            record = {
                "timestamp": datetime.now().isoformat(),
                "rank": rank,
                "epoch": self.epoch,
                "global_step_before_batch": self.global_step,
                "data_loader_step": data_loader_step,
                "micro_batch_in_window": micro_batch_in_window,
                "is_last_micro": is_last_micro,
                "batch": self._diagnostic_json_value(batch),
            }
            path = self.output_dir / (
                "debug_batches.jsonl"
                if not self.is_distributed
                else f"debug_batches.rank-{rank}.jsonl"
            )
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            logger.warning(
                "Recorded full pre-GPU batch for global step %d in %s",
                self.global_step,
                path,
            )
        except Exception:
            # Diagnostics must never introduce a new training failure.
            logger.exception("Could not record configured batch diagnostics")

    def _get_model_config(self) -> Any:
        """Return the underlying model config, handling DDP-wrapped models."""
        base_model = self.model.module if self.is_distributed and hasattr(self.model, "module") else self.model
        return getattr(base_model, "config", None)

    def _validate_training_setup(self, train_dataset: ExtractorDataset, eval_dataset: Optional[ExtractorDataset]):
        """Validate training setup and raise informative errors for edge cases."""
        # Check if dataset is empty
        if len(train_dataset) == 0:
            raise ValueError("Training dataset is empty. Please provide at least one training example.")
        
        # Check if dataset is smaller than batch size
        if len(train_dataset) < self.config.batch_size:
            logger.warning(
                f"Training dataset size ({len(train_dataset)}) is smaller than batch_size "
                f"({self.config.batch_size}). Adjusting batch_size to {len(train_dataset)}."
            )
            # We'll handle this in _create_dataloader by adjusting drop_last
        
        # Check early stopping configuration
        if self.config.early_stopping:
            if eval_dataset is None:
                raise ValueError(
                    "early_stopping is enabled but no eval_data provided. "
                    "Please provide eval_data or disable early_stopping."
                )
            if len(eval_dataset) == 0:
                raise ValueError("Evaluation dataset is empty but early_stopping is enabled.")
        
        # Check eval strategy configuration
        if self.config.eval_strategy == "steps" and eval_dataset is None:
            logger.warning(
                "eval_strategy='steps' but no eval_data provided. "
                "Evaluation will be skipped."
            )
        
        # Warn about very small datasets
        if len(train_dataset) < self.config.gradient_accumulation_steps:
            logger.warning(
                f"Training dataset size ({len(train_dataset)}) is smaller than "
                f"gradient_accumulation_steps ({self.config.gradient_accumulation_steps}). "
                f"Training may not work as expected."
            )
    
    @staticmethod
    def _gold_injection_probability(
        progress: float, start: float, end: float, hold_fraction: float
    ) -> float:
        """Hold the initial injection rate, then linearly anneal to the end."""
        if progress <= hold_fraction:
            return float(start)
        fraction = min(
            max((progress - hold_fraction) / max(1.0 - hold_fraction, 1e-12), 0.0),
            1.0,
        )
        return float(start + (end - start) * fraction)

    @staticmethod
    def _soft_iou_anneal_scale(step: int, anneal_steps: int) -> float:
        """Linearly anneal soft-IoU supervision to exact zero."""
        if anneal_steps <= 0:
            return 0.0
        return max(1.0 - step / anneal_steps, 0.0)

    @staticmethod
    def _ddp_full_touch(model) -> torch.Tensor:
        """An exactly-zero term reaching EVERY trainable parameter on every step, so plain DDP sees the same used set.

        Which parameters get a gradient varies by batch (classifier, count head, coref link, relation heads each only
        on batches carrying their task: 78 eb22c tensors unused on one CMNEE batch). Plain DDP (find_unused_parameters=False) then
        fails "Expected to have finished reduction"; find_unused_parameters=True cannot be used because forward returns tensors
        that are not in the loss. With every parameter touched every step, every gradient is all-reduced."""
        return sum(p.sum() * 0.0 for p in model.parameters() if p.requires_grad)

    def _backward_one(
        self,
        batch,
        step: int,
        use_amp: bool,
        amp_dtype,
        *,
        is_last_micro: bool = True,
    ) -> torch.Tensor:
        """Run one micro-batch and always enter autograd/DDP collectives."""
        if self._skip_counter is None:
            self._skip_counter = torch.zeros(
                (), dtype=torch.long, device=self.device
            )
            self._loss_accum = torch.zeros(
                (), dtype=torch.float32, device=self.device
            )
        model = self.model.module if hasattr(self.model, "module") else self.model
        boundary_head = getattr(model, "boundary_head", None)
        if boundary_head is not None:
            planned = max(getattr(self, "_planned_max_steps", 1), 1)
            progress = self.global_step / planned
            injection_probability = self._gold_injection_probability(
                progress,
                self.config.gold_injection_start,
                self.config.gold_injection_end,
                self.config.gold_injection_hold_frac,
            )
            boundary_head.set_gold_injection_prob(injection_probability)
            warmup = getattr(
                getattr(boundary_head, "settings", None),
                "consistency_warmup_steps",
                0,
            )
            consistency_scale = (
                1.0 if warmup <= 0 else min(self.global_step / warmup, 1.0)
            )
            boundary_head.set_consistency_scale(consistency_scale)
            soft_iou_steps = getattr(
                getattr(boundary_head, "settings", None),
                "soft_iou_anneal_steps",
                0,
            )
            soft_iou_scale = self._soft_iou_anneal_scale(
                self.global_step, soft_iou_steps
            )
            boundary_head.set_soft_iou_scale(soft_iou_scale)
        diagnostics_interval = (
            self.config.diagnostics_every_n_steps or self.config.logging_steps
        )
        collect = bool(
            boundary_head is not None
            and self.config.log_proposal_metrics
            and (self.global_step + 1) % diagnostics_interval == 0
        )
        previous_collect = getattr(boundary_head, "collect_diagnostics", False)
        if boundary_head is not None:
            boundary_head.collect_diagnostics = collect
        sync_ctx = (
            contextlib.nullcontext()
            if is_last_micro or not self.is_distributed
            else self.model.no_sync()
        )
        try:
            with sync_ctx:
                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=use_amp,
                    dtype=amp_dtype,
                ):
                    if use_amp and not getattr(self, "_amp_logged", False):
                        self._amp_logged = True
                        logger.info(
                            "autocast live: device=%s dtype=%s enabled=%s",
                            self.device.type,
                            amp_dtype,
                            torch.is_autocast_enabled(self.device.type),
                        )
                    outputs = self.model(batch)
                    loss = outputs.get("total_loss")
                    if loss is None:
                        zero = getattr(model, "_zero_loss", None)
                        loss = (
                            zero(self.device)
                            if zero is not None
                            else sum(
                                (parameter.sum() * 0.0)
                                for parameter in model.parameters()
                                if parameter.requires_grad
                            )
                        )
                    elif not loss.requires_grad:
                        zero = getattr(model, "_zero_loss", None)
                        touch = (
                            zero(self.device)
                            if zero is not None
                            else sum(
                                (parameter.sum() * 0.0)
                                for parameter in model.parameters()
                                if parameter.requires_grad
                            )
                        )
                        loss = loss.detach() * 0.0 + touch

                    finite = torch.isfinite(loss.detach()).all()
                    if not bool(finite):
                        # Record WHICH terms went non-finite. Without this the only
                        # signal is a count, which costs a whole GPU run to localize.
                        for _name, _value in (getattr(outputs, "losses", None) or {}).items():
                            if _value is None:
                                continue
                            try:
                                if not bool(torch.isfinite(_value.detach()).all()):
                                    self._nonfinite_terms[_name] = (
                                        self._nonfinite_terms.get(_name, 0) + 1
                                    )
                            except (AttributeError, RuntimeError):
                                continue
                    if self.is_distributed and self.config.ddp_consensus_check:
                        bad = (~finite).to(dtype=torch.float32)
                        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
                        finite = bad == 0
                    self._loss_finite_flag = finite
                    loss = torch.where(finite, loss, torch.zeros_like(loss))
                    reported_loss = loss.detach()
                    if self.config.gradient_accumulation_steps > 1:
                        loss = loss / self.config.gradient_accumulation_steps
                    if self.is_distributed:
                        loss = loss + self._ddp_full_touch(model)

                if self.config.fp16:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
        finally:
            if boundary_head is not None:
                boundary_head.collect_diagnostics = previous_collect

        self._skip_counter.add_((~finite).to(self._skip_counter.dtype))
        self._loss_accum.add_(reported_loss.float())
        self._last_train_outputs = outputs
        return reported_loss

    def _renormalize_partial_accumulation(self, micro_batches: int) -> None:
        """Correct gradients from an incomplete accumulation window."""
        accumulation = self.config.gradient_accumulation_steps
        if not 0 < micro_batches < accumulation:
            return
        scale = accumulation / micro_batches
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(scale)

    def _flush_delayed_counters(self) -> None:
        """Read device counters only at an explicit logging boundary."""
        if self._skip_counter is None:
            return
        skipped = int(self._skip_counter.item())
        self._skip_counter.zero_()
        if skipped:
            message = f"{skipped} non-finite micro-batch loss(es) were zeroed"
            # getattr: upstream's contract tests construct a trainer with
            # object.__new__ and never run __init__, and this is optional reporting
            # state, not something to abort a flush over.
            nonfinite_terms = getattr(self, "_nonfinite_terms", None)
            if nonfinite_terms:
                worst = sorted(nonfinite_terms.items(), key=lambda kv: -kv[1])
                message += " -- offending terms: " + ", ".join(
                    f"{name}x{count}" for name, count in worst[:6]
                )
                self._nonfinite_terms = {}
            if self.config.strict_training and not self.config.ignore_nonfinite_losses:
                raise FloatingPointError(message)
            logger.warning(message)

    @staticmethod
    def _proposal_metric_ratios(values: Dict[str, Any], prefix: str) -> Dict[str, float]:
        """Convert accumulated proposal diagnostic counts to public ratios."""
        def scalar(name: str) -> float:
            value = values.get(name)
            if value is None:
                return 0.0
            if isinstance(value, torch.Tensor):
                return float(value.detach().cpu())
            return float(value)

        gold_total = scalar("proposal_gold_total")
        boundary_total = scalar("boundary_total")
        valid_queries = scalar("valid_queries")
        result: Dict[str, float] = {}
        if gold_total > 0:
            result[f"{prefix}_proposal_oracle_recall"] = (
                scalar("proposal_gold_hit") / gold_total
            )
        if boundary_total > 0:
            result[f"{prefix}_start_recall"] = scalar("start_hit") / boundary_total
            result[f"{prefix}_end_recall"] = scalar("end_hit") / boundary_total
        if valid_queries > 0:
            result[f"{prefix}_candidates_per_query"] = (
                scalar("unique_candidates") / valid_queries
            )
        for label in ("1", "2", "3_4", "5_8", "9_plus"):
            total = scalar(f"length_{label}_total")
            if total > 0:
                result[f"{prefix}_recall_length_{label}"] = (
                    scalar(f"length_{label}_hit") / total
                )
        absent_total = scalar("absent_query_total")
        if absent_total > 0:
            result[f"{prefix}_absent_query_false_positive_rate"] = (
                scalar("absent_query_false_positive") / absent_total
            )
        return result

    def _group_grad_norms(self) -> Dict[str, float]:
        """Pre-clip gradient norm per module group (first two name parts, DDP prefix dropped). One sync.

        The total norm says a gradient spiked, not where: eb22c's event heads learned in epoch 1 and collapsed in
        epoch 2 at peak LR (2026-10-20), and clipping to 1.0 lets one exploding group starve every other head."""
        sq: Dict[str, torch.Tensor] = {}
        for name, param in self.model.named_parameters():
            if param.grad is None:
                continue
            group = ".".join(name.removeprefix("module.").split(".")[:2])
            g = torch.linalg.vector_norm(param.grad.detach().float()) ** 2
            sq[group] = sq[group] + g if group in sq else g
        if not sq:
            return {}
        values = torch.stack(list(sq.values())).sqrt().tolist()
        return dict(zip(sq.keys(), values))

    def _optimizer_step(self) -> bool:
        """Apply one optimizer update over the accumulated gradients.

        Always clears the gradient buffers afterwards. Returns ``True`` when the
        parameters were actually updated. Under AMP, ``GradScaler.step`` skips
        the update on non-finite gradients (signalled by a decreased loss
        scale); in that case the scheduler is not advanced so the LR schedule
        stays aligned with the number of real optimizer steps.
        """
        if self.config.fp16:
            self.scaler.unscale_(self.optimizer)

        self._note_candidate_pool_gradient()
        if (self.global_step + 1) % max(self.config.logging_steps, 1) == 0:
            self._last_group_grad_norms = self._group_grad_norms()
        probe = self.global_step < self.config.ddp_sync_probe_steps
        if probe:
            self._check_ddp_sync("grads")

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self._last_grad_norm = (
            grad_norm.detach() if isinstance(grad_norm, torch.Tensor) else grad_norm
        )

        if self.config.fp16:
            previous_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < previous_scale:
                self.optimizer.zero_grad(set_to_none=True)
                return False
        else:
            self.optimizer.step()

        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        if probe:
            self._check_ddp_sync("weights")
        return True

    def _note_candidate_pool_gradient(self) -> None:
        """Print, once, whether the SHARED candidate pool is carrying gradient.

        A gate for `candidate_pool` A/Bs, and it is built to be capable of failing.
        `shared_pool_builder` and `shared_pool_scorer` are constructed in EVERY
        checkpoint regardless of the flag (model.py:246), so their presence proves
        nothing and a state_dict check proves only that a warm start is safe. What
        separates the arms is whether the forward reaches them:

            control    [pool] candidate_pool=per_query  shared-pool grad norm 0.0e+00
            treatment  [pool] candidate_pool=shared     shared-pool grad norm 3.4e-02

        IF BOTH ARMS PRINT 0.0, THE TREATMENT DID NOT APPLY and there is no
        experiment -- stop before reading an F1. This project has published an
        inert arm as a null more than once; the rule earned from those is that
        anything proving a treatment applied must be emitted after logging exists
        and from a point where the thing has actually happened. Here that means
        after a real backward, while the gradients are still live -- one line up,
        inside `_optimizer_step` before the buffers are cleared.
        """
        if getattr(self, "_pool_gradient_noted", False):
            return
        self._pool_gradient_noted = True
        # SPAN models have no boundary head, and `nn.Module.__getattr__` RAISES rather than
        # returning None -- so this must be a getattr with a default on the attribute itself,
        # not on one of its fields. Reaching straight for `self.model.boundary_settings` broke
        # every span training test with `'GLiNER2' object has no attribute`.
        settings = getattr(self.model, "boundary_settings", None)
        if settings is None:
            return
        total = 0.0
        found = 0
        for name, param in self.model.named_parameters():
            if "shared_pool" not in name or param.grad is None:
                continue
            found += 1
            total += float(param.grad.detach().float().norm() ** 2)
        pool = getattr(settings, "candidate_pool", "?")
        logger.info(
            "[pool] candidate_pool=%s  shared-pool grad norm %.3e over %d tensor(s)",
            pool, total ** 0.5, found,
        )

    def _log_span_residual_init(self) -> None:
        """One line after logging exists, from the weights, so a from-scratch eb22e run can fail this gate.

        The flag zeros the post-eb21 span terms at construction. This reads those tensors at trainer
        construction, before any step. A fresh eb22e run prints zeros. A resume that loaded weights
        first prints the loaded values.
        """
        head = getattr(self.model, "boundary_head", None)
        settings = getattr(head, "settings", None)
        if settings is None or not settings.span_residual_zero_init:
            return
        scorer = head.pair_scorer

        def _absmax(layer) -> float:
            if layer is None:
                return float("nan")
            return float(layer.weight.detach().abs().max())

        inside = scorer.inside_weight
        inside_bias = float(inside.bias.detach()) if isinstance(inside, nn.Linear) else float("nan")
        blocks = head.boundary_encoder.attention_blocks
        attn = float(blocks[0].output_projection.weight.detach().abs().max()) if blocks else float("nan")
        logger.info(
            "[span-residual] zero_init live endpoint_absmax=%.6g content_bias_absmax=%.6g "
            "inside_bias=%.6g attn_out_absmax=%.6g rotary=%s",
            _absmax(scorer.endpoint_difference_projection),
            _absmax(scorer.content_bias),
            inside_bias,
            attn,
            settings.enable_rotary_endpoints,
        )

    def _wired(self, dataset, is_train: bool):
        """A configured injector that never reached the dataset must stop the run.

        Declaring `negative_pools` and getting no negatives cost a 16-hour A/B and put an
        inert treatment arm into a published verdict. Silence is the failure mode this
        guards: nothing downstream can tell "no negatives configured" from "configured and
        dropped on the floor".
        """
        if dataset is None:
            return dataset
        mode = getattr(self.config, "coref_clusters", "enable")
        want_coref = mode == "enable"
        want_expand = is_train and want_coref and bool(getattr(self.config, "expand_argument_coref", False))
        if getattr(dataset, "use_coref_clusters", None) != want_coref:
            raise SystemExit(
                f"[argument-coref] dataset.use_coref_clusters={getattr(dataset, 'use_coref_clusters', None)!r} "
                f"disagrees with expected {want_coref!r} (config.coref_clusters={mode!r}). "
                "Refusing to start."
            )
        if getattr(dataset, "expand_argument_coref", None) != want_expand:
            raise SystemExit(
                f"[argument-coref] dataset.expand_argument_coref={getattr(dataset, 'expand_argument_coref', None)!r} "
                f"disagrees with expected {want_expand!r} (is_train={is_train}, "
                f"coref_clusters={mode!r}, "
                f"config.expand_argument_coref={getattr(self.config, 'expand_argument_coref', False)!r}). "
                "Refusing to start."
            )
        if not is_train:
            return dataset
        wanted = bool(self.config.negative_pools and self.config.negative_labels_per_dim)
        if wanted and getattr(dataset, "negatives", None) is None:
            raise SystemExit(
                "[negatives] configured (negative_pools + negative_labels_per_dim) but the "
                "training dataset carries NO injector -- the run would train without them. "
                "Refusing to start."
            )
        stats = getattr(dataset, "coref_attach_stats", None) or {}
        if self.is_main_process:
            model = getattr(self, "model", None)
            unwrap = model.module if hasattr(model, "module") else model
            bs = getattr(unwrap, "boundary_settings", None)
            elink_w = getattr(bs, "entity_coref_link_weight", None) if bs is not None else None
            ecoref_thr = getattr(bs, "entity_coref_threshold", None) if bs is not None else None
            logger.info(
                "[argument-coref] coref_clusters=%s | expand_argument_coref=%s | "
                "entity_coref_link_weight=%s | entity_coref_threshold=%s | "
                "attached clusters to %d event records (%d coref-only records left in the mix, %d ambiguous texts)",
                mode,
                dataset.expand_argument_coref,
                elink_w,
                ecoref_thr,
                stats.get("attached", 0),
                stats.get("coref_only", 0),
                stats.get("ambiguous", 0),
            )
        return dataset

    def _prepare_data(self, data: TrainDataInput, is_train: bool = True) -> ExtractorDataset:
        """Convert any supported data format to ExtractorDataset."""
        if data is None:
            return None

        if isinstance(data, ExtractorDataset):
            return data

        max_samples = self.config.max_train_samples if is_train else self.config.max_eval_samples

        guide_scores = self._guide_scores() if is_train else None
        negatives = self._negative_labels() if is_train else None
        use_coref = getattr(self.config, "coref_clusters", "enable") == "enable"
        expand_coref = is_train and use_coref and bool(getattr(self.config, "expand_argument_coref", False))

        if not self.config.sliding_window:
            dataset = ExtractorDataset(
                data=data,
                max_samples=max_samples,
                shuffle=is_train,
                seed=self.config.seed,
                validate=self.config.validate_data if is_train else False,
                guide_scores=guide_scores,
                rivals_per_record=self.config.rivals_per_record,
                negatives=negatives,
                expand_argument_coref=expand_coref,
                use_coref_clusters=use_coref,
            )
            if is_train and use_coref and dataset is not None:
                from gliner2.processing.argument_coref import attach_coref_copies
                dataset.coref_attach_stats = attach_coref_copies(dataset.data)
            return self._wired(dataset, is_train)

        # Sliding window: load records, expand each into overlapping subword windows
        # (max_len window / window_stride step; each chunk keeps only annotations whose
        # surfaces fall inside it), then reshuffle before building the dataset -- so a
        # short-context encoder can train/eval/test on long docs without truncation.
        # (Inference-time windowing is handled by extract_long/batch_extract_long.)
        from gliner2.training.chunking import chunk_records
        records = DataLoader_Factory.load(
            data=data,
            max_samples=-1,
            shuffle=False,  # reshuffled after chunking
            seed=self.config.seed,
            validate=self.config.validate_data if is_train else False,
        )
        # THE CAP IS A RANDOM DRAW, NOT A PREFIX. `load(shuffle=False)` slices the first N
        # records in FILE order, so on eb18's mix a 30k cap was 100% sentence_rex -- a
        # relation corpus with no events -- and every arm of a fast event A/B would have
        # trained on zero event data. The draw has its OWN seed so arms that differ in
        # `seed` still train on the identical subset.
        if max_samples > 0 and len(records) > max_samples:
            n_before = len(records)
            records = random.Random(self.config.max_samples_seed).sample(records, max_samples)
            # The caller still holds the full list. Drop it, or the cap does not free the memory.
            if isinstance(data, list):
                data.clear()
            import gc
            gc.collect()
            logger.info("sample cap: kept %d of %d %s records", len(records), n_before, "train" if is_train else "eval")
        window_size = int(self.config.max_len or 512)
        stride = int(self.config.window_stride or window_size)
        split = "train" if is_train else "eval"
        n_in = len(records)
        from gliner2.processing.argument_coref import attach_coref_copies
        coref_attach_stats = attach_coref_copies(records) if (is_train and use_coref) else {
            "attached": 0, "ambiguous": 0, "coref_only": 0}
        metric_documents = None
        if not is_train and self.config.eval_full_documents:
            metric_documents = ExtractorDataset(
                records, shuffle=False, expand_argument_coref=False, use_coref_clusters=use_coref,
            )
        records = chunk_records(
            records,
            tokenizer=self.processor.tokenizer,
            window_size=window_size,
            stride=stride,
            desc=f"chunking {split}",
            show_progress=self.is_main_process,
            use_coref_clusters=use_coref,
        )
        if self.is_main_process:
            logger.info(
                "[sliding-window] %s: %d records -> %d chunks (window_size=%d subwords, stride=%d)",
                split, n_in, len(records), window_size, stride,
            )
        random.Random(self.config.seed).shuffle(records)

        # Chunking rewrites the text, so cached scores (keyed by the full record's text)
        # simply will not be found -- the veto goes quiet rather than acting on the wrong
        # spans. Precompute against the chunked corpus if the two are to be combined.
        dataset = ExtractorDataset(
            data=records,
            max_samples=-1,   # already applied
            shuffle=False,    # already shuffled
            seed=self.config.seed,
            validate=False,   # already validated
            guide_scores=guide_scores,
            rivals_per_record=self.config.rivals_per_record,
            # THE LINE THAT WAS MISSING FROM 2026-09-16 TO 2026-09-19. `negatives=` was added
            # to the branch above and not to this one, so EVERY config combining
            # `negative_pools` with `sliding_window: true` trained with no injected negatives
            # at all -- silently, because `label negatives ON` is logged by the LOADER and
            # says nothing about whether the dataset ever received the injector.
            negatives=negatives,
            expand_argument_coref=expand_coref,
            use_coref_clusters=use_coref,
        )
        if is_train and dataset is not None:
            dataset.coref_attach_stats = coref_attach_stats
        if metric_documents is not None:
            dataset.metric_documents = metric_documents
            logger.info("[selection] %d original documents; eval loss on %d windows",
                        len(metric_documents), len(dataset))
        return self._wired(dataset, is_train)

    def _negative_labels(self):
        """Load the negative-label injector once, or None when the feature is off."""
        if not (self.config.negative_pools and self.config.negative_labels_per_dim):
            return None
        cached = getattr(self, "_negatives_cache", None)
        if cached is None:
            from gliner2.training.negatives import NegativeLabels
            cached = NegativeLabels.load(
                self.config.negative_pools,
                self.config.negative_labels_per_dim,
                seed=self.config.negative_label_seed,
                max_per_record=self.config.negative_max_per_record,
                partial=getattr(self.config, "partial_annotation", None),
                gold_free_dims=self.config.negative_gold_free_dims,
                k_sampling=self.config.negative_k_sampling,
                schedule=self.config.negative_labels_schedule,
                gold_full_roles=self.config.negative_gold_full_roles,
            )
            self._negatives_cache = cached
            logger.info("label negatives ON: %s from %s | partial-annotation "
                        "protected corpora: %s | gold_free_dims=%s k_sampling=%s max_per_record=%s "
                        "gold_full_roles=%s",
                        self.config.negative_labels_per_dim, self.config.negative_pools,
                        sorted(cached.partial) or "NONE", self.config.negative_gold_free_dims,
                        self.config.negative_k_sampling, self.config.negative_max_per_record,
                        cached.gold_full_roles)
            if self.config.negative_labels_schedule:
                logger.info("label negatives SCHEDULE (per epoch): %s", self.config.negative_labels_schedule)
        return cached

    def _guide_scores(self):
        """Load the guide cache once and hand it to the model as well as the dataset."""
        if not self.config.guide_scores:
            return None
        if getattr(self, "_guide_cache", None) is None:
            from gliner2.training.guide_scores import GuideScores
            model = self.model.module if hasattr(self.model, "module") else self.model
            if not hasattr(model, "set_guide_scores"):
                raise ValueError(
                    "guide_scores needs the boundary architecture -- the GIST veto acts on "
                    "boundary candidate scores, which the span path does not produce"
                )
            self._guide_cache = GuideScores.load(self.config.guide_scores)
            if self.is_main_process:
                logger.info("[gist] loaded %d cached guide records from %s",
                            len(self._guide_cache), self.config.guide_scores)
            model.set_guide_scores(self._guide_cache)
        return self._guide_cache

    def _write_eval_metrics(self, metrics: Dict, is_best: bool) -> None:
        """Persist every eval: one line per eval in ``eval_history.jsonl`` (a run stopped by hand keeps every epoch),
        and the BEST eval's metrics in ``eval_metrics.json`` in ``output_dir`` and ``best/``. Main process only.

        Defined since 2026-08-05 (3e05e97) but never called, so no run wrote either file until 2026-10-20."""
        if not self.is_main_process:
            return
        row = {**metrics, "eval_epoch": self.epoch + 1, "eval_step": self.global_step, "is_best": is_best}
        with open(self.output_dir / "eval_history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, default=str, ensure_ascii=False) + "\n")
        if not is_best:
            return
        payload = json.dumps(row, indent=2, default=str, ensure_ascii=False)
        (self.output_dir / "eval_metrics.json").write_text(payload, encoding="utf-8")
        best_dir = self.output_dir / "best"
        if best_dir.is_dir():
            (best_dir / "eval_metrics.json").write_text(payload, encoding="utf-8")

    def _create_optimizer(self) -> AdamW:
        """Create optimizer with appropriate parameters based on LoRA configuration."""
        optimizer_kwargs = {
            "betas": (self.config.adam_beta1, self.config.adam_beta2),
            "eps": self.config.adam_epsilon,
        }
        if self.device.type == "cuda" and self.config.fused_optimizer:
            optimizer_kwargs["fused"] = True
        else:
            optimizer_kwargs["foreach"] = True
        if self.config.use_lora:
            enc_lora, task_lora = [], []
            for name, param in self.model.named_parameters():
                if not param.requires_grad:
                    continue
                clean = (
                    name.removeprefix("module.")
                    .removeprefix("base_model.model.")
                    .removeprefix("base_model.")
                )
                is_backbone = (
                    clean.startswith("encoder.")
                    if self.config.encoder_lr_backbone_only
                    else "encoder" in clean
                )
                (enc_lora if is_backbone else task_lora).append(param)
            if not enc_lora and not task_lora:
                raise ValueError("No LoRA parameters found. Check LoRA configuration.")
            logger.info(
                "[optim-lora] encoder_lr %.1e: %d tensors | task_lr %.1e: %d tensors",
                self.config.encoder_lr, len(enc_lora), self.config.task_lr, len(task_lora),
            )
            groups = []
            if enc_lora:
                groups.append({"params": enc_lora, "lr": self.config.encoder_lr, "weight_decay": self.config.weight_decay})
            if task_lora:
                groups.append({"params": task_lora, "lr": self.config.task_lr, "weight_decay": self.config.weight_decay})
            return AdamW(groups, **optimizer_kwargs)
        # Normal training: separate LRs for the pretrained backbone (``encoder.*``)
        # and task-specific heads (including ``boundary_head.boundary_encoder`` and
        # ``boundary_head.candidate_encoder``, which train at ``task_lr`` when
        # ``encoder_lr_backbone_only`` is set).
        encoder_params = []
        task_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            clean = name.removeprefix("module.")
            is_backbone = (
                clean.startswith("encoder.") or clean == "encoder"
                if self.config.encoder_lr_backbone_only
                else "encoder" in clean
            )
            if is_backbone:
                encoder_params.append(param)
            else:
                task_params.append(param)

        enc_ids = {id(p) for p in encoder_params}
        task_ids = {id(p) for p in task_params}
        head_enc = [n for n, p in self.model.named_parameters()
                    if ("boundary_encoder" in n or "candidate_encoder" in n) and p.requires_grad]
        logger.info("[optim] encoder_lr %.1e: %d tensors | task_lr %.1e: %d tensors | head encoders (%d tensors) on %s "
                    "(encoder_lr_backbone_only=%s)", self.config.encoder_lr, len(encoder_params), self.config.task_lr,
                    len(task_params), len(head_enc),
                    "task_lr" if all(id(p) in task_ids for n, p in self.model.named_parameters() if n in head_enc)
                    else "encoder_lr", self.config.encoder_lr_backbone_only)
        for line in describe_links(self.model):
            logger.info(line)
        assert not (enc_ids & task_ids), "encoder/task optimizer groups overlap"
        assert len(enc_ids | task_ids) == len(encoder_params) + len(task_params), (
            "duplicate parameters across optimizer groups"
        )
        return AdamW(
            [
                {"params": encoder_params, "lr": self.config.encoder_lr, "weight_decay": self.config.weight_decay},
                {"params": task_params, "lr": self.config.task_lr, "weight_decay": self.config.weight_decay},
            ],
            **optimizer_kwargs,
        )

    @staticmethod
    def recall_gate_exit_code(
        metrics: Dict[str, float],
        *,
        overall_gate: float = 0.97,
        long_gate: float = 0.93,
    ) -> int:
        """Return a process-style exit code for oracle-recall launch gates."""
        overall = metrics.get("dry_run_proposal_oracle_recall", 0.0)
        long_recall = metrics.get("dry_run_recall_length_9_plus", 1.0)
        return int(overall < overall_gate or long_recall < long_gate)

    def _run_recall_dry_run(self, train_loader) -> Dict[str, float]:
        """Measure injection-off proposal recall without updating parameters."""
        model = self.model.module if hasattr(self.model, "module") else self.model
        if getattr(model, "architecture", "span") != "boundary":
            raise ValueError("dry_run_recall_steps requires architecture='boundary'")
        was_training = self.model.training
        self.model.eval()
        counts: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for step, batch in enumerate(train_loader):
                if step >= self.config.dry_run_recall_steps:
                    break
                outputs = self.model(
                    batch,
                    gold_injection_prob=0.0,
                    collect_diagnostics=True,
                )
                for key, value in (getattr(outputs, "metrics", None) or {}).items():
                    detached = value.detach()
                    counts[key] = counts.get(key, torch.zeros_like(detached)) + detached
        if was_training:
            self.model.train()
        metrics = self._proposal_metric_ratios(counts, "dry_run")
        active_pool = getattr(
            model.boundary_head.settings, "candidate_pool", "per_query"
        )
        metrics.update(
            self._proposal_metric_ratios(counts, f"dry_run_{active_pool}")
        )
        comparison_pool = "shared" if active_pool == "per_query" else "per_query"
        comparison_counts = {
            key[len(comparison_pool) + 1:]: value
            for key, value in counts.items()
            if key.startswith(f"{comparison_pool}_")
        }
        metrics.update(
            self._proposal_metric_ratios(
                comparison_counts, f"dry_run_{comparison_pool}"
            )
        )
        metrics["dry_run_candidate_budget"] = float(
            (
                model.boundary_head.settings.pool_size
                if active_pool == "shared"
                else model.boundary_head.settings.candidate_budget
            )
        )
        metrics["dry_run_per_query_candidate_budget"] = float(
            model.boundary_head.settings.candidate_budget
        )
        metrics["dry_run_shared_candidate_budget"] = float(
            getattr(
                model.boundary_head.settings,
                "pool_size",
                model.boundary_head.settings.candidate_budget,
            )
        )
        metrics["dry_run_absent_query_total"] = float(
            counts.get("absent_query_total", torch.zeros(())).cpu()
        )
        columns = (
            "dry_run_proposal_oracle_recall",
            "dry_run_start_recall",
            "dry_run_end_recall",
            "dry_run_recall_length_1",
            "dry_run_recall_length_2",
            "dry_run_recall_length_3_4",
            "dry_run_recall_length_5_8",
            "dry_run_recall_length_9_plus",
            "dry_run_candidates_per_query",
            "dry_run_candidate_budget",
            "dry_run_absent_query_total",
        )
        logger.info(
            "Oracle recall dry run (gold injection=0, no weight updates)\n%s",
            "\n".join(f"{key}: {metrics.get(key, 0.0):.6g}" for key in columns),
        )
        return metrics

    def _create_dataloader(self, dataset: ExtractorDataset, batch_size: int, shuffle: bool = True, is_training: bool = True) -> DataLoader:
        track_row_ordinals = is_training and self._row_order_receipt is not None
        if track_row_ordinals:
            if not isinstance(dataset, ExtractorDataset):
                raise ValueError("row-order receipt requires an ExtractorDataset")
            dataset.track_row_ordinals = True
        sampler = None
        base_model = (
            self.model.module
            if self.is_distributed and hasattr(self.model, "module")
            else self.model
        )
        architecture = getattr(base_model, "architecture", "span")
        use_length_groups = (
            architecture == "boundary"
            and is_training
            and shuffle
            and self.config.group_by_length
        )
        effective_batch_size = min(batch_size, len(dataset))
        if use_length_groups and self.is_distributed:
            sampler = DistributedLengthGroupedSampler(
                dataset.lengths,
                effective_batch_size,
                window_batches=self.config.length_group_window_batches,
                seed=self.config.seed,
            )
            shuffle = False
        elif use_length_groups:
            sampler = LengthGroupedSampler(
                dataset.lengths,
                effective_batch_size,
                window_batches=self.config.length_group_window_batches,
                seed=self.config.seed,
            )
            shuffle = False
        elif self.is_distributed:
            sampler = DistributedSampler(dataset, shuffle=shuffle)
            shuffle = False
        if track_row_ordinals:
            self._row_order_receipt.bind_sampler(
                f"native.length_grouped(window={self.config.length_group_window_batches})"
                if use_length_groups else "native.random" if shuffle else "native.sequential"
            )

        model_config = self._get_model_config()
        max_len = self.config.max_len or getattr(model_config, "max_len", None)
        max_gold = getattr(model_config, "boundary_head", {}).get("max_gold_per_query", 32)
        # Eval collator builds gold targets (build_targets=True) so the eval
        # loss is supervised and finite even on extraction-only eval sets. Gold
        # injection into proposals stays gated on model.training, so eval is
        # unbiased.
        collator = ExtractorCollator(
            self.processor, is_training=is_training, max_len=max_len,
            architecture=architecture, max_gold_per_query=max_gold,
            error_policy=getattr(self.config, "error_policy", "raise"),
            build_targets=None if is_training else True,
            on_capacity_exceeded=self.config.on_capacity_exceeded,
            event_records=bool(
                getattr(model_config, "boundary_head", {}).get("event_records", False)
            ),
            allow_invalid_samples=self.config.allow_invalid_samples,
            ignore_missing_entities=bool(getattr(self.config, "ignore_missing_entities", False)),
            suppress_orphaned_queries=(
                is_training and bool(getattr(self.config, "suppress_orphaned_queries", False))
            ),


            dedupe_contained_entity_spans=self.config.dedupe_contained_entity_spans,
            relation_gold_pairs=self.config.relation_gold_pairs,
            track_row_ordinals=track_row_ordinals,
        )

        # Fix Bug #1 & #9: Handle small datasets
        # If dataset is smaller than batch_size, adjust to prevent empty dataloader
        drop_last = is_training and len(dataset) > batch_size
        
        # Adjust num_workers for small datasets
        effective_num_workers = (
            self.config.num_workers if len(dataset) > self.config.num_workers else 0
        )
        # WAS: forced to 0 on darwin/mps, because macOS spawn must pickle the
        # tokenizer-bearing collator. The comment blamed "fast tokenizers ... non-picklable
        # cached callables"; measured 2026-09-22, the fast tokenizer pickles FINE (13.7MB,
        # byte-exact roundtrip) and the single offender was `SchemaTransformer
        # ._tokenize_cached`, a functools.lru_cache wrapper -- those can never be pickled.
        # The processor now drops and rebuilds it in __getstate__/__setstate__, and a real
        # DataLoader with num_workers=4 runs on darwin (verified, 4 worker processes).
        #
        # THE COST OF THE OLD GUARD WAS NOT SPEED. It meant a local run and a GPU run
        # executed structurally different data paths -- one process here, forked workers
        # there -- so any defect needing worker semantics was invisible on the operator's
        # machine BY CONSTRUCTION. That is why an eb17 crash reproducible on the box within
        # 6,269 steps survived five local traces over ~600k samples.
        #
        # MPS keeps the old behaviour: it is a device question (shared-memory tensors),
        # not a pickling one, and nothing here has measured it.
        if self.device.type == "mps":
            effective_num_workers = 0

        if effective_num_workers > 0:
            _probe_cpu_tensor_ipc(effective_num_workers)

        # Python 3.14 changed Linux's default multiprocessing start method to
        # 'forkserver', which pickles the collator to each worker. The collator
        # holds the transformers tokenizer, whose lru_cache-wrapped tokenize
        # method is not picklable, so a num_workers>0 loader raises PicklingError.
        # 'fork' (workers inherit memory, no pickling) restores the pre-3.14
        # behavior; scoped to Linux where fork is available and the default shifted.
        mp_context = (
            "fork"
            if effective_num_workers > 0 and sys.platform.startswith("linux")
            else None
        )
        return DataLoader(
            dataset,
            batch_size=effective_batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=effective_num_workers,
            pin_memory=self.config.pin_memory and self.device.type == "cuda",
            prefetch_factor=self.config.prefetch_factor if effective_num_workers > 0 else None,
            collate_fn=collator,
            drop_last=drop_last,
            persistent_workers=effective_num_workers > 0,
            multiprocessing_context=mp_context,
        )

    def train(
            self,
            train_data: TrainDataInput = None,
            eval_data: TrainDataInput = None,
            *,
            row_order_attempt_id: str | None = None,
            row_order_identities: Sequence[str] | None = None,
            row_order_source_binding: str | None = None,
    ) -> Dict[str, Any]:
        """
        Main training loop.

        Parameters
        ----------
        train_data : TrainDataInput, optional
            Training data. Supports all formats:
            - str/Path: JSONL file path
            - List[str/Path]: Multiple JSONL files
            - List[InputExample]: List of examples
            - TrainingDataset: Dataset object
            - List[Dict]: Raw records

        eval_data : TrainDataInput, optional
            Evaluation data (same formats supported).

        row_order_attempt_id, row_order_identities, row_order_source_binding : optional
            Together, request a consumed-row-order receipt: one private 64-hex
            identity per ``train_data`` source row, hashed in consumption order.

        Returns
        -------
        Dict[str, Any]
            Training summary with metrics history.
        """
        # Prepare datasets
        train_data = train_data or self.train_data
        eval_data = eval_data or self.eval_data

        if train_data is None:
            raise ValueError("No training data provided")

        if row_order_attempt_id is not None and self.is_distributed:
            raise ValueError("global row-order receipt is unavailable for distributed training")
        self._row_order_receipt = None
        if (
            row_order_attempt_id is not None
            or row_order_identities is not None
            or row_order_source_binding is not None
        ):
            if row_order_attempt_id is None or row_order_identities is None or row_order_source_binding is None:
                raise ValueError("row-order receipt requires an attempt, row identities and a source binding")
            self._row_order_receipt = ConsumedRowOrder(
                attempt_id=row_order_attempt_id, seed=self.config.seed, shuffle=True,
                row_identities=row_order_identities, source_binding=row_order_source_binding,
            )
        train_dataset = self._prepare_data(train_data, is_train=True)
        self._row_source_indices = ()
        if self._row_order_receipt is not None:
            if not isinstance(train_dataset, ExtractorDataset):
                raise ValueError("row-order receipt requires an ExtractorDataset")
            self._row_source_indices = tuple(train_dataset.source_indices)
            if (
                not self._row_source_indices
                or max(self._row_source_indices) >= self._row_order_receipt.row_count
            ):
                raise ValueError("row-order identities do not cover the training rows")
        eval_dataset = self._prepare_data(eval_data, is_train=False) if eval_data else None

        # Fix Bug #7: Validate training setup
        self._validate_training_setup(train_dataset, eval_dataset)
        if self.is_main_process:
            logger.info(format_treatment_gate(self.model, self.config, train_dataset))

        train_loader = self._create_dataloader(train_dataset, self.config.batch_size, shuffle=True, is_training=True)

        # Fix Bug #1: Check if dataloader is empty
        if len(train_loader) == 0:
            raise ValueError(
                f"Training dataloader is empty. Dataset size: {len(train_dataset)}, "
                f"Batch size: {self.config.batch_size}. Please reduce batch_size or add more data."
            )
        if self.config.dry_run_recall_steps > 0:
            metrics = self._run_recall_dry_run(train_loader)
            exit_code = self.recall_gate_exit_code(
                metrics,
                overall_gate=self.config.gate_recall,
                long_gate=self.config.gate_long_recall,
            )
            metrics["recall_gate_exit_code"] = exit_code
            if exit_code:
                raise RuntimeError(
                    "oracle-recall gate failed "
                    f"(overall>={self.config.gate_recall}, "
                    f"9_plus>={self.config.gate_long_recall})"
                )
            return metrics

        # Calculate steps
        num_update_steps_per_epoch = math.ceil(
            len(train_loader) / self.config.gradient_accumulation_steps
        )
        
        # Fix Bug #1: Handle case where num_update_steps_per_epoch is 0
        if num_update_steps_per_epoch == 0:
            # If gradient accumulation is larger than dataloader, we have at least the batches we can process
            num_update_steps_per_epoch = 1
            logger.warning(
                f"gradient_accumulation_steps ({self.config.gradient_accumulation_steps}) is larger than "
                f"batches per epoch ({len(train_loader)}). Setting to 1 update step per epoch."
            )
        
        if self.config.max_steps > 0:
            max_steps = self.config.max_steps
            num_epochs = math.ceil(max_steps / num_update_steps_per_epoch)
        else:
            max_steps = num_update_steps_per_epoch * self.config.num_epochs
            num_epochs = self.config.num_epochs
        self._planned_max_steps = max_steps

        warmup_steps = self.config.warmup_steps or int(max_steps * self.config.warmup_ratio)

        # Mid-run resume: load model weights BEFORE building the optimizer (its
        # param groups reference the loaded model). Optimizer/scheduler/counter
        # state is restored just after they are created, below.
        resume_state = None
        resume_dir = self._find_resume_checkpoint()
        if resume_dir is not None:
            logger.info("Resuming (checkpoint_restart=%r) from %s",
                        self.config.checkpoint_restart, resume_dir)
            self.load_checkpoint(str(resume_dir))
            resume_state = torch.load(
                resume_dir / "training_state.pt", map_location="cpu", weights_only=False,
            )

        # Create optimizer and scheduler
        self.optimizer = self._create_optimizer()
        self.scheduler = get_scheduler(self.optimizer, self.config.scheduler_type, max_steps, warmup_steps, self.config.num_cycles)
        # PRINT THE SCHEDULE THE RUN WILL ACTUALLY FOLLOW. `cosine_restarts` with
        # num_cycles < 1.0 silently becomes a non-restarting partial cosine that never
        # anneals; that went unnoticed across 158 configs because nothing ever showed the
        # curve. Sampling the real lambda cannot drift from it the way a comment can.
        if self.is_main_process:
            fn = self.scheduler.lr_lambdas[0]
            pts = {f"{int(f*100)}%": round(fn(int(f * max_steps)), 3)
                   for f in (0.0, 0.25, 0.5, 0.75, 1.0)}
            logger.info("[lr] %s warmup=%d/%d cycles=%s -> multiplier %s",
                        self.config.scheduler_type, warmup_steps, max_steps,
                        self.config.num_cycles, pts)
            tail = fn(max_steps - 1)
            if self.config.scheduler_type.startswith("cosine") and tail > 0.05:
                logger.warning(
                    "[lr] this schedule ends at %.3f of base LR, NOT ~0 -- the final epoch "
                    "takes full-size steps. For cosine_restarts that means num_cycles < 1.0, "
                    "which also performs no restarts.", tail)

        start_epoch = 0
        if resume_state is not None:
            start_epoch = self._restore_training_state(resume_state, max_steps=max_steps)
            if (
                self.is_main_process
                and self.config.save_best
                and resume_dir is not None
                and not (self.output_dir / "best").exists()
            ):
                best_seed_dir = self.output_dir / "best"
                shutil.copytree(
                    resume_dir,
                    best_seed_dir,
                    ignore=shutil.ignore_patterns("training_state.pt"),
                )
                logger.info(
                    "Seeded missing best/ from %s (best_metric=%.4f) so best/ remains populated if unimproved",
                    resume_dir, self.best_metric,
                )
            logger.info("Resumed at epoch %d, global step %d (best_metric=%.4f)",
                        start_epoch, self.global_step, self.best_metric)

        # Mixed precision
        use_amp = self.config.fp16 or self.config.bf16
        amp_dtype = torch.bfloat16 if self.config.bf16 else torch.float16
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=self.config.fp16
        )

        # Logging
        logger.info("***** Running Training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num epochs = {num_epochs}")
        logger.info(f"  Batch size = {self.config.batch_size}")
        logger.info(f"  Gradient accumulation steps = {self.config.gradient_accumulation_steps}")
        logger.info(f"  Effective batch size = {self.config.effective_batch_size}")
        logger.info(f"  Total optimization steps = {max_steps}")
        logger.info(f"  Warmup steps = {warmup_steps}")
        
        # Log trainable parameters. Uses the same manual-count expression in
        # both branches; the LoRA branch just labels the output differently.
        # (Previously called ``count_lora_parameters`` from ``gliner2.training.lora``, 
        # which was dropped from the import list during the PEFT migration but
        # left behind here, producing a NameError at the start of every LoRA run.)
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        percentage = (trainable_params / total_params * 100) if total_params > 0 else 0.0
        if self.config.use_lora:
            logger.info(f"  LoRA enabled: {trainable_params:,} trainable / {total_params:,} total ({percentage:.2f}%)")
        else:
            logger.info(f"  Trainable parameters: {trainable_params:,} / {total_params:,} ({percentage:.2f}%)")

        # Training state (a resume already restored global_step/epoch/counters).
        self.model.train()
        self.processor.change_mode(is_training=True)
        if resume_state is None:
            self.global_step = 0
            self.epoch = 0
        tr_loss = torch.zeros((), device=self.device)

        start_time = time.time()
        samples_seen = 0
        argument_coref_added = 0
        argument_coref_skipped = 0

        self.progress_bar = tqdm(total=max_steps, initial=self.global_step,
                                 desc="Training", disable=not self.is_main_process)

        should_stop = False
        for epoch in range(start_epoch, num_epochs):
            self.epoch = epoch

            set_epoch = getattr(train_loader.sampler, "set_epoch", None)
            if set_epoch is not None:
                set_epoch(epoch)
            # Negatives resample per epoch, and every rank and dataloader worker must pick
            # the SAME menu -- hence an explicit epoch rather than RNG state, which workers
            # do not share. Same contract as DistributedSampler.set_epoch above.
            negatives = getattr(getattr(train_loader, "dataset", None), "negatives", None)
            if negatives is not None:
                # Logged at the END of the epoch below, not here: __getitem__ has not run
                # yet at this point, so the stats are empty and the line always read
                # "0 labels into 0/0 records" -- a gate that cannot fail.
                negatives.set_epoch(epoch)

            epoch_loss = torch.zeros((), device=self.device)
            epoch_steps = 0
            # Successful, not-yet-applied micro-batches in the current window.
            # Only a successful backward advances it, so skipped/OOM batches can
            # never drop or misalign an optimizer step.
            micro = 0
            accum = self.config.gradient_accumulation_steps

            for step, batch in enumerate(train_loader):
                samples_seen += len(batch)
                for schema in getattr(batch, "original_schemas", ()) or ():
                    if isinstance(schema, dict):
                        argument_coref_added += int(schema.get("_argument_coref_added") or 0)
                        argument_coref_skipped += int(schema.get("_argument_coref_skipped") or 0)
                is_last_micro = (
                    (micro + 1) % accum == 0 or step + 1 == len(train_loader)
                )
                if self.global_step in self.config.debug_global_steps:
                    self._record_debug_batch(
                        batch,
                        data_loader_step=step,
                        micro_batch_in_window=micro,
                        is_last_micro=is_last_micro,
                    )

                try:
                    profile_step = self.global_step < self.config.profile_first_n_steps
                    if profile_step:
                        activities = [torch.profiler.ProfilerActivity.CPU]
                        if torch.cuda.is_available():
                            activities.append(torch.profiler.ProfilerActivity.CUDA)
                            torch.cuda.reset_peak_memory_stats()
                        with count_cuda_syncs() as syncs, torch.profiler.profile(
                            activities=activities
                        ) as prof:
                            micro_loss = self._backward_one(
                                batch,
                                step,
                                use_amp,
                                amp_dtype,
                                is_last_micro=is_last_micro,
                            )
                        logger.info(
                            "step profile: syncs=%d peak_memory=%d\n%s",
                            syncs["n"],
                            (
                                torch.cuda.max_memory_allocated()
                                if torch.cuda.is_available() else 0
                            ),
                            prof.key_averages().table(
                                sort_by=(
                                    "self_cuda_time_total"
                                    if torch.cuda.is_available()
                                    else "self_cpu_time_total"
                                ),
                                row_limit=20,
                            ),
                        )
                    else:
                        micro_loss = self._backward_one(
                            batch,
                            step,
                            use_amp,
                            amp_dtype,
                            is_last_micro=is_last_micro,
                        )
                except torch.cuda.OutOfMemoryError as exc:
                    self._record_failed_batch(
                        batch, data_loader_step=step, error=exc
                    )
                    # Discard the whole in-flight window: its partial gradients
                    # are unusable, so zero them and restart accumulation. Log
                    # the discarded count so the loss is visible, not silent.
                    logger.warning(
                        "OOM at step %d; discarding %d accumulated micro-batch(es) "
                        "in the in-flight window. Consider reducing batch_size or "
                        "max sequence length.", step, micro
                    )
                    torch.cuda.empty_cache()
                    gc.collect()
                    self.optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    continue
                except Exception as exc:
                    self._record_failed_batch(
                        batch, data_loader_step=step, error=exc
                    )
                    if is_fatal_device_error(exc):
                        raise
                    if not self.config.skip_step_errors or self.is_distributed:
                        raise
                    # A failed forward/backward may have left partial gradients
                    # in the accumulation window. Drop the whole window before
                    # accepting another batch and retain the traceback in logs.
                    logger.exception(
                        "Error in micro-batch %d; discarding %d accumulated "
                        "micro-batch(es) and continuing because "
                        "skip_step_errors=True.",
                        step,
                        micro,
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    micro = 0
                    continue

                tr_loss += micro_loss
                if self._row_order_receipt is not None:
                    ordinals = getattr(batch, "_source_ordinals", None)
                    if not isinstance(ordinals, tuple) or len(ordinals) != len(batch):
                        raise ValueError("training batch has no exact consumed row ordinals")
                    self._row_order_receipt.observe(
                        epoch=epoch,
                        positions=tuple(self._row_source_indices[index] for index in ordinals),
                    )
                epoch_loss += micro_loss
                epoch_steps += 1
                micro += 1

                if micro % accum != 0:
                    continue

                applied = self._optimizer_step()
                micro = 0
                if not applied:
                    # AMP skipped the update on non-finite gradients; the window
                    # was cleared and no optimizer step counts.
                    continue

                outputs = self._last_train_outputs
                self.global_step += 1

                if self.global_step % self.config.logging_steps == 0:
                    self._flush_delayed_counters()
                    elapsed = time.time() - start_time
                    # Fix Bug #2: Safe division for metrics
                    avg_loss = float(
                        (tr_loss / max(self.config.logging_steps, 1)).item()
                    )
                    # Fix Bug #5: Safe division for epoch progress
                    epoch_progress = self._safe_divide(step, len(train_loader), default=0.0)
                    metrics = TrainingMetrics(
                        loss=avg_loss,
                        classification_loss=outputs.get("classification_loss", torch.tensor(0)).item(),
                        structure_loss=outputs.get("structure_loss", torch.tensor(0)).item(),
                        count_loss=outputs.get("count_loss", torch.tensor(0)).item(),
                        learning_rate=self.scheduler.get_last_lr()[0],
                        epoch=epoch + epoch_progress,
                        step=self.global_step,
                        samples_seen=samples_seen,
                        throughput=self._safe_divide(samples_seen, elapsed, default=0.0),
                    )
                    logged_metrics = metrics.to_dict()
                    # TREATMENT GATES, lifted out of the model's loss dict. TrainingMetrics
                    # is a FIXED dataclass -- loss, classification_loss, structure_loss,
                    # count_loss and the scalars -- so anything else the model returns is
                    # dropped here silently. That is why `absent_negatives_used` reached the
                    # losses on 2026-09-19 and never reached a log, leaving a 16-hour A/B
                    # unable to show from its own output that the treatment applied.
                    # Any key ending `_used` is a gate and rides along.
                    # ITERATE `outputs.losses`, NOT `outputs`. The output object exposes
                    # .get(), a STRING-ONLY __getitem__ and __contains__, but no __iter__ --
                    # so `for k in outputs` falls back to integer indexing and dies with
                    # KeyError: 0 on the first logging step. That is exactly what happened at
                    # step 20 on 2026-09-19 and killed both restarted arms; `hasattr(outputs,
                    # "get")` passed and told me nothing.
                    _losses = getattr(outputs, "losses", None)
                    if isinstance(_losses, dict):
                        for _k, _v in _losses.items():
                            if str(_k).endswith("_used"):
                                try:
                                    logged_metrics[str(_k)] = float(_v)
                                except (TypeError, ValueError):
                                    pass
                    proposal_counts = getattr(outputs, "metrics", None)
                    if proposal_counts:
                        logged_metrics.update(
                            self._proposal_metric_ratios(proposal_counts, "train")
                        )
                    self._log_metrics(logged_metrics, prefix="train")
                    # EVERY per-head loss, which TrainingMetrics drops: whether record_field_loss (event arguments)
                    # was falling could not be read from any log of any run (eb22c, 2026-10-20). Last micro-batch,
                    # like classification_loss above, so read it as a trend, not a value.
                    if self.is_main_process and isinstance(_losses, dict):
                        logger.info(
                            "argument coref gold: %d mentions added, %d arguments skipped as ambiguous (cumulative)",
                            argument_coref_added, argument_coref_skipped,
                        )
                        heads = {k: float(v) for k, v in _losses.items()
                                 if not str(k).endswith("_used") and torch.is_tensor(v) and v.numel() == 1}
                        # The pre-clip total gradient norm: an exploding (large/inf) or vanishing (~0) gradient is
                        # read here beside the loss that moved. Computed every step, logged nowhere until now.
                        if self._last_grad_norm is not None:
                            heads["grad_norm"] = float(self._last_grad_norm)
                        logger.info("[losses] step %d: %s", self.global_step,
                                    " ".join(f"{k}={v:.4f}" for k, v in sorted(heads.items())))
                        groups = getattr(self, "_last_group_grad_norms", None) or {}
                        if groups:
                            top = sorted(groups.items(), key=lambda kv: -kv[1])[:8]
                            logger.info("[grads] step %d: %s", self.global_step,
                                        " ".join(f"{k}={v:.3g}" for k, v in top))
                        if "boundary_head.event_pair_scorer" in groups:
                            # separate_event_scorer is LIVE: only event queries reach the copies, so non-zero norms
                            # here prove the routing happened in this run.
                            logger.info("[separate-event] step %d: %s", self.global_step, " ".join(
                                f"{k.split('.')[1]}={groups.get(k, 0.0):.3g}" for k in (
                                    "boundary_head.event_pair_scorer", "boundary_head.event_proposer",
                                    "boundary_head.pair_scorer", "boundary_head.boundary_proposer")))
                    tr_loss.zero_()

                if self.config.eval_strategy == "steps" and self.global_step % self.config.eval_steps == 0:
                    if eval_dataset:
                        prev_best = self.best_metric
                        eval_metrics = self._evaluate(eval_dataset)
                        self.model.train()
                        self.processor.change_mode(is_training=True)
                        if self.config.early_stopping and self._check_early_stopping(eval_metrics, prev_best):
                            logger.info(f"Early stopping triggered at step {self.global_step}")
                            should_stop = True
                            break
                    self._save_checkpoint(f"checkpoint-{self.global_step}")

                self.progress_bar.update(1)

                if self.global_step >= max_steps:
                    break
            
            if should_stop:
                break

            # Fix Bug #6: Flush a trailing partial window so its gradients are
            # applied (or discarded) rather than leaking into the next epoch.
            if micro > 0:
                self._renormalize_partial_accumulation(micro)
                if self._optimizer_step():
                    self.global_step += 1
                    self.progress_bar.update(1)
                    logger.info(
                        "Applied incomplete gradient accumulation at end of epoch %d", epoch + 1
                    )
                micro = 0
            # Epoch end is also an explicit logging/synchronization boundary.
            self._flush_delayed_counters()

            # Fix Bug #3: Safe division for epoch loss
            avg_epoch_loss = (
                float((epoch_loss / epoch_steps).item()) if epoch_steps else 0.0
            )
            logger.info(f"Epoch {epoch + 1}/{num_epochs} - Loss: {avg_epoch_loss:.4f}")
            if self.is_main_process:
                from gliner2.models.boundary.model import dropped_aux_loss_counts
                from gliner2.models.boundary.records import anchor_gate_stats
                from gliner2.processing.boundary_preprocessing import (
                    unaligned_event_span_counts,
                )

                _unaligned = dict(unaligned_event_span_counts())
                _dropped = dropped_aux_loss_counts()
                _gate = anchor_gate_stats()
                logger.info(
                    "supervision after epoch %d: anchor_gate trained_share=%.4f "
                    "not_proposed_share=%.4f (n=%d) unaligned_event_spans=%s "
                    "dropped_aux_losses=%s",
                    epoch + 1,
                    _gate.get("trained_share", 0.0),
                    _gate.get("anchor_not_proposed_share", 0.0),
                    _gate.get("seen", 0),
                    _unaligned, _dropped,
                )
            _neg = getattr(getattr(train_loader, "dataset", None), "negatives", None)
            if _neg is not None and self.is_main_process:
                logger.info("%s", _neg.composition_line())
                logger.info("%s", _neg.epoch_line())

            if self.config.eval_strategy == "epoch":
                if eval_dataset:
                    prev_best = self.best_metric
                    eval_metrics = self._evaluate(eval_dataset)
                    self.model.train()
                    self.processor.change_mode(is_training=True)
                    if self.config.early_stopping and self._check_early_stopping(eval_metrics, prev_best):
                        logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                        break
                self._save_checkpoint(f"checkpoint-epoch-{epoch + 1}")
            elif self.config.save_epoch_checkpoint:
                self._save_checkpoint(f"checkpoint-epoch-{epoch + 1}")

            if self.global_step >= max_steps:
                break

        self.progress_bar.close()
        self.progress_bar = None

        if self.is_main_process:
            self._save_checkpoint("final")
            if self.config.report_to_wandb:
                import wandb
                wandb.summary["best_metric"] = self.best_metric
                wandb.summary["total_steps"] = self.global_step
                wandb.finish()

        total_time = time.time() - start_time

        self._cleanup_distributed()

        result = {
            "total_steps": self.global_step,
            "total_epochs": self.epoch + 1,
            "total_time_seconds": total_time,
            "samples_per_second": samples_seen / total_time,
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "best_step": self.best_step,
            "train_metrics_history": self.train_metrics_history,
            "eval_metrics_history": self.eval_metrics_history,
        }
        if self._row_order_receipt is not None:
            result["consumed_row_order"] = self._row_order_receipt.receipt()
        return result

    def _check_ddp_weight_sync(self) -> None:
        self._check_ddp_sync("weights")

    def _check_ddp_sync(self, kind: str = "weights") -> None:
        """Every rank must hold IDENTICAL weights. Gathers a per-module-group checksum from all ranks and logs any
        group that differs -- a gate that can fail, emitted at every eval.

        2026-10-20: on 2 GPUs the two ranks' in-run evals of the SAME 1,500 records "differ wildly". DDP with
        static_graph=True does not all-reduce a parameter it recorded as unused, so heads that only some batches
        touch (relation biaffine, coref link) can drift per rank silently."""
        if not self.is_distributed:
            return
        model = self.model.module if hasattr(self.model, "module") else self.model
        groups: Dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            group = ".".join(name.split(".")[:2])
            if kind == "grads":
                if param.grad is None:
                    continue
                v = param.grad.detach().float()
            else:
                v = param.detach().float()
            s = torch.stack([v.sum(), (v * v).sum()])
            groups[group] = groups[group] + s if group in groups else s
        names = sorted(groups)
        local = torch.stack([groups[n] for n in names])
        gathered = [torch.zeros_like(local) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, local)
        if not self.is_main_process:
            return
        diff = torch.stack(gathered).sub(gathered[0]).abs().amax(dim=(0, 2))
        scale = gathered[0].abs().amax(dim=1).clamp_min(1e-12)
        bad = [(n, float(d / sc)) for n, d, sc in zip(names, diff, scale) if float(d / sc) > 1e-6]
        if bad:
            logger.warning("[ddp-sync] step %d %s: %d of %d module groups DIFFER across ranks: %s", self.global_step, kind,
                           len(bad), len(names), " ".join(f"{n}={r:.2e}" for n, r in sorted(bad, key=lambda x: -x[1])))
        else:
            logger.info("[ddp-sync] step %d %s: all %d module groups identical across %d ranks", self.global_step, kind,
                        len(names), dist.get_world_size())

    def _evaluate(self, eval_dataset: ExtractorDataset) -> Dict[str, float]:
        self._check_ddp_weight_sync()
        logger.info("Running evaluation...")
        self.model.eval()
        self.processor.change_mode(is_training=False)

        eval_loader = self._create_dataloader(eval_dataset, self.config.eval_batch_size, shuffle=False, is_training=False)

        # Fix Bug #4: Check if eval dataloader is empty
        if len(eval_loader) == 0:
            logger.warning(
                f"Evaluation dataloader is empty. Dataset size: {len(eval_dataset)}, "
                f"Batch size: {self.config.eval_batch_size}. Skipping evaluation."
            )
            return {
                "eval_loss": 0.0,
                "eval_classification_loss": 0.0,
                "eval_structure_loss": 0.0,
                "eval_count_loss": 0.0,
                "step": self.global_step,
                "epoch": self.epoch,
            }

        total_loss = 0.0
        total_cls_loss = 0.0
        total_struct_loss = 0.0
        total_count_loss = 0.0
        num_batches = 0
        proposal_counts: Dict[str, torch.Tensor] = {}

        use_amp = self.config.fp16 or self.config.bf16
        amp_dtype = torch.bfloat16 if self.config.bf16 else torch.float16
        model = self.model.module if hasattr(self.model, "module") else self.model
        boundary_head = getattr(model, "boundary_head", None)
        previous_collect = getattr(boundary_head, "collect_diagnostics", False)
        if boundary_head is not None and self.config.log_proposal_metrics:
            boundary_head.collect_diagnostics = True

        with torch.no_grad():
            for batch in tqdm(eval_loader, desc="Evaluating", disable=not self.is_main_process):
                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=use_amp,
                    dtype=amp_dtype,
                ):
                    outputs = self.model(batch)
                output_metrics = getattr(outputs, "metrics", None)
                if output_metrics:
                    for key, value in output_metrics.items():
                        detached = value.detach()
                        proposal_counts[key] = (
                            proposal_counts[key] + detached
                            if key in proposal_counts else detached
                        )

                # Fix C (Finding 1): a batch with no supervision yields no loss.
                # Skip-and-warn rather than dereferencing None (which would crash
                # eval on, e.g., an unlabeled batch).
                batch_loss = outputs.get("total_loss")
                if batch_loss is None:
                    logger.warning(
                        "Skipping eval batch with no loss (no supervision present)"
                    )
                    continue

                # Fix Bug #10: Move tensors to CPU to prevent memory leak
                total_loss += batch_loss.detach().cpu().item()
                total_cls_loss += outputs.get("classification_loss", torch.tensor(0)).detach().cpu().item()
                total_struct_loss += outputs.get("structure_loss", torch.tensor(0)).detach().cpu().item()
                total_count_loss += outputs.get("count_loss", torch.tensor(0)).detach().cpu().item()
                num_batches += 1
        if boundary_head is not None:
            boundary_head.collect_diagnostics = previous_collect

        # Fix Bug #4: Safe division for evaluation metrics
        metrics = {
            "eval_loss": self._safe_divide(total_loss, num_batches, default=0.0),
            "eval_classification_loss": self._safe_divide(total_cls_loss, num_batches, default=0.0),
            "eval_structure_loss": self._safe_divide(total_struct_loss, num_batches, default=0.0),
            "eval_count_loss": self._safe_divide(total_count_loss, num_batches, default=0.0),
            "step": self.global_step,
            "epoch": self.epoch,
        }
        metrics.update(self._proposal_metric_ratios(proposal_counts, "eval"))

        if self.compute_metrics:
            # `model` is the DDP-UNWRAPPED module bound above. compute_metrics calls
            # batch_extract, which lives on the GLiNER2 model and not on the
            # DistributedDataParallel wrapper, so passing self.model raises
            # AttributeError at the first epoch-end eval -- after a full epoch of
            # training, under torchrun only.
            metric_data = getattr(eval_dataset, "metric_documents", eval_dataset)
            metrics.update(self.compute_metrics(model, metric_data))

        self._log_metrics(metrics, prefix="eval")
        self.eval_metrics_history.append(metrics)

        metric_value = self._selection_metric(metrics)
        is_best = (
            (self.config.greater_is_better and metric_value > self.best_metric) or
            (not self.config.greater_is_better and metric_value < self.best_metric)
        )

        if is_best:
            self.best_metric = metric_value
            self.best_epoch, self.best_step = self.epoch + 1, self.global_step
            model_cfg = getattr(getattr(self.model, "module", self.model), "config", None)
            if model_cfg is not None:
                model_cfg.selected_checkpoint = {"epoch": self.best_epoch, "step": self.best_step,
                                                 "metric": self.config.metric_for_best,
                                                 "value": float(metric_value)}
            if self.config.save_best:
                self._save_checkpoint("best")
            logger.info(f"New best {self.config.metric_for_best}: {self.best_metric:.4f}")
        self._write_eval_metrics(metrics, is_best)

        return metrics

    def _selection_metric(self, metrics: Dict[str, float]) -> float:
        """Value of ``metric_for_best``, or raise if the eval never produced it.

        Falling back to ``eval_loss`` here would silently swap both the quantity
        and its direction: a run configured to maximize an F1 would maximize
        loss instead, selecting the worst checkpoint.
        """
        key = self.config.metric_for_best
        if key not in metrics:
            raise ValueError(
                f"metric_for_best={key!r} is absent from the eval metrics; "
                f"available keys: {sorted(metrics)}"
            )
        return metrics[key]

    def _check_early_stopping(self, metrics: Dict[str, float], prev_best: Optional[float] = None) -> bool:
        metric_value = self._selection_metric(metrics)
        compare_against = prev_best if prev_best is not None else self.best_metric
        if self.config.greater_is_better:
            improved = metric_value > compare_against + self.config.early_stopping_threshold
        else:
            improved = metric_value < compare_against - self.config.early_stopping_threshold

        if improved:
            self.patience_counter = 0
        else:
            self.patience_counter += 1

        return self.patience_counter >= self.config.early_stopping_patience

    def _log_metrics(self, metrics: Union[Dict, TrainingMetrics], prefix: str = ""):
        """Log metrics with safe handling of edge cases."""
        if isinstance(metrics, TrainingMetrics):
            metrics = metrics.to_dict()
        
        # Handle empty metrics gracefully
        if not metrics:
            logger.warning("Attempted to log empty metrics")
            return

        # Update progress bar with key metrics
        if self.is_main_process and self.progress_bar is not None:
            postfix = {}
            for key, value in metrics.items():
                # A TREATMENT GATE BELONGS ON THE PROGRESS BAR, not only in the loss dict.
                # On 2026-09-19 `absent_negatives_used` was returned in the losses and
                # nothing printed it, so a 16-hour A/B could not show from its own published
                # log that the treatment had applied -- the exact failure the gate exists to
                # prevent. It had to be inferred from a loss delta between arms instead.
                # Any metric whose name ends `_used` is a gate: surface it.
                if key.endswith("_used") and isinstance(value, (int, float)):
                    postfix[key] = f"{value:.0f}"
                    continue
                if key in ["loss", "learning_rate", "throughput"]:
                    if isinstance(value, float):
                        if math.isnan(value):
                            postfix[key] = "NaN"
                        elif math.isinf(value):
                            postfix[key] = "Inf"
                        elif key == "learning_rate":
                            postfix["lr"] = f"{value:.2e}"
                        elif key == "throughput":
                            postfix["samples/s"] = f"{value:.1f}"
                        else:
                            postfix[key] = f"{value:.4f}"
            
            # Add epoch info if available
            if "epoch" in metrics:
                postfix["epoch"] = f"{metrics['epoch']:.1f}"
            # The memory the run NEEDS: nvidia-smi counts the caching allocator's reserve, which grows to fill the
            # card -- eb22c's batch-4 variant read 98% there, above its batch-8 sibling, without running out (2026-10-20).
            if torch.cuda.is_available():
                postfix["peak_alloc_gb"] = f"{torch.cuda.max_memory_allocated() / 2**30:.1f}"

            if postfix:
                self.progress_bar.set_postfix(postfix)

        # W&B logging
        if self.config.report_to_wandb and self.is_main_process:
            try:
                import wandb
                # Filter out NaN and Inf values for wandb
                wandb_metrics = {
                    k: v
                    for k, v in metrics.items()
                    if isinstance(v, (int, float)) and not (math.isnan(v) or math.isinf(v))
                }
                if wandb_metrics:
                    wandb.log(wandb_metrics, step=self.global_step)
            except Exception as e:
                logger.warning(f"Failed to log to wandb: {e}")

        if prefix == "train":
            self.train_metrics_history.append(metrics)

    def _save_checkpoint(self, name: str):
        if not self.is_main_process:
            return

        checkpoint_dir = self.output_dir / name
        checkpoint_dir.mkdir(exist_ok=True)

        save_start = time.time()

        if self.config.use_lora and self.config.save_adapter_only:
            # Adapter files plus the extractor config.json. PEFT's own
            # save_pretrained does not write that config, and the sweep
            # then asked the Hub to load the missing path as a repo id.
            # Do not also call save_lora_adapter: it overwrites
            # adapter_config.json and strips peft_type.
            from gliner2.training.lora import save_adapter_checkpoint

            save_adapter_checkpoint(self.model, checkpoint_dir)
            checkpoint_type = "adapter"
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        else:
            # Full model save: merge LoRA weights if present. Import both
            # helpers together: ``merge_lora_weights`` was previously
            # referenced without an import, raising NameError on the first
            # full-checkpoint save under LoRA. The import stays inside the
            # LoRA branch because it needs peft, which non-LoRA training
            # does not.
            lora_was_merged = False
            if self.config.use_lora and self.lora_layers:
                from gliner2.training.lora import merge_lora_weights, unmerge_lora_weights

                first_lora_layer = next(iter(self.lora_layers.values()))
                if not first_lora_layer.merged:
                    num_merged = merge_lora_weights(self.model)
                    lora_was_merged = True

            # Save the model (with merged weights if LoRA was used)
            model = self.model.module if self.is_distributed else self.model
            model.save_pretrained(str(checkpoint_dir))
            
            # Unmerge weights after saving to continue training with LoRA
            if lora_was_merged:
                unmerge_lora_weights(self.model)
            
            # Save LoRA configuration if used
            if self.config.use_lora:
                lora_config_dict = {
                    "use_lora": True,
                    "lora_r": self.config.lora_r,
                    "lora_alpha": self.config.lora_alpha,
                    "lora_dropout": self.config.lora_dropout,
                    "lora_target_modules": self.config.lora_target_modules,
                    "merged": True,
                }
                import json
                with open(checkpoint_dir / "lora_config.json", "w") as f:
                    json.dump(lora_config_dict, f, indent=2, ensure_ascii=False)
            
            checkpoint_type = "full"
            trainable_params = sum(p.numel() for p in self.model.parameters())
        
        save_time = time.time() - save_start
        checkpoint_size_mb = sum(f.stat().st_size for f in checkpoint_dir.rglob('*') if f.is_file()) / (1024 * 1024)
        
        # World-class logging
        logger.info(
            f"💾 Saved {checkpoint_type} checkpoint '{name}' | "
            f"step {self.global_step} | epoch {self.epoch + 1:.1f} | "
            f"{trainable_params:,} params | {checkpoint_size_mb:.1f}MB | {save_time:.1f}s"
        )

        # Numbered checkpoints carry resume state (optimizer/scheduler/counters);
        # best/final stay model-only and publishable.
        if name.startswith("checkpoint-"):
            self._save_training_state(checkpoint_dir)

        # Save model artifacts to W&B for best and final checkpoints
        if self.config.report_to_wandb and name in ["best", "final"]:
            try:
                import wandb
                artifact = wandb.Artifact(
                    name=f"model-{self.config.experiment_name}-{name}",
                    type="model",
                    metadata={
                        "step": self.global_step,
                        "epoch": self.epoch,
                        "checkpoint_type": checkpoint_type,
                        "params": trainable_params,
                        "size_mb": checkpoint_size_mb,
                    }
                )
                artifact.add_dir(str(checkpoint_dir))
                wandb.log_artifact(artifact)
            except Exception as e:
                logger.warning(f"W&B artifact upload failed: {e}")

        self._cleanup_checkpoints()

    def _cleanup_checkpoints(self):
        if self.config.save_total_limit <= 0:
            return

        checkpoints = sorted(
            [d for d in self.output_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")],
            key=lambda x: x.stat().st_mtime,
        )
        protected = {"best", "final"}
        checkpoints = [c for c in checkpoints if c.name not in protected]

        while len(checkpoints) > self.config.save_total_limit:
            oldest = checkpoints.pop(0)
            shutil.rmtree(oldest)
            logger.info(f"Removed old checkpoint: {oldest.name}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load model weights from a checkpoint (adapter-only or full)."""
        checkpoint_dir = Path(checkpoint_path)
        is_adapter = (checkpoint_dir / "adapter_config.json").exists()

        if is_adapter:
            from gliner2.training.lora import PeftModel, _PeftLoraLayer

            logger.info("Loading LoRA adapter from %s", checkpoint_path)
            base = self.model.get_base_model() if isinstance(self.model, PeftModel) else self.model
            self.model = PeftModel.from_pretrained(base, str(checkpoint_dir))
            self.model.to(self.device)
            self.lora_layers = {n: m for n, m in self.model.named_modules() if isinstance(m, _PeftLoraLayer)}
            self.model._lora_layers = self.lora_layers
        else:
            # Unwrap a DDP wrapper so from_pretrained resolves the real model class.
            base_cls = (self.model.module if hasattr(self.model, "module") else self.model).__class__
            self.model = base_cls.from_pretrained(str(checkpoint_dir))
            # if not bf16 and not fp16, then we need to move the model to the device
            if not self.config.bf16 and not self.config.fp16:
                logger.info("Moving model to %s", self.device)
                self.model.float()
            self.model.to(self.device)
            if self.config.use_lora:
                logger.info("Applying LoRA to loaded model...")
                self.lora_layers = {}
                self._setup_lora()

        # from_pretrained returns a fresh model with gradient checkpointing off and
        # unwrapped; a mid-run resume must re-apply both or it silently loses the
        # activation-memory fix and the DDP wrap.
        self._setup_gradient_checkpointing()
        self._setup_distributed()
        logger.info("Loaded checkpoint: %s", checkpoint_path)


# Backward-compatible alias: the trainer is architecture-neutral now.
GLiNER2Trainer = ExtractorTrainer


# =============================================================================
# Convenience Functions
# =============================================================================

def train_gliner2(
        model_path: str,
        train_data: TrainDataInput,
        output_dir: str = "./output",
        eval_data: TrainDataInput = None,
        **config_kwargs,
) -> Dict[str, Any]:
    """
    Convenience function for training GLiNER2.

    Parameters
    ----------
    model_path : str
        Path to pretrained model.
    train_data : TrainDataInput
        Training data in any supported format:
        - JSONL path(s)
        - List of InputExample
        - TrainingDataset
        - List of dicts
    output_dir : str
        Output directory for checkpoints.
    eval_data : TrainDataInput, optional
        Evaluation data.
    **config_kwargs
        Additional TrainingConfig parameters.

    Returns
    -------
    Dict[str, Any]
        Training results.

    Examples
    --------
    >>> # Train with JSONL file
    >>> results = train_gliner2("model-path", "train.jsonl", num_epochs=10)

    >>> # Train with multiple JSONL files
    >>> results = train_gliner2("model-path", ["train1.jsonl", "train2.jsonl"])

    >>> # Train with InputExample list
    >>> examples = [InputExample(...), ...]
    >>> results = train_gliner2("model-path", examples)

    >>> # Train with TrainingDataset
    >>> dataset = TrainingDataset.load("train.jsonl")
    >>> results = train_gliner2("model-path", dataset)
    """
    # AutoExtractor dispatches on the checkpoint's own architecture; GLiNER2 would
    # force the span head onto a boundary checkpoint and die on config.max_width.
    from gliner2 import AutoExtractor

    model = AutoExtractor.from_pretrained(model_path)
    config = TrainingConfig(output_dir=output_dir, **config_kwargs)

    trainer = GLiNER2Trainer(model=model, config=config)
    return trainer.train(train_data=train_data, eval_data=eval_data)
