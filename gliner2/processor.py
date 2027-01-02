"""
GLiNER2 Schema Transformer with Optimized Batch Processing

This module handles all preprocessing for GLiNER2, with efficient batching
via DataLoader collate functions for parallel preprocessing.
"""

import copy
import importlib.util
import logging
import random
import warnings
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Mapping, NamedTuple, Tuple, List, Optional
import torch
from transformers import AutoTokenizer

from gliner2._native import FAST_CORE
from gliner2.classification.errors import SchemaError
from gliner2.processing import coref
from gliner2.processing.targets import SurfaceSpan, char_span_to_word_boundaries
from gliner2.processing.word_splitter import (  # noqa: F401 - public re-exports
    CharLevelSplitter,
    SegmentingSplitter,
    WhitespaceTokenSplitter,
    WordSplitterSpec,
    resolve_word_splitter,
)

logger = logging.getLogger(__name__)

_TOKENIZE_CACHE_SIZE = 50_000

# String trigger gold with no uniquely placed argument falls back to the first
# token match. Counted so a training run can see how often that happened.
_EVENT_TRIGGER_FIRST_MATCH = 0


def event_trigger_first_match_count() -> int:
    return _EVENT_TRIGGER_FIRST_MATCH


def _note_event_trigger_first_match() -> None:
    global _EVENT_TRIGGER_FIRST_MATCH
    _EVENT_TRIGGER_FIRST_MATCH += 1

_CARDINALITY_LOGGED = False


def _log_record_cardinality_once(record_specs, field_dtypes_list) -> None:
    """Say ONCE per process what cardinality the record fields actually compiled to.

    This exists because of a specific failure, not for tidiness. A fix that made
    `dtype: str` fields compile SCALAR was verified by tests, deployed, and measured on a
    GPU -- and the joint arm came back byte-identical, because the schema carrier was
    dropped one layer above and the fix never ran on that path. Nothing in the run's log
    said whether it had executed, so its execution had to be INFERRED from the numbers it
    was supposed to move. That is backwards: a run should carry its own evidence.

    One line, first batch only, no cost afterwards.
    """
    global _CARDINALITY_LOGGED
    if _CARDINALITY_LOGGED or not record_specs:
        return
    fields = [f for specs in record_specs for spec in specs.values() for f in spec.fields]
    if not fields:
        return
    _CARDINALITY_LOGGED = True
    scalar = sum(1 for f in fields if f.cardinality.is_scalar)
    with_dtypes = sum(1 for d in (field_dtypes_list or []) if d)
    print(f"[records] compiled {len(fields)} field spec(s): {scalar} scalar, "
          f"{len(fields) - scalar} list; {with_dtypes} of {len(field_dtypes_list or [])} "
          f"schema(s) declared field dtypes")


_SENTENCEPIECE_CONVERSION_MODULES = (
    ("sentencepiece", "sentencepiece"),
    ("protobuf", "google.protobuf"),
)


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _load_encoder_tokenizer(model_name: str):
    """Load an encoder tokenizer, naming the missing SentencePiece dependencies.

    Encoders that ship only ``spm.model`` (e.g. ``microsoft/deberta-v3-base``)
    need ``sentencepiece`` and ``protobuf`` to build a fast tokenizer, and
    Transformers reports their absence with misleading errors.
    """
    try:
        return AutoTokenizer.from_pretrained(model_name)
    except (AttributeError, ImportError, ValueError) as exc:
        missing = [
            package
            for package, module in _SENTENCEPIECE_CONVERSION_MODULES
            if not _module_available(module)
        ]
        if not missing:
            raise
        raise ImportError(
            f"Loading the tokenizer for {model_name!r} failed; missing "
            f"{', '.join(missing)}. Encoders that ship only a SentencePiece "
            "vocabulary need both sentencepiece and protobuf; install them with "
            "'pip install sentencepiece protobuf'."
        ) from exc


# =============================================================================
# Data Structures
# =============================================================================


class _GoldContext(NamedTuple):
    text: str
    text_tokens: List[str]
    start_idx_map: List[int]
    end_idx_map: List[int]
    len_prefix: int
    # character end of the last token max_len kept, None when nothing was cut
    char_limit: Optional[int]


def _parse_gold(value: Any) -> Any:
    if isinstance(value, Mapping):
        return SurfaceSpan.from_mapping(value)
    if isinstance(value, list):
        return [_parse_gold(v) for v in value]
    return value


@dataclass
class TransformedRecord:
    """Single transformed record ready for batching."""

    input_ids: List[int]
    mapped_indices: List[Tuple[str, int, int]]
    schema_tokens_list: List[List[str]]
    text_tokens: List[str]
    structure_labels: List[Any]
    task_types: List[str]
    start_token_idx: List[int]
    end_token_idx: List[int]
    text: str
    schema: Dict[str, Any]
    # Precomputed routing indices for fast embedding extraction
    text_word_first_positions: List[int] = field(default_factory=list)
    schema_special_positions: List[List[int]] = field(default_factory=list)
    num_schemas: int = field(init=False)

    def __post_init__(self):
        self.num_schemas = len(self.schema_tokens_list)


@dataclass
class PreprocessedBatch:
    """GPU-ready batch for training/inference."""

    input_ids: torch.Tensor  # (batch, max_seq_len)
    attention_mask: torch.Tensor  # (batch, max_seq_len)
    mapped_indices: List[List[Tuple]]  # Per-sample token mappings
    schema_counts: List[int]  # Number of schemas per sample
    original_lengths: List[int]  # Original sequence lengths
    structure_labels: List[List[Any]]  # Ground truth labels
    task_types: List[List[str]]  # Task types per schema
    text_tokens: List[List[str]]  # Original text tokens
    schema_tokens_list: List[List[List[str]]]  # Schema tokens per sample
    start_mappings: List[List[int]]  # Char position start mappings
    end_mappings: List[List[int]]  # Char position end mappings
    original_texts: List[str]  # For result formatting
    original_schemas: List[Dict]  # For result formatting
    # Precomputed routing indices for fast embedding extraction
    text_word_indices: torch.Tensor = None  # (batch, max_words) gather indices
    text_word_mask: torch.Tensor = None  # (batch, max_words)
    text_word_counts: List[int] = None  # actual word count per sample
    schema_special_indices: List[List[List[int]]] = None  # per-sample, per-schema positions
    query_marker_indices: torch.Tensor = None  # (batch, max extractive queries)
    query_marker_mask: torch.Tensor = None
    query_group_index: torch.Tensor = None
    cls_marker_indices: torch.Tensor = None  # (batch, max classification choices)
    cls_marker_mask: torch.Tensor = None
    cls_group_index: torch.Tensor = None
    # Architecture-neutral additions (PR 3). Default-empty so the span path is
    # unaffected; the boundary architecture populates these.
    query_layouts: tuple = ()  # per-sample QueryLayout
    targets: Any = None  # PaddedTargetBatch | None
    model_texts: tuple = ()  # tokenizer-facing (possibly mutated) text per sample
    record_specs: tuple = ()  # per-sample {task_index: RecordSpec}
    coref_mentions: tuple = ()  # per-sample [(first word, last word, cluster)] (processing/coref.py)
    typed_spans: tuple = ()  # per-sample typed-span join for the typed-role margin (training only)

    def to(self, device: torch.device, dtype: torch.dtype = None) -> "PreprocessedBatch":
        """Move tensors to device and optionally cast float tensors to dtype.

        Integer and boolean tensors are moved to the device but keep their
        original dtype regardless of the *dtype* argument.
        """

        def _cast(t):
            if t.device == device and (
                dtype is None or not (t.is_floating_point() or t.is_complex()) or t.dtype == dtype
            ):
                return t
            t = t.to(device)
            if dtype is not None and (t.is_floating_point() or t.is_complex()):
                t = t.to(dtype)
            return t

        # Fast path: if all tensors are already on target device and dtype,
        # avoid allocating a new PreprocessedBatch wrapper.
        target_dev = torch.device(device)
        if target_dev.type == "cuda" and target_dev.index is None and torch.cuda.is_available():
            target_dev = torch.device("cuda", torch.cuda.current_device())
        elif target_dev.type == "mps" and target_dev.index is None:
            target_dev = torch.device("mps", 0)
        device = target_dev
        if (
            self.input_ids.device == target_dev
            and self.targets is None
            and (
                dtype is None
                or not (self.input_ids.is_floating_point() or self.input_ids.is_complex())
            )
        ):
            all_ready = True
            for t in (
                self.attention_mask,
                self.text_word_indices,
                self.text_word_mask,
                self.query_marker_indices,
                self.query_marker_mask,
                self.query_group_index,
                self.cls_marker_indices,
                self.cls_marker_mask,
                self.cls_group_index,
            ):
                if t is not None and (
                    t.device != target_dev
                    or (dtype is not None and (t.is_floating_point() or t.is_complex()) and t.dtype != dtype)
                ):
                    all_ready = False
                    break
            if all_ready:
                return self

        return PreprocessedBatch(
            input_ids=_cast(self.input_ids),
            attention_mask=_cast(self.attention_mask),
            mapped_indices=self.mapped_indices,
            schema_counts=self.schema_counts,
            original_lengths=self.original_lengths,
            structure_labels=self.structure_labels,
            task_types=self.task_types,
            text_tokens=self.text_tokens,
            schema_tokens_list=self.schema_tokens_list,
            start_mappings=self.start_mappings,
            end_mappings=self.end_mappings,
            original_texts=self.original_texts,
            original_schemas=self.original_schemas,
            text_word_indices=(
                _cast(self.text_word_indices) if self.text_word_indices is not None else None
            ),
            text_word_mask=(
                _cast(self.text_word_mask) if self.text_word_mask is not None else None
            ),
            text_word_counts=self.text_word_counts,
            schema_special_indices=self.schema_special_indices,
            query_marker_indices=(
                _cast(self.query_marker_indices) if self.query_marker_indices is not None else None
            ),
            query_marker_mask=(
                _cast(self.query_marker_mask) if self.query_marker_mask is not None else None
            ),
            query_group_index=(
                _cast(self.query_group_index) if self.query_group_index is not None else None
            ),
            cls_marker_indices=(
                _cast(self.cls_marker_indices) if self.cls_marker_indices is not None else None
            ),
            cls_marker_mask=(
                _cast(self.cls_marker_mask) if self.cls_marker_mask is not None else None
            ),
            cls_group_index=(
                _cast(self.cls_group_index) if self.cls_group_index is not None else None
            ),
            query_layouts=self.query_layouts,
            targets=(self.targets.to(device) if self.targets is not None else None),
            model_texts=self.model_texts,
            record_specs=self.record_specs,
            coref_mentions=self.coref_mentions,
            typed_spans=self.typed_spans,
        )

    def pin_memory(self) -> "PreprocessedBatch":
        """Pin tensors to memory for faster GPU transfer."""
        return PreprocessedBatch(
            input_ids=self.input_ids.pin_memory(),
            attention_mask=self.attention_mask.pin_memory(),
            mapped_indices=self.mapped_indices,
            schema_counts=self.schema_counts,
            original_lengths=self.original_lengths,
            structure_labels=self.structure_labels,
            task_types=self.task_types,
            text_tokens=self.text_tokens,
            schema_tokens_list=self.schema_tokens_list,
            start_mappings=self.start_mappings,
            end_mappings=self.end_mappings,
            original_texts=self.original_texts,
            original_schemas=self.original_schemas,
            text_word_indices=(
                self.text_word_indices.pin_memory() if self.text_word_indices is not None else None
            ),
            text_word_mask=(
                self.text_word_mask.pin_memory() if self.text_word_mask is not None else None
            ),
            text_word_counts=self.text_word_counts,
            schema_special_indices=self.schema_special_indices,
            query_marker_indices=(
                self.query_marker_indices.pin_memory()
                if self.query_marker_indices is not None
                else None
            ),
            query_marker_mask=(
                self.query_marker_mask.pin_memory() if self.query_marker_mask is not None else None
            ),
            query_group_index=(
                self.query_group_index.pin_memory() if self.query_group_index is not None else None
            ),
            cls_marker_indices=(
                self.cls_marker_indices.pin_memory()
                if self.cls_marker_indices is not None
                else None
            ),
            cls_marker_mask=(
                self.cls_marker_mask.pin_memory() if self.cls_marker_mask is not None else None
            ),
            cls_group_index=(
                self.cls_group_index.pin_memory() if self.cls_group_index is not None else None
            ),
            query_layouts=self.query_layouts,
            targets=(self.targets.pin_memory() if self.targets is not None else None),
            model_texts=self.model_texts,
            record_specs=self.record_specs,
            coref_mentions=self.coref_mentions,
            typed_spans=self.typed_spans,
        )

    def __contains__(self, key: str) -> bool:
        """Check if key is a field name. Required for HuggingFace Trainer compatibility."""
        return hasattr(self, key)

    def __iter__(self):
        """Iterate over field names. Required for HuggingFace Trainer compatibility."""
        return iter(self.__dataclass_fields__.keys())

    def __getitem__(self, key):
        """Get field by name. Required for HuggingFace Trainer compatibility."""
        if isinstance(key, str):
            return getattr(self, key)
        raise KeyError(f"PreprocessedBatch does not support integer indexing: {key}")

    def __len__(self) -> int:
        return self.input_ids.shape[0]


# =============================================================================
# Tokenizer
# =============================================================================

# Word splitters live in ``gliner2.processing.word_splitter`` so long-document
# chunking can reuse them without importing the torch-backed processor.


# =============================================================================
# Sampling Configuration
# =============================================================================


@dataclass
class SamplingConfig:
    """Configuration for stochastic sampling during training."""

    # JSON Structures
    remove_json_structure_prob: float = 0.2
    shuffle_json_fields: bool = True
    remove_json_field_prob: float = 0.2
    # Entities
    remove_entities_prob: float = 0.0
    shuffle_entities: bool = True   # False leaks presence: absent entity labels sit after the gold
    remove_entity_prob: float = 0.0
    synthetic_entity_label_prob: float = 0.2
    # Relations
    remove_relations_prob: float = 0.2
    swap_head_tail_prob: float = 0.2
    # Events
    remove_events_prob: float = 0.2
    shuffle_event_roles: bool = True
    remove_event_descriptions_prob: float = 0.0
    # Classifications
    remove_classification_prob: float = 0.0
    shuffle_classification_labels: bool = True
    remove_classification_label_prob: float = 0.5
    synthetic_label_prob: float = 0.5
    include_true_label_prob: float = 0.5
    max_num_labels: int = 1000
    # Permute task groups together (structures, entities, relations, events,
    # classifications). Event types still mix within their block when off.
    # Eval and inference stay in build order.
    shuffle_task_order: bool = True


# =============================================================================
# Main Processor Class
# =============================================================================


class _TokenizeCache:
    """Unified LRU cache for subword tokens and their corresponding token IDs.

    Exposes ``__call__``, ``cache_info``, and ``cache_clear`` matching
    ``functools.lru_cache(tokenizer.tokenize)`` while allowing callers to fetch
    cached subword IDs directly via ``get_ids()`` without repeating
    ``convert_tokens_to_ids()``.
    """

    __slots__ = ("_pair_cache", "cache_info", "cache_clear")

    def __init__(
        self,
        tokenizer,
        maxsize: int = _TOKENIZE_CACHE_SIZE,
        tokenize_fn=None,
    ):
        tokenize = tokenize_fn or tokenizer.tokenize
        convert = tokenizer.convert_tokens_to_ids

        @lru_cache(maxsize=maxsize)
        def _tokenize_pair(token: str):
            sub_tokens = tokenize(token)
            if not sub_tokens:
                return (), ()
            sub_ids = convert(sub_tokens)
            return tuple(sub_tokens), tuple(sub_ids)

        self._pair_cache = _tokenize_pair
        self.cache_info = _tokenize_pair.cache_info
        self.cache_clear = _tokenize_pair.cache_clear

    def __call__(self, token: str) -> List[str]:
        return list(self._pair_cache(token)[0])

    def get_ids(self, token: str) -> Tuple[int, ...]:
        return self._pair_cache(token)[1]


class SchemaTransformer:
    """
    Schema-based text transformer for GLiNER2.

    Provides efficient batch preprocessing via collate functions
    for parallel DataLoader preprocessing.

    ``word_splitter`` may be ``None`` (default ``"whitespace"``), a built-in
    name (``"whitespace"`` or ``"char"``), or a callable yielding
    ``(token, start, end)`` with exclusive-end offsets into the original text.
    ``"char"`` is suitable for languages without whitespace-delimited words,
    such as Chinese.
    """

    # Special tokens
    SEP_STRUCT = "[SEP_STRUCT]"
    SEP_TEXT = "[SEP_TEXT]"
    P_TOKEN = "[P]"
    C_TOKEN = "[C]"
    E_TOKEN = "[E]"
    R_TOKEN = "[R]"
    L_TOKEN = "[L]"
    V_TOKEN = "[V]"
    EXAMPLE_TOKEN = "[EXAMPLE]"
    OUTPUT_TOKEN = "[OUTPUT]"
    DESC_TOKEN = "[DESCRIPTION]"

    SPECIAL_TOKENS = [
        SEP_STRUCT, SEP_TEXT, P_TOKEN, C_TOKEN, E_TOKEN,
        R_TOKEN, L_TOKEN, V_TOKEN, EXAMPLE_TOKEN, OUTPUT_TOKEN, DESC_TOKEN
    ]

    def __init__(
        self,
        model_name: str = None,
        tokenizer=None,
        sampling_config: SamplingConfig = None,
        token_pooling: str = "first",
        word_splitter: Optional[WordSplitterSpec] = None,
        strip_bare_space_subword: bool = False,
    ):
        if model_name is None and tokenizer is None:
            raise ValueError("Either model_name or tokenizer must be provided.")

        self.token_pooling = token_pooling if token_pooling in ["first", "mean", "max"] else "first"
        self.strip_bare_space_subword = bool(strip_bare_space_subword)
        self.tokenizer = tokenizer or _load_encoder_tokenizer(model_name)
        self.word_splitter = resolve_word_splitter(word_splitter)
        self.sampling_config = sampling_config or SamplingConfig()
        self.is_training = False

        # Add special tokens
        self.tokenizer.add_special_tokens({"additional_special_tokens": self.SPECIAL_TOKENS})

        # OPT-1: Pre-compute special token IDs for fast lookup in embedding extraction
        self._special_ids = frozenset(
            self.tokenizer.convert_tokens_to_ids(t)
            for t in (
                self.P_TOKEN, self.C_TOKEN, self.E_TOKEN,
                self.R_TOKEN, self.L_TOKEN, self.V_TOKEN,
            )
        )

        # OPT-6: Cache tokenized forms and token IDs of special tokens and common punctuation
        self._token_cache = {}
        self._token_id_cache: Dict[str, Tuple[int, ...]] = {}
        for tok in self.SPECIAL_TOKENS:
            sub_toks = self.tokenizer.tokenize(tok)
            self._token_cache[tok] = sub_toks
            self._token_id_cache[tok] = (
                tuple(self.tokenizer.convert_tokens_to_ids(sub_toks)) if sub_toks else ()
            )
        for tok in ("(", ")", ",", "|"):
            sub_toks = self._tokenize_word(tok)
            self._token_cache[tok] = sub_toks
            self._token_id_cache[tok] = (
                tuple(self.tokenizer.convert_tokens_to_ids(sub_toks)) if sub_toks else ()
            )
        # Bounded LRU for every other token (words, schema labels). tokenize() is
        # deterministic per string, so this is byte-exact; the cache only removes
        # redundant work. Per-instance, thread-safe (functools.lru_cache).
        self._default_tokenize_cached = _TokenizeCache(
            self.tokenizer,
            maxsize=_TOKENIZE_CACHE_SIZE,
            tokenize_fn=self._tokenize_word,
        )
        self._tokenize_cached = self._default_tokenize_cached

    def _tokenize_word(self, token: str) -> List[str]:
        """Tokenize one word token, optionally stripping a leading standalone metaspace ('▁'/'Ġ')."""
        subs = self.tokenizer.tokenize(token)
        if self.strip_bare_space_subword and len(subs) > 1 and subs[0] in ("▁", "Ġ"):
            return subs[1:]
        return subs

    # -- pickling ---------------------------------------------------------------------
    # WHY THIS EXISTS. `_TokenizeCache._pair_cache` is a functools.lru_cache wrapper,
    # which can NEVER be pickled -- the unpickler cannot prove the restored object is
    # the same cache. Dropping the cache is safe because `_tokenize_word()` is
    # deterministic per string, so a rebuilt cache produces byte-exact output.
    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop("_tokenize_cached", None)
        state.pop("_default_tokenize_cached", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._default_tokenize_cached = _TokenizeCache(
            self.tokenizer,
            maxsize=_TOKENIZE_CACHE_SIZE,
            tokenize_fn=self._tokenize_word,
        )
        self._tokenize_cached = self._default_tokenize_cached

    def change_mode(self, is_training: bool):
        """Switch between training and inference mode."""
        self.is_training = is_training

    # =========================================================================
    # Main Public API: Collate Functions
    # =========================================================================

    def collate_fn_train(
            self,
            batch: List[Tuple[str, Dict]],
            max_len: Optional[int] = None,
            *,
            error_policy: str = "raise",
            architecture: str = "span",
            max_gold_per_query: int = 32,
            on_capacity_exceeded: str = "raise",
            event_records: bool = False,
            ignore_missing_entities: bool = False,
            suppress_orphaned_queries: bool = False,
            dedupe_contained_entity_spans: bool = True,
            relation_gold_pairs: str = "all",
    ) -> PreprocessedBatch:
        """
        Collate function for training DataLoader.

        Use this with DataLoader for parallel preprocessing:

            loader = DataLoader(
                dataset,
                batch_size=32,
                collate_fn=processor.collate_fn_train,
                num_workers=8
            )

        Args:
            batch: List of (text, schema) tuples from dataset
            max_len: Maximum number of word tokens per text. Tokens beyond
                this limit are dropped before encoding. ``None`` means no
                truncation.
            error_policy: How to handle a malformed record. ``"raise"``
                (default, recommended for training) propagates the error;
                ``"skip"`` omits the offending record; ``"fallback"`` inserts a
                minimal dummy record (legacy compatibility behavior).
            dedupe_contained_entity_spans: When ``True`` (default), filter an
                entity query's independently re-searched listed-value matches
                down to the maximal, non-contained spans before they become
                gold mentions -- see
                ``gliner2.processing.boundary_preprocessing._dedupe_contained_spans``.
                Only affects ``architecture="boundary"``; only affects entity
                queries. Set ``False`` to restore the pre-fix behavior.

        Returns:
            PreprocessedBatch ready for model.forward()
        """
        self.is_training = True
        batch, clusters = coref.take(batch)
        # `build_targets=True` comes from upstream (bb4f5d5): the training collate must
        # ask for gold explicitly now that `_collate_batch` defaults it off.
        result = self._collate_batch(
            batch, max_len=max_len, error_policy=error_policy, build_targets=True
        )
        # `_add_boundary_metadata` is a staticmethod, so the typed-span join -- which needs
        # this instance's tokenizer -- is attached here instead. Training only: the typed
        # margin is a loss-time intervention and inference never reads it. Kept as an
        # assignment rather than upstream's bare `return`, because typed_spans is attached
        # to the result below.
        out = self._add_boundary_metadata(
            result,
            architecture,
            is_training=True,
            max_gold_per_query=max_gold_per_query,
            on_capacity_exceeded=on_capacity_exceeded,
            event_records=event_records,
            suppress_orphaned_queries=suppress_orphaned_queries,
            # A tolerant record policy implies tolerance for the alignment failures
            # that would otherwise abort the whole run on one unlocatable surface.
            on_missing_surface=(
                "skip"
                if (ignore_missing_entities or error_policy != "raise")
                else "raise"
            ),
            dedupe_contained_entity_spans=dedupe_contained_entity_spans,
            relation_gold_pairs=relation_gold_pairs,
        )
        if architecture == "boundary" and len(out):
            out.typed_spans = self._typed_spans(out)
        out.coref_mentions = coref.batch_mentions(out, clusters)
        return out

    def collate_fn_inference(
            self,
            batch: List[Tuple[str, Any]],
            max_len: Optional[int] = None,
            *,
            error_policy: str = "fallback",
            architecture: str = "span",
            build_targets: Optional[bool] = None,
            max_gold_per_query: int = 32,
            on_capacity_exceeded: str = "raise",
            event_records: bool = False,
            ignore_missing_entities: bool = False,
            dedupe_contained_entity_spans: bool = True,
            relation_gold_pairs: str = "all",
    ) -> PreprocessedBatch:
        """
        Collate function for inference DataLoader.

        Args:
            batch: List of (text, schema) tuples
            max_len: Maximum number of word tokens per text. Tokens beyond
                this limit are dropped before encoding. ``None`` means no
                truncation.
            error_policy: Malformed-record handling. Defaults to ``"fallback"``
                to preserve the robust public inference behavior; pass
                ``"raise"`` for strict evaluation.
            build_targets: Whether to build gold supervision targets. Defaults
                to ``False`` (plain inference). An evaluation collator passes
                ``True`` so a boundary eval loss can be computed while the model
                still runs in eval mode.

        Returns:
            PreprocessedBatch for batch_extract
        """
        self.is_training = False
        batch, clusters = coref.take(batch)
        result = self._collate_batch(
            batch, max_len=max_len, error_policy=error_policy, build_targets=bool(build_targets)
        )
        out = self._add_boundary_metadata(
            result,
            architecture,
            is_training=False,
            build_targets=build_targets,
            max_gold_per_query=max_gold_per_query,
            on_capacity_exceeded=on_capacity_exceeded,
            # Same coupling as the training collator. Without this the parameter
            # defaults to "raise" and NO caller can reach it, so one unalignable
            # surface anywhere in the val set aborts training at the first
            # epoch-end evaluation -- which is exactly what happened. Note that
            # error_policy governs malformed RECORDS in _collate_batch and is a
            # different knob from surface alignment; a tolerant one implies the other.
            event_records=event_records,
            on_missing_surface=(
                "skip"
                if (ignore_missing_entities or error_policy != "raise")
                else "raise"
            ),
            dedupe_contained_entity_spans=dedupe_contained_entity_spans,
            relation_gold_pairs=relation_gold_pairs,
        )
        out.coref_mentions = coref.batch_mentions(out, clusters)
        return out

    @staticmethod
    def _add_boundary_metadata(
            batch: PreprocessedBatch,
            architecture: str,
            *,
            is_training: bool,
            max_gold_per_query: int = 32,
            build_targets: Optional[bool] = None,
            on_capacity_exceeded: str = "raise",
            on_missing_surface: str = "raise",
            event_records: bool = False,
            ignore_missing_entities: bool = False,
            suppress_orphaned_queries: bool = False,
            dedupe_contained_entity_spans: bool = True,
            relation_gold_pairs: str = "all",
    ) -> PreprocessedBatch:
        if architecture != "boundary" or len(batch) == 0:
            return batch
        from gliner2.processing.boundary_preprocessing import build_boundary_batch_metadata

        def _record_meta(schema):
            if isinstance(schema, dict):
                return schema.get("record_metadata")
            return None

        record_metadata_list = [_record_meta(s) for s in batch.original_schemas]
        has_records = any(record_metadata_list)
        # Dtypes decide CARDINALITY, and until now they never reached the compiler:
        # `field_dtypes_list` was a parameter no caller passed, so a `dtype: str` field
        # compiled ZERO_OR_MORE and only the greedy decoder looked right -- it re-read the
        # dtype at format time. The joint decoder emitted lists for the same field, and
        # its scalar beam machinery never engaged.
        from gliner2.processing.records import structure_field_dtypes
        field_dtypes_list = [structure_field_dtypes(s) for s in batch.original_schemas]

        # A structure schema with no record_metadata is VALID and silently undecodable
        # here: `Schema().structure(name)` keeps the legacy (span-era) behaviour, the
        # boundary record path needs metadata, and the result is an empty extraction with
        # no error. That cost real time in this project -- "mmbert-137k cannot do record
        # extraction" was concluded from exactly this shape, having never been asked with
        # a schema that could have worked.
        if not has_records:
            legacy = [s for s in batch.original_schemas
                      if isinstance(s, dict) and s.get("json_structures")]
            if legacy:
                names = sorted({k for s in legacy for item in s["json_structures"]
                                if isinstance(item, dict) for k in item})[:3]
                warnings.warn(
                    f"Structure schema {names} carries no record_metadata, so the boundary "
                    f"record head cannot decode it and this extraction will return nothing. "
                    f"Declare the record explicitly -- "
                    f"Schema().structure(name, mode='natural', anchor=<field>) with "
                    f"cardinality= on each field -- or use a span-architecture model, whose "
                    f"legacy structure path does not need the metadata.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        layouts, targets, record_specs, dropped_markers = build_boundary_batch_metadata(
            schema_tokens_list=batch.schema_tokens_list,
            task_types=batch.task_types,
            structure_labels=batch.structure_labels,
            text_lengths=batch.text_word_counts,
            is_training=is_training,
            max_gold_per_query=max_gold_per_query,
            record_metadata_list=record_metadata_list if has_records else None,
            field_dtypes_list=field_dtypes_list if has_records else None,
            build_targets=build_targets,
            on_capacity_exceeded=on_capacity_exceeded,
            event_records=event_records,
            suppress_orphaned_queries=suppress_orphaned_queries,
            on_missing_surface=(
                "skip"
                if (ignore_missing_entities or on_missing_surface != "raise")
                else "raise"
            ),
            dedupe_contained_entity_spans=dedupe_contained_entity_spans,
            relation_gold_pairs=relation_gold_pairs,
            original_texts=batch.original_texts,
            original_schemas=batch.original_schemas,
        )
        batch.query_layouts = layouts
        batch.targets = targets
        batch.record_specs = record_specs
        if any(dropped_markers):
            from gliner2.processing.boundary_preprocessing import compact_query_markers
            (
                batch.query_marker_indices,
                batch.query_marker_mask,
                batch.query_group_index,
            ) = compact_query_markers(
                batch.query_marker_indices,
                batch.query_marker_mask,
                batch.query_group_index,
                dropped_markers,
            )
        _log_record_cardinality_once(record_specs, field_dtypes_list)
        return batch

    def transform_record(
        self, text: str, schema: Any, max_len: Optional[int] = None, *, build_targets: bool = False
    ) -> TransformedRecord:
        """Public single-record transform in inference mode.

        Produces the same record ``collate_fn_inference`` would for this row:
        inference mode, schema resolution, and offsets into the caller's text.

        Args:
            text: Input text.
            schema: Schema dict, or an object with ``build()`` / ``schema``.
            max_len: Optional word-token cap, matching ``collate_fn_inference``.
            build_targets: When True, classification gold must include ``true_label``.

        Returns:
            TransformedRecord ready for batching or serving.
        """
        self.is_training = False
        record = {
            "text": text,
            "schema": copy.deepcopy(self._resolve_schema(schema)),
        }
        return self._transform_record(record, max_len=max_len, build_targets=build_targets)

    def transform_and_format(
        self, text: str, schema: Dict[str, Any], *, build_targets: Optional[bool] = None
    ) -> TransformedRecord:
        """
        Transform and format a single record.

        This is the main preprocessing entry point for single records.
        For batch processing, use collate_fn_train/collate_fn_inference.

        Args:
            text: Input text
            schema: Schema dictionary
            build_targets: ``None`` builds classification gold wherever
                ``true_label`` is present; ``True`` requires it; ``False``
                emits zero targets.

        Returns:
            TransformedRecord ready for batching
        """
        record = {"text": text, "schema": copy.deepcopy(schema)}
        return self._transform_record(record, build_targets=build_targets)

    @staticmethod
    def _resolve_schema(schema: Any) -> Any:
        """Unwrap a ``Schema`` builder or wrapper into its schema dict."""
        if hasattr(schema, "build"):
            return schema.build()
        if hasattr(schema, "schema"):
            return schema.schema
        return schema

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Ensure text ends with sentence punctuation, as collation expects."""
        if not text:
            return "."
        if not text.endswith((".", "!", "?")):
            return text + "."
        return text

    # =========================================================================
    # Internal: Batch Processing
    # =========================================================================

    def _collate_batch(
        self,
        batch: List[Tuple[str, Any]],
        max_len: Optional[int] = None,
        error_policy: str = "raise",
        *,
        build_targets: bool = False,
    ) -> PreprocessedBatch:
        """Internal collate implementation.

        ``error_policy`` controls malformed-record handling:
          * ``"raise"``    - propagate the exception (strict; no silent zero
            targets).
          * ``"skip"``     - drop the record.
          * ``"fallback"`` - insert a minimal dummy record (legacy behavior).
        """
        if error_policy not in ("raise", "skip", "fallback"):
            raise ValueError(f"unknown error_policy {error_policy!r}")

        transformed_records = []
        kept_indices = []  # input position of each collated sample: a skipped record shifts positions

        # For inference batches where many records share the same schema object
        # (e.g., batch_extract broadcasting one schema across all texts), cache
        # schema processing & schema-prefix tokenization per schema object id.
        use_fast_inference = (
            not self.is_training
            and not build_targets
            and self.token_pooling == "first"
            and self._tokenize_cached is self._default_tokenize_cached
            and "_transform_record" not in self.__dict__
            and type(self)._transform_record is SchemaTransformer._transform_record
        )
        schema_cache: Dict[int, Any] = {}
        kept_refs: List[Any] = []

        for index, (text, raw_schema) in enumerate(batch):
            schema = self._resolve_schema(raw_schema)
            if use_fast_inference and isinstance(schema, dict):
                sid = id(schema)
                cached_schema = schema_cache.get(sid)
                try:
                    if cached_schema is None:
                        kept_refs.append(schema)
                        cached_schema = self._prepare_inference_schema(schema)
                        if cached_schema is not None:
                            schema_cache[sid] = cached_schema
                    if cached_schema is not None:
                        transformed = self._transform_record_fast_inference(
                            text, cached_schema, max_len=max_len
                        )
                        transformed_records.append(transformed)
                        kept_indices.append(index)
                        continue
                except Exception as exc:
                    if error_policy == "raise":
                        raise
                    if error_policy == "skip":
                        continue
                    logger.warning(
                        "record failed to transform (%s: %s); substituting a "
                        "fallback record with no gold targets (error_policy=%r)",
                        type(exc).__name__,
                        exc,
                        error_policy,
                    )
                    transformed_records.append(self._create_fallback_record(text, schema))
                    kept_indices.append(index)
                    continue
            record = {"text": text, "schema": copy.deepcopy(schema)}

            try:
                transformed = self._transform_record(
                    record, max_len=max_len, build_targets=build_targets
                )
                transformed_records.append(transformed)
                kept_indices.append(index)
            except Exception as exc:
                if error_policy == "raise":
                    raise
                if error_policy == "skip":
                    continue
                # fallback: minimal dummy record (legacy compatibility). This
                # record carries no real supervision, so a malformed eval set
                # can silently deflate eval_loss toward the fallback's neutral
                # contribution rather than raising -- warn so it's visible.
                logger.warning(
                    "record failed to transform (%s: %s); substituting a "
                    "fallback record with no gold targets (error_policy=%r)",
                    type(exc).__name__,
                    exc,
                    error_policy,
                )
                transformed_records.append(self._create_fallback_record(text, schema))
                kept_indices.append(index)

        out = self._pad_batch(transformed_records)
        out.kept_indices = kept_indices
        return out

    def _split_text_lists(
        self, text: str, caller_len: int
    ) -> Tuple[List[str], List[int], List[int]]:
        """Split text into parallel (tokens, starts, ends) lists with end clamped."""
        splitter = self.word_splitter
        split_lists = getattr(splitter, "split_lists", None)
        if split_lists is not None:
            text_tokens, start_idx_map, end_idx_map = split_lists(text, True)
            if end_idx_map and end_idx_map[-1] > caller_len:
                # Only trailing tokens can exceed caller_len (when _normalize_text added ".")
                for idx in range(len(end_idx_map) - 1, -1, -1):
                    if end_idx_map[idx] > caller_len:
                        end_idx_map[idx] = caller_len
                    else:
                        break
            return text_tokens, start_idx_map, end_idx_map

        text_tokens = []
        start_idx_map = []
        end_idx_map = []
        for tkn, start, end in splitter(text, lower=True):
            text_tokens.append(tkn)
            start_idx_map.append(start)
            end_idx_map.append(end if end <= caller_len else caller_len)
        return text_tokens, start_idx_map, end_idx_map

    def _prepare_inference_schema(self, schema: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Pre-process and pre-tokenize an inference-only schema once per batch.

        Returns None if the schema contains non-empty gold values that must be
        resolved against each sample's text.
        """
        prefix = self._build_classification_prefix(schema)
        if prefix:
            working_schema = copy.deepcopy(schema)
            original_schema = copy.deepcopy(schema)
            self._wrap_classification_fields(working_schema, prefix)
        else:
            working_schema = copy.deepcopy(schema)
            original_schema = schema

        processed = self._infer_from_json(working_schema)

        # Build text-independent placeholder outputs; bail out to general path
        # if any task carries real non-empty gold annotations.
        structure_labels: List[Any] = []
        schema_tokens_list: List[List[str]] = []
        task_types: List[str] = []

        for schema_tokens, task_type, struct_label in zip(
            processed["schemas"], processed["task_types"], processed["structure_labels"]
        ):
            if task_type != "classifications":
                count, spans = struct_label
                transformed = []
                for span in spans:
                    positions = []
                    for element in span:
                        if element == "":
                            positions.append([(-1, -1)])
                        elif isinstance(element, list) and not element:
                            positions.append([])
                        else:
                            # Non-empty gold value depends on sample text
                            return None
                    transformed.append(positions)
                structure_labels.append([count, transformed])
            else:
                cls_item = next(
                    (
                        c
                        for c in working_schema["classifications"]
                        if schema_tokens[2].startswith(c["task"])
                    ),
                    None,
                )
                if cls_item is None:
                    raise ValueError(f"Missing classification for: {schema_tokens[2]}")
                structure_labels.append([0] * len(cls_item["labels"]))
            schema_tokens_list.append(schema_tokens)
            task_types.append(task_type)

        # Pre-tokenize schema prefix + [SEP_TEXT] + classification prefix (if any) once!
        token_id_cache = self._token_id_cache
        get_ids = self._default_tokenize_cached.get_ids

        prefix_ids: List[int] = []
        schema_special_positions: List[List[int]] = [[] for _ in range(len(schema_tokens_list))]
        sep_struct_ids = token_id_cache[self.SEP_STRUCT]
        sep_text_ids = token_id_cache[self.SEP_TEXT]

        for schema_idx, struct in enumerate(schema_tokens_list):
            if schema_idx > 0:
                prefix_ids.extend(sep_struct_ids)
            struct_len = len(struct)
            for local_idx, token in enumerate(struct):
                is_marker = (local_idx == 1 and struct_len > 1) or (
                    local_idx >= 4 and local_idx < struct_len - 2 and (local_idx & 1) == 0
                )
                if is_marker:
                    schema_special_positions[schema_idx].append(len(prefix_ids))
                sub_ids = token_id_cache.get(token)
                if sub_ids is None:
                    sub_ids = get_ids(token)
                if sub_ids:
                    prefix_ids.extend(sub_ids)

        prefix_ids.extend(sep_text_ids)

        # Pre-tokenize classification prefix tokens (which precede text tokens)
        cls_prefix_ids: List[int] = []
        cls_prefix_word_positions: List[int] = []
        base_pos = len(prefix_ids)
        for token in prefix:
            cls_prefix_word_positions.append(base_pos + len(cls_prefix_ids))
            sub_ids = token_id_cache.get(token)
            if sub_ids is None:
                sub_ids = get_ids(token)
            if sub_ids:
                cls_prefix_ids.extend(sub_ids)
        prefix_ids.extend(cls_prefix_ids)

        return {
            "prefix": prefix,
            "schema_tokens_list": schema_tokens_list,
            "task_types": task_types,
            "structure_labels": structure_labels,
            "original_schema": original_schema,
            "prefix_ids": prefix_ids,
            "cls_prefix_word_positions": cls_prefix_word_positions,
            "schema_special_positions": schema_special_positions,
        }

    def _transform_record_fast_inference(
        self,
        caller_text: str,
        cached_schema: Dict[str, Any],
        max_len: Optional[int] = None,
    ) -> TransformedRecord:
        """Fast inference transform reusing pre-tokenized schema prefix."""
        model_text = self._normalize_text(caller_text)
        caller_len = len(caller_text)

        text_tokens, start_idx_map, end_idx_map = self._split_text_lists(
            model_text, caller_len
        )
        if max_len is not None and len(text_tokens) > max_len:
            text_tokens = text_tokens[:max_len]
            start_idx_map = start_idx_map[:max_len]
            end_idx_map = end_idx_map[:max_len]

        token_id_cache_get = self._token_id_cache.get
        get_ids = self._default_tokenize_cached.get_ids

        input_ids = list(cached_schema["prefix_ids"])
        pos = len(input_ids)
        text_word_first_positions = list(cached_schema["cls_prefix_word_positions"])
        append_pos = text_word_first_positions.append
        extend_ids = input_ids.extend

        for tok in text_tokens:
            append_pos(pos)
            sub_ids = token_id_cache_get(tok)
            if sub_ids is None:
                sub_ids = get_ids(tok)
            n_sub = len(sub_ids)
            if n_sub == 1:
                input_ids.append(sub_ids[0])
                pos += 1
            elif n_sub > 1:
                extend_ids(sub_ids)
                pos += n_sub
            else:
                logger.warning(
                    "text word %r produced no subwords; inserting a placeholder "
                    "to preserve word/embedding alignment",
                    tok,
                )

        prefix = cached_schema["prefix"]
        full_text_tokens = prefix + text_tokens if prefix else text_tokens

        return TransformedRecord(
            input_ids=input_ids,
            mapped_indices=[],
            schema_tokens_list=cached_schema["schema_tokens_list"],
            text_tokens=full_text_tokens,
            structure_labels=cached_schema["structure_labels"],
            task_types=cached_schema["task_types"],
            start_token_idx=start_idx_map,
            end_token_idx=end_idx_map,
            text=caller_text,
            schema=cached_schema["original_schema"],
            text_word_first_positions=text_word_first_positions,
            schema_special_positions=cached_schema["schema_special_positions"],
        )

    def _transform_record(
        self,
        record: Dict[str, Any],
        max_len: Optional[int] = None,
        *,
        build_targets: Optional[bool] = False,
    ) -> TransformedRecord:
        """Transform a single record (internal).

        Args:
            record: Dict with ``text`` and ``schema`` keys.
            max_len: Maximum number of word tokens to keep. Truncation happens
                after word-splitting but before schema encoding, so span
                character positions in the output always point into the
                original text string. ``None`` means no truncation.
        """
        # OPT-4: Caller (_collate_batch) already deepcopies the schema.
        # Only deepcopy here for direct callers (transform_and_format).
        caller_text, schema = record["text"], record["schema"]
        model_text = self._normalize_text(caller_text)
        caller_len = len(caller_text)

        # Build classification prefix
        prefix = self._build_classification_prefix(schema)

        # Save a copy of the original schema BEFORE wrapping modifies it
        # This preserves choice field info for extraction
        original_schema = copy.deepcopy(schema)

        # Handle classification field wrapping
        if prefix:
            self._wrap_classification_fields(schema, prefix)

        # Tokenize text
        text_tokens, start_idx_map, end_idx_map = self._split_text_lists(
            model_text, caller_len
        )

        char_limit = None
        if max_len is not None and len(text_tokens) > max_len:
            text_tokens = text_tokens[:max_len]
            start_idx_map = start_idx_map[:max_len]
            end_idx_map = end_idx_map[:max_len]
            # gold starting past the last retained token was cut, not misplaced
            char_limit = end_idx_map[-1] if end_idx_map else 0

        if prefix:
            text_tokens = prefix + text_tokens
        len_prefix = len(prefix)

        # Infer schema
        processed = self._infer_from_json(schema)

        ctx = _GoldContext(
            text=caller_text,
            text_tokens=text_tokens,
            start_idx_map=start_idx_map,
            end_idx_map=end_idx_map,
            len_prefix=len_prefix,
            char_limit=char_limit,
        )
        results = self._build_outputs(processed, schema, ctx, build_targets=build_targets)

        # Format input
        schema_tokens_list = [r["schema_tokens"] for r in results]
        format_result = self._format_input_with_mapping(schema_tokens_list, text_tokens)

        return TransformedRecord(
            input_ids=format_result["input_ids"],
            mapped_indices=format_result["mapped_indices"],
            schema_tokens_list=schema_tokens_list,
            text_tokens=text_tokens,
            structure_labels=[r["output"] for r in results],
            task_types=[r["task_type"] for r in results],
            start_token_idx=start_idx_map,
            end_token_idx=end_idx_map,
            text=caller_text,
            schema=original_schema,  # Use original schema with choice info preserved
            text_word_first_positions=format_result["text_word_first_positions"],
            schema_special_positions=format_result["schema_special_positions"],
        )

    def _pad_batch(self, records: List[TransformedRecord]) -> PreprocessedBatch:
        """Pad transformed records into a batch."""
        if not records:
            return self._empty_batch()

        max_len = max(len(r.input_ids) for r in records)
        batch_size = len(records)

        # Pre-allocate tensors and pack in C++ when available
        input_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        original_lengths = [len(rec.input_ids) for rec in records]

        if FAST_CORE is not None and max_len > 0:
            FAST_CORE.pack_int64_2d(
                [rec.input_ids for rec in records],
                input_ids.numpy(),
                attention_mask.numpy(),
            )
        else:
            for i, rec in enumerate(records):
                seq_len = original_lengths[i]
                input_ids[i, :seq_len] = torch.tensor(rec.input_ids, dtype=torch.long)
                attention_mask[i, :seq_len] = 1

        # Pad text word routing indices
        text_word_counts = [len(r.text_word_first_positions) for r in records]
        max_words = max(text_word_counts) if text_word_counts else 0
        text_word_indices = torch.zeros((batch_size, max_words), dtype=torch.long)
        text_word_mask = torch.zeros((batch_size, max_words), dtype=torch.bool)
        if FAST_CORE is not None and max_words > 0:
            FAST_CORE.pack_int64_2d(
                [rec.text_word_first_positions for rec in records],
                text_word_indices.numpy(),
                text_word_mask.numpy(),
            )
        else:
            for i, rec in enumerate(records):
                n = text_word_counts[i]
                if n > 0:
                    text_word_indices[i, :n] = torch.tensor(
                        rec.text_word_first_positions, dtype=torch.long
                    )
                    text_word_mask[i, :n] = True

        query_routes = []
        cls_routes = []
        for rec in records:
            query_i = []
            cls_i = []
            for group_index, positions in enumerate(rec.schema_special_positions):
                routes = [(position, group_index) for position in positions[1:]]
                if rec.task_types[group_index] == "classifications":
                    cls_i.extend(routes)
                else:
                    query_i.extend(routes)
            query_routes.append(query_i)
            cls_routes.append(cls_i)

        def _pad_routes(routes):
            width = max((len(values) for values in routes), default=0)
            indices = torch.zeros((batch_size, width), dtype=torch.long)
            mask = torch.zeros((batch_size, width), dtype=torch.bool)
            groups = torch.zeros((batch_size, width), dtype=torch.long)
            for i, values in enumerate(routes):
                if values:
                    positions, group_ids = zip(*values)
                    count = len(values)
                    indices[i, :count] = torch.tensor(positions, dtype=torch.long)
                    groups[i, :count] = torch.tensor(group_ids, dtype=torch.long)
                    mask[i, :count] = True
            return indices, mask, groups

        query_marker_indices, query_marker_mask, query_group_index = _pad_routes(query_routes)
        cls_marker_indices, cls_marker_mask, cls_group_index = _pad_routes(cls_routes)

        return PreprocessedBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            mapped_indices=[r.mapped_indices for r in records],
            schema_counts=[r.num_schemas for r in records],
            original_lengths=original_lengths,
            structure_labels=[r.structure_labels for r in records],
            task_types=[r.task_types for r in records],
            text_tokens=[r.text_tokens for r in records],
            schema_tokens_list=[r.schema_tokens_list for r in records],
            start_mappings=[r.start_token_idx for r in records],
            end_mappings=[r.end_token_idx for r in records],
            original_texts=[r.text for r in records],
            original_schemas=[r.schema for r in records],
            text_word_indices=text_word_indices,
            text_word_mask=text_word_mask,
            text_word_counts=text_word_counts,
            schema_special_indices=[r.schema_special_positions for r in records],
            query_marker_indices=query_marker_indices,
            query_marker_mask=query_marker_mask,
            query_group_index=query_group_index,
            cls_marker_indices=cls_marker_indices,
            cls_marker_mask=cls_marker_mask,
            cls_group_index=cls_group_index,
        )

    def _empty_batch(self) -> PreprocessedBatch:
        """Create empty batch for edge cases."""
        return PreprocessedBatch(
            input_ids=torch.zeros((0, 0), dtype=torch.long),
            attention_mask=torch.zeros((0, 0), dtype=torch.long),
            mapped_indices=[],
            schema_counts=[],
            original_lengths=[],
            structure_labels=[],
            task_types=[],
            text_tokens=[],
            schema_tokens_list=[],
            start_mappings=[],
            end_mappings=[],
            original_texts=[],
            original_schemas=[],
        )

    def _create_fallback_record(self, text: str, schema: Dict) -> TransformedRecord:
        """Create minimal valid record for failed transformations.

        Structural placeholder only -- the real text/schema failed to
        transform, so it must contribute zero gold targets under *any*
        ``build_targets`` value. ``structure_labels=[[0, []]]`` (count=0) is
        the codebase's no-target sentinel (see ``_process_json_structures``);
        every ``structure_labels`` consumer short-circuits on it before
        touching ``instances``. See PR discussion for the history of the bug
        this fixed (a previous `count=1` fabricated mention that crashed
        under eval-loss).

        OPEN ITEM (flagged for reviewer, not yet resolved): this record omits
        ``schema_special_positions`` (unlike ``_transform_record``, which
        always populates it), so the layout declares one extractive query for
        the dummy schema below while the encoder builds zero query markers for
        it. That mismatch is currently masked rather than validated, and is
        the actual reason this record is loss-neutral today -- populating
        ``schema_special_positions`` for consistency would make the fallback
        contribute a small but nonzero eval loss. Needs an explicit decision:
        wire it through, or document the query-marker omission as intentional.
        """
        dummy_tokens = ["(", "[P]", "dummy", "(", "[E]", "entity", ")", ")"]
        format_result = self._format_input_with_mapping([dummy_tokens], ["."])

        return TransformedRecord(
            input_ids=format_result["input_ids"],
            mapped_indices=format_result["mapped_indices"],
            schema_tokens_list=[dummy_tokens],
            text_tokens=["."],
            text_word_first_positions=format_result["text_word_first_positions"],
            structure_labels=[[0, []]],
            task_types=["entities"],
            start_token_idx=[0],
            end_token_idx=[0],
            text=text,
            schema=schema or {},
        )

    # =========================================================================
    # Internal: Schema Processing
    # =========================================================================

    def _build_classification_prefix(self, schema: Dict[str, Any]) -> List[str]:
        """Build classification prefix tokens."""
        prefix_tokens = []

        for struct in schema.get("json_structures", []):
            for parent, fields in struct.items():
                cls_fields = [
                    (fname, fval)
                    for fname, fval in fields.items()
                    if isinstance(fval, dict) and "value" in fval and "choices" in fval
                ]

                if self.is_training:
                    random.shuffle(cls_fields)

                inner = []
                for fname, fval in cls_fields:
                    choices = fval["choices"].copy()
                    if self.is_training:
                        random.shuffle(choices)

                    choice_tokens = []
                    for i, c in enumerate(choices):
                        if i > 0:
                            choice_tokens.append("|")
                        choice_tokens.append(c)

                    inner.extend([fname, "("] + choice_tokens + [")", ","])

                if inner:
                    inner = inner[:-1]
                    prefix_tokens.extend(["(", f"{parent}:", *inner, ")"])

        return prefix_tokens

    def _wrap_classification_fields(self, schema: Dict, prefix: List[str]):
        """Wrap classification field values with [selection] prefix."""

        def wrap(val):
            values = val if isinstance(val, list) else [val]
            if any(isinstance(v, Mapping) for v in values):
                raise ValueError(
                    "choice field values select from a label set and cannot be "
                    "pinned to a span"
                )
            if isinstance(val, list):
                return [f"[selection]{v}" for v in val]
            return f"[selection]{val}"

        cls_keys = {
            f"{parent}.{fname}"
            for struct in schema.get("json_structures", [])
            for parent, fields in struct.items()
            for fname, fval in fields.items()
            if isinstance(fval, dict) and {"value", "choices"} <= fval.keys()
        }

        for struct in schema.get("json_structures", []):
            for parent, fields in struct.items():
                for fname in list(fields):
                    key = f"{parent}.{fname}"
                    if key not in cls_keys:
                        continue
                    fval = fields[fname]
                    raw = fval["value"] if isinstance(fval, dict) else fval
                    fields[fname] = wrap(raw)

    def _infer_from_json(self, schema: Dict[str, Any]) -> Dict[str, Any]:
        """Infer schemas and labels from JSON schema."""
        schemas = []
        labels = []
        types = []

        sampling = self.sampling_config if self.is_training else None

        # Process JSON structures
        self._process_json_structures(schema, schemas, labels, types, sampling)

        # Process entities
        self._process_entities(schema, schemas, labels, types, sampling)

        # Process relations
        self._process_relations(schema, schemas, labels, types, sampling)

        event_start = len(types)
        self._process_events(schema, schemas, labels, types, sampling)
        event_end = len(types)

        # Process classifications
        self._process_classifications(schema, schemas, labels, types, sampling)

        if sampling:
            order = list(range(len(types)))
            if sampling.shuffle_task_order:
                random.shuffle(order)
            else:
                # Gold events are appended before absents. Never expose that boundary.
                events = order[event_start:event_end]
                random.shuffle(events)
                order[event_start:event_end] = events
            schemas = [schemas[i] for i in order]
            labels = [labels[i] for i in order]
            types = [types[i] for i in order]

        return {
            "schemas": schemas,
            "structure_labels": labels,
            "task_types": types,
            "new_schema": schema,
        }

    def _process_json_structures(self, schema, schemas, labels, types, sampling):
        """Process JSON structure schemas."""
        if "json_structures" not in schema:
            return

        json_descs = schema.get("json_descriptions", {})
        record_meta = schema.get("record_metadata", {}) or {}
        groups = {}

        for item in schema["json_structures"]:
            for parent, fields in item.items():
                groups.setdefault(parent, []).append(fields)

        for parent, occurrences in groups.items():
            if sampling and random.random() < sampling.remove_json_structure_prob:
                continue

            # Record-annotated structures (natural/latent/anchorless modes) must
            # keep a stable field set: dropping the anchor field or renaming
            # fields would break anchor->query matching and record-target
            # identity, crashing record spec compilation. Field shuffling is
            # still safe because records are matched by name, not position.
            is_record = bool(record_meta.get(parent, {}).get("mode"))

            # Preserve declaration order. Converting through a set made schema
            # prompts depend on PYTHONHASHSEED, which could change both query
            # ordering and decoded values across otherwise identical processes.
            common = []
            seen_fields = set()
            for occ in occurrences:
                for field_name in occ:
                    if field_name not in seen_fields:
                        common.append(field_name)
                        seen_fields.add(field_name)

            if sampling and sampling.shuffle_json_fields:
                random.shuffle(common)

            if sampling and not is_record:
                chosen = [
                    f for f in common if not (random.random() < sampling.remove_json_field_prob)
                ]
            else:
                chosen = list(common)
            if not chosen:
                continue

            # Handle synthetic labeling
            real2syn = {}
            descs = json_descs.get(parent, {})
            example_modes = ["none", "descriptions"]

            if (
                sampling
                and not is_record
                and random.random() < sampling.synthetic_entity_label_prob
            ):
                example_modes.remove("none")
                synthetic = []
                for i, real in enumerate(chosen, 1):
                    syn = f"field {i}"
                    real2syn[real] = syn
                    synthetic.append(syn)
                descs = {real2syn.get(k, k): descs.get(k, k) for k in chosen}
                chosen = synthetic

            # Build spans
            spans = []
            for occ in occurrences:
                span = [_parse_gold(occ.get(f)) for f in chosen]
                spans.append(span)

            # Dedup
            uniq = []
            seen = set()
            for s in spans:
                key = tuple(tuple(x) if isinstance(x, list) else x for x in s)
                if key not in seen:
                    uniq.append(s)
                    seen.add(key)

            # Check for empty
            if all(all(c is None or c == "" for c in span) for span in uniq):
                count = 0
                uniq = []
            else:
                count = len(uniq)

            labels.append([count, uniq])

            mode = (
                random.choice(example_modes)
                if self.is_training
                else ("descriptions" if descs else "none")
            )

            schemas.append(
                self._transform_schema(
                    parent, chosen, self.C_TOKEN, label_descriptions=descs, example_mode=mode
                )
            )
            types.append("json_structures")

        # ---- ABSENT structure types: menu entries with no gold ----
        # Same reasoning as events and relations: a structure the document does not contain
        # cannot be expressed in `json_structures`, which is menu and answer key at once.
        for parent, fields in (schema.get("absent_structures") or {}).items():
            if not isinstance(parent, str) or not parent.strip() or parent in groups:
                continue
            chosen = [f for f in (fields or []) if isinstance(f, str) and f.strip()]
            if not chosen:
                continue
            labels.append([0, []])
            schemas.append(self._transform_schema(
                parent, chosen, self.C_TOKEN, example_mode="none"
            ))
            types.append("json_structures")

    def _process_entities(self, schema, schemas, labels, types, sampling):
        """Process entity schemas."""
        if "entities" not in schema:
            return

        if sampling and random.random() < sampling.remove_entities_prob:
            return

        if "_entity_mentions" in schema:
            # Only placed mentions are positives. Keep explicitly empty menu entries
            # (injected negatives), but don't teach an unplaced label as absent.
            placed = {}
            for mention in schema["_entity_mentions"]:
                placed.setdefault(mention["label"], []).append(mention)
            schema["entities"] = {
                label: placed.get(label, []) for label, surfaces in schema["entities"].items()
                if not surfaces or label in placed
            }

        entity_fields = list(schema["entities"].keys())
        descs = schema.get("entity_descriptions", {})
        example_modes = ["none", "descriptions"]

        # Shuffle BEFORE synthetic naming: the injector appends absent labels after the gold, so
        # unshuffled order (or `entity i` numbered in that order) tells the model which labels are present.
        if sampling and sampling.shuffle_entities:
            random.shuffle(entity_fields)

        real2syn = {}
        if sampling and random.random() < sampling.synthetic_entity_label_prob:
            example_modes.remove("none")
            synthetic = []
            for i, real in enumerate(entity_fields, 1):
                syn = f"entity {i}"
                real2syn[real] = syn
                synthetic.append(syn)
            descs = {real2syn.get(k, k): v for k, v in descs.items()}
            schema["entities"] = {real2syn.get(k, k): v for k, v in schema["entities"].items()}
            entity_fields = synthetic

        chosen = [
            e
            for e in entity_fields
            if not (sampling and random.random() < sampling.remove_entity_prob)
        ]

        if chosen:
            span = [_parse_gold(schema["entities"][e]) for e in chosen]
            labels.append([1, [span]])

            mode = (
                random.choice(example_modes)
                if self.is_training
                else ("descriptions" if descs else "none")
            )

            schemas.append(
                self._transform_schema(
                    "entities", chosen, self.E_TOKEN, label_descriptions=descs, example_mode=mode
                )
            )
            types.append("entities")

    def _process_relations(self, schema, schemas, labels, types, sampling):
        """Process relation schemas."""
        if "relations" not in schema:
            return

        relation_descriptions = schema.get("relation_descriptions", {})
        groups = {}
        relations = schema["relations"]
        pinned = "_relation_mentions" in schema
        if pinned:
            # One instance per annotated pair: neither Cartesian matching nor
            # 'nearest' can reassign an endpoint to a different occurrence.
            relations = [
                {m["label"]: {"head": m["head"], "tail": m["tail"]}}
                for m in schema["_relation_mentions"]
            ]
        for item in relations:
            if sampling and random.random() < sampling.remove_relations_prob:
                continue
            for parent, fields in item.items():
                groups.setdefault(parent, []).append(fields)

        for parent, occurrences in groups.items():
            field_names = list(occurrences[0].keys())

            if sampling and not pinned and "head" in field_names and "tail" in field_names:
                if random.random() < sampling.swap_head_tail_prob:
                    idx_h = field_names.index("head")
                    idx_t = field_names.index("tail")
                    field_names[idx_h], field_names[idx_t] = (
                        field_names[idx_t],
                        field_names[idx_h],
                    )

            spans = []
            for occ in occurrences:
                if all(f in occ for f in field_names):
                    spans.append([_parse_gold(occ[f]) for f in field_names])

            if not spans:
                continue

            # Dedup
            seen = set()
            uniq = []
            for span in spans:
                t = tuple(tuple(s) if isinstance(s, list) else s for s in span)
                if t not in seen:
                    seen.add(t)
                    uniq.append(span)

            labels.append([len(uniq), uniq])
            schemas.append(
                self._transform_schema(
                    parent, field_names, self.R_TOKEN, prompt=relation_descriptions.get(parent)
                )
            )
            types.append("relations")

        # ---- ABSENT relation types: menu entries with no gold ----
        # `{name: {"head": "", "tail": ""}}` -- the inference shape -- is NOT usable here: the
        # loop above sees "head" and "tail" present and appends ["", ""] as a gold pair, so an
        # absent relation would arrive as a bogus instance of empty surfaces rather than as no
        # instance. `absent_relations` carries the names and emits `[0, []]` instead.
        for parent in (schema.get("absent_relations") or []):
            if not isinstance(parent, str) or not parent.strip() or parent in groups:
                continue
            labels.append([0, []])
            schemas.append(self._transform_schema(
                parent, ["head", "tail"], self.R_TOKEN,
                prompt=relation_descriptions.get(parent),
            ))
            types.append("relations")

    @staticmethod
    def _event_label_descriptions(
        etype: str,
        event_descriptions: Mapping[str, Any],
        event_role_descriptions: Mapping[str, Any],
    ) -> Optional[Dict[str, str]]:
        """Build ``label_descriptions`` for an event group so ``[DESCRIPTION]`` carries both
        the event's own description (under ``"trigger"``) and per-role descriptions while
        preserving ``schema_tokens[2].split(" [DESCRIPTION] ")[0] == etype`` everywhere.
        """
        merged: Dict[str, str] = {}
        ev_desc = event_descriptions.get(etype)
        if isinstance(ev_desc, str) and ev_desc.strip():
            merged["trigger"] = ev_desc.strip()
        role_map = event_role_descriptions.get(etype)
        if isinstance(role_map, Mapping):
            for role, desc in role_map.items():
                if isinstance(role, str) and isinstance(desc, str) and desc.strip():
                    merged[role] = desc.strip()
        return merged or None

    def _process_events(self, schema, schemas, labels, types, sampling):
        """Process event-extraction schemas.

        Events are modelled as multi-field structures: each event type gets
        a schema entry whose fields are ``[trigger, role_1, role_2, ...]``.
        Per mention, the structure label carries a list of spans for the
        trigger field (multi-valued — a mention may have more than one
        trigger span) and a list of spans per role (multi-valued —
        several entities can share the same role within an event).

        Accepts two shapes for ``schema["events"]``:
        * **Inference schema** — ``dict[event_type, list[role]]`` from
          ``Schema.events(...).build()``. No gold mentions; empty structure
          labels are appended so the schema embedding is still produced.
        * **Training gold** — ``list[{event_type, triggers, arguments}]``
          from the JSONL record's ``output.events``.
        """
        events_data = schema.get("events")
        if not events_data:
            # A record with NO gold events can still carry injected absent event types
            # (`negative_gold_free_dims`): an event-free document must also learn to fire
            # nothing. Without absent_events this returns exactly as before.
            self._process_absent_events(schema, schemas, labels, types, sampling, set())
            return

        event_descriptions = schema.get("event_descriptions") or {}
        event_role_descriptions = schema.get("event_role_descriptions") or {}

        # ---- inference path: dict[type, roles] ----
        if isinstance(events_data, dict):
            for etype, roles in events_data.items():
                if not isinstance(etype, str) or not etype.strip():
                    continue
                # A role-less event type is well-formed, not a reason to skip: the
                # trigger query below does not depend on roles. Skipping it emitted no
                # query at all, so trigger-only corpora (MAVEN: 168 types, zero
                # arguments) decoded to nothing and every event metric read 0.0.
                if not isinstance(roles, list):
                    continue
                role_list = [r for r in roles if isinstance(r, str) and r.strip()]
                if sampling and getattr(sampling, "shuffle_event_roles", False) and len(role_list) > 1:
                    role_list = list(role_list)
                    random.shuffle(role_list)
                field_names = ["trigger"] + role_list
                descs = self._event_label_descriptions(
                    etype, event_descriptions, event_role_descriptions
                )
                labels.append([0, []])
                schemas.append(
                    self._transform_schema(
                        etype,
                        field_names,
                        self.V_TOKEN,
                        label_descriptions=descs,
                        example_mode="descriptions" if descs else "none",
                    )
                )
                types.append("events")
            return

        # ---- training path: list of mentions ----
        if not isinstance(events_data, list):
            return

        groups: Dict[str, List[Dict[str, Any]]] = {}
        for mention in events_data:
            if not isinstance(mention, dict):
                continue
            etype = mention.get("event_type")
            triggers = mention.get("triggers")
            if not isinstance(etype, str) or not isinstance(triggers, list) or not triggers:
                continue
            groups.setdefault(etype, []).append(mention)

        # Sample-level symmetric description dropout across BOTH gold and absent_events so
        # the presence of `[DESCRIPTION]` can never leak positive event presence.
        drop_prob = (
            float(getattr(sampling, "remove_event_descriptions_prob", 0.0) or 0.0)
            if (self.is_training and sampling)
            else 0.0
        )
        use_event_descs = (random.random() >= drop_prob) if drop_prob > 0.0 else True
        if use_event_descs and self.is_training and (event_descriptions or event_role_descriptions):
            absent_map = schema.get("absent_events")
            absent_types = [
                et for et in (absent_map or {})
                if isinstance(et, str) and et.strip() and et not in groups
            ] if isinstance(absent_map, dict) else []
            if absent_types:
                gold_has_desc = any(
                    bool(event_descriptions.get(et) or event_role_descriptions.get(et))
                    for et in groups
                )
                absent_has_desc = any(
                    bool(event_descriptions.get(et) or event_role_descriptions.get(et))
                    for et in absent_types
                )
                if gold_has_desc and not absent_has_desc:
                    use_event_descs = False

        for etype, occurrences in groups.items():
            if sampling and random.random() < getattr(sampling, "remove_events_prob", 0.0):
                continue

            # Union of roles across mentions of this event type.
            roles_seen: List[str] = []
            seen: set = set()
            for occ in occurrences:
                for arg in occ.get("arguments") or []:
                    if not isinstance(arg, dict):
                        continue
                    role = arg.get("role")
                    if isinstance(role, str) and role.strip() and role not in seen:
                        seen.add(role)
                        roles_seen.append(role)

            # `event_roles` (NegativeLabels gold_full_roles): the type's full role list, so a gold type lists
            # the same role set an absent one does; the unargued roles get empty targets below.
            for role in (schema.get("event_roles") or {}).get(etype) or []:
                if isinstance(role, str) and role.strip() and role not in seen:
                    seen.add(role)
                    roles_seen.append(role)

            field_names = ["trigger"] + list(roles_seen)
            if sampling and getattr(sampling, "shuffle_event_roles", False) and len(roles_seen) > 1:
                roles_shuffled = list(roles_seen)
                random.shuffle(roles_shuffled)
                field_names = ["trigger"] + roles_shuffled

            spans: List[List[Any]] = []
            for occ in occurrences:
                # `{text, start, end}` gold (offset-anchored, TODO #26) becomes a SurfaceSpan and resolves to
                # that ONE occurrence; a plain string trigger or argument resolves to one occurrence
                # (trigger: nearest uniquely placed argument, else first match; argument: nearest trigger).
                trigger_list = [_parse_gold(t) for t in occ.get("triggers") or []]
                row: List[Any] = [trigger_list]
                role_to_spans: Dict[str, List[Any]] = {r: [] for r in field_names[1:]}
                arg_groups: Dict[int, List[Any]] = {}
                for arg_idx, arg in enumerate(occ.get("arguments") or []):
                    if not isinstance(arg, dict):
                        continue
                    role = arg.get("role")
                    entity = arg.get("entity")
                    if role in role_to_spans and entity:
                        parsed = _parse_gold(entity)
                        parent_idx = arg.get("_coref_group")
                        if isinstance(parent_idx, int) and parent_idx in arg_groups:
                            arg_groups[parent_idx].append(parsed)
                        else:
                            grp = [parsed]
                            arg_groups[arg_idx] = grp
                            role_to_spans[role].append(grp)
                for role in field_names[1:]:
                    row.append([
                        grp[0] if len(grp) == 1 else grp
                        for grp in role_to_spans[role]
                    ])
                spans.append(row)

            # Dedup whole-mention rows.
            def _freeze(x):
                return tuple(_freeze(i) for i in x) if isinstance(x, list) else x

            seen_rows: set = set()
            uniq: List[List[Any]] = []
            for row in spans:
                key = _freeze(row)
                if key not in seen_rows:
                    seen_rows.add(key)
                    uniq.append(row)

            if not uniq:
                continue

            descs = (
                self._event_label_descriptions(etype, event_descriptions, event_role_descriptions)
                if use_event_descs
                else None
            )
            labels.append([len(uniq), uniq])
            schemas.append(
                self._transform_schema(
                    etype,
                    field_names,
                    self.V_TOKEN,
                    label_descriptions=descs,
                    example_mode="descriptions" if descs else "none",
                )
            )
            types.append("events")

        self._process_absent_events(
            schema, schemas, labels, types, sampling, set(groups), use_event_descs=use_event_descs
        )

    def _process_absent_events(
        self,
        schema,
        schemas,
        labels,
        types,
        sampling,
        gold_types,
        *,
        use_event_descs: Optional[bool] = None,
    ) -> None:
        """ABSENT event types: menu entries with no gold.

        A training record's `events` list is both its menu and its answer key, so a type the
        document does NOT have cannot be expressed there -- the gold loop skips any event with
        empty triggers, so an empty Event yields no query at all. `absent_events` carries
        {type: [role, ...]} alongside the gold list and emits exactly what the inference path
        emits for a type with no mentions: `labels.append([0, []])`. That is an ABSENT QUERY --
        the positive class of abstention_loss and the selection pool of negative_query_ratio.
        """
        absent = schema.get("absent_events")
        if isinstance(absent, dict):
            event_descriptions = schema.get("event_descriptions") or {}
            event_role_descriptions = schema.get("event_role_descriptions") or {}
            if use_event_descs is None:
                drop_prob = (
                    float(getattr(sampling, "remove_event_descriptions_prob", 0.0) or 0.0)
                    if (self.is_training and sampling)
                    else 0.0
                )
                use_event_descs = (random.random() >= drop_prob) if drop_prob > 0.0 else True
            for etype, roles in absent.items():
                if not isinstance(etype, str) or not etype.strip() or etype in gold_types:
                    continue
                role_list = [r for r in (roles or []) if isinstance(r, str) and r.strip()]
                if sampling and getattr(sampling, "shuffle_event_roles", False) and len(role_list) > 1:
                    role_list = list(role_list)
                    random.shuffle(role_list)
                descs = (
                    self._event_label_descriptions(etype, event_descriptions, event_role_descriptions)
                    if use_event_descs
                    else None
                )
                labels.append([0, []])
                schemas.append(
                    self._transform_schema(
                        etype,
                        ["trigger"] + role_list,
                        self.V_TOKEN,
                        label_descriptions=descs,
                        example_mode="descriptions" if descs else "none",
                    )
                )
                types.append("events")

    def _process_classifications(self, schema, schemas, labels, types, sampling):
        """Process classification schemas."""
        if "classifications" not in schema:
            return

        for idx, item in enumerate(schema["classifications"]):
            if sampling and random.random() < sampling.remove_classification_prob:
                continue

            cls_labels = item["labels"].copy()
            examples = item.get("examples", [])
            descs = item.get("label_descriptions", {}) or {}

            real2syn = {}
            example_modes = (
                ["few_shot", "descriptions", "both", "none"] if self.is_training else ["both"]
            )

            if sampling and random.random() < sampling.synthetic_label_prob:
                example_modes = [m for m in example_modes if m != "none"]
                synthetic = []
                for i, real in enumerate(cls_labels, 1):
                    syn = f"label {i}"
                    real2syn[real] = syn
                    synthetic.append(syn)
                cls_labels = synthetic
                descs = {real2syn.get(k, k): descs.get(k, k) for k in item["labels"]}
                examples = [(inp, real2syn.get(out, out)) for inp, out in examples]

            mode = random.choice(example_modes) if example_modes else "none"

            # Label dropping
            if sampling and hasattr(sampling, "remove_classification_label_prob"):
                drop_frac = random.betavariate(1, 1) * sampling.remove_classification_label_prob
                num_remove = int(len(cls_labels) * drop_frac)
                if num_remove > 0:
                    cls_labels = random.sample(cls_labels, len(cls_labels) - num_remove)

                max_labels = (
                    sampling.max_num_labels // 2
                    if mode in ["few_shot", "both", "descriptions"]
                    else sampling.max_num_labels
                )
                if len(cls_labels) > max_labels:
                    cls_labels = cls_labels[:max_labels]

                if random.random() < sampling.include_true_label_prob:
                    true_label = item.get("true_label", [])
                    if not isinstance(true_label, list):
                        true_label = [true_label]
                    for tl in true_label:
                        # Gold must re-enter under its synthetic name, or the real
                        # name is trained as a negative.
                        tl = real2syn.get(tl, tl)
                        if tl not in cls_labels:
                            cls_labels.append(tl)

            if sampling and sampling.shuffle_classification_labels:
                random.shuffle(cls_labels)

            schemas.append(
                self._transform_schema(
                    item["task"],
                    cls_labels,
                    self.L_TOKEN,
                    prompt=item.get("prompt"),
                    examples=examples,
                    label_descriptions=descs,
                    example_mode=mode,
                )
            )
            types.append("classifications")

            # Update schema. `true_label` is a bare string for a single-label task and a
            # list for multi-label (same duality `include_true_label_prob` above already
            # handles) -- normalize to a list here too, since line ~1376 does `l in
            # cls_item["true_label"]`, which is a SUBSTRING check against a bare string
            # rather than a membership check, and silently scores every label whose text
            # happens to appear inside the true label as a match.
            schema["classifications"][idx]["labels"] = cls_labels
            # ABSENT is now legal (upstream 022cfc6 dropped the `true_label: ["N/A"]`
            # sentinel the compiler used to emit unconditionally), so this must .get().
            # Reading it directly raised KeyError on every inference-path collate once
            # the sentinel went away -- and error_policy="fallback" swallowed that into a
            # dummy record, so the schema silently arrived with no prompt at all.
            true_label = schema["classifications"][idx].get("true_label")
            if true_label is not None:
                true_label = true_label.copy() if isinstance(true_label, list) else [true_label]
                schema["classifications"][idx]["true_label"] = [
                    real2syn.get(i, i) for i in true_label
                ]
            labels.append([])

    def _transform_schema(
        self,
        parent: str,
        fields: List[str],
        child_prefix: str,
        prompt: str = None,
        examples: List[Tuple[str, str]] = None,
        label_descriptions: Dict[str, str] = None,
        example_mode: str = "both",
    ) -> List[str]:
        """Transform schema into token sequence."""
        prompt_str = parent
        if prompt:
            prompt_str = f"{parent}: {prompt}"

        if example_mode in ["descriptions", "both"] and label_descriptions:
            descs = [(l, d) for l, d in label_descriptions.items() if l in fields]
            if self.is_training:
                random.shuffle(descs)
            for label, desc in descs:
                prompt_str += f" {self.DESC_TOKEN} {label}: {desc}"

        if example_mode in ["few_shot", "both"] and examples:
            if self.is_training:
                random.shuffle(examples)
            for inp, out in examples:
                if out in fields:
                    out_str = out if isinstance(out, str) else ", ".join(out)
                    prompt_str += f" {self.EXAMPLE_TOKEN} {inp} {self.OUTPUT_TOKEN} {out_str}"

        tokens = ["(", self.P_TOKEN, prompt_str, "("]
        for field_name in fields:
            tokens.extend([child_prefix, field_name])
        tokens.extend([")", ")"])

        return tokens

    def _build_outputs(
        self,
        processed: Dict,
        schema: Dict,
        ctx: _GoldContext,
        *,
        build_targets: Optional[bool] = False,
    ) -> List[Dict]:
        """Build output labels for each schema.

        ``build_targets=None`` builds classification gold only where
        ``true_label`` is present.
        """
        results = []

        for schema_tokens, task_type, struct_label in zip(
            processed["schemas"], processed["task_types"], processed["structure_labels"]
        ):
            if task_type != "classifications":
                count, spans = struct_label
                transformed = []

                for span in spans:
                    # Event string gold names a surface, not an occurrence. Each
                    # listed trigger keeps one span: nearest a uniquely placed
                    # argument, else the first match. Arguments then resolve
                    # nearest that trigger, as before.
                    anchor = None
                    resolved_triggers = None
                    if task_type == "events" and span and isinstance(span[0], list):
                        arg_starts = self._unique_event_argument_starts(span, ctx)
                        resolved_triggers = []
                        trig_positions: List[Tuple[int, int]] = []
                        for sub in span[0]:
                            if isinstance(sub, list):
                                for member in sub:
                                    got = self._resolve_event_trigger_gold(
                                        member, ctx, arg_starts
                                    )
                                    resolved_triggers.extend(got)
                                    trig_positions.extend(got)
                            else:
                                got = self._resolve_event_trigger_gold(
                                    sub, ctx, arg_starts
                                )
                                resolved_triggers.extend(got)
                                trig_positions.extend(got)
                        valid_trig = [p for p in trig_positions if p[0] >= 0]
                        if valid_trig:
                            anchor = valid_trig[0][0]
                    positions = []
                    for field_idx, element in enumerate(span):
                        if field_idx == 0 and resolved_triggers is not None:
                            positions.append(resolved_triggers)
                            continue
                        if isinstance(element, list):
                            nested = []
                            for sub in element:
                                if task_type == "events" and field_idx > 0 and isinstance(sub, list):
                                    grp = []
                                    for member in sub:
                                        grp.extend(self._resolve_gold(member, ctx, anchor=anchor))
                                    nested.append(grp)
                                elif task_type == "events" and field_idx > 0:
                                    nested.append(self._resolve_gold(sub, ctx, anchor=anchor))
                                else:
                                    nested.extend(self._resolve_gold(sub, ctx))
                            positions.append(nested)
                        else:
                            positions.append(self._resolve_gold(element, ctx))
                    transformed.append(positions)

                results.append(
                    {
                        "task_type": task_type,
                        "schema_tokens": schema_tokens,
                        "output": [count, transformed],
                    }
                )
            else:
                cls_item = next(
                    (
                        c
                        for c in schema["classifications"]
                        if schema_tokens[2].startswith(c["task"])
                    ),
                    None,
                )
                if cls_item is None:
                    raise ValueError(f"Missing classification for: {schema_tokens[2]}")

                label_names = cls_item["labels"]
                has_gold = "true_label" in cls_item
                if build_targets is False or (build_targets is None and not has_gold):
                    bool_labels = [0] * len(label_names)
                else:
                    if not has_gold:
                        raise SchemaError(
                            f"classification task {cls_item.get('task')!r} is missing true_label"
                        )
                    true_label = cls_item["true_label"]
                    if not isinstance(true_label, list):
                        true_label = [true_label]
                    bool_labels = [1 if name in true_label else 0 for name in label_names]
                results.append(
                    {"task_type": task_type, "schema_tokens": schema_tokens, "output": bool_labels}
                )

        return results

    def _typed_spans(self, batch) -> tuple:
        """Word spans that carry a gold entity TYPE, one dict per batch item.

        ``{(start, end): (type, ...)}``, half-open to match ``BoundaryProposals.indices``.
        Feeds the typed-margin mask, which needs a candidate span's entity type to decide
        whether the role-type map allows it.

        THIS MUST LIVE ON THE PROCESSOR, because aligning a surface to word positions needs
        the SAME tokenizer the text went through -- ``_tokenize_text`` plus ``_find_sublist``,
        exactly what the gold mention path uses. Measured on 40 documents each: casie 99.6%
        of surfaces align, cmnee 99.8% (char splitter), duee 100%. A hand-rolled
        reconstruction that did not reuse the tokenizer managed 1.5%.

        ``entity_types`` is written INSIDE the schema by tools/data/merge_entity_types.py and
        is a TYPING SIGNAL, never supervision -- the purchased gold is not exhaustive, so an
        absent surface means unknown, not "not an entity".
        """
        out = []
        for i, schema in enumerate(batch.original_schemas):
            spans = {}
            types_map = schema.get("entity_types") if isinstance(schema, dict) else None
            if types_map:
                words = batch.text_tokens[i]
                for surface, types in types_map.items():
                    if not types:
                        continue
                    for start, end_inclusive in self._find_sublist(
                        self._tokenize_text(surface), words
                    ):
                        if start >= 0:
                            spans[(start, end_inclusive + 1)] = tuple(types)
            out.append(spans)
        return tuple(out)

    def _unique_event_argument_starts(
        self, span: List[Any], ctx: _GoldContext
    ) -> List[int]:
        """Token starts of event arguments that match exactly one occurrence."""
        starts: List[int] = []
        for element in span[1:]:
            items = element if isinstance(element, list) else [element]
            for sub in items:
                members = sub if isinstance(sub, list) else [sub]
                for member in members:
                    matches = [
                        m for m in self._resolve_gold(member, ctx) if m[0] >= 0
                    ]
                    if len(matches) == 1:
                        starts.append(matches[0][0])
        return starts

    def _resolve_event_trigger_gold(
        self, value: Any, ctx: _GoldContext, arg_starts: List[int]
    ) -> List[Tuple[int, int]]:
        """One span per listed trigger. Offset gold already names the occurrence."""
        matches = self._resolve_gold(value, ctx)
        valid = [m for m in matches if m[0] >= 0]
        if isinstance(value, SurfaceSpan) or len(valid) <= 1:
            return matches
        if arg_starts:
            chosen = min(
                valid,
                key=lambda m: min(abs(m[0] - start) for start in arg_starts),
            )
        else:
            chosen = valid[0]
            _note_event_trigger_first_match()
        return [chosen]

    def _resolve_gold(
        self, value: Any, ctx: _GoldContext, *, anchor: Optional[int] = None
    ) -> List[Tuple[int, int]]:
        if isinstance(value, SurfaceSpan):
            return [self._resolve_span(value, ctx)]
        text = str(value)
        if text.startswith("[selection]"):
            # Use case-insensitive matching for choice fields
            return self._find_sublist(
                [text[11:]], ctx.text_tokens[: ctx.len_prefix], case_insensitive=True
            )
        matches = self._find_sublist(self._tokenize_text(text), ctx.text_tokens)
        if anchor is not None and len(matches) > 1:
            # String gold names a surface, not an occurrence: supervising EVERY
            # occurrence teaches the same argument at places the annotator never
            # meant. Keep the occurrence nearest the event's trigger, as the
            # event-span builder documents. Offset gold never reaches here.
            valid = [m for m in matches if m[0] >= 0]
            if valid:
                return [min(valid, key=lambda m: abs(m[0] - anchor))]
        return matches

    def _resolve_span(self, value: SurfaceSpan, ctx: _GoldContext) -> Tuple[int, int]:
        if value.end > len(ctx.text):
            raise ValueError(
                f"gold span [{value.start}, {value.end}) is outside text "
                f"of length {len(ctx.text)}"
            )
        covered = ctx.text[value.start : value.end]
        if covered != value.text:
            raise ValueError(
                f"gold span [{value.start}, {value.end}) covers {covered!r}, "
                f"not {value.text!r}"
            )
        if ctx.char_limit is not None and value.start >= ctx.char_limit:
            return (-1, -1)
        token_start, token_end = char_span_to_word_boundaries(
            value.start, value.end, ctx.start_idx_map, ctx.end_idx_map
        )
        # Require exact word-boundary alignment so a partial-word span (e.g.
        # "Texas" inside "TexasA") is skipped instead of widened onto the full
        # token. If max_len drops whole trailing tokens, keep a span that starts
        # on a word boundary and runs past the truncation cut.
        start_exact = ctx.start_idx_map[token_start] == value.start
        end_exact = ctx.end_idx_map[token_end - 1] == value.end
        cut = ctx.char_limit is not None and value.end > ctx.char_limit
        if not start_exact or not (end_exact or cut):
            return (-1, -1)
        # mirrors word_offsets on the decode side: maps are unprefixed, tokens are not
        return token_start + ctx.len_prefix, token_end - 1 + ctx.len_prefix

    def _find_sublist(
        self, sub: List[str], lst: List[str], case_insensitive: bool = False
    ) -> List[Tuple[int, int]]:
        """Find all occurrences of sublist in list.

        Args:
            sub: Sublist to search for
            lst: List to search in
            case_insensitive: If True, use case-insensitive matching
        """
        if not sub or all(t == "" for t in sub):
            return [(-1, -1)]

        sub_len = len(sub)

        if case_insensitive:
            sub_lower = [s.lower() for s in sub]
            matches = [
                (i, i + sub_len - 1)
                for i in range(len(lst) - sub_len + 1)
                if [t.lower() for t in lst[i : i + sub_len]] == sub_lower
            ]
        else:
            matches = [
                (i, i + sub_len - 1)
                for i in range(len(lst) - sub_len + 1)
                if lst[i : i + sub_len] == sub
            ]
        return matches or [(-1, -1)]

    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words."""
        return [tok for tok, _, _ in self.word_splitter(text, lower=True)]

    # =========================================================================
    # Public API: Pre-flight Alignment Check
    # =========================================================================

    def find_unalignable_entities(
        self, text: str, entities: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Check which listed entity values fail to token-align in ``text``.

        Training requires each listed entity value to be found as an exact,
        contiguous run of *tokens* (not merely a character substring) inside
        the tokenized text -- ``self.word_splitter``'s hyphen/underscore
        continuation rule (see ``WhitespaceTokenSplitter``) means a value can
        be a real character substring of ``text`` yet still fail this check,
        e.g. ``"ABS"`` inside ``"...LEDRemote-ABS-BES3-MY2023.png..."``: the
        tokenizer merges that whole hyphen-joined run into one token, so a
        standalone-token search for ``"abs"`` finds nothing there.

        Call this on a single ``(text, schema)`` example *before* submitting
        it to ``collate_fn_train``, to self-diagnose annotations that would
        otherwise surface only as a batch-relative ``ValueError`` deep inside
        collation. It reuses the exact tokenizer (``self.word_splitter``) and
        sublist search (``self._find_sublist``) that ``collate_fn_train`` uses
        to build gold targets, so it can never drift from actual training
        behavior -- a value reported here as alignable is guaranteed to align
        during training, and vice versa.

        Args:
            text: The example's raw text, exactly as it will be passed to
                ``collate_fn_train``/``collate_fn_inference`` (trailing
                sentence punctuation is normalized internally, matching what
                collation does).
            entities: The example's ``schema["entities"]`` mapping: entity
                type name -> a single literal listed value (``str``), or a
                list of literal listed values for that type.

        Returns:
            A list of dicts, one per listed value that fails to token-align,
            each with keys ``"entity_type"``, ``"value"``, and
            ``"value_index"`` (the value's position within that type's list,
            or ``None`` when the type's value was a single ``str`` rather
            than a list). An empty list means every listed value aligns.

        Example:
            >>> transformer = SchemaTransformer(model_name="...")
            >>> transformer.find_unalignable_entities(
            ...     "See IMG Bosch-eBike-LEDRemote-ABS-BES3-MY2023.png for wiring.",
            ...     {"PartCode": "ABS"},
            ... )
            [{'entity_type': 'PartCode', 'value': 'ABS', 'value_index': None}]
        """
        text_tokens = self._tokenize_text(self._normalize_text(text))
        unalignable: List[Dict[str, Any]] = []
        for entity_type, raw_value in entities.items():
            is_list = isinstance(raw_value, list)
            values = raw_value if is_list else [raw_value]
            for index, value in enumerate(values):
                if value is None or str(value) == "":
                    continue
                if str(value).startswith("[selection]"):
                    # Choice-field selections align against the classification
                    # prefix tokens, not document text; out of scope here.
                    continue
                matches = self._find_sublist(self._tokenize_text(str(value)), text_tokens)
                if matches == [(-1, -1)]:
                    unalignable.append(
                        {
                            "entity_type": entity_type,
                            "value": value,
                            "value_index": index if is_list else None,
                        }
                    )
        return unalignable

    # =========================================================================
    # Internal: Input Formatting
    # =========================================================================

    def _format_input_with_mapping(
        self, schema_tokens_list: List[List[str]], text_tokens: List[str]
    ) -> Dict[str, Any]:
        """Format input and create token mappings."""
        # Build combined tokens
        combined = []
        for struct in schema_tokens_list:
            combined.extend(struct)
            combined.append(self.SEP_STRUCT)
        if combined:
            combined.pop()
        combined.append(self.SEP_TEXT)
        combined.extend(text_tokens)

        # Route only the structural marker slots in each schema. Prompt text,
        # label descriptions, and few-shot examples may themselves tokenize to
        # special-token IDs; treating those as child markers creates more
        # classification logits than labels.
        schema_marker_orig_indices = set()
        offset = 0
        for struct in schema_tokens_list:
            if len(struct) > 1:
                schema_marker_orig_indices.add(offset + 1)  # [P]
            schema_marker_orig_indices.update(
                offset + index for index in range(4, len(struct) - 2, 2)
            )
            offset += len(struct) + 1  # Schema tokens plus [SEP_STRUCT].

        # Build subword list, mappings, and routing indices
        subwords = []
        mappings = []
        text_word_first_positions = []
        schema_special_positions = [[] for _ in range(len(schema_tokens_list))]

        num_schemas = len(schema_tokens_list)
        text_schema_idx = num_schemas
        current_schema = 0
        found_sep = False
        last_text_orig = None

        for orig_idx, token in enumerate(combined):
            if token == self.SEP_TEXT:
                seg_type = "sep"
                schema_idx = text_schema_idx
                found_sep = True
            elif not found_sep:
                seg_type = "schema"
                schema_idx = current_schema
                if token == self.SEP_STRUCT:
                    current_schema += 1
            else:
                seg_type = "text"
                schema_idx = text_schema_idx

            subword_pos = len(subwords)

            # OPT-6: cached tokenizations — special-token/punct seeds first, then the
            # bounded LRU for everything else (collapses the ~99% repeated per-word
            # tokenize() calls; byte-exact since tokenize() is deterministic).
            if token in self._token_cache:
                sub_tokens = self._token_cache[token]
            else:
                sub_tokens = self._tokenize_cached(token)
            subwords.extend(sub_tokens)
            mappings.extend([(seg_type, orig_idx, schema_idx)] * len(sub_tokens))

            # Track routing indices
            if seg_type == "text" and orig_idx != last_text_orig:
                # New text word. Record the position of its first subword. A word
                # that tokenizes to *nothing* would otherwise be dropped here
                # while char-offset mappings keep a row for it, shifting the
                # embedding<->word alignment (which ``word_offsets``' ``max(...,0)``
                # clamp cannot repair). Keep a placeholder row at the current
                # subword boundary so positions stay 1:1 with words, and warn.
                last_text_orig = orig_idx
                if not sub_tokens:
                    logger.warning(
                        "text word %r (index %d) produced no subwords; inserting "
                        "a placeholder to preserve word/embedding alignment",
                        token,
                        orig_idx,
                    )
                text_word_first_positions.append(subword_pos)
            elif seg_type == "schema":
                # Track special token positions for schema embeddings
                if orig_idx in schema_marker_orig_indices:
                    schema_special_positions[schema_idx].append(subword_pos)

        input_ids = self.tokenizer.convert_tokens_to_ids(subwords)

        return {
            "input_ids": input_ids,
            "mapped_indices": mappings,
            "subword_list": subwords,
            "text_word_first_positions": text_word_first_positions,
            "schema_special_positions": schema_special_positions,
        }

    # =========================================================================
    # Embedding Extraction (Called by Model)
    # =========================================================================

    def extract_embeddings_from_batch(
        self, token_embeddings: torch.Tensor, input_ids: torch.Tensor, batch: PreprocessedBatch
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        """
        Extract token and schema embeddings from encoded batch.

        Uses a fast path with precomputed gather indices when available
        (for "first" pooling mode). Falls back to the loop-based path
        for "mean"/"max" pooling or when indices are not precomputed.

        Args:
            token_embeddings: (batch, seq_len, hidden) from encoder
            input_ids: (batch, seq_len) input token IDs
            batch: PreprocessedBatch with metadata

        Returns:
            - all_token_embs: List of (text_len, hidden) per sample
            - all_schema_embs: List of schema embeddings per sample
        """
        if (
            self.token_pooling == "first"
            and batch.text_word_indices is not None
            and batch.schema_special_indices is not None
        ):
            return self._extract_embeddings_fast(token_embeddings, batch)
        return self._extract_embeddings_loop(token_embeddings, input_ids, batch)

    def _extract_embeddings_fast(
        self, token_embeddings: torch.Tensor, batch: PreprocessedBatch
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        """Fast path: use precomputed gather indices (first pooling only)."""
        batch_size = len(batch)
        hidden = token_embeddings.shape[-1]
        seq_len = token_embeddings.shape[1]
        device = token_embeddings.device

        # Single batched gather for all text words across the entire batch.
        if batch.text_word_indices.shape[1] > 0 and seq_len > 0:
            word_indices = (
                batch.text_word_indices
                if batch.text_word_indices.device == device
                else batch.text_word_indices.to(device)
            )
            safe_idx = word_indices.clamp(0, seq_len - 1)
            gathered_words = token_embeddings.gather(
                1, safe_idx.unsqueeze(-1).expand(-1, -1, hidden)
            )
            all_token_embs = [
                gathered_words[i, : batch.text_word_counts[i]]
                if batch.text_word_counts[i] > 0
                else torch.empty(0, hidden, device=device, dtype=token_embeddings.dtype)
                for i in range(batch_size)
            ]
        else:
            all_token_embs = [
                torch.empty(0, hidden, device=device, dtype=token_embeddings.dtype)
                for _ in range(batch_size)
            ]

        # Schema embeddings: zero-copy GPU views without host-to-device index transfers.
        # A fallback record can declare schema_counts without schema_special_positions.
        all_schema_embs = []
        for i in range(batch_size):
            row = batch.schema_special_indices[i]
            schema_embs = []
            for j in range(batch.schema_counts[i]):
                positions = row[j] if j < len(row) else []
                schema_embs.append([token_embeddings[i, pos] for pos in positions])
            all_schema_embs.append(schema_embs)

        return all_token_embs, all_schema_embs

    def _extract_embeddings_loop(
        self, token_embeddings: torch.Tensor, input_ids: torch.Tensor, batch: PreprocessedBatch
    ) -> Tuple[List[torch.Tensor], List[List[torch.Tensor]]]:
        """Loop-based path for mean/max pooling or missing indices."""
        all_token_embs = []
        all_schema_embs = []

        # OPT-1: Use pre-computed special token IDs instead of string comparison
        special_ids = self._special_ids
        precomputed_schema = batch.schema_special_indices

        for i in range(len(batch)):
            seq_len = batch.original_lengths[i]
            embs = token_embeddings[i, :seq_len, :]
            ids = input_ids[i, :seq_len].tolist()
            mappings = batch.mapped_indices[i][:seq_len]
            num_schemas = batch.schema_counts[i]

            if precomputed_schema is not None:
                row = precomputed_schema[i]
                schema_embs = [
                    [embs[pos] for pos in (row[s] if s < len(row) else [])]
                    for s in range(num_schemas)
                ]
            else:
                schema_embs = [[] for _ in range(num_schemas)]
            word_embs = []
            bucket = []
            last_orig = None

            for j, tid in enumerate(ids):
                seg_type, orig_idx, schema_idx = mappings[j]
                emb = embs[j]

                if seg_type == "schema":
                    if precomputed_schema is None and tid in special_ids:
                        schema_embs[schema_idx].append(emb)

                elif seg_type == "text":
                    if last_orig is not None and orig_idx != last_orig and bucket:
                        word_embs.append(self._aggregate(bucket))
                        bucket = []
                    bucket.append(emb)
                    last_orig = orig_idx

            if bucket:
                word_embs.append(self._aggregate(bucket))

            all_token_embs.append(
                torch.stack(word_embs)
                if word_embs
                else torch.empty(0, embs.shape[-1], device=embs.device, dtype=embs.dtype)
            )
            all_schema_embs.append(schema_embs)

        return all_token_embs, all_schema_embs

    def _aggregate(self, pieces: List[torch.Tensor]) -> torch.Tensor:
        """Aggregate subword embeddings."""
        # OPT-10: Short-circuit for single subword tokens (common case)
        if len(pieces) == 1:
            return pieces[0]
        if self.token_pooling == "first":
            return pieces[0]
        stack = torch.stack(pieces)
        if self.token_pooling == "mean":
            return stack.mean(dim=0)
        if self.token_pooling == "max":
            return stack.max(dim=0).values
        return pieces[0]
