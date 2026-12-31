"""Boundary architecture model and trainable head bundle.

``BoundaryHead`` is the architecture-neutral trainable core: it turns token
states + query states into boundary marginals, sparse candidate proposals,
reranked pair logits, and (given targets) the weighted component losses. It is
deliberately decoupled from the encoder/tokenizer so it can be unit-overfit on
synthetic states (see ``tests/models/boundary/test_overfit_head.py``).

``BoundaryExtractorModel`` wraps a shared transformer encoder + classification
head around ``BoundaryHead`` and provides architecture-stamped serialization.
Half-open ``[start, end)`` coordinates throughout; there is no width axis.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import math
import os
import tempfile
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig

if TYPE_CHECKING:
    from peft import PeftModel

from gliner2.configuration import BoundaryHeadSettings, ExtractorConfig
from gliner2.layers import create_mlp
from gliner2.models.base import (
    BaseExtractorModel,
    EncodedBatch,
    load_extractor_tokenizer,
)
from gliner2.processing.word_splitter import configured_word_splitter
from gliner2.models.loading import (
    apply_post_load_options,
    can_use_meta_init,
    checkpoint_file,
    load_checkpoint_state_dict,
    materialize_meta_buffers,
    tokenizer_load_target,
    pop_attention_backend,
    pop_disentangled_flash_options,
    reconcile_encoder_embeddings,
    resolve_safetensors_device,
    split_load_kwargs,
)
from gliner2.models.boundary.mention_link import MentionLink, batch_loss
from gliner2.models.boundary.encoding import BoundaryEncoder, BoundaryEncoding
from gliner2.models.boundary.constants import MASK_LOGIT
from gliner2.models.boundary.heads import BoundaryMarginals, BoundaryQueryHead
from gliner2.models.boundary.losses import (
    asymmetric_focal_loss,
    balanced_multilabel_bce,
    apply_guide_veto,
    build_candidate_labels,
    candidate_pair_loss,
    inside_consistency_loss,
    proposal_listwise_loss,
    reranker_listwise_loss,
    marginal_pair_consistency_loss,
    abstention_loss,
    count_log_rate_loss,
    select_hard_negative_candidates,
)
from gliner2.models.boundary.guide import (
    build_sparse_guide,
    densify_guide,
    note_vetoes,
)
from gliner2.models.boundary.proposal import (
    BoundaryProposals,
    ProposalSettings,
    SparseBoundaryProposer,
)
from gliner2.models.boundary.indexing import gather_rows
from gliner2.models.boundary.scoring import SparseBoundaryPairScorer, gather_boundary_states
from gliner2.models.boundary.pool import (
    DocumentCandidatePool,
    PooledCandidates,
    SharedPoolScorer,
)
from gliner2.models.boundary.targets_device import dense_targets_from_pairs
from gliner2.models.boundary.validation import (
    safe_relation_indices,
    validate_candidate_indices,
    validate_masked_spans,
)
from gliner2.models.boundary.flipped_gate import build_activation
from gliner2.models.boundary.relations import append_gold_pairs, note_relation_gold
from gliner2.models.boundary.relations import (
    RelationProposalSettings,
    RelationTypeSpec,
    SparseRelationScorer,
    TypedRelationPairGenerator,
)
from gliner2.models.base import QueryLayout, QuerySpec
from gliner2.models.outputs import CandidateTensorBatch, ExtractorOutput
from gliner2.processing.targets import (
    MentionTarget,
    PaddedTargetBatch,
    TargetCapacityError,
    TargetGraph,
    pad_target_graphs,
)
from gliner2.utils.device_errors import is_fatal_device_error



#: Canonical order for the per-task loss buckets. Fixed so a metric key means the
#: same thing across runs; unknown/padded queries get -1 and are dropped.
TASK_TYPES = ("entities", "relations", "events", "json_structures")
DEFAULT_LOSS_WEIGHTS = {"start": 1.0, "end": 1.0, "pair": 1.0, "inside": 0.5}


def route_proposals(event_queries: torch.BoolTensor, event: BoundaryProposals, shared: BoundaryProposals) -> BoundaryProposals:
    """Per query, the EVENT proposer's candidates where `event_queries` [B, Q] is True, the shared proposer's elsewhere.
    Both proposers share one configuration, so every [B, Q, C, ...] field has the same shape."""
    def pick(e, s):
        if e is None or s is None:
            return s
        return torch.where(event_queries.view(*event_queries.shape, *([1] * (s.dim() - 2))), e, s)

    return dataclasses.replace(shared, **{f: pick(getattr(event, f), getattr(shared, f)) for f in (
        "indices", "logits", "valid_mask", "gold_mask", "compat_logits", "score_start_states", "score_end_states")})
logger = logging.getLogger(__name__)


def _finite_loss_term(value: torch.Tensor) -> torch.Tensor:
    """Discard non-finite scalar loss contributions without poisoning training."""
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)


def _pad_states(
    sequences: List[torch.Tensor],
    hidden_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.BoolTensor]:
    """Pad ``[N_i, H]`` sequences and return their validity mask."""
    batch = len(sequences)
    if batch == 0 or all(sequence.shape[0] == 0 for sequence in sequences):
        return (
            torch.zeros(batch, 0, hidden_size, device=device, dtype=dtype),
            torch.zeros(batch, 0, device=device, dtype=torch.bool),
        )
    padded = pad_sequence(sequences, batch_first=True)
    lengths = torch.tensor(
        [sequence.shape[0] for sequence in sequences],
        dtype=torch.long,
        device=device,
    )
    mask = torch.arange(padded.shape[1], device=device).unsqueeze(0) < lengths.unsqueeze(1)
    return padded, mask


def proposal_settings_from_head(settings: BoundaryHeadSettings) -> ProposalSettings:
    """Map validated ``BoundaryHeadSettings`` to runtime ``ProposalSettings``."""
    return ProposalSettings(
        start_top_k=settings.start_top_k,
        end_top_k=settings.end_top_k,
        ends_per_start=settings.ends_per_start,
        starts_per_end=settings.starts_per_end,
        candidate_budget=settings.candidate_budget,
        training_candidate_budget=settings.training_candidate_budget,
        max_gold_per_query=settings.max_gold_per_query,
        end_block_size=settings.end_block_size,
        bidirectional=settings.bidirectional_proposals,
        export_mode=settings.export_mode,
        vectorized_pair_elements=settings.vectorized_pair_elements,
        enable_rotary_endpoints=settings.enable_rotary_endpoints,
        rotary_base=settings.rotary_base,
        boundary_top_k_alpha=settings.boundary_top_k_alpha,
        boundary_top_k_max=settings.boundary_top_k_max,
        boundary_top_k_bucket=settings.boundary_top_k_bucket,
        max_span_width=(
            settings.proposal_max_span_width
            if settings.proposal_max_span_width is not None
            else settings.max_span_width
        ),
    )


def resync_derived_settings(model, settings: BoundaryHeadSettings) -> int:
    """Push a rebuilt ``BoundaryHeadSettings`` into the settings DERIVED from it.

    `__init__` builds `ProposalSettings` once (``proposal_settings_from_head`` above), and
    the proposer's forward re-reads its own frozen copy. So assigning
    ``model.boundary_settings`` after ``from_pretrained`` updates the head and leaves the
    PROPOSER on the values it was constructed with -- an override that validates, prints,
    and changes nothing. Measured 2026-09-29: `candidate_budget` and `start_top_k` overrides
    were decorative for exactly this reason.

    Returns how many proposers were resynced, so a caller can refuse rather than assume.
    """
    fresh = proposal_settings_from_head(settings)
    n = 0
    for module in model.modules():
        current = getattr(module, "settings", None)
        # TYPE, not duck-typing: BoundaryHeadSettings ALSO carries `candidate_budget`, so a
        # hasattr check matches the head's own settings and rebuilding it with
        # ProposalSettings fields raises on the first unexpected keyword.
        if type(current) is not ProposalSettings:
            continue
        module.settings = fresh
        n += 1
    head = getattr(model, "boundary_head", None)
    pool_builder = getattr(head, "shared_pool_builder", None)
    if pool_builder is not None and hasattr(pool_builder, "max_span_width"):
        pool_builder.max_span_width = fresh.max_span_width
    decoder = getattr(model, "record_decoder", None)
    if decoder is not None and hasattr(decoder, "max_field_tokens"):
        decoder.max_field_tokens = settings.record_field_max_tokens
    if decoder is not None and hasattr(decoder, "field_min_pair_logit"):
        floor = float(settings.record_field_min_pair_logit)
        if floor > float("-inf"):
            decoder.field_min_pair_logit = floor
    if decoder is not None and hasattr(decoder, "seed_roles_from_entities"):
        decoder.seed_roles_from_entities = bool(settings.record_role_seed_from_entities)
        decoder.role_entity_seed_min_logit = float(settings.record_role_entity_seed_min_logit)
        decoder.role_entity_seed_top_k = int(settings.record_role_entity_seed_top_k)
    return n


def _typed_margin_mask(
    indices: torch.LongTensor,
    allowed_bits: Optional[torch.Tensor],
    span_table: Optional[torch.Tensor],
) -> Optional[torch.BoolTensor]:
    """``[B, Q, C]`` True where the role-type map DISALLOWS this candidate for this query.

    Three conditions must all hold, and each one is a deliberate abstention:

    * the query is CONSTRAINED (``allowed_bits != 0``) -- the map has an opinion about this
      (event_type, role) at all;
    * the candidate has a KNOWN entity type (``span_bits != 0``) -- its exact word span
      carries gold typing. An untyped span is unknown, not wrong, and is left alone;
    * NONE of its types are allowed (``span_bits & allowed_bits == 0``) -- a span carrying
      several types survives if any one of them is permitted.

    The loop runs over TYPED SPANS, not candidates: a document carries ~10-40 of them against
    hundreds of candidates, so this is the cheap axis.
    """
    if allowed_bits is None or span_table is None:
        return None
    n_batch, n_query, n_cand, _ = indices.shape
    span_bits = indices.new_zeros((n_batch, n_query, n_cand))
    starts, ends = indices[..., 0], indices[..., 1]
    for b in range(n_batch):
        rows = span_table[b]
        for start, end, bits in rows[rows[:, 0] >= 0].tolist():
            hit = (starts[b] == start) & (ends[b] == end)
            if bool(hit.any()):
                span_bits[b] = torch.where(
                    hit, span_bits[b] | int(bits), span_bits[b]
                )
    wanted = allowed_bits.unsqueeze(-1)
    return (wanted != 0) & (span_bits != 0) & ((span_bits & wanted) == 0)


class BoundaryHead(nn.Module):
    """Composable boundary head: encoding, marginals, proposal, scoring, losses."""

    def __init__(
        self,
        hidden_size: int,
        settings: BoundaryHeadSettings,
        query_dim: Optional[int] = None,
        loss_weights: Optional[Dict[str, float]] = None,
        hard_negatives_per_positive: Optional[int] = None,
        minimum_hard_negatives: Optional[int] = None,
        build_candidate_states: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.settings = settings
        self.query_dim = query_dim if query_dim is not None else hidden_size
        self.loss_weights = dict(loss_weights or DEFAULT_LOSS_WEIGHTS)
        self.hard_negatives_per_positive = (
            settings.hard_negatives_per_positive
            if hard_negatives_per_positive is None else hard_negatives_per_positive
        )
        self.minimum_hard_negatives = (
            settings.minimum_hard_negatives
            if minimum_hard_negatives is None else minimum_hard_negatives
        )
        self.collect_diagnostics = False
        self._gold_injection_prob = 1.0
        self._consistency_scale = 1.0
        self._soft_iou_scale = 1.0

        d = settings.boundary_dim
        # Candidate contextual states for the record head (endpoint-derived);
        # only built when records are enabled so legacy state dicts are unchanged.
        self.candidate_encoder = (
            nn.Linear(2 * d, hidden_size) if build_candidate_states else None
        )
        self.boundary_encoder = BoundaryEncoder(
            hidden_size,
            d,
            settings.dropout,
            settings.boundary_refinement_layers,
            settings.boundary_ffn_multiplier,
            settings.boundary_attention_layers,
            settings.boundary_attention_heads,
            settings.boundary_attention_window,
        )
        self.boundary_query_head = BoundaryQueryHead(
            hidden_size, d, self.query_dim, settings.dropout
        )
        self.boundary_proposer = SparseBoundaryProposer(
            d, self.query_dim, proposal_settings_from_head(settings)
        )
        self.pair_scorer = SparseBoundaryPairScorer(
            d, self.query_dim, settings.pair_dim,
            use_inside_evidence=settings.use_inside_evidence,
            dropout=settings.dropout,
            enable_span_content=settings.enable_span_content,
            content_dim=settings.content_dim,
            content_soft_max_pool=settings.content_soft_max_pool,
            enable_rotary_endpoints=settings.enable_rotary_endpoints,
            rotary_base=settings.rotary_base,
            query_conditioned_inside_weight=settings.query_conditioned_inside_weight,
            endpoint_difference_features=settings.endpoint_difference_features,
            reranker_endpoint_compat=settings.reranker_endpoint_compat,
            multihead_pair_compat_heads=settings.multihead_pair_compat_heads,
            content_hidden_size=hidden_size,
        )
        # separate_event_scorer: EXACT copies of the shared pair (deepcopy draws no random numbers, so every module
        # built after this initialises as it would without the flag). Event queries route here (forward).
        self.event_proposer = copy.deepcopy(self.boundary_proposer) if settings.separate_event_scorer else None
        self.event_pair_scorer = copy.deepcopy(self.pair_scorer) if settings.separate_event_scorer else None
        self.use_inside_evidence = settings.use_inside_evidence
        auxiliary_rng_state = torch.random.get_rng_state()
        self.null_projection = (
            nn.Linear(self.query_dim, 1) if settings.enable_abstention else None
        )
        if self.null_projection is not None:
            nn.init.zeros_(self.null_projection.weight)
            nn.init.zeros_(self.null_projection.bias)
        self.count_head = (
            nn.Linear(self.query_dim, 1) if settings.enable_count_head else None
        )
        if self.count_head is not None:
            nn.init.zeros_(self.count_head.weight)
            nn.init.zeros_(self.count_head.bias)
        torch.random.set_rng_state(auxiliary_rng_state)
        # Shared-pool parameters are present for checkpoint transparency even
        # while the default per-query path is selected. Preserve the caller's
        # RNG stream so flag-off forward numerics remain exactly unchanged.
        shared_rng_state = torch.random.get_rng_state()
        self.shared_pool_builder = DocumentCandidatePool(
            d,
            pool_boundary_top_k=settings.pool_boundary_top_k,
            pool_size=settings.pool_size,
            min_pool_per_query=settings.min_pool_per_query,
            max_span_width=(
                settings.proposal_max_span_width
                if settings.proposal_max_span_width is not None
                else settings.max_span_width
            ),
        )
        self.shared_pool_scorer = SharedPoolScorer(
            d,
            self.query_dim,
            settings.pair_dim,
            dropout=settings.dropout,
            candidate_attention_layers=settings.candidate_attention_layers,
            candidate_attention_heads=settings.candidate_attention_heads,
            query_attention_layers=settings.query_attention_layers,
            enable_span_content=settings.enable_span_content,
            content_dim=settings.content_dim,
            content_soft_max_pool=settings.content_soft_max_pool,
            text_hidden_size=hidden_size,
        )
        torch.random.set_rng_state(shared_rng_state)
        self._sync_candidate_pool_grad()
        if settings.span_residual_zero_init:
            self._zero_span_residuals()

    def _sync_candidate_pool_grad(self) -> None:
        """Train shared_pool_* only when candidate_pool == 'shared'.

        The modules stay in state_dict and named_parameters under per_query for
        checkpoint compatibility, without sitting in the optimizer with None grads.
        """
        use_shared = self.settings.candidate_pool == "shared"
        self.shared_pool_builder.requires_grad_(use_shared)
        self.shared_pool_scorer.requires_grad_(use_shared)

    def _zero_span_residuals(self) -> None:
        """Start the post-eb21 span terms at the eb21 pair logit.

        Additive projections output 0, the query-conditioned inside weight outputs 1,
        and each boundary-attention block is a residual pass-through. Applied after
        construction, so the initialization stream of every other parameter is unchanged.
        """
        scorers = [self.pair_scorer]
        if self.event_pair_scorer is not None:
            scorers.append(self.event_pair_scorer)
        for scorer in scorers:
            if isinstance(scorer.inside_weight, nn.Linear):
                nn.init.zeros_(scorer.inside_weight.weight)
                nn.init.ones_(scorer.inside_weight.bias)
            for layer in (
                scorer.endpoint_difference_projection,
                scorer.content_query_projection,
                scorer.content_bias,
            ):
                if layer is not None:
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
        for block in self.boundary_encoder.attention_blocks:
            nn.init.zeros_(block.output_projection.weight)
            nn.init.zeros_(block.output_projection.bias)

    def set_gold_injection_prob(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"gold_injection_prob must be in [0, 1], got {value}"
            )
        self._gold_injection_prob = float(value)

    def set_consistency_scale(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"consistency scale must be in [0, 1], got {value}")
        self._consistency_scale = float(value)

    def set_soft_iou_scale(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"soft IoU scale must be in [0, 1], got {value}")
        self._soft_iou_scale = float(value)

    def score_explicit_spans(
        self,
        token_states: torch.Tensor,
        text_mask: torch.BoolTensor,
        query_states: torch.Tensor,
        query_mask: torch.BoolTensor,
        indices: torch.LongTensor,
        valid_mask: Optional[torch.BoolTensor] = None,
        *,
        encoding: Optional[BoundaryEncoding] = None,
        marginals: Optional[BoundaryMarginals] = None,
        content_prefix: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        """Score caller-provided half-open spans for every query.

        ``indices`` is ``[B, Q, C, 2]``.  Unlike normal inference, this path
        bypasses sparse proposal selection while retaining the exact proposal
        compatibility prior and pair-reranker computation used by ordinary
        candidates.  It is intended for span-conditioned features such as
        entity attributes and constrained structure fields.  It always scores
        with the SHARED proposer/pair scorer: its callers pass entity, attribute
        and choice queries only, never event queries (separate_event_scorer).
        """
        if indices.dim() != 4 or indices.shape[-1] != 2:
            raise ValueError(
                f"indices must be [B, Q, C, 2], got {tuple(indices.shape)}"
            )
        b, q, _, _ = indices.shape
        if (
            b != token_states.shape[0]
            or b != query_states.shape[0]
            or q != query_states.shape[1]
        ):
            raise ValueError("explicit span batch/query dimensions do not match states")

        text_lengths = text_mask.sum(dim=1).long()
        starts = indices[..., 0]
        ends = indices[..., 1]
        span_limit = (
            self.shared_pool_builder.max_span_width
            if self.settings.candidate_pool == "shared"
            else self.boundary_proposer.settings.max_span_width
        )
        legal = (
            (starts >= 0)
            & (ends > starts)
            & (ends <= text_lengths.view(b, 1, 1))
            & query_mask.unsqueeze(-1)
        )
        if span_limit is not None:
            legal = legal & ((ends - starts) <= span_limit)
        if valid_mask is not None:
            if valid_mask.shape != indices.shape[:-1]:
                raise ValueError(
                    "valid_mask must match indices [B, Q, C], got "
                    f"{tuple(valid_mask.shape)} and {tuple(indices.shape)}"
                )
            legal = legal & valid_mask

        if encoding is None:
            encoding = self.boundary_encoder(token_states, text_mask)
        if marginals is None:
            marginals = self.boundary_query_head(
                encoding.states,
                encoding.mask,
                token_states,
                text_mask,
                query_states,
                query_mask,
            )
        inside_prefix = (
            marginals.inside_prefix if self.use_inside_evidence else None
        )
        if self.settings.candidate_pool == "shared":
            return self._score_explicit_spans_shared(
                encoding,
                marginals,
                inside_prefix,
                text_lengths,
                token_states,
                text_mask,
                query_states,
                query_mask,
                indices,
                legal,
                content_prefix=content_prefix,
            )
        compatibility = self.boundary_proposer.score_explicit_pairs(
            encoding.states, query_states, indices, legal
        )
        proposals = BoundaryProposals(
            indices=indices,
            logits=None,
            valid_mask=legal,
            compat_logits=compatibility,
        )
        return self.pair_scorer(
            encoding.states,
            query_states,
            proposals,
            marginals.start_logits,
            marginals.end_logits,
            inside_prefix,
            text_lengths,
            token_states,
            text_mask,
            inside_prefix_mean=marginals.inside_prefix_mean,
        )

    def _score_explicit_spans_shared(
        self,
        encoding: BoundaryEncoding,
        marginals: BoundaryMarginals,
        inside_prefix: Optional[torch.Tensor],
        text_lengths: torch.LongTensor,
        token_states: torch.Tensor,
        text_mask: torch.BoolTensor,
        query_states: torch.Tensor,
        query_mask: torch.BoolTensor,
        indices: torch.LongTensor,
        legal: torch.BoolTensor,
        *,
        content_prefix: Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        # When candidate/query cross-attention layers are absent, each candidate
        # in SharedPoolScorer is scored strictly independently of all other pool
        # members, so we can score the requested spans directly without building
        # the full document Cartesian pool or running pool deduplication.
        if (
            not self.shared_pool_scorer.candidate_layers
            and not self.shared_pool_scorer.query_layers
        ):
            b, q, c, _ = indices.shape
            n_boundaries = encoding.states.shape[1]
            d = encoding.states.shape[-1]
            shared_across_queries = q == 1 or (
                indices.dim() == 4 and indices.stride(1) == 0
            )
            if shared_across_queries and c <= self.settings.pool_size:
                pool_indices = indices[:, 0]
                pool_mask = legal[:, 0] if q == 1 else legal.any(dim=1)
                safe_s = pool_indices[..., 0].clamp(0, n_boundaries - 1)
                safe_e = pool_indices[..., 1].clamp(0, n_boundaries - 1)
                gs = self.shared_pool_builder.start_projection(
                    gather_rows(encoding.states, safe_s)
                )
                ge = self.shared_pool_builder.end_projection(
                    gather_rows(encoding.states, safe_e)
                )
                compat = (gs * ge).sum(-1) / math.sqrt(d)
                compat = torch.where(pool_mask, compat, torch.zeros_like(compat))
                pooled = PooledCandidates(
                    indices=pool_indices,
                    mask=pool_mask,
                    proposal_logits=None,
                    gold_mask=None,
                    compat_logits=compat,
                )
                logits, _ = self.shared_pool_scorer(
                    encoding.states,
                    query_states,
                    query_mask,
                    pooled,
                    marginals.start_logits,
                    marginals.end_logits,
                    inside_prefix,
                    text_lengths,
                    token_states,
                    text_mask,
                    inside_prefix_mean=marginals.inside_prefix_mean,
                    content_prefix=content_prefix,
                )
                return logits.transpose(1, 2).masked_fill(~legal, MASK_LOGIT)

            if not shared_across_queries and q * c <= self.settings.pool_size:
                pool_indices = indices.reshape(b, q * c, 2)
                pool_mask = legal.reshape(b, q * c)
                safe_s = pool_indices[..., 0].clamp(0, n_boundaries - 1)
                safe_e = pool_indices[..., 1].clamp(0, n_boundaries - 1)
                gs = self.shared_pool_builder.start_projection(
                    gather_rows(encoding.states, safe_s)
                )
                ge = self.shared_pool_builder.end_projection(
                    gather_rows(encoding.states, safe_e)
                )
                compat = (gs * ge).sum(-1) / math.sqrt(d)
                compat = torch.where(pool_mask, compat, torch.zeros_like(compat))
                pooled = PooledCandidates(
                    indices=pool_indices,
                    mask=pool_mask,
                    proposal_logits=None,
                    gold_mask=None,
                    compat_logits=compat,
                )
                logits, _ = self.shared_pool_scorer(
                    encoding.states,
                    query_states,
                    query_mask,
                    pooled,
                    marginals.start_logits,
                    marginals.end_logits,
                    inside_prefix,
                    text_lengths,
                    token_states,
                    text_mask,
                    inside_prefix_mean=marginals.inside_prefix_mean,
                    content_prefix=content_prefix,
                )
                scores = torch.diagonal(
                    logits.view(b, q, c, q), dim1=1, dim2=3
                ).transpose(1, 2)
                return scores.masked_fill(~legal, MASK_LOGIT)

        # pooled spans attend to each other, so score the requested spans inside
        # the pool
        pooled = self.shared_pool_builder(
            encoding.states,
            encoding.mask,
            query_mask,
            marginals.start_logits,
            marginals.end_logits,
            gold_pairs=indices,
            gold_mask=legal,
            gold_injection_prob=1.0,
        )
        logits, _ = self.shared_pool_scorer(
            encoding.states,
            query_states,
            query_mask,
            pooled,
            marginals.start_logits,
            marginals.end_logits,
            inside_prefix,
            text_lengths,
            token_states,
            text_mask,
            inside_prefix_mean=marginals.inside_prefix_mean,
            content_prefix=content_prefix,
        )
        match = (
            (indices.unsqueeze(3) == pooled.indices[:, None, None]).all(-1)
            & pooled.mask[:, None, None]
        )
        if (legal & ~match.any(-1)).any():
            raise ValueError(
                "explicit spans exceed the shared candidate pool "
                f"(pool_size={self.settings.pool_size})"
            )
        position = match.long().argmax(-1)
        scores = logits.transpose(1, 2).gather(2, position)
        return scores.masked_fill(~legal, MASK_LOGIT)

    def forward(
        self,
        token_states: torch.Tensor,        # [B, L, H]
        text_mask: torch.BoolTensor,       # [B, L]
        query_states: torch.Tensor,        # [B, Q, Hq]
        query_mask: torch.BoolTensor,      # [B, Q]
        targets: Optional[PaddedTargetBatch] = None,
        *,
        return_candidates: bool = True,
        gold_injection_prob: Optional[float] = None,
        collect_diagnostics: Optional[bool] = None,
        query_weights: Optional[torch.Tensor] = None,
        query_pos_weights: Optional[torch.Tensor] = None,
        query_task_ids: Optional[torch.Tensor] = None,
        typed_allowed_bits: Optional[torch.Tensor] = None,
        typed_span_table: Optional[torch.Tensor] = None,
        absent_task_ids: Optional[torch.Tensor] = None,
        event_queries: Optional[torch.BoolTensor] = None,
        anchor_query_mask: Optional[torch.BoolTensor] = None,
        need_candidate_states: bool = True,
        intermediates_out: Optional[Dict[str, Any]] = None,
    ) -> ExtractorOutput:
        """`event_queries` [B, Q] (separate_event_scorer only): True where a query is an EVENT query; those
        queries take their proposals and pair logits from the event proposer/scorer. Read by nothing else.
        `anchor_query_mask` [B, Q]: record anchor queries whose gold bypasses the annealed
        injection schedule at `record_anchor_injection_prob` (training only)."""
        b, l, _ = token_states.shape
        text_lengths = text_mask.sum(dim=1).long()

        encoding = self.boundary_encoder(token_states, text_mask)
        marginals = self.boundary_query_head(
            encoding.states, encoding.mask,
            token_states, text_mask,
            query_states, query_mask,
        )
        content_prefix = None
        if (
            intermediates_out is not None
            and self.settings.candidate_pool == "shared"
            and self.shared_pool_scorer.content_pooler is not None
        ):
            content_prefix = self.shared_pool_scorer.content_pooler.build_prefix(
                token_states, text_mask
            )
        if intermediates_out is not None:
            intermediates_out["encoding"] = encoding
            intermediates_out["marginals"] = marginals
            intermediates_out["content_prefix"] = content_prefix

        gold_pairs = None
        gold_mask = None
        if targets is not None:
            gold_pairs = targets.mention_pairs
            gold_mask = targets.mention_mask

        diagnostics = (
            self.collect_diagnostics
            if collect_diagnostics is None else collect_diagnostics
        )
        injection = (
            self._gold_injection_prob
            if gold_injection_prob is None else gold_injection_prob
        )
        if (
            self.training
            and anchor_query_mask is not None
            and float(getattr(self.settings, "record_anchor_injection_prob", 1.0))
            > float(injection)
        ):
            # Anchor queries keep gold at the anchor rate; every other query follows
            # the annealed schedule. Passed as a [B, Q] tensor the samplers broadcast.
            anchor_prob = float(self.settings.record_anchor_injection_prob)
            base = torch.full(
                query_mask.shape, float(injection),
                dtype=torch.float32, device=query_mask.device,
            )
            injection = torch.where(
                anchor_query_mask.to(query_mask.device),
                torch.full_like(base, anchor_prob),
                base,
            )
        inside_prefix = marginals.inside_prefix if self.use_inside_evidence else None
        pooled: Optional[PooledCandidates] = None
        pooled_candidate_states = None
        comparison_stats = None
        comparison_indices = None
        comparison_valid = None
        if self.settings.candidate_pool == "shared":
            pooled = self.shared_pool_builder(
                encoding.states,
                encoding.mask,
                query_mask,
                marginals.start_logits,
                marginals.end_logits,
                gold_pairs=gold_pairs,
                gold_mask=gold_mask,
                gold_injection_prob=injection if self.training else 0.0,
                return_stats=diagnostics,
            )
            pooled_logits, _ = self.shared_pool_scorer(
                encoding.states,
                query_states,
                query_mask,
                pooled,
                marginals.start_logits,
                marginals.end_logits,
                inside_prefix,
                text_lengths,
                token_states,
                text_mask,
                inside_prefix_mean=marginals.inside_prefix_mean,
                content_prefix=content_prefix,
            )
            q = query_states.shape[1]
            c = pooled.indices.shape[1]
            proposals = BoundaryProposals(
                indices=pooled.indices.unsqueeze(1).expand(b, q, c, 2),
                logits=(
                    pooled.proposal_logits.unsqueeze(1).expand(b, q, c)
                    if pooled.proposal_logits is not None else None
                ),
                valid_mask=pooled.mask.unsqueeze(1).expand(b, q, c),
                gold_mask=(
                    pooled.gold_mask.transpose(1, 2)
                    if pooled.gold_mask is not None else None
                ),
                stats=pooled.stats,
                compat_logits=(
                    pooled.compat_logits.unsqueeze(1).expand(b, q, c)
                    if pooled.compat_logits is not None else None
                ),
            )
            pair_logits = pooled_logits.transpose(1, 2)
            if self.candidate_encoder is not None and need_candidate_states:
                ps = gather_rows(encoding.states, pooled.indices[..., 0])
                pe = gather_rows(encoding.states, pooled.indices[..., 1])
                pooled_candidate_states = self.candidate_encoder(
                    torch.cat((ps, pe), -1)
                ).masked_fill(~pooled.mask.unsqueeze(-1), 0.0)
            # Dry-run A/B: the historical proposer is evaluated alongside the
            # shared pool without invoking its reranker.
            if diagnostics:
                comparison_proposals = self.boundary_proposer(
                    encoding.states,
                    encoding.mask,
                    query_states,
                    query_mask,
                    marginals.start_logits,
                    marginals.end_logits,
                    gold_pairs=gold_pairs,
                    gold_mask=gold_mask,
                    return_stats=True,
                    return_proposal_logits=False,
                    gold_injection_prob=0.0,
                )
                comparison_stats = comparison_proposals.stats
                comparison_indices = comparison_proposals.indices
                comparison_valid = comparison_proposals.valid_mask
        else:
            def propose_and_score(proposer, scorer):
                scorer_start_states, scorer_end_states = scorer.project_endpoints(encoding.states)
                props = proposer(
                    encoding.states, encoding.mask,
                    query_states, query_mask,
                    marginals.start_logits, marginals.end_logits,
                    gold_pairs=gold_pairs, gold_mask=gold_mask,
                    return_stats=diagnostics,
                    return_proposal_logits=self.training,
                    gold_injection_prob=injection,
                    scorer_start_states=scorer_start_states,
                    scorer_end_states=scorer_end_states,
                )
                logits = scorer(
                    encoding.states, query_states, props,
                    marginals.start_logits, marginals.end_logits,
                    inside_prefix,
                    text_lengths,
                    token_states,
                    text_mask,
                    inside_prefix_mean=marginals.inside_prefix_mean,
                )
                return props, logits

            proposals, pair_logits = propose_and_score(self.boundary_proposer, self.pair_scorer)
            if self.event_pair_scorer is not None:
                if event_queries is None:
                    raise ValueError("separate_event_scorer is on but the caller passed no event_queries mask")
                event_proposals, event_logits = propose_and_score(self.event_proposer, self.event_pair_scorer)
                proposals = route_proposals(event_queries, event_proposals, proposals)
                pair_logits = torch.where(event_queries.unsqueeze(-1), event_logits, pair_logits)
            if diagnostics:
                comparison_pool = self.shared_pool_builder(
                    encoding.states,
                    encoding.mask,
                    query_mask,
                    marginals.start_logits,
                    marginals.end_logits,
                    gold_pairs=gold_pairs,
                    gold_mask=gold_mask,
                    gold_injection_prob=0.0,
                    return_stats=True,
                )
                comparison_stats = comparison_pool.stats
                comparison_indices = comparison_pool.indices.unsqueeze(1).expand(
                    b, query_states.shape[1], comparison_pool.indices.shape[1], 2
                )
                comparison_valid = comparison_pool.mask.unsqueeze(1).expand(
                    b, query_states.shape[1], comparison_pool.mask.shape[1]
                )
        self._last_proposal_stats = proposals.stats
        null_logits = (
            self.null_projection(query_states).squeeze(-1)
            if self.null_projection is not None else None
        )
        count_log_rates = (
            self.count_head(query_states).squeeze(-1)
            if self.count_head is not None else None
        )

        candidates = None
        if return_candidates:
            candidate_states = pooled_candidate_states
            if (
                self.candidate_encoder is not None
                and need_candidate_states
                and pooled is None
            ):
                starts = proposals.indices[..., 0]
                ends = proposals.indices[..., 1]
                g_start = gather_boundary_states(encoding.states, starts)  # [B,Q,C,d]
                g_end = gather_boundary_states(encoding.states, ends)
                candidate_states = self.candidate_encoder(
                    torch.cat([g_start, g_end], dim=-1)
                )
                candidate_states = candidate_states.masked_fill(
                    ~proposals.valid_mask.unsqueeze(-1), 0.0
                )
            candidates = (
                pooled.to_candidate_batch(
                    pooled_logits, query_mask, candidate_states
                )
                if pooled is not None
                else CandidateTensorBatch(
                    indices=proposals.indices,
                    proposal_logits=proposals.logits,
                    pair_logits=pair_logits,
                    valid_mask=proposals.valid_mask,
                    query_mask=query_mask,
                    candidate_states=candidate_states,
                )
            )

        losses: Optional[Dict[str, torch.Tensor]] = None
        total_loss = None
        if targets is not None:
            losses = self._compute_losses(
                marginals,
                proposals,
                pair_logits,
                targets,
                query_mask,
                encoding.mask,
                text_mask,
                null_logits,
                count_log_rates,
                pooled=pooled,
                pooled_pair_logits=(
                    pooled_logits if pooled is not None else None
                ),
                query_weights=query_weights,
                query_pos_weights=query_pos_weights,
                query_task_ids=query_task_ids,
                absent_task_ids=absent_task_ids,
                typed_margin_mask=_typed_margin_mask(
                    proposals.indices, typed_allowed_bits, typed_span_table
                ),
            )
            total_loss = losses["total_loss"]

        metrics = None
        if proposals.stats is not None:
            stats = proposals.stats
            metrics = {
                "proposal_gold_hit": stats.gold_hit_without_injection,
                "proposal_gold_total": stats.gold_total,
                "start_hit": stats.start_hit,
                "end_hit": stats.end_hit,
                "boundary_total": stats.boundary_total,
                "unique_candidates": stats.unique_candidates,
                "valid_queries": query_mask.sum(),
            }
            if targets is not None:
                same = (
                    proposals.indices.unsqueeze(2)
                    == targets.mention_pairs.unsqueeze(3)
                ).all(-1)
                gold_hit = (
                    same & proposals.valid_mask.unsqueeze(2)
                ).any(-1) & targets.mention_mask
                lengths = (
                    targets.mention_pairs[..., 1]
                    - targets.mention_pairs[..., 0]
                )
                for label, in_bucket in (
                    ("1", lengths == 1),
                    ("2", lengths == 2),
                    ("3_4", (lengths >= 3) & (lengths <= 4)),
                    ("5_8", (lengths >= 5) & (lengths <= 8)),
                    ("9_plus", lengths >= 9),
                ):
                    bucket_gold = in_bucket & targets.mention_mask
                    metrics[f"length_{label}_hit"] = (
                        gold_hit & bucket_gold
                    ).sum()
                    metrics[f"length_{label}_total"] = bucket_gold.sum()
                absent = query_mask & ~targets.mention_mask.any(-1)
                predicted = (
                    (pair_logits > 0) & proposals.valid_mask
                ).any(-1)
                metrics["absent_query_false_positive"] = (
                    predicted & absent
                ).sum()
                metrics["absent_query_total"] = absent.sum()
            metrics = {key: value for key, value in metrics.items() if value is not None}
            if comparison_stats is not None:
                prefix = (
                    "per_query" if self.settings.candidate_pool == "shared"
                    else "shared"
                )
                for key, value in (
                    ("proposal_gold_hit", comparison_stats.gold_hit_without_injection),
                    ("proposal_gold_total", comparison_stats.gold_total),
                    ("start_hit", comparison_stats.start_hit),
                    ("end_hit", comparison_stats.end_hit),
                    ("boundary_total", comparison_stats.boundary_total),
                    ("unique_candidates", comparison_stats.unique_candidates),
                ):
                    if value is not None:
                        metrics[f"{prefix}_{key}"] = value
                if (
                    targets is not None
                    and comparison_indices is not None
                    and comparison_valid is not None
                ):
                    comparison_same = (
                        comparison_indices.unsqueeze(2)
                        == targets.mention_pairs.unsqueeze(3)
                    ).all(-1)
                    comparison_hit = (
                        comparison_same & comparison_valid.unsqueeze(2)
                    ).any(-1) & targets.mention_mask
                    lengths = (
                        targets.mention_pairs[..., 1]
                        - targets.mention_pairs[..., 0]
                    )
                    for label, in_bucket in (
                        ("1", lengths == 1),
                        ("2", lengths == 2),
                        ("3_4", (lengths >= 3) & (lengths <= 4)),
                        ("5_8", (lengths >= 5) & (lengths <= 8)),
                        ("9_plus", lengths >= 9),
                    ):
                        bucket_gold = in_bucket & targets.mention_mask
                        metrics[f"{prefix}_length_{label}_hit"] = (
                            comparison_hit & bucket_gold
                        ).sum()
                        metrics[f"{prefix}_length_{label}_total"] = (
                            bucket_gold.sum()
                        )

        return ExtractorOutput(
            loss=total_loss,
            total_loss=total_loss,
            losses=losses,
            candidates=candidates,
            start_logits=marginals.start_logits,
            end_logits=marginals.end_logits,
            inside_logits=marginals.inside_logits,
            metrics=metrics,
            null_logits=null_logits,
            count_log_rates=count_log_rates,
            batch_size=b,
        )

    def _compute_losses(
        self,
        marginals: BoundaryMarginals,
        proposals: BoundaryProposals,
        pair_logits: torch.Tensor,
        targets: PaddedTargetBatch,
        query_mask: torch.BoolTensor,
        boundary_mask: torch.BoolTensor,
        text_mask: torch.BoolTensor,
        null_logits: Optional[torch.Tensor],
        count_log_rates: Optional[torch.Tensor],
        *,
        pooled: Optional[PooledCandidates] = None,
        pooled_pair_logits: Optional[torch.Tensor] = None,
        query_weights: Optional[torch.Tensor] = None,
        query_pos_weights: Optional[torch.Tensor] = None,
        query_task_ids: Optional[torch.Tensor] = None,
        absent_task_ids: Optional[torch.Tensor] = None,
        typed_margin_mask: Optional[torch.BoolTensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Ids for the ABSENT POOL only. `query_task_ids` continues to drive per-task loss
        # reporting; see `_absent_pool_task_ids` for why they must not be the same tensor.
        pool_task_ids = query_task_ids if absent_task_ids is None else absent_task_ids
        boundary_keep = boundary_mask.unsqueeze(1) & query_mask.unsqueeze(-1)  # [B,Q,L+1]
        n_boundary = marginals.start_logits.shape[2]
        start_targets = targets.start_targets
        end_targets = targets.end_targets
        inside_targets = targets.inside_targets
        if start_targets is None or end_targets is None or inside_targets is None:
            safe_pairs = targets.mention_pairs.clamp(0, n_boundary - 1)
            start_targets, end_targets, inside_targets = dense_targets_from_pairs(
                safe_pairs, targets.mention_mask, text_mask.shape[-1]
            )
        if start_targets.shape[-1] != n_boundary:
            start_targets = start_targets[..., :n_boundary] if start_targets.shape[-1] > n_boundary else torch.nn.functional.pad(start_targets, (0, n_boundary - start_targets.shape[-1]))
            end_targets = end_targets[..., :n_boundary] if end_targets.shape[-1] > n_boundary else torch.nn.functional.pad(end_targets, (0, n_boundary - end_targets.shape[-1]))
        if inside_targets.shape[-1] != marginals.inside_logits.shape[-1]:
            tgt_n = marginals.inside_logits.shape[-1]
            inside_targets = inside_targets[..., :tgt_n] if inside_targets.shape[-1] > tgt_n else torch.nn.functional.pad(inside_targets, (0, tgt_n - inside_targets.shape[-1]))
        start_targets = start_targets.to(marginals.start_logits.dtype)
        end_targets = end_targets.to(marginals.end_logits.dtype)
        inside_targets = inside_targets.to(marginals.inside_logits.dtype)

        neg_weight = getattr(self.settings, "boundary_negative_weight", 1.0)
        use_focal = getattr(self.settings, "boundary_marginal_loss", "bce") == "asymmetric_focal"
        reduction = getattr(self.settings, "loss_reduction", "global")

        want_task_losses = query_task_ids is not None and getattr(
            self.settings, "report_task_losses", False
        )
        captures: Dict[str, Dict] = {}
        task_losses: Dict[str, torch.Tensor] = {}

        # Scope of task_loss_weights. "span" is the historical reach -- start/end/pair,
        # measured at 18.5% of the loss, which is why the flat dose sweep was null.
        # "all" extends it to the other six query-typed terms for 94.3% reach. The
        # weight is threaded to those terms as `wide_weights`, None under "span", so
        # the default path is bit-identical to before.
        wide_weights = (
            query_weights
            if getattr(self.settings, "task_loss_weight_scope", "span") == "all"
            else None
        )

        def _marginal_loss(logits, tgt, keep, capture_as=None):
            capture = captures.setdefault(capture_as, {}) if capture_as else None
            if use_focal:
                # The focal path computes its own pos/neg terms and never calls
                # _safe_bce, so query_pos_weights has no effect here. Configs using
                # task_pos_weights must keep boundary_marginal_loss="bce".
                return asymmetric_focal_loss(
                    logits,
                    tgt,
                    keep,
                    gamma_positive=self.settings.boundary_focal_gamma_positive,
                    gamma_negative=self.settings.boundary_focal_gamma_negative,
                    clip=self.settings.boundary_focal_clip,
                    negative_weight=neg_weight,
                    query_mask=query_mask,
                    reduction=reduction,
                    query_weights=query_weights,
                    capture=capture,
                )
            return balanced_multilabel_bce(
                logits,
                tgt,
                keep,
                negative_weight=neg_weight,
                query_mask=query_mask,
                reduction=reduction,
                query_weights=query_weights,
                pos_weight=query_pos_weights,
                capture=capture,
            )

        absent_cells = boundary_keep & ~targets.mention_mask.any(-1).unsqueeze(-1)

        def _boundary_loss(logits, tgt, capture_as=None):
            """Start/end loss; `separate` averages present and absent queries over their own cells."""
            if self.settings.absent_reduction == "pooled":
                return _marginal_loss(logits, tgt, boundary_keep, capture_as)
            present = _marginal_loss(logits, tgt, boundary_keep & ~absent_cells, capture_as)
            absent = _marginal_loss(logits, tgt, absent_cells)
            return (self.settings.present_loss_scale * present
                    + self.settings.absent_loss_weight * absent)

        _note_absent_cells(self.settings.absent_reduction, boundary_keep.sum(), absent_cells.sum())
        start_loss = _boundary_loss(
            marginals.start_logits, start_targets,
            capture_as="start" if want_task_losses else None,
        )
        end_loss = _boundary_loss(
            marginals.end_logits, end_targets,
            capture_as="end" if want_task_losses else None,
        )

        use_soft_iou = self.settings.soft_iou_aux_weight > 0
        pooled_loss = pooled is not None
        if pooled_loss:
            if pooled_pair_logits is None:
                raise ValueError("shared-pool loss requires candidate-major logits")
            loss_logits = pooled_pair_logits
            loss_valid = (
                pooled.mask.unsqueeze(-1)
                & query_mask.unsqueeze(1)
            )
            label_indices = pooled.indices
            label_mask = pooled.mask
            query_axis, candidate_axis = 2, 1
        else:
            loss_logits = pair_logits
            loss_valid = proposals.valid_mask
            label_indices = proposals.indices
            label_mask = proposals.valid_mask
            query_axis, candidate_axis = 1, 2
        label_output = build_candidate_labels(
            label_indices,
            label_mask,
            targets.mention_pairs,
            targets.mention_mask,
            return_iou=use_soft_iou,
            query_axis=query_axis,
            candidate_axis=candidate_axis,
        )
        if use_soft_iou:
            labels, soft_iou_targets = label_output
        else:
            labels = label_output
            soft_iou_targets = None
        hard = select_hard_negative_candidates(
            loss_logits.detach(), labels, loss_valid,
            negatives_per_positive=self.hard_negatives_per_positive,
            minimum_negatives=self.minimum_hard_negatives,
            keep_all_when_no_positive=self.settings.hard_negative_keep_all_when_absent,
            query_axis=query_axis,
            candidate_axis=candidate_axis,
        )
        if getattr(targets, "guide_scores", None) is not None:
            guide_logits, guide_reference = densify_guide(
                targets.guide_scores, label_indices, query_axis, candidate_axis
            )
            kept = apply_guide_veto(
                hard,
                guide_logits,
                labels,
                loss_valid,
                reference=guide_reference,
                margin=self.settings.guide_veto_margin,
                floor=self.settings.guide_veto_floor,
                query_axis=query_axis,
                candidate_axis=candidate_axis,
            )
            note_vetoes(hard, kept)
            hard = kept
        pair_query_mask = query_mask
        if self.training and self.settings.negative_query_ratio > 0:
            positive_queries = labels.any(candidate_axis) & query_mask
            absent_queries = query_mask & ~positive_queries
            priorities = torch.rand(
                absent_queries.shape, device=absent_queries.device
            ).masked_fill(~absent_queries, -1.0)
            flat_priorities = priorities.reshape(-1)
            order = flat_priorities.argsort(descending=True)
            rank = torch.empty_like(order)
            rank[order] = torch.arange(order.numel(), device=order.device)
            n_keep = (
                positive_queries.sum() * self.settings.negative_query_ratio
            ).ceil().clamp(
                min=1, max=self.settings.max_negative_queries_per_batch
            )
            selected = (rank.view_as(absent_queries) < n_keep) & absent_queries
            pair_query_mask = positive_queries | selected
            _note_negative_queries(absent_queries.sum(), selected.sum())
        pair_loss_valid = loss_valid
        if getattr(self.settings, "pair_query_mask_in_global", False) and reduction == "global":
            q_mask_3d = pair_query_mask.unsqueeze(1) if pooled_loss else pair_query_mask.unsqueeze(-1)
            pair_loss_valid = loss_valid & q_mask_3d
        pair_loss = candidate_pair_loss(
            loss_logits,
            labels,
            pair_loss_valid,
            hard_negative_mask=hard,
            query_mask=pair_query_mask,
            reduction=reduction,
            query_axis=query_axis,
            candidate_axis=candidate_axis,
            query_weights=query_weights,
            pos_weight=query_pos_weights,
            capture=captures.setdefault("pair", {}) if want_task_losses else None,
            split_positive_negative=self.settings.pair_split_reduction,
        )
        # soft-IoU deliberately gets NO pos_weight: its targets are fractional
        # overlaps, not 0/1, so "the positive term" is not a defined thing to scale.
        soft_iou_loss = loss_logits.new_zeros(())
        if soft_iou_targets is not None and self._soft_iou_scale > 0:
            effective = pair_loss_valid & ((labels > 0.5) | hard)
            soft_iou_loss = candidate_pair_loss(
                loss_logits,
                soft_iou_targets,
                effective,
                query_mask=pair_query_mask,
                reduction=reduction,
                query_axis=query_axis,
                candidate_axis=candidate_axis,
                query_weights=wide_weights,
                capture=(
                    captures.setdefault("soft_iou", {}) if want_task_losses else None
                ),
            )
        # OPTION 2's typed margin mask, [B, Q, C]: True where the role-type map disallows
        # this candidate's entity type for this query's (event_type, role). Built by
        # `_typed_margin_mask` from the proposals and passed in; None disables the margin
        # entirely and the losses stay bit-identical.
        # Per-head EMA state for the margin's scale. Kept on the module so it persists
        # across batches; each DDP rank keeps its own, which is acceptable for a scale
        # estimate but means ranks can differ slightly early in training.
        if not hasattr(self, "_typed_margin_scale"):
            self._typed_margin_scale = {}

        rerank_loss = loss_logits.new_zeros(())
        if self.settings.rerank_listwise_weight > 0:
            rerank_loss = reranker_listwise_loss(
                loss_logits,
                labels,
                loss_valid,
                pair_query_mask,
                query_axis=query_axis,
                candidate_axis=candidate_axis,
                query_weights=wide_weights,
                absent_negatives=self.settings.absent_negatives_in_denominator,
                task_ids=pool_task_ids,
                num_tasks=len(TASK_TYPES),
                typed_margin_mask=typed_margin_mask,
                typed_margin_k=self.settings.typed_margin_rerank_k,
                typed_margin_scale=self._typed_margin_scale,
                # The capture also carries the absent-negatives GATE, so it must exist when
                # the treatment is on even if the per-task DIAGNOSTIC is off. Populating it
                # is harmless: the reduce loop below is gated on `want_task_losses`.
                capture=(
                    captures.setdefault("rerank", {})
                    if (want_task_losses
                        or self.settings.absent_negatives_in_denominator) else None
                ),
            )

        inside_loss = inside_consistency_loss(
            marginals.inside_logits, inside_targets, text_mask, query_mask,
            negative_weight=neg_weight,
            reduction=reduction,
            query_weights=wide_weights,
            pos_weight=query_pos_weights,
            capture=captures.setdefault("inside", {}) if want_task_losses else None,
        )

        proposal_loss = loss_logits.new_zeros(())
        proposal_logits = proposals.logits
        proposal_gold = proposals.gold_mask
        proposal_valid = proposals.valid_mask
        proposal_query_axis, proposal_candidate_axis = 1, 2
        if pooled_loss:
            proposal_logits = (
                pooled.proposal_logits.unsqueeze(-1).expand_as(loss_logits)
                if pooled.proposal_logits is not None else None
            )
            proposal_gold = pooled.gold_mask
            proposal_valid = loss_valid
            proposal_query_axis, proposal_candidate_axis = 2, 1
        # `labels` was built on these same candidates in this same orientation, so span
        # identity replaces "was injected" element for element (see `proposal_gold`).
        identity_gold = (labels > 0.5) & proposal_valid
        if proposal_gold is not None:
            _note_proposal_gold(self.settings.proposal_gold, proposal_gold.sum(), identity_gold.sum())
        if self.settings.proposal_gold == "identity":
            proposal_gold = identity_gold
        if (
            proposal_logits is not None
            and proposal_gold is not None
            and self.settings.proposal_loss_weight > 0
        ):
            proposal_loss = proposal_listwise_loss(
                proposal_logits,
                proposal_gold,
                proposal_valid,
                query_mask,
                query_axis=proposal_query_axis,
                candidate_axis=proposal_candidate_axis,
                query_weights=wide_weights,
                absent_negatives=self.settings.absent_negatives_in_denominator,
                task_ids=pool_task_ids,
                num_tasks=len(TASK_TYPES),
                typed_margin_mask=typed_margin_mask,
                typed_margin_k=self.settings.typed_margin_proposal_k,
                typed_margin_scale=self._typed_margin_scale,
                capture=(
                    captures.setdefault("proposal", {})
                    if (want_task_losses or self.settings.typed_margin_proposal_k > 0)
                    else None
                ),
            )
        consistency_loss = loss_logits.new_zeros(())
        if self.settings.consistency_loss_weight > 0:
            consistency_loss = marginal_pair_consistency_loss(
                pair_logits,
                proposals.indices,
                proposals.valid_mask,
                marginals.start_logits,
                marginals.end_logits,
                boundary_keep,
            )
        null_loss = pair_logits.new_zeros(())
        if null_logits is not None and self.settings.abstention_loss_weight > 0:
            null_loss = abstention_loss(
                null_logits, targets.mention_mask, query_mask,
                query_weights=wide_weights,
                capture=(
                    captures.setdefault("abstention", {}) if want_task_losses else None
                ),
            )
        count_loss = pair_logits.new_zeros(())
        if count_log_rates is not None and self.settings.count_loss_weight > 0:
            count_loss = count_log_rate_loss(
                count_log_rates, targets.mention_mask, query_mask,
                query_weights=wide_weights,
                capture=(
                    captures.setdefault("count", {}) if want_task_losses else None
                ),
            )

        (
            start_loss,
            end_loss,
            pair_loss,
            soft_iou_loss,
            rerank_loss,
            inside_loss,
            proposal_loss,
            consistency_loss,
            null_loss,
            count_loss,
        ) = (
            _finite_loss_term(value)
            for value in (
                start_loss,
                end_loss,
                pair_loss,
                soft_iou_loss,
                rerank_loss,
                inside_loss,
                proposal_loss,
                consistency_loss,
                null_loss,
                count_loss,
            )
        )
        w = self.loss_weights
        total = (
            w.get("start", 1.0) * start_loss
            + w.get("end", 1.0) * end_loss
            + w.get("pair", 1.0) * pair_loss
            + w.get("inside", 0.5) * inside_loss
            + (
                self.settings.soft_iou_aux_weight
                * self._soft_iou_scale
                * soft_iou_loss
            )
            + self.settings.rerank_listwise_weight * rerank_loss
            + self.settings.proposal_loss_weight * proposal_loss
            + (
                self.settings.consistency_loss_weight
                * self._consistency_scale
                * consistency_loss
            )
            + self.settings.abstention_loss_weight * null_loss
            + self.settings.count_loss_weight * count_loss
        )
        if want_task_losses:
            from gliner2.models.boundary.losses import reduce_by_task
            n = len(TASK_TYPES)
            for term, cap in captures.items():
                if not cap:
                    continue
                args = (cap["elementwise"], cap["keep"], cap["query_mask"],
                        reduction, query_task_ids, n)
                shares = reduce_by_task(*args)
                # None for the listwise and Poisson terms: no per-element positive
                # exists there, so no pos_weight dose applies to them either.
                positive = (
                    reduce_by_task(*args, numerator_mask=cap["positive"])
                    if cap["positive"] is not None else None
                )
                for i, name in enumerate(TASK_TYPES):
                    task_losses[f"{name}_{term}_loss"] = shares[i]
                    if positive is not None:
                        task_losses[f"{name}_{term}_pos_loss"] = positive[i]
            for i, name in enumerate(TASK_TYPES):
                task_losses[f"{name}_query_count"] = (
                    (query_task_ids == i) & query_mask
                ).sum().to(pair_logits.dtype)

        losses = {
            **task_losses,
            "total_loss": total,
            "start_loss": start_loss,
            "end_loss": end_loss,
            "pair_loss": pair_loss,
            "soft_iou_loss": soft_iou_loss,
            "rerank_listwise_loss": rerank_loss,
            "inside_loss": inside_loss,
            "proposal_loss": proposal_loss,
            "consistency_loss": consistency_loss,
            "abstention_loss": null_loss,
            "count_loss": count_loss,
        }
        # THE GATE, logged every step -- but only when its treatment is on. Zero while
        # `absent_negatives_in_denominator` is on means absent labels never reached the rerank
        # denominator: the treatment did not apply, a failure this programme shipped three times.
        # Returned when the treatment is OFF it was a constant 0 that read as that same failure on
        # every run that never asked for it (eb21 smoke, 2026-10-14), so it is not returned then.
        if self.settings.absent_negatives_in_denominator:
            losses["absent_negatives_used"] = captures.get("rerank", {}).get(
                "absent_negatives_used", total.new_zeros(()))
        return losses


def _group_scored_candidates(
    candidates: CandidateTensorBatch,
    *,
    threshold: Union[float, torch.Tensor] = 0.5,
    probabilities: Optional[torch.Tensor] = None,
    count_log_rates: Optional[torch.Tensor] = None,
    adaptive_threshold: bool = False,
) -> List[List[List[Tuple[float, int, int]]]]:
    """Threshold candidates and optionally add top scores up to a predicted count."""
    b, q, c, _ = candidates.indices.shape
    probs = (
        torch.sigmoid(candidates.pair_logits)
        if probabilities is None else probabilities
    )
    eligible = candidates.valid_mask & candidates.query_mask.unsqueeze(-1)
    threshold_value = threshold
    if isinstance(threshold, torch.Tensor):
        if threshold.shape != probs.shape[:2]:
            raise ValueError(
                "tensor threshold must be [B, Q], got "
                f"{tuple(threshold.shape)} for probabilities {tuple(probs.shape)}"
            )
        threshold_value = threshold.to(
            device=probs.device, dtype=probs.dtype
        ).unsqueeze(-1)
    keep = eligible & (probs >= threshold_value)
    if adaptive_threshold:
        if count_log_rates is None:
            raise ValueError(
                "adaptive threshold decoding requires count_log_rates"
            )
        predicted_count = torch.exp(count_log_rates).round().long().clamp(
            min=0, max=c
        )
        ranked_scores = probs.masked_fill(~eligible, MASK_LOGIT)
        order = torch.argsort(
            ranked_scores, dim=-1, descending=True, stable=True
        )
        rank = torch.argsort(order, dim=-1)
        # Union with threshold hits: count guidance fills only when fewer than
        # the predicted number survived, and never removes threshold hits.
        keep = keep | (
            eligible & (rank < predicted_count.unsqueeze(-1))
        )
    bi, qi, ci = keep.nonzero(as_tuple=True)
    out: List[List[List[Tuple[float, int, int]]]] = [
        [[] for _ in range(q)] for _ in range(b)
    ]
    if bi.numel() == 0:
        return out
    rows_device = torch.stack(
        (
            bi,
            qi,
            candidates.indices[bi, qi, ci, 0],
            candidates.indices[bi, qi, ci, 1],
        ),
        dim=-1,
    )
    scores_device = probs[bi, qi, ci].float()
    if rows_device.device.type == "cuda":
        rows_cpu = torch.empty_like(rows_device, device="cpu", pin_memory=True)
        scores_cpu = torch.empty_like(scores_device, device="cpu", pin_memory=True)
        rows_cpu.copy_(rows_device, non_blocking=True)
        scores_cpu.copy_(scores_device, non_blocking=True)
        torch.cuda.current_stream(rows_device.device).synchronize()
    else:
        rows_cpu = rows_device.cpu()
        scores_cpu = scores_device.cpu()
    rows = rows_cpu.numpy()
    scores = scores_cpu.numpy()
    segment_ids = rows[:, 0] * q + rows[:, 1]
    change_points = (
        (segment_ids[1:] != segment_ids[:-1]).nonzero()[0] + 1
    ).tolist()
    starts = [0, *change_points]
    ends = [*change_points, len(rows)]
    for lo, hi in zip(starts, ends):
        sample, query = int(rows[lo, 0]), int(rows[lo, 1])
        out[sample][query] = [
            (float(score), int(start), int(end))
            for score, start, end in zip(
                scores[lo:hi], rows[lo:hi, 2], rows[lo:hi, 3]
            )
        ]
    return out


def decode_candidates(
    candidates: CandidateTensorBatch,
    *,
    threshold: float = 0.5,
) -> List[List[List[Tuple[int, int]]]]:
    """Threshold pair logits into score-ordered per-query half-open spans."""
    grouped = _group_scored_candidates(candidates, threshold=threshold)
    return [
        [
            [
                (start, end)
                for _, start, end in sorted(
                    scored, key=lambda item: (-item[0], item[1], item[2])
                )
            ]
            for scored in sample
        ]
        for sample in grouped
    ]


def _extractive_field_names(schema_tokens: List[str]) -> List[str]:
    """Child field/label names in a schema group (the token after each marker)."""
    names: List[str] = []
    for j in range(len(schema_tokens) - 1):
        if schema_tokens[j] in ("[E]", "[C]", "[R]"):
            names.append(schema_tokens[j + 1])
    return names


def _iter_inclusive_spans(value: Any):
    """Yield inclusive ``(start, end)`` token spans from a structure-label field.

    Field values are lists of ``(start, end)`` tuples (all surface occurrences),
    possibly nested; ``(-1, -1)`` and ``None`` mark "not found" and are skipped.
    """
    if value is None:
        return
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and all(isinstance(x, int) for x in value)
    ):
        if value != (-1, -1):
            yield value
        return
    if isinstance(value, (list, tuple)):
        for sub in value:
            yield from _iter_inclusive_spans(sub)


def _schema_group_name(schema_tokens: List[str]) -> str:
    """Recover the human-readable task/schema name from its prompt token."""
    if len(schema_tokens) > 2:
        return schema_tokens[2].split(" [DESCRIPTION] ")[0]
    return schema_tokens[0] if schema_tokens else ""


_NEGATIVE_QUERY_SEEN = 0
_NEGATIVE_QUERY_SELECTED = 0
_NEGATIVE_QUERY_CALLS = 0


def _note_negative_queries(available: "torch.Tensor", selected: "torch.Tensor") -> None:
    """Report the RUNNING TOTAL of absent queries seen, every 200 training batches.

    The first version logged once, globally, on the first forward that reached here -- which
    on 2026-09-16 was a sanity/validation pass BEFORE the injector had even loaded (the
    "negative queries" line is timestamped one second EARLIER than "label negatives ON").
    Both arms of an A/B therefore printed the same number and the gate could not fail. A
    once-only flag captures whichever forward happens first, which is not the one you want.

    Periodic totals cannot be fooled that way: an arm whose cumulative `available` stays 0
    across a whole epoch has not applied the treatment, whatever its config says.

    TAKES TENSORS, NOT ints, AND THAT IS THE POINT. `int(t.sum())` copies from the GPU,
    so calling it here stalled the training hot path on EVERY step to feed a line that is
    printed seven times in a whole run -- ~126,000 synchronizing copies for 7 log lines on
    a 63,275-step base. `test_boundary_training_hot_path_has_no_cuda_host_sync` forbids
    exactly this and could not see it: the check only runs under CUDA, so every local run
    on MPS or CPU passed it. Found on an A10, 2026-09-28.

    The totals now accumulate ON DEVICE and are read back only on a batch that logs.
    """
    global _NEGATIVE_QUERY_SEEN, _NEGATIVE_QUERY_SELECTED, _NEGATIVE_QUERY_CALLS
    _NEGATIVE_QUERY_SEEN = _NEGATIVE_QUERY_SEEN + available
    _NEGATIVE_QUERY_SELECTED = _NEGATIVE_QUERY_SELECTED + selected
    _NEGATIVE_QUERY_CALLS += 1
    # BACKOFF, not a fixed interval. Every 200 batches was calibrated for a 1,260-step A/B
    # and produced 658 lines -- 96% of all INFO output -- across a 130,601-batch base run,
    # burying the 12 real warnings. A gate needs to prove it fired and then be quiet.
    n = _NEGATIVE_QUERY_CALLS
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        logger.info("negative queries: %d absent available, %d selected into the pair loss, "
                    "cumulative over %d batches (0 available means the schema carries no "
                    "absent labels)",
                    int(_NEGATIVE_QUERY_SEEN), int(_NEGATIVE_QUERY_SELECTED), n)


_ABSENT_CELLS = 0
_KEPT_CELLS = 0
_ABSENT_CELL_CALLS = 0


def _note_absent_cells(mode: str, kept: "torch.Tensor", absent: "torch.Tensor") -> None:
    """Report the boundary-loss reduction ACTUALLY executed and the live absent share.

    Logged from the loss itself, after the cells exist, so a `separate` arm whose config never
    reached the head prints `pooled` and the A/B gate fails. Same on-device accumulation and
    backoff as `_note_negative_queries`: no host sync except on a batch that logs.
    """
    global _ABSENT_CELLS, _KEPT_CELLS, _ABSENT_CELL_CALLS
    _ABSENT_CELLS = _ABSENT_CELLS + absent
    _KEPT_CELLS = _KEPT_CELLS + kept
    _ABSENT_CELL_CALLS += 1
    n = _ABSENT_CELL_CALLS
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        kept_total = max(int(_KEPT_CELLS), 1)
        logger.info("boundary absent_reduction=%s: absent share of boundary cells %.3f "
                    "(pi_P %.3f), cumulative over %d batches",
                    mode, int(_ABSENT_CELLS) / kept_total, 1 - int(_ABSENT_CELLS) / kept_total, n)


_PROPOSAL_INJECTED = 0
_PROPOSAL_IDENTITY = 0
_PROPOSAL_GOLD_CALLS = 0


def _note_proposal_gold(mode: str, injected: "torch.Tensor", identity: "torch.Tensor") -> None:
    """Report which proposal-loss gold definition EXECUTED, and how far the two disagree.

    `identity - injected` is the number of gold candidates the historical definition trains
    as negatives. Accumulated on device and read back only on a batch that logs, with the
    same backoff as `_note_negative_queries`.
    """
    global _PROPOSAL_INJECTED, _PROPOSAL_IDENTITY, _PROPOSAL_GOLD_CALLS
    _PROPOSAL_INJECTED = _PROPOSAL_INJECTED + injected
    _PROPOSAL_IDENTITY = _PROPOSAL_IDENTITY + identity
    _PROPOSAL_GOLD_CALLS += 1
    n = _PROPOSAL_GOLD_CALLS
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        logger.info("proposal_gold=%s: gold candidates by injection %d, by span identity %d "
                    "(%d identity-gold trained as negatives under 'injected'), cumulative over %d batches",
                    mode, int(_PROPOSAL_INJECTED), int(_PROPOSAL_IDENTITY),
                    int(_PROPOSAL_IDENTITY) - int(_PROPOSAL_INJECTED), n)


_DROPPED_AUX_LOSS: Dict[str, int] = {}


def dropped_aux_loss_counts() -> Dict[str, int]:
    """Auxiliary loss terms dropped after an error, by kind, and how often.

    A dropped record/relation loss used to be a lone warning in a long log; the
    count makes the loss of supervision visible and testable.
    """
    return dict(_DROPPED_AUX_LOSS)


def _note_dropped_aux_loss(kind: str) -> None:
    _DROPPED_AUX_LOSS[kind] = _DROPPED_AUX_LOSS.get(kind, 0) + 1


class BoundaryExtractorModel(BaseExtractorModel):
    """Boundary architecture: shared encoder + classification head + boundary head."""

    config_class = ExtractorConfig
    architecture = "boundary"

    def task_module_names(self) -> Tuple[str, ...]:
        base = ("classifier", "boundary_head")
        extras = ()
        if getattr(self, "enable_records", False):
            extras += ("record_decoder",)
        if getattr(self, "enable_relations", False):
            extras += ("relation_scorer",)
        if getattr(self, "mention_link", None) is not None:
            extras += ("mention_link",)
        return base + extras

    def _head_touch(self, device) -> torch.Tensor:
        """Exactly-zero term touching every enabled optional head."""
        total = torch.zeros((), device=device)
        for name in ("record_decoder", "relation_scorer", "relation_pair_generator", "mention_link"):
            module = getattr(self, name, None)
            if module is not None:
                for parameter in getattr(module, "parameters", lambda: ())():
                    if parameter.requires_grad:
                        total = total + parameter.sum() * 0.0
        return total

    def _zero_loss(self, device) -> torch.Tensor:
        """Differentiable zero used when a micro-batch has no supervision."""
        total = self._head_touch(device)
        for parameter in self.parameters():
            if parameter.requires_grad:
                total = total + parameter.sum() * 0.0
        return total

    def __init__(
        self,
        config: ExtractorConfig,
        encoder_config=None,
        tokenizer=None,
        use_flashdeberta: Optional[bool] = None,
        word_splitter=None,
        trust_remote_code: bool = False,
        load_encoder: bool = True,
    ):
        """Build the boundary model.

        Args:
            config: Extractor config with ``architecture="boundary"``.
            encoder_config: Encoder config; required when ``load_encoder`` is False.
            tokenizer: Optional tokenizer; defaults to ``config.model_name``'s.
            use_flashdeberta: Force the FlashDeBERTa backend on or off.
            word_splitter: Optional word splitter name or callable.
            load_encoder: When False, build heads only and set ``encoder`` to
                ``None``; inference then requires ``hidden_states``.

        Raises:
            ValueError: On a non-boundary config, or ``load_encoder=False``
                without ``encoder_config``.
        """
        super().__init__(config)
        if config.architecture != "boundary":
            raise ValueError(
                f"BoundaryExtractorModel requires architecture='boundary', "
                f"got {config.architecture!r}"
            )
        self.config = config

        from gliner2.processor import SchemaTransformer
        word_splitter = configured_word_splitter(config, word_splitter)
        strip_bare = bool(getattr(config, "strip_bare_space_subword", False))
        if tokenizer is not None:
            self.processor = SchemaTransformer(
                tokenizer=tokenizer,
                token_pooling=config.token_pooling,
                word_splitter=word_splitter,
                strip_bare_space_subword=strip_bare,
            )
        else:
            self.processor = SchemaTransformer(
                config.model_name,
                token_pooling=config.token_pooling,
                word_splitter=word_splitter,
                strip_bare_space_subword=strip_bare,
            )
        if strip_bare:
            print(
                "[tokenizer] strip_bare_space_subword=True "
                "(standalone leading '▁'/'Ġ' subword stripped before word pooling)",
                flush=True,
            )

        if load_encoder:
            self.encoder = self._load_encoder(
                config.model_name,
                encoder_config,
                getattr(config, "attn_implementation", "sdpa"),
                use_flashdeberta=use_flashdeberta,
                trust_remote_code=trust_remote_code,
            )
            self.encoder.resize_token_embeddings(len(self.processor.tokenizer), mean_resizing=True)
            # Re-tie embeddings after the resize for models with tied input/output
            # weights (deberta-v3, mmBERT). A no-op for base encoders with no output
            # head, but correct for any encoder that exposes an lm head.
            if hasattr(self.encoder, "tie_weights"):
                self.encoder.tie_weights()
            self.hidden_size = self.encoder.config.hidden_size
        else:
            if encoder_config is None:
                raise ValueError("load_encoder=False requires encoder_config")
            self.encoder = None
            self.hidden_size = encoder_config.hidden_size

        self.classifier = create_mlp(
            input_dim=self.hidden_size,
            intermediate_dims=[self.hidden_size * 2],
            output_dim=1,
            dropout=config.boundary_head.get("dropout", 0.1),
            activation="relu",
            add_layer_norm=False,
        )

        settings = BoundaryHeadSettings(**config.boundary_head)
        self.boundary_settings = settings
        self.enable_records = settings.enable_records
        self.enable_relations = settings.enable_relations
        self.boundary_head = BoundaryHead(
            self.hidden_size, settings, query_dim=self.hidden_size,
            build_candidate_states=settings.enable_records,
        )
        if self.enable_records:
            from gliner2.models.boundary.records import RecordHead
            self.record_decoder = RecordHead(
                self.hidden_size,
                settings.record_dim,
                settings.record_instance_queries,
                link=settings.record_link_mode == "junction",
                coref=settings.record_coref_link,
                link_geom_dim=settings.record_link_geom_dim,
                link_geom_activation=settings.record_link_geom_activation,
                coref_distance=settings.coref_link_distance,
                coref_distance_dim=settings.coref_link_distance_dim,
                max_field_tokens=settings.record_field_max_tokens,
                cluster_context=settings.record_cluster_context,
                seed_roles_from_entities=settings.record_role_seed_from_entities,
                role_entity_seed_min_logit=settings.record_role_entity_seed_min_logit,
                role_entity_seed_top_k=settings.record_role_entity_seed_top_k,
                role_entity_compat=settings.record_role_entity_compat,
                link_structural_geom=settings.record_link_structural_geom,
                coref_sentence_feature=settings.coref_link_sentence_feature,
                candidate_span_content=settings.record_candidate_span_content,
                span_content_dim=settings.record_span_content_dim,
                link_between_context=settings.record_link_between_context,
            )
            # NOTE: `field_min_pair_logit` is NOT set here. Decode reads
            # `boundary_settings.record_field_min_pair_logit`; train.py copies
            # that resolved value onto the decoder so the training field pool
            # uses the same floor.
        # The entity-mention coreference link (entity_coref_link). Built only when on.
        self.mention_link = None
        if settings.entity_coref_link:
            self.enable_mention_link()
        if self.enable_relations:
            self.relation_pair_generator = TypedRelationPairGenerator(
                RelationProposalSettings(
                    heads_per_relation=settings.relation_heads_per_type,
                    tails_per_relation=settings.relation_tails_per_type,
                    pair_cap=settings.relation_pair_cap,
                    argument_threshold=settings.relation_argument_proposal_threshold,
                )
            )
            self.relation_scorer = SparseRelationScorer(
                self.hidden_size,
                dropout=settings.dropout,
                relation_query_dim=(
                    2 * self.hidden_size
                    if settings.directional_relation_states
                    else self.hidden_size
                ),
                use_biaffine_content=settings.relation_biaffine_content,
                activation=build_activation(settings.relation_scorer_activation, settings.fg_geglu_chunks,
                                            settings.fg_geglu_gates, settings.fg_geglu_skipped, settings.fg_geglu_mc_samples),
            )

        self._lora_layers = {}
        self._adapter_config = None
        # Frozen-guide score cache for the GIST veto. None means no veto: the head
        # sees no guide tensor and hard-negative selection is untouched.
        self.guide_scores = None

    def set_guide_scores(self, guide_scores) -> None:
        """Attach a :class:`~gliner2.training.guide_scores.GuideScores` cache.

        The same cache must have been used to inject rival queries into the training
        schemas -- a veto with no injected rivals has no cell to act on.
        """
        self.guide_scores = guide_scores

    def quantize(self, method: str = "fp16") -> "BoundaryExtractorModel":
        """Cast the complete boundary model for lower-precision inference.

        Args:
            method: ``"fp16"`` (span-parity default) or ``"bf16"``.
        """
        normalized = str(method).strip().lower()
        aliases = {
            "fp16": torch.float16,
            "float16": torch.float16,
            "half": torch.float16,
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
        }
        if normalized not in aliases:
            raise ValueError(
                "quantize method must be 'fp16' or 'bf16', "
                f"got {method!r}"
            )
        self.to(dtype=aliases[normalized])
        logger.info("Converted boundary model to %s", normalized)
        return self

    def compile(self, dynamic: bool = True) -> "BoundaryExtractorModel":
        """Compile the backbone and tensor-heavy boundary regions in place."""
        if not hasattr(torch, "compile"):
            raise RuntimeError("BoundaryExtractorModel.compile requires torch.compile")
        if self.encoder is not None:
            self.encoder = torch.compile(self.encoder, dynamic=dynamic)
        self.boundary_head.boundary_encoder = torch.compile(
            self.boundary_head.boundary_encoder, dynamic=dynamic
        )
        self.boundary_head.boundary_query_head = torch.compile(
            self.boundary_head.boundary_query_head, dynamic=dynamic
        )
        self.boundary_head.boundary_proposer = torch.compile(
            self.boundary_head.boundary_proposer, dynamic=dynamic
        )
        self.boundary_head.pair_scorer = torch.compile(
            self.boundary_head.pair_scorer, dynamic=dynamic
        )
        if self.boundary_head.event_pair_scorer is not None:
            self.boundary_head.event_proposer = torch.compile(self.boundary_head.event_proposer, dynamic=dynamic)
            self.boundary_head.event_pair_scorer = torch.compile(self.boundary_head.event_pair_scorer, dynamic=dynamic)
        if self.boundary_settings.candidate_pool == "shared":
            self.boundary_head.shared_pool_builder = torch.compile(
                self.boundary_head.shared_pool_builder, dynamic=dynamic
            )
            self.boundary_head.shared_pool_scorer = torch.compile(
                self.boundary_head.shared_pool_scorer, dynamic=dynamic
            )
        return self

    def apply_lora(
        self,
        r: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        targets: Optional[List[str]] = None,
        use_dora: bool = False,
    ) -> "PeftModel":
        """Apply PEFT LoRA adapters and return the wrapped boundary model."""
        from gliner2.training.lora import _cast_lora_dtype, _resolve_targets
        from peft import LoraConfig as PeftLoraConfig, get_peft_model

        base_id = (
            getattr(self, "name_or_path", "")
            or getattr(self.config, "_name_or_path", "")
            or None
        )
        peft_config = PeftLoraConfig(
            r=r,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=_resolve_targets(self, targets or ["encoder"]),
            bias="none",
            use_dora=use_dora,
            base_model_name_or_path=base_id,
        )
        peft_model = get_peft_model(self, peft_config)
        _cast_lora_dtype(peft_model)
        return peft_model

    # =========================================================================
    # Encoding
    # =========================================================================

    def _encode_core(self, batch, hidden_states=None) -> Dict[str, Any]:
        """Encode a ``PreprocessedBatch`` into padded states + query enumeration.

        Every extractive schema child (``[E]``/``[C]``/``[R]`` marker) becomes one
        boundary query; its query embedding is the marker's contextual embedding
        (``embs[1:]``), aligned 1:1 with the gold field order in
        ``structure_labels``. Classification schemas are enumerated separately and
        scored by the shared classifier. No fixed cross-sample query layout is
        required, so training-time task shuffling is handled naturally.

        Args:
            batch: The collated batch.
            hidden_states: Optional per-row encoder output; see ``encode_tokens``.

        Returns:
            Padded text/query states, masks, and per-sample query specs.
        """
        device = next(self.parameters()).device
        batch = batch.to(device)
        token_embeddings = self.encode_tokens(batch, hidden_states)
        fast_routing = (
            getattr(self.processor, "token_pooling", None) == "first"
            and getattr(batch, "text_word_indices", None) is not None
            and getattr(batch, "text_word_mask", None) is not None
            and getattr(batch, "query_marker_indices", None) is not None
            and getattr(batch, "query_marker_mask", None) is not None
            and len(getattr(batch, "query_layouts", ())) == len(batch)
        )
        if fast_routing:
            h = token_embeddings.shape[-1]

            def gather_routed(indices, mask):
                safe_idx = indices.clamp(0, token_embeddings.shape[1] - 1)
                states = token_embeddings.gather(
                    1, safe_idx.unsqueeze(-1).expand(-1, -1, h)
                )
                return states * mask.unsqueeze(-1).to(states.dtype)

            text_states = gather_routed(
                batch.text_word_indices, batch.text_word_mask
            )
            query_states = (
                gather_routed(
                    batch.query_marker_indices, batch.query_marker_mask
                )
                if batch.query_marker_indices.shape[1] > 0
                else token_embeddings.new_zeros((token_embeddings.shape[0], 0, h))
            )
            text_mask = batch.text_word_mask
            query_mask = batch.query_marker_mask
            cls_states = (
                gather_routed(
                    batch.cls_marker_indices, batch.cls_marker_mask
                )
                if batch.cls_marker_indices.shape[1] > 0
                else token_embeddings.new_zeros((token_embeddings.shape[0], 0, h))
            )

            ext_specs: List[List[Dict[str, Any]]] = []
            cls_specs: List[List[Dict[str, Any]]] = []
            rel_specs: List[List[Dict[str, Any]]] = []
            word_offsets: List[int] = []
            for i in range(len(batch)):
                layout = batch.query_layouts[i]
                specs_i = [
                    {
                        "group_index": spec.task_index,
                        "field_index": spec.role_index,
                        "task_type": spec.task_type,
                        "task_name": spec.task_name,
                        "field_name": spec.role_name,
                    }
                    for spec in layout.queries
                ]
                ext_specs.append(specs_i)
                text_len_i = (
                    len(batch.start_mappings[i])
                    if batch.start_mappings else int(batch.text_word_counts[i])
                )
                word_offsets.append(max(int(batch.text_word_counts[i]) - text_len_i, 0))

                cls_i = []
                cls_offset = 0
                for group_index in range(batch.schema_counts[i]):
                    if batch.task_types[i][group_index] != "classifications":
                        continue
                    choice_count = max(
                        len(batch.schema_special_indices[i][group_index]) - 1, 0
                    )
                    if choice_count:
                        schema_tokens = batch.schema_tokens_list[i][group_index]
                        cls_i.append({
                            "group_index": group_index,
                            "task_name": _schema_group_name(schema_tokens),
                            "schema_tokens": schema_tokens,
                            "choice_states": cls_states[
                                i, cls_offset:cls_offset + choice_count
                            ],
                            # Legacy decode helper slices ``embs[1:]``; the
                            # group marker itself is not scored.
                            "group_embs": torch.cat((
                                cls_states.new_zeros((1, h)),
                                cls_states[
                                    i, cls_offset:cls_offset + choice_count
                                ],
                            )),
                        })
                    cls_offset += choice_count
                cls_specs.append(cls_i)

                rel_i = []
                groups = {}
                for query_id, spec in enumerate(specs_i):
                    groups.setdefault(spec["group_index"], []).append(query_id)
                for group_index, role_ids_list in groups.items():
                    if batch.task_types[i][group_index] != "relations":
                        continue
                    role_ids = tuple(role_ids_list)
                    if len(role_ids) < 2:
                        continue
                    head_id, tail_id = role_ids[:2]
                    max_q = query_states.shape[1] - 1
                    head_id = min(head_id, max_q)
                    tail_id = min(tail_id, max_q)
                    role_states = query_states[i, [head_id, tail_id]]
                    relation_state = (
                        torch.cat((role_states[0], role_states[1]), dim=-1)
                        if self.boundary_settings.directional_relation_states
                        else role_states.mean(dim=0)
                    )
                    rel_i.append({
                        "group_index": group_index,
                        "relation_type": specs_i[head_id]["task_name"],
                        "spec": RelationTypeSpec(
                            specs_i[head_id]["task_name"],
                            head_query_ids=(head_id,),
                            tail_query_ids=(tail_id,),
                        ),
                        "query_state": relation_state,
                    })
                rel_specs.append(rel_i)

            return {
                "text_states": text_states,
                "text_mask": text_mask,
                "text_lengths": text_mask.sum(-1).long(),
                "query_states": query_states,
                "query_mask": query_mask,
                "ext_specs": ext_specs,
                "cls_specs": cls_specs,
                "rel_specs": rel_specs,
                "word_offsets": word_offsets,
            }

        all_token_embs, all_schema_embs = self.processor.extract_embeddings_from_batch(
            token_embeddings, batch.input_ids, batch
        )

        n = len(batch)
        h = self.hidden_size
        text_lengths = [t.shape[0] for t in all_token_embs]
        text_states, text_mask = _pad_states(
            all_token_embs, h, device, token_embeddings.dtype
        )

        ext_specs: List[List[Dict[str, Any]]] = []
        ext_embs: List[List[torch.Tensor]] = []
        cls_specs: List[List[Dict[str, Any]]] = []
        rel_specs: List[List[Dict[str, Any]]] = []
        word_offsets: List[int] = []

        for i in range(n):
            specs_i: List[Dict[str, Any]] = []
            embs_i: List[torch.Tensor] = []
            cls_i: List[Dict[str, Any]] = []
            rel_i: List[Dict[str, Any]] = []
            text_len_i = len(batch.start_mappings[i]) if batch.start_mappings else text_lengths[i]
            word_offsets.append(max(text_lengths[i] - text_len_i, 0))

            for g in range(batch.schema_counts[i]):
                task_type = batch.task_types[i][g]
                schema_tokens = batch.schema_tokens_list[i][g]
                group_embs = all_schema_embs[i][g]
                if not group_embs:
                    continue
                field_names = _extractive_field_names(schema_tokens)
                name = _schema_group_name(schema_tokens)
                if task_type == "classifications":
                    if len(group_embs) > 1:
                        cls_i.append({
                            "group_index": g,
                            "task_name": name,
                            "schema_tokens": schema_tokens,
                            "group_embs": torch.stack(group_embs),
                        })
                    continue
                first_query_id = len(specs_i)
                for fidx, fname in enumerate(field_names):
                    if 1 + fidx >= len(group_embs):
                        break
                    specs_i.append({
                        "group_index": g,
                        "field_index": fidx,
                        "task_type": task_type,
                        "task_name": name,
                        "field_name": fname,
                    })
                    embs_i.append(group_embs[1 + fidx])
                if task_type == "relations" and len(specs_i) > first_query_id:
                    role_ids = tuple(range(first_query_id, len(specs_i)))
                    if len(role_ids) >= 2:
                        head_id, tail_id = role_ids[:2]
                        role_states = torch.stack(group_embs[1:3])
                        relation_state = (
                            torch.cat((role_states[0], role_states[1]), dim=-1)
                            if self.boundary_settings.directional_relation_states
                            else role_states.mean(dim=0)
                        )
                        rel_i.append({
                            "group_index": g,
                            "relation_type": name,
                            "spec": RelationTypeSpec(
                                name, head_query_ids=(head_id,), tail_query_ids=(tail_id,)
                            ),
                            "query_state": relation_state,
                        })

            ext_specs.append(specs_i)
            ext_embs.append(embs_i)
            cls_specs.append(cls_i)
            rel_specs.append(rel_i)

        query_sequences = [
            torch.stack(embs_i) if embs_i else token_embeddings.new_zeros((0, h))
            for embs_i in ext_embs
        ]
        query_states, query_mask = _pad_states(
            query_sequences, h, device, token_embeddings.dtype
        )

        return {
            "text_states": text_states,
            "text_mask": text_mask,
            "text_lengths": torch.tensor(text_lengths, dtype=torch.long, device=device),
            "query_states": query_states,
            "query_mask": query_mask,
            "ext_specs": ext_specs,
            "cls_specs": cls_specs,
            "rel_specs": rel_specs,
            "word_offsets": word_offsets,
        }

    def encode(self, batch) -> EncodedBatch:
        """Encode a ``PreprocessedBatch`` into a dense ``EncodedBatch``."""
        core = self._encode_core(batch)
        layouts: List[QueryLayout] = []
        for specs in core["ext_specs"]:
            queries = tuple(
                QuerySpec(
                    query_id=j,
                    task_index=spec["group_index"],
                    task_type=spec["task_type"],
                    task_name=spec["task_name"],
                    role_index=spec["field_index"],
                    role_name=spec["field_name"],
                    field_path=(spec["task_name"], spec["field_name"]),
                    extractive=True,
                )
                for j, spec in enumerate(specs)
            )
            layouts.append(QueryLayout(queries=queries))
        return EncodedBatch(
            text_states=core["text_states"],
            text_mask=core["text_mask"],
            text_lengths=core["text_lengths"],
            query_states=core["query_states"],
            query_mask=core["query_mask"],
            query_layouts=tuple(layouts),
        )

    def _targets_from_structure(self, batch, core: Dict[str, Any]) -> Optional[PaddedTargetBatch]:
        """Build a :class:`PaddedTargetBatch` from ``structure_labels`` + queries."""
        structure_labels = getattr(batch, "structure_labels", None)
        if not structure_labels:
            return None
        graphs: List[TargetGraph] = []
        query_counts: List[int] = []
        text_lengths: List[int] = []
        for i in range(len(batch)):
            specs = core["ext_specs"][i]
            length = int(core["text_lengths"][i])
            mentions: List[MentionTarget] = []
            if i < len(structure_labels):
                sample_labels = structure_labels[i]
                for qid, spec in enumerate(specs):
                    group_index = spec["group_index"]
                    if group_index >= len(sample_labels):
                        continue
                    structure = sample_labels[group_index]
                    if not structure or (isinstance(structure, (list, tuple)) and structure[0] == 0):
                        continue
                    if isinstance(structure, (int, float)):
                        continue
                    fidx = spec["field_index"]
                    instances = structure[1] if len(structure) > 1 else []
                    for inst in instances:
                        if fidx >= len(inst):
                            continue
                        for (s, e_inc) in _iter_inclusive_spans(inst[fidx]):
                            if 0 <= s <= e_inc < length:
                                mentions.append(MentionTarget(qid, s, e_inc + 1))
            graphs.append(TargetGraph(mentions=tuple(mentions)))
            query_counts.append(len(specs))
            text_lengths.append(length)
        if not any(query_counts):
            return None
        return pad_target_graphs(
            graphs, query_counts, text_lengths,
            self.boundary_head.settings.max_gold_per_query,
            build_dense=False,
        )

    def _classification_loss(self, batch, core: Dict[str, Any]) -> torch.Tensor:
        """Binary cross-entropy over classification choices (shared classifier).

        Normalized by the number of supervised labels (so it is a mean, on the
        same scale as the boundary marginal losses) and scaled by the configured
        ``classification_loss_weight``. A label/logit shape disagreement is a real
        preprocessing bug; the group is skipped (upstream's contract, asserted by
        test_classification_loss_skips_shape_mismatch) and a warning is logged, so
        the lost supervision is visible rather than silent.
        """
        device = core["text_states"].device
        total = torch.zeros((), device=device)
        structure_labels = getattr(batch, "structure_labels", None)
        if not structure_labels:
            return total
        label_count = 0
        for i in range(len(batch)):
            if i >= len(structure_labels):
                continue
            for cls in core["cls_specs"][i]:
                group_index = cls["group_index"]
                if group_index >= len(structure_labels[i]):
                    continue
                labels_raw = structure_labels[i][group_index]
                if not labels_raw or (isinstance(labels_raw, (int, float)) and labels_raw == 0):
                    continue
                if isinstance(labels_raw, (list, tuple)) and len(labels_raw) >= 2 and isinstance(labels_raw[0], int) and isinstance(labels_raw[1], list):
                    continue
                choice_states = (
                    cls["choice_states"]
                    if "choice_states" in cls else cls["group_embs"][1:]
                )
                logits = self.classifier(choice_states).squeeze(-1)
                labels = torch.tensor(labels_raw, dtype=logits.dtype, device=device)
                if labels.shape != logits.shape:
                    # Skipped, not raised: upstream's contract. But never SILENTLY --
                    # a dropped group contributes no classification supervision at all,
                    # and a head that quietly receives none is indistinguishable from a
                    # head that cannot learn.
                    logger.warning(
                        "classification label/logit shape mismatch for sample %d, "
                        "group %s: labels %s vs logits %s -- group skipped, it "
                        "contributes NO supervision",
                        i, cls["group_index"], tuple(labels.shape), tuple(logits.shape),
                    )
                    continue
                total = total + F.binary_cross_entropy_with_logits(
                    logits, labels, reduction="sum"
                )
                label_count += labels.numel()
        if label_count == 0:
            return total
        weight = getattr(self.boundary_settings, "classification_loss_weight", 1.0)
        return weight * total / label_count

    @staticmethod
    def _single_sample_candidates(
        candidates: CandidateTensorBatch, sample_index: int
    ) -> CandidateTensorBatch:
        """Keep one sample while preserving the padded candidate contract."""
        return CandidateTensorBatch(
            indices=candidates.indices[sample_index:sample_index + 1],
            proposal_logits=(
                candidates.proposal_logits[sample_index:sample_index + 1]
                if candidates.proposal_logits is not None else None
            ),
            pair_logits=candidates.pair_logits[sample_index:sample_index + 1],
            valid_mask=candidates.valid_mask[sample_index:sample_index + 1],
            query_mask=candidates.query_mask[sample_index:sample_index + 1],
            candidate_states=(
                candidates.candidate_states[sample_index:sample_index + 1]
                if candidates.candidate_states is not None else None
            ),
        )

    def _relation_loss(self, batch, core, candidates, targets=None) -> Optional[torch.Tensor]:
        """Binary relation-pair loss over sparse, gold-inclusive proposals."""
        if candidates is None:
            return None
        relation_schemas = [
            [entry["spec"] for entry in rel_specs]
            for rel_specs in core["rel_specs"]
        ]
        if not any(relation_schemas):
            return None
        edge_targets = getattr(targets, "edge_targets", None)
        routing = (
            edge_targets[2:6]
            if isinstance(edge_targets, tuple) and len(edge_targets) >= 6
            else None
        )
        pairs = self.relation_pair_generator.generate_batched(
            candidates,
            [QueryLayout(queries=())] * candidates.indices.shape[0],
            relation_schemas,
            compact=False,
            routing=routing,
        )
        gold_kept = gold_appended = None
        if self.boundary_settings.relation_keep_gold_pairs and isinstance(edge_targets, tuple):
            pairs, gold_kept, gold_appended = append_gold_pairs(pairs, edge_targets[0], edge_targets[1])
        relation_dim = (
            2 * self.hidden_size
            if self.boundary_settings.directional_relation_states
            else self.hidden_size
        )
        relation_states = torch.nn.utils.rnn.pad_sequence(
            [
                torch.stack([entry["query_state"] for entry in rel_specs])
                if rel_specs else core["text_states"].new_zeros((0, relation_dim))
                for rel_specs in core["rel_specs"]
            ],
            batch_first=True,
        )
        logits = self.relation_scorer(
            core["text_states"], relation_states, candidates, pairs
        )
        if not isinstance(edge_targets, tuple):
            return logits.sum() * 0.0
        gold_pairs, gold_mask = edge_targets[:2]
        if pairs.relation_index.numel() == 0:
            return logits.sum() * 0.0
        max_rel_dim = gold_pairs.shape[1]
        if max_rel_dim == 0 or gold_pairs.shape[0] == 0:
            return logits.sum() * 0.0
        safe_rel_idx, valid_rel = safe_relation_indices(
            pairs.relation_index, max_rel_dim
        )
        safe_batch_idx = pairs.batch_index.clamp(
            min=0, max=gold_pairs.shape[0] - 1
        )
        valid_batch = (
            (pairs.batch_index >= 0)
            & (pairs.batch_index < gold_pairs.shape[0])
        )
        pair_coords = torch.stack(
            (pairs.head_start, pairs.head_end, pairs.tail_start, pairs.tail_end),
            dim=-1,
        )
        selected_gold = gold_pairs[safe_batch_idx, safe_rel_idx]
        selected_mask = gold_mask[safe_batch_idx, safe_rel_idx]
        selected_mask = selected_mask & (valid_rel & valid_batch).unsqueeze(-1)
        labels = (
            (pair_coords.unsqueeze(1) == selected_gold).all(-1)
            & selected_mask
        ).any(-1).to(logits.dtype)
        if labels.shape != logits.shape:
            labels = labels.view_as(logits) if labels.numel() == logits.numel() else labels[:logits.shape[0]]
        pair_mask = (
            pairs.pair_mask
            if pairs.pair_mask is not None
            else torch.ones_like(labels, dtype=torch.bool)
        )
        pair_mask = pair_mask & valid_rel & valid_batch
        if pair_mask.shape != logits.shape:
            pair_mask = pair_mask[:logits.shape[0]] if pair_mask.numel() >= logits.numel() else torch.ones_like(logits, dtype=torch.bool)
        loss = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
        if self.boundary_settings.pair_split_reduction:
            pos = pair_mask & (labels > 0.5)
            neg = pair_mask & ~pos
            pos_term = loss[pos].mean() if pos.any() else logits.sum() * 0.0
            neg_term = loss[neg].mean() if neg.any() else logits.sum() * 0.0
            loss = pos_term + neg_term
        else:
            loss = (loss * pair_mask.to(loss.dtype)).sum() / pair_mask.sum().clamp_min(1)
        if gold_kept is not None:
            # after the loss succeeded, so a run that logs this line really trained on the appended pairs
            note_relation_gold(gold_kept, gold_appended, int(gold_mask.sum()))
        return self.boundary_settings.relation_loss_weight * loss

    def _event_query_mask(self, batch, query_mask) -> Optional[torch.BoolTensor]:
        """``[B, Q]`` True for EVENT queries when separate_event_scorer is on (routing only), else ``None``."""
        if not self.boundary_settings.separate_event_scorer:
            return None
        return self._query_task_ids(batch, query_mask) == TASK_TYPES.index("events")

    def _anchor_query_mask(self, batch, query_mask) -> Optional[torch.BoolTensor]:
        """``[B, Q]`` True at natural-mode record anchor queries, else ``None``.

        Built from the batch's own `record_specs`; drives `record_anchor_injection_prob`
        so a gold trigger is in the training pool even late in the anneal.
        """
        specs = getattr(batch, "record_specs", None)
        if not specs:
            return None
        rows, width = query_mask.shape
        table = [[False] * width for _ in range(rows)]
        any_anchor = False
        for i, sample_specs in enumerate(specs[:rows]):
            for spec in sample_specs.values():
                if spec.mode == "natural" and 0 <= spec.anchor_query_id < width:
                    table[i][spec.anchor_query_id] = True
                    any_anchor = True
        if not any_anchor:
            return None
        return torch.tensor(table, dtype=torch.bool, device=query_mask.device)

    def _query_task_ids(self, batch, query_mask) -> Optional[torch.Tensor]:
        """``[B, Q]`` task-type index per query, or ``None`` if unavailable."""
        layouts = getattr(batch, "query_layouts", None)
        if layouts is None:
            return None
        order = {name: i for i, name in enumerate(TASK_TYPES)}
        rows, width = query_mask.shape
        table = [[-1] * width for _ in range(rows)]
        for i, layout in enumerate(layouts[:rows]):
            for spec in layout.queries:
                if spec.query_id < width:
                    table[i][spec.query_id] = order.get(spec.task_type, -1)
        host = torch.tensor(table, dtype=torch.long)
        if query_mask.device.type == "cuda":
            return host.pin_memory().to(query_mask.device, non_blocking=True)
        return host.to(query_mask.device)

    def _query_task_weights(self, batch, query_mask) -> Optional[torch.Tensor]:
        """``[B, Q]`` per-query scale on the whole span loss, or ``None``."""
        return self._query_task_table("task_loss_weights", batch, query_mask)

    def _query_task_pos_weights(self, batch, query_mask) -> Optional[torch.Tensor]:
        """``[B, Q, 1]`` per-query POSITIVE-class weight for the BCE, or ``None``.

        Trailing axis so it broadcasts across positions ``[B,Q,L+1]`` and
        candidates ``[B,Q,C]`` alike.
        """
        table = self._query_task_table("task_pos_weights", batch, query_mask)
        return None if table is None else table.unsqueeze(-1)

    def _query_task_table(self, setting, batch, query_mask) -> Optional[torch.Tensor]:
        """Build the ``[B, Q]`` per-query table for a task-keyed setting.

        Returns ``None`` whenever every configured value is 1.0, so the default
        configuration takes the exact pre-existing code path rather than a
        numerically-equivalent one. ``batch.query_layouts`` carries a ``QuerySpec``
        per query, and each spec already knows its ``task_type``.
        """
        weights = getattr(self.boundary_settings, setting, None)
        if not weights or all(float(w) == 1.0 for w in weights.values()):
            return None
        layouts = getattr(batch, "query_layouts", None)
        if layouts is None:
            return None
        # Assemble in Python, then move it in ONE non-blocking copy from pinned
        # memory. Two things this avoids, both measured under
        # torch.cuda.set_sync_debug_mode("error") on an H100:
        #   out[i, q] = ...  onto the device -> a host sync PER QUERY per forward
        #   torch.tensor(..., device=cuda)   -> one host sync per forward
        # (pageable H2D is synchronous). The weighted _reduce itself is clean.
        # This is the hot path the proposer guard exists for; free on CPU, not
        # on CUDA, and GPU is where this trains.
        rows, width = query_mask.shape
        table = [[1.0] * width for _ in range(rows)]
        for i, layout in enumerate(layouts[:rows]):
            for spec in layout.queries:
                if spec.query_id < width:
                    table[i][spec.query_id] = float(weights.get(spec.task_type, 1.0))
        host = torch.tensor(table, dtype=torch.float32)
        if query_mask.device.type == "cuda":
            return host.pin_memory().to(query_mask.device, non_blocking=True)
        return host.to(query_mask.device)

    # =========================================================================
    # Forward
    # =========================================================================

    def _absent_pool_task_ids(self, batch, query_mask, task_ids):
        """Task ids for the ABSENT-NEGATIVE POOL only -- never for per-task reporting.

        `absent_negatives_in_denominator` pools every query with no gold into its task's
        denominator, and `TASK_TYPES` puts the event ANCHOR (trigger) and the event ROLES in
        one `events` bucket. absneg2 measured those two halves moving in OPPOSITE directions:
        argument recall +0.0329 (754 gold arguments left "never found", 598 of them correct)
        against event_type recall -0.0818 and trigger recall -0.0468. Pooling absent anchors
        teaches the model not to PROPOSE event instances; pooling absent roles teaches it to
        RANK fillers.

        With scope "roles" the anchor queries are given -1, which the pooling code already
        treats as "join no pool and draw no pool" -- so anchors neither contribute absent
        candidates nor receive them. Returns `task_ids` unchanged under the default scope, so
        that path stays bit-identical.

        A SEPARATE TENSOR, deliberately: `query_task_ids` is also read by `reduce_by_task`
        and by the per-task diagnostic, and -1 there would silently drop anchors from the
        loss report.
        """
        if task_ids is None:
            return None
        if getattr(self.boundary_settings, "absent_negatives_scope", "all") != "roles":
            return task_ids
        specs = getattr(batch, "record_specs", None)
        if not specs:
            return task_ids
        out = task_ids.clone()
        width = out.shape[1]
        for b, per_task in enumerate(specs):
            if b >= out.shape[0] or not isinstance(per_task, dict):
                continue
            for spec in per_task.values():
                if getattr(spec, "task_type", None) != "events":
                    continue
                for field in getattr(spec, "fields", ()):
                    if field.is_anchor and 0 <= field.query_id < width:
                        out[b, field.query_id] = -1
        return out

    def _typed_margin_tables(self):
        """``(type -> bit, (event_type, role) -> allowed bits)``, built once from the map.

        A BITMASK because the map names 27 distinct entity types, which fits an int64 with
        room to spare, and membership then costs one AND. Returns None when the margin is
        off or no map is configured, which keeps the default path bit-identical.
        """
        if hasattr(self, "_typed_tables_cache"):
            return self._typed_tables_cache
        path = getattr(self.boundary_settings, "role_type_map", None)
        on = (self.boundary_settings.typed_margin_proposal_k > 0
              or self.boundary_settings.typed_margin_rerank_k > 0)
        tables = None
        if path and on:
            import json
            with open(path, encoding="utf-8") as fh:
                blob = json.load(fh)
            table = blob.get("role_types", blob)
            vocab, allowed = {}, {}
            for event_type, roles in table.items():
                for role, types in (roles or {}).items():
                    bits = 0
                    for t in types or ():
                        if t not in vocab:
                            vocab[t] = 1 << len(vocab)
                        bits |= vocab[t]
                    if bits:
                        allowed[(str(event_type), str(role))] = bits
            if allowed:
                tables = (vocab, allowed)
        self._typed_tables_cache = tables
        return tables

    def _typed_margin_inputs(self, batch, query_mask):
        """Per-batch inputs for the typed margin: allowed bits per query, typed spans.

        Returns ``(allowed_bits [B, Q], span_table [B, N, 3])`` or ``(None, None)``. A query
        with 0 allowed bits is UNCONSTRAINED -- the map has no opinion about it, and the
        margin must leave it completely alone.

        Event arguments live in ``record_specs``, not ``query_layouts``: with
        ``event_records: true`` an events group is compiled to a RecordSpec whose fields
        carry the query ids, so that is where (event_type, role) comes from.
        """
        tables = self._typed_margin_tables()
        specs = getattr(batch, "record_specs", None)
        typed_spans = getattr(batch, "typed_spans", None)
        if tables is None or not specs or not typed_spans:
            return None, None
        vocab, allowed = tables
        n_batch, n_query = query_mask.shape
        bits = torch.zeros((n_batch, n_query), dtype=torch.long)
        for b, per_task in enumerate(specs):
            if not isinstance(per_task, dict):
                continue
            for spec in per_task.values():
                if getattr(spec, "task_type", None) != "events":
                    continue
                for field in getattr(spec, "fields", ()):
                    got = allowed.get((str(spec.task_name), str(field.name)))
                    if got and 0 <= field.query_id < n_query:
                        bits[b, field.query_id] = got
        if not int(bits.any()):
            return None, None
        rows = []
        for b in range(n_batch):
            row = []
            for (start, end), types in (
                typed_spans[b] if b < len(typed_spans) else {}
            ).items():
                mask_bits = 0
                for t in types:
                    mask_bits |= vocab.get(t, 0)
                if mask_bits:
                    row.append((start, end, mask_bits))
            rows.append(row)
        width = max((len(r) for r in rows), default=0)
        if width == 0:
            return None, None
        table = torch.full((n_batch, width, 3), -1, dtype=torch.long)
        for b, row in enumerate(rows):
            if row:
                table[b, : len(row)] = torch.tensor(row, dtype=torch.long)
        device = query_mask.device
        return bits.to(device), table.to(device)

    def forward(
        self,
        batch,
        *,
        return_candidates: bool = True,
        return_individual_losses: bool = False,
        gold_injection_prob: Optional[float] = None,
        collect_diagnostics: Optional[bool] = None,
    ) -> ExtractorOutput:
        core = self._encode_core(batch)
        targets = getattr(batch, "targets", None)
        if targets is None and self.training:
            targets = self._targets_from_structure(batch, core)
        if targets is not None:
            target_lengths = core["text_lengths"].to(
                targets.mention_pairs.device
            )
            validate_masked_spans(
                targets.mention_pairs,
                targets.mention_mask,
                target_lengths,
                name="mention_pairs",
            )
            # Move to the model device regardless of origin: collator targets
            # arrive on CPU, and the fallback path (_targets_from_structure ->
            # pad_target_graphs) also allocates on CPU. Either must meet the
            # accelerator logits, so normalize here.
            targets = targets.to(core["text_states"].device)
            if self.guide_scores is not None and self.training:
                targets.guide_scores = build_sparse_guide(
                    batch, targets, self.guide_scores, core["text_states"].device
                )

        if core["query_states"].shape[1] > 0:
            output = self.boundary_head(
                core["text_states"], core["text_mask"],
                core["query_states"], core["query_mask"],
                targets, return_candidates=return_candidates,
                gold_injection_prob=gold_injection_prob,
                collect_diagnostics=collect_diagnostics,
                query_weights=self._query_task_weights(batch, core["query_mask"]),
                query_pos_weights=self._query_task_pos_weights(
                    batch, core["query_mask"]
                ),
                query_task_ids=(
                    # Needed for the DIAGNOSTIC per-task split, and independently by
                    # absent-negative pooling, which is per task and refuses to run without
                    # them. Computing them does NOT switch the diagnostics on -- see
                    # `want_task_losses` below, which still gates on `report_task_losses`.
                    self._query_task_ids(batch, core["query_mask"])
                    if (getattr(self.boundary_settings, "report_task_losses", False)
                        or self.boundary_settings.absent_negatives_in_denominator)
                    else None
                ),
                **dict(zip(
                    ("typed_allowed_bits", "typed_span_table"),
                    self._typed_margin_inputs(batch, core["query_mask"]),
                )),
                absent_task_ids=self._absent_pool_task_ids(
                    batch, core["query_mask"],
                    self._query_task_ids(batch, core["query_mask"])
                    if self.boundary_settings.absent_negatives_in_denominator else None,
                ),
                event_queries=self._event_query_mask(batch, core["query_mask"]),
                anchor_query_mask=(
                    self._anchor_query_mask(batch, core["query_mask"])
                    if self.training else None
                ),
            )
            if output.candidates is not None:
                validate_candidate_indices(
                    output.candidates.indices,
                    output.candidates.valid_mask,
                    core["text_lengths"],
                )
        else:
            # Classification-only batch: no extractive queries to score.
            output = ExtractorOutput(
                candidates=None,
                total_loss=None,
                loss=None,
                losses={},
                batch_size=len(batch),
            )

        cls_loss = _finite_loss_term(self._classification_loss(batch, core))

        record_loss = None
        if (
            self.enable_records
            and self.training
            and targets is not None
            and getattr(targets, "records", None) is not None
            and output.candidates is not None
            and output.candidates.candidate_states is not None
        ):
            try:
                record_loss = self._record_loss(batch, core, output.candidates, targets)
            except RuntimeError as exc:
                if is_fatal_device_error(exc):
                    raise
                if isinstance(exc, torch.cuda.OutOfMemoryError) and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                _note_dropped_aux_loss("record_runtime_error")
                logger.warning(
                    "Dropped record auxiliary loss after RuntimeError: %s", exc
                )
                record_loss = None
        coref_loss = None
        if (self.mention_link is not None and self.training
                and self.boundary_settings.entity_coref_link_weight > 0 and getattr(batch, "coref_mentions", ())):
            loss, n_pairs = batch_loss(self.mention_link, core["text_states"], batch.coref_mentions,
                                       self.boundary_settings.entity_coref_link_negatives)
            coref_loss = _finite_loss_term(loss) if n_pairs else None
        relation_loss = None
        if self.enable_relations and self.training and output.candidates is not None:
            try:
                relation_loss = self._relation_loss(
                    batch, core, output.candidates, targets
                )
            except RuntimeError as exc:
                if is_fatal_device_error(exc):
                    raise
                _note_dropped_aux_loss("relation_runtime_error")
                logger.warning(
                    "Dropped relation auxiliary loss after RuntimeError: %s", exc
                )
                relation_loss = None
        if record_loss is not None:
            record_loss = {
                name: _finite_loss_term(value)
                for name, value in record_loss.items()
            }
        if relation_loss is not None:
            relation_loss = _finite_loss_term(relation_loss)

        # Explicit supervision flag. ``bool(tensor)`` on a loss is wrong in
        # principle (a device sync that also conflates "zero loss" with "no
        # loss"), so decide from the presence of classification queries rather
        # than the value of ``cls_loss``.
        has_cls_supervision = any(bool(specs) for specs in core["cls_specs"])
        has_supervision = (
            targets is not None
            or has_cls_supervision
            or record_loss is not None
            or relation_loss is not None
            or coref_loss is not None
        )
        if has_supervision:
            span_total = (
                _finite_loss_term(output.total_loss)
                if output.total_loss is not None
                else torch.zeros((), device=cls_loss.device)
            )
            combined = span_total + cls_loss
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                combined = combined + self._head_touch(cls_loss.device)
            if record_loss is not None:
                combined = combined + record_loss["total"]
            if relation_loss is not None:
                combined = combined + relation_loss
            if coref_loss is not None:
                combined = combined + self.boundary_settings.entity_coref_link_weight * coref_loss
            output.total_loss = combined
            output.loss = combined
            if output.losses is not None:
                output.losses["classification_loss"] = cls_loss
                if record_loss is not None:
                    output.losses["record_object_loss"] = record_loss["object"]
                    output.losses["record_field_loss"] = record_loss["field"]
                if relation_loss is not None:
                    output.losses["relation_loss"] = relation_loss
                if coref_loss is not None:
                    output.losses["entity_coref_loss"] = coref_loss
        return output

    def enable_mention_link(self) -> None:
        """Add the entity-mention coreference link (a warm start from a checkpoint without it). Call before
        the optimizer is built, or its parameters are never updated."""
        if self.mention_link is None:
            ref = next(self.parameters())
            self.mention_link = MentionLink(self.hidden_size, self.boundary_settings.record_dim,
                                            self.boundary_settings.coref_link_distance,
                                            self.boundary_settings.coref_link_distance_dim).to(device=ref.device, dtype=ref.dtype)

    def _record_loss(self, batch, core, candidates, targets) -> Dict[str, torch.Tensor]:
        """Aggregate record object + field-assignment losses across the batch."""
        from gliner2.models.boundary.records import (
            compute_dense_batch_loss,
            compute_dense_group_loss,
            compute_group_loss,
        )

        device = core["query_states"].device
        obj_total = torch.zeros((), device=device)
        field_total = torch.zeros((), device=device)
        object_count = 0
        field_count = 0
        neg_total = torch.zeros((), device=device)
        neg_count = 0
        col_total = torch.zeros((), device=device)
        col_count = 0
        coref_total = torch.zeros((), device=device)
        coref_count = 0
        record_specs = getattr(batch, "record_specs", ())
        per_sample_records = targets.records  # List[List[RecordTarget]]
        packed_records = getattr(targets, "record_targets", None)
        weight = self.boundary_settings.record_loss_weight
        if (
            self.boundary_settings.candidate_pool == "shared"
            and isinstance(packed_records, tuple)
            and len(packed_records) >= 9
        ):
            packed_spans, packed_mask, record_mask = packed_records[:3]
            dense = self.record_decoder.forward_groups_dense(
                core["query_states"], candidates, packed_records[3:9]
            )
            gold_indicator = (
                (
                    packed_spans.unsqueeze(-2)
                    == dense.pool_spans[:, None, None, None, None, :, :]
                ).all(-1)
                & packed_mask.unsqueeze(-1)
            ).any(-2)
            gold_indicator &= dense.field_membership.unsqueeze(2)
            try:
                losses = compute_dense_batch_loss(
                    dense,
                    gold_indicator,
                    record_mask,
                    has_gold=packed_mask.any(-1),
                    split_positive_negative=self.boundary_settings.pair_split_reduction,
                )
            except TargetCapacityError:
                _note_dropped_aux_loss("record_target_capacity")
                return {
                    "total": obj_total,
                    "object": obj_total,
                    "field": field_total,
                }
            object_mean = losses["object_loss"]
            field_mean = losses["field_loss"]
            return {
                "total": weight * (object_mean + field_mean),
                "object": object_mean,
                "field": field_mean,
            }

        for i in range(len(batch)):
            if i >= len(record_specs):
                continue
            specs = record_specs[i]
            if not specs:
                continue
            sample_records = (
                per_sample_records[i] if i < len(per_sample_records) else []
            )
            query_states_i = core["query_states"][i]
            sample_cluster_ctx = None
            if (
                getattr(self.record_decoder, "cluster_ctx", None) is not None
                and getattr(batch, "coref_mentions", ())
                and i < len(batch.coref_mentions)
                and batch.coref_mentions[i]
            ):
                from gliner2.models.boundary.records import build_cluster_context

                offset_i = core["word_offsets"][i]
                text_len_i = len(batch.start_mappings[i]) if i < len(batch.start_mappings) else (
                    core["text_states"].shape[1] - offset_i
                )
                doc_states_i = core["text_states"][i, offset_i : offset_i + text_len_i]
                sample_cluster_ctx = build_cluster_context(
                    doc_states_i, batch.coref_mentions[i], offset_i
                )
            sample_sentence_ids = None
            if (
                hasattr(self.record_decoder, "needs_sentence_ids")
                and self.record_decoder.needs_sentence_ids()
            ):
                from gliner2.models.boundary.records import build_word_sentence_ids

                sample_sentence_ids = build_word_sentence_ids(
                    batch, i, core["word_offsets"][i], device
                )
            sample_token_states = None
            sample_token_cache = None
            if (
                hasattr(self.record_decoder, "needs_token_states")
                and self.record_decoder.needs_token_states()
            ):
                t_len_i = int(core["text_lengths"][i].item())
                sample_token_states = core["text_states"][i, :t_len_i]
                if hasattr(self.record_decoder, "prepare_token_state_cache"):
                    sample_token_cache = self.record_decoder.prepare_token_state_cache(
                        sample_token_states
                    )
            sample_ent_role_cache = None
            if (
                (
                    getattr(self.record_decoder, "seed_roles_from_entities", False)
                    or getattr(self.record_decoder, "role_entity_compat", None) is not None
                )
                and hasattr(self.record_decoder, "prepare_entity_role_cache")
            ):
                from gliner2.models.boundary.records import extract_entity_query_ids

                ent_qids = extract_entity_query_ids(batch, i)
                if ent_qids:
                    sample_ent_role_cache = self.record_decoder.prepare_entity_role_cache(
                        query_states_i, candidates, i, ent_qids, doc_offset=core["word_offsets"][i]
                    )
            for group_index, (task_index, spec) in enumerate(specs.items()):
                recs = [r for r in sample_records if r.task_index == task_index]
                try:
                    if self.boundary_settings.candidate_pool == "shared":
                        group = self.record_decoder.forward_group_dense(
                            spec, query_states_i, candidates, i
                        )
                        gold_indicator = None
                        if isinstance(packed_records, tuple):
                            packed_spans, packed_mask, _ = packed_records[:3]
                            spans = packed_spans[
                                i, group_index, :len(recs), :len(spec.fields)
                            ]
                            span_mask = packed_mask[
                                i, group_index, :len(recs), :len(spec.fields)
                            ]
                            gold_indicator = (
                                (
                                    spans.unsqueeze(-2)
                                    == group.pool_spans[None, None, None, :, :]
                                ).all(-1)
                                & span_mask.unsqueeze(-1)
                            ).any(-2)
                            gold_indicator = (
                                gold_indicator
                                & group.field_membership.unsqueeze(0)
                            )
                        losses = compute_dense_group_loss(
                            group, recs, gold_indicator=gold_indicator
                        )
                    else:
                        fg_kwargs: Dict[str, Any] = {}
                        if sample_cluster_ctx:
                            fg_kwargs["cluster_context"] = sample_cluster_ctx
                        if sample_sentence_ids is not None:
                            fg_kwargs["sentence_ids"] = sample_sentence_ids
                        if sample_token_states is not None:
                            fg_kwargs["token_states"] = sample_token_states
                        if sample_token_cache is not None:
                            fg_kwargs["token_state_cache"] = sample_token_cache
                        if sample_ent_role_cache is not None:
                            fg_kwargs["entity_role_cache"] = sample_ent_role_cache
                        if fg_kwargs:
                            group = self.record_decoder.forward_group(
                                spec, query_states_i, candidates, i, **fg_kwargs
                            )
                        else:
                            group = self.record_decoder.forward_group(
                                spec, query_states_i, candidates, i
                            )
                        # The keyword only when ON, so the default call is exactly the historical
                        # (group, recs) -- spies and contracts written against it keep working.
                        opts = {k: v for k, v in (
                            ("negative_instances", self.boundary_settings.record_negative_instances),
                            ("role_hard_negatives", self.boundary_settings.record_role_hard_negatives),
                            ("coreferent_ownership", self.boundary_settings.record_coreferent_ownership),
                            ("coref_negatives", self.boundary_settings.record_coref_link_negatives
                             if self.boundary_settings.record_coref_link_weight > 0 else 0),
                            ("column_negatives", self.boundary_settings.record_link_column_negatives
                             if self.boundary_settings.record_link_column_weight > 0 else 0),
                            ("column_siblings", self.boundary_settings.record_link_column_siblings),
                            ("drop_anchor_field", self.boundary_settings.record_drop_anchor_field_loss),
                        ) if v}
                        if self.boundary_settings.record_empty_role_weight != 1.0:
                            opts["empty_role_weight"] = self.boundary_settings.record_empty_role_weight
                        losses = compute_group_loss(group, recs, **opts)
                except TargetCapacityError as err:
                    _note_dropped_aux_loss("record_target_capacity")
                    logger.warning(
                        "record loss skipped task=%s index=%s: %s",
                        spec.task_name, task_index, err,
                    )
                    continue
                group_object_count = int(losses.get("object_count", 1))
                group_field_count = int(losses.get("field_count", 1))
                # task_loss_weights with scope "all" reaches the record loss here:
                # the group's means enter the pooled totals scaled by its task-type
                # weight while the denominators stay unweighted, so `events: 2.0`
                # is a real dose on the event record term against the span losses,
                # not a re-normalized share that cancels when one task dominates.
                # Scope "span" (default) leaves this accumulation bit-identical.
                task_w = 1.0
                if (
                    getattr(self.boundary_settings, "task_loss_weight_scope", "span") == "all"
                    and self.boundary_settings.task_loss_weights
                ):
                    task_w = float(
                        self.boundary_settings.task_loss_weights.get(spec.task_type, 1.0)
                    )
                obj_total = (
                    obj_total + losses["object_loss"] * group_object_count * task_w
                )
                field_total = (
                    field_total + losses["field_loss"] * group_field_count * task_w
                )
                object_count += group_object_count
                field_count += group_field_count
                if "negative_count" in losses:
                    neg_total = neg_total + losses["negative_loss"] * losses["negative_count"]
                    neg_count += losses["negative_count"]
                if "column_count" in losses:
                    col_total = col_total + losses["column_loss"] * losses["column_count"]
                    col_count += losses["column_count"]
                if "coref_count" in losses:
                    coref_total = coref_total + losses["coref_loss"] * losses["coref_count"]
                    coref_count += losses["coref_count"]

        obj = obj_total / max(object_count, 1)
        field = field_total / max(field_count, 1)
        if neg_count:
            # Negative instances: their OWN mean, weighted, never in the gold denominator.
            field = field + self.boundary_settings.record_negative_weight * neg_total / neg_count
        if col_count:
            # The junction column loss: its OWN mean, weighted, never in the gold denominator.
            field = field + self.boundary_settings.record_link_column_weight * col_total / col_count
        if coref_count:
            # The coreference link loss: its OWN mean, weighted, never in the gold denominator.
            field = field + self.boundary_settings.record_coref_link_weight * coref_total / coref_count
        return {"object": obj, "field": field, "total": weight * (obj + field)}

    def score_candidates(
        self, batch, *, return_auxiliary_logits: bool = False
    ) -> Union[CandidateTensorBatch, Tuple[CandidateTensorBatch, Dict[str, torch.Tensor]]]:
        """Score sparse boundary candidates for ``batch``.

        By default returns the :class:`CandidateTensorBatch`. When
        ``return_auxiliary_logits=True`` returns ``(candidates, aux)`` where
        ``aux`` carries the boundary marginals backing those candidates:
        ``start_logits``/``end_logits`` (``[B, Q, L+1]``) and ``inside_logits``
        (``[B, Q, L]``, ``None`` when inside evidence is disabled).
        """
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                output = self.forward(batch, return_candidates=True)
        finally:
            self.train(was_training)
        if not return_auxiliary_logits:
            return output.candidates
        aux = {
            "start_logits": output.start_logits,
            "end_logits": output.end_logits,
            "inside_logits": output.inside_logits,
        }
        return output.candidates, aux

    def score_explicit_spans(
        self,
        encoded: EncodedBatch,
        indices: torch.LongTensor,
        valid_mask: Optional[torch.BoolTensor] = None,
    ) -> torch.Tensor:
        """Score explicit spans in an already encoded batch.

        This architecture-aware public primitive bypasses proposal top-k while
        preserving the checkpoint's proposal compatibility and pair reranker.
        """
        return self.boundary_head.score_explicit_spans(
            encoded.text_states,
            encoded.text_mask,
            encoded.query_states,
            encoded.query_mask,
            indices,
            valid_mask,
        )

    # =========================================================================
    # Serialization
    # =========================================================================

    def push_to_hub(self, repo_id: str, private: bool = True):
        """Save and upload this boundary checkpoint to the Hugging Face Hub."""
        from huggingface_hub import HfApi

        with tempfile.TemporaryDirectory() as tmp_dir:
            self.save_pretrained(tmp_dir)
            api = HfApi()
            api.create_repo(repo_id=repo_id, private=private, exist_ok=True)
            return api.upload_folder(repo_id=repo_id, folder_path=tmp_dir)

    def save_pretrained(self, save_directory: str, **kwargs):
        from safetensors.torch import save_file

        if self.encoder is None:
            raise ValueError("cannot save a boundary model built with load_encoder=False")
        os.makedirs(save_directory, exist_ok=True)
        self.config.architecture = "boundary"
        self.config.architectures = [type(self).__name__]
        self.config.save_pretrained(save_directory)
        from gliner2.models.base import rewrite_config_as_utf8
        rewrite_config_as_utf8(save_directory)

        encoder_config_path = os.path.join(save_directory, "encoder_config")
        os.makedirs(encoder_config_path, exist_ok=True)
        self.encoder.config.save_pretrained(encoder_config_path)

        save_file(self.state_dict(), os.path.join(save_directory, "model.safetensors"))
        self.processor.tokenizer.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, repo_or_dir: str, **kwargs):
        config = kwargs.pop("config", None)
        model_options, hub_kwargs = split_load_kwargs(
            kwargs, context=f"{cls.__name__}.from_pretrained"
        )
        quantize = model_options.pop("quantize", False)
        compile_model = model_options.pop("compile", False)
        map_location = model_options.pop("map_location", None)
        attention_backend, use_flashdeberta = pop_attention_backend(
            model_options
        )
        disentangled_flash_options = pop_disentangled_flash_options(model_options)
        word_splitter = model_options.pop("word_splitter", None)
        trust_remote_code = bool(model_options.pop("trust_remote_code", False))

        if config is None:
            config = cls.config_class.from_pretrained(
                checkpoint_file(repo_or_dir, "config.json", hub_kwargs)
            )
        word_splitter = configured_word_splitter(config, word_splitter)
        encoder_config = AutoConfig.from_pretrained(
            checkpoint_file(
                repo_or_dir, "encoder_config/config.json", hub_kwargs
            )
        )
        tokenizer_source, tokenizer_kwargs = tokenizer_load_target(repo_or_dir, hub_kwargs)
        tokenizer = load_extractor_tokenizer(tokenizer_source, **tokenizer_kwargs)
        load_device = resolve_safetensors_device(map_location)
        if load_device != "cpu":
            try:
                state_dict = load_checkpoint_state_dict(
                    repo_or_dir, hub_kwargs, device=load_device
                )
            except TypeError:
                state_dict = load_checkpoint_state_dict(repo_or_dir, hub_kwargs)
        else:
            state_dict = load_checkpoint_state_dict(repo_or_dir, hub_kwargs)

        used_meta = False
        if can_use_meta_init(state_dict, encoder_config, tokenizer):
            try:
                with torch.device("meta"):
                    model = cls(
                        config,
                        encoder_config=encoder_config,
                        tokenizer=tokenizer,
                        use_flashdeberta=use_flashdeberta,
                        word_splitter=word_splitter,
                        trust_remote_code=trust_remote_code,
                    )
                if len(model.processor.tokenizer) == state_dict[
                    next(
                        k
                        for k in state_dict
                        if k.startswith("encoder.")
                        and k.endswith("word_embeddings.weight")
                    )
                ].shape[0]:
                    model.load_state_dict(state_dict, assign=True)
                    target_dev = next(iter(state_dict.values())).device
                    if materialize_meta_buffers(model, target_dev):
                        used_meta = True
            except Exception:
                used_meta = False

        if not used_meta:
            model = cls(
                config,
                encoder_config=encoder_config,
                tokenizer=tokenizer,
                use_flashdeberta=use_flashdeberta,
                word_splitter=word_splitter,
                trust_remote_code=trust_remote_code,
            )
            reconcile_encoder_embeddings(model, state_dict)
            try:
                model.load_state_dict(state_dict)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Checkpoint at {repo_or_dir!r} does not match this model's "
                    "boundary-head configuration. Parameter-changing flags such as "
                    "enable_span_content, enable_rotary_endpoints, "
                    "boundary_attention_layers, query_conditioned_inside_weight, "
                    "endpoint_difference_features, multihead_pair_compat_heads, "
                    # NOT candidate_pool. It changes no tensor (measured 2026-09-17:
                    # 340 keys both ways, none reshaped), so it can never raise the
                    # error this list is explaining -- naming it here only sends the
                    # next investigation after the wrong flag. pool_boundary_top_k and
                    # pool_size, which SIZE this same module, do belong.
                    "pool_boundary_top_k, pool_size, "
                    "candidate_attention_layers, candidate_attention_heads, "
                    "query_attention_layers, "
                    "enable_abstention, enable_count_head, enable_records, and "
                    "enable_relations must match the training configuration. "
                    f"Original error:\n{exc}"
                ) from exc

        model.config._name_or_path = repo_or_dir
        model.name_or_path = repo_or_dir
        return apply_post_load_options(
            model,
            map_location=map_location,
            quantize=quantize,
            compile_model=compile_model,
            compile_dynamic=True,
            attention_backend=attention_backend,
            disentangled_flash_options=disentangled_flash_options,
        )


__all__ = [
    "BoundaryHead",
    "BoundaryExtractorModel",
    "decode_candidates",
    "proposal_settings_from_head",
]
