"""Records and events for the boundary architecture: production instance head.

This module implements **Instance Formation and Record Disambiguation**. It
replaces count-first structure decoding with *instance identity* plus
*field-to-instance assignment* built on the same sparse boundary candidates
(no dense grids, no count head):

* **Anchor-driven (natural):** every detected anchor candidate seeds one record
  instance; each non-anchor field candidate is scored against every instance
  with an explicit ``ABSENT`` alternative.
* **Latent anchor:** no declared anchor - a learned selector scores each
  candidate as a potential instance seed, supervised only by record grouping.
* **Anchorless:** document-conditioned learned instance queries cross-attend the
  candidate states and predict object/``NO_OBJECT`` plus per-field pointers.

The low-level primitives ``FieldAssignmentScorer`` and ``RecordSetDecoder`` are
retained (and unit-tested) as building blocks; ``RecordHead`` is the integrated,
schema-aware module used by :class:`BoundaryExtractorModel` and the engine.

Record *count* is never predicted; it is derived from selected instances by the
global decoder implemented below.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

from gliner2.models.boundary.distance_bias import build_distance_bias

from gliner2.models.candidates import CandidateSet
from gliner2.models.boundary.constants import MASK_LOGIT
from gliner2.models.boundary.validation import (
    filter_match_indices,
    safe_query_ids,
)
from gliner2.processing.records import FieldCardinality, RecordFieldSpec, RecordSpec
from gliner2.processing.targets import RecordTarget, TargetCapacityError

logger = logging.getLogger(__name__)
from gliner2.training.matching import (
    build_dense_record_matching_cost,
    linear_sum_assignment,
)


# =============================================================================
# Backward-compatible low-level primitives
# =============================================================================

@dataclass(frozen=True)
class InstanceCandidate:
    """One record/event instance seeded by an anchor (trigger) span."""

    anchor_query_id: int
    anchor_start: int
    anchor_end: int
    score: float


@dataclass
class InstanceCandidateBatch:
    """Padded anchor instances for a batch: states ``[B, N, H]`` + mask ``[B, N]``."""

    states: torch.Tensor
    mask: torch.BoolTensor


def create_anchor_instances(
    anchor_candidates: CandidateSet,
    anchor_query_id: int,
) -> Tuple[InstanceCandidate, ...]:
    """One :class:`InstanceCandidate` per surviving anchor candidate."""
    instances: List[InstanceCandidate] = []
    for start, end, logit in anchor_candidates.for_query(anchor_query_id):
        instances.append(InstanceCandidate(anchor_query_id, start, end, float(logit)))
    return tuple(instances)


class FieldAssignmentScorer(nn.Module):
    """Score assigning each field candidate to each anchor instance.

    Returns ``[B, N, F, C]`` edge logits (anchor N x field F x candidate C).
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.anchor_proj = nn.Linear(hidden_size, hidden_size)
        self.field_proj = nn.Linear(hidden_size, hidden_size)

    def forward(
        self,
        instance_candidates: InstanceCandidateBatch,
        field_candidate_states: torch.Tensor,   # [B, F, C, H]
        field_query_states: torch.Tensor,       # [B, F, H]
    ) -> torch.Tensor:
        anchor = self.anchor_proj(instance_candidates.states)          # [B, N, H]
        field_q = self.field_proj(field_query_states)                  # [B, F, H]
        query = anchor[:, :, None, :] + field_q[:, None, :, :]         # [B, N, F, H]
        logits = torch.einsum("bnfh,bfch->bnfc", query, field_candidate_states)
        return logits


@dataclass
class RecordSetOutput:
    """Set-decoder output.

    Shapes (``B`` samples, ``I`` instance queries, ``F`` fields, ``C`` candidates):
        object_logits:        [B, I]       object / no-object
        field_pointer_logits: [B, I, F, C] pointer over field candidates
    """

    object_logits: torch.Tensor
    field_pointer_logits: torch.Tensor


class RecordSetDecoder(nn.Module):
    """Fixed instance queries -> object + per-field candidate pointers.

    Object logits are conditioned on the document/schema by cross-attending the
    learned instance queries over the field-candidate states, so the predicted
    record count is input-dependent (well beyond the legacy 19-instance cap).
    """

    def __init__(self, hidden_size: int, instance_queries: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.instance_queries = instance_queries
        self.instance_embed = nn.Parameter(torch.randn(instance_queries, hidden_size) * 0.02)
        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.object_head = nn.Linear(hidden_size, 1)
        self.inst_proj = nn.Linear(hidden_size, hidden_size)
        self.field_proj = nn.Linear(hidden_size, hidden_size)

    def _condition(
        self,
        inst: torch.Tensor,                      # [B, I, H]
        field_candidate_states: torch.Tensor,    # [B, F, C, H]
        field_mask: Optional[torch.BoolTensor],   # [B, F, C]
    ) -> torch.Tensor:
        b, f, c, h = field_candidate_states.shape
        ctx = field_candidate_states.reshape(b, f * c, h)              # [B, FC, H]
        q = self.q_proj(inst)                                          # [B, I, H]
        k = self.k_proj(ctx)                                          # [B, FC, H]
        v = self.v_proj(ctx)
        attn = torch.einsum("bih,bjh->bij", q, k) / math.sqrt(h)       # [B, I, FC]
        if field_mask is not None:
            m = field_mask.reshape(b, 1, f * c)
            attn = attn.masked_fill(~m, float("-inf"))
            # A fully-masked instance row would produce NaNs; guard it.
            all_masked = ~m.any(dim=-1, keepdim=True)
            attn = attn.masked_fill(all_masked.expand_as(attn), 0.0)
        weights = torch.softmax(attn, dim=-1)
        pooled = torch.einsum("bij,bjh->bih", weights, v)             # [B, I, H]
        return inst + pooled

    def forward(
        self,
        field_query_states: torch.Tensor,        # [B, F, H]
        field_candidate_states: torch.Tensor,    # [B, F, C, H]
        field_mask: Optional[torch.BoolTensor] = None,  # [B, F, C]
    ) -> RecordSetOutput:
        b = field_candidate_states.shape[0]
        inst = self.instance_embed.unsqueeze(0).expand(b, -1, -1)     # [B, I, H]
        inst = self._condition(inst, field_candidate_states, field_mask)
        inst_h = self.inst_proj(inst)                                  # [B, I, H]

        object_logits = self.object_head(inst).squeeze(-1)            # [B, I]

        field_q = self.field_proj(field_query_states)                 # [B, F, H]
        query = inst_h[:, :, None, :] + field_q[:, None, :, :]        # [B, I, F, H]
        logits = torch.einsum("bifh,bfch->bifc", query, field_candidate_states)
        if field_mask is not None:
            logits = logits.masked_fill(~field_mask[:, None, :, :], float("-inf"))
        return RecordSetOutput(object_logits=object_logits, field_pointer_logits=logits)


# =============================================================================
# Integrated, schema-aware record head
# =============================================================================

@dataclass
class RecordGroupOutput:
    """Per-(sample, record group) decoder output consumed by loss + decode.

    ``assign_logits[f]`` has shape ``[Ni, 1 + Cf]``; column 0 is the explicit
    ``ABSENT`` alternative and columns ``1..Cf`` align with ``field_spans[f]``.
    """

    spec: RecordSpec
    object_logits: torch.Tensor                 # [Ni]
    assign_logits: List[torch.Tensor]           # per field: [Ni, 1 + Cf]
    field_query_ids: List[int]
    field_specs: List[RecordFieldSpec]
    field_spans: List[torch.LongTensor]         # per field: [Cf, 2] half-open
    field_cand_mask: List[torch.BoolTensor]     # per field: [Cf]
    field_cand_logits: List[torch.Tensor]       # per field: [Cf] pair logits
    # For natural/latent modes, the (field_index, candidate_index) seed of each
    # instance; None entries for anchorless learned queries.
    instance_seed: List[Optional[Tuple[int, int]]]
    instance_spans: List[Optional[Tuple[int, int]]]
    # [Ni, Ni] trigger x trigger coreference logits (record_coref_link, natural mode); None when off.
    coref_logits: Optional[torch.Tensor] = None
    max_field_tokens: int = 0

    @property
    def num_instances(self) -> int:
        return int(self.object_logits.shape[0])


@dataclass
class DenseRecordGroupOutput:
    """Shared-pool training representation with no ragged candidate axis."""

    spec: RecordSpec
    object_logits: torch.Tensor              # [I]
    assign_logits: torch.Tensor              # [I,F,1+C_doc]
    instance_mask: torch.BoolTensor           # [I]
    field_membership: torch.BoolTensor        # [F,C_doc]
    pool_spans: torch.LongTensor              # [C_doc,2]
    field_specs: Tuple[RecordFieldSpec, ...]
    field_query_ids: torch.LongTensor         # [F]
    instance_pool_index: torch.LongTensor     # [I], -1 for learned queries

    @property
    def num_instances(self) -> int:
        return self.object_logits.shape[0]


@dataclass
class DenseRecordBatchOutput:
    """Fully batched shared-pool record representation."""

    object_logits: torch.Tensor          # [B,R,I]
    assign_logits: torch.Tensor          # [B,R,I,F,1+C]
    instance_mask: torch.BoolTensor      # [B,R,I]
    field_membership: torch.BoolTensor   # [B,R,F,C]
    pool_spans: torch.LongTensor         # [B,C,2]
    field_mask: torch.BoolTensor         # [B,R,F]
    scalar_fields: torch.BoolTensor      # [B,R,F]
    modes: torch.LongTensor              # [B,R]
    anchor_fields: torch.LongTensor      # [B,R]
    group_mask: torch.BoolTensor         # [B,R]


def _build_prefix_sum(proj_tokens: torch.Tensor) -> torch.Tensor:
    """Build ``[L + 1, r]`` float32 cumulative sum for O(1) half-open interval means."""
    r = proj_tokens.shape[-1]
    acc = proj_tokens.float().cumsum(dim=0)
    return torch.cat([acc.new_zeros((1, r)), acc], dim=0)


def _interval_mean_from_prefix(
    prefix: torch.Tensor,
    starts: torch.Tensor,
    ends: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute arithmetic mean over ``[starts, ends)`` in O(1) per interval (0 when empty)."""
    total_len = max(prefix.shape[0] - 1, 0)
    if total_len == 0:
        return prefix.new_zeros((*starts.shape, prefix.shape[-1]), dtype=out_dtype)
    s = starts.clamp(0, total_len)
    e = ends.clamp(0, total_len)
    valid = e > s
    e_safe = torch.where(valid, e, s)
    diff = prefix[e_safe] - prefix[s]
    lengths = (e_safe - s).clamp_min(1).unsqueeze(-1).to(diff.dtype)
    return (diff / lengths).to(dtype=out_dtype)


class RecordSpanContentResidual(nn.Module):
    """Zero-initialized O(1) prefix-sum interior span-content residual for RecordHead candidates.

    ``proj_in`` (Kaiming-initialized) projects token states to ``content_dim``, pools any
    half-open span ``[start, end)`` in O(1) via float32 cumulative prefix sums, applies GELU,
    and projects back via zero-initialized ``proj_out`` so step-0 outputs are bit-identical
    and step-0 ``proj_out`` gradients have full rank ``content_dim``.
    """

    def __init__(self, hidden_size: int, content_dim: int, device=None, dtype=None) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.content_dim = max(int(content_dim), 1)
        fork = torch.Generator(device="cpu").manual_seed(
            torch.initial_seed() % (2 ** 63) + 23 * self.content_dim
        )
        p_in = nn.Linear(hidden_size, self.content_dim, device="meta").to_empty(device="cpu")
        nn.init.kaiming_uniform_(p_in.weight, a=math.sqrt(5), generator=fork)
        bound = 1.0 / math.sqrt(max(hidden_size, 1))
        nn.init.uniform_(p_in.bias, -bound, bound, generator=fork)
        p_out = nn.Linear(self.content_dim, hidden_size, device="meta").to_empty(device="cpu")
        nn.init.zeros_(p_out.weight)
        nn.init.zeros_(p_out.bias)
        if device is not None or dtype is not None:
            p_in = p_in.to(device=device, dtype=dtype)
            p_out = p_out.to(device=device, dtype=dtype)
        self.proj_in = p_in
        self.proj_out = p_out

    def build_prefix(self, token_states: torch.Tensor) -> torch.Tensor:
        proj = self.proj_in(token_states.to(dtype=self.proj_in.weight.dtype))
        return _build_prefix_sum(proj)

    def enrich_from_prefix(
        self,
        cand_states: torch.Tensor,
        cand_spans: torch.Tensor,
        prefix: torch.Tensor,
    ) -> torch.Tensor:
        if cand_states.shape[0] == 0:
            return cand_states
        pooled = _interval_mean_from_prefix(
            prefix,
            cand_spans[:, 0],
            cand_spans[:, 1],
            self.proj_out.weight.dtype,
        )
        delta = self.proj_out(F.gelu(pooled)).to(dtype=cand_states.dtype)
        return cand_states + delta


class TriggerLink(nn.Module):
    """Trigger x trigger COREFERENCE link: are instances i and j mentions of ONE event? (COREFERENT_LINK_SPEC.md)

    s_ij = <W t_i, W t_j> / sqrt(d) + w * log1p(token distance) + b, symmetric. Reads instance states
    only -- the argument-score rows separate coreferent pairs at AUC 0.468 (below chance), because the
    role term is identical for every trigger; the inst_proj states already sit at 0.709 untrained, so W
    is initialised FROM inst_proj (``init_from``). Nothing else reads it: with it off or on, every other
    loss and score is unchanged. Optional ``sent_dist`` adds a zero-initialized 2-feature sentence
    MLP on ``(same_sentence, log1p_sentence_distance)`` via ``enable_sentence_feature()``.
    """

    def __init__(
        self,
        hidden_size: int,
        dim: int,
        distance: str = "scalar",
        distance_dim: int = 16,
        sentence_feature: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.w = nn.Linear(hidden_size, dim)
        # The distance term (distance_bias.py): "scalar" = the historical zero-initialised Linear(1, 1) under the
        # historical name `dist`; "mlp" = a zero-at-init MLP on log1p(distance) (boundary_head.coref_link_distance).
        self.distance, self.distance_dim = distance, distance_dim
        self.dist = build_distance_bias(distance, distance_dim)
        self.sent_dist: Optional[nn.Module] = None
        if sentence_feature:
            self.enable_sentence_feature()

    def enable_sentence_feature(self) -> None:
        """Add zero-initialized 2-feature sentence MLP without perturbing global RNG."""
        if self.sent_dist is not None:
            return
        ref = self.w.weight
        width = max(int(self.distance_dim), 1)
        fork = torch.Generator(device="cpu").manual_seed(
            torch.initial_seed() % (2 ** 63) + 19 * width
        )
        first = nn.Linear(2, width, device="meta").to_empty(device="cpu")
        nn.init.kaiming_uniform_(first.weight, a=math.sqrt(5), generator=fork)
        bound = 1.0 / math.sqrt(2.0)
        nn.init.uniform_(first.bias, -bound, bound, generator=fork)
        last = nn.Linear(width, 1, device="meta").to_empty(device="cpu")
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.sent_dist = nn.Sequential(first, nn.GELU(), last).to(
            device=ref.device, dtype=ref.dtype
        )

    def init_from(self, proj: nn.Linear) -> None:
        with torch.no_grad():
            self.w.weight.copy_(proj.weight)
            self.w.bias.copy_(proj.bias)

    def _score_pairs(
        self,
        inst_states: torch.Tensor,
        inst_spans: torch.Tensor,
        sentence_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        z = self.w(inst_states)                                                  # [Ni, D]
        mid = (inst_spans[:, 0] + inst_spans[:, 1]).float() / 2
        dist = torch.log1p((mid[:, None] - mid[None, :]).abs()).unsqueeze(-1)  # [Ni, Ni, 1]
        score = z @ z.t() / math.sqrt(self.dim) + self.dist(dist).squeeze(-1)
        if self.sent_dist is not None:
            if sentence_ids is not None and sentence_ids.numel() > 0:
                max_t = sentence_ids.shape[0] - 1
                s0 = sentence_ids[inst_spans[:, 0].clamp(0, max_t)].float()
                s1 = sentence_ids[(inst_spans[:, 1] - 1).clamp(0, max_t)].float()
                sent_mid = 0.5 * (s0 + s1)
                sent_delta = (sent_mid[:, None] - sent_mid[None, :]).abs()
                same_sent = ((s0[:, None] >= 0) & (s0[None, :] >= 0) & (sent_delta < 0.5)).float()
                s_feats = torch.stack([same_sent, torch.log1p(sent_delta)], dim=-1).to(z.dtype)
            else:
                s_feats = z.new_zeros((inst_states.shape[0], inst_states.shape[0], 2))
            score = score + self.sent_dist(s_feats).squeeze(-1)
        return score

    def forward(
        self,
        inst_states: torch.Tensor,
        inst_spans: torch.Tensor,
        sentence_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if (
            self.sent_dist is not None
            and sentence_ids is not None
            and sentence_ids.numel() > 0
            and not getattr(self, "_sent_dist_logged", False)
        ):
            self._sent_dist_logged = True
            logger.info(
                "[treatment-gate] coref_link_sentence_feature active: instances=%d, last_weight_norm=%.6f",
                int(inst_states.shape[0]),
                float(self.sent_dist[-1].weight.detach().norm().cpu().item()),
            )
        if self.training and torch.is_grad_enabled() and inst_states.shape[0] >= 64:
            return _grad_checkpoint(
                self._score_pairs,
                inst_states,
                inst_spans,
                sentence_ids,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self._score_pairs(inst_states, inst_spans, sentence_ids)


class LinkJunction(nn.Module):
    """The trigger x argument JUNCTION: a learned link per (instance, candidate) pair, read per role.

    The additive assignment score is P (trigger x candidate) + R (role x candidate), and R is the
    same for every trigger. Measured: R does all the work (row AUC 0.948) while P barely separates
    the gold trigger from a false one (junction AUC 0.56-0.61) -- role fit with no join. This adds
    a gated bilinear link, role-gated so role and pair identity INTERACT, plus geometry (relative
    order, log distance). `v` and `geom_q` are zero-initialised: the term is exactly 0
    until it learns, so a warm start is bit-identical at step 0 (JUNCTION_LAYER_SPEC.md).

    ``geom_dim`` (boundary_head.record_link_geom_dim) is the geometry channel's width. With ``geom_activation``
    "none" there is no activation between ``geom`` and the dot with ``geom_q``, so the geometry term is bilinear in
    the 2-d feature and the role query: rank <= 2 at any width >= 2, and width is parameterisation, not capacity.
    With "gelu" the channel is a per-role MLP over (order, log distance) and the width is real capacity.
    """

    def __init__(
        self,
        hidden_size: int,
        dim: int,
        geom_dim: int = 16,
        geom_activation: str = "none",
        structural_geom: bool = False,
        between_context: bool = False,
        between_dim: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.dim = dim
        self.geom_dim = geom_dim
        self.geom_activation = geom_activation
        self.between_dim = max(int(between_dim), 1)
        self.u = nn.Linear(hidden_size, dim)
        self.v = nn.Linear(hidden_size, dim)
        self.gate = nn.Linear(hidden_size, dim)
        # CONTINUOUS geometry (order, log distance), as SparseRelationScorer does -- no lookup table,
        # no bucket cap. The boundary architecture forbids lookup tables here (test_invariants.py).
        # The global RNG is consumed exactly as the historical 16-wide channel consumed it (two Linear builds at
        # width 16), so every module built after the junction gets the same init at ANY width -- traced: a 64-wide
        # channel built the usual way changed every later weight, which would make a width A/B a seed A/B. A
        # non-default width is then built on the meta device (no RNG) and drawn from a generator forked off the seed.
        self.geom = nn.Linear(2, 16)
        self.geom_q = nn.Linear(hidden_size, 16)
        if geom_dim != 16:
            fork = torch.Generator().manual_seed(torch.initial_seed() % (2 ** 63) + geom_dim)
            dev = torch.get_default_device()
            self.geom = nn.Linear(2, geom_dim, device="meta").to_empty(device=dev)
            nn.init.kaiming_uniform_(self.geom.weight, a=math.sqrt(5), generator=fork)
            nn.init.uniform_(self.geom.bias, -1 / math.sqrt(2), 1 / math.sqrt(2), generator=fork)
            self.geom_q = nn.Linear(hidden_size, geom_dim, device="meta").to_empty(device=dev)
        for layer in (self.v, self.geom_q):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.struct_geom: Optional[nn.Linear] = None
        self.struct_geom_q: Optional[nn.Linear] = None
        if structural_geom:
            self.enable_structural_geom()
        self.between_in: Optional[nn.Linear] = None
        self.between_q: Optional[nn.Linear] = None
        if between_context:
            self.enable_between_context(self.between_dim)

    def enable_between_context(self, content_dim: Optional[int] = None) -> None:
        """Add zero-initialized O(1) prefix-sum between-span context channel without perturbing global RNG."""
        if self.between_in is not None:
            return
        if content_dim is not None:
            self.between_dim = max(int(content_dim), 1)
        ref = self.u.weight
        fork = torch.Generator(device="cpu").manual_seed(
            torch.initial_seed() % (2 ** 63) + 29 * self.between_dim
        )
        b_in = nn.Linear(self.hidden_size, self.between_dim, device="meta").to_empty(device="cpu")
        nn.init.kaiming_uniform_(b_in.weight, a=math.sqrt(5), generator=fork)
        bound = 1.0 / math.sqrt(max(self.hidden_size, 1))
        nn.init.uniform_(b_in.bias, -bound, bound, generator=fork)
        b_q = nn.Linear(self.hidden_size, 2 * self.between_dim, device="meta").to_empty(device="cpu")
        nn.init.zeros_(b_q.weight)
        nn.init.zeros_(b_q.bias)
        self.between_in = b_in.to(device=ref.device, dtype=ref.dtype)
        self.between_q = b_q.to(device=ref.device, dtype=ref.dtype)

    def enable_structural_geom(self) -> None:
        """Add zero-initialized 4-feature structural geometry channel without perturbing global RNG."""
        if self.struct_geom is not None:
            return
        ref = self.u.weight
        fork = torch.Generator(device="cpu").manual_seed(
            torch.initial_seed() % (2 ** 63) + 13 * self.geom_dim
        )
        sg = nn.Linear(4, self.geom_dim, device="meta").to_empty(device="cpu")
        nn.init.kaiming_uniform_(sg.weight, a=math.sqrt(5), generator=fork)
        bound = 1.0 / math.sqrt(4.0)
        nn.init.uniform_(sg.bias, -bound, bound, generator=fork)
        sg_q = nn.Linear(self.hidden_size, self.geom_dim, device="meta").to_empty(device="cpu")
        nn.init.zeros_(sg_q.weight)
        nn.init.zeros_(sg_q.bias)
        self.struct_geom = sg.to(device=ref.device, dtype=ref.dtype)
        self.struct_geom_q = sg_q.to(device=ref.device, dtype=ref.dtype)

    def _geometry(self, inst_spans: torch.Tensor, cand_spans: torch.Tensor) -> torch.Tensor:
        """[Ni, Cf, 2]: (candidate after the trigger, log1p distance between span centres)."""
        inst_mid = (inst_spans[:, 0] + inst_spans[:, 1]).float() / 2
        cand_mid = (cand_spans[:, 0] + cand_spans[:, 1]).float() / 2
        delta = cand_mid[None, :] - inst_mid[:, None]
        return torch.stack([(delta > 0).float(), torch.log1p(delta.abs())], dim=-1)

    def _structural_geometry(
        self,
        inst_spans: torch.Tensor,
        cand_spans: torch.Tensor,
        sentence_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """[Ni, Cf, 4]: (cand_inside_trig, trig_inside_cand, span_iou, log1p_sentence_distance)."""
        ts = inst_spans[:, 0:1].float()
        te = inst_spans[:, 1:2].float()
        cs = cand_spans[None, :, 0].float()
        ce = cand_spans[None, :, 1].float()
        cand_inside_trig = ((cs >= ts) & (ce <= te)).float()
        trig_inside_cand = ((ts >= cs) & (te <= ce)).float()
        inter = (torch.minimum(te, ce) - torch.maximum(ts, cs)).clamp_min(0.0)
        union = ((te - ts) + (ce - cs) - inter).clamp_min(1.0)
        iou = inter / union
        if sentence_ids is not None and sentence_ids.numel() > 0:
            max_t = sentence_ids.shape[0] - 1
            is0 = sentence_ids[inst_spans[:, 0].clamp(0, max_t)].float()
            is1 = sentence_ids[(inst_spans[:, 1] - 1).clamp(0, max_t)].float()
            cs0 = sentence_ids[cand_spans[:, 0].clamp(0, max_t)].float()
            cs1 = sentence_ids[(cand_spans[:, 1] - 1).clamp(0, max_t)].float()
            inst_sent = 0.5 * (is0 + is1)
            cand_sent = 0.5 * (cs0 + cs1)
            both_doc = (is0[:, None] >= 0) & (cs0[None, :] >= 0)
            sent_dist = torch.where(
                both_doc,
                torch.log1p((cand_sent[None, :] - inst_sent[:, None]).abs()),
                torch.zeros_like(iou),
            )
        else:
            sent_dist = torch.zeros_like(iou)
        return torch.stack([cand_inside_trig, trig_inside_cand, iou, sent_dist], dim=-1)

    def _score_field(
        self,
        u: torch.Tensor,
        fq_f: torch.Tensor,
        cand: torch.Tensor,
        inst_spans: torch.Tensor,
        f_spans: torch.Tensor,
        sentence_ids: Optional[torch.Tensor],
        between_prefix: Optional[torch.Tensor],
    ) -> torch.Tensor:
        gate = torch.sigmoid(self.gate(fq_f))                                      # [D]
        bilinear = (u * gate) @ self.v(cand).t() / math.sqrt(self.dim)             # [Ni, Cf]
        feats = self._geometry(inst_spans, f_spans).to(cand.dtype)
        hidden = self.geom(feats)
        if self.geom_activation == "gelu":
            hidden = F.gelu(hidden)
        geo = hidden @ self.geom_q(fq_f)
        if self.struct_geom is not None and self.struct_geom_q is not None:
            s_feats = self._structural_geometry(
                inst_spans, f_spans, sentence_ids
            ).to(cand.dtype)
            s_hidden = self.struct_geom(s_feats)
            if self.geom_activation == "gelu":
                s_hidden = F.gelu(s_hidden)
            geo = geo + (
                s_hidden @ self.struct_geom_q(fq_f)
            ) / math.sqrt(self.geom_dim)
        if between_prefix is not None and self.between_q is not None:
            ts = inst_spans[:, 0:1]
            te = inst_spans[:, 1:2]
            cs = f_spans[None, :, 0]
            ce = f_spans[None, :, 1]
            bs = torch.minimum(te, ce)
            be = torch.maximum(ts, cs)
            pooled = F.gelu(
                _interval_mean_from_prefix(
                    between_prefix, bs, be, self.between_q.weight.dtype
                )
            )
            q_after, q_before = self.between_q(
                fq_f.to(dtype=self.between_q.weight.dtype)
            ).chunk(2, dim=-1)
            btw_score = (
                torch.where(
                    te <= cs,
                    pooled @ q_after,
                    pooled @ q_before,
                )
                / math.sqrt(self.between_dim)
            ).to(dtype=geo.dtype)
            geo = geo + btw_score
        return bilinear + geo

    def forward(
        self,
        inst_states,
        field_query_states,
        field_cand_states,
        inst_spans,
        field_spans,
        sentence_ids: Optional[torch.Tensor] = None,
        token_states: Optional[torch.Tensor] = None,
        between_prefix: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        u = self.u(inst_states)                                    # [Ni, D]
        if (
            between_prefix is None
            and self.between_in is not None
            and self.between_q is not None
            and token_states is not None
            and token_states.shape[0] > 0
        ):
            between_prefix = _build_prefix_sum(
                self.between_in(token_states.to(dtype=self.between_in.weight.dtype))
            )
        out = []
        logged_struct = False
        logged_between = False
        use_ckpt = bool(self.training and torch.is_grad_enabled())
        has_struct = self.struct_geom is not None and self.struct_geom_q is not None
        has_between = between_prefix is not None and self.between_q is not None
        for f, cand in enumerate(field_cand_states):
            if cand.shape[0] == 0:
                out.append(None)
                continue
            if use_ckpt and (inst_spans.shape[0] * cand.shape[0] >= 4096):
                score = _grad_checkpoint(
                    self._score_field,
                    u,
                    field_query_states[f],
                    cand,
                    inst_spans,
                    field_spans[f],
                    sentence_ids,
                    between_prefix,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                score = self._score_field(
                    u,
                    field_query_states[f],
                    cand,
                    inst_spans,
                    field_spans[f],
                    sentence_ids,
                    between_prefix,
                )
            if has_struct:
                logged_struct = True
            if has_between:
                logged_between = True
            out.append(score)
        if (
            logged_struct
            and self.struct_geom_q is not None
            and not getattr(self, "_struct_geom_logged", False)
        ):
            self._struct_geom_logged = True
            logger.info(
                "[treatment-gate] record_link_structural_geom active: geom_dim=%d, has_sentence_ids=%s, struct_geom_q_norm=%.6f",
                int(self.geom_dim),
                bool(sentence_ids is not None),
                float(self.struct_geom_q.weight.detach().norm().cpu().item()),
            )
        if (
            logged_between
            and self.between_q is not None
            and not getattr(self, "_between_ctx_logged", False)
        ):
            self._between_ctx_logged = True
            tok_len = (
                int(token_states.shape[0])
                if token_states is not None
                else max(int(between_prefix.shape[0]) - 1, 0)
            )
            logger.info(
                "[treatment-gate] record_link_between_context active: between_dim=%d, token_len=%d, between_q_norm=%.6f",
                int(self.between_dim),
                tok_len,
                float(self.between_q.weight.detach().norm().cpu().item()),
            )
        return out


@dataclass
class PackedRecordDecodeOutput:
    """Selected record instances copied to CPU for decoding."""

    sample_indices: torch.LongTensor
    group_indices: torch.LongTensor
    instance_indices: torch.LongTensor
    object_logits: torch.Tensor
    assign_logits: torch.Tensor
    field_membership: torch.BoolTensor
    pool_spans: torch.LongTensor


def packed_record_group_to_ragged(
    output: PackedRecordDecodeOutput,
    spec: RecordSpec,
    sample_index: int,
    group_index: int,
) -> RecordGroupOutput:
    """Build one legacy decoder group from packed CPU tensors."""
    rows = torch.nonzero(
        (output.sample_indices == sample_index)
        & (output.group_indices == group_index),
        as_tuple=False,
    ).flatten()
    instance_indices = output.instance_indices[rows]
    pool_spans = output.pool_spans[sample_index]
    field_specs = list(spec.fields)
    field_query_ids = [field.query_id for field in field_specs]
    field_spans: List[torch.LongTensor] = []
    field_masks: List[torch.BoolTensor] = []
    field_logits: List[torch.Tensor] = []
    assign_logits: List[torch.Tensor] = []

    for field_index, _field in enumerate(field_specs):
        membership = output.field_membership[
            sample_index, group_index, field_index
        ]
        candidate_indices = torch.nonzero(membership, as_tuple=False).flatten()
        field_spans.append(pool_spans[candidate_indices])
        field_masks.append(torch.ones_like(candidate_indices, dtype=torch.bool))
        field_logits.append(
            output.object_logits.new_zeros(candidate_indices.shape[0])
        )
        columns = torch.cat(
            (candidate_indices.new_zeros(1), candidate_indices + 1)
        )
        field_assignments = output.assign_logits[rows, field_index]
        assign_logits.append(field_assignments[:, columns])

    instance_spans: List[Optional[Tuple[int, int]]] = []
    instance_seed: List[Optional[Tuple[int, int]]] = []
    anchor_field_index = next(
        (
            index
            for index, field in enumerate(field_specs)
            if field.query_id == spec.anchor_query_id
        ),
        None,
    )
    for pool_index in instance_indices.tolist():
        if spec.mode == "natural" and anchor_field_index is not None:
            span = pool_spans[pool_index]
            local_candidates = torch.nonzero(
                output.field_membership[
                    sample_index, group_index, anchor_field_index
                ],
                as_tuple=False,
            ).flatten()
            local_index = int(
                torch.nonzero(
                    local_candidates == pool_index, as_tuple=False
                )[0]
            )
            instance_seed.append((anchor_field_index, local_index))
            instance_spans.append((int(span[0]), int(span[1])))
        else:
            instance_seed.append(None)
            instance_spans.append(None)

    return RecordGroupOutput(
        spec=spec,
        object_logits=output.object_logits[rows],
        assign_logits=assign_logits,
        field_query_ids=field_query_ids,
        field_specs=field_specs,
        field_spans=field_spans,
        field_cand_mask=field_masks,
        field_cand_logits=field_logits,
        instance_seed=instance_seed,
        instance_spans=instance_spans,
    )


class ClusterContextResidual(nn.Module):
    """Zero-initialized cluster-context residual on RecordHead candidate states.

    At step 0 ``gate == 0``, so ``forward`` returns ``states`` bit-identically.
    During training/inference, each candidate belonging to a coreference cluster
    of size >= 2 receives ``tanh(gate) * proj(mean_mate_state)``.
    """

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, states: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        proj_out = self.proj(ctx.to(dtype=self.proj.weight.dtype))
        gate = torch.tanh(self.gate.to(dtype=states.dtype))
        return (states + gate * proj_out.to(dtype=states.dtype)).to(dtype=states.dtype)


def build_cluster_context(
    doc_states: torch.Tensor,
    word_mentions: Sequence[Tuple[int, int, int]],
    offset: int = 0,
) -> Dict[Tuple[int, int], torch.Tensor]:
    """Leave-one-out cluster mate mean word states keyed by candidate ``(start, end)``.

    ``doc_states`` is ``[W, H]`` for one document (with any choice prefix already
    stripped); ``word_mentions`` holds inclusive 0-based ``(ws, we, cluster_id)``
    tuples. Output keys are half-open candidate spans ``(offset + ws, offset + we + 1)``.
    """
    n_words = doc_states.shape[0]
    if n_words <= 0 or len(word_mentions) < 2:
        return {}
    by_cluster: Dict[int, List[Tuple[int, int, torch.Tensor]]] = {}
    for ws, we, ci in word_mentions:
        if 0 <= ws <= we < n_words:
            state = doc_states[ws : we + 1].mean(dim=0)
            by_cluster.setdefault(ci, []).append((ws, we, state))
    out: Dict[Tuple[int, int], torch.Tensor] = {}
    for members in by_cluster.values():
        if len(members) < 2:
            continue
        stacked = torch.stack([m[2] for m in members], dim=0)
        total = stacked.sum(dim=0)
        denom = float(len(members) - 1)
        for (ws, we, state) in members:
            out[(offset + ws, offset + we + 1)] = (total - state) / denom
    return out


class RoleEntityCompat(nn.Module):
    """Zero-initialized role x entity-type compatibility residual for non-anchor event roles.

    ``ent_k`` projects ``entities`` query states into ``record_dim`` (Kaiming-initialized so
    step-0 gradients into ``role_q`` are non-zero), while ``role_q`` is zero-initialized so
    step-0 outputs are bit-identical on both from-scratch and warm-start runs.
    """

    def __init__(self, hidden_size: int, record_dim: int) -> None:
        super().__init__()
        self.ent_k = nn.Linear(hidden_size, record_dim)
        self.role_q = nn.Linear(hidden_size, record_dim)
        nn.init.zeros_(self.role_q.weight)
        nn.init.zeros_(self.role_q.bias)

    def build_span_context(
        self,
        ent_query_states: torch.Tensor,
        span_hits: Dict[Tuple[int, int], List[Tuple[int, torch.Tensor]]],
    ) -> Dict[Tuple[int, int], torch.Tensor]:
        if ent_query_states.shape[0] == 0 or not span_hits:
            return {}
        ent_keys = self.ent_k(ent_query_states.to(dtype=self.ent_k.weight.dtype))
        out: Dict[Tuple[int, int], torch.Tensor] = {}
        for sp, hits in span_hits.items():
            if len(hits) == 1:
                e_idx, lg_t = hits[0]
                out[sp] = torch.sigmoid(lg_t).to(ent_keys.dtype) * ent_keys[e_idx]
            else:
                e_idx_t = torch.tensor([h[0] for h in hits], dtype=torch.long, device=ent_keys.device)
                lg_stack = torch.stack([h[1] for h in hits], dim=0)
                weights = torch.sigmoid(lg_stack)
                weights = (weights / weights.sum().clamp_min(1.0)).to(ent_keys.dtype)
                out[sp] = (weights.unsqueeze(-1) * ent_keys[e_idx_t]).sum(dim=0)
        return out

    def build_packed_span_context(
        self,
        ent_query_states: torch.Tensor,
        hit_logits: torch.Tensor,
        u_idx: torch.Tensor,
        e_idx: torch.Tensor,
        num_unique: int,
    ) -> Optional[torch.Tensor]:
        if ent_query_states.shape[0] == 0 or num_unique <= 0 or hit_logits.numel() == 0:
            return None
        ent_keys = self.ent_k(ent_query_states.to(dtype=self.ent_k.weight.dtype))
        hit_w = torch.sigmoid(hit_logits)
        denom = hit_w.new_zeros((num_unique,))
        denom.index_add_(0, u_idx, hit_w)
        norm_w = (hit_w / denom.clamp_min(1.0)[u_idx]).to(ent_keys.dtype)
        ctx_table = ent_keys.new_zeros((num_unique, ent_keys.shape[-1]))
        ctx_table.index_add_(0, u_idx, norm_w.unsqueeze(-1) * ent_keys[e_idx])
        return ctx_table

    def score_field(
        self,
        role_query_state: torch.Tensor,
        span_pairs: Sequence[Sequence[int]],
        span_ctx: Union[
            Dict[Tuple[int, int], torch.Tensor],
            Tuple[Dict[Tuple[int, int], int], torch.Tensor],
        ],
    ) -> Optional[torch.Tensor]:
        if not span_pairs or not span_ctx:
            return None
        if isinstance(span_ctx, tuple):
            span_to_u, ctx_table = span_ctx
            if not span_to_u or ctx_table is None:
                return None
            matched_c: List[int] = []
            matched_u: List[int] = []
            for c_i, (s, e) in enumerate(span_pairs):
                u_i = span_to_u.get((int(s), int(e)))
                if u_i is not None:
                    matched_c.append(c_i)
                    matched_u.append(u_i)
            if not matched_c:
                return None
            rq = self.role_q(role_query_state.to(dtype=self.role_q.weight.dtype))
            u_idx_t = torch.tensor(matched_u, dtype=torch.long, device=ctx_table.device)
            ctx_mat = ctx_table.index_select(0, u_idx_t).to(dtype=rq.dtype)
            scores = (ctx_mat @ rq) / math.sqrt(max(rq.shape[-1], 1))
            delta = role_query_state.new_zeros((len(span_pairs),), dtype=role_query_state.dtype)
            idx_t = torch.tensor(matched_c, dtype=torch.long, device=delta.device)
            return delta.index_copy(0, idx_t, scores.to(dtype=delta.dtype))
        matched = [
            (c_i, span_ctx[(int(s), int(e))])
            for c_i, (s, e) in enumerate(span_pairs)
            if (int(s), int(e)) in span_ctx
        ]
        if not matched:
            return None
        rq = self.role_q(role_query_state.to(dtype=self.role_q.weight.dtype))
        ctx_mat = torch.stack([m[1] for m in matched], dim=0).to(dtype=rq.dtype)
        scores = (ctx_mat @ rq) / math.sqrt(max(rq.shape[-1], 1))
        delta = role_query_state.new_zeros((len(span_pairs),), dtype=role_query_state.dtype)
        idx_t = torch.tensor([m[0] for m in matched], dtype=torch.long, device=delta.device)
        return delta.index_copy(0, idx_t, scores.to(dtype=delta.dtype))


_SENTENCE_END_PUNCT = frozenset({".", "!", "?", "。", "！", "？", "；", "؟"})
_SENTENCE_ABBREVS = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "st.", "prof.", "sr.", "jr.",
    "inc.", "corp.", "ltd.", "co.", "vs.", "u.s.", "u.k.", "e.g.", "i.e.",
    "col.", "gen.", "lt.", "sgt.", "rep.", "sen.", "gov.", "no.", "fig.",
})


def build_word_sentence_ids(
    batch,
    sample_index: int,
    doc_offset: int,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Build ``[T_all]`` sentence indices per token (-1 on schema prefix, 0..S-1 on document)."""
    text_tokens_all = getattr(batch, "text_tokens", None)
    if not text_tokens_all or sample_index >= len(text_tokens_all):
        return None
    toks = text_tokens_all[sample_index]
    n_total = len(toks)
    if n_total == 0:
        return None
    offset = max(0, min(int(doc_offset), n_total))
    orig_texts = getattr(batch, "original_texts", None) or ()
    s_maps = getattr(batch, "start_mappings", None) or ()
    e_maps = getattr(batch, "end_mappings", None) or ()
    orig = orig_texts[sample_index] if sample_index < len(orig_texts) else None
    smap = s_maps[sample_index] if sample_index < len(s_maps) else None
    emap = e_maps[sample_index] if sample_index < len(e_maps) else None
    has_char_map = (
        isinstance(orig, str)
        and smap is not None
        and emap is not None
        and len(smap) >= (n_total - offset)
        and len(emap) >= (n_total - offset)
    )
    ids = [-1] * n_total
    cur_sent = 0
    for w in range(offset, n_total):
        doc_w = w - offset
        if has_char_map and doc_w > 0 and "\n" in orig[emap[doc_w - 1] : smap[doc_w]]:
            cur_sent += 1
        ids[w] = cur_sent
        tok = toks[w]
        if tok in _SENTENCE_END_PUNCT or (
            len(tok) > 1
            and tok[-1] in _SENTENCE_END_PUNCT
            and tok.lower() not in _SENTENCE_ABBREVS
        ):
            cur_sent += 1
    host = torch.tensor(ids, dtype=torch.long)
    if device.type == "cuda":
        return host.pin_memory().to(device, non_blocking=True)
    return host.to(device)


def extract_entity_query_ids(batch, sample_index: int) -> Tuple[int, ...]:
    """Return ``entities`` query IDs for ``sample_index`` from ``batch.query_layouts``."""
    layouts = getattr(batch, "query_layouts", ())
    if sample_index >= len(layouts) or layouts[sample_index] is None:
        return ()
    return tuple(
        q.query_id for q in layouts[sample_index].queries if q.task_type == "entities"
    )


class RecordHead(nn.Module):
    """Unified natural / latent / anchorless instance formation head.

    All three modes reduce to (instance states, object logits, null-aware field
    assignment). The head is invoked per sample with that sample's compiled
    :class:`RecordSpec` objects and the boundary candidate batch.
    """

    def __init__(self, hidden_size: int, record_dim: int, instance_queries: int, link: bool = False,
                 coref: bool = False, link_geom_dim: int = 16, link_geom_activation: str = "none",
                 coref_distance: str = "scalar", coref_distance_dim: int = 16,
                 max_field_tokens: int = 48, cluster_context: bool = False,
                 seed_roles_from_entities: bool = False,
                 role_entity_seed_min_logit: float = -2.0,
                 role_entity_seed_top_k: int = 256,
                 role_entity_compat: bool = False,
                 link_structural_geom: bool = False,
                 coref_sentence_feature: bool = False,
                 candidate_span_content: bool = False,
                 span_content_dim: int = 64,
                 link_between_context: bool = False) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.record_dim = record_dim
        self.instance_queries = instance_queries
        self.max_field_tokens = max_field_tokens
        self.span_content_dim = max(int(span_content_dim), 1)
        self.seed_roles_from_entities = bool(seed_roles_from_entities)
        self.role_entity_seed_min_logit = float(role_entity_seed_min_logit)
        self.role_entity_seed_top_k = int(role_entity_seed_top_k)
        # Minimum span-pair logit for TRAINING field candidates in `forward_group`,
        # mirroring the decode veto (`record_field_min_pair_logit` in decode_group).
        # -inf (default) = no training-side filter, the historical pool; train.py
        # copies the resolved setting (default -10.0) so train and decode cannot drift.
        self.field_min_pair_logit = float("-inf")
        self.link_geom_dim, self.link_geom_activation = link_geom_dim, link_geom_activation
        self.coref_distance, self.coref_distance_dim = coref_distance, coref_distance_dim
        # The trigger x argument junction (record_link_mode: junction). Built only when on, so
        # every existing checkpoint still loads strictly; `enable_link` adds it to a loaded model.
        self.link = (
            LinkJunction(
                hidden_size,
                record_dim,
                link_geom_dim,
                link_geom_activation,
                structural_geom=link_structural_geom,
                between_context=link_between_context,
                between_dim=self.span_content_dim,
            )
            if link
            else None
        )
        self.cluster_ctx = ClusterContextResidual(hidden_size) if cluster_context else None

        self.inst_proj = nn.Linear(hidden_size, record_dim)
        self.field_proj = nn.Linear(hidden_size, record_dim)
        self.cand_proj = nn.Linear(hidden_size, record_dim)
        self.null_embed = nn.Parameter(torch.randn(record_dim) * 0.02)
        # The trigger x trigger coreference link (record_coref_link). Built only when on, like the junction.
        self.coref = None
        if coref:
            self.coref = TriggerLink(
                hidden_size,
                record_dim,
                coref_distance,
                coref_distance_dim,
                sentence_feature=coref_sentence_feature,
            )
            self.coref.init_from(self.inst_proj)

        self.object_head = nn.Linear(hidden_size, 1)
        self.latent_seed_head = nn.Linear(hidden_size, 1)

        self.instance_embed = nn.Parameter(torch.randn(instance_queries, hidden_size) * 0.02)
        self.q_proj = nn.Linear(hidden_size, record_dim)
        self.k_proj = nn.Linear(hidden_size, record_dim)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.role_entity_compat = (
            RoleEntityCompat(hidden_size, record_dim) if role_entity_compat else None
        )
        self.span_content = (
            RecordSpanContentResidual(hidden_size, self.span_content_dim)
            if candidate_span_content
            else None
        )

    def enable_link(self) -> None:
        """Add the junction to an already-built head (a warm start from a checkpoint without it).

        Zero-initialised, so the loaded model's scores are unchanged until it trains. Call before
        the optimizer is built, or the new parameters are never updated.
        """
        if self.link is None:
            ref = next(self.parameters())
            self.link = LinkJunction(self.hidden_size, self.record_dim, self.link_geom_dim,
                                     self.link_geom_activation).to(device=ref.device, dtype=ref.dtype)

    def enable_coref_link(self) -> None:
        """Add the coreference link to an already-built head (a warm start), initialised from inst_proj.
        Call before the optimizer is built, or its parameters are never updated."""
        if self.coref is None:
            ref = next(self.parameters())
            self.coref = TriggerLink(self.hidden_size, self.record_dim, self.coref_distance,
                                     self.coref_distance_dim).to(device=ref.device, dtype=ref.dtype)
            self.coref.init_from(self.inst_proj)

    def enable_cluster_context(self) -> None:
        """Add the zero-initialized cluster-context residual on a warm start.
        Call before the optimizer is built, or its parameters are never updated."""
        if self.cluster_ctx is None:
            ref = next(self.parameters())
            self.cluster_ctx = ClusterContextResidual(self.hidden_size).to(
                device=ref.device, dtype=ref.dtype
            )

    def enable_role_entity_compat(self) -> None:
        """Add the zero-initialized role x entity compatibility residual on a warm start.
        Call before the optimizer is built, or its parameters are never updated."""
        if self.role_entity_compat is None:
            ref = next(self.parameters())
            self.role_entity_compat = RoleEntityCompat(
                self.hidden_size, self.record_dim
            ).to(device=ref.device, dtype=ref.dtype)

    def enable_link_structural_geom(self) -> None:
        """Add zero-initialized 4-feature structural geometry to LinkJunction on a warm start."""
        self.enable_link()
        self.link.enable_structural_geom()

    def enable_coref_sentence_feature(self) -> None:
        """Add zero-initialized sentence-boundary MLP to TriggerLink on a warm start."""
        self.enable_coref_link()
        self.coref.enable_sentence_feature()

    def enable_candidate_span_content(self, content_dim: Optional[int] = None) -> None:
        """Add zero-initialized O(1) prefix-sum interior span-content residual on a warm start."""
        if content_dim is not None:
            self.span_content_dim = max(int(content_dim), 1)
        if self.span_content is None:
            ref = next(self.parameters())
            self.span_content = RecordSpanContentResidual(
                self.hidden_size,
                self.span_content_dim,
                device=ref.device,
                dtype=ref.dtype,
            )
        elif self.span_content.content_dim != self.span_content_dim:
            raise ValueError(
                f"record_span_content_dim ({self.span_content_dim}) conflicts with loaded "
                f"RecordSpanContentResidual width ({self.span_content.content_dim})"
            )

    def enable_link_between_context(self, content_dim: Optional[int] = None) -> None:
        """Add zero-initialized O(1) prefix-sum between-span context channel to LinkJunction on a warm start."""
        if content_dim is not None:
            self.span_content_dim = max(int(content_dim), 1)
        self.enable_link()
        if self.link.between_in is not None and self.link.between_dim != self.span_content_dim:
            raise ValueError(
                f"record_span_content_dim ({self.span_content_dim}) conflicts with loaded "
                f"LinkJunction between_dim ({self.link.between_dim})"
            )
        self.link.enable_between_context(self.span_content_dim)

    def needs_sentence_ids(self) -> bool:
        """Return True when an active sub-module consumes per-token sentence indices."""
        return bool(
            (self.link is not None and getattr(self.link, "struct_geom", None) is not None)
            or (self.coref is not None and getattr(self.coref, "sent_dist", None) is not None)
        )

    def needs_token_states(self) -> bool:
        """Return True when an active sub-module consumes per-token encoder states."""
        return bool(
            getattr(self, "span_content", None) is not None
            or (self.link is not None and getattr(self.link, "between_in", None) is not None)
        )

    def prepare_token_state_cache(
        self, token_states: Optional[torch.Tensor]
    ) -> Optional[Dict[str, Any]]:
        """Precompute sample-level prefix sums once across all record groups of a document."""
        if token_states is None or token_states.shape[0] == 0:
            return None
        cache: Dict[str, Any] = {}
        if getattr(self, "span_content", None) is not None:
            cache["content_prefix"] = self.span_content.build_prefix(token_states)
        if (
            self.link is not None
            and getattr(self.link, "between_in", None) is not None
            and getattr(self.link, "between_q", None) is not None
        ):
            cache["between_prefix"] = _build_prefix_sum(
                self.link.between_in(
                    token_states.to(dtype=self.link.between_in.weight.dtype)
                )
            )
        return cache or None

    # ------------------------------------------------------------------ utils
    def _assign_logits(
        self,
        inst_states: torch.Tensor,        # [Ni, H]
        field_query_states: torch.Tensor,  # [F, H]
        field_cand_states: List[torch.Tensor],  # per field [Cf, H]
    ) -> List[torch.Tensor]:
        inst_q = self.inst_proj(inst_states)                       # [Ni, D]
        field_q = self.field_proj(field_query_states)              # [F, D]
        out: List[torch.Tensor] = []
        for f, cand in enumerate(field_cand_states):
            query = inst_q + field_q[f].unsqueeze(0)               # [Ni, D]
            null_col = query @ self.null_embed                     # [Ni]
            if cand.shape[0] == 0:
                out.append(null_col.unsqueeze(-1))                 # [Ni, 1]
                continue
            cand_p = self.cand_proj(cand)                          # [Cf, D]
            cand_scores = query @ cand_p.t()                       # [Ni, Cf]
            out.append(torch.cat([null_col.unsqueeze(-1), cand_scores], dim=-1))
        return out

    def _anchorless_states(
        self, field_cand_states: List[torch.Tensor]
    ) -> torch.Tensor:
        inst = self.instance_embed                                 # [I, H]
        ctx = [c for c in field_cand_states if c.shape[0] > 0]
        if not ctx:
            return inst
        ctx = torch.cat(ctx, dim=0)                                # [M, H]
        q = self.q_proj(inst)                                      # [I, D]
        k = self.k_proj(ctx)                                       # [M, D]
        v = self.v_proj(ctx)                                       # [M, H]
        attn = (q @ k.t()) / math.sqrt(self.record_dim)            # [I, M]
        weights = torch.softmax(attn, dim=-1)
        pooled = weights @ v                                       # [I, H]
        return inst + pooled

    # ---------------------------------------------------------------- forward
    def forward_groups_dense(
        self,
        query_states: torch.Tensor,
        candidates,
        routing: tuple[torch.Tensor, ...],
    ) -> DenseRecordBatchOutput:
        """Score every sample/record-group without Python tensor loops."""
        (
            field_query_ids,
            field_mask,
            scalar_fields,
            modes,
            anchor_fields,
            group_mask,
        ) = routing
        device = query_states.device
        field_query_ids = field_query_ids.to(device)
        field_mask = field_mask.to(device)
        scalar_fields = scalar_fields.to(device)
        modes = modes.to(device)
        anchor_fields = anchor_fields.to(device)
        group_mask = group_mask.to(device)
        b, groups, fields = field_query_ids.shape
        candidate_count = candidates.indices.shape[2]
        instance_count = max(candidate_count, self.instance_queries)
        hidden = query_states.shape[-1]
        if query_states.shape[1] == 0 or candidates.valid_mask.shape[1] == 0:
            raise ValueError("record routing requires at least one boundary query")
        batch_index = torch.arange(b, device=device)[:, None, None]
        safe_field_query_ids, valid_field_query_ids = safe_query_ids(
            field_query_ids,
            query_states.shape[1],
            candidates.valid_mask.shape[1],
            candidates.query_mask.shape[1],
            candidates.pair_logits.shape[1],
        )
        effective_field_mask = field_mask & valid_field_query_ids
        field_queries = query_states[batch_index, safe_field_query_ids]
        pool_states = candidates.candidate_states[:, 0]
        pool_spans = candidates.indices[:, 0]
        pool_mask = candidates.valid_mask[:, 0]
        membership = (
            candidates.valid_mask[batch_index, safe_field_query_ids]
            & candidates.query_mask[batch_index, safe_field_query_ids].unsqueeze(-1)
            & effective_field_mask.unsqueeze(-1)
            & pool_mask[:, None, None, :]
        )

        padded_pool_states = F.pad(
            pool_states, (0, 0, 0, instance_count - candidate_count)
        )
        pool_instances = padded_pool_states[:, None].expand(
            b, groups, instance_count, hidden
        )
        learned = F.pad(
            self.instance_embed,
            (0, 0, 0, instance_count - self.instance_queries),
        )
        learned = learned[None, None].expand(b, groups, -1, -1)
        q = self.q_proj(learned)
        k = self.k_proj(pool_states)[:, None].expand(b, groups, -1, -1)
        v = self.v_proj(pool_states)[:, None].expand(b, groups, -1, -1)
        attention = torch.einsum("brid,brcd->bric", q, k)
        attention = attention / math.sqrt(self.record_dim)
        attention = attention.masked_fill(
            ~pool_mask[:, None, None, :], MASK_LOGIT
        )
        anchorless_instances = learned + torch.einsum(
            "bric,brch->brih", torch.softmax(attention, -1), v
        )
        is_anchorless = modes == 2
        instance_states = torch.where(
            is_anchorless[..., None, None],
            anchorless_instances,
            pool_instances,
        )

        anchor_index = anchor_fields.clamp(min=0, max=membership.shape[2] - 1)
        anchor_membership = membership.gather(
            2,
            anchor_index[..., None, None].expand(
                b, groups, 1, candidate_count
            ),
        ).squeeze(2)
        pool_instance_mask = F.pad(
            pool_mask[:, None, :].expand(b, groups, -1),
            (0, instance_count - candidate_count),
        )
        natural_mask = F.pad(
            anchor_membership, (0, instance_count - candidate_count)
        )
        latent_mask = F.pad(
            membership.any(2), (0, instance_count - candidate_count)
        )
        learned_mask = (
            torch.arange(instance_count, device=device)
            < self.instance_queries
        )[None, None].expand(b, groups, -1)
        instance_mask = torch.where(
            (modes == 0)[..., None],
            natural_mask,
            torch.where((modes == 1)[..., None], latent_mask, learned_mask),
        )
        instance_mask &= group_mask[..., None]

        safe_anchor = anchor_index.clamp(max=field_query_ids.shape[2] - 1)
        anchor_qid = safe_field_query_ids.gather(
            2, safe_anchor.unsqueeze(-1)
        ).squeeze(-1).clamp(min=0)
        safe_qid = anchor_qid.clamp(0, candidates.pair_logits.shape[1] - 1)
        natural_object = candidates.pair_logits[
            torch.arange(b, device=device)[:, None],
            safe_qid,
        ]
        natural_object = F.pad(
            natural_object, (0, instance_count - candidate_count)
        )
        latent_object = F.pad(
            self.latent_seed_head(pool_states).squeeze(-1),
            (0, instance_count - candidate_count),
        )[:, None].expand(b, groups, -1)
        anchorless_object = self.object_head(anchorless_instances).squeeze(-1)
        object_logits = torch.where(
            (modes == 0)[..., None],
            natural_object,
            torch.where(
                (modes == 1)[..., None],
                latent_object,
                anchorless_object,
            ),
        )
        object_logits = object_logits.masked_fill(~instance_mask, MASK_LOGIT)

        instance_query = self.inst_proj(instance_states)
        field_query = self.field_proj(field_queries)
        assignment_query = (
            instance_query.unsqueeze(3) + field_query.unsqueeze(2)
        )
        null_logits = torch.einsum(
            "brifd,d->brif", assignment_query, self.null_embed
        )
        candidate_logits = torch.einsum(
            "brifd,bcd->brifc",
            assignment_query,
            self.cand_proj(pool_states),
        )
        candidate_logits = candidate_logits.masked_fill(
            ~membership.unsqueeze(2), MASK_LOGIT
        )
        assign_logits = torch.cat(
            (null_logits.unsqueeze(-1), candidate_logits), -1
        )
        return DenseRecordBatchOutput(
            object_logits,
            assign_logits,
            instance_mask,
            membership,
            pool_spans,
            field_mask,
            scalar_fields,
            modes,
            anchor_fields,
            group_mask,
        )

    def forward_group_dense(
        self,
        spec: RecordSpec,
        query_states: torch.Tensor,
        candidates,
        sample_index: int,
    ) -> DenseRecordGroupOutput:
        """Tensorized shared-document-pool forward used during training."""
        field_specs = tuple(spec.fields)
        field_query_ids = torch.as_tensor(
            [field.query_id for field in field_specs],
            dtype=torch.long,
            device=query_states.device,
        )
        if query_states.shape[0] == 0 or candidates.valid_mask.shape[1] == 0:
            raise ValueError("record routing requires at least one boundary query")
        safe_field_query_ids, valid_field_query_ids = safe_query_ids(
            field_query_ids,
            query_states.shape[0],
            candidates.valid_mask.shape[1],
            candidates.query_mask.shape[1],
            candidates.pair_logits.shape[1],
        )
        pool_states = candidates.candidate_states[sample_index, 0]  # [C,H]
        pool_spans = candidates.indices[sample_index, 0].to(torch.long)
        pool_mask = candidates.valid_mask[sample_index, 0]
        membership = (
            candidates.valid_mask[sample_index, safe_field_query_ids]
            & candidates.query_mask[sample_index, safe_field_query_ids].unsqueeze(-1)
            & valid_field_query_ids.unsqueeze(-1)
            & pool_mask.unsqueeze(0)
        )
        field_queries = query_states[safe_field_query_ids]

        if spec.mode == "natural":
            anchor_matches = field_query_ids == spec.anchor_query_id
            anchor_index = anchor_matches.to(torch.long).argmax()
            instance_states = pool_states
            anchor_valid = anchor_matches.any() & valid_field_query_ids[anchor_index]
            instance_mask = membership[anchor_index] & anchor_valid
            object_logits = candidates.pair_logits[
                sample_index, safe_field_query_ids[anchor_index]
            ]
            instance_pool_index = torch.arange(
                pool_states.shape[0], device=pool_states.device
            )
        elif spec.mode == "latent":
            instance_states = pool_states
            instance_mask = membership.any(0)
            object_logits = self.latent_seed_head(pool_states).squeeze(-1)
            instance_pool_index = torch.arange(
                pool_states.shape[0], device=pool_states.device
            )
        else:
            instance_states = self.instance_embed
            q = self.q_proj(instance_states)
            k = self.k_proj(pool_states)
            v = self.v_proj(pool_states)
            attention = torch.einsum("id,cd->ic", q, k) / math.sqrt(self.record_dim)
            attention = attention.masked_fill(~pool_mask.unsqueeze(0), MASK_LOGIT)
            pooled = torch.einsum("ic,ch->ih", torch.softmax(attention, -1), v)
            instance_states = instance_states + pooled
            instance_mask = torch.ones(
                self.instance_queries, dtype=torch.bool, device=pool_states.device
            )
            object_logits = self.object_head(instance_states).squeeze(-1)
            instance_pool_index = torch.full(
                (self.instance_queries,), -1, dtype=torch.long,
                device=pool_states.device,
            )

        instance_query = self.inst_proj(instance_states)
        field_query = self.field_proj(field_queries)
        query = instance_query[:, None, :] + field_query[None, :, :]
        null_logits = torch.einsum("ifd,d->if", query, self.null_embed)
        candidate_logits = torch.einsum(
            "ifd,cd->ifc", query, self.cand_proj(pool_states)
        )
        candidate_logits = candidate_logits.masked_fill(
            ~membership.unsqueeze(0), MASK_LOGIT
        )
        assign_logits = torch.cat(
            (null_logits.unsqueeze(-1), candidate_logits), dim=-1
        )
        return DenseRecordGroupOutput(
            spec=spec,
            object_logits=object_logits,
            assign_logits=assign_logits,
            instance_mask=instance_mask,
            field_membership=membership,
            pool_spans=pool_spans,
            field_specs=field_specs,
            field_query_ids=field_query_ids,
            instance_pool_index=instance_pool_index,
        )

    def prepare_entity_role_cache(
        self,
        query_states: torch.Tensor,
        candidates,
        sample_index: int,
        entity_query_ids: Optional[Sequence[int]],
        doc_offset: int = 0,
    ) -> Optional[Dict[str, Any]]:
        """Precompute sample-level entity seeds and compatibility table once across all event groups."""
        want_ent_seed = bool(getattr(self, "seed_roles_from_entities", False))
        want_ent_compat = getattr(self, "role_entity_compat", None) is not None
        if (not want_ent_seed and not want_ent_compat) or not entity_query_ids:
            return None
        query_count = min(
            query_states.shape[0],
            candidates.valid_mask.shape[1],
            candidates.pair_logits.shape[1],
            candidates.candidate_states.shape[1],
        )
        safe_ent_qids = [
            int(qid) for qid in entity_query_ids if 0 <= int(qid) < query_count
        ]
        if not safe_ent_qids:
            return None

        device = query_states.device
        max_toks = getattr(self, "max_field_tokens", 0) or 0
        min_logit = getattr(self, "field_min_pair_logit", float("-inf"))
        ent_valid_rows = candidates.valid_mask[sample_index, safe_ent_qids].cpu().tolist()
        ent_spans_rows = candidates.indices[sample_index, safe_ent_qids].cpu().tolist()
        ent_logits_rows = candidates.pair_logits[sample_index, safe_ent_qids].detach().cpu().tolist()

        cache: Dict[str, Any] = {}
        if want_ent_seed:
            seed_floor = max(
                min_logit,
                float(getattr(self, "role_entity_seed_min_logit", -2.0)),
            )
            seed_top_k = max(int(getattr(self, "role_entity_seed_top_k", 256)), 1)
            best_seed: Dict[Tuple[int, int], Tuple[float, int, int]] = {}
            for qid_e, ok_row, sp_row, lg_row in zip(
                safe_ent_qids, ent_valid_rows, ent_spans_rows, ent_logits_rows
            ):
                for c_idx, (ok, sp, lg) in enumerate(zip(ok_row, sp_row, lg_row)):
                    if not ok:
                        continue
                    s_i, e_i = int(sp[0]), int(sp[1])
                    if s_i < doc_offset or e_i <= s_i:
                        continue
                    if max_toks > 0 and (e_i - s_i) > max_toks:
                        continue
                    if lg < seed_floor:
                        continue
                    prev = best_seed.get((s_i, e_i))
                    if prev is None or lg > prev[0]:
                        best_seed[(s_i, e_i)] = (float(lg), qid_e, c_idx)
            if best_seed:
                ranked = sorted(
                    best_seed.items(),
                    key=lambda item: (-item[1][0], item[0][0], item[0][1]),
                )[:seed_top_k]
                q_idx = torch.tensor([item[1][1] for item in ranked], dtype=torch.long, device=device)
                c_idx_t = torch.tensor([item[1][2] for item in ranked], dtype=torch.long, device=device)
                cache["seed_tuples"] = [item[0] for item in ranked]
                cache["seed_spans"] = candidates.indices[sample_index, q_idx, c_idx_t].to(torch.long)
                cache["seed_logits"] = candidates.pair_logits[sample_index, q_idx, c_idx_t]
                cache["seed_states"] = candidates.candidate_states[sample_index, q_idx, c_idx_t]
                cache["seed_floor"] = seed_floor
                cache["seed_top_k"] = seed_top_k

        if want_ent_compat and self.role_entity_compat is not None:
            compat_floor = max(min_logit, -10.0)
            span_to_u: Dict[Tuple[int, int], int] = {}
            u_list: List[int] = []
            e_list: List[int] = []
            q_list: List[int] = []
            c_list: List[int] = []
            for e_pos, (qid_e, ok_row, sp_row, lg_row) in enumerate(
                zip(safe_ent_qids, ent_valid_rows, ent_spans_rows, ent_logits_rows)
            ):
                for c_idx, (ok, sp, lg) in enumerate(zip(ok_row, sp_row, lg_row)):
                    if not ok:
                        continue
                    s_i, e_i = int(sp[0]), int(sp[1])
                    if s_i < doc_offset or e_i <= s_i:
                        continue
                    if max_toks > 0 and (e_i - s_i) > max_toks:
                        continue
                    if lg < compat_floor:
                        continue
                    key = (s_i, e_i)
                    u_i = span_to_u.get(key)
                    if u_i is None:
                        u_i = len(span_to_u)
                        span_to_u[key] = u_i
                    u_list.append(u_i)
                    e_list.append(e_pos)
                    q_list.append(qid_e)
                    c_list.append(c_idx)
            if span_to_u:
                q_t = torch.tensor(q_list, dtype=torch.long, device=device)
                c_t = torch.tensor(c_list, dtype=torch.long, device=device)
                u_t = torch.tensor(u_list, dtype=torch.long, device=device)
                e_t = torch.tensor(e_list, dtype=torch.long, device=device)
                hit_logits = candidates.pair_logits[sample_index, q_t, c_t]
                ctx_table = self.role_entity_compat.build_packed_span_context(
                    query_states[safe_ent_qids], hit_logits, u_t, e_t, len(span_to_u)
                )
                if ctx_table is not None:
                    cache["compat_ctx"] = (span_to_u, ctx_table)

        return cache or None

    def forward_group(
        self,
        spec: RecordSpec,
        query_states: torch.Tensor,       # [Q, H] this sample's query states
        candidates,                        # CandidateTensorBatch (sample slice via index)
        sample_index: int,
        cluster_context: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
        entity_query_ids: Optional[Sequence[int]] = None,
        doc_offset: int = 0,
        sentence_ids: Optional[torch.Tensor] = None,
        token_states: Optional[torch.Tensor] = None,
        entity_role_cache: Optional[Dict[str, Any]] = None,
        token_state_cache: Optional[Dict[str, Any]] = None,
    ) -> RecordGroupOutput:
        """Decode one record group for one sample."""
        device = query_states.device
        field_specs = list(spec.fields)
        field_query_ids = [f.query_id for f in field_specs]
        query_count = min(
            query_states.shape[0],
            candidates.valid_mask.shape[1],
            candidates.pair_logits.shape[1],
            candidates.candidate_states.shape[1],
        )
        if query_count <= 0:
            raise ValueError("record routing requires at least one boundary query")
        valid_query_ids = [
            0 <= query_id < query_count for query_id in field_query_ids
        ]
        safe_field_query_ids = [
            min(max(query_id, 0), query_count - 1)
            for query_id in field_query_ids
        ]

        # Gather per-field candidate tensors (state / span / mask / logit) with one
        # host transfer for the group rather than a per-field torch.nonzero sync.
        field_cand_states: List[torch.Tensor] = []
        field_spans: List[torch.LongTensor] = []
        field_cand_mask: List[torch.BoolTensor] = []
        field_cand_logits: List[torch.Tensor] = []
        field_spans_list: List[List[List[int]]] = []
        cand_states_all = candidates.candidate_states
        valid_rows = candidates.valid_mask[sample_index, safe_field_query_ids].cpu().tolist()
        spans_rows = candidates.indices[sample_index, safe_field_query_ids].cpu().tolist()
        total_cands = candidates.valid_mask.shape[2]
        anchor_f_idx = (
            field_query_ids.index(spec.anchor_query_id)
            if spec.mode == "natural" and spec.anchor_query_id in field_query_ids
            else -1
        )
        max_toks = getattr(self, "max_field_tokens", 0) or 0
        min_logit = getattr(self, "field_min_pair_logit", float("-inf"))
        logits_rows = (
            candidates.pair_logits[sample_index, safe_field_query_ids].cpu().tolist()
            if min_logit > float("-inf") else None
        )
        for f_idx, (qid, query_valid) in enumerate(zip(safe_field_query_ids, valid_query_ids)):
            row_spans = spans_rows[f_idx]
            cap_width = max_toks > 0 and f_idx != anchor_f_idx
            keep_list = (
                [
                    c for c, ok in enumerate(valid_rows[f_idx])
                    if ok
                    and (not cap_width or (row_spans[c][1] - row_spans[c][0]) <= max_toks)
                    and (
                        logits_rows is None
                        or f_idx == anchor_f_idx
                        or logits_rows[f_idx][c] >= min_logit
                    )
                ]
                if query_valid else []
            )
            if len(keep_list) == total_cands:
                spans = candidates.indices[sample_index, qid]
                logits = candidates.pair_logits[sample_index, qid]
                states = cand_states_all[sample_index, qid]
                span_pairs = spans_rows[f_idx]
            elif keep_list:
                keep = torch.tensor(keep_list, dtype=torch.long, device=device)
                spans = candidates.indices[sample_index, qid][keep]    # [Cf, 2]
                logits = candidates.pair_logits[sample_index, qid][keep]  # [Cf]
                states = cand_states_all[sample_index, qid][keep]      # [Cf, H]
                row_spans = spans_rows[f_idx]
                span_pairs = [row_spans[c] for c in keep_list]
            else:
                spans = candidates.indices.new_zeros((0, 2))
                logits = candidates.pair_logits.new_zeros((0,))
                states = cand_states_all.new_zeros((0, cand_states_all.shape[-1]))
                span_pairs = []
            field_cand_states.append(states)
            field_spans.append(spans.to(torch.long))
            field_cand_mask.append(torch.ones(len(keep_list), dtype=torch.bool, device=device))
            field_cand_logits.append(logits)
            field_spans_list.append(span_pairs)

        ent_span_ctx: Any = None
        want_ent_seed = (
            bool(getattr(self, "seed_roles_from_entities", False))
            and spec.task_type == "events"
        )
        want_ent_compat = (
            getattr(self, "role_entity_compat", None) is not None
            and spec.task_type == "events"
        )
        if want_ent_seed or want_ent_compat:
            ent_cache = entity_role_cache
            if ent_cache is None and entity_query_ids:
                ent_cache = self.prepare_entity_role_cache(
                    query_states, candidates, sample_index, entity_query_ids, doc_offset=doc_offset
                )
            if ent_cache:
                seed_tuples = ent_cache.get("seed_tuples")
                if want_ent_seed and seed_tuples:
                    seed_spans_all = ent_cache["seed_spans"]
                    seed_logits_all = ent_cache["seed_logits"]
                    seed_states_all = ent_cache["seed_states"]
                    seeded_total = 0
                    for f_idx in range(len(field_specs)):
                        if f_idx == anchor_f_idx:
                            continue
                        existing = {
                            (int(sp[0]), int(sp[1])) for sp in field_spans_list[f_idx]
                        }
                        keep_seed = [
                            s_pos for s_pos, sp in enumerate(seed_tuples) if sp not in existing
                        ]
                        if not keep_seed:
                            continue
                        seeded_total += len(keep_seed)
                        if len(keep_seed) == len(seed_tuples):
                            add_spans = seed_spans_all
                            add_logits = seed_logits_all
                            add_states = seed_states_all
                            added_pairs = [[sp[0], sp[1]] for sp in seed_tuples]
                        else:
                            s_idx_t = torch.tensor(keep_seed, dtype=torch.long, device=device)
                            add_spans = seed_spans_all.index_select(0, s_idx_t)
                            add_logits = seed_logits_all.index_select(0, s_idx_t)
                            add_states = seed_states_all.index_select(0, s_idx_t)
                            added_pairs = [
                                [seed_tuples[s_pos][0], seed_tuples[s_pos][1]]
                                for s_pos in keep_seed
                            ]
                        add_mask = torch.ones(len(keep_seed), dtype=torch.bool, device=device)
                        field_spans[f_idx] = torch.cat([field_spans[f_idx], add_spans], dim=0)
                        field_cand_logits[f_idx] = torch.cat([field_cand_logits[f_idx], add_logits], dim=0)
                        field_cand_states[f_idx] = torch.cat([field_cand_states[f_idx], add_states], dim=0)
                        field_cand_mask[f_idx] = torch.cat([field_cand_mask[f_idx], add_mask], dim=0)
                        field_spans_list[f_idx] = list(field_spans_list[f_idx]) + added_pairs
                    if seeded_total and not getattr(self, "_entity_seed_logged", False):
                        self._entity_seed_logged = True
                        logger.info(
                            "[treatment-gate] record_role_seed_from_entities active: seeded %d role candidate edges (min_logit=%.2f, top_k=%d)",
                            seeded_total,
                            float(ent_cache["seed_floor"]),
                            int(ent_cache["seed_top_k"]),
                        )
                if want_ent_compat:
                    ent_span_ctx = ent_cache.get("compat_ctx")

        if self.cluster_ctx is not None and cluster_context:
            matched_cands = 0
            for f_idx, span_pairs in enumerate(field_spans_list):
                if f_idx == anchor_f_idx or not span_pairs:
                    continue
                hits = [
                    (c_i, cluster_context[(int(s), int(e))])
                    for c_i, (s, e) in enumerate(span_pairs)
                    if (int(s), int(e)) in cluster_context
                ]
                if not hits:
                    continue
                matched_cands += len(hits)
                states_f = field_cand_states[f_idx].clone()
                hit_idx = torch.tensor([h[0] for h in hits], dtype=torch.long, device=device)
                ctx_t = torch.stack([h[1] for h in hits], dim=0).to(
                    device=states_f.device, dtype=states_f.dtype
                )
                states_f[hit_idx] = self.cluster_ctx(states_f[hit_idx], ctx_t).to(dtype=states_f.dtype)
                field_cand_states[f_idx] = states_f
            if matched_cands and not getattr(self, "_cluster_ctx_logged", False):
                self._cluster_ctx_logged = True
                logger.info(
                    "[treatment-gate] record_cluster_context active: enriched %d candidate spans (gate=%.6f)",
                    matched_cands,
                    float(self.cluster_ctx.gate.detach().cpu().item()),
                )

        content_prefix = (
            token_state_cache.get("content_prefix") if token_state_cache else None
        )
        if (
            content_prefix is None
            and getattr(self, "span_content", None) is not None
            and token_states is not None
            and token_states.shape[0] > 0
        ):
            content_prefix = self.span_content.build_prefix(token_states)
        if content_prefix is not None and getattr(self, "span_content", None) is not None:
            enriched_total = 0
            for f_idx in range(len(field_cand_states)):
                if field_cand_states[f_idx].shape[0] == 0:
                    continue
                enriched_total += int(field_cand_states[f_idx].shape[0])
                field_cand_states[f_idx] = self.span_content.enrich_from_prefix(
                    field_cand_states[f_idx],
                    field_spans[f_idx],
                    content_prefix,
                )
            if enriched_total and not getattr(self, "_span_content_logged", False):
                self._span_content_logged = True
                logger.info(
                    "[treatment-gate] record_candidate_span_content active: enriched %d candidates (content_dim=%d, proj_out_norm=%.6f)",
                    enriched_total,
                    int(self.span_content.content_dim),
                    float(self.span_content.proj_out.weight.detach().norm().cpu().item()),
                )

        fq = query_states[safe_field_query_ids]                    # [F, H]

        instance_seed: List[Optional[Tuple[int, int]]] = []
        instance_spans: List[Optional[Tuple[int, int]]] = []

        if spec.mode == "natural":
            anchor_field_idx = field_query_ids.index(spec.anchor_query_id)
            anchor_states = field_cand_states[anchor_field_idx]    # [Ca, H]
            anchor_spans = field_spans[anchor_field_idx]
            anchor_logits = field_cand_logits[anchor_field_idx]
            ni = anchor_states.shape[0]
            inst_states = anchor_states
            object_logits = anchor_logits
            for c, (start, end) in enumerate(field_spans_list[anchor_field_idx]):
                instance_seed.append((anchor_field_idx, c))
                instance_spans.append((int(start), int(end)))
        elif spec.mode == "latent":
            seed_states: List[torch.Tensor] = []
            seed_scores: List[torch.Tensor] = []
            for f_idx, states in enumerate(field_cand_states):
                if states.shape[0] == 0:
                    continue
                scores = self.latent_seed_head(states).squeeze(-1)  # [Cf]
                span_pairs = field_spans_list[f_idx]
                for c in range(states.shape[0]):
                    seed_states.append(states[c])
                    seed_scores.append(scores[c])
                    instance_seed.append((f_idx, c))
                    sp = span_pairs[c]
                    instance_spans.append((int(sp[0]), int(sp[1])))
            if seed_states:
                inst_states = torch.stack(seed_states, dim=0)
                object_logits = torch.stack(seed_scores, dim=0)
            else:
                inst_states = query_states.new_zeros((0, self.hidden_size))
                object_logits = query_states.new_zeros((0,))
        else:  # anchorless
            inst_states = self._anchorless_states(field_cand_states)  # [I, H]
            object_logits = self.object_head(inst_states).squeeze(-1)  # [I]
            for _ in range(inst_states.shape[0]):
                instance_seed.append(None)
                instance_spans.append(None)

        assign_logits = self._assign_logits(inst_states, fq, field_cand_states)
        if self.link is not None and spec.mode == "natural" and inst_states.shape[0] > 0:
            link_extra: Dict[str, Any] = {}
            if getattr(self.link, "struct_geom", None) is not None:
                link_extra["sentence_ids"] = sentence_ids
            if getattr(self.link, "between_in", None) is not None:
                between_prefix = (
                    token_state_cache.get("between_prefix") if token_state_cache else None
                )
                if between_prefix is not None:
                    link_extra["between_prefix"] = between_prefix
                else:
                    link_extra["token_states"] = token_states
            if link_extra:
                link = self.link(
                    inst_states, fq, field_cand_states, anchor_spans, field_spans,
                    **link_extra,
                )
            else:
                link = self.link(inst_states, fq, field_cand_states, anchor_spans, field_spans)
            assign_logits = [a if l is None else torch.cat([a[:, :1], a[:, 1:] + l], dim=-1)
                             for a, l in zip(assign_logits, link)]
        if ent_span_ctx and self.role_entity_compat is not None and inst_states.shape[0] > 0:
            compat_hits = 0
            new_assign: List[torch.Tensor] = []
            for f_idx, a in enumerate(assign_logits):
                if f_idx == anchor_f_idx or a.shape[-1] <= 1:
                    new_assign.append(a)
                    continue
                delta = self.role_entity_compat.score_field(
                    fq[f_idx], field_spans_list[f_idx], ent_span_ctx
                )
                if delta is None:
                    new_assign.append(a)
                else:
                    compat_hits += 1
                    new_assign.append(torch.cat([a[:, :1], a[:, 1:] + delta.unsqueeze(0)], dim=-1))
            assign_logits = new_assign
            if compat_hits and not getattr(self, "_role_entity_compat_logged", False):
                self._role_entity_compat_logged = True
                logger.info(
                    "[treatment-gate] record_role_entity_compat active: scored %d role fields (role_q_norm=%.6f)",
                    compat_hits,
                    float(self.role_entity_compat.role_q.weight.detach().norm().cpu().item()),
                )
        coref_logits = None
        if self.coref is not None and spec.mode == "natural" and inst_states.shape[0] > 0:
            if getattr(self.coref, "sent_dist", None) is not None:
                coref_logits = self.coref(inst_states, anchor_spans, sentence_ids=sentence_ids)
            else:
                coref_logits = self.coref(inst_states, anchor_spans)

        return RecordGroupOutput(
            spec=spec,
            object_logits=object_logits,
            assign_logits=assign_logits,
            field_query_ids=field_query_ids,
            field_specs=field_specs,
            field_spans=field_spans,
            field_cand_mask=field_cand_mask,
            field_cand_logits=field_cand_logits,
            instance_seed=instance_seed,
            instance_spans=instance_spans,
            coref_logits=coref_logits,
            max_field_tokens=int(max_toks),
        )


__all__ = [
    "InstanceCandidate",
    "InstanceCandidateBatch",
    "create_anchor_instances",
    "FieldAssignmentScorer",
    "RecordSetOutput",
    "RecordSetDecoder",
    "RecordGroupOutput",
    "DenseRecordGroupOutput",
    "DenseRecordBatchOutput",
    "PackedRecordDecodeOutput",
    "packed_record_group_to_ragged",
    "RecordHead",
    "RoleEntityCompat",
    "extract_entity_query_ids",
    "DecodedRecord",
    "decode_group",
    "derive_count",
    "compute_group_loss",
    "compute_dense_group_loss",
    "build_dense_record_cost",
]


# =============================================================================
# Global record decoding
# =============================================================================

@dataclass
class DecodedRecord:
    """One decoded record: field query id -> selected half-open token spans."""

    fields: Dict[int, List[Tuple[int, int]]] = field(default_factory=dict)
    field_scores: Dict[int, List[float]] = field(default_factory=dict)
    anchor_span: Optional[Tuple[int, int]] = None
    score: float = 0.0


def _dedup_key(rec: DecodedRecord) -> Tuple:
    return tuple(
        (qid, tuple(sorted(spans)))
        for qid, spans in sorted(rec.fields.items())
    )


def _resolve_within_instance_role_collisions(
    rec: DecodedRecord,
    group: RecordGroupOutput,
) -> None:
    """Resolve same-span cross-role collisions on one decoded record instance in place.

    Non-anchor roles compete for each exact ``(start, end)`` span; the highest-scoring role wins
    unless every pair among the kept roles appears in ``group.spec.shared_role_pairs``.
    """
    non_anchor = [
        f for f in group.field_specs if f.query_id != group.spec.anchor_query_id
    ]
    if len(non_anchor) <= 1:
        return
    span_claims: Dict[Tuple[int, int], List[Tuple[float, int, int, str]]] = {}
    for fspec in non_anchor:
        qid = fspec.query_id
        spans = rec.fields.get(qid)
        if not spans:
            continue
        scores = rec.field_scores.get(qid) or [0.0] * len(spans)
        best_by_span: Dict[Tuple[int, int], float] = {}
        for sp, sc in zip(spans, scores):
            val = float(sc)
            if sp not in best_by_span or val > best_by_span[sp]:
                best_by_span[sp] = val
        for sp, best_sc in best_by_span.items():
            span_claims.setdefault(sp, []).append(
                (best_sc, -fspec.role_index, qid, fspec.name)
            )

    allowed_pairs = {tuple(sorted(p)) for p in group.spec.shared_role_pairs}
    drop_on_qid: Dict[int, set] = {}
    for sp, claims in span_claims.items():
        if len(claims) <= 1:
            continue
        claims.sort(reverse=True)
        kept: List[Tuple[int, str]] = []
        for _sc, _neg_idx, qid, role_name in claims:
            if all(
                tuple(sorted((role_name, prev_role))) in allowed_pairs
                for _prev_qid, prev_role in kept
            ):
                kept.append((qid, role_name))
            else:
                drop_on_qid.setdefault(qid, set()).add(sp)

    for qid, to_drop in drop_on_qid.items():
        spans = rec.fields.get(qid, [])
        scores = rec.field_scores.get(qid, [])
        new_spans: List[Tuple[int, int]] = []
        new_scores: List[float] = []
        for idx, sp in enumerate(spans):
            if sp in to_drop:
                continue
            new_spans.append(sp)
            if idx < len(scores):
                new_scores.append(scores[idx])
        if new_spans:
            rec.fields[qid] = new_spans
            rec.field_scores[qid] = new_scores
        else:
            rec.fields.pop(qid, None)
            rec.field_scores.pop(qid, None)


def decode_group(
    group: RecordGroupOutput,
    *,
    anchor_threshold: float = 0.5,
    field_threshold: float = 0.5,
    object_threshold: float = 0.5,
    temperature: float = 1.0,
    merge_coreferent: str = "off",
    coref_threshold: float = 0.5,
    max_field_tokens: int = 48,
    min_field_pair_logit: float = -10.0,
    doc_offset: int = 0,
    within_instance_role_exclusive: bool = False,
) -> List[DecodedRecord]:
    """Decode one record group into a list of :class:`DecodedRecord`.

    ``merge_coreferent`` (natural mode, COREFERENT_OWNERSHIP_SPEC 3b-i): selected instances that
    score a shared argument candidate at >= ``field_threshold`` BEFORE exclusive allocation are one
    event. The strongest keeps its row, the others contribute only their trigger spans. Read
    before allocation on purpose: exclusive allocation gives each candidate to ONE instance, so
    two mentions of one event never share a DECODED argument.
    """
    ni = group.num_instances
    if ni == 0:
        return []
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    # Every tensor read below is ONE `.tolist()`: `float(t[i])` on a device tensor syncs per
    # element, which made decode ~half of eval time on a GPU device (measured 2026-10-01).
    obj_prob = torch.sigmoid(group.object_logits.detach() / temperature).tolist()
    select_thr = object_threshold if group.spec.mode == "anchorless" else anchor_threshold
    order = sorted(range(ni), key=lambda i: (-obj_prob[i], i))
    selected_instances = [
        inst for inst in order if obj_prob[inst] >= select_thr
    ]
    coref_members: Dict[int, List[int]] = {}
    merge_coreferent = {True: "args", False: "off"}.get(merge_coreferent, merge_coreferent)
    if merge_coreferent != "off" and group.spec.mode == "natural" and len(selected_instances) > 1:
        if merge_coreferent == "link":
            # A merge the setting promises and the model cannot do must fail LOUDLY: traced 2026-10-06,
            # eval overrides set `link` on a checkpoint without the module, coref_logits stayed None and
            # every threshold "merged" nothing -- a gate that could not fail.
            if group.coref_logits is None:
                raise ValueError("record_merge_coreferent: link, but this model has no coreference link "
                                 "(record_coref_link was off when it was built)")
            selected_instances, coref_members = _merge_by_link(group, selected_instances, coref_threshold)
        elif merge_coreferent == "args":
            selected_instances, coref_members = _merge_coreferent_instances(
                group, selected_instances, field_threshold, temperature)

    # Filter out multi-sentence / reranker-vetoed field candidates before exclusive
    # allocation and per-instance selection. RecordHead scores candidates from endpoint
    # states alone (which carries no inside-token or span-length penalty), so a 100-token
    # span starting at "San'a, Yemen" and ending at "Strait of Hormuz" has pair_logit ~ -25
    # yet receives high endpoint assignment score.
    anchor_f_idx = (
        group.field_query_ids.index(group.spec.anchor_query_id)
        if group.spec.mode == "natural" and group.spec.anchor_query_id in group.field_query_ids
        else -1
    )
    cand_allowed: List[Optional[List[bool]]] = []
    for f_idx, fspec in enumerate(group.field_specs):
        if f_idx == anchor_f_idx or group.field_spans[f_idx].shape[0] == 0:
            cand_allowed.append(None)
            continue
        spans_t = group.field_spans[f_idx]
        widths = spans_t[:, 1] - spans_t[:, 0]
        ok = torch.ones_like(widths, dtype=torch.bool)
        if max_field_tokens > 0:
            ok = ok & (widths <= max_field_tokens)
        if group.field_cand_logits and f_idx < len(group.field_cand_logits):
            # Prefix choice tokens are literals embedded before the document (end <= doc_offset)
            # whose pair score is ~0 (-20); only apply min_field_pair_logit to document spans.
            is_prefix_choice = spans_t[:, 1] <= doc_offset
            ok = ok & (is_prefix_choice | (group.field_cand_logits[f_idx] >= min_field_pair_logit))
        cand_allowed.append(None if bool(ok.all()) else ok.cpu().tolist())

    # Exclusive fields are a global assignment problem: greedily letting the
    # highest-object instance claim its favorite candidate can force later
    # instances onto unrelated spans. Solve scalar fields jointly and allocate
    # each list candidate to its strongest instance.
    scalar_choices: Dict[Tuple[int, int], Optional[Tuple[int, float]]] = {}
    list_owners: Dict[Tuple[int, int], Tuple[int, float]] = {}
    for f_idx, fspec in enumerate(group.field_specs):
        if not fspec.exclusive or not selected_instances:
            continue
        logits = torch.stack([
            group.assign_logits[f_idx][inst].detach() / temperature
            for inst in selected_instances
        ])
        allowed = cand_allowed[f_idx]
        if allowed is not None and logits.shape[-1] > 1:
            allow_t = torch.tensor(allowed, dtype=torch.bool, device=logits.device)
            logits[:, 1:] = logits[:, 1:].masked_fill(~allow_t.unsqueeze(0), MASK_LOGIT)
        candidate_count = max(int(logits.shape[-1]) - 1, 0)
        if fspec.cardinality.is_scalar:
            if candidate_count == 0:
                for inst in selected_instances:
                    scalar_choices[(inst, f_idx)] = None
                continue
            probs = torch.softmax(logits, dim=-1)
            candidate_probs = probs[:, 1:]
            eps = torch.finfo(candidate_probs.dtype).eps
            candidate_cost = -torch.log(candidate_probs.clamp_min(eps))
            row_count = len(selected_instances)
            diagonal = -torch.log(probs[:, 0].clamp_min(eps))
            if not fspec.allows_absent:
                # Keep a finite emergency ABSENT column for under-capacity
                # schemas, but never prefer it while a candidate is available.
                diagonal = candidate_cost.max().detach() + 50.0
                diagonal = diagonal.expand(row_count)
            invalid_cost = max(
                float(candidate_cost.max()),
                float(diagonal.max()),
            ) + 1_000.0
            absent_cost = candidate_cost.new_full(
                (row_count, row_count),
                invalid_cost,
            )
            absent_cost[torch.arange(row_count), torch.arange(row_count)] = diagonal
            cost = torch.cat((candidate_cost, absent_cost), dim=-1)
            rows, cols = linear_sum_assignment(cost)
            assignments = {int(row): int(col) for row, col in zip(rows, cols)}
            candidate_probs_list = candidate_probs.tolist()
            for row, inst in enumerate(selected_instances):
                col = assignments.get(row, candidate_count + row)
                if col >= candidate_count:
                    scalar_choices[(inst, f_idx)] = None
                    continue
                probability = candidate_probs_list[row][col]
                if probability < field_threshold and fspec.allows_absent:
                    scalar_choices[(inst, f_idx)] = None
                    continue
                scalar_choices[(inst, f_idx)] = (col, probability)
        else:
            if candidate_count == 0:
                continue
            best_prob, best_row = torch.sigmoid(logits[:, 1:]).max(dim=0)
            for cand_idx, (probability, row) in enumerate(zip(best_prob.tolist(), best_row.tolist())):
                if probability >= field_threshold:
                    list_owners[(f_idx, cand_idx)] = (
                        selected_instances[row],
                        probability,
                    )

    records: List[DecodedRecord] = []
    field_spans = [spans.tolist() for spans in group.field_spans]
    for inst in selected_instances:
        rec = DecodedRecord(score=obj_prob[inst])
        anchor_field_idx = None
        if group.spec.mode == "natural":
            anchor_field_idx = group.field_query_ids.index(group.spec.anchor_query_id)
            seed = group.instance_seed[inst]
            if seed is not None:
                rec.anchor_span = group.instance_spans[inst]

        for f_idx, fspec in enumerate(group.field_specs):
            qid = fspec.query_id
            spans = field_spans[f_idx]
            logits_row = group.assign_logits[f_idx][inst].detach() / temperature
            if anchor_field_idx is not None and f_idx == anchor_field_idx:
                if rec.anchor_span is not None:
                    rec.fields.setdefault(qid, []).append(rec.anchor_span)
                    rec.field_scores.setdefault(qid, []).append(rec.score)
                for member in coref_members.get(inst, []):
                    span = group.instance_spans[member]
                    if span is not None and span not in rec.fields.get(qid, []):
                        rec.fields.setdefault(qid, []).append(span)
                        rec.field_scores.setdefault(qid, []).append(obj_prob[member])
                continue

            if fspec.cardinality.is_scalar:
                if fspec.exclusive:
                    choice = scalar_choices.get((inst, f_idx))
                    if choice is None:
                        continue
                    cand_idx, probability = choice
                    span = (spans[cand_idx][0], spans[cand_idx][1])
                    rec.fields.setdefault(qid, []).append(span)
                    rec.field_scores.setdefault(qid, []).append(probability)
                    continue
                allowed = cand_allowed[f_idx]
                if allowed is not None and logits_row.shape[-1] > 1:
                    allow_t = torch.tensor(allowed, dtype=torch.bool, device=logits_row.device)
                    logits_row = logits_row.clone()
                    logits_row[1:] = logits_row[1:].masked_fill(~allow_t, MASK_LOGIT)
                probs = torch.softmax(logits_row, dim=-1)
                probs_list = probs.tolist()
                chosen = None
                for col in torch.argsort(probs, descending=True).tolist():
                    if col == 0:
                        if fspec.allows_absent:
                            chosen = 0
                            break
                        continue
                    if allowed is not None and not allowed[col - 1]:
                        continue
                    chosen = col
                    break
                if chosen is None or chosen == 0:
                    continue
                if probs_list[chosen] < field_threshold and fspec.allows_absent:
                    continue
                cand_idx = chosen - 1
                span = (spans[cand_idx][0], spans[cand_idx][1])
                rec.fields.setdefault(qid, []).append(span)
                rec.field_scores.setdefault(qid, []).append(probs_list[chosen])
            else:
                cand_logits = logits_row[1:]
                if cand_logits.numel() == 0:
                    continue
                allowed = cand_allowed[f_idx]
                probs = torch.sigmoid(cand_logits).tolist()
                selected: List[Tuple[int, int]] = []
                selected_scores: List[float] = []
                for cand_idx in range(cand_logits.shape[0]):
                    if allowed is not None and not allowed[cand_idx]:
                        continue
                    if fspec.exclusive:
                        owner = list_owners.get((f_idx, cand_idx))
                        if owner is None or owner[0] != inst:
                            continue
                        probability = owner[1]
                    else:
                        probability = probs[cand_idx]
                        if probability < field_threshold:
                            continue
                    span = (spans[cand_idx][0], spans[cand_idx][1])
                    selected.append(span)
                    selected_scores.append(probability)
                if selected:
                    if (
                        fspec.max_fillers is not None
                        and len(selected) > fspec.max_fillers
                    ):
                        keep_order = sorted(
                            range(len(selected)),
                            key=lambda idx: (
                                -selected_scores[idx],
                                selected[idx][0],
                                selected[idx][1],
                                idx,
                            ),
                        )[: fspec.max_fillers]
                        keep_order.sort()
                        selected = [selected[idx] for idx in keep_order]
                        selected_scores = [selected_scores[idx] for idx in keep_order]
                    rec.fields.setdefault(qid, []).extend(selected)
                    rec.field_scores.setdefault(qid, []).extend(selected_scores)
        effective_role_exclusive = (
            group.spec.within_instance_role_exclusive
            if group.spec.within_instance_role_exclusive is not None
            else bool(within_instance_role_exclusive)
        )
        if effective_role_exclusive and rec.fields:
            _resolve_within_instance_role_collisions(rec, group)
        if rec.fields:
            records.append(rec)

    if group.spec.mode in ("latent", "anchorless"):
        best: Dict[Tuple, DecodedRecord] = {}
        for rec in records:
            key = _dedup_key(rec)
            if key not in best or rec.score > best[key].score:
                best[key] = rec
        records = list(best.values())
    elif group.spec.mode == "natural":
        records.sort(
            key=lambda record: (
                record.anchor_span is None,
                record.anchor_span or (0, 0),
            )
        )
    return records


def _merge_by_link(group: RecordGroupOutput, selected: List[int], threshold: float):
    """(representatives, {representative: members}) -- single linkage on sigmoid(coref_logits) >= threshold."""
    prob = torch.sigmoid(group.coref_logits.detach()).tolist()
    parent = {i: i for i in selected}
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a_pos, a in enumerate(selected):
        for b in selected[a_pos + 1:]:
            if prob[a][b] >= threshold and root(a) != root(b):
                parent[root(b)] = root(a)
    reps, members = [], {}
    for inst in selected:
        r = root(inst)
        if r == inst:
            reps.append(inst)
        else:
            members.setdefault(r, []).append(inst)
    return reps, members


def _merge_coreferent_instances(group: RecordGroupOutput, selected: List[int], field_threshold: float,
                                temperature: float):
    """(representatives in selection order, {representative: other members}) -- union of instances that
    score at least one shared list-field candidate at >= field_threshold."""
    high = {}
    for inst in selected:
        high[inst] = {(f, c) for f, fs in enumerate(group.field_specs) if not fs.cardinality.is_scalar
                      for c, p in enumerate(torch.sigmoid(group.assign_logits[f][inst, 1:].detach() / temperature).tolist())
                      if p >= field_threshold}
    parent = {i: i for i in selected}
    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for a_pos, a in enumerate(selected):
        for b in selected[a_pos + 1:]:
            if high[a] & high[b] and root(a) != root(b):
                parent[root(b)] = root(a)
    reps, members = [], {}
    for inst in selected:                                   # selected is already strongest-first
        r = root(inst)
        if r == inst:
            reps.append(inst)
        else:
            members.setdefault(r, []).append(inst)
    return reps, members


def derive_count(records: List[DecodedRecord]) -> int:
    """Record count is the number of selected instances - never predicted."""
    return len(records)


# =============================================================================
# Record training losses
# =============================================================================

def _span_index(field_spans: torch.LongTensor) -> Dict[Tuple[int, int], int]:
    """Map each (start, end) span to its row. One `.tolist()` is one device sync; reading
    elements with `int()` synced per element and took 37.6% of an eb18 step at 768 spans."""
    return {(row[0], row[1]): i for i, row in enumerate(field_spans.tolist())}


def _resolve_value_cols(value_alternatives, span_to_idx):
    return [
        idx + 1 for span in value_alternatives
        if (idx := span_to_idx.get((int(span[0]), int(span[1])))) is not None
    ]


def _scalar_field_nll(logits_row: torch.Tensor, target_cols) -> torch.Tensor:
    logp = F.log_softmax(logits_row, dim=-1)
    cols = target_cols or [0]
    max_idx = logits_row.shape[-1] - 1
    cols = [min(c, max_idx) for c in cols if 0 <= c <= max_idx] or [0]
    idx = torch.tensor(cols, dtype=torch.long, device=logits_row.device)
    return -torch.logsumexp(logp[idx], dim=-1)


def _list_field_bce(logits_row: torch.Tensor, positive_cols, hard_k: int = 0,
                    ignore_cols=()) -> torch.Tensor:
    """BCE over a list field's candidates.

    ``hard_k`` = 0 (historical): the mean over EVERY candidate (up to the 768 budget), which
    divides a missed gold argument's surprisal by ~768 -- traced on eb18, gold arguments at
    P 0.000-0.038 scored a loss of 0.004-0.07. ``hard_k`` > 0: the mean over the gold
    candidates, plus the mean over the ``hard_k`` highest-scoring wrong ones. The two means
    are added, so a missed gold argument's gradient is ``(P - 1) / n_gold`` and does not
    shrink as K grows. An empty role has no gold mean; it is the mean over those K wrong
    candidates only. ``ignore_cols`` excludes candidates overlapping an unresolved gold value
    on a partially matched field from the negative set.
    """
    cand_logits = logits_row[1:]
    if cand_logits.numel() == 0:
        return logits_row.new_zeros(())
    target = torch.zeros_like(cand_logits)
    n = cand_logits.shape[0]
    for col in positive_cols:
        idx = col - 1
        if 0 <= idx < n:
            target[idx] = 1.0
    ignore = torch.zeros(n, dtype=torch.bool, device=cand_logits.device)
    if ignore_cols:
        for col in ignore_cols:
            idx = col - 1
            if 0 <= idx < n and target[idx] == 0:
                ignore[idx] = True
    if hard_k > 0:
        pos = target > 0
        n_pos = int(pos.sum())
        n_ignore = int(ignore.sum()) if ignore_cols else 0
        k = min(hard_k, max(n - n_pos - n_ignore, 0))
        loss = cand_logits.new_zeros(())
        if n_pos:
            loss = loss + F.binary_cross_entropy_with_logits(
                cand_logits[pos], target[pos], reduction="mean"
            )
        if k:
            wrong = cand_logits.detach().masked_fill(pos | ignore, float("-inf"))
            neg = torch.zeros_like(pos)
            neg = neg.index_fill(0, torch.topk(wrong, k).indices, True)
            loss = loss + F.binary_cross_entropy_with_logits(
                cand_logits[neg], target[neg], reduction="mean"
            )
        return loss
    if ignore_cols:
        keep = ~ignore
        if not bool(keep.any()):
            return logits_row.new_zeros(())
        return F.binary_cross_entropy_with_logits(
            cand_logits[keep], target[keep], reduction="mean"
        )
    return F.binary_cross_entropy_with_logits(cand_logits, target, reduction="mean")


def _gold_spans_unresolved(record: RecordTarget, fspec, cols) -> bool:
    """Gold values exist (aligned or unaligned), and none are candidates of this field.

    An empty ``values`` tuple with ``has_unaligned=False`` is a real absence and stays
    supervised. A candidate miss or word-alignment miss is not an absence: an
    all-negative target pushes the hardest candidates down with no positive column.
    """
    target = record.field_for_query(fspec.query_id)
    return target is not None and (bool(target.values) or target.has_unaligned) and not cols


def _annotated_field_mask(records: Sequence[RecordTarget], field_specs, device) -> torch.Tensor:
    """``[n_gold, n_fields]``: the annotation has values, matched or not."""
    mask = torch.zeros(len(records), len(field_specs), dtype=torch.bool, device=device)
    for gold_index, record in enumerate(records):
        for field_index, field_spec in enumerate(field_specs):
            target = record.field_for_query(field_spec.query_id)
            if target is not None and (target.values or target.has_unaligned):
                mask[gold_index, field_index] = True
    return mask


def _field_target_cols(fspec, record: RecordTarget, span_to_idx):
    ft = record.field_for_query(fspec.query_id)
    has_gold = bool(ft is not None and any(ft.values))
    if fspec.cardinality.is_scalar:
        return (
            _resolve_value_cols(ft.values[0], span_to_idx)
            if ft is not None and ft.values else [],
            True,
            has_gold,
        )
    cols = []
    if ft is not None:
        for value in ft.values:
            cols.extend(_resolve_value_cols(value, span_to_idx))
    return cols, False, has_gold


def _unresolved_overlap_cols(record: RecordTarget, fspec, span_to_idx) -> List[int]:
    """Candidate columns that overlap an unresolved gold value of this field."""
    ft = record.field_for_query(fspec.query_id)
    if ft is None or not ft.values:
        return []
    missed = [
        (int(s[0]), int(s[1]))
        for value in ft.values
        if not _resolve_value_cols(value, span_to_idx)
        for s in value
    ]
    if not missed:
        return []
    return [
        idx + 1
        for (cs, ce), idx in span_to_idx.items()
        if any(cs < ge and gs < ce for gs, ge in missed)
    ]


def _instance_field_loss(group, inst: int, record: RecordTarget, span_indices, hard_k: int = 0,
                         drop_anchor: bool = False, empty_role_weight: float = 1.0) -> torch.Tensor:
    """Mean over the record's fields of each field's assignment loss for instance ``inst``.

    ``drop_anchor`` (natural mode, `record_drop_anchor_field_loss`) leaves the ANCHOR field's own row out of the
    sum -- decode never reads it -- while the divisor still counts it, so every role term keeps its exact weight.
    A field whose gold spans missed the candidate pool is likewise left out of the sum and kept in the divisor:
    it is not trained as an empty role.
    ``empty_role_weight`` scales empty (unannotated, ``n_pos == 0``) list-field rows on matched gold instances
    while keeping ``n_pos > 0`` rows at ``1.0x``.
    """
    total = group.object_logits.new_zeros(())
    n_fields = 0
    for f_idx, fspec in enumerate(group.field_specs):
        if drop_anchor and group.spec.mode == "natural" and fspec.query_id == group.spec.anchor_query_id:
            n_fields += 1
            _note_anchor_field_drop()
            continue
        cols, is_scalar, _has_gold = _field_target_cols(fspec, record, span_indices[f_idx])
        if _gold_spans_unresolved(record, fspec, cols):
            # Non-empty gold whose span missed the candidate pool: withhold
            # rather than supervising ABSENT / empty, and keep the field in
            # the divisor so the other roles keep their weight.
            n_fields += 1
            continue
        row = group.assign_logits[f_idx][inst]
        ignore = () if is_scalar else _unresolved_overlap_cols(record, fspec, span_indices[f_idx])
        if is_scalar:
            field_term = _scalar_field_nll(row, cols)
        else:
            field_term = _list_field_bce(row, cols, hard_k, ignore)
            if empty_role_weight != 1.0 and not any(1 <= c <= row.shape[0] - 1 for c in cols):
                field_term = field_term * empty_role_weight
        total = total + field_term
        n_fields += 1
    return total / max(n_fields, 1)


def _instance_field_logprob(group, inst: int, record: RecordTarget, span_indices) -> torch.Tensor:
    total = group.object_logits.new_zeros(())
    for f_idx, fspec in enumerate(group.field_specs):
        cols, is_scalar, _has_gold = _field_target_cols(fspec, record, span_indices[f_idx])
        if _gold_spans_unresolved(record, fspec, cols):
            continue
        row = group.assign_logits[f_idx][inst]
        if is_scalar:
            total = total - _scalar_field_nll(row, cols)
        else:
            cand_logits = row[1:]
            if cand_logits.numel() == 0:
                continue
            n = cand_logits.shape[0]
            target = torch.zeros_like(cand_logits)
            for col in cols:
                idx = col - 1
                if 0 <= idx < n:
                    target[idx] = 1.0
            total = total - F.binary_cross_entropy_with_logits(cand_logits, target, reduction="sum")
    return total


def _dense_gold_indicator(
    group: DenseRecordGroupOutput,
    records: Sequence[RecordTarget],
) -> torch.BoolTensor:
    """Map padded gold span alternatives to the shared pool on device."""
    n_gold = len(records)
    fields = len(group.field_specs)
    max_alternatives = max(
        (
            len(alternatives)
            for record in records
            for field_spec in group.field_specs
            for target in [record.field_for_query(field_spec.query_id)]
            if target is not None
            for alternatives in target.values
        ),
        default=1,
    )
    max_values = max(
        (
            len(target.values)
            for record in records
            for field_spec in group.field_specs
            for target in [record.field_for_query(field_spec.query_id)]
            if target is not None
        ),
        default=1,
    )
    gold_spans = torch.zeros(
        n_gold, fields, max_values, max_alternatives, 2,
        dtype=torch.long, device=group.pool_spans.device,
    )
    gold_mask = torch.zeros(
        n_gold, fields, max_values, max_alternatives,
        dtype=torch.bool, device=group.pool_spans.device,
    )
    # This is schema/annotation packing only; candidate matching below is one
    # broadcasted device comparison and never inspects candidate values in Python.
    for gold_index, record in enumerate(records):
        for field_index, field_spec in enumerate(group.field_specs):
            target = record.field_for_query(field_spec.query_id)
            if target is None:
                continue
            for value_index, alternatives in enumerate(target.values):
                if alternatives:
                    count = len(alternatives)
                    gold_spans[gold_index, field_index, value_index, :count] = (
                        torch.as_tensor(
                            alternatives, dtype=torch.long,
                            device=group.pool_spans.device,
                        )
                    )
                    gold_mask[gold_index, field_index, value_index, :count] = True
    matches = (
        group.pool_spans[None, None, None, None, :, :]
        == gold_spans[..., None, :]
    ).all(-1)
    matches &= gold_mask[..., None]
    return matches.any(2).any(2) & group.field_membership[None, :, :]


def build_dense_record_cost(
    group: DenseRecordGroupOutput,
    gold_indicator: torch.BoolTensor,
    unresolved: Optional[torch.BoolTensor] = None,
) -> torch.Tensor:
    """Vectorized ``[I,N_gold]`` matching cost for one dense group."""
    n_gold = gold_indicator.shape[0]
    if n_gold == 0:
        return group.object_logits.new_zeros((group.num_instances, 0))
    scalar = torch.as_tensor(
        [field.cardinality.is_scalar for field in group.field_specs],
        dtype=torch.bool,
        device=group.object_logits.device,
    )
    return build_dense_record_matching_cost(
        group.object_logits,
        group.assign_logits,
        gold_indicator,
        scalar,
        group.instance_mask,
        unresolved=unresolved,
    )


def _member_mean(nll: torch.Tensor, membership: torch.Tensor) -> torch.Tensor:
    """Average per-candidate BCE over each field's real candidates only.

    ``nll`` ends in ``[..., F, C]``; ``membership`` is ``[..., F, C]`` and is
    broadcast from the left by the caller. Averaging over the padded pool
    width instead would scale the list term by ``n_real / n_padded``.
    """
    width = nll.shape[-1]
    if membership.shape[-1] > width:
        membership = membership[..., :width]
    elif membership.shape[-1] < width:
        pad = membership.new_zeros(*membership.shape[:-1], width - membership.shape[-1])
        membership = torch.cat([membership, pad], dim=-1)
    keep = membership.to(nll.dtype)
    return (nll * keep).sum(-1) / keep.sum(-1).clamp_min(1)


def compute_dense_group_loss(
    group: DenseRecordGroupOutput,
    records: Sequence[RecordTarget],
    gold_indicator: Optional[torch.BoolTensor] = None,
) -> Dict[str, torch.Tensor]:
    """Loss for the dense shared-pool representation."""
    device = group.object_logits.device
    zero = group.object_logits.new_zeros(())
    count = len(records)
    ni = group.num_instances
    # Record matching already has an explicit CPU boundary for Hungarian.
    # Capacity must use real hypotheses, not the padded tensor width.
    available_instances = int(group.instance_mask.detach().sum().cpu())
    if count == 0:
        target = torch.zeros_like(group.object_logits)
        losses = F.binary_cross_entropy_with_logits(
            group.object_logits, target, reduction="none"
        )
        object_loss = (
            losses * group.instance_mask.to(losses.dtype)
        ).sum() / group.instance_mask.sum().clamp_min(1)
        return {
            "object_loss": object_loss,
            "field_loss": zero,
            "object_count": available_instances,
            "field_count": 0,
        }
    if available_instances < count:
        raise TargetCapacityError(
            f"record group task={group.spec.task_index} has {count} gold instances "
            f"but only {available_instances} valid instance hypotheses "
            f"(padded width={ni}, mode={group.spec.mode}); "
            "increase boundary_head.record_instance_queries or candidate budget."
        )
    gold = (
        _dense_gold_indicator(group, records)
        if gold_indicator is None
        else gold_indicator.to(device=device, dtype=torch.bool)
    )
    n_cands_logits = group.assign_logits.shape[-1] - 1
    n_cands_gold = gold.shape[-1]
    if n_cands_gold > n_cands_logits:
        gold = gold[..., :n_cands_logits]
    elif n_cands_gold < n_cands_logits:
        pad = gold.new_zeros(*gold.shape[:-1], n_cands_logits - n_cands_gold)
        gold = torch.cat([gold, pad], dim=-1)
    scalar = torch.as_tensor(
        [field.cardinality.is_scalar for field in group.field_specs],
        dtype=torch.bool, device=device,
    )
    present = gold.any(-1)
    target = torch.cat(((~present).unsqueeze(-1), gold), -1)
    logp = F.log_softmax(group.assign_logits, -1)
    scalar_nll = -torch.logsumexp(
        logp[:, None].masked_fill(~target[None], MASK_LOGIT), -1
    )
    list_nll = _member_mean(
        F.binary_cross_entropy_with_logits(
            group.assign_logits[:, None, :, 1:].expand(-1, count, -1, -1),
            gold[None].expand(ni, -1, -1, -1).to(group.object_logits.dtype),
            reduction="none",
        ),
        group.field_membership.to(device),
    )
    # A field whose gold spans missed the pool is not an empty annotation. Zero its
    # term and keep it in the mean, the same divisor the per-query path uses.
    field_terms = torch.where(scalar[None, None], scalar_nll, list_nll)
    unresolved = _annotated_field_mask(records, group.field_specs, device) & ~present
    field_nll = field_terms.masked_fill(unresolved[None], 0).mean(-1)

    if group.spec.mode == "natural":
        anchor_field = group.field_query_ids == group.spec.anchor_query_id
        anchor_index = anchor_field.to(torch.long).argmax()
        anchor_gold = gold[:, anchor_index]
        anchor_present = anchor_gold.any(-1)
        matched_cols = torch.arange(count, device=device)[anchor_present]
        matched_rows = anchor_gold[anchor_present].to(torch.long).argmax(-1)
        object_loss = zero
    else:
        with torch.no_grad():
            cost = build_dense_record_cost(group, gold, unresolved=unresolved)
        rows, cols = linear_sum_assignment(cost)
        matched_rows = rows.to(device)
        matched_cols = cols.to(device)
        object_target = torch.zeros_like(group.object_logits)
        ni = group.object_logits.shape[0]
        valid_rows = matched_rows[matched_rows < ni]
        if valid_rows.numel() > 0:
            object_target.scatter_(0, valid_rows, 1.0)
        object_terms = F.binary_cross_entropy_with_logits(
            group.object_logits, object_target, reduction="none"
        )
        object_loss = (
            object_terms * group.instance_mask.to(object_terms.dtype)
        ).sum() / group.instance_mask.sum().clamp_min(1)
    valid_matches = (
        (matched_rows >= 0)
        & (matched_rows < field_nll.shape[0])
        & (matched_cols >= 0)
        & (matched_cols < field_nll.shape[1])
    )
    if valid_matches.any():
        safe_rows = matched_rows.clamp(min=0, max=field_nll.shape[0] - 1)
        valid_matches &= group.instance_mask[safe_rows]
    valid_rows = matched_rows[valid_matches]
    valid_cols = matched_cols[valid_matches]
    field_loss = (
        field_nll[valid_rows, valid_cols].mean()
        if valid_rows.numel()
        else zero
    )
    return {
        "object_loss": object_loss,
        "field_loss": field_loss,
        "object_count": available_instances,
        "field_count": matched_cols.numel() * len(group.field_specs),
    }


def compute_dense_batch_loss(
    output: DenseRecordBatchOutput,
    gold_indicator: torch.BoolTensor,
    record_mask: torch.BoolTensor,
    annotated: Optional[torch.Tensor] = None,
    has_gold: Optional[torch.BoolTensor] = None,
    *,
    split_positive_negative: bool = False,
) -> Dict[str, torch.Tensor]:
    """Vectorized record loss; only Hungarian assignment remains per group.

    ``annotated`` and ``has_gold`` are the same ``[batch, group, record, field]``
    mask: true where the annotation has values. A true cell whose gold span
    missed the pool contributes nothing and stays in the field mean. An omitted
    mask keeps every cell. ``split_positive_negative`` averages list-field
    positives and negatives over their own counts before adding them.
    """
    device = output.object_logits.device
    record_mask = record_mask.to(device)
    gold_indicator = gold_indicator.to(device)
    n_cands_logits = output.assign_logits.shape[-1] - 1
    n_cands_gold = gold_indicator.shape[-1]
    if n_cands_gold > n_cands_logits:
        gold_indicator = gold_indicator[..., :n_cands_logits]
    elif n_cands_gold < n_cands_logits:
        pad = gold_indicator.new_zeros(
            *gold_indicator.shape[:-1], n_cands_logits - n_cands_gold
        )
        gold_indicator = torch.cat([gold_indicator, pad], dim=-1)
    present = gold_indicator.any(-1)
    target = torch.cat(((~present).unsqueeze(-1), gold_indicator), -1)
    logp = F.log_softmax(output.assign_logits, -1)
    scalar_nll = -torch.logsumexp(
        logp.unsqueeze(3).masked_fill(
            ~target.unsqueeze(2), MASK_LOGIT
        ),
        -1,
    )
    candidates = output.assign_logits[..., 1:]
    cand_exp = candidates.unsqueeze(3).expand(
        *candidates.shape[:3],
        gold_indicator.shape[2],
        candidates.shape[3],
        candidates.shape[4],
    )
    gold_exp = gold_indicator.unsqueeze(2).expand(
        *gold_indicator.shape[:2],
        output.object_logits.shape[2],
        gold_indicator.shape[2],
        gold_indicator.shape[3],
        gold_indicator.shape[4],
    )
    list_bce = F.binary_cross_entropy_with_logits(
        cand_exp, gold_exp.to(candidates.dtype), reduction="none"
    )
    if split_positive_negative:
        membership = output.field_membership.to(device)
        if membership.shape[-1] > n_cands_logits:
            membership = membership[..., :n_cands_logits]
        elif membership.shape[-1] < n_cands_logits:
            mpad = membership.new_zeros(*membership.shape[:-1], n_cands_logits - membership.shape[-1])
            membership = torch.cat([membership, mpad], dim=-1)
        mem_exp = membership[:, :, None, None, :, :].expand_as(gold_exp)
        pos_m = gold_exp & mem_exp
        neg_m = (~gold_exp) & mem_exp
        pos_cnt = pos_m.sum(-1)
        neg_cnt = neg_m.sum(-1)
        pos_mean = (list_bce * pos_m.to(list_bce.dtype)).sum(-1) / pos_cnt.clamp_min(1)
        neg_mean = (list_bce * neg_m.to(list_bce.dtype)).sum(-1) / neg_cnt.clamp_min(1)
        list_nll = torch.where(pos_cnt > 0, pos_mean + neg_mean, neg_mean)
    else:
        list_nll = _member_mean(
            list_bce, output.field_membership.to(device)[:, :, None, None]
        )
    field_terms = torch.where(
        output.scalar_fields[:, :, None, None, :],
        scalar_nll,
        list_nll,
    )
    unresolved = None
    annotated_mask = annotated if annotated is not None else has_gold
    if annotated_mask is not None:
        unresolved = annotated_mask.to(device=device, dtype=torch.bool) & ~present
        field_terms = field_terms.masked_fill(unresolved.unsqueeze(2), 0)
    field_nll = (
        field_terms * output.field_mask[:, :, None, None, :].to(field_terms.dtype)
    ).sum(-1) / output.field_mask.sum(-1)[:, :, None, None].clamp_min(1)

    with torch.no_grad():
        cost = build_dense_record_matching_cost(
            output.object_logits,
            output.assign_logits,
            gold_indicator,
            output.scalar_fields,
            output.instance_mask,
            unresolved=unresolved,
        )
        # One explicit host transfer covers capacity checks and the unavoidable
        # Hungarian matching boundary for every latent/anchorless group.
        cost_cpu = cost.detach().cpu()
        metadata = torch.stack(
            (
                output.instance_mask.sum(-1),
                record_mask.sum(-1),
                output.modes,
                output.group_mask.to(torch.long),
            ),
            -1,
        ).cpu()
        natural_gold = gold_indicator.gather(
            3,
            output.anchor_fields.clamp(min=0, max=gold_indicator.shape[3] - 1)[..., None, None, None].expand(
                *gold_indicator.shape[:3], 1, gold_indicator.shape[-1]
            ),
        ).squeeze(3).cpu()
        matched_batch: list[int] = []
        matched_group: list[int] = []
        matched_rows: list[int] = []
        matched_cols: list[int] = []
        bsz, groups = output.group_mask.shape
        for batch_index in range(bsz):
            for group_index in range(groups):
                available, count, mode, valid = metadata[
                    batch_index, group_index
                ].tolist()
                if not valid:
                    continue
                if available < count:
                    raise TargetCapacityError(
                        f"record group batch={batch_index} group={group_index} "
                        f"has {count} gold instances but only {available} valid "
                        "instance hypotheses"
                    )
                if count == 0:
                    continue
                if mode == 0:
                    anchors = natural_gold[
                        batch_index, group_index, :count
                    ]
                    columns = torch.nonzero(
                        anchors.any(-1), as_tuple=False
                    ).flatten()
                    rows = anchors[columns].to(torch.long).argmax(-1)
                else:
                    rows, columns = linear_sum_assignment(
                        cost_cpu[batch_index, group_index, :, :count]
                    )
                matched_batch.extend([batch_index] * len(rows))
                matched_group.extend([group_index] * len(rows))
                matched_rows.extend(rows.tolist())
                matched_cols.extend(columns.tolist())
    index = tuple(
        torch.as_tensor(values, dtype=torch.long, device=device)
        for values in (
            matched_batch,
            matched_group,
            matched_rows,
            matched_cols,
        )
    )
    index = filter_match_indices(
        index,
        field_nll.shape,
        instance_mask=output.instance_mask,
    )
    object_target = torch.zeros_like(output.object_logits)
    non_natural = (
        output.modes[index[0], index[1]] != 0
        if index[0].numel()
        else torch.zeros(0, dtype=torch.bool, device=device)
    )
    row_idx = index[2][non_natural]
    if row_idx.numel():
        object_target[
            index[0][non_natural],
            index[1][non_natural],
            row_idx,
        ] = 1.0
    object_keep = (
        output.instance_mask
        & output.group_mask[..., None]
        & (output.modes != 0)[..., None]
    )
    object_terms = F.binary_cross_entropy_with_logits(
        output.object_logits, object_target, reduction="none"
    )
    object_loss = (
        object_terms * object_keep.to(object_terms.dtype)
    ).sum() / object_keep.sum().clamp_min(1)
    field_loss = (
        field_nll[index].mean()
        if index[0].numel()
        else output.object_logits.new_zeros(())
    )
    return {"object_loss": object_loss, "field_loss": field_loss}


# --- the natural-mode anchor supervision gate -------------------------------------------
#
# WHY THIS IS COUNTED. `compute_group_loss` in natural mode resolves each gold record's
# anchor against the model's OWN candidate spans. A record whose anchor was not proposed
# is skipped ENTIRELY -- and silently, until this counter existed. For events the anchor is
# the trigger, so every missed trigger discards that instance's whole argument supervision,
# which is a self-reinforcing loop: propose few triggers -> train on few events -> keep
# proposing few triggers.
#
# It is the FOURTH candidate for the recall floor. EVENT_ARGUMENT_DIAGNOSIS 4f cleared three
# (no capacity caps, per-role cardinality at 7.5%, the mention-path skip_sample) and
# concluded "undertraining, nothing structural capping it". This is not a capacity cap; it
# is a supervision gate, and 4f's search did not cover it.
#
# NO GPU SYNC HERE, deliberately: `cols` and `seed_to_inst` are plain Python lists/dicts, so
# nothing is copied off the device. That is the mistake `_note_negative_queries` made -- it
# called int() on a tensor every step -- and it is not repeated.
#
# Reported as SHARES, because the absolute count is meaningless without its denominator:
# "12,000 skipped" says nothing until you know whether 13,000 or 1,300,000 were seen.
_ANCHOR_GATE = {"trained": 0, "anchor_not_proposed": 0, "anchor_not_seeded": 0,
                "no_gold_anchor": 0}
# BY TASK TYPE, because the aggregate cannot answer the only question that matters.
# `json_structures` and `events` both compile record groups, and a 100% pass driven by
# structures would say NOTHING about triggers while looking like an answer. Keyed
# "<task_type>/<outcome>".
_ANCHOR_GATE_BY_TASK: Dict[str, int] = {}
_ANCHOR_GATE_CALLS = 0
_ANCHOR_FIELD_DROPS = 0
_ARG_MAX_TOKENS_DROPS = 0


def _note_arg_max_tokens_drop(task_type: str = "?") -> None:
    """Count gold argument values dropped because all alternatives exceed `max_field_tokens`."""
    global _ARG_MAX_TOKENS_DROPS
    _ARG_MAX_TOKENS_DROPS += 1
    key = f"{task_type}/arg_exceeds_max_tokens"
    _ANCHOR_GATE_BY_TASK[key] = _ANCHOR_GATE_BY_TASK.get(key, 0) + 1
    n = _ARG_MAX_TOKENS_DROPS
    if n in (1, 1000, 10000) or (n > 10000 and n % 250000 == 0):
        logger.info("record_field_max_tokens: %d gold argument values exceeded max_field_tokens (cumulative)", n)


def _note_anchor_field_drop() -> None:
    """In-run proof for `record_drop_anchor_field_loss`: anchor rows left out of the field loss, cumulative.
    Called where the row is skipped, so a run that logs this line really trained without it."""
    global _ANCHOR_FIELD_DROPS
    _ANCHOR_FIELD_DROPS += 1
    n = _ANCHOR_FIELD_DROPS
    if n in (1, 1000, 10000) or (n > 10000 and n % 250000 == 0):
        logger.info("record_drop_anchor_field_loss: %d anchor rows dropped from the field loss (cumulative)", n)


def _note_anchor_gate(outcome: str, task_type: str = "?") -> None:
    """Tally one gold record's fate at the anchor gate, and report with backoff."""
    global _ANCHOR_GATE_CALLS
    _ANCHOR_GATE[outcome] += 1
    _ANCHOR_GATE_BY_TASK[f"{task_type}/{outcome}"] = (
        _ANCHOR_GATE_BY_TASK.get(f"{task_type}/{outcome}", 0) + 1
    )
    _ANCHOR_GATE_CALLS += 1
    n = _ANCHOR_GATE_CALLS
    if n in (1000, 10000, 50000) or (n > 50000 and n % 250000 == 0):
        total = max(n, 1)
        logger.info(
            "anchor gate over %d gold records: trained %.1f%%, anchor NOT PROPOSED %.1f%%, "
            "proposed but not seeded %.1f%%, no gold anchor %.1f%% -- a record that does "
            "not train contributes NO argument supervision at all",
            n,
            100.0 * _ANCHOR_GATE["trained"] / total,
            100.0 * _ANCHOR_GATE["anchor_not_proposed"] / total,
            100.0 * _ANCHOR_GATE["anchor_not_seeded"] / total,
            100.0 * _ANCHOR_GATE["no_gold_anchor"] / total,
        )


def anchor_gate_stats() -> Dict[str, float]:
    """Snapshot of the gate, as counts plus shares. For probes and tests."""
    total = max(_ANCHOR_GATE_CALLS, 1)
    out = {f"{k}_n": v for k, v in _ANCHOR_GATE.items()}
    out.update({f"{k}_share": v / total for k, v in _ANCHOR_GATE.items()})
    out["seen"] = _ANCHOR_GATE_CALLS
    out["arg_exceeds_max_tokens_n"] = _ARG_MAX_TOKENS_DROPS
    out["by_task"] = dict(_ANCHOR_GATE_BY_TASK)
    for k, v in _ANCHOR_GATE_BY_TASK.items():
        if k.endswith("/arg_exceeds_max_tokens"):
            out[k] = v
    return out


def reset_anchor_gate() -> None:
    """Zero the gate. Probes call this so one run's numbers are its own."""
    global _ANCHOR_GATE_CALLS, _ARG_MAX_TOKENS_DROPS
    for k in _ANCHOR_GATE:
        _ANCHOR_GATE[k] = 0
    _ANCHOR_GATE_BY_TASK.clear()
    _ANCHOR_GATE_CALLS = 0
    _ARG_MAX_TOKENS_DROPS = 0


_NEGATIVE_INSTANCES = 0
_NEGATIVE_CALLS = 0


def _note_negative_instances(trained: int) -> None:
    """Cumulative count of negative instances actually trained, with the usual log backoff."""
    global _NEGATIVE_INSTANCES, _NEGATIVE_CALLS
    _NEGATIVE_INSTANCES += trained
    _NEGATIVE_CALLS += 1
    n = _NEGATIVE_CALLS
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        logger.info("record negative instances: %d trained on role fields, cumulative over %d natural groups",
                    _NEGATIVE_INSTANCES, n)


def _negative_instances(group: RecordGroupOutput, records, anchor_qid: int, trained: set, k: int) -> List[int]:
    """The k highest-scoring instances that are NOT gold: not trained, seeded, no overlap with a gold trigger."""
    gold_spans = [(int(s[0]), int(s[1])) for r in records
                  if (a := r.field_for_query(anchor_qid)) is not None and a.values for s in a.values[0]]
    picked = []
    for i in torch.argsort(group.object_logits.detach(), descending=True).tolist():
        if len(picked) >= k:
            break
        span = group.instance_spans[i] if i < len(group.instance_spans) else None
        if i in trained or group.instance_seed[i] is None or span is None:
            continue
        if any(span[0] < ge and gs < span[1] for gs, ge in gold_spans):
            continue
        picked.append(i)
    return picked


def _negative_role_loss(group: RecordGroupOutput, inst: int, hard_k: int = 0) -> torch.Tensor:
    """ROLE fields only, empty target: "none of these candidates is your argument".

    The scalar trigger field is skipped on purpose. Trained only on gold, every instance points
    its trigger field at its own seed with certainty (P(ABSENT) = 0.0000 on real batches), so an
    ABSENT target there is a ~30-nat error that turns the field into an existence classifier --
    existence is a separate mechanism, built where the gate can see argument evidence.
    """
    rows = [group.assign_logits[f][inst] for f, fs in enumerate(group.field_specs) if not fs.cardinality.is_scalar]
    if not rows:
        return group.object_logits.new_zeros(())
    return sum(_list_field_bce(row, [], hard_k) for row in rows) / len(rows)


_COLUMN_TERMS = 0
_COLUMN_WINS = 0
_COLUMN_PAIRS = 0
_COLUMN_CALLS = 0


_COLUMN_SIB_WINS = 0
_COLUMN_SIB_PAIRS = 0


def _note_link_columns(terms: int, wins: int, pairs: int, sib_wins: int = 0, sib_pairs: int = 0) -> None:
    """In-run junction gate: share of (gold trigger, false trigger) pairs where gold wins the column, and the same
    against same-type sibling triggers (0 pairs unless record_link_column_siblings -- the treatment's own proof)."""
    global _COLUMN_TERMS, _COLUMN_WINS, _COLUMN_PAIRS, _COLUMN_CALLS, _COLUMN_SIB_WINS, _COLUMN_SIB_PAIRS
    _COLUMN_TERMS += terms
    _COLUMN_WINS += wins
    _COLUMN_PAIRS += pairs
    _COLUMN_SIB_WINS += sib_wins
    _COLUMN_SIB_PAIRS += sib_pairs
    _COLUMN_CALLS += 1
    n = _COLUMN_CALLS
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        logger.info("junction column loss: %d gold-argument columns trained; gold trigger beats false trigger "
                    "in %.3f of %d pairs and same-type sibling trigger in %.3f of %d sibling pairs "
                    "(junction AUC, cumulative over %d natural groups)",
                    _COLUMN_TERMS, _COLUMN_WINS / max(_COLUMN_PAIRS, 1), _COLUMN_PAIRS,
                    _COLUMN_SIB_WINS / max(_COLUMN_SIB_PAIRS, 1), _COLUMN_SIB_PAIRS, n)


_COREF_UNSEEDED = 0
_COREF_GOLD_MENTIONS = 0


def coref_link_unseeded_counts() -> Dict[str, int]:
    """Gold trigger mentions that got no coreference-link loss, and how often.

    A TriggerLink positive exists only when BOTH mentions are seeded instances;
    an unproposed coreferent trigger silently contributes no pair at all.
    """
    return {"unseeded": _COREF_UNSEEDED, "gold_mentions": _COREF_GOLD_MENTIONS}


def _coref_link_loss(group: RecordGroupOutput, records, anchor_qid: int, span_indices, k: int):
    """(summed BCE, n pairs, wins, ranked pairs) over trigger-mention pairs: same gold record = 1,
    different gold records = 0 (the hard negatives), a gold mention vs the k hardest false triggers = 0.
    ``wins/ranked`` is the in-run AUC: positive pairs scoring above negative pairs that share a mention."""
    global _COREF_UNSEEDED, _COREF_GOLD_MENTIONS
    af = group.field_query_ids.index(anchor_qid)
    seed = {s[1]: i for i, s in enumerate(group.instance_seed) if s is not None and s[0] == af}
    owner = {}
    for ri, rec in enumerate(records):
        a = rec.field_for_query(anchor_qid)
        for c in _resolve_value_cols(a.values[0], span_indices[af]) if a is not None and a.values else []:
            _COREF_GOLD_MENTIONS += 1
            if (c - 1) in seed:
                owner.setdefault(seed[c - 1], ri)
            else:
                _COREF_UNSEEDED += 1
    gold = sorted(owner)
    false = _negative_instances(group, records, anchor_qid, set(gold), k)
    logits = group.coref_logits
    pos, neg = [], []
    for x, i in enumerate(gold):
        for j in gold[x + 1:]:
            (pos if owner[i] == owner[j] else neg).append((i, j))
        neg.extend((i, f) for f in false)
    if not pos and not neg:
        return logits.new_zeros(()), 0, 0, 0
    idx = pos + neg
    target = logits.new_tensor([1.0] * len(pos) + [0.0] * len(neg))
    scores = torch.stack([logits[i, j] for i, j in idx])
    loss = F.binary_cross_entropy_with_logits(scores, target, reduction="sum")
    wins = ranked = 0
    if pos and neg:
        p, n = scores[:len(pos)].detach(), scores[len(pos):].detach()
        wins = int((p[:, None] > n[None, :]).sum())
        ranked = p.numel() * n.numel()
    return loss, len(idx), wins, ranked


_CPAIR = {"pairs": 0, "wins": 0, "ranked": 0, "calls": 0}


def _note_coref_pairs(n_pairs: int, wins: int, ranked: int) -> None:
    """In-run proof the coreference link trains, and its pair AUC on the training batch, with backoff."""
    _CPAIR["pairs"] += n_pairs
    _CPAIR["wins"] += wins
    _CPAIR["ranked"] += ranked
    _CPAIR["calls"] += 1
    n = _CPAIR["calls"]
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        logger.info("coref link: %d mention pairs trained; coreferent pairs outscore non-coreferent in %.3f of %d "
                    "(pair AUC, cumulative over %d natural groups)",
                    _CPAIR["pairs"], _CPAIR["wins"] / max(_CPAIR["ranked"], 1), _CPAIR["ranked"], n)


_COREF = {"records": 0, "owners": 0, "calls": 0}


def _note_coreferent_owners(owners: int) -> None:
    """In-run proof the treatment applied: records trained and mentions owning them, with backoff."""
    _COREF["records"] += 1
    _COREF["owners"] += owners
    _COREF["calls"] += 1
    n = _COREF["calls"]
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        logger.info("coreferent ownership: %d records trained through %d seeded mentions (%.2f per record)",
                    _COREF["records"], _COREF["owners"], _COREF["owners"] / max(_COREF["records"], 1))


def _column_loss(group: RecordGroupOutput, records, anchor_qid: int, span_indices, k: int, siblings: bool = False,
                 coreferent_ownership: bool = True):
    """(sum of column terms, n terms, wins, pairs, sibling wins, sibling pairs): which trigger owns each gold argument.

    The negatives are the k highest-scoring NON-GOLD triggers of the group, picked once and shared by every column, so
    a same-type sibling event's gold trigger is never contrasted (outside review Issue 4). ``siblings`` adds, per
    column, the gold triggers of the group's other records whose own gold for that field does not hold the column --
    a sibling that shares the filler (34% of CMNEE / 52% of DuEE sibling terms) is still never a negative.
    """
    af = group.field_query_ids.index(anchor_qid)
    seed_to_inst = {s[1]: i for i, s in enumerate(group.instance_seed) if s is not None and s[0] == af}
    owners = []
    gold_all = set()
    for rec in records:
        a = rec.field_for_query(anchor_qid)
        cols = _resolve_value_cols(a.values[0], span_indices[af]) if a is not None and a.values else []
        all_insts = sorted({seed_to_inst[c - 1] for c in cols if (c - 1) in seed_to_inst})
        gold_all.update(all_insts)
        insts = (
            all_insts
            if coreferent_ownership
            else [i for i in [seed_to_inst.get(cols[0] - 1)] if i is not None]
            if cols else []
        )
        if insts:
            gold = [set() if fs.cardinality.is_scalar else set(_field_target_cols(fs, rec, span_indices[f])[0])
                    for f, fs in enumerate(group.field_specs)]
            owners.append((rec, insts, all_insts, gold))
    false = _negative_instances(group, records, anchor_qid, gold_all, k)
    total, terms, wins, pairs, sib_wins, sib_pairs = group.object_logits.new_zeros(()), 0, 0, 0, 0, 0
    for rec, insts, all_insts, gold in owners:
        for f, fspec in enumerate(group.field_specs):
            if fspec.cardinality.is_scalar:
                continue
            for c in sorted(gold[f]):
                sib = [i for r2, insts2, _, gold2 in owners if r2 is not rec for i in insts2
                       if c not in gold2[f] and i not in all_insts] if siblings else []
                if not false and not sib:
                    continue
                column = group.assign_logits[f][:, c]
                pos, neg = column[insts], column[false + sib]
                total = total - (torch.logsumexp(pos, 0) - torch.logsumexp(torch.cat([pos, neg]), 0))
                terms += 1
                best = pos.detach().max()
                wins += int((column[false].detach() < best).sum())
                pairs += len(false)
                sib_wins += int((column[sib].detach() < best).sum())
                sib_pairs += len(sib)
    return total, terms, wins, pairs, sib_wins, sib_pairs


def compute_group_loss(group: RecordGroupOutput, records: Sequence[RecordTarget],
                       negative_instances: int = 0, role_hard_negatives: int = 0,
                       column_negatives: int = 0, coreferent_ownership: bool = False,
                       coref_negatives: int = 0, column_siblings: bool = False,
                       drop_anchor_field: bool = False,
                       empty_role_weight: float = 1.0) -> Dict[str, torch.Tensor]:
    """Compute object and field-assignment losses for one record group.

    ``negative_instances`` > 0 (natural mode) also trains that many of the highest-scoring
    FALSE instances on their ROLE fields (no candidate is theirs), returned as ``negative_loss``
    (mean over the group's negatives) and ``negative_count`` for a separate batch mean.
    ``column_siblings`` adds same-type sibling gold triggers to the column negatives (see _column_loss).
    ``drop_anchor_field`` leaves the anchor's own row out of each record's field loss (see _instance_field_loss).
    """
    device = group.object_logits.device
    zero = torch.zeros((), device=device)
    span_indices = [_span_index(spans) for spans in group.field_spans]
    ni = group.num_instances
    if group.spec.mode == "natural":
        anchor_qid = group.spec.anchor_query_id
        anchor_f_idx = group.field_query_ids.index(anchor_qid)
        seed_to_inst = {
            seed[1]: i for i, seed in enumerate(group.instance_seed)
            if seed is not None and seed[0] == anchor_f_idx
        }
        field_loss, n, trained = zero, 0, set()
        for record in records:
            aft = record.field_for_query(anchor_qid)
            if aft is None or not aft.values:
                _note_anchor_gate("no_gold_anchor", group.spec.task_type)
                continue
            # THE SUPERVISION GATE. The gold anchor is resolved against the MODEL'S OWN
            # candidate spans, so a record whose anchor the model did not propose trains
            # NOTHING -- not the anchor, not any of its fields. For events the anchor is
            # the TRIGGER (processing/records.py:70), so a missed trigger silently discards
            # that instance's entire argument supervision. See _note_anchor_gate.
            cols = _resolve_value_cols(aft.values[0], span_indices[anchor_f_idx])
            if not cols:
                _note_anchor_gate("anchor_not_proposed", group.spec.task_type)
                continue
            # One owner (historical: the first seeded mention) or, with coreferent_ownership, EVERY
            # seeded mention, averaged so the record's weight does not grow with its mention count.
            owners = (sorted({seed_to_inst[c - 1] for c in cols if (c - 1) in seed_to_inst}) if coreferent_ownership
                      else [i for i in [seed_to_inst.get(cols[0] - 1)] if i is not None])
            if not owners:
                _note_anchor_gate("anchor_not_seeded", group.spec.task_type)
                continue
            _note_anchor_gate("trained", group.spec.task_type)
            max_toks = getattr(group, "max_field_tokens", 0) or 0
            if max_toks > 0:
                for f_idx, fspec in enumerate(group.field_specs):
                    if f_idx == anchor_f_idx:
                        continue
                    target = record.field_for_query(fspec.query_id)
                    if target is None:
                        continue
                    for alternatives in target.values:
                        if alternatives and not _resolve_value_cols(alternatives, span_indices[f_idx]):
                            if any((int(s[1]) - int(s[0])) > max_toks for s in alternatives):
                                _note_arg_max_tokens_drop(group.spec.task_type)
            eff_empty_role_weight = empty_role_weight if group.spec.task_type == "events" else 1.0
            field_loss = field_loss + sum(_instance_field_loss(group, i, record, span_indices, role_hard_negatives,
                                                               drop_anchor_field, eff_empty_role_weight)
                                          for i in owners) / len(owners)
            n += 1
            trained.update(owners)
            if coreferent_ownership:
                _note_coreferent_owners(len(owners))
        out = {
            "object_loss": zero,
            "field_loss": field_loss / max(n, 1),
            "object_count": 0,
            "field_count": n * len(group.field_specs),
        }
        if negative_instances > 0:
            # Returned SEPARATELY and averaged on their own in the batch, so negatives never enter
            # the gold denominator -- folding an absent type's near-zero loss into it diluted the
            # gold field loss (traced: 0.0173 -> 0.0099, record gradient halved).
            negatives = _negative_instances(group, records, anchor_qid, trained, negative_instances)
            if negatives:
                out["negative_loss"] = sum(_negative_role_loss(group, i, role_hard_negatives)
                                           for i in negatives) / len(negatives)
                out["negative_count"] = len(negatives)
            _note_negative_instances(len(negatives))
        if column_negatives > 0:
            # The JUNCTION's training signal, returned separately with its own count (never in the
            # gold field denominator). R is identical down a column, so only the link can lower it.
            col, terms, wins, pairs, sib_wins, sib_pairs = _column_loss(
                group, records, anchor_qid, span_indices,
                column_negatives, column_siblings, coreferent_ownership,
            )
            if terms:
                out["column_loss"] = col / terms
                out["column_count"] = terms
            _note_link_columns(terms, wins, pairs, sib_wins, sib_pairs)
        if coref_negatives > 0 and group.coref_logits is not None:
            loss, n_pairs, wins, pairs = _coref_link_loss(group, records, anchor_qid, span_indices, coref_negatives)
            if n_pairs:
                out["coref_loss"] = loss / n_pairs
                out["coref_count"] = n_pairs
            _note_coref_pairs(n_pairs, wins, pairs)
        return out

    count = len(records)
    if count == 0:
        obj_target = torch.zeros(ni, device=device)
        object_loss = F.binary_cross_entropy_with_logits(group.object_logits, obj_target) if ni else zero
        return {
            "object_loss": object_loss,
            "field_loss": zero,
            "object_count": ni,
            "field_count": 0,
        }
    if ni < count:
        raise TargetCapacityError(
            f"record group task={group.spec.task_index} has {count} gold instances "
            f"but only {ni} instance hypotheses (mode={group.spec.mode}); "
            "increase boundary_head.record_instance_queries or candidate budget."
        )
    # The assignment cost only feeds the (non-differentiable) Hungarian solver,
    # so build it without autograd; matched object/field losses are rebuilt with
    # gradients below. This avoids constructing and discarding an Ni x count graph.
    with torch.no_grad():
        obj_logp = F.logsigmoid(group.object_logits)
        cost = torch.zeros(ni, count, device=device)
        for i in range(ni):
            for j, record in enumerate(records):
                cost[i, j] = -(obj_logp[i] + _instance_field_logprob(group, i, record, span_indices))
    row_ind, col_ind = linear_sum_assignment(cost)
    matched_rows = {
        int(row) for row in row_ind.tolist() if 0 <= int(row) < ni
    }
    obj_target = torch.zeros(ni, device=device)
    for row in matched_rows:
        obj_target[row] = 1.0
    object_loss = F.binary_cross_entropy_with_logits(group.object_logits, obj_target)
    field_loss = zero
    valid_pairs = [
        (int(row), int(col))
        for row, col in zip(row_ind.tolist(), col_ind.tolist())
        if 0 <= int(row) < ni and 0 <= int(col) < len(records)
    ]
    for row, col in valid_pairs:
        field_loss = field_loss + _instance_field_loss(
            group, row, records[col], span_indices, role_hard_negatives
        )
    return {
        "object_loss": object_loss,
        "field_loss": field_loss / max(len(valid_pairs), 1),
        "object_count": ni,
        "field_count": len(valid_pairs) * len(group.field_specs),
    }
