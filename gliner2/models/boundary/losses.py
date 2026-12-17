"""Masked boundary/pair/inside losses.

Start and end objectives are multi-label BCE (nested spans may share a
boundary — never a softmax over positions). All losses are masking-aware and
empty-query safe: denominators use ``clamp_min(1)`` so a query with no positive
span still contributes finite negative supervision without NaNs.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

from gliner2.models.boundary.constants import MASK_LOGIT


def _to_query_candidate(
    tensor: torch.Tensor, query_axis: int, candidate_axis: int
) -> torch.Tensor:
    """Canonicalize candidate scores to ``[B,Q,C]`` without copying."""
    return torch.movedim(tensor, (query_axis, candidate_axis), (1, 2))


def _from_query_candidate(
    tensor: torch.Tensor, query_axis: int, candidate_axis: int
) -> torch.Tensor:
    return torch.movedim(tensor, (1, 2), (query_axis, candidate_axis))


def _safe_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    keep: torch.BoolTensor,
    pos_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Elementwise BCE-with-logits with extreme masked logits neutralized.

    ``pos_weight`` is a ``[B, Q, 1]`` per-query scale on the POSITIVE term only,
    broadcast across positions/candidates. This is the faithful analogue of phase
    2's ``event_struct_pos_weight``: it changes the precision/recall balance
    *within* a task's queries, where ``query_weights`` scales the whole term and
    so only changes that task's share of the gradient.

    Masked positions carry a zero target, so their positive term is already zero
    and ``pos_weight`` cannot reintroduce them.
    """
    safe_logits = torch.where(keep, logits, torch.zeros_like(logits))
    safe_targets = torch.where(keep, targets, torch.zeros_like(targets))
    return F.binary_cross_entropy_with_logits(
        safe_logits, safe_targets, reduction="none", pos_weight=pos_weight
    )


def _reduce(
    elementwise: torch.Tensor,
    keep: torch.BoolTensor,
    query_mask: Optional[torch.BoolTensor],
    mode: str,
    query_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reduce a masked ``[B, Q, N]`` loss globally, per active query, or by sum.

    ``query_weights`` is an optional ``[B, Q]`` per-query scale, used to rebalance
    the loss across task types (entities vs relations vs events) — the boundary
    analogue of the phase-2 span model's per-task event loss. It does NOT apply to
    ``mode="sum"``, which is a plain masked total.

    For the averaging modes the denominator stays **unweighted** on purpose. A
    weighted mean would make the loss invariant to scaling every weight, so raising
    the event weight would do nothing; dividing by the plain active count means a
    weight of 2.0 really does double that task's share of the gradient. At all-ones
    this reduces exactly to the unweighted form.
    """
    keep_f = keep.to(elementwise.dtype)
    if mode == "sum":
        if query_mask is not None and keep_f.dim() >= 2:
            keep_f = keep_f * query_mask.unsqueeze(-1).to(keep_f.dtype)
        return (elementwise * keep_f).sum()
    if query_weights is not None:
        query_weights = query_weights.to(elementwise.dtype)
    if mode == "global":
        weighted = elementwise * keep_f
        if query_weights is not None:
            weighted = weighted * query_weights.unsqueeze(-1)
        return weighted.sum() / keep_f.sum().clamp_min(1)
    if mode != "per_query":
        raise ValueError(f"unknown reduction mode {mode!r}")
    numerator = (elementwise * keep_f).sum(-1)
    denominator = keep_f.sum(-1).clamp_min(1)
    per_query = numerator / denominator
    active = keep.any(-1)
    if query_mask is not None:
        active = active & query_mask
    active_f = active.to(per_query.dtype)
    scaled = per_query * active_f
    if query_weights is not None:
        scaled = scaled * query_weights
    return scaled.sum() / active_f.sum().clamp_min(1)


def _note_capture(
    capture: dict,
    elementwise: torch.Tensor,
    keep: torch.BoolTensor,
    query_mask: Optional[torch.BoolTensor],
    positive: Optional[torch.BoolTensor] = None,
) -> None:
    """Stash what :func:`reduce_by_task` needs to reproduce this term exactly.

    ``query_mask`` is recorded per term rather than taken from the caller: the
    pair term reduces under a *sampled* query mask (``negative_query_ratio``),
    so reusing the head's full mask would not reconcile under ``per_query``.

    A per-query term (listwise ranking, abstention, count) passes ``[B,Q,1]``
    tensors: with one element per query the ``global`` and ``per_query`` branches
    of :func:`reduce_by_task` coincide, and both reproduce that term's own
    ``(loss * keep).sum() / keep.sum()``.

    ``positive`` is ``None`` where a positive/negative split is not defined --
    a listwise ranking loss and a Poisson count NLL have no per-element positive
    term to scale, so no ``pos_weight`` dose applies to them.
    """
    capture["elementwise"] = elementwise
    capture["keep"] = keep
    capture["query_mask"] = query_mask
    capture["positive"] = positive


def reduce_by_task(
    elementwise: torch.Tensor,
    keep: torch.BoolTensor,
    query_mask: Optional[torch.BoolTensor],
    mode: str,
    task_ids: torch.Tensor,
    num_tasks: int,
    *,
    numerator_mask: Optional[torch.BoolTensor] = None,
) -> torch.Tensor:
    """Split a reduced loss into per-task CONTRIBUTIONS, one pass, no recompute.

    Returns ``[num_tasks]``. The contributions **sum to the unweighted**
    :func:`_reduce` of the same inputs, which is the phase-2 invariant
    (``structure_loss + event_structure_loss == old structure_loss``) carried
    over to a loss that decomposes by mechanism rather than by task.

    Contribution, not per-task mean: it answers "how much of this gradient is
    events" -- the balance question you tune against -- and it is additive, so
    the buckets reconcile against the scalar the optimizer actually sees. Divide
    by the per-task query count (reported alongside) for a per-task mean.

    ``task_ids`` is ``[B, Q]`` with an integer per query; padded or unknown
    queries should carry an id outside ``range(num_tasks)`` and are dropped.

    ``numerator_mask`` zeroes part of the numerator while leaving every
    denominator untouched, so a restricted pass is a *share of the same whole*.
    Passing the positive-target mask gives the positive mass, and total minus
    positive is the negative mass -- which is what makes a ``pos_weight`` dose
    computable rather than guessed: scaling positives by ``k`` multiplies a
    task's contribution by ``(k*pos + neg) / (pos + neg)``.
    """
    dtype = elementwise.dtype
    keep_f = keep.to(dtype)
    if numerator_mask is not None:
        elementwise = elementwise * numerator_mask.to(dtype)
    if mode == "global":
        per_query = (elementwise * keep_f).sum(-1)
        denominator = keep_f.sum().clamp_min(1)
        active = keep.any(-1)
    elif mode == "per_query":
        per_query = (elementwise * keep_f).sum(-1) / keep_f.sum(-1).clamp_min(1)
        active = keep.any(-1)
        if query_mask is not None:
            active = active & query_mask
        denominator = active.to(dtype).sum().clamp_min(1)
    elif mode == "sum":
        # Same mask as ``_reduce``: a masked query contributes nothing, and the
        # contributions add to the raw total because ``sum`` does not divide.
        if query_mask is not None and keep_f.dim() >= 2:
            keep_f = keep_f * query_mask.unsqueeze(-1).to(dtype)
        per_query = (elementwise * keep_f).sum(-1)
        denominator = per_query.new_ones(())
        active = keep.any(-1)
        if query_mask is not None:
            active = active & query_mask
    else:
        raise ValueError(f"unknown reduction mode {mode!r}")

    contributions = per_query.new_zeros(num_tasks)
    valid = active & (task_ids >= 0) & (task_ids < num_tasks)
    if valid.any():
        contributions.scatter_add_(
            0, task_ids[valid].reshape(-1).long(), (per_query * active.to(dtype))[valid].reshape(-1)
        )
    return contributions / denominator


def balanced_multilabel_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.BoolTensor,
    *,
    negative_weight: float = 1.0,
    query_mask: Optional[torch.BoolTensor] = None,
    reduction: str = "global",
    query_weights: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor] = None,
    capture: Optional[dict] = None,
) -> torch.Tensor:
    """Mean multi-label BCE over valid positions.

    Negative (non-boundary) positions are scaled by ``negative_weight``. The
    default of ``1.0`` applies **no** down-weighting; pass a value in ``(0, 1)``
    (wired from ``BoundaryHeadSettings.boundary_negative_weight``) to counter the
    negative-dominance of sparse boundary targets.
    """
    bce = _safe_bce(logits, targets, valid_mask, pos_weight)
    weight = torch.where(targets > 0.5, torch.ones_like(targets), torch.full_like(targets, negative_weight))
    if capture is not None:
        _note_capture(capture, bce * weight, valid_mask, query_mask, targets > 0.5)
    return _reduce(bce * weight, valid_mask, query_mask, reduction, query_weights)


def asymmetric_focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.BoolTensor,
    *,
    gamma_positive: float = 0.0,
    gamma_negative: float = 2.0,
    clip: float = 0.05,
    negative_weight: float = 1.0,
    query_mask: Optional[torch.BoolTensor] = None,
    reduction: str = "global",
    query_weights: Optional[torch.Tensor] = None,
    capture: Optional[dict] = None,
) -> torch.Tensor:
    """Asymmetric focal loss for imbalanced multi-label boundary targets."""
    keep = valid_mask
    safe_logits = torch.where(keep, logits, torch.zeros_like(logits))
    p = torch.sigmoid(safe_logits)
    if clip > 0:
        p_neg = (1 - p + clip).clamp(max=1.0)
    else:
        p_neg = 1 - p
    los_pos = targets * torch.log(p.clamp_min(1e-8)) * ((1 - p) ** gamma_positive)
    los_neg = (
        (1 - targets)
        * torch.log(p_neg.clamp_min(1e-8))
        * (p ** gamma_negative)
        * negative_weight
    )
    if capture is not None:
        _note_capture(
            capture, -(los_pos + los_neg), valid_mask, query_mask, targets > 0.5
        )
    return _reduce(-(los_pos + los_neg), valid_mask, query_mask, reduction, query_weights)


def build_candidate_labels(
    candidate_indices: torch.LongTensor,   # [B,Q,C,2] or pooled [B,C,2]
    candidate_mask: torch.BoolTensor,      # [B,Q,C] or pooled [B,C]
    gold_pairs: torch.LongTensor,          # [B, Q, G, 2]
    gold_mask: torch.BoolTensor,           # [B, Q, G]
    *,
    return_iou: bool = False,
    query_axis: int = 1,
    candidate_axis: int = 2,
):
    """Build labels in the caller's score-axis order.

    For a shared pool pass ``candidate_indices=[B,C,2]``,
    ``candidate_mask=[B,C]``, ``candidate_axis=1`` and ``query_axis=2``; the
    result is ``[B,C,Q]``.
    """
    pooled = candidate_indices.dim() == 3
    if pooled:
        cand = candidate_indices.unsqueeze(2).unsqueeze(3)  # [B,C,1,1,2]
        gold = gold_pairs.unsqueeze(1)                       # [B,1,Q,G,2]
        same = (cand == gold).all(dim=-1) & gold_mask.unsqueeze(1)
        labels = same.any(-1).to(torch.float) * candidate_mask.unsqueeze(-1)
        candidate_weight = candidate_mask.unsqueeze(-1).to(labels.dtype)
    else:
        canonical_indices = torch.movedim(
            candidate_indices, (query_axis, candidate_axis), (1, 2)
        )
        canonical_mask = _to_query_candidate(
            candidate_mask, query_axis, candidate_axis
        )
        cand = canonical_indices.unsqueeze(3)       # [B,Q,C,1,2]
        gold = gold_pairs.unsqueeze(2)              # [B,Q,1,G,2]
        same = (cand == gold).all(dim=-1) & gold_mask.unsqueeze(2)
        canonical_labels = same.any(dim=-1).to(torch.float)
        canonical_labels = canonical_labels * canonical_mask.to(canonical_labels.dtype)
        labels = _from_query_candidate(
            canonical_labels, query_axis, candidate_axis
        )
        candidate_weight = canonical_mask.to(canonical_labels.dtype)
    if not return_iou:
        return labels

    candidate_start, candidate_end = cand[..., 0], cand[..., 1]
    gold_start, gold_end = gold[..., 0], gold[..., 1]
    intersection = (
        torch.minimum(candidate_end, gold_end)
        - torch.maximum(candidate_start, gold_start)
    ).clamp_min(0)
    union = (
        candidate_end - candidate_start
        + gold_end - gold_start
        - intersection
    )
    iou = intersection.to(torch.float) / union.clamp_min(1).to(torch.float)
    iou = iou * (
        gold_mask.unsqueeze(1) if pooled else gold_mask.unsqueeze(2)
    ).to(iou.dtype)
    canonical_soft = iou.amax(-1) * candidate_weight
    soft_targets = (
        canonical_soft
        if pooled
        else _from_query_candidate(
            canonical_soft, query_axis, candidate_axis
        )
    )
    return labels, soft_targets


def apply_guide_veto(
    selected: torch.BoolTensor,       # [B, Q, C] the mined hard-negative mask
    guide_logits: torch.Tensor,       # [B, Q, C] scores from a FROZEN guide model
    labels: torch.Tensor,             # [B, Q, C]
    valid_mask: torch.BoolTensor,     # [B, Q, C]
    *,
    reference: Optional[torch.Tensor] = None,   # [B, Q, C]
    margin: float = 0.0,
    floor: float = 0.0,
    query_axis: int = 1,
    candidate_axis: int = 2,
) -> torch.BoolTensor:
    """Drop mined negatives that a guide model judges to be positives here (GIST).

    Query-axis mining asks "which sibling type queries score this span highly?". Many of the
    answers are genuine confusions to train on, but some are simply CORRECT: `quantity` beats
    `death toll` on 64 of 250 gold casualty figures and is simultaneously the right answer for
    "1.2 million homes". Penalizing it unconditionally teaches the model that the type never
    applies, which is worse than the confusion. So a negative is removed from the loss --
    neither pushed down nor treated as positive -- when the guide ranks it above this
    candidate's own positive query.

    **The guide must be FROZEN and independent of the model being trained.** Self-guiding with
    the live model vetoes precisely the hard negatives it is meant to select, since a cell is
    mined *because* the live model scores it highly. A frozen pretrained checkpoint is the
    right source: measured on 40 gold records that name both a casualty type and a competing
    count type, `fastino/gliner2-base-v1` gets both directions right 82.5% of the time against
    a 25% chance baseline (EKF_MHT_DESIGN sec 27.7).

    ``margin`` raises the bar for a veto: a negative survives unless the guide prefers it by
    more than ``margin``. 0.0 reproduces GIST's rule.

    ``floor`` is the guide's abstention threshold, and it matters more than it looks. A
    rival can "outrank" a positive while both sit at zero -- measured on real cache entries,
    `President Bush` scored 0.00 under its gold type and 0.00 under a randomly drawn Chinese
    industry type. That is not the guide endorsing the rival, it is the guide having no
    opinion, and vetoing on it deletes negatives for no reason. Require the guide to actually
    score the rival above ``floor`` before its vote counts.

    **Axis warning.** Query-axis MINING is done by handing
    :func:`select_hard_negative_candidates` its axes *swapped*, which turns its "top-k
    candidates per query" into "top-k queries per candidate". This function takes the axes
    **as they really are** -- it has to reduce over queries to find each candidate's own
    positive, so a swapped call here silently compares along the wrong dimension and vetoes
    nothing. The two calls therefore take different axis arguments on the same tensors, and
    that is deliberate.

    Candidates with no positive query are left alone -- there is no reference to compare a
    guide score against, so vetoing there would be arbitrary.

    ``reference`` supplies that comparison point per cell instead of deriving it from
    ``labels``, and is REQUIRED whenever candidate columns are not shared across queries.
    Deriving it takes the max over the query axis at a fixed column, which silently assumes
    column *c* denotes the same span for every query -- true for ``candidate_pool="shared"``
    and false for the default ``"per_query"``, where each query proposes its own list. Under
    a per-query pool the derived path finds no positive at the rival's column and vetoes
    nothing at all, so the wiring in :mod:`gliner2.models.boundary.guide` resolves the
    reference by span identity and passes it here. A non-positive ``reference`` means the
    guide never scored that span under its own gold type, and nothing is vetoed there.
    """
    sel = _to_query_candidate(selected, query_axis, candidate_axis)
    guide = _to_query_candidate(guide_logits, query_axis, candidate_axis)
    lab = _to_query_candidate(labels, query_axis, candidate_axis)
    valid = _to_query_candidate(valid_mask, query_axis, candidate_axis)

    positive = (lab > 0.5) & valid
    if reference is None:
        # `neg_inf` masks non-positives out of the max; do NOT call it `floor`, which is
        # the caller's abstention threshold -- shadowing it made `guide > floor` always
        # true and silently disabled the abstention check.
        neg_inf = torch.finfo(guide.dtype).min
        # Best guide score among this candidate's OWN positive queries, per (batch, candidate).
        pos_guide = guide.masked_fill(~positive, neg_inf).amax(dim=1, keepdim=True)
        has_reference = positive.any(dim=1, keepdim=True)
    else:
        pos_guide = _to_query_candidate(reference, query_axis, candidate_axis)
        has_reference = pos_guide > 0

    vetoed = (sel & has_reference & (guide > pos_guide + margin) & (guide > floor)
              & ~positive)
    return _from_query_candidate(sel & ~vetoed, query_axis, candidate_axis)


def select_hard_negative_candidates(
    pair_logits: torch.Tensor,        # [B, Q, C]
    labels: torch.Tensor,             # [B, Q, C]
    valid_mask: torch.BoolTensor,     # [B, Q, C]
    *,
    negatives_per_positive: int,
    minimum_negatives: int,
    keep_all_when_no_positive: bool = False,
    query_axis: int = 1,
    candidate_axis: int = 2,
) -> torch.BoolTensor:
    """Select the highest-scoring negatives per query (positives always kept)."""
    original_query_axis, original_candidate_axis = query_axis, candidate_axis
    pair_logits = _to_query_candidate(pair_logits, query_axis, candidate_axis)
    labels = _to_query_candidate(labels, query_axis, candidate_axis)
    valid_mask = _to_query_candidate(valid_mask, query_axis, candidate_axis)
    positive = (labels > 0.5) & valid_mask
    negative = (labels <= 0.5) & valid_mask
    n_positive = positive.sum(-1, keepdim=True)
    floor = torch.finfo(pair_logits.dtype).min
    negative_scores = pair_logits.masked_fill(~negative, floor)
    order = torch.argsort(negative_scores, dim=-1, descending=True, stable=True)
    rank = torch.argsort(order, dim=-1)
    n_keep = (negatives_per_positive * n_positive).clamp_min(minimum_negatives)
    if keep_all_when_no_positive:
        n_keep = torch.where(
            n_positive == 0,
            torch.full_like(n_keep, pair_logits.shape[-1]),
            n_keep,
        )
    selected = positive | (negative & (rank < n_keep))
    return _from_query_candidate(
        selected, original_query_axis, original_candidate_axis
    )


def candidate_pair_loss(
    logits: torch.Tensor,             # [B, Q, C]
    labels: torch.Tensor,             # [B, Q, C]
    valid_mask: torch.BoolTensor,     # [B, Q, C]
    hard_negative_mask: Optional[torch.BoolTensor] = None,
    *,
    query_mask: Optional[torch.BoolTensor] = None,
    reduction: str = "global",
    query_axis: int = 1,
    candidate_axis: int = 2,
    query_weights: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor] = None,
    capture: Optional[dict] = None,
    split_positive_negative: bool = False,
) -> torch.Tensor:
    """BCE over candidates; optionally restrict negatives to a hard subset.

    When ``split_positive_negative=True``, positive candidates and selected
    negative candidates are averaged over their own counts and summed so
    positive gradients are not diluted by large negative pools. Empty sides
    contribute nothing, and the split does not sync a mask to the host.
    """
    logits = _to_query_candidate(logits, query_axis, candidate_axis)
    labels = _to_query_candidate(labels, query_axis, candidate_axis)
    valid_mask = _to_query_candidate(valid_mask, query_axis, candidate_axis)
    if hard_negative_mask is not None:
        hard_negative_mask = _to_query_candidate(
            hard_negative_mask, query_axis, candidate_axis
        )
    if hard_negative_mask is not None:
        effective = valid_mask & ((labels > 0.5) | hard_negative_mask)
    else:
        effective = valid_mask
    bce = _safe_bce(logits, labels, effective, pos_weight)
    if capture is not None:
        _note_capture(capture, bce, effective, query_mask, labels > 0.5)
    if split_positive_negative:
        pos_mask = effective & (labels > 0.5)
        neg_mask = effective & (labels <= 0.5)
        return (
            _reduce(bce, pos_mask, query_mask, reduction, query_weights)
            + _reduce(bce, neg_mask, query_mask, reduction, query_weights)
        )
    return _reduce(bce, effective, query_mask, reduction, query_weights)


def inside_consistency_loss(
    inside_logits: torch.Tensor,      # [B, Q, L]
    inside_targets: torch.Tensor,     # [B, Q, L]
    text_mask: torch.BoolTensor,      # [B, L]
    query_mask: torch.BoolTensor,     # [B, Q]
    *,
    negative_weight: float = 1.0,
    reduction: str = "global",
    query_weights: Optional[torch.Tensor] = None,
    pos_weight: Optional[torch.Tensor] = None,
    capture: Optional[dict] = None,
) -> torch.Tensor:
    keep = text_mask.unsqueeze(1) & query_mask.unsqueeze(-1)
    return balanced_multilabel_bce(
        inside_logits,
        inside_targets,
        keep,
        negative_weight=negative_weight,
        query_mask=query_mask,
        reduction=reduction,
        query_weights=query_weights,
        pos_weight=pos_weight,
        capture=capture,
    )


def apply_typed_margin(
    logits: torch.Tensor,
    valid_mask: torch.BoolTensor,
    gold_mask: torch.BoolTensor,
    typed_margin_mask: Optional[torch.BoolTensor],
    k: float,
    *,
    scale_state: Optional[dict] = None,
    beta: float = 0.99,
    clamp: float = 2.0,
) -> tuple:
    """Make TYPE-INCOMPATIBLE candidates harder to beat, in units of the batch's own scale.

    Returns ``(logits, used)``. A candidate the role-type map disallows gets ``+k * sd``
    added to its logit before the denominator, so the gold filler must out-score it by that
    much more. Adding to the NEGATIVE rather than subtracting from the positive is
    deliberate: a query with no typed candidates is then left completely alone, which is the
    `require_typed=False` stance -- no evidence, no opinion.

    THE SCALE DOES NOT ENTER THE EFFECT -- read this before tuning k. Adding margin `d` to a
    disallowed set S changes the listwise loss's view of gold by

        p_gold' / p_gold  =  1 / (1 + (e^d - 1) * w_S)      w_S = probability mass on S

    `sd` does not appear. What bounds the intervention is w_S, and w_S depends on WHERE the
    disallowed candidates sit in the score order, not on how wide the logits are. Measured on
    held-out val at d=ln2 (tools/train/measure_logit_scale.py, and the ceiling script in
    OPTION_2_TYPED_ROLE_CONSTRAINTS.md): disallowed candidates placed RANDOMLY move gold
    0.0-0.7%, placed at the BOTTOM 0.000%, placed at the TOP 20.0% (cmnee) to 0.0% (casie).
    So scaling by sd makes k INTERPRETABLE and stable across corpora; it does not make the
    effect uniform, and it is not what decides whether the margin does anything.

    Scale still varies enough to be worth normalising. Measured per corpus on this
    checkpoint, live-logit sd: proposal 2.21 (scierc) to 3.08 (duee), a 1.39x spread; rerank
    2.99 (scierc) to 6.58 (cmnee), 2.20x. Language alone does not predict it -- two Chinese
    corpora differ 1.31x and two ENGLISH corpora 1.68x -- but base-encoder masked
    pseudo-perplexity rank-predicts the RERANK sd perfectly (Spearman rho = -1.000, n=4), so
    the scale is largely a (language, domain) FAMILIARITY signal. See
    tools/train/measure_corpus_familiarity.py.

    GOLD IS NEVER PENALISED. 4.0% of gold arguments carry a type the map disallows -- the
    map's own tail filters drop legitimate minorities like `Nationality` on
    `Experiment/Subject` -- so marginalising gold would train against the data.
    """
    used = logits.new_zeros(())
    if typed_margin_mask is None or k <= 0:
        return logits, used
    live = valid_mask & (logits > MASK_LOGIT + 1.0)
    if not bool(live.any()):
        return logits, used
    sample = logits[live].detach().float().std()
    if not torch.isfinite(sample) or float(sample) <= 0:
        return logits, used

    # THE SCALE IS AN EMA, BIAS-CORRECTED, AND A PLAIN EMA IS WORSE THAN NONE.
    # Re-measured 2026-09-21 on a de-contaminated 31-batch round-robin over
    # cmnee/duee/casie/scierc (an earlier table double-counted rerank into proposal; see the
    # instrument's own note). Coefficient of variation of the per-batch sd:
    #
    #     path       raw     plain EMA     bias-corrected
    #     proposal   0.205   0.525         0.039
    #     rerank     0.282   0.520         0.091
    #
    # The plain EMA is WORSE THAN RAW on BOTH paths -- it starts at zero and the climb
    # dominates. Bias correction is what makes the smoothing work at all: 5.3x and 3.1x
    # better than raw, and it reaches the median scale within five batches.
    #
    # THE CLAMP AT 2.0 BUYS NOTHING MEASURABLE, AND IS KEPT ONLY AS INSURANCE. Swept on the
    # de-contaminated stream: 1.5 clips 3% of proposal batches and 26% of rerank batches;
    # 2.0 clips 0% of both; and the resulting scale and CV are IDENTICAL either way (0.039 /
    # 0.091). So 1.5 was paying a 26% clipping rate on rerank for no change in the answer.
    # It guards the INPUT, which is where the risk is; clipping the output would guard
    # nothing, since the margin is already bounded by k * sd. No degenerate batch has
    # actually been observed -- do not claim this clamp has been shown to help.
    #
    # WHAT THE CLAMP CANNOT DO: this is ONE EMA for the whole model, so on a mixed stream
    # every corpus is dosed with the MIX's scale rather than its own -- measured scierc
    # 1.18x its own scale and duee 0.85x on proposal (1.39x spread), scierc 1.65x and cmnee
    # 0.76x on rerank (2.17x spread). Those spreads are IDENTICAL at every clamp value
    # including off. On this checkpoint the mixed-stream scale is 2.62 (proposal) and 4.88
    # (rerank), so k for a 2x multiplier is 0.265 and 0.142 -- but see the docstring: that
    # sets the UNITS of k, not the size of the effect.
    sd = sample
    if scale_state is not None:
        prev, t = float(scale_state.get("ema", 0.0)), int(scale_state.get("t", 0))
        if t > 0 and clamp > 1.0:
            ref = prev / (1.0 - beta ** t)
            sample = sample.clamp(ref / clamp, ref * clamp)
        t += 1
        ema = beta * prev + (1.0 - beta) * float(sample)
        scale_state["ema"], scale_state["t"] = ema, t
        corrected = ema / (1.0 - beta ** t)
        if corrected <= 0:
            return logits, used
        sd = sample.new_tensor(corrected)
    target = typed_margin_mask & valid_mask & ~gold_mask
    used = target.sum().to(logits.dtype)
    return logits + (k * sd).to(logits.dtype) * target.to(logits.dtype), used


def proposal_listwise_loss(
    proposal_logits: torch.Tensor,
    gold_mask: torch.BoolTensor,
    valid_mask: torch.BoolTensor,
    query_mask: torch.BoolTensor,
    *,
    query_axis: int = 1,
    candidate_axis: int = 2,
    query_weights: Optional[torch.Tensor] = None,
    absent_negatives: bool = False,
    task_ids: Optional[torch.Tensor] = None,
    num_tasks: int = 4,
    capture: Optional[dict] = None,
    typed_margin_mask: Optional[torch.BoolTensor] = None,
    typed_margin_k: float = 0.0,
    typed_margin_scale: Optional[dict] = None,
) -> torch.Tensor:
    """Rank injected gold candidates above other valid proposals."""
    proposal_logits = _to_query_candidate(
        proposal_logits, query_axis, candidate_axis
    )
    gold_mask = _to_query_candidate(gold_mask, query_axis, candidate_axis)
    valid_mask = _to_query_candidate(valid_mask, query_axis, candidate_axis)
    # THE MASK MUST BE TRANSPOSED WITH EVERYTHING ELSE. The shared-pool branch calls this
    # with (query_axis, candidate_axis) = (2, 1), so a [B, Q, C] mask left untransposed
    # would align against a [B, C, Q] tensor -- either a shape error or, when Q == C,
    # a silent mis-margin. Every other mask here is normalised; this one was not.
    typed_margin_mask = (
        None if typed_margin_mask is None
        else _to_query_candidate(typed_margin_mask, query_axis, candidate_axis)
    )
    floor = MASK_LOGIT
    logits = proposal_logits.masked_fill(~valid_mask, floor)
    logits, typed_used = apply_typed_margin(
        logits, valid_mask, gold_mask, typed_margin_mask, typed_margin_k,
        scale_state=typed_margin_scale,
    )
    all_lse = torch.logsumexp(logits, dim=-1)
    gold_lse = torch.logsumexp(logits.masked_fill(~gold_mask, floor), dim=-1)
    has_gold = gold_mask.any(-1) & query_mask

    # ABSENT-LABEL NEGATIVES IN THE DENOMINATOR.
    #
    # This is multiple-negatives ranking: -log( sum_gold e^s / sum_all e^s ). Until
    # 2026-09-19 `sum_all` ran over one query's OWN candidates only, so a query with no gold
    # scored `has_gold == False` and contributed EXACTLY ZERO -- and an injected label
    # negative IS a label mapped to an empty list (`training/negatives.py:152`). Label
    # negatives therefore reached neither listwise loss, 0.6 of combined weight
    # (`proposal_loss_weight` 0.3 + `rerank_listwise_weight` 0.3), and acted only through the
    # pointwise BCE, abstention and count terms.
    #
    # That predicts the signature the negatives arm measured: precision 0.3797 -> 0.4685,
    # recall 0.2437 -> 0.2157, F1 -0.0015. A mechanism that only pushes scores DOWN, and never
    # teaches which candidate should be ON TOP, moves precision and leaves F1 alone.
    #
    # The fix needs no new loss and no new plumbing: a real query with NO gold is an absent
    # label already, whether the injector put it there or the document simply lacks it. Its
    # candidates join the denominator of every query that DOES have gold, so the objective
    # becomes "rank the gold filler above every candidate of a label that is not present".
    # Off by default -- it changes a trained objective, so it is opt-in and A/B-able.
    absent_used = logits.new_zeros(())
    if absent_negatives:
        # PER TASK, NOT GLOBAL. Pooling every absent label into one denominator would make an
        # absent ENTITY label a negative for an EVENT role's gold: defensible as "gold beats
        # anything absent", but it mixes task semantics and lets a dimension with many absent
        # labels dominate the denominator for the others. Constrain the contrast to the task
        # the query belongs to.
        if task_ids is None:
            # FAIL CLOSED. Silently falling back to a global pool would change the objective
            # without saying so, and `query_task_ids` is only populated when the diagnostic
            # `report_task_losses` is on -- exactly the kind of coupling that hides.
            raise ValueError(
                "absent_negatives=True requires task_ids [B, Q]; refusing to pool globally"
            )
        absent = query_mask & ~gold_mask.any(-1)                      # [B, Q]
        b, q, c = logits.shape
        # TASK_TYPES is 4, so an explicit loop is clearer than a scatter-logsumexp and costs
        # nothing measurable. Padded/unknown queries carry an id outside range(num_tasks)
        # and so join no pool, matching `reduce_by_task`'s contract.
        pools = logits.new_full((b, num_tasks), floor)
        for t in range(num_tasks):
            sel = absent & (task_ids == t)
            if not bool(sel.any()):
                continue
            masked = logits.masked_fill(~sel.unsqueeze(-1), floor).reshape(b, q * c)
            pools[:, t] = torch.logsumexp(masked, dim=-1)
        # Each query draws the pool of its OWN task; an out-of-range id draws `floor`, which
        # logaddexp leaves a no-op.
        safe = task_ids.clamp(0, num_tasks - 1)
        per_query_pool = pools.gather(1, safe)                        # [B, Q]
        in_range = (task_ids >= 0) & (task_ids < num_tasks)
        per_query_pool = per_query_pool.masked_fill(~in_range, floor)
        # logaddexp, not a logsumexp over a concatenation: the denominator is the union of
        # this query's own candidates and its task's absent pool, both already log-sum-exps.
        all_lse = torch.logaddexp(all_lse, per_query_pool)
        absent_used = absent.sum().to(logits.dtype)

    loss = torch.where(
        has_gold, all_lse - gold_lse, torch.zeros_like(all_lse)
    )
    if capture is not None:
        # THE GATE. Zero absent queries means the treatment did not apply, and this
        # programme has shipped that failure three times. Recorded from AFTER the pooling,
        # so it reports what actually entered the denominator.
        capture["absent_negatives_used"] = absent_used.detach()
        # SEPARATE from the absent-negatives count. Summing them would report "the
        # constraint fired N times" when the two mechanisms fired different numbers of
        # times for different reasons -- the same conflation that reported 45 refusals
        # when 5 touched the output.
        capture["typed_margin_used"] = typed_used.detach()
    if capture is not None:
        _note_capture(capture, loss.unsqueeze(-1), has_gold.unsqueeze(-1), query_mask)
    if query_weights is not None:
        loss = loss * query_weights.to(loss.dtype)
    # Denominator stays unweighted, as in _reduce: a weighted mean would make the
    # loss invariant to scaling every weight, so the dose would do nothing.
    return loss.sum() / has_gold.to(loss.dtype).sum().clamp_min(1)


def reranker_listwise_loss(
    pair_logits: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.BoolTensor,
    query_mask: torch.BoolTensor,
    *,
    query_axis: int = 1,
    candidate_axis: int = 2,
    query_weights: Optional[torch.Tensor] = None,
    absent_negatives: bool = False,
    task_ids: Optional[torch.Tensor] = None,
    num_tasks: int = 4,
    capture: Optional[dict] = None,
    typed_margin_mask: Optional[torch.BoolTensor] = None,
    typed_margin_k: float = 0.0,
    typed_margin_scale: Optional[dict] = None,
) -> torch.Tensor:
    """Listwise gold-mass loss over reranked candidates, empty-query safe."""
    gold_mask = (labels > 0.5) & valid_mask
    return proposal_listwise_loss(
        pair_logits,
        gold_mask,
        valid_mask,
        query_mask,
        query_axis=query_axis,
        candidate_axis=candidate_axis,
        query_weights=query_weights,
        absent_negatives=absent_negatives,
        task_ids=task_ids,
        num_tasks=num_tasks,
        capture=capture,
        # FORWARD THEM. This wrapper accepted both and dropped them on the floor, so the
        # rerank path would have taken the flag and applied no margin -- a treatment arm
        # that reads as configured and trains as the control.
        typed_margin_mask=typed_margin_mask,
        typed_margin_k=typed_margin_k,
        typed_margin_scale=typed_margin_scale,
    )


def marginal_pair_consistency_loss(
    pair_logits: torch.Tensor,
    indices: torch.LongTensor,
    valid_mask: torch.BoolTensor,
    start_logits: torch.Tensor,
    end_logits: torch.Tensor,
    boundary_keep: torch.BoolTensor,
) -> torch.Tensor:
    """Match boundary marginals to candidate-level noisy-OR probabilities."""
    probabilities = torch.sigmoid(pair_logits) * valid_mask.to(pair_logits.dtype)
    # THE EPSILON MUST BE REPRESENTABLE IN THE TENSOR'S OWN DTYPE. A hard 1e-6 is far below
    # what bf16 can resolve next to 1.0 -- bf16 has 8 mantissa bits, so its eps is 0.0078125
    # and `1.0 - 1e-6` rounds to EXACTLY 1.0. The clamp then does nothing, `p` reaches 1.0,
    # and `log1p(-1.0)` is -inf.
    #
    # THE FORWARD SURVIVES THAT, which is why this hid: the -inf is summed by scatter_add and
    # then `1 - exp(-inf)` is 1, perfectly finite. The BACKWARD does not -- d/dp log1p(-p) is
    # -1/(1-p) = -inf, and a masked entry's zero grad_output makes it 0 * inf = NaN.
    #
    # Measured 2026-09-17 on an A100: `candidate_pool: shared` died at step 1 with a finite
    # loss and 225 parameters holding non-finite gradients, including the whole encoder. fp32
    # was clean for five steps, every SDPA backend including MATH reproduced it, and anomaly
    # mode named this line. An untrained submodule saturates the sigmoid to exactly 1.0, which
    # is why a freshly-initialised shared pool triggers it and a trained per_query path does
    # not -- but consistency_loss_weight defaults to 0.1, so ANY bf16 run is exposed.
    #
    # max() keeps fp32 behaviour bit-identical (1e-6 > fp32 eps of 1.19e-7) and only raises the
    # floor where the dtype genuinely cannot hold it: 0.9921875 in bf16, 0.999023 in fp16.
    eps = max(1e-6, torch.finfo(probabilities.dtype).eps)
    log_survival = torch.log1p(-probabilities.clamp(max=1.0 - eps))
    b, q, n = start_logits.shape

    def accumulate(index: torch.LongTensor):
        safe_index = index.clamp(0, n - 1)
        total = torch.zeros(
            b, q, n, dtype=log_survival.dtype, device=log_survival.device
        )
        total.scatter_add_(2, safe_index, log_survival)
        count = torch.zeros_like(total)
        count.scatter_add_(2, safe_index, valid_mask.to(total.dtype))
        return 1.0 - torch.exp(total), count > 0

    predicted_start, reached_start = accumulate(indices[..., 0])
    predicted_end, reached_end = accumulate(indices[..., 1])
    result = pair_logits.new_zeros(())
    for predicted, marginal, reached in (
        (predicted_start, start_logits, reached_start),
        (predicted_end, end_logits, reached_end),
    ):
        keep = reached & boundary_keep
        target = torch.sigmoid(torch.where(keep, marginal, torch.zeros_like(marginal)))
        squared = (predicted - target) ** 2
        result = result + (squared * keep).sum() / keep.sum().clamp_min(1)
    return result * 0.5


def abstention_loss(
    null_logits: torch.Tensor,
    mention_mask: torch.BoolTensor,
    query_mask: torch.BoolTensor,
    *,
    query_weights: Optional[torch.Tensor] = None,
    capture: Optional[dict] = None,
) -> torch.Tensor:
    """Train a per-query gate whose target is one for an absent query."""
    target = (~mention_mask.any(-1)).to(null_logits.dtype)
    elementwise = F.binary_cross_entropy_with_logits(
        null_logits, target, reduction="none"
    )
    keep = query_mask.to(elementwise.dtype)
    if capture is not None:
        _note_capture(
            capture, elementwise.unsqueeze(-1), query_mask.unsqueeze(-1),
            query_mask, (target > 0.5).unsqueeze(-1),
        )
    if query_weights is not None:
        elementwise = elementwise * query_weights.to(elementwise.dtype)
    return (elementwise * keep).sum() / keep.sum().clamp_min(1)


def count_log_rate_loss(
    count_log_rate: torch.Tensor,
    mention_mask: torch.BoolTensor,
    query_mask: torch.BoolTensor,
    *,
    query_weights: Optional[torch.Tensor] = None,
    capture: Optional[dict] = None,
) -> torch.Tensor:
    """Poisson NLL for a count head whose output is the logarithm of its rate."""
    target = mention_mask.sum(-1).to(count_log_rate.dtype)
    elementwise = F.poisson_nll_loss(
        count_log_rate,
        target,
        log_input=True,
        full=False,
        reduction="none",
    )
    keep = query_mask.to(elementwise.dtype)
    if capture is not None:
        _note_capture(
            capture, elementwise.unsqueeze(-1), query_mask.unsqueeze(-1), query_mask
        )
    if query_weights is not None:
        elementwise = elementwise * query_weights.to(elementwise.dtype)
    return (elementwise * keep).sum() / keep.sum().clamp_min(1)
