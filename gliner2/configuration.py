"""Shared, validated configuration for GLiNER2 architectures.

``ExtractorConfig`` is architecture-aware: a missing ``architecture`` field
resolves to ``"span"`` (legacy checkpoints), and span/boundary heads carry
their own validated settings. The config remains a ``PretrainedConfig`` so the
standard save/load contract and ``return_unused_kwargs`` behavior are intact.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional

try:  # Literal is stdlib on 3.8+
    from typing import Literal
except ImportError:  # pragma: no cover
    Literal = None  # type: ignore

from transformers import PretrainedConfig

ArchitectureName = str  # Literal["span", "boundary"] conceptually.

_KNOWN_ARCHITECTURES = ("span", "boundary")


# =============================================================================
# Head settings
# =============================================================================

@dataclass(frozen=True)
class SpanHeadSettings:
    max_width: int = 8
    span_mode: str = "markerV0"
    dropout: float = 0.1


@dataclass(frozen=True)
class BoundaryHeadSettings:
    boundary_dim: int = 128
    pair_dim: int = 128
    boundary_refinement_layers: int = 1
    boundary_ffn_multiplier: float = 2.0
    start_top_k: int = 16
    end_top_k: int = 16
    ends_per_start: int = 8
    starts_per_end: int = 8
    candidate_budget: int = 128
    training_candidate_budget: int = 160
    max_gold_per_query: int = 32
    end_block_size: int = 256
    bidirectional_proposals: bool = True
    use_inside_evidence: bool = True
    dropout: float = 0.1
    export_mode: str = "auto"  # "auto" | "streaming" | "vectorized"
    vectorized_pair_elements: int = 16_777_216
    # Boundary marginal loss controls. ``boundary_negative_weight`` down-weights
    # negative (non-boundary) positions in the start/end/inside multi-label BCE;
    # 1.0 (default) applies no down-weighting. ``boundary_marginal_loss`` selects
    # the marginal objective: standard weighted BCE or asymmetric focal loss.
    boundary_negative_weight: float = 1.0
    boundary_marginal_loss: str = "bce"  # "bce" | "asymmetric_focal"
    loss_reduction: str = "global"  # "global" | "per_query" | "sum"
    # ABSENT-QUERY REDUCTION for the start/end boundary loss. A query with no gold (an
    # injected negative, or a menu label the document lacks) adds cells to the `global`
    # denominator, so every gold-bearing cell is scaled by pi_P = N_P / (N_P + N_A):
    # measured mean 0.713 (p10 0.493, p90 0.887) over eb18's mix with negatives on, 0.862
    # off (tools/train/measure_absent_dilution.py). "pooled" is that historical behaviour.
    # "separate" averages each group over its OWN cells:
    #     L = present_loss_scale * mean_P + absent_loss_weight * mean_A
    # so the gold-bearing term no longer depends on how many labels were injected.
    # present_loss_scale exists for the matched-LR CONTROL arm: "separate" alone also
    # raises the present gradient by ~1/pi_P, and setting it to the measured mean pi_P
    # isolates the decoupling from that step-size change. Training-only; sizes nothing.
    absent_reduction: str = "pooled"  # "pooled" | "separate"
    absent_loss_weight: float = 1.0
    present_loss_scale: float = 1.0
    # WHICH CANDIDATES ARE GOLD IN proposal_loss. "injected" (historical) flags only the
    # copies gold injection added this step; a gold span the proposer found by itself but
    # injection did not sample stays in the denominator as a NEGATIVE -- while pair, rerank
    # and soft-IoU label the same candidate POSITIVE by span identity. Injection anneals
    # 1.0 -> 0.25 after the first 15% of steps (trainer defaults), so the contradiction is
    # live for most of a run: measured on a real eb18 CASIE batch, 0 of 26 gold candidates
    # contradicted at p_inj 1.0, 22 of 26 at 0.25, and the loss is exactly 0 at 0.0.
    # "identity" uses the pair labels (span identity against the query's gold), so the four
    # candidate losses agree. Training-only; sizes nothing.
    proposal_gold: str = "injected"  # "injected" | "identity"
    # NEGATIVE INSTANCES FOR THE RECORD HEAD (natural mode). The field loss trains ONLY the
    # instance each gold trigger seeds: measured 65 of 60,390 instance hypotheses (0.11%) get
    # any argument loss, and the object loss is zero -- a false trigger candidate is never told
    # "these are not your arguments", so argument evidence on false triggers is uncalibrated
    # (gold-vs-false AUC ~0.5 below the gate, reversed in CMNEE). This trains the K highest-
    # scoring FALSE instances per group on their ROLE fields only ("no candidate is your
    # argument"), skipping any whose span overlaps a gold trigger (boundary variants). The
    # trigger field is NOT trained here: it learned an identity map (P(ABSENT) = 0.0000 on every
    # instance), so an ABSENT target is a ~30-nat error that would make it an existence head.
    # Own mean, added as `record_negative_weight * mean_negative`, so gold records are not
    # diluted. 0 = off (bit-identical). per_query pool only.
    record_negative_instances: int = 0
    record_negative_weight: float = 1.0
    # UNDILUTED ROLE LOSS. A list (role) field's BCE averaged over every candidate (up to 768)
    # divides a missed gold argument's surprisal by ~768: traced on eb18, gold arguments sat at
    # P 0.000-0.038 while the loss read 0.004-0.07. K > 0 averages over the gold candidates plus
    # the K highest-scoring WRONG ones, for gold and negative instances alike. 0 = historical.
    record_role_hard_negatives: int = 0
    # Down-weight empty (unannotated, n_pos == 0) role rows on matched gold event instances
    # in _instance_field_loss while keeping n_pos > 0 rows at 1.0x. 1.0 = historical identity.
    record_empty_role_weight: float = 1.0
    # Optional token-width cap (1 <= end - start <= cap) on candidate spans proposed by
    # SparseBoundaryProposer / DocumentCandidatePool. None = unlimited (historical).
    max_span_width: Optional[int] = None
    proposal_max_span_width: Optional[int] = None
    # COREFERENT OWNERSHIP (COREFERENT_OWNERSHIP_SPEC.md, TODO #29). An event's trigger value carries
    # every coreferent mention as span alternatives, but the role loss trained only the FIRST seeded
    # mention (cols[0]): traced on cc_news_events_sonnet55_v2, 59 of 101 seeded mentions got no role
    # targets. True trains the record's role targets on EVERY seeded mention, averaged per record so
    # a 3-mention event weighs the same as a 1-mention one. The junction column loss already took
    # every mention as a positive. False = historical (bit-identical).
    record_coreferent_ownership: bool = False
    # THE COREFERENCE LINK (COREFERENT_LINK_SPEC.md, 3b-ii): a trigger x trigger score trained on gold
    # clusters -- same record = 1, different same-type records = 0, a gold mention vs the K hardest
    # false triggers = 0 -- its OWN mean, weighted. Decode reads it with record_merge_coreferent: link.
    record_coref_link: bool = False
    record_coref_link_weight: float = 0.0
    record_coref_link_negatives: int = 4
    record_coref_link_threshold: float = 0.5      # decode: merge same-type instances at sigmoid(s) >= this
    # THE ENTITY-MENTION COREFERENCE LINK (COREF_DATA_SOURCES.md): a mention x mention score over the mean word
    # states of gold `coref_clusters` mentions, trained on all positives + each mention's k hardest negatives, its
    # OWN mean, weighted. When `entity_coref_threshold` is set at decode, BoundaryEngine clusters candidate mentions
    # directly from `core["text_states"]` and connects predicted event arguments to their clusters.
    entity_coref_link: bool = False
    entity_coref_link_weight: float = 0.0
    entity_coref_link_negatives: int = 4
    entity_coref_threshold: Optional[float] = None
    record_argument_coref_match: str = "strict"       # "strict" | "relaxed"
    record_argument_coref_copy: str = "all"           # "all" | "canonical" | "gated" | "none"
    record_argument_coref_min_score: float = 0.0      # minimum RecordHead prob when copy="gated"
    record_argument_coref_boost: float = 0.0          # Lever 2A: cluster co-evidence boost on role candidates
    record_argument_coref_emit: str = "all"           # "all" | "best" (keep one accepted span per role and cluster)
    record_argument_coref_pool: str = "off"           # "off" | "noisy_or" | "logsumexp" (rescue unfilled role-cluster)
    record_argument_coref_canonical: bool = False     # attach non-destructive canonical_mention metadata on linked args
    entity_coref_candidates: str = "default"          # "default" | "multilingual" | "proposer"
    record_cluster_context: bool = False              # zero-init cluster-context residual on RecordHead candidates
    # THE TRIGGER x ARGUMENT JUNCTION (JUNCTION_LAYER_SPEC.md). "additive" (default, historical): the
    # assignment is P (trigger x candidate) + R (role x candidate, the SAME for every trigger) -- measured
    # role fit with no join (junction AUC 0.56-0.61, pair term below chance in-row). "junction" adds a
    # learned, role-gated bilinear link + geometry per (instance, candidate), zero-initialised (bit-
    # identical at step 0). The COLUMN loss trains "which trigger owns this gold argument": a softmax over
    # the gold trigger and the K highest-scoring NON-GOLD triggers of the group (picked once, shared by every
    # column) -- R is identical down a column, so only the link can lower it, and it never pushes role fit
    # down (the p4neg recall trap).
    record_link_mode: str = "additive"  # "additive" | "junction"
    record_link_column_weight: float = 0.0
    record_link_column_negatives: int = 8
    # Outside review Issue 4 (verified 2026-10-22): those K negatives are non-gold, so a same-type SIBLING event's
    # gold trigger is never contrasted for a column it does not own (94% of CASIE / 81% of WikiEvents argument
    # terms). True adds the siblings as column negatives, except where the sibling's own gold holds the filler.
    record_link_column_siblings: bool = False
    # Code review Issue 2 (measured 2026-10-25): in natural mode the ANCHOR field's own row (an instance pointing at
    # its own trigger) is supervised in the field loss but never read at decode, and at step 1k its gradient opposes
    # the role terms' on every shared layer (cos -0.16..-0.71). True drops that term from the field loss; the 1/n
    # divisor is unchanged, so every role term keeps its exact weight. Non-structural; sparse (per_query) path only.
    record_drop_anchor_field_loss: bool = False
    # Width of the junction's GEOMETRY channel: Linear(2 -> geom_dim) on (order, log distance) dotted with
    # Linear(hidden -> geom_dim) on the role query, with NO activation between. The term is therefore bilinear
    # in a 2-d feature and the query -- rank <= 2 for ANY width >= 2 -- so 16 and 64 represent the same
    # functions; the width changes the parameterisation and, under geom_q's zero init, how fast the term
    # grows (about linearly in the width). STRUCTURAL: reshapes geom.{weight,bias} and geom_q.{weight,bias}.
    record_link_geom_dim: int = 16
    # GELU inside the geometry channel (none = the historical affine term). With it the channel is a per-role MLP
    # over (order, log distance) and its width is real capacity. Forward-only: no tensors change.
    record_link_geom_activation: str = "none"  # "none" | "gelu"
    # Zero-initialized 4-feature structural geometry channel on LinkJunction
    # (cand_inside_trig, trig_inside_cand, span_iou, log1p_sentence_distance).
    # Added via enable_link_structural_geom() on warm starts; bit-identical at step 0.
    record_link_structural_geom: bool = False
    # Zero-initialized O(1) prefix-sum interior span-content residual on RecordHead candidates
    # and strictly-between-span token-context channel on LinkJunction.
    record_candidate_span_content: bool = False
    record_span_content_dim: int = 64
    record_link_between_context: bool = False
    # The DISTANCE term of the trigger and entity coreference links (TriggerLink, MentionLink): "scalar" (historical)
    # = Linear(1, 1) on log1p(distance); "mlp" = Linear(1, dim) -> GELU -> Linear(dim, 1), last layer zero so it is
    # 0 at init. Measured on the 30k control (2026-10-22): the scalar term is 66-68% of the coref score and REMOVING
    # it raises the coref pair AUC (CASIE 0.932 -> 0.944, CMNEE 0.743 -> 0.814). STRUCTURAL: new parameter names.
    coref_link_distance: str = "scalar"  # "scalar" | "mlp"
    coref_link_distance_dim: int = 16
    # Zero-initialized 2-feature sentence-boundary MLP (same_sentence, log1p_sentence_distance) on TriggerLink.
    # Added via enable_coref_sentence_feature() on warm starts; bit-identical at step 0.
    coref_link_sentence_feature: bool = False
    boundary_focal_gamma_positive: float = 0.0
    boundary_focal_gamma_negative: float = 2.0
    boundary_focal_clip: float = 0.05
    hard_negatives_per_positive: int = 5
    minimum_hard_negatives: int = 8
    hard_negative_keep_all_when_absent: bool = False
    # GIST veto (inert unless the model is given a guide-score cache). `margin` raises
    # the bar for a veto; 0.0 is GIST's own rule. `floor` is the guide's abstention
    # threshold -- it must stay >= 0 because unfilled cells sit at exactly 0.0, and
    # that is what keeps own-record absent queries out of the veto's reach.
    guide_veto_margin: float = 0.0
    guide_veto_floor: float = 0.0
    # Optional representation upgrades. Defaults preserve existing checkpoint
    # parameter sets and behavior.
    enable_span_content: bool = False
    content_dim: int = 64
    content_soft_max_pool: bool = False
    enable_rotary_endpoints: bool = False
    rotary_base: float = 10000.0
    boundary_attention_layers: int = 0
    boundary_attention_heads: int = 4
    boundary_attention_window: int = 0
    query_conditioned_inside_weight: bool = False
    endpoint_difference_features: bool = False
    reranker_endpoint_compat: bool = True
    multihead_pair_compat_heads: int = 8
    boundary_top_k_alpha: float = 0.0
    boundary_top_k_max: int = 128
    boundary_top_k_bucket: int = 8
    # Flag-gated document-level candidate pool (PR-23--28).  ``per_query``
    # preserves the historical proposal/scoring path exactly.
    candidate_pool: str = "per_query"  # "per_query" | "shared"
    pool_boundary_top_k: int = 64
    pool_size: int = 384
    min_pool_per_query: int = 8
    candidate_attention_layers: int = 2
    candidate_attention_heads: int = 4
    query_attention_layers: int = 1
    enable_abstention: bool = True
    abstention_threshold: float = 0.5
    proposal_loss_weight: float = 0.3
    consistency_loss_weight: float = 0.1
    rerank_listwise_weight: float = 0.3
    # Put ABSENT-LABEL candidates into the listwise denominator. A real query with no gold is
    # an absent label -- injected by `negative_pools` or simply not present in the document --
    # and until 2026-09-19 it contributed EXACTLY ZERO to either listwise loss. OFF by default
    # because it changes a trained objective: opt in per config so it can be A/B'd.
    absent_negatives_in_denominator: bool = False
    # WHICH event queries the absent pool applies to. "all" is the measured behaviour and the
    # default. "roles" excludes the event ANCHOR (trigger) query, because absneg2 showed the
    # two halves of the `events` bucket move in OPPOSITE directions: argument recall +0.0329
    # (754 gold arguments left "never found") while event_type recall fell -0.0818 and
    # trigger recall -0.0468. Pooling absent anchors teaches the model not to propose event
    # instances; pooling absent roles teaches it to rank fillers. Only the second is wanted.
    absent_negatives_scope: str = "all"
    # OPTION 2: path to a `(event_type, role) -> allowed entity types` map, as emitted by
    # tools/data/build_role_type_map.py. When set, `_decode_joint` emits a TypedRole
    # constraint per entry, so a role edge may only land on a compatibly typed span. None
    # (default) emits nothing and decoding is bit-identical.
    role_type_map: Optional[str] = None
    # OPTION 2, TRAINED. A margin of `k * sd(live logits)` on candidates the role-type map
    # disallows, so the gold filler must out-score a wrongly typed rival by that much more.
    # SELF-NORMALISING because the logits are not: measured p5-p95 spread runs 12.2 (English
    # scierc) to 20.0 (Chinese cmnee), and sd 2.30 (proposal) against 7.18 (rerank), so a
    # FIXED margin would be a different intervention per language and per path.
    #
    # TWO KNOBS, ON PURPOSE. The proposal path ranks what gets PROPOSED at all -- the only
    # route to recall, and a third of arguments are never proposed. The rerank path ranks
    # which proposed candidate wins, which is the filter behaviour the decode-time arm
    # already measured as a null on F1. Run them in that order rather than together, so a
    # result is attributable.
    typed_margin_proposal_k: float = 0.0
    typed_margin_rerank_k: float = 0.0
    soft_iou_aux_weight: float = 0.2
    soft_iou_anneal_steps: int = 20_000
    abstention_loss_weight: float = 0.2
    consistency_warmup_steps: int = 2000
    enable_count_head: bool = True
    count_loss_weight: float = 0.2
    adaptive_threshold: bool = False
    overlap_policy: str = "flat"  # "flat" | "nested" | "longest"
    # "greedy" = the shipped per-query decode; "joint" routes entities +
    # relations through the joint_ie typed-constraint beam instead.
    decode_mode: str = "greedy"  # "greedy" | "joint"
    joint_beam_width: int = 16
    pair_temperature: float = 1.0
    relation_temperature: float = 1.0
    record_temperature: float = 1.0
    classification_temperature: float = 1.0
    negative_query_ratio: float = 0.5
    max_negative_queries_per_batch: int = 64
    pair_query_mask_in_global: bool = False
    # Split candidate_pair_loss into a positive mean plus a negative mean so a
    # missed gold span is not diluted by the negative pool. On by default
    # (upstream 2.2.0). Set false to restore the single combined mean.
    pair_split_reduction: bool = True
    # Weight on the (label-count-normalized) classification BCE when combined
    # with the boundary losses.
    classification_loss_weight: float = 1.0
    # -- Record / instance-formation head (Instance Formation & Record
    # Disambiguation). New boundary configurations include the structured
    # modules; migration keeps checkpoints which omitted these flags disabled.
    enable_records: bool = True
    # Compile EVENT groups as records too, so the record head separates multiple
    # instances of one event type. Off by default: it changes what the record head is
    # supervised on, so the defaults reproduce the older numbers. Without it both decode
    # paths emit one instance per event type, which is unreachable gold for 78.8% of
    # CASIE, 62.5% of WikiEvents and 38.3% of MAVEN (and 0.0% of RAMS, which is entirely
    # single-event documents). See JOINT_IE_SCALING, Tier 2.
    #
    # SET IT AT TRAINING TIME. Turning it on for inference against a checkpoint trained
    # without it emits ZERO events, not fewer: the record head owns the group and has
    # never been supervised on it, while the mention path correctly stands down so the
    # two cannot double-emit. Measured on gliner2-joint-boundary-rams-137k -- off: 1
    # instance; on: 1 record spec compiled, 0 instances.
    event_records: bool = False
    record_dim: int = 128
    record_instance_queries: int = 32       # anchorless / latent capacity
    record_anchor_proposal_threshold: float = 0.2   # lower rescue threshold
    record_anchor_threshold: float = 0.5    # final anchor selection threshold
    # Whether record_anchor_threshold actually GOVERNS the greedy record decode.
    # It does not by default, and did not for this setting's whole life:
    # `_decode_records` takes `float(threshold) if threshold is not None`, and
    # `_extract_from_batch(threshold: float)` is a required positional that both call
    # sites fill with the SPAN threshold -- so the record gate simply WAS the span gate
    # and this knob was unreachable on every eval path (traced 2026-09-29: the setting
    # moved 0.5 -> 0.1 -> 0.01 while the decode used 0.3 each time, output identical).
    # Default False because every checkpoint already on the Hub carries an explicit
    # 0.5 here, and honouring it unconditionally would silently move every existing
    # model off the span threshold -- on an axis measured to swing event_argument
    # strict F1 2.8x. Turn it ON to reach the operating point a sweep picked.
    # `_decode_joint` (engine.py:732) reads the setting directly and always has, so
    # with this flag off the two decode arms disagree, and with it on they agree.
    record_anchor_threshold_wins: bool = False
    record_field_threshold: float = 0.5     # list-field / null decision cutoff
    # The ARGUMENT knob (TODO 22). With it OFF, every field gate (decode_group's
    # field_threshold, the absent-able field filter, choice fields) uses the RECORD gate,
    # exactly as every checkpoint was measured -- `record_field_threshold` was a dead
    # setting of the S14 class. ON makes it real, so arguments get their own operating
    # point while the anchor/object (instance) gate stays where it is.
    record_field_threshold_wins: bool = False
    # Maximum token width for decoded record field spans (0 = unlimited). Prevents
    # multi-sentence proposer spans (whose endpoint states look like valid start/end
    # boundaries to the endpoint-only record head) from being bound as event arguments.
    record_field_max_tokens: int = 48
    # Minimum span-pair logit for decoded record field spans. Rejects spans that the
    # reranker (inside evidence + length features) has strongly vetoed (e.g. logit -25)
    # while still keeping modest candidate spans (e.g. logit -8).
    record_field_min_pair_logit: float = -10.0
    # DECODE: one event per coreferent cluster (COREFERENT_OWNERSHIP_SPEC 3b-i). Same-type selected
    # instances that score a shared argument candidate above the field gate merge, unioning triggers.
    # Eval-time, opt-in; False is bit-identical.
    record_merge_coreferent: str = "off"   # "off" | "args" (3b-i, traced NEGATIVE) | "link" (3b-ii)
    # DECODE: within a single decoded record/event instance, resolve cross-role collisions on the
    # same non-anchor (start, end) span to the highest-scoring role (respecting any per-schema
    # `shared_role_pairs` exemptions). Off by default so existing checkpoints decode bit-identically.
    record_within_instance_role_exclusive: bool = False
    # Seed non-anchor event role candidate pools in `RecordHead.forward_group` with high-scoring
    # `entities` query proposals from the same forward pass (Phase 0 measured 52.9%-59.7% of
    # unproposed gold event arguments already proposed by entity queries). Non-structural; off by default.
    record_role_seed_from_entities: bool = False
    record_role_entity_seed_min_logit: float = -2.0
    record_role_entity_seed_top_k: int = 256
    # Zero-initialized role x entity-type compatibility residual (`RoleEntityCompat`) on non-anchor
    # event roles. Off by default; added via `enable_role_entity_compat()` on warm starts.
    record_role_entity_compat: bool = False
    record_loss_weight: float = 1.0
    # TRAINING ONLY: probability that a record ANCHOR query's gold spans are injected
    # into the candidate pool, overriding the annealed `gold_injection_prob` for those
    # queries. In natural mode a gold event trains nothing unless its trigger is in the
    # pool (records.compute_group_loss `anchor_not_proposed`), so annealing injection
    # starves exactly the loss that teaches arguments. 1.0 = anchor gold always present
    # in training; the annealed schedule still applies to every other query. Inference
    # never injects. Set below 1.0 to restore the historical coupled schedule.
    record_anchor_injection_prob: float = 1.0
    # Per-task rebalancing of the span losses (start/end/pair), keyed by task
    # type: "entities" | "relations" | "events" | "json_structures". Absent keys
    # and an all-1.0 map are treated as unweighted and take the original code
    # path exactly. This is the boundary analogue of the phase-2 span model's
    # event_struct_loss; see PROJECT_HISTORY.md. Note "classifications"
    # emits no extractive queries, so a weight for it is a no-op here.
    task_loss_weights: Optional[Dict[str, float]] = None
    # Which terms task_loss_weights reaches. "span" (default) is start/end/pair --
    # the three call sites it has always had, and 18.5% of the loss, which is why the
    # 2026-08-14 dose sweep was null. "all" adds the other six query-typed terms
    # (inside, soft_iou, rerank, proposal, abstention, count) for 94.3% reach.
    # Defaulted to "span" so the already-run arms keep their exact semantics.
    task_loss_weight_scope: str = "span"  # "span" | "all"
    # Per-task POSITIVE-class weight inside the span BCE, same keys. Where
    # task_loss_weights scales a task's whole term (changing only its share of the
    # gradient), this scales positives against negatives WITHIN that task's queries
    # -- the faithful analogue of phase 2's event_struct_pos_weight, and a change of
    # direction rather than magnitude. Applies to start/end/pair/inside; the
    # asymmetric-focal marginal path does not route through _safe_bce and ignores it,
    # and soft-IoU is excluded because its targets are fractional.
    task_pos_weights: Optional[Dict[str, float]] = None
    # Emit per-task loss CONTRIBUTIONS (entities/relations/events/json_structures
    # x start/end/pair) alongside the mechanism buckets. Diagnostic only -- no
    # gradient effect -- and it is how the event signal becomes visible at all,
    # since the boundary loss otherwise comingles every task into one scalar.
    report_task_losses: bool = False
    # EVENT queries (triggers and roles) get their OWN proposer and pair scorer, copied from the shared pair at
    # construction; entities, relations and structures keep the shared pair. The encoder, boundary heads and
    # every loss stay shared. per_query candidate pool only. The eb22c separation A/B (2026-10-21).
    separate_event_scorer: bool = False
    # From-scratch only. The span terms added after eb21 (endpoint difference, span content,
    # query-conditioned inside weight, boundary attention) start so the pair logit equals the
    # eb21 sum: additive layers output 0, the inside weight outputs 1, attention is a pass-through.
    # A loaded checkpoint overwrites these values. Rotary is not covered; leave it off from scratch.
    span_residual_zero_init: bool = False
    # Sparse typed relation scorer.
    enable_relations: bool = True
    relation_heads_per_type: int = 32
    relation_tails_per_type: int = 32
    relation_pair_cap: int = 128
    relation_loss_weight: float = 1.0
    relation_argument_proposal_threshold: float = 0.0
    directional_relation_states: bool = False
    relation_biaffine_content: bool = False
    # Training only: every gold (head, tail) pair the proposal ranking dropped is appended to the pairs the
    # relation loss scores. Off, the loss sees only the gold pairs the ENTITY scores rank in (15-17% on biored /
    # professorbob_re at 30k, 2026-10-23). Non-structural.
    relation_keep_gold_pairs: bool = False
    # Activation inside the relation scorer's hidden layer: "gelu" (upstream) or "fg_geglu" (flipped-gate GEGLU,
    # gliner2/models/boundary/flipped_gate.py; zero parameters, so non-structural). The fg_* settings are its shape:
    # the 768-wide hidden layer must be divisible by fg_geglu_chunks. Toy sweep (FG_GEGLU.md): (12, 3, 3) and (24, 4, 4).
    relation_scorer_activation: str = "gelu"
    fg_geglu_chunks: int = 12
    fg_geglu_gates: int = 3
    fg_geglu_skipped: int = 3
    fg_geglu_mc_samples: int = 8


# =============================================================================
# Validation / normalization functions
# =============================================================================

def normalize_architecture(value: str) -> ArchitectureName:
    """Normalize and validate an architecture name.

    Raises:
        ValueError: If ``value`` is not a known architecture.
    """
    if value is None:
        return "span"
    normalized = str(value).strip().lower()
    if normalized not in _KNOWN_ARCHITECTURES:
        expected = ", ".join(repr(a) for a in _KNOWN_ARCHITECTURES)
        raise ValueError(
            f"Unknown extractor architecture {value!r}.\n"
            f"Expected one of: {expected}."
        )
    return normalized


# Config keys whose ONLY reader lives in gliner2/models/span/. They are not declared
# on ExtractorConfig, so PretrainedConfig stores them as free attributes and a boundary
# run accepts them in silence -- eb17-best.yaml carried `struct_loss: bce_posweight`
# and `struct_pos_weight: 4.0` through a full training run with no reader anywhere:
# _struct_loss_term is a METHOD of the span model, and BoundaryExtractor does not
# inherit it. Verified 2026-09-29 by grep -- zero readers outside gliner2/models/span/.
SPAN_ONLY_CONFIG_KEYS = frozenset({
    "asl_clip",
    "asl_gamma_neg",
    "asl_gamma_pos",
    "dice_smooth",
    "focal_alpha",
    "focal_gamma",
    "struct_loss",
    "struct_pos_weight",
})


def unreachable_config_keys(values: Mapping[str, Any]) -> list:
    """Keys in a model-config mapping that this architecture has NO reader for.

    Returns them sorted, or an empty list. A span config can reach all of them, so
    this only ever reports for boundary. The point is that these keys look wired --
    they survive a round trip through the config and read back with the value you
    set -- while changing nothing, which makes a null result unreadable: you cannot
    tell a treatment that did not work from one that never applied.
    """
    architecture = normalize_architecture(values.get("architecture") or "span")
    if architecture == "span":
        return []
    return sorted(k for k in SPAN_ONLY_CONFIG_KEYS if values.get(k) is not None)


def validate_span_head(values: Mapping[str, Any]) -> dict:
    """Validate span-head settings, filling defaults."""
    defaults = SpanHeadSettings()
    result = {
        "max_width": int(values.get("max_width", defaults.max_width)),
        "span_mode": str(values.get("span_mode", defaults.span_mode)),
        "dropout": float(values.get("dropout", defaults.dropout)),
    }
    if result["max_width"] <= 0:
        raise ValueError(f"span_head.max_width must be > 0, got {result['max_width']}")
    if not 0.0 <= result["dropout"] < 1.0:
        raise ValueError(f"span_head.dropout must be in [0, 1), got {result['dropout']}")
    return result


def _one_of(value, allowed, name):
    """Reject an unknown enum at config time rather than silently taking a default."""
    v = str(value)
    if v not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")
    return v


def validate_boundary_head(values: Mapping[str, Any]) -> dict:
    """Validate boundary-head settings, filling defaults and enforcing rules."""
    d = BoundaryHeadSettings()
    result = {
        "boundary_dim": int(values.get("boundary_dim", d.boundary_dim)),
        "pair_dim": int(values.get("pair_dim", d.pair_dim)),
        "boundary_refinement_layers": int(
            values.get("boundary_refinement_layers", d.boundary_refinement_layers)
        ),
        "boundary_ffn_multiplier": float(
            values.get("boundary_ffn_multiplier", d.boundary_ffn_multiplier)
        ),
        "start_top_k": int(values.get("start_top_k", d.start_top_k)),
        "end_top_k": int(values.get("end_top_k", d.end_top_k)),
        "ends_per_start": int(values.get("ends_per_start", d.ends_per_start)),
        "starts_per_end": int(values.get("starts_per_end", d.starts_per_end)),
        "candidate_budget": int(values.get("candidate_budget", d.candidate_budget)),
        "training_candidate_budget": int(
            values.get("training_candidate_budget", d.training_candidate_budget)
        ),
        "max_gold_per_query": int(values.get("max_gold_per_query", d.max_gold_per_query)),
        "end_block_size": int(values.get("end_block_size", d.end_block_size)),
        "bidirectional_proposals": bool(
            values.get("bidirectional_proposals", d.bidirectional_proposals)
        ),
        "use_inside_evidence": bool(
            values.get("use_inside_evidence", d.use_inside_evidence)
        ),
        "dropout": float(values.get("dropout", d.dropout)),
        "export_mode": str(values.get("export_mode", d.export_mode)),
        "vectorized_pair_elements": int(
            values.get("vectorized_pair_elements", d.vectorized_pair_elements)
        ),
        "boundary_negative_weight": float(
            values.get("boundary_negative_weight", d.boundary_negative_weight)
        ),
        "boundary_marginal_loss": str(
            values.get("boundary_marginal_loss", d.boundary_marginal_loss)
        ),
        "loss_reduction": str(values.get("loss_reduction", d.loss_reduction)),
        "absent_reduction": str(values.get("absent_reduction", d.absent_reduction)),
        "absent_loss_weight": float(values.get("absent_loss_weight", d.absent_loss_weight)),
        "present_loss_scale": float(values.get("present_loss_scale", d.present_loss_scale)),
        "proposal_gold": str(values.get("proposal_gold", d.proposal_gold)),
        "record_negative_instances": int(values.get("record_negative_instances", d.record_negative_instances)),
        "record_negative_weight": float(values.get("record_negative_weight", d.record_negative_weight)),
        "record_role_hard_negatives": int(values.get("record_role_hard_negatives", d.record_role_hard_negatives)),
        "record_empty_role_weight": (
            values["record_empty_role_weight"]
            if isinstance(values.get("record_empty_role_weight"), bool)
            else float(values.get("record_empty_role_weight", d.record_empty_role_weight))
        ),
        "max_span_width": (
            values["max_span_width"]
            if isinstance(values.get("max_span_width"), bool)
            else (
                int(values["max_span_width"])
                if values.get("max_span_width") is not None
                else d.max_span_width
            )
        ),
        "proposal_max_span_width": (
            values["proposal_max_span_width"]
            if isinstance(values.get("proposal_max_span_width"), bool)
            else (
                int(values["proposal_max_span_width"])
                if values.get("proposal_max_span_width") is not None
                else d.proposal_max_span_width
            )
        ),
        "record_coreferent_ownership": bool(values.get("record_coreferent_ownership", d.record_coreferent_ownership)),
        "record_coref_link": bool(values.get("record_coref_link", d.record_coref_link)),
        "record_coref_link_weight": float(values.get("record_coref_link_weight", d.record_coref_link_weight)),
        "record_coref_link_negatives": int(values.get("record_coref_link_negatives", d.record_coref_link_negatives)),
        "record_coref_link_threshold": float(values.get("record_coref_link_threshold", d.record_coref_link_threshold)),
        "entity_coref_link": bool(values.get("entity_coref_link", d.entity_coref_link)),
        "entity_coref_link_weight": float(values.get("entity_coref_link_weight", d.entity_coref_link_weight)),
        "entity_coref_link_negatives": int(values.get("entity_coref_link_negatives", d.entity_coref_link_negatives)),
        "entity_coref_threshold": (
            float(values["entity_coref_threshold"])
            if values.get("entity_coref_threshold") is not None
            else d.entity_coref_threshold
        ),
        "record_argument_coref_match": _one_of(
            values.get("record_argument_coref_match", d.record_argument_coref_match),
            ("strict", "relaxed"),
            "record_argument_coref_match",
        ),
        "record_argument_coref_copy": _one_of(
            values.get("record_argument_coref_copy", d.record_argument_coref_copy),
            ("all", "canonical", "gated", "none"),
            "record_argument_coref_copy",
        ),
        "record_argument_coref_min_score": float(
            values.get("record_argument_coref_min_score", d.record_argument_coref_min_score)
        ),
        "record_argument_coref_boost": float(
            values.get("record_argument_coref_boost", d.record_argument_coref_boost)
        ),
        "record_argument_coref_emit": _one_of(
            values.get("record_argument_coref_emit", d.record_argument_coref_emit),
            ("all", "best"),
            "record_argument_coref_emit",
        ),
        "record_argument_coref_pool": _one_of(
            values.get("record_argument_coref_pool", d.record_argument_coref_pool),
            ("off", "noisy_or", "logsumexp"),
            "record_argument_coref_pool",
        ),
        "record_argument_coref_canonical": bool(
            values.get("record_argument_coref_canonical", d.record_argument_coref_canonical)
        ),
        "entity_coref_candidates": _one_of(
            values.get("entity_coref_candidates", d.entity_coref_candidates),
            ("default", "multilingual", "proposer"),
            "entity_coref_candidates",
        ),
        "record_cluster_context": bool(
            values.get("record_cluster_context", d.record_cluster_context)
        ),
        "record_link_mode": str(values.get("record_link_mode", d.record_link_mode)),
        "record_link_column_weight": float(values.get("record_link_column_weight", d.record_link_column_weight)),
        "record_link_column_negatives": int(values.get("record_link_column_negatives", d.record_link_column_negatives)),
        "record_link_column_siblings": bool(values.get("record_link_column_siblings", d.record_link_column_siblings)),
        "record_drop_anchor_field_loss": bool(values.get("record_drop_anchor_field_loss", d.record_drop_anchor_field_loss)),
        "record_link_geom_dim": int(values.get("record_link_geom_dim", d.record_link_geom_dim)),
        "record_link_geom_activation": str(values.get("record_link_geom_activation", d.record_link_geom_activation)),
        "record_link_structural_geom": bool(
            values.get("record_link_structural_geom", d.record_link_structural_geom)
        ),
        "record_candidate_span_content": bool(
            values.get("record_candidate_span_content", d.record_candidate_span_content)
        ),
        "record_span_content_dim": int(
            values.get("record_span_content_dim", d.record_span_content_dim)
        ),
        "record_link_between_context": bool(
            values.get("record_link_between_context", d.record_link_between_context)
        ),
        "coref_link_distance": str(values.get("coref_link_distance", d.coref_link_distance)),
        "coref_link_distance_dim": int(values.get("coref_link_distance_dim", d.coref_link_distance_dim)),
        "coref_link_sentence_feature": bool(
            values.get("coref_link_sentence_feature", d.coref_link_sentence_feature)
        ),
        "boundary_focal_gamma_positive": float(
            values.get("boundary_focal_gamma_positive", d.boundary_focal_gamma_positive)
        ),
        "boundary_focal_gamma_negative": float(
            values.get("boundary_focal_gamma_negative", d.boundary_focal_gamma_negative)
        ),
        "boundary_focal_clip": float(
            values.get("boundary_focal_clip", d.boundary_focal_clip)
        ),
        "hard_negatives_per_positive": int(
            values.get("hard_negatives_per_positive", d.hard_negatives_per_positive)
        ),
        "minimum_hard_negatives": int(
            values.get("minimum_hard_negatives", d.minimum_hard_negatives)
        ),
        "hard_negative_keep_all_when_absent": bool(
            values.get(
                "hard_negative_keep_all_when_absent",
                d.hard_negative_keep_all_when_absent,
            )
        ),
        "guide_veto_margin": float(
            values.get("guide_veto_margin", d.guide_veto_margin)
        ),
        "guide_veto_floor": float(
            values.get("guide_veto_floor", d.guide_veto_floor)
        ),
        "enable_span_content": bool(
            values.get("enable_span_content", d.enable_span_content)
        ),
        "content_dim": int(values.get("content_dim", d.content_dim)),
        "content_soft_max_pool": bool(
            values.get("content_soft_max_pool", d.content_soft_max_pool)
        ),
        "enable_rotary_endpoints": bool(
            values.get("enable_rotary_endpoints", d.enable_rotary_endpoints)
        ),
        "rotary_base": float(values.get("rotary_base", d.rotary_base)),
        "boundary_attention_layers": int(
            values.get("boundary_attention_layers", d.boundary_attention_layers)
        ),
        "boundary_attention_heads": int(
            values.get("boundary_attention_heads", d.boundary_attention_heads)
        ),
        "boundary_attention_window": int(
            values.get("boundary_attention_window", d.boundary_attention_window)
        ),
        "query_conditioned_inside_weight": bool(
            values.get(
                "query_conditioned_inside_weight",
                d.query_conditioned_inside_weight,
            )
        ),
        "endpoint_difference_features": bool(
            values.get("endpoint_difference_features", d.endpoint_difference_features)
        ),
        "reranker_endpoint_compat": bool(
            values.get("reranker_endpoint_compat", d.reranker_endpoint_compat)
        ),
        "multihead_pair_compat_heads": int(
            values.get(
                "multihead_pair_compat_heads", d.multihead_pair_compat_heads
            )
        ),
        "boundary_top_k_alpha": float(
            values.get("boundary_top_k_alpha", d.boundary_top_k_alpha)
        ),
        "boundary_top_k_max": int(
            values.get("boundary_top_k_max", d.boundary_top_k_max)
        ),
        "boundary_top_k_bucket": int(
            values.get("boundary_top_k_bucket", d.boundary_top_k_bucket)
        ),
        "candidate_pool": str(values.get("candidate_pool", d.candidate_pool)),
        "pool_boundary_top_k": int(
            values.get("pool_boundary_top_k", d.pool_boundary_top_k)
        ),
        "pool_size": int(values.get("pool_size", d.pool_size)),
        "min_pool_per_query": int(
            values.get("min_pool_per_query", d.min_pool_per_query)
        ),
        "candidate_attention_layers": int(
            values.get("candidate_attention_layers", d.candidate_attention_layers)
        ),
        "candidate_attention_heads": int(
            values.get("candidate_attention_heads", d.candidate_attention_heads)
        ),
        "query_attention_layers": int(
            values.get("query_attention_layers", d.query_attention_layers)
        ),
        "enable_abstention": bool(
            values.get("enable_abstention", d.enable_abstention)
        ),
        "abstention_threshold": float(
            values.get("abstention_threshold", d.abstention_threshold)
        ),
        "proposal_loss_weight": float(
            values.get("proposal_loss_weight", d.proposal_loss_weight)
        ),
        "consistency_loss_weight": float(
            values.get("consistency_loss_weight", d.consistency_loss_weight)
        ),
        "absent_negatives_in_denominator": bool(
            values.get("absent_negatives_in_denominator",
                       d.absent_negatives_in_denominator)
        ),
        "absent_negatives_scope": _one_of(
            values.get("absent_negatives_scope", d.absent_negatives_scope),
            ("all", "roles"), "absent_negatives_scope"),
        "role_type_map": (values.get("role_type_map", d.role_type_map) or None),
        "typed_margin_proposal_k": float(
            values.get("typed_margin_proposal_k", d.typed_margin_proposal_k)
        ),
        "typed_margin_rerank_k": float(
            values.get("typed_margin_rerank_k", d.typed_margin_rerank_k)
        ),
        "rerank_listwise_weight": float(
            values.get("rerank_listwise_weight", d.rerank_listwise_weight)
        ),
        "soft_iou_aux_weight": float(
            values.get("soft_iou_aux_weight", d.soft_iou_aux_weight)
        ),
        "soft_iou_anneal_steps": int(
            values.get("soft_iou_anneal_steps", d.soft_iou_anneal_steps)
        ),
        "abstention_loss_weight": float(
            values.get("abstention_loss_weight", d.abstention_loss_weight)
        ),
        "consistency_warmup_steps": int(
            values.get("consistency_warmup_steps", d.consistency_warmup_steps)
        ),
        "enable_count_head": bool(
            values.get("enable_count_head", d.enable_count_head)
        ),
        "count_loss_weight": float(
            values.get("count_loss_weight", d.count_loss_weight)
        ),
        "adaptive_threshold": bool(
            values.get("adaptive_threshold", d.adaptive_threshold)
        ),
        "overlap_policy": str(values.get("overlap_policy", d.overlap_policy)),
        "decode_mode": str(values.get("decode_mode", d.decode_mode)),
        "joint_beam_width": int(
            values.get("joint_beam_width", d.joint_beam_width)
        ),
        "pair_temperature": float(
            values.get("pair_temperature", d.pair_temperature)
        ),
        "relation_temperature": float(
            values.get("relation_temperature", d.relation_temperature)
        ),
        "record_temperature": float(
            values.get("record_temperature", d.record_temperature)
        ),
        "classification_temperature": float(
            values.get(
                "classification_temperature", d.classification_temperature
            )
        ),
        "negative_query_ratio": float(
            values.get("negative_query_ratio", d.negative_query_ratio)
        ),
        "max_negative_queries_per_batch": int(
            values.get(
                "max_negative_queries_per_batch",
                d.max_negative_queries_per_batch,
            )
        ),
        "pair_query_mask_in_global": bool(
            values.get("pair_query_mask_in_global", d.pair_query_mask_in_global)
        ),
        "pair_split_reduction": bool(
            values.get("pair_split_reduction", d.pair_split_reduction)
        ),
        "classification_loss_weight": float(
            values.get("classification_loss_weight", d.classification_loss_weight)
        ),
        "enable_records": bool(values.get("enable_records", d.enable_records)),
        "event_records": bool(values.get("event_records", d.event_records)),
        "record_dim": int(values.get("record_dim", d.record_dim)),
        "record_instance_queries": int(
            values.get("record_instance_queries", d.record_instance_queries)
        ),
        "record_anchor_proposal_threshold": float(
            values.get(
                "record_anchor_proposal_threshold", d.record_anchor_proposal_threshold
            )
        ),
        "record_anchor_threshold": float(
            values.get("record_anchor_threshold", d.record_anchor_threshold)
        ),
        "record_anchor_threshold_wins": bool(
            values.get("record_anchor_threshold_wins", d.record_anchor_threshold_wins)
        ),
        "record_field_threshold": float(
            values.get("record_field_threshold", d.record_field_threshold)
        ),
        "record_field_threshold_wins": bool(
            values.get("record_field_threshold_wins", d.record_field_threshold_wins)
        ),
        "record_field_max_tokens": int(
            values.get("record_field_max_tokens", d.record_field_max_tokens)
        ),
        "record_field_min_pair_logit": float(
            values.get("record_field_min_pair_logit", d.record_field_min_pair_logit)
        ),
        "record_merge_coreferent": {True: "args", False: "off"}.get(values.get("record_merge_coreferent", d.record_merge_coreferent),
                                                                 values.get("record_merge_coreferent", d.record_merge_coreferent)),
        "record_within_instance_role_exclusive": bool(
            values.get(
                "record_within_instance_role_exclusive",
                d.record_within_instance_role_exclusive,
            )
        ),
        "record_role_seed_from_entities": bool(
            values.get(
                "record_role_seed_from_entities",
                d.record_role_seed_from_entities,
            )
        ),
        "record_role_entity_seed_min_logit": float(
            values.get(
                "record_role_entity_seed_min_logit",
                d.record_role_entity_seed_min_logit,
            )
        ),
        "record_role_entity_seed_top_k": int(
            values.get(
                "record_role_entity_seed_top_k",
                d.record_role_entity_seed_top_k,
            )
        ),
        "record_role_entity_compat": bool(
            values.get(
                "record_role_entity_compat",
                d.record_role_entity_compat,
            )
        ),
        "record_loss_weight": float(
            values.get("record_loss_weight", d.record_loss_weight)
        ),
        "record_anchor_injection_prob": float(
            values.get("record_anchor_injection_prob", d.record_anchor_injection_prob)
        ),
        "report_task_losses": bool(
            values.get("report_task_losses", d.report_task_losses)
        ),
        "separate_event_scorer": bool(
            values.get("separate_event_scorer", d.separate_event_scorer)
        ),
        "span_residual_zero_init": bool(
            values.get("span_residual_zero_init", d.span_residual_zero_init)
        ),
        "task_loss_weights": (
            {str(k): float(v) for k, v in values["task_loss_weights"].items()}
            if values.get("task_loss_weights")
            else d.task_loss_weights
        ),
        "task_loss_weight_scope": str(
            values.get("task_loss_weight_scope", d.task_loss_weight_scope)
        ),
        "task_pos_weights": (
            {str(k): float(v) for k, v in values["task_pos_weights"].items()}
            if values.get("task_pos_weights")
            else d.task_pos_weights
        ),
        "enable_relations": bool(values.get("enable_relations", d.enable_relations)),
        "relation_heads_per_type": int(
            values.get("relation_heads_per_type", d.relation_heads_per_type)
        ),
        "relation_tails_per_type": int(
            values.get("relation_tails_per_type", d.relation_tails_per_type)
        ),
        "relation_pair_cap": int(
            values.get("relation_pair_cap", d.relation_pair_cap)
        ),
        "relation_loss_weight": float(
            values.get("relation_loss_weight", d.relation_loss_weight)
        ),
        "relation_argument_proposal_threshold": float(
            values.get(
                "relation_argument_proposal_threshold",
                d.relation_argument_proposal_threshold,
            )
        ),
        "directional_relation_states": bool(
            values.get("directional_relation_states", d.directional_relation_states)
        ),
        "relation_biaffine_content": bool(
            values.get("relation_biaffine_content", d.relation_biaffine_content)
        ),
        "relation_keep_gold_pairs": bool(
            values.get("relation_keep_gold_pairs", d.relation_keep_gold_pairs)
        ),
        "relation_scorer_activation": str(
            values.get("relation_scorer_activation", d.relation_scorer_activation)
        ),
        "fg_geglu_chunks": int(values.get("fg_geglu_chunks", d.fg_geglu_chunks)),
        "fg_geglu_gates": int(values.get("fg_geglu_gates", d.fg_geglu_gates)),
        "fg_geglu_skipped": int(values.get("fg_geglu_skipped", d.fg_geglu_skipped)),
        "fg_geglu_mc_samples": int(values.get("fg_geglu_mc_samples", d.fg_geglu_mc_samples)),
    }
    if result["relation_scorer_activation"] not in ("gelu", "fg_geglu"):
        raise ValueError(
            f"boundary_head.relation_scorer_activation must be 'gelu' or 'fg_geglu', got {result['relation_scorer_activation']!r}"
        )
    if result["export_mode"] not in ("auto", "streaming", "vectorized"):
        raise ValueError(
            f"boundary_head.export_mode must be 'auto', 'streaming', or 'vectorized', "
            f"got {result['export_mode']!r}"
        )
    if result["vectorized_pair_elements"] <= 0:
        raise ValueError("boundary_head.vectorized_pair_elements must be > 0")
    if not 0.0 < result["boundary_negative_weight"] <= 1.0:
        raise ValueError(
            "boundary_head.boundary_negative_weight must be in (0, 1], got "
            f"{result['boundary_negative_weight']}"
        )
    if result["boundary_marginal_loss"] not in ("bce", "asymmetric_focal"):
        raise ValueError(
            "boundary_head.boundary_marginal_loss must be 'bce' or "
            f"'asymmetric_focal', got {result['boundary_marginal_loss']!r}"
        )
    if result["task_loss_weight_scope"] not in ("span", "all"):
        raise ValueError(
            "boundary_head.task_loss_weight_scope must be 'span' or 'all', got "
            f"{result['task_loss_weight_scope']!r}"
        )
    if result["loss_reduction"] not in ("global", "per_query", "sum"):
        raise ValueError(
            "boundary_head.loss_reduction must be 'global', 'per_query', or "
            f"'sum', got "
            f"{result['loss_reduction']!r}"
        )
    if result["absent_reduction"] not in ("pooled", "separate"):
        raise ValueError(
            "boundary_head.absent_reduction must be 'pooled' or 'separate', got "
            f"{result['absent_reduction']!r}"
        )
    if result["record_link_mode"] not in ("additive", "junction"):
        raise ValueError(f"boundary_head.record_link_mode must be 'additive' or 'junction', got {result['record_link_mode']!r}")
    if result["record_link_column_weight"] < 0 or result["record_link_column_negatives"] < 1:
        raise ValueError("boundary_head.record_link_column_weight must be >= 0 and record_link_column_negatives >= 1")
    if result["record_link_geom_dim"] < 1:
        raise ValueError("boundary_head.record_link_geom_dim must be >= 1")
    if result["record_link_geom_activation"] not in ("none", "gelu"):
        raise ValueError(f"boundary_head.record_link_geom_activation must be 'none' or 'gelu', got {result['record_link_geom_activation']!r}")
    if result["coref_link_distance"] not in ("scalar", "mlp"):
        raise ValueError(f"boundary_head.coref_link_distance must be 'scalar' or 'mlp', got {result['coref_link_distance']!r}")
    if result["coref_link_distance_dim"] < 1:
        raise ValueError("boundary_head.coref_link_distance_dim must be >= 1")
    if result["record_link_column_weight"] > 0 and result["record_link_mode"] != "junction":
        raise ValueError("boundary_head.record_link_column_weight needs record_link_mode: junction")
    if result["record_link_mode"] == "junction" and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_link_mode: junction is implemented for candidate_pool: per_query only")
    if result["record_link_structural_geom"] and result["record_link_mode"] != "junction":
        raise ValueError("boundary_head.record_link_structural_geom needs record_link_mode: junction")
    if result["record_link_structural_geom"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_link_structural_geom is implemented for candidate_pool: per_query only")
    if result["record_span_content_dim"] < 1:
        raise ValueError("boundary_head.record_span_content_dim must be >= 1")
    if result["record_candidate_span_content"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_candidate_span_content is implemented for candidate_pool: per_query only")
    if result["record_link_between_context"] and result["record_link_mode"] != "junction":
        raise ValueError("boundary_head.record_link_between_context needs record_link_mode: junction")
    if result["record_link_between_context"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_link_between_context is implemented for candidate_pool: per_query only")
    if result["coref_link_sentence_feature"] and not result["record_coref_link"]:
        raise ValueError("boundary_head.coref_link_sentence_feature needs record_coref_link: true")
    if result["coref_link_sentence_feature"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.coref_link_sentence_feature is implemented for candidate_pool: per_query only")
    if result["record_drop_anchor_field_loss"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_drop_anchor_field_loss is implemented for candidate_pool: per_query only "
                         "(the dense shared-pool loss would ignore it)")
    if result["record_cluster_context"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_cluster_context is implemented for candidate_pool: per_query only")
    if result["record_role_seed_from_entities"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_role_seed_from_entities is implemented for candidate_pool: per_query only")
    if result["record_role_entity_compat"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_role_entity_compat is implemented for candidate_pool: per_query only")
    if not math.isfinite(result["record_role_entity_seed_min_logit"]):
        raise ValueError("boundary_head.record_role_entity_seed_min_logit must be finite")
    if result["record_role_entity_seed_top_k"] < 1:
        raise ValueError("boundary_head.record_role_entity_seed_top_k must be >= 1")
    if result["record_role_hard_negatives"] < 0:
        raise ValueError("boundary_head.record_role_hard_negatives must be >= 0")
    if (
        isinstance(result["record_empty_role_weight"], bool)
        or not math.isfinite(result["record_empty_role_weight"])
        or result["record_empty_role_weight"] < 0
    ):
        raise ValueError(
            f"boundary_head.record_empty_role_weight must be finite and >= 0, got {result['record_empty_role_weight']!r}"
        )
    for width_key in ("max_span_width", "proposal_max_span_width"):
        wv = result[width_key]
        if wv is not None and (isinstance(wv, bool) or wv < 1):
            raise ValueError(f"boundary_head.{width_key} must be None or int >= 1, got {wv!r}")
    if result["record_merge_coreferent"] not in ("off", "args", "link"):
        raise ValueError(f"boundary_head.record_merge_coreferent must be off/args/link, got {result['record_merge_coreferent']!r}")
    if result["entity_coref_link_weight"] > 0 and not result["entity_coref_link"]:
        raise ValueError("boundary_head.entity_coref_link_weight needs entity_coref_link: true")
    if result["record_argument_coref_min_score"] < 0 or result["record_argument_coref_boost"] < 0:
        raise ValueError("boundary_head.record_argument_coref_min_score and record_argument_coref_boost must be >= 0")
    if result["record_coref_link_weight"] > 0 and not result["record_coref_link"]:
        raise ValueError("boundary_head.record_coref_link_weight needs record_coref_link: true")
    if result["record_merge_coreferent"] == "link" and not result["record_coref_link"]:
        raise ValueError("boundary_head.record_merge_coreferent: link needs record_coref_link: true")
    if result["record_coref_link"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_coref_link is implemented for candidate_pool: per_query only")
    if result["separate_event_scorer"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.separate_event_scorer is implemented for candidate_pool: per_query only")
    if result["record_coreferent_ownership"] and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_coreferent_ownership is implemented for candidate_pool: per_query only")
    if result["record_role_hard_negatives"] > 0 and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_role_hard_negatives is implemented for candidate_pool: per_query only")
    if result["record_negative_instances"] < 0 or result["record_negative_weight"] < 0:
        raise ValueError("boundary_head.record_negative_instances and record_negative_weight must be >= 0")
    if not 0.0 <= result["record_anchor_injection_prob"] <= 1.0:
        raise ValueError("boundary_head.record_anchor_injection_prob must be in [0, 1]")
    if result["record_negative_instances"] > 0 and result.get("candidate_pool") == "shared":
        raise ValueError("boundary_head.record_negative_instances is implemented for candidate_pool: per_query only")
    if result["proposal_gold"] not in ("injected", "identity"):
        raise ValueError(
            "boundary_head.proposal_gold must be 'injected' or 'identity', got "
            f"{result['proposal_gold']!r}"
        )
    if result["absent_loss_weight"] < 0 or result["present_loss_scale"] <= 0:
        raise ValueError(
            "boundary_head.absent_loss_weight must be >= 0 and present_loss_scale > 0, got "
            f"{result['absent_loss_weight']} / {result['present_loss_scale']}"
        )
    if (
        result["boundary_focal_gamma_positive"] < 0
        or result["boundary_focal_gamma_negative"] < 0
    ):
        raise ValueError("boundary_head focal gamma values must be >= 0")
    if not 0.0 <= result["boundary_focal_clip"] < 1.0:
        raise ValueError("boundary_head.boundary_focal_clip must be in [0, 1)")
    if result["hard_negatives_per_positive"] < 0 or result["minimum_hard_negatives"] < 0:
        raise ValueError("boundary_head hard-negative counts must be >= 0")
    if result["guide_veto_floor"] < 0:
        # A negative floor would let unfilled cells (exactly 0.0) vote, which is how
        # own-record absent queries -- gold's business, not the guide's -- would start
        # being vetoed.
        raise ValueError("boundary_head.guide_veto_floor must be >= 0")
    if result["content_dim"] <= 0:
        raise ValueError("boundary_head.content_dim must be > 0")
    if result["rotary_base"] <= 0:
        raise ValueError("boundary_head.rotary_base must be > 0")
    if result["enable_rotary_endpoints"] and (
        result["boundary_dim"] % 2 or result["pair_dim"] % 2
    ):
        raise ValueError(
            "boundary_head.enable_rotary_endpoints requires even boundary_dim "
            f"and pair_dim, got {result['boundary_dim']} and {result['pair_dim']}"
        )
    if result["boundary_attention_layers"] < 0:
        raise ValueError("boundary_head.boundary_attention_layers must be >= 0")
    if result["boundary_attention_heads"] <= 0:
        raise ValueError("boundary_head.boundary_attention_heads must be > 0")
    if (
        result["boundary_attention_layers"] > 0
        and result["boundary_dim"] % result["boundary_attention_heads"]
    ):
        raise ValueError(
            "boundary_head.boundary_dim must be divisible by "
            "boundary_attention_heads when attention is enabled"
        )
    if result["boundary_attention_window"] < 0:
        raise ValueError("boundary_head.boundary_attention_window must be >= 0")
    if result["multihead_pair_compat_heads"] <= 0:
        raise ValueError(
            "boundary_head.multihead_pair_compat_heads must be > 0"
        )
    if result["pair_dim"] % result["multihead_pair_compat_heads"]:
        raise ValueError(
            "boundary_head.pair_dim must be divisible by "
            "multihead_pair_compat_heads, got "
            f"{result['pair_dim']} and {result['multihead_pair_compat_heads']}"
        )
    if result["boundary_top_k_alpha"] < 0:
        raise ValueError("boundary_head.boundary_top_k_alpha must be >= 0")
    if result["boundary_top_k_max"] < max(
        result["start_top_k"], result["end_top_k"]
    ):
        raise ValueError(
            "boundary_head.boundary_top_k_max must be >= start_top_k and end_top_k"
        )
    if result["boundary_top_k_bucket"] <= 0:
        raise ValueError("boundary_head.boundary_top_k_bucket must be > 0")
    if result["candidate_pool"] not in ("per_query", "shared"):
        raise ValueError(
            "boundary_head.candidate_pool must be 'per_query' or 'shared', got "
            f"{result['candidate_pool']!r}"
        )
    for key in ("pool_boundary_top_k", "pool_size"):
        if result[key] <= 0:
            raise ValueError(f"boundary_head.{key} must be > 0")
    if result["min_pool_per_query"] < 0:
        raise ValueError("boundary_head.min_pool_per_query must be >= 0")
    if result["min_pool_per_query"] > result["pool_size"]:
        raise ValueError(
            "boundary_head.min_pool_per_query must not exceed pool_size"
        )
    if result["candidate_attention_layers"] < 0:
        raise ValueError("boundary_head.candidate_attention_layers must be >= 0")
    if result["candidate_attention_heads"] <= 0:
        raise ValueError("boundary_head.candidate_attention_heads must be > 0")
    if (
        (
            result["candidate_attention_layers"] > 0
            or result["query_attention_layers"] > 0
        )
        and result["pair_dim"] % result["candidate_attention_heads"]
    ):
        raise ValueError(
            "boundary_head.pair_dim must be divisible by "
            "candidate_attention_heads when candidate or query attention is enabled"
        )
    if result["query_attention_layers"] < 0:
        raise ValueError("boundary_head.query_attention_layers must be >= 0")
    if not 0.0 <= result["abstention_threshold"] <= 1.0:
        raise ValueError("boundary_head.abstention_threshold must be in [0, 1]")
    for loss_key in (
        "proposal_loss_weight",
        "consistency_loss_weight",
        "rerank_listwise_weight",
        "soft_iou_aux_weight",
        "abstention_loss_weight",
        "count_loss_weight",
    ):
        if result[loss_key] < 0:
            raise ValueError(f"boundary_head.{loss_key} must be >= 0")
    if result["consistency_warmup_steps"] < 0:
        raise ValueError("boundary_head.consistency_warmup_steps must be >= 0")
    if result["soft_iou_anneal_steps"] < 0:
        raise ValueError("boundary_head.soft_iou_anneal_steps must be >= 0")
    if result["overlap_policy"] not in ("flat", "nested", "longest"):
        raise ValueError(
            "boundary_head.overlap_policy must be 'flat', 'nested', or 'longest'"
        )
    if result["decode_mode"] not in ("greedy", "joint"):
        raise ValueError("boundary_head.decode_mode must be 'greedy' or 'joint'")
    if result["joint_beam_width"] <= 0:
        raise ValueError("boundary_head.joint_beam_width must be > 0")
    for temperature_key in (
        "pair_temperature",
        "relation_temperature",
        "record_temperature",
        "classification_temperature",
    ):
        if result[temperature_key] <= 0:
            raise ValueError(f"boundary_head.{temperature_key} must be > 0")
    if result["negative_query_ratio"] < 0:
        raise ValueError("boundary_head.negative_query_ratio must be >= 0")
    if result["max_negative_queries_per_batch"] <= 0:
        raise ValueError(
            "boundary_head.max_negative_queries_per_batch must be > 0"
        )
    if result["export_mode"] == "vectorized" and result["boundary_top_k_alpha"] > 0:
        raise ValueError(
            "boundary_head.export_mode='vectorized' is incompatible with an "
            "adaptive boundary budget; use 'auto'/'streaming' or set "
            "boundary_top_k_alpha=0"
        )
    if result["classification_loss_weight"] < 0:
        raise ValueError(
            "boundary_head.classification_loss_weight must be >= 0, got "
            f"{result['classification_loss_weight']}"
        )
    if result["record_dim"] <= 0:
        raise ValueError(
            f"boundary_head.record_dim must be > 0, got {result['record_dim']}"
        )
    if result["record_instance_queries"] <= 0:
        raise ValueError(
            "boundary_head.record_instance_queries must be > 0, got "
            f"{result['record_instance_queries']}"
        )
    for thr_key in (
        "record_anchor_proposal_threshold",
        "record_anchor_threshold",
        "record_field_threshold",
    ):
        if not 0.0 <= result[thr_key] <= 1.0:
            raise ValueError(
                f"boundary_head.{thr_key} must be in [0, 1], got {result[thr_key]}"
            )
    if result["record_anchor_proposal_threshold"] > result["record_anchor_threshold"]:
        raise ValueError(
            "boundary_head.record_anchor_proposal_threshold "
            f"({result['record_anchor_proposal_threshold']}) must be <= "
            f"record_anchor_threshold ({result['record_anchor_threshold']})"
        )
    for key in ("relation_heads_per_type", "relation_tails_per_type", "relation_pair_cap"):
        if result[key] <= 0:
            raise ValueError(f"boundary_head.{key} must be > 0, got {result[key]}")
    if result["relation_loss_weight"] < 0:
        raise ValueError(
            "boundary_head.relation_loss_weight must be >= 0, got "
            f"{result['relation_loss_weight']}"
        )
    if not 0.0 <= result["relation_argument_proposal_threshold"] <= 1.0:
        raise ValueError(
            "boundary_head.relation_argument_proposal_threshold must be in [0, 1]"
        )

    positive_keys = [
        "boundary_dim", "pair_dim", "start_top_k", "end_top_k",
        "ends_per_start", "starts_per_end", "candidate_budget",
        "max_gold_per_query", "end_block_size",
    ]
    for key in positive_keys:
        if result[key] <= 0:
            raise ValueError(f"boundary_head.{key} must be > 0, got {result[key]}")

    if result["boundary_refinement_layers"] < 0:
        raise ValueError(
            "boundary_head.boundary_refinement_layers must be >= 0, got "
            f"{result['boundary_refinement_layers']}"
        )
    if result["boundary_ffn_multiplier"] <= 0:
        raise ValueError(
            "boundary_head.boundary_ffn_multiplier must be > 0, got "
            f"{result['boundary_ffn_multiplier']}"
        )

    if result["training_candidate_budget"] < result["candidate_budget"]:
        raise ValueError(
            "boundary_head.training_candidate_budget "
            f"({result['training_candidate_budget']}) must be >= candidate_budget "
            f"({result['candidate_budget']})"
        )
    if result["training_candidate_budget"] < result["max_gold_per_query"]:
        raise ValueError(
            "boundary_head.training_candidate_budget "
            f"({result['training_candidate_budget']}) must be >= max_gold_per_query "
            f"({result['max_gold_per_query']})"
        )
    if not 0.0 <= result["dropout"] < 1.0:
        raise ValueError(f"boundary_head.dropout must be in [0, 1), got {result['dropout']}")
    return result


def migrate_config_dict(values: Mapping[str, Any]) -> dict:
    """Migrate a raw config dict to the current schema.

    Idempotent. Fills a missing ``architecture`` with ``"span"`` and moves a
    top-level legacy ``max_width`` into ``span_head`` for span configs.
    """
    migrated = dict(values)
    architecture = migrated.get("architecture") or "span"
    architecture = normalize_architecture(architecture)
    migrated["architecture"] = architecture

    if architecture == "span":
        span_head = dict(migrated.get("span_head") or {})
        if "max_width" in migrated and migrated["max_width"] is not None:
            span_head.setdefault("max_width", migrated["max_width"])
        # Drop the migrated top-level key so ``span_head`` is the single source
        # of truth (avoids two diverging copies of ``max_width``).
        migrated.pop("max_width", None)
        migrated["span_head"] = validate_span_head(span_head)
    else:
        boundary_head = dict(migrated.get("boundary_head") or {})
        # Configs written before structured heads became the default must not
        # silently gain parameters when loaded.
        if int(migrated.get("config_version") or 0) < 3:
            boundary_head.setdefault("enable_records", False)
            boundary_head.setdefault("enable_relations", False)
        migrated["boundary_head"] = validate_boundary_head(boundary_head)
    migrated.setdefault("config_version", ExtractorConfig.current_config_version)
    return migrated


def architecture_from_config(config: "ExtractorConfig") -> ArchitectureName:
    """Resolve the architecture from a config object (default ``"span"``)."""
    return normalize_architecture(getattr(config, "architecture", None) or "span")


# =============================================================================
# ExtractorConfig
# =============================================================================

class ExtractorConfig(PretrainedConfig):
    """Architecture-aware configuration for GLiNER2 extractors."""

    model_type = "extractor"
    current_config_version = 3

    @classmethod
    def from_dict(cls, config_dict: Mapping[str, Any], **kwargs: Any):
        """Construct from a migrated raw dictionary.

        ``PretrainedConfig.from_pretrained`` delegates here, making migration
        part of both local and Hub loading without changing direct construction
        defaults for newly-created configs.
        """
        return super().from_dict(migrate_config_dict(config_dict), **kwargs)

    def to_json_string(self, use_diff: bool = True) -> str:
        """Serialize this config the way ``config.json`` is written.

        Transformers sorts every key. ``default_schema`` task groups stay in
        eval build order instead, and non-ASCII labels are written as characters.
        """
        if use_diff is True:
            config_dict = self.to_diff_dict()
        else:
            config_dict = self.to_dict()
        config_dict = self._encode_special_floats(config_dict)
        from gliner2.models.base import dumps_config
        return dumps_config(config_dict)

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        architecture: str = None,
        architecture_version: int = 1,
        token_pooling: str = "first",
        strip_bare_space_subword: bool = False,
        max_len: int = None,
        attn_implementation: str = "sdpa",
        span_head: Mapping[str, Any] = None,
        boundary_head: Mapping[str, Any] = None,
        # Legacy span parameters
        max_width: int = None,
        counting_layer: str = None,
        config_version: int = None,
        # The extraction schema this model was trained on (entities / events /
        # relations / classifications). Open-vocabulary at inference, so this is a
        # recommended default ontology, not a constraint. Ships in config.json so
        # it travels with the checkpoint (disk + HF Hub).
        default_schema: Mapping[str, Any] = None,
        # The label transform training applied, ``{category: {rollup, separator, map}}``.
        # Labels are an INPUT to the model, so a consumer must send the spellings it
        # trained on; ``gliner2.inference.label_map.apply_label_map`` replays it.
        label_map: Mapping[str, Any] = None,
        # The label STYLE training applied after the map, ``{name: title_snake, acronyms: [...]}``
        # (LABEL_STYLE_SPEC.md); ``apply_label_map`` applies it to every label a consumer sends.
        # None for every checkpoint trained before it, whose labels are then mapped only.
        label_style: Mapping[str, Any] = None,
        # The inference settings the model was evaluated with: ``threshold``,
        # ``chunk_size``, ``chunk_overlap``, ``global_decode``.
        inference_defaults: Mapping[str, Any] = None,
        # Which checkpoint `best/` is: ``{epoch, step, metric, value}`` stamped by the trainer
        # when it saves a new best. Without it the selected epoch lived only in the training log.
        selected_checkpoint: Mapping[str, Any] = None,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)

        # Missing architecture means an old (span) checkpoint.
        resolved_architecture = architecture or "span"
        self.architecture = normalize_architecture(resolved_architecture)
        self.architecture_version = architecture_version
        self.config_version = config_version or self.current_config_version
        self.model_name = model_name
        self.token_pooling = token_pooling
        self.strip_bare_space_subword = bool(strip_bare_space_subword)
        self.max_len = max_len
        self.default_schema = dict(default_schema) if default_schema else None
        self.label_map = dict(label_map) if label_map else None
        self.label_style = dict(label_style) if label_style else None
        self.inference_defaults = dict(inference_defaults) if inference_defaults else None
        self.selected_checkpoint = dict(selected_checkpoint) if selected_checkpoint else None
        # Transformers may serialize its reserved attention field as null;
        # treat that as this extractor's documented default.
        self.attn_implementation = str(attn_implementation or "sdpa")
        # A value containing "/" is a Hub kernel repo (e.g. "kernels-community/flash-attn"),
        # which transformers resolves through the kernels library and registers with
        # flash_attention_2's mask function -- i.e. unpadded, no dense attention mask.
        # That is the only way to get FlashAttention 2 on torch builds with no prebuilt
        # flash-attn wheel, so the set cannot be closed to the three built-in names.
        if (
            "/" not in self.attn_implementation
            and self.attn_implementation not in ("sdpa", "flash_attention_2", "eager")
        ):
            raise ValueError(
                "attn_implementation must be 'sdpa', 'flash_attention_2', 'eager', "
                f"or a Hub kernel repo like 'kernels-community/flash-attn', got "
                f"{self.attn_implementation!r}"
            )

        if self.architecture == "span":
            span_values = dict(span_head or {})
            if max_width is not None:
                span_values.setdefault("max_width", max_width)
            span_values.setdefault("max_width", SpanHeadSettings().max_width)
            self.span_head = validate_span_head(span_values)
            # Preserve attributes expected by the legacy span implementation.
            self.max_width = self.span_head["max_width"]
            self.counting_layer = counting_layer or "count_lstm"
        else:
            boundary_values = dict(boundary_head or {})
            if config_version is not None and config_version < 3:
                boundary_values.setdefault("enable_records", False)
                boundary_values.setdefault("enable_relations", False)
            self.boundary_head = validate_boundary_head(boundary_values)
            if max_width is not None:
                warnings.warn(
                    "max_width is ignored by the boundary architecture",
                    UserWarning,
                    stacklevel=2,
                )

        self.validate()

    def validate(self) -> None:
        """Validate the configuration; raises on invalid settings."""
        normalize_architecture(self.architecture)
        if self.architecture == "span":
            validate_span_head(self.span_head)
        else:
            validate_boundary_head(self.boundary_head)
