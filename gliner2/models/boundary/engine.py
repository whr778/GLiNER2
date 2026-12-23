"""Public boundary extractor class = shared runtime + boundary model core."""

from __future__ import annotations

import logging
import os
import re
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import torch

from gliner2.inference.candidate_decoder import (
    finalize_spans,
    token_boundaries_to_character_offsets,
)
from gliner2.inference.overlap import resolve_overlaps
from gliner2.inference.runtime import ExtractorRuntimeMixin
from gliner2.joint_ie.candidate_scores import _query_type_name
from gliner2.models.boundary.encoding import BoundaryEncoding
from gliner2.models.boundary.heads import BoundaryMarginals
from gliner2.models.boundary.model import (
    BoundaryExtractorModel,
    BoundaryHead,
    _group_scored_candidates,
)
from gliner2.models.base import QueryLayout, QuerySpec, display_query_type, qualified_query_type
from gliner2.models.boundary.records import decode_group


logger = logging.getLogger(__name__)


def _copy_tensors_to_cpu(tensors):
    """Copy tensors to CPU with one CUDA synchronization."""
    if not tensors:
        return []
    device = tensors[0].device
    if device.type != "cuda":
        return [tensor.detach().cpu() for tensor in tensors]
    copied = []
    for tensor in tensors:
        target = torch.empty_like(tensor, device="cpu", pin_memory=True)
        target.copy_(tensor.detach(), non_blocking=True)
        copied.append(target)
    torch.cuda.current_stream(device).synchronize()
    return copied


def _resolve_flat_spans(
    scored: List[Tuple[float, int, int]]
) -> List[Tuple[float, int, int]]:
    """Maximum-total-score non-overlapping subset via interval scheduling."""
    return _resolve_spans(scored, "flat")


def _resolve_spans(
    scored: List[Tuple[float, int, int]], policy: str
) -> List[Tuple[float, int, int]]:
    return resolve_overlaps(
        scored,
        policy,
        score=lambda item: item[0],
        start=lambda item: item[1],
        end=lambda item: item[2],
    )


def _layout_from_ext_specs(specs: List[Dict[str, Any]]) -> QueryLayout:
    """Build a `QueryLayout` from one sample's `ext_specs`.

    `ext_specs` enumerates exactly the extractive queries in candidate-slot order
    (classifications never take a slot), so `query_id == candidate query index`.
    Deriving from it — rather than `batch.query_layouts`, which only the fast
    routing path populates — types mentions and relation endpoints from a single
    source, so edge keys reference mention keys by construction.
    """
    return QueryLayout(queries=tuple(
        QuerySpec(
            query_id=qid,
            task_index=spec["group_index"],
            task_type=spec["task_type"],
            task_name=spec["task_name"],
            role_index=spec["field_index"],
            role_name=spec["field_name"],
            field_path=(spec["task_name"], spec["field_name"]),
            extractive=True,
        )
        for qid, spec in enumerate(specs)
    ))


def _relation_value(
    head: Tuple[str, int, int],
    tail: Tuple[str, int, int],
    score: float,
    include_confidence: bool,
    include_spans: bool,
):
    """Format one decoded relation pair; shared by the greedy and joint paths.

    ``head``/``tail`` are ``(surface, char_start, char_end)``.
    """
    if include_spans:
        value = {
            "head": {"text": head[0], "start": head[1], "end": head[2]},
            "tail": {"text": tail[0], "start": tail[1], "end": tail[2]},
        }
        if include_confidence:
            value["head"]["confidence"] = score
            value["tail"]["confidence"] = score
        return value
    if include_confidence:
        return {
            "head": {"text": head[0], "confidence": score},
            "tail": {"text": tail[0], "confidence": score},
        }
    return (head[0], tail[0])


def _record_instances_to_events(
    instances: List[Dict[str, Any]], anchor_name: str
) -> List[Dict[str, Any]]:
    """Record instances -> the event shape the eval harness reads.

    The record decoder emits FIELD-KEYED instances (``{"trigger": ..., "victim": ...}``),
    while events are read as ``{"triggers": [...], "arguments": [{"role", "entity"}]}`` --
    the shape the span engine's ``_extract_events`` established and every event metric
    parses. Letting records own events without this adapter would not merely double-emit,
    it would change the output shape and every event metric would read 0.0.

    The anchor field becomes ``triggers``; every other field becomes one argument per
    filler, so a multi-filler role stays multi-valued.
    """
    events: List[Dict[str, Any]] = []
    for instance in instances:
        anchor = instance.get(anchor_name)
        triggers = anchor if isinstance(anchor, list) else ([anchor] if anchor else [])
        arguments: List[Dict[str, Any]] = []
        for name, value in instance.items():
            # include_confidence writes the instance score on this key. It is not a role;
            # leaving it here emits {"role": "confidence", "entity": 0.81}.
            if name == anchor_name or name == "confidence":
                continue
            for filler in (value if isinstance(value, list) else [value]):
                if filler:
                    arguments.append({"role": name, "entity": filler})
        if triggers:
            events.append({"triggers": triggers, "arguments": arguments})
    return events


def _record_results_to_event_block(record_results, event_owners) -> Dict[str, List[Dict[str, Any]]]:
    """Record-head output as the event dict ``candidate_mentions`` reads.

    Used to harvest predicted argument spans before the contextualized record
    decode. Non-event record groups are left out.
    """
    owned = {spec.task_name: spec for spec in event_owners.values()}
    block: Dict[str, List[Dict[str, Any]]] = {}
    for name, instances in (record_results or {}).items():
        owner = owned.get(name)
        if owner is None or not instances:
            continue
        anchor = next((f.name for f in owner.fields if f.is_anchor), "trigger")
        converted = _record_instances_to_events(instances, anchor)
        if converted:
            block[name] = converted
    return block


def _event_record_owners(batch, sample_index: int) -> Dict[int, Any]:
    """Compiled record specs for this sample's EVENT groups, keyed by task_index.

    Non-empty only when ``event_records`` is on; that is what decides whether the record
    head or the mention path owns events, so the two can never both emit.
    """
    record_specs = getattr(batch, "record_specs", ())
    if sample_index >= len(record_specs) or not record_specs[sample_index]:
        return {}
    return {
        task_index: spec
        for task_index, spec in record_specs[sample_index].items()
        if getattr(spec, "task_type", None) == "events"
    }



_TYPED_ROLE_CALLS = 0


def _note_typed_role_refusals() -> None:
    """Report how many role edges the TypedRole constraints actually refused.

    ZERO REFUSALS MEANS THE CONSTRAINT DID NOT APPLY -- the failure this programme has
    shipped three times. Emitted AFTER `joint_decode`, so the refusals have already
    happened; a line printed before decoding would be a gate that cannot fail. Backs off
    like the negative-query counter so it proves itself and then goes quiet.
    """
    global _TYPED_ROLE_CALLS
    from gliner2.joint_ie.constraints import typed_role_refusals
    _TYPED_ROLE_CALLS += 1
    n = _TYPED_ROLE_CALLS
    if n in (1, 200, 1000, 5000) or (n > 5000 and n % 25000 == 0):
        table = typed_role_refusals()
        total = sum(table.values())
        top = ", ".join(f"{et}/{role}={c}" for (et, role), c in
                        sorted(table.items(), key=lambda kv: -kv[1])[:3]) or "none"
        logger.info("[typed-role] %d role edges refused over %d decoded samples (%s)",
                    total, n, top)


def resolve_record_threshold(settings, threshold) -> float:
    """Which threshold governs the greedy RECORD decode.

    The record gate is the SPAN gate unless ``record_anchor_threshold_wins`` says
    otherwise. Both ``_decode_records`` call sites fill ``threshold`` with the span
    threshold and ``_extract_from_batch(threshold: float)`` is a required positional,
    so the span value always won and ``record_anchor_threshold`` was unreachable on
    every eval path -- a sweep over it reads perfectly flat. Traced 2026-09-29: the
    setting moved 0.5 -> 0.1 -> 0.01 while the decode used 0.3 each time and the
    output never changed.

    OFF BY DEFAULT ON PURPOSE. Every checkpoint on the Hub carries an explicit
    ``record_anchor_threshold: 0.5``, so honouring it unconditionally would move every
    existing model off the span threshold -- on an axis measured to swing
    ``event_argument`` strict F1 2.8x. Turn it on to reach an operating point a sweep
    picked; leave it off and the decode is bit-identical to what was measured.

    ``_decode_joint`` reads ``record_anchor_threshold`` directly and always has, so
    with the flag off the two decode arms disagree and with it on they agree.
    """
    if getattr(settings, "record_anchor_threshold_wins", False) or threshold is None:
        return float(settings.record_anchor_threshold)
    return float(threshold)


def resolve_record_field_threshold(settings, record_threshold: float) -> float:
    """Which threshold gates record FIELDS (event arguments): the record gate, unless
    ``record_field_threshold_wins`` makes ``record_field_threshold`` real (TODO 22).
    OFF by default, so every measured checkpoint decodes bit-identically."""
    if getattr(settings, "record_field_threshold_wins", False):
        return float(settings.record_field_threshold)
    return float(record_threshold)


def _event_thresholds(metadata, name, default=None, settings=None):
    """Apply schema cutoffs independently, after resolving head and record defaults."""
    heads = metadata.get("_per_head_thresholds") or {}
    trigger = heads.get("event", default)
    if settings is not None:
        trigger = resolve_record_threshold(settings, trigger)
    argument = heads.get("event_argument", trigger)
    if settings is not None:
        argument = resolve_record_field_threshold(settings, argument)
    config = metadata.get("event_metadata", {}).get(name, {})
    if config.get("trigger_threshold") is not None:
        trigger = config["trigger_threshold"]
    if config.get("argument_threshold") is not None:
        argument = config["argument_threshold"]
    return trigger, argument


def _event_query_cutoff(metadata, spec):
    trigger, argument = _event_thresholds(metadata, spec.get("task_name"))
    return argument if spec.get("field_index", 0) > 0 else trigger


def record_field_decision_score(assignment_probability, candidate_probability) -> float:
    """The score the field threshold reads, and the confidence that is stored.

    ``decode_group`` already accepted the span on the assignment probability.
    The span-pair score is a different head and does not get a second vote.
    A span with no assignment score keeps the pair score. The stored confidence
    is this same number, so a later filter at the same threshold agrees with the gate.
    """
    if assignment_probability is not None:
        return float(assignment_probability)
    return float(candidate_probability)


class BoundaryExtractor(ExtractorRuntimeMixin, BoundaryExtractorModel):
    """Boundary architecture with the shared public extraction runtime.

    Overrides ``_extract_from_batch`` with the sparse candidate path: encode →
    boundary head → threshold + flat-span resolution → exact half-open
    token→character conversion. Entities, classification, and enabled
    record/event schemas and enabled sparse relation decoding are supported.
    """

    architecture = "boundary"

    def _forward_batch(self, batch, threshold: float, metadata_list: List[Dict],
                       hidden_states: Optional[List[torch.Tensor]] = None):
        """Everything up to the first device SYNC, and nothing after it.

        Split out so a caller can queue several batches' forwards before any of them is
        consumed. `_group_scored_candidates` calls `keep.nonzero(...)`, whose output shape
        depends on the data, so it blocks the CPU until the GPU drains the whole queued
        forward -- measured at 32% of eval wall time in one call per batch. Issuing N
        forwards first means N batches share ONE stall.

        This is HF `Trainer`'s DEFAULT eval behaviour ("the whole predictions are
        accumulated on the device accelerator before being moved to the CPU (faster but
        requires more memory)"); their `eval_accumulation_steps` exists to make it slower
        under memory pressure. We had no way to do it at all.

        Returns device tensors. NOTHING here may touch .cpu(), .tolist(), .item() or
        nonzero -- one of those and the accumulation is worthless.
        """
        core = self._encode_core(batch, hidden_states=hidden_states)
        has_queries = core["query_states"].shape[1] > 0
        fwd = {
            "core": core,
            "has_queries": has_queries,
            "out": None,
            "probs": None,
            "query_thresholds": None,
            "record_specs": (),
            "record_names_by_sample": [],
            "has_choice_fields": False,
            "has_attributes": False,
            "needs_intermediates": False,
        }
        if has_queries:
            record_specs = getattr(batch, "record_specs", ())
            record_names_by_sample = [
                {spec.task_name for spec in specs.values()}
                for specs in record_specs
            ]
            fwd["record_specs"] = record_specs
            fwd["record_names_by_sample"] = record_names_by_sample
            fwd["query_thresholds"] = (
                self._query_thresholds(
                    core["ext_specs"], metadata_list, threshold,
                    core["query_states"].device,
                )
                if self._has_query_threshold_overrides(
                    core["ext_specs"], metadata_list
                )
                else float(threshold)
            )
            needs_candidate_states = bool(
                getattr(self, "enable_records", False)
                and any(bool(specs) for specs in record_specs)
            )
            has_choice_fields = any(
                any(
                    fm.get("choices")
                    for fm in meta.get("field_metadata", {}).values()
                )
                for meta in metadata_list
            )
            has_attributes = any(
                bool(meta.get("entity_attribute_groups"))
                for meta in metadata_list
            )
            needs_intermediates = (
                (has_choice_fields or has_attributes)
                and isinstance(self.boundary_head, BoundaryHead)
                and "score_explicit_spans" not in self.boundary_head.__dict__
            )
            fwd["has_choice_fields"] = has_choice_fields
            fwd["has_attributes"] = has_attributes
            fwd["needs_intermediates"] = needs_intermediates
            boundary_intermediates: Optional[Dict[str, Any]] = (
                {} if needs_intermediates else None
            )
            if isinstance(self.boundary_head, BoundaryHead):
                out = self.boundary_head(
                    core["text_states"], core["text_mask"],
                    core["query_states"], core["query_mask"],
                    return_candidates=True,
                    event_queries=self._event_query_mask(batch, core["query_mask"]),
                    need_candidate_states=needs_candidate_states,
                    intermediates_out=boundary_intermediates,
                )
                if boundary_intermediates:
                    core["_boundary_intermediates"] = boundary_intermediates
            else:
                out = self.boundary_head(
                    core["text_states"], core["text_mask"],
                    core["query_states"], core["query_mask"],
                    return_candidates=True,
                    event_queries=self._event_query_mask(batch, core["query_mask"]),
                )
            fwd["out"] = out
            fwd["probs"] = torch.sigmoid(
                out.candidates.pair_logits
                / self.boundary_settings.pair_temperature
            )
        return fwd

    def _extract_from_batch(
        self,
        batch,
        threshold: float,
        metadata_list: List[Dict],
        include_confidence: bool,
        include_spans: bool,
        forward=None,
        hidden_states: Optional[List[torch.Tensor]] = None,
    ) -> List[Dict[str, Any]]:
        fwd = forward if forward is not None else self._forward_batch(
            batch, threshold, metadata_list, hidden_states)
        core = fwd["core"]
        has_queries = fwd["has_queries"]
        candidates = None
        probs = None
        grouped_candidates = None
        null_probs = None
        if has_queries:
            query_thresholds = fwd["query_thresholds"]
            out = fwd["out"]
            candidates = out.candidates
            probs = fwd["probs"]
            grouped_candidates = _group_scored_candidates(
                candidates,
                threshold=query_thresholds,
                probabilities=probs,
                count_log_rates=out.count_log_rates,
                adaptive_threshold=self.boundary_settings.adaptive_threshold,
            )
            if out.null_logits is not None:
                null_probs = torch.sigmoid(out.null_logits).float().cpu()

            if fwd["has_choice_fields"] and fwd["needs_intermediates"]:
                self._precompute_choice_probabilities(
                    batch, core, metadata_list,
                    fwd["record_specs"], fwd["record_names_by_sample"],
                )
            if (
                fwd["has_attributes"]
                and fwd["needs_intermediates"]
                and grouped_candidates is not None
                and len(batch) > 1
            ):
                self._precompute_entity_attribute_logits(
                    batch, core, metadata_list, grouped_candidates, null_probs
                )
        classification = self._classification_probabilities(batch, core)

        def decode_sample(i: int) -> Dict[str, Any]:
            sample: Dict[str, Any] = {}
            overlap_policy = self._resolved_overlap_policy(
                metadata_list[i].get("_overlap_policy")
            )
            need_coref_spans = self._should_run_in_engine_entity_coref(metadata_list[i])
            decode_spans = include_spans or need_coref_spans
            specs = core["ext_specs"][i] if has_queries else []
            layout = _layout_from_ext_specs(specs)
            offset = core["word_offsets"][i]
            start_map = batch.start_mappings[i]
            end_map = batch.end_mappings[i]
            text = batch.original_texts[i]
            text_len = len(start_map)

            joint = (
                self.boundary_settings.decode_mode == "joint"
                and candidates is not None
            )
            # Non-empty only when `event_records` is on. Whichever path owns an events
            # group, the other must not also emit it -- `sample[event_type] = ...`
            # overwrites, so a clash silently replaces multi-instance record output with
            # the single-instance mention output.
            event_owners = _event_record_owners(batch, i)
            cluster_context = None
            entities_done = False

            def _decode_entity_block() -> None:
                entity_results = self._decode_entities(
                    i,
                    core,
                    specs,
                    grouped_candidates[i] if grouped_candidates is not None else [],
                    metadata_list[i],
                    null_probs[i] if null_probs is not None else None,
                    overlap_policy,
                    offset,
                    start_map,
                    end_map,
                    text,
                    text_len,
                    include_confidence,
                    decode_spans,
                )
                if entity_results:
                    sample["entities"] = [entity_results]

            if joint:
                # The beam owns entities and relations; records come out of it via role
                # edges, so running the record head over the SAME groups would double-emit.
                sample.update(self._decode_joint(
                    batch, i, core, candidates, threshold, offset, start_map, end_map,
                    text, text_len, include_confidence, decode_spans,
                    layout, specs, metadata_list[i],
                ))
                # EVENT groups are the exception, and `event_owners` was always computed for
                # exactly this decision -- it just was not consulted here. Measured on
                # eb16-eventrecords-tr, 60 cmnee documents (probe_beam_disagreement.py): the
                # beam's role-edge path DROPPED 35 triggers and added ZERO, and was net -23
                # correct items, because with `event_records: true` events ARE records and the
                # early return meant `_decode_records` never ran for them. The decode-arms
                # null that blessed joint mode was measured with `event_records` OFF, where
                # this interaction cannot arise.
                #
                # So the record head reclaims the groups it owns, overwriting the beam's
                # output for those names only. Everything else the beam produced stands.
                if event_owners:
                    owned = {spec.task_name: spec for spec in event_owners.values()}
                    if self._inference_cluster_context_active():
                        harvest = self._decode_records(
                            batch, i, core, candidates, offset, start_map, end_map,
                            text, text_len, include_confidence, decode_spans,
                            threshold=threshold,
                            metadata=metadata_list[i],
                            overlap_policy=overlap_policy,
                        )
                        cluster_context = self._build_inference_cluster_context(
                            i, core, candidates, offset, start_map, end_map,
                            text, text_len, sample.get("entities"),
                            _record_results_to_event_block(harvest, event_owners),
                        )
                    record_results = self._decode_records(
                        batch, i, core, candidates, offset, start_map, end_map,
                        text, text_len, include_confidence, decode_spans,
                        threshold=threshold,
                        metadata=metadata_list[i],
                        overlap_policy=overlap_policy,
                        cluster_context=cluster_context,
                    )
                    # An empty record decision also supersedes the beam.
                    for name in owned:
                        sample.pop(name, None)
                    for name, instances in record_results.items():
                        owner = owned.get(name)
                        if owner is None or not instances:
                            continue
                        anchor = next(
                            (f.name for f in owner.fields if f.is_anchor), "trigger"
                        )
                        converted = _record_instances_to_events(instances, anchor)
                        if converted:
                            sample[name] = converted
                self._decode_classifications(sample, classification, i, metadata_list[i])
                self._attach_in_engine_entity_coref(
                    sample, i, core, candidates, batch, offset, start_map, end_map,
                    text, text_len, threshold, metadata_list[i], include_confidence, include_spans,
                    cluster_context=cluster_context,
                )
                return sample

            if self._inference_cluster_context_active():
                _decode_entity_block()
                entities_done = True
                harvest = self._decode_records(
                    batch, i, core, candidates, offset, start_map, end_map,
                    text, text_len, include_confidence, decode_spans,
                    threshold=threshold,
                    metadata=metadata_list[i],
                    overlap_policy=overlap_policy,
                )
                cluster_context = self._build_inference_cluster_context(
                    i, core, candidates, offset, start_map, end_map,
                    text, text_len, sample.get("entities"),
                    _record_results_to_event_block(harvest, event_owners),
                )
            record_results = self._decode_records(
                batch, i, core, candidates, offset, start_map, end_map,
                text, text_len, include_confidence, decode_spans,
                threshold=threshold,
                metadata=metadata_list[i],
                overlap_policy=overlap_policy,
                cluster_context=cluster_context,
            )
            event_owned_names = {
                spec.task_name: spec for spec in event_owners.values()
            }
            for name, instances in record_results.items():
                if not instances:
                    continue
                owner = event_owned_names.get(name)
                if owner is not None:
                    anchor = next(
                        (f.name for f in owner.fields if f.is_anchor), "trigger"
                    )
                    instances = _record_instances_to_events(instances, anchor)
                    if not instances:
                        continue
                sample[name] = instances
            record_specs = getattr(batch, "record_specs", ())
            record_names = {
                spec.task_name
                for spec in (
                    record_specs[i].values()
                    if i < len(record_specs)
                    else ()
                )
            }
            legacy_results = self._decode_legacy_structures(
                batch,
                i,
                core,
                specs,
                grouped_candidates[i] if grouped_candidates is not None else [],
                metadata_list[i],
                record_names,
                overlap_policy,
                offset,
                start_map,
                end_map,
                text,
                text_len,
                threshold,
                include_confidence,
                decode_spans,
            )
            sample.update(legacy_results)

            relation_results = self._decode_relations(
                i, core, candidates, metadata_list[i], threshold, offset,
                start_map, end_map, text, text_len, include_confidence, decode_spans,
            )
            sample.update(relation_results)

            if not entities_done:
                _decode_entity_block()

            if self.boundary_settings.adaptive_threshold:
                # Count-based top-ups must not undo an explicit event cutoff.
                for qid, spec in enumerate(specs):
                    if spec["task_type"] == "events" and spec["group_index"] not in event_owners:
                        cutoff = _event_query_cutoff(metadata_list[i], spec)
                        if cutoff is not None:
                            grouped_candidates[i][qid] = [
                                c for c in grouped_candidates[i][qid] if c[0] >= cutoff
                            ]
            event_results = self._decode_events(
                specs, i, grouped_candidates, null_probs, overlap_policy,
                offset, start_map, end_map, text, text_len,
                include_confidence, decode_spans,
                skip_group_indices=set(event_owners),
            )
            for event_type, instances in event_results.items():
                sample[event_type] = instances

            self._decode_classifications(sample, classification, i, metadata_list[i])
            self._attach_in_engine_entity_coref(
                sample, i, core, candidates, batch, offset, start_map, end_map,
                text, text_len, threshold, metadata_list[i], include_confidence, include_spans,
                cluster_context=cluster_context,
            )

            return sample

        results: List[Dict[str, Any]] = []
        for i in range(len(batch)):
            try:
                _s = decode_sample(i)
                self._apply_typed_role(_s)
                results.append(_s)
            except Exception:
                logger.exception("extraction failed for sample %d", i)
                if getattr(self, "strict_extraction", True):
                    raise
                results.append({})

        return results

    def _query_spans(
        self,
        qid: int,
        sample_index: int,
        grouped_candidates,
        null_probs,
        overlap_policy,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
    ) -> Optional[List[Tuple[str, float, int, int]]]:
        """Resolve one extractive query's candidates to character-anchored spans.

        Returns ``None`` when the query abstains, which the caller distinguishes
        from "decoded, found nothing" (an empty list).
        """
        if (
            null_probs is not None
            and float(null_probs[sample_index, qid])
            > self.boundary_settings.abstention_threshold
        ):
            return None
        spans: List[Tuple[str, float, int, int]] = []
        for p, s, e in _resolve_spans(grouped_candidates[sample_index][qid], overlap_policy):
            ts, te = s - offset, e - offset
            if ts < 0 or te > text_len or te <= ts:
                continue
            char_start, char_end = token_boundaries_to_character_offsets(
                ts, te, start_map, end_map
            )
            surface = text[char_start:char_end].strip()
            if surface:
                spans.append((surface, p, char_start, char_end))
        return spans

    def _decode_events(
        self,
        specs: List[Dict[str, Any]],
        sample_index: int,
        grouped_candidates,
        null_probs,
        overlap_policy,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        include_confidence: bool,
        include_spans: bool,
        skip_group_indices: Optional[set] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Assemble events from their ``[V]`` mention queries.

        ``skip_group_indices`` names event groups the RECORD head owns (``event_records``
        on). Those must not be assembled here as well: ``sample[event_type] = ...``
        overwrites, so emitting both would silently replace multi-instance record output
        with the single-instance mention output -- the Tier 2 change would read as a
        no-op.

        Events are supervised as MENTIONS -- one extractive query per trigger and
        per role -- NOT as record instances: an events schema never produces
        ``record_metadata``, so ``compile_record_specs`` returns ``{}`` and the
        record head is inert for them (verified in training collation, not just
        inference). Before this, event queries were skipped here on the assumption
        the record head would decode them, so the trigger/role spans the model
        genuinely learned were never emitted and every event metric read 0.0 at
        every threshold -- including 0.01.

        Shape mirrors the span engine's ``_extract_events``:
        ``{event_type: [{"triggers": [...], "arguments": [{"role", "entity"}]}]}``.
        Field 0 of a group is the trigger (as in the span engine, which reads
        ``scores[0]``); the rest are roles. A group with no trigger span is
        dropped, matching the span engine, since gold arguments are keyed by
        their trigger.

        One instance per event type: the mention path carries no instance
        dimension, so multi-instance separation needs the record head.
        """
        skip = skip_group_indices or set()
        groups: "OrderedDict[str, List[Tuple[int, Dict[str, Any]]]]" = OrderedDict()
        for qid, spec in enumerate(specs):
            if spec["task_type"] == "events" and spec["group_index"] not in skip:
                groups.setdefault(spec["task_name"], []).append((qid, spec))

        out: Dict[str, List[Dict[str, Any]]] = {}
        for event_type, entries in groups.items():
            triggers: List[Any] = []
            arguments: List[Dict[str, Any]] = []
            for qid, spec in sorted(entries, key=lambda e: e[1]["field_index"]):
                spans = self._query_spans(
                    qid, sample_index, grouped_candidates, null_probs,
                    overlap_policy, offset, start_map, end_map, text, text_len,
                )
                if not spans:
                    continue
                formatted = self._format_spans(
                    spans, include_confidence, include_spans, already_finalized=True
                )
                if spec["field_index"] == 0:
                    triggers.extend(formatted)
                else:
                    arguments.extend(
                        {"role": spec["field_name"], "entity": value}
                        for value in formatted
                    )
            if triggers:
                out[event_type] = [{"triggers": triggers, "arguments": arguments}]
        return out

    def _classification_probabilities(self, batch, core: Dict[str, Any]):
        """Every sample's classification probabilities, copied to CPU in one transfer.

        Returns ``(records, values)``: per sample, ``(task_name, config, start, count)`` slices of
        the flat CPU tensor ``values``.
        """
        records: List[List[Tuple[str, Dict[str, Any], int, int]]] = [[] for _ in range(len(batch))]
        values, offset = [], 0
        for sample_index, specs in enumerate(core["cls_specs"]):
            schema = batch.original_schemas[sample_index]
            for cls in specs:
                computed = self._compute_classification_probabilities(
                    schema, cls["group_embs"], cls["schema_tokens"],
                    temperature=self.boundary_settings.classification_temperature,
                )
                if computed is None:
                    continue
                task_name, config, probabilities = computed
                records[sample_index].append((task_name, config, offset, probabilities.numel()))
                values.append(probabilities.reshape(-1))
                offset += probabilities.numel()
        return records, torch.cat(values).cpu() if values else torch.empty(0)

    def _decode_classifications(
        self,
        sample: Dict[str, Any],
        classification,
        sample_index: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add this sample's classification results in place."""
        records, values = classification
        per_head_cls = ((metadata or {}).get("_per_head_thresholds") or {}).get(
            "classification"
        )
        for task_name, config, start, count in records[sample_index]:
            self._decode_classification_probabilities(
                sample,
                task_name,
                config,
                values[start:start + count],
                per_head_threshold=per_head_cls,
            )

    def _relation_pairs_and_logits(
        self,
        sample_index: int,
        core: Dict[str, Any],
        candidates,
        layout: QueryLayout,
    ):
        """Propose typed relation pairs for one sample and score them.

        Returns ``(pairs, logits)`` with *raw* logits — each caller applies its own
        temperature. Shared by the greedy and joint decode paths. Passing the real
        ``layout`` types the pair endpoint keys by `role_name`.
        """
        rel_specs = core["rel_specs"][sample_index]
        sample_candidates = self._single_sample_candidates(candidates, sample_index)
        pairs = self.relation_pair_generator.generate(
            sample_candidates,
            [layout],
            [entry["spec"] for entry in rel_specs],
        )
        if not len(pairs):
            return pairs, None
        query_states = torch.stack(
            [entry["query_state"] for entry in rel_specs]
        ).unsqueeze(0)
        logits = self.relation_scorer(
            core["text_states"][sample_index:sample_index + 1],
            query_states,
            sample_candidates,
            pairs,
        )
        return pairs, logits.detach()

    def _token_span_to_char(
        self, start: int, end: int, offset: int, start_map, end_map,
        text: str, text_len: int,
    ):
        """Token span in the pre-offset frame -> ``(surface, char_start, char_end)``.

        Returns ``None`` when the span falls outside the chunk or is empty after
        stripping — the same guard the greedy decode applies.
        """
        ts, te = start - offset, end - offset
        if not (0 <= ts < te <= text_len):
            return None
        c0, c1 = token_boundaries_to_character_offsets(ts, te, start_map, end_map)
        surface = text[c0:c1].strip()
        return (surface, c0, c1) if surface else None

    def _typed_role_constraints(self):
        """OPTION 2: a `TypedRole` per (event_type, role) in the configured map.

        Built once and cached. `role_type_map` unset emits nothing, so the default decode is
        bit-identical -- the A/B turns this on by pointing at the map.
        """
        path = getattr(self.boundary_settings, "role_type_map", None)
        if not path:
            return ()
        cached = getattr(self, "_typed_role_cache", None)
        if cached is None:
            import json as _json
            from pathlib import Path as _Path
            from gliner2.joint_ie.constraints import TypedRole
            blob = _json.loads(_Path(path).read_text(encoding="utf-8"))
            table = blob.get("role_types", blob)
            cached = tuple(
                TypedRole(event_type=str(et), role=str(role), allowed_types=tuple(types))
                for et, roles in table.items() for role, types in (roles or {}).items()
            )
            self._typed_role_cache = cached
            logger.info("[typed-role] %d constraints over %d event types from %s",
                        len(cached), len(table), path)
        return cached

    def _apply_typed_role(self, sample: Dict[str, Any]) -> None:
        """OPTION 2 at the point events are ACTUALLY emitted.

        `_decode_joint` emits TypedRole into the beam, but with `event_records: true` the
        record head reclaims event groups and OVERWRITES the beam's events (see the reclaim
        block above). So a constraint applied only in the beam refuses real edges and cannot
        touch the output -- measured 2026-09-20: 918 refusals, output identical to the digit.
        This runs on the FINISHED sample, after either decode path, which is why it is one
        call site rather than three.

        It can only REMOVE an argument, never substitute a better filler -- the record head
        is greedy, so there is no alternative assignment to re-route to. Read any gain as a
        precision filter, and expect recall to pay for it.

        A filler no entity query typed is KEPT (`require_typed` is False by default): the
        model proposed no type, so there is no evidence to refuse it on.
        """
        cons = self._typed_role_constraints()
        if not cons:
            return
        by_key = {(c.event_type, c.role): c for c in cons}
        # SHAPE, measured not assumed: internally `sample["entities"]` is a LIST wrapping one
        # `{entity_type: [values]}` dict (engine.py:391, 805) -- it is the FORMATTED output
        # that is a bare dict. Reading it as a dict here raised
        # `AttributeError: 'list' object has no attribute 'items'` on the first real sample.
        # Values are strings, or dicts carrying "text" when include_spans is on.
        blocks = sample.get("entities") or []
        if isinstance(blocks, dict):
            blocks = [blocks]
        surfaces: Dict[str, set] = {}
        for block in blocks:
            if not isinstance(block, dict):
                continue
            for etype, vals in block.items():
                for v in (vals if isinstance(vals, list) else [vals]):
                    text = v.get("text") if isinstance(v, dict) else v
                    if isinstance(text, str) and text.strip():
                        surfaces.setdefault(text.strip(), set()).add(str(etype))
        from gliner2.joint_ie.constraints import _TYPED_ROLE_DROPS
        for name, instances in list(sample.items()):
            if not isinstance(instances, list):
                continue
            for inst in instances:
                if not (isinstance(inst, dict) and isinstance(inst.get("arguments"), list)):
                    continue
                kept = []
                for arg in inst["arguments"]:
                    role = arg.get("role") if isinstance(arg, dict) else None
                    filler = arg.get("entity") if isinstance(arg, dict) else None
                    c = by_key.get((str(name), str(role)))
                    types = surfaces.get(str(filler).strip()) if filler else None
                    if c is None or not types or (types & set(c.allowed_types)):
                        kept.append(arg)
                    else:
                        _TYPED_ROLE_DROPS[(c.event_type, c.role)] += 1
                inst["arguments"] = kept

    def _decode_joint(
        self,
        batch,
        sample_index: int,
        core: Dict[str, Any],
        candidates,
        threshold: float,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        include_confidence: bool,
        include_spans: bool,
        layout: QueryLayout,
        specs: List[Dict[str, Any]],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Decode one sample with the joint_ie typed-constraint beam.

        Entities and relations are selected *together* over the boundary candidate
        scores rather than per query, so a relation survives only with both of its
        endpoints. Mentions and relation endpoints are typed from the same
        ``layout``, so edges reference mention nodes by construction.

        Returns the same output shape as the greedy path. Note that adaptive
        thresholding and null-abstention remain greedy-only.
        """
        from gliner2.joint_ie.candidate_scores import (
            boundary_record_groups_to_role_edges,
            boundary_record_instance_nodes,
            joint_decode,
        )
        from gliner2.joint_ie.constraints import TypedEndpoints

        pairs, logits = self._relation_pairs_and_logits(
            sample_index, core, candidates, layout
        )
        if logits is None:
            logits = []
        # Qualified per query, not by bare field name: two relation types sharing the
        # Standard Format's head/tail would otherwise key the same span identically and
        # JointProblem would reject the problem. `relations.py::_query_type` qualifies the
        # pair endpoint keys the same way, so edges keep resolving to these nodes.
        query_types = [
            qualified_query_type(q, spec["field_name"]) for q, spec in enumerate(specs)
        ]
        groups = self._record_groups(batch, sample_index, core, candidates)
        # Mirror decode_group's instance gate exactly: it passes
        # object_threshold=record_anchor_threshold for BOTH modes, so one threshold
        # covers natural and anchorless. Without this the joint arm has no existence
        # gate and emits events greedy would reject (JOINT_IE_SCALING decision D).
        gate = dict(
            instance_threshold=self.boundary_settings.record_anchor_threshold,
            temperature=self.boundary_settings.record_temperature,
        )
        role_edges = boundary_record_groups_to_role_edges(groups, query_types, **gate)
        instance_nodes = boundary_record_instance_nodes(groups, query_types, **gate)
        constraints = [
            # Qualified for the same reason, and this is where it bites hardest: with bare
            # role names every relation's constraint is ("head",)/("tail",), so the
            # endpoint typing is vacuous across relation types and constrains nothing.
            TypedEndpoints(
                entry["spec"].relation_type,
                tuple(qualified_query_type(q, layout.query(q).role_name)
                      for q in entry["spec"].head_query_ids),
                tuple(qualified_query_type(q, layout.query(q).role_name)
                      for q in entry["spec"].tail_query_ids),
            )
            for entry in core["rel_specs"][sample_index]
        ]
        metadata = metadata or {}
        relation_metadata = metadata.get("relation_metadata", {})
        relation_aliases = {
            f"{name}: {description}": name
            for name, description in metadata.get("relation_descriptions", {}).items()
            if description
        }
        rel_default_thr = (metadata.get("_per_head_thresholds") or {}).get(
            "relation", threshold
        )
        relation_thresholds: Dict[str, Optional[float]] = {}
        for entry in core["rel_specs"][sample_index]:
            raw_type = entry["spec"].relation_type
            canonical = relation_aliases.get(raw_type, raw_type)
            override = relation_metadata.get(canonical, {}).get("threshold")
            relation_thresholds[raw_type] = (
                override if override is not None else rel_default_thr
            )

        owned = {entry.spec.task_index for entry in groups if entry.spec.task_type == "events"}
        query_thresholds = {
            q: cutoff for q, spec in enumerate(specs)
            if spec["task_type"] == "events" and spec["group_index"] not in owned
            and (cutoff := _event_query_cutoff(metadata, spec)) is not None
        }
        constraints.extend(self._typed_role_constraints())
        solution = joint_decode(
            candidates,
            query_types,
            pairs,
            logits,
            constraints=constraints,
            sample_index=sample_index,
            text=text,
            mention_threshold=threshold,
            beam_width=self.boundary_settings.joint_beam_width,
            pair_temperature=self.boundary_settings.pair_temperature,
            relation_temperature=self.boundary_settings.relation_temperature,
            extra_edges=role_edges,
            extra_nodes=instance_nodes,
            # Without this the joint arm ignores --threshold for edge selection: node
            # admission followed `threshold` but every utility stayed centered on 0.5,
            # so recall was pinned (measured: 0.1498 at 0.5 -> 0.1591 at 0.1, while the
            # greedy arm moved 0.0461 -> 0.4134 over the same range).
            decision_threshold=rel_default_thr,
            relation_thresholds=relation_thresholds,
            query_thresholds=query_thresholds,
        )
        _note_typed_role_refusals()

        sample: Dict[str, Any] = {}
        # Relation head/tail-role queries are mentions too; only entity queries
        # belong in the entities section.
        # Keyed by the qualified type the nodes actually carry; unqualified for display.
        entity_results: "OrderedDict[str, List]" = OrderedDict(
            (query_types[q], [])
            for q, spec in enumerate(specs) if spec["task_type"] == "entities"
        )
        entity_types = set(entity_results)
        # Event queries are mentions too. Their candidates were already handed to
        # `joint_decode` (query_types covers every spec), so the beam has been selecting
        # them all along -- they were simply never collected, and `_decode_events` sits
        # after the `if joint: ... continue` in `decode`, so joint mode emitted no events
        # at all. That is the same failure `_decode_events` was written to fix on the
        # greedy side, where it read 0.0 at every threshold.
        event_spans: Dict[str, List[Any]] = {
            query_types[q]: []
            for q, spec in enumerate(specs) if spec["task_type"] == "events"
        }
        chars: Dict[Any, Tuple[str, int, int]] = {}
        for node in solution.nodes:
            span = self._token_span_to_char(
                node.start, node.end, offset, start_map, end_map, text, text_len
            )
            if span is None:
                continue
            chars[node.candidate_id] = span
            if node.entity_type in entity_types:
                entity_results[node.entity_type].append(
                    (span[0], node.probability, span[1], span[2])
                )
            elif node.entity_type in event_spans:
                event_spans[node.entity_type].append(
                    (span[0], node.probability, span[1], span[2])
                )

        formatted = OrderedDict(
            (display_query_type(name), self._format_spans(
                spans, include_confidence, include_spans, already_finalized=True
            ))
            for name, spans in entity_results.items()
        )
        if formatted:
            sample["entities"] = [formatted]

        for edge in solution.edges:
            if "::" in edge.relation_type:
                continue  # a record role edge, emitted as a record below
            head, tail = chars.get(edge.head), chars.get(edge.tail)
            if head is None or tail is None:
                continue
            relation_type = relation_aliases.get(edge.relation_type, edge.relation_type)
            sample.setdefault(relation_type, []).append(
                _relation_value(
                    head, tail, edge.head_probability,
                    include_confidence, include_spans,
                )
            )

        sample.update(self._format_joint_records(
            groups, solution, query_types, offset, start_map, end_map,
            text, text_len, include_confidence, include_spans,
        ))
        # Same ownership rule as greedy: whichever path owns an events group, the other
        # must not emit it. `groups` here are the compiled record specs, so an events
        # group present there is record-owned and was just emitted above -- field-keyed,
        # so it also needs the shape rewrite.
        for entry in groups:
            spec = entry.spec
            if getattr(spec, "task_type", None) != "events":
                continue
            instances = sample.get(spec.task_name)
            if not instances:
                continue
            anchor = next((f.name for f in spec.fields if f.is_anchor), "trigger")
            rewritten = _record_instances_to_events(instances, anchor)
            if rewritten:
                sample[spec.task_name] = rewritten
            else:
                sample.pop(spec.task_name, None)
        sample.update(self._format_joint_events(
            specs, query_types, event_spans, include_confidence, include_spans,
            skip_group_indices=owned,
        ))
        return sample

    def _format_joint_events(
        self, specs: List[Dict[str, Any]], query_types: List[str],
        event_spans: Dict[str, List[Any]],
        include_confidence: bool, include_spans: bool,
        skip_group_indices: Optional[set] = None,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Assemble events from the mentions the BEAM selected, not per-query thresholds.

        Shape mirrors :meth:`_decode_events` exactly -- ``{event_type: [{"triggers": [...],
        "arguments": [{"role", "entity"}]}]}`` -- so the two decode modes stay comparable
        and the event metrics read the same structure either way. Field 0 of a group is the
        trigger, and a group with no trigger is dropped, both as in the greedy path.

        The difference from greedy is the selection, which is the point of the joint arm:
        these spans survived the beam's constrained selection rather than an independent
        per-query threshold.

        One instance per event type, same limitation as the greedy path: the mention axis
        carries no instance dimension, so multi-instance separation still needs the record
        head. Events compile no record specs (``RECORD_TASK_TYPES`` is
        ``("json_structures",)``), which is a training-time property -- an events schema
        never emits ``record_metadata`` -- so that is a separate change, not a decode fix.
        """
        skip = skip_group_indices or set()
        groups: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
        for q, spec in enumerate(specs):
            if spec["task_type"] == "events" and spec["group_index"] not in skip:
                groups.setdefault(spec["task_name"], []).append((query_types[q], spec))

        out: Dict[str, List[Dict[str, Any]]] = {}
        for event_type, entries in groups.items():
            triggers: List[Any] = []
            arguments: List[Dict[str, Any]] = []
            for qtype, spec in sorted(entries, key=lambda e: e[1]["field_index"]):
                spans = event_spans.get(qtype) or []
                if not spans:
                    continue
                formatted = self._format_spans(
                    spans, include_confidence, include_spans, already_finalized=True
                )
                if spec["field_index"] == 0:
                    triggers.extend(formatted)
                else:
                    arguments.extend(
                        {"role": spec["field_name"], "entity": value}
                        for value in formatted
                    )
            if triggers:
                out[event_type] = [{"triggers": triggers, "arguments": arguments}]
        return out

    def _format_joint_records(
        self, groups, solution, query_types: List[str], offset: int,
        start_map, end_map, text: str, text_len: int,
        include_confidence: bool, include_spans: bool,
    ) -> Dict[str, Any]:
        """Rebuild record instances from the solution's role edges (§3b).

        Role edges carry ``hypothesis`` = the trigger node key, so grouping by it
        reconstitutes instances.

        THIS USED TO CLAIM "output matches the greedy record shape exactly, so the eval
        harness runs both arms unchanged". IT DOES NOT, and believing it cost a day: the
        two paths disagree on CARDINALITY, so greedy emits {"text": ...} for a
        ``dtype: str`` field and this path emits [{"text": ...}]. The scorer dropped the
        list form in silence, which read as "joint decode destroys structures"
        (0.1208 -> 0.0343). The scorer now reads both; the divergence itself is still
        open -- see ``_format_record_field`` for the measurement.
        """
        by_task: Dict[str, Dict[Any, Dict[str, List]]] = {}
        for edge in solution.edges:
            task, sep, role = edge.relation_type.partition("::")
            if not sep:
                continue
            instances = by_task.setdefault(task, {}).setdefault(edge.hypothesis, {})
            instances.setdefault(role, []).append((edge.tail[1], edge.tail[2]))

        out: Dict[str, Any] = {}
        for group in groups:
            spec = group.spec
            found = by_task.get(spec.task_name)
            if not found:
                continue
            instances = []
            for trigger, roles in found.items():
                inst: "OrderedDict[str, Any]" = OrderedDict()
                for fspec in spec.fields:
                    role = _query_type_name(query_types, fspec.query_id)
                    spans = [(trigger[1], trigger[2])] if fspec.is_anchor \
                        else roles.get(role, [])
                    value = self._format_record_field(
                        spans, fspec.cardinality.is_scalar, offset, start_map,
                        end_map, text, text_len, include_confidence, include_spans,
                    )
                    if not fspec.cardinality.is_scalar and value is None:
                        value = []
                    inst[fspec.name] = value
                if any(v is not None and v != [] for v in inst.values()):
                    instances.append(inst)
            if instances:
                out[spec.task_name] = instances
        return out

    def _format_record_field(
        self, spans, is_scalar: bool, offset: int, start_map, end_map,
        text: str, text_len: int, include_confidence: bool, include_spans: bool,
    ):
        """Format one record field's token spans. JOINT PATH ONLY.

        Scalar -> str/dict/None, list -> the standard span list.

        This used to claim it was "shared by the greedy and joint paths". It is not:
        there is one call site, in `_format_joint_records`. The greedy path formats
        independently in `records.py::decode_group`, which is why the two arms emit
        different shapes AND different confidences (this returns a hardcoded 1.0).

        THE TWO PATHS ALSO DISAGREE ON CARDINALITY, which is the upstream cause. For a
        schema field declared `dtype: str`, greedy compiles `is_scalar=True` and emits
        {"text": ...}; the joint path compiles every NON-ANCHOR field `is_scalar=False`
        and emits [{"text": ...}]. Measured 2026-09-07 on one document: anchor
        `ticket_id` scalar in both, `date`/`reporter`/`issue_type`/`priority` scalar in
        greedy and list in joint. Greedy is right -- a `dtype: str` field is scalar.

        `_pred_structure_set` now tolerates both shapes, so scoring is no longer affected,
        but the cardinality divergence itself is unfixed and is a real contract defect.
        """
        formatted: List[Tuple[str, float, int, int]] = []
        for (ts_raw, te_raw) in spans:
            span = self._token_span_to_char(
                ts_raw, te_raw, offset, start_map, end_map, text, text_len
            )
            if span is not None:
                formatted.append((span[0], 1.0, span[1], span[2]))
        if is_scalar:
            if not formatted:
                return None
            s, conf, cs, ce = formatted[0]
            if include_spans and include_confidence:
                return {"text": s, "confidence": conf, "start": cs, "end": ce}
            if include_spans:
                return {"text": s, "start": cs, "end": ce}
            if include_confidence:
                return {"text": s, "confidence": conf}
            return s
        return self._format_spans(
            formatted, include_confidence, include_spans, already_finalized=True
        )

    def _record_groups(self, batch, sample_index: int, core: Dict[str, Any], candidates):
        """Raw ``RecordGroupOutput``s for one sample (each carries its own ``spec``).

        The pre-greedy record lattice, shared by the greedy record decode and the
        joint path -- the `_relation_pairs_and_logits` analogue. Feeding the joint
        path from `decode_group` output instead would only re-rank greedy decisions.
        """
        if not getattr(self, "enable_records", False):
            return []
        if candidates is None or candidates.candidate_states is None:
            return []
        record_specs = getattr(batch, "record_specs", ())
        if sample_index >= len(record_specs) or not record_specs[sample_index]:
            return []
        query_states_i = core["query_states"][sample_index]
        fg_kwargs: Dict[str, Any] = {}
        if (
            (
                getattr(self.record_decoder, "seed_roles_from_entities", False)
                or getattr(self.record_decoder, "role_entity_compat", None) is not None
            )
            and hasattr(self.record_decoder, "prepare_entity_role_cache")
        ):
            from gliner2.models.boundary.records import extract_entity_query_ids
            ent_qids = extract_entity_query_ids(batch, sample_index)
            if ent_qids:
                ent_doc_offset = (
                    core["word_offsets"][sample_index]
                    if "word_offsets" in core and sample_index < len(core["word_offsets"])
                    else 0
                )
                ent_cache = self.record_decoder.prepare_entity_role_cache(
                    query_states_i, candidates, sample_index, ent_qids, doc_offset=ent_doc_offset
                )
                if ent_cache is not None:
                    fg_kwargs["entity_role_cache"] = ent_cache
        return [
            (
                self.record_decoder.forward_group(
                    spec, query_states_i, candidates, sample_index, **fg_kwargs
                )
                if fg_kwargs
                else self.record_decoder.forward_group(
                    spec, query_states_i, candidates, sample_index
                )
            )
            for spec in record_specs[sample_index].values()
        ]

    _TASK_TO_HEAD = {
        "entities": "entity",
        "relations": "relation",
        "events": "event",
        "json_structures": "structure",
        "classifications": "classification",
    }

    @staticmethod
    def _has_query_threshold_overrides(
        specs_by_sample: List[List[Dict[str, Any]]],
        metadata_list: List[Dict[str, Any]],
    ) -> bool:
        """Return True iff any query has a per-head or schema-level threshold override."""
        for sample_index, specs in enumerate(specs_by_sample):
            metadata = metadata_list[sample_index]
            if metadata.get("_per_head_thresholds"):
                return True
            ent_meta = metadata.get("entity_metadata")
            fld_meta = metadata.get("field_metadata")
            if not ent_meta and not fld_meta and not metadata.get("event_metadata"):
                continue
            for spec in specs:
                task_type = spec["task_type"]
                if task_type == "events" and _event_query_cutoff(metadata, spec) is not None:
                    return True
                if task_type == "entities" and ent_meta:
                    if ent_meta.get(spec["field_name"], {}).get("threshold") is not None:
                        return True
                elif task_type == "json_structures" and fld_meta:
                    if (
                        fld_meta.get(
                            f'{spec["task_name"]}.{spec["field_name"]}', {}
                        ).get("threshold")
                        is not None
                    ):
                        return True
        return False

    @staticmethod
    def _query_thresholds(
        specs_by_sample: List[List[Dict[str, Any]]],
        metadata_list: List[Dict[str, Any]],
        default: float,
        device: torch.device,
    ) -> torch.Tensor:
        """Build per-query extraction thresholds from schema metadata."""
        max_queries = max((len(specs) for specs in specs_by_sample), default=0)
        default_f = float(default)
        rows = [[default_f] * max_queries for _ in range(len(specs_by_sample))]
        for sample_index, specs in enumerate(specs_by_sample):
            metadata = metadata_list[sample_index]
            per_head = metadata.get("_per_head_thresholds") or {}
            ent_meta = metadata.get("entity_metadata", {})
            fld_meta = metadata.get("field_metadata", {})
            row = rows[sample_index]
            for query_id, spec in enumerate(specs):
                head_key = BoundaryExtractor._TASK_TO_HEAD.get(spec["task_type"])
                base_thr = per_head.get(head_key, default)
                configured = None
                if spec["task_type"] == "events":
                    configured = _event_query_cutoff(metadata, spec)
                elif spec["task_type"] == "entities":
                    configured = ent_meta.get(
                        spec["field_name"], {}
                    ).get("threshold")
                elif spec["task_type"] == "json_structures":
                    configured = fld_meta.get(
                        f'{spec["task_name"]}.{spec["field_name"]}', {}
                    ).get("threshold")
                if configured is not None:
                    row[query_id] = float(configured)
                elif base_thr != default:
                    row[query_id] = float(base_thr)
        return torch.tensor(rows, dtype=torch.float32, device=device)

    def _decode_entity_items(
        self,
        specs: List[Dict[str, Any]],
        grouped_candidates: List[List[Tuple[float, int, int]]],
        metadata: Dict[str, Any],
        null_probabilities: Optional[torch.Tensor],
        overlap_policy: str,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
    ) -> Tuple[
        "OrderedDict[str, List[Dict[str, Any]]]",
        Dict[str, str],
        Dict[int, Tuple[int, int]],
    ]:
        attribute_labels = metadata.get("entity_attribute_labels", set())
        by_name = {
            spec["field_name"]: (query_id, spec)
            for query_id, spec in enumerate(specs)
            if (
                spec["task_type"] == "entities"
                and spec["field_name"] not in attribute_labels
            )
        }
        declared_order = list(metadata.get("entity_order", ()))
        names = [
            *[name for name in declared_order if name in by_name],
            *[name for name in by_name if name not in declared_order],
        ]
        decoded: "OrderedDict[str, List[Dict[str, Any]]]" = OrderedDict()
        dtypes: Dict[str, str] = {}
        token_coordinates: Dict[int, Tuple[int, int]] = {}
        for name in names:
            query_id, _ = by_name[name]
            entity_metadata = metadata.get("entity_metadata", {}).get(name, {})
            dtype = entity_metadata.get("dtype", "list")
            dtypes[name] = dtype
            abstained = (
                null_probabilities is not None
                and float(null_probabilities[query_id])
                > self.boundary_settings.abstention_threshold
            )
            scored = (
                []
                if abstained or query_id >= len(grouped_candidates)
                else grouped_candidates[query_id]
            )
            validators = entity_metadata.get("validators", ())
            items: List[Dict[str, Any]] = []
            for probability, start, end in _resolve_spans(
                scored, overlap_policy
            ):
                token_start, token_end = start - offset, end - offset
                if not (
                    0 <= token_start < token_end <= text_len
                ):
                    continue
                char_start, char_end = token_boundaries_to_character_offsets(
                    token_start, token_end, start_map, end_map
                )
                surface = text[char_start:char_end].strip()
                if not surface or (
                    validators
                    and not all(validator.validate(surface) for validator in validators)
                ):
                    continue
                item = {
                    "text": surface,
                    "confidence": probability,
                    "start": char_start,
                    "end": char_end,
                }
                items.append(item)
                token_coordinates[id(item)] = (start, end)
            decoded[name] = items
        return decoded, dtypes, token_coordinates

    def _precompute_entity_attribute_logits(
        self,
        batch,
        core: Dict[str, Any],
        metadata_list: List[Dict[str, Any]],
        grouped_candidates: List[List[List[Tuple[float, int, int]]]],
        null_probs: Optional[torch.Tensor],
    ) -> None:
        """Batch entity-attribute explicit-span scoring across all samples into one GPU call."""
        decoded_cache: Dict[int, Tuple[Any, Any, Any]] = {}
        requests: List[Tuple[int, List[Tuple[str, int]], List[Tuple[int, int]]]] = []

        for sample_index in range(len(batch)):
            metadata = metadata_list[sample_index]
            groups = metadata.get("entity_attribute_groups")
            if not groups:
                continue
            specs = core["ext_specs"][sample_index]
            overlap_policy = self._resolved_overlap_policy(
                metadata.get("_overlap_policy")
            )
            offset = core["word_offsets"][sample_index]
            start_map = batch.start_mappings[sample_index]
            end_map = batch.end_mappings[sample_index]
            text = batch.original_texts[sample_index]
            text_len = len(start_map)
            decoded, dtypes, token_coordinates = self._decode_entity_items(
                specs,
                grouped_candidates[sample_index],
                metadata,
                null_probs[sample_index] if null_probs is not None else None,
                overlap_policy,
                offset,
                start_map,
                end_map,
                text,
                text_len,
            )
            decoded_cache[sample_index] = (decoded, dtypes, token_coordinates)

            prompt_labels = metadata.get("entity_attribute_prompt_labels", {})
            query_by_name = {
                spec["field_name"]: query_id
                for query_id, spec in enumerate(specs)
                if spec["task_type"] == "entities"
            }
            attribute_rows: List[Tuple[str, int]] = []
            for group in groups.values():
                for label in group.labels:
                    prompt = prompt_labels.get(label, label)
                    query_id = query_by_name.get(prompt)
                    if query_id is not None:
                        attribute_rows.append((label, query_id))
            attribute_rows = list(dict.fromkeys(attribute_rows))
            if not attribute_rows:
                continue
            unique_pairs = list(
                dict.fromkeys(
                    token_coordinates[id(item)]
                    for items in decoded.values()
                    for item in items
                )
            )
            if not unique_pairs:
                continue
            requests.append((sample_index, attribute_rows, unique_pairs))

        core["_decoded_entities"] = decoded_cache
        if not requests:
            return

        device = core["query_states"].device
        num_req = len(requests)
        max_q = max(len(r[1]) for r in requests)
        max_c = max(len(r[2]) for r in requests)
        sample_ids_list = [r[0] for r in requests]
        is_identity = (
            num_req == len(batch)
            and all(sid == idx for idx, sid in enumerate(sample_ids_list))
        )
        sample_ids = torch.tensor(sample_ids_list, dtype=torch.long, device=device)

        q_rows = []
        q_mask_rows = []
        pair_rows = []
        c_mask_rows = []
        for _, attr_rows, uniq_pairs in requests:
            q_ids = [qid for _, qid in attr_rows]
            q_pad = max_q - len(q_ids)
            q_rows.append(q_ids + [0] * q_pad)
            q_mask_rows.append([True] * len(q_ids) + [False] * q_pad)

            pairs = [[s, e] for s, e in uniq_pairs]
            c_pad = max_c - len(pairs)
            pair_rows.append(pairs + [[0, 0]] * c_pad)
            c_mask_rows.append([True] * len(pairs) + [False] * c_pad)

        query_ids_2d = torch.tensor(q_rows, dtype=torch.long, device=device)
        q_valid_2d = torch.tensor(q_mask_rows, dtype=torch.bool, device=device)
        pair_tensor = torch.tensor(pair_rows, dtype=torch.long, device=device)
        c_valid_2d = torch.tensor(c_mask_rows, dtype=torch.bool, device=device)

        # Expanded along Q so stride(1) == 0 -> hits shared direct fast path
        indices = pair_tensor.unsqueeze(1).expand(num_req, max_q, max_c, 2)
        valid_mask = q_valid_2d.unsqueeze(-1) & c_valid_2d.unsqueeze(1)

        s_col = sample_ids.unsqueeze(1)
        req_text_states = (
            core["text_states"]
            if is_identity
            else core["text_states"].index_select(0, sample_ids)
        )
        req_text_mask = (
            core["text_mask"]
            if is_identity
            else core["text_mask"].index_select(0, sample_ids)
        )
        req_query_states = core["query_states"][s_col, query_ids_2d]
        req_query_mask = core["query_mask"][s_col, query_ids_2d] & q_valid_2d

        intermediates = core.get("_boundary_intermediates")
        req_enc = None
        req_marg = None
        req_cp = None
        if intermediates is not None:
            enc = intermediates["encoding"]
            marg = intermediates["marginals"]
            cp = intermediates.get("content_prefix")
            if is_identity:
                req_enc = enc
                req_cp = cp
            else:
                req_enc = BoundaryEncoding(
                    states=enc.states.index_select(0, sample_ids),
                    mask=enc.mask.index_select(0, sample_ids),
                )
                req_cp = (
                    (
                        cp[0].index_select(0, sample_ids),
                        cp[1].index_select(0, sample_ids)
                        if cp[1] is not None
                        else None,
                    )
                    if cp is not None
                    else None
                )
            req_marg = BoundaryMarginals(
                start_logits=marg.start_logits[s_col, query_ids_2d],
                end_logits=marg.end_logits[s_col, query_ids_2d],
                inside_logits=marg.inside_logits[s_col, query_ids_2d],
                inside_prefix=marg.inside_prefix[s_col, query_ids_2d],
                inside_prefix_mean=marg.inside_prefix_mean[s_col, query_ids_2d],
            )

        logits = self.boundary_head.score_explicit_spans(
            req_text_states,
            req_text_mask,
            req_query_states,
            req_query_mask,
            indices,
            valid_mask=valid_mask,
            encoding=req_enc,
            marginals=req_marg,
            content_prefix=req_cp,
        )
        logits_cpu = (
            logits / self.boundary_settings.pair_temperature
        ).float().cpu()
        attr_cache: Dict[
            Tuple[int, Tuple[Tuple[str, int], ...], Tuple[Tuple[int, int], ...]],
            torch.Tensor,
        ] = {}
        for row_idx, (sample_index, attr_rows, uniq_pairs) in enumerate(requests):
            key = (sample_index, tuple(attr_rows), tuple(uniq_pairs))
            attr_cache[key] = logits_cpu[row_idx, :len(attr_rows), :len(uniq_pairs)]
        core["_attr_logits"] = attr_cache

    def _decode_entities(
        self,
        sample_index: int,
        core: Dict[str, Any],
        specs: List[Dict[str, Any]],
        grouped_candidates: List[List[Tuple[float, int, int]]],
        metadata: Dict[str, Any],
        null_probabilities: Optional[torch.Tensor],
        overlap_policy: str,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        include_confidence: bool,
        include_spans: bool,
    ) -> "OrderedDict[str, Any]":
        """Decode content entities while honoring schema-level metadata."""
        cached_decoded = core.get("_decoded_entities", {}).get(sample_index)
        if cached_decoded is not None:
            decoded, dtypes, token_coordinates = cached_decoded
        else:
            decoded, dtypes, token_coordinates = self._decode_entity_items(
                specs,
                grouped_candidates,
                metadata,
                null_probabilities,
                overlap_policy,
                offset,
                start_map,
                end_map,
                text,
                text_len,
            )

        self._attach_entity_attributes(
            sample_index,
            core,
            specs,
            metadata,
            decoded,
            token_coordinates,
        )

        has_attributes = bool(metadata.get("entity_attribute_groups"))
        results: "OrderedDict[str, Any]" = OrderedDict()
        for name, items in decoded.items():
            dtype = dtypes[name]
            if dtype == "list":
                results[name] = (
                    [
                        self._format_attributed_entity(
                            item, include_confidence, include_spans
                        )
                        for item in items
                    ]
                    if has_attributes
                    else self._format_spans(
                        [
                            (
                                item["text"],
                                item["confidence"],
                                item["start"],
                                item["end"],
                            )
                            for item in items
                        ],
                        include_confidence,
                        include_spans,
                        already_finalized=True,
                    )
                )
            elif not items:
                results[name] = (
                    None if include_spans or include_confidence else ""
                )
            elif has_attributes:
                results[name] = self._format_attributed_entity(
                    items[0], include_confidence, include_spans
                )
            else:
                item = items[0]
                surface = item["text"]
                probability = item["confidence"]
                char_start = item["start"]
                char_end = item["end"]
                if include_spans and include_confidence:
                    results[name] = {
                        "text": surface,
                        "confidence": probability,
                        "start": char_start,
                        "end": char_end,
                    }
                elif include_spans:
                    results[name] = {
                        "text": surface,
                        "start": char_start,
                        "end": char_end,
                    }
                elif include_confidence:
                    results[name] = {
                        "text": surface, "confidence": probability
                    }
                else:
                    results[name] = surface
        return results

    def _attach_entity_attributes(
        self,
        sample_index: int,
        core: Dict[str, Any],
        specs: List[Dict[str, Any]],
        metadata: Dict[str, Any],
        decoded: "OrderedDict[str, List[Dict[str, Any]]]",
        token_coordinates: Dict[int, Tuple[int, int]],
    ) -> None:
        """Force-score configured attribute labels at retained entity spans."""
        groups = metadata.get("entity_attribute_groups", {})
        if not groups:
            return
        prompt_labels = metadata.get("entity_attribute_prompt_labels", {})
        query_by_name = {
            spec["field_name"]: query_id
            for query_id, spec in enumerate(specs)
            if spec["task_type"] == "entities"
        }
        attribute_rows: List[Tuple[str, int]] = []
        for group in groups.values():
            for label in group.labels:
                prompt = prompt_labels.get(label, label)
                query_id = query_by_name.get(prompt)
                if query_id is not None:
                    attribute_rows.append((label, query_id))
        # Labels are unique across groups by Schema.entity_attributes validation.
        attribute_rows = list(dict.fromkeys(attribute_rows))
        if not attribute_rows:
            return

        unique_pairs = list(dict.fromkeys(
            token_coordinates[id(item)]
            for items in decoded.values()
            for item in items
        ))
        if not unique_pairs:
            return
        cache_key = (sample_index, tuple(attribute_rows), tuple(unique_pairs))
        cached_logits = core.get("_attr_logits", {}).get(cache_key)
        if cached_logits is not None:
            logits = cached_logits
        else:
            device = core["query_states"].device
            query_ids = torch.tensor(
                [query_id for _, query_id in attribute_rows],
                dtype=torch.long,
                device=device,
            )
            pair_tensor = torch.tensor(
                unique_pairs, dtype=torch.long, device=device
            )
            indices = pair_tensor.view(1, 1, len(unique_pairs), 2).expand(
                1, len(attribute_rows), len(unique_pairs), 2
            )
            query_states = core["query_states"][
                sample_index:sample_index + 1
            ].index_select(1, query_ids)
            query_mask = core["query_mask"][
                sample_index:sample_index + 1
            ].index_select(1, query_ids)
            intermediates = core.get("_boundary_intermediates")
            if (
                intermediates is not None
                and "score_explicit_spans" not in self.boundary_head.__dict__
            ):
                enc = intermediates["encoding"]
                marg = intermediates["marginals"]
                cp = intermediates.get("content_prefix")
                s_slice = slice(sample_index, sample_index + 1)
                sub_enc = BoundaryEncoding(
                    states=enc.states[s_slice],
                    mask=enc.mask[s_slice],
                )
                sub_marg = BoundaryMarginals(
                    start_logits=marg.start_logits[s_slice].index_select(1, query_ids),
                    end_logits=marg.end_logits[s_slice].index_select(1, query_ids),
                    inside_logits=marg.inside_logits[s_slice].index_select(1, query_ids),
                    inside_prefix=marg.inside_prefix[s_slice].index_select(1, query_ids),
                    inside_prefix_mean=marg.inside_prefix_mean[s_slice].index_select(
                        1, query_ids
                    ),
                )
                sub_cp = (
                    (
                        cp[0][s_slice],
                        cp[1][s_slice] if cp[1] is not None else None,
                    )
                    if cp is not None
                    else None
                )
                logits = self.boundary_head.score_explicit_spans(
                    core["text_states"][s_slice],
                    core["text_mask"][s_slice],
                    query_states,
                    query_mask,
                    indices,
                    encoding=sub_enc,
                    marginals=sub_marg,
                    content_prefix=sub_cp,
                )[0]
            else:
                logits = self.boundary_head.score_explicit_spans(
                    core["text_states"][sample_index:sample_index + 1],
                    core["text_mask"][sample_index:sample_index + 1],
                    query_states,
                    query_mask,
                    indices,
                )[0]
            logits = (
                logits / self.boundary_settings.pair_temperature
            ).float().cpu()
        row_by_label = {
            label: row for row, (label, _) in enumerate(attribute_rows)
        }
        pair_index = {pair: index for index, pair in enumerate(unique_pairs)}

        for entity_name, items in decoded.items():
            for item in items:
                column = pair_index[token_coordinates[id(item)]]
                for group_name, group in groups.items():
                    if (
                        group.applies_to is not None
                        and entity_name not in group.applies_to
                    ):
                        continue
                    present = [
                        (label, row_by_label[label])
                        for label in group.labels
                        if label in row_by_label
                    ]
                    if not present:
                        continue
                    labels, rows = zip(*present)
                    values = logits[
                        torch.tensor(rows, dtype=torch.long, device=logits.device),
                        column,
                    ]
                    if group.multi_label:
                        probabilities = torch.sigmoid(values)
                        item[group_name] = [
                            {
                                "label": label,
                                "confidence": float(probabilities[index]),
                            }
                            for index, label in enumerate(labels)
                            if float(probabilities[index]) >= group.threshold
                        ]
                    else:
                        probabilities = torch.softmax(values, dim=-1)
                        best = int(probabilities.argmax())
                        item[group_name] = {
                            "label": labels[best],
                            "confidence": float(probabilities[best]),
                        }

    def _decode_legacy_structures(
        self,
        batch,
        sample_index: int,
        core: Dict[str, Any],
        specs: List[Dict[str, Any]],
        grouped_candidates: List[List[Tuple[float, int, int]]],
        metadata: Dict[str, Any],
        skip_names: set,
        overlap_policy: str,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        threshold: float,
        include_confidence: bool,
        include_spans: bool,
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Decode non-record JSON structures from sparse boundary candidates.

        Boundary checkpoints do not have the span architecture's count-slot
        axis, so legacy structures are emitted as one instance containing all
        list-valued fields and the best scalar value for each scalar field.
        Record-mode schemas continue to use the identity-preserving record head.
        """
        grouped_specs: "OrderedDict[str, Dict[str, Tuple[int, Dict[str, Any]]]]" = (
            OrderedDict()
        )
        for query_id, spec in enumerate(specs):
            if spec["task_type"] != "json_structures":
                continue
            grouped_specs.setdefault(spec["task_name"], OrderedDict())[
                spec["field_name"]
            ] = (query_id, spec)

        results: Dict[str, List[Dict[str, Any]]] = {}
        for structure_name, fields_by_name in grouped_specs.items():
            if structure_name in skip_names:
                continue
            ordered_fields = metadata.get("field_orders", {}).get(
                structure_name, list(fields_by_name)
            )
            instance: "OrderedDict[str, Any]" = OrderedDict()
            for field_name in ordered_fields:
                if field_name not in fields_by_name:
                    continue
                query_id, _ = fields_by_name[field_name]
                field_key = f"{structure_name}.{field_name}"
                field_metadata = metadata.get("field_metadata", {}).get(
                    field_key, {}
                )
                dtype = field_metadata.get("dtype", "list")
                choices = field_metadata.get("choices")
                if choices:
                    struct_thr = (metadata.get("_per_head_thresholds") or {}).get(
                        "structure", threshold
                    )
                    instance[field_name] = self._decode_choice_field(
                        batch,
                        sample_index,
                        core,
                        query_id,
                        choices,
                        dtype,
                        field_metadata.get("threshold"),
                        struct_thr,
                        offset,
                        include_confidence,
                    )
                    continue

                scored = (
                    grouped_candidates[query_id]
                    if query_id < len(grouped_candidates)
                    else []
                )
                validators = field_metadata.get("validators", ())
                spans: List[Tuple[str, float, int, int]] = []
                for probability, start, end in _resolve_spans(
                    scored, overlap_policy
                ):
                    token_start, token_end = start - offset, end - offset
                    if not (0 <= token_start < token_end <= text_len):
                        continue
                    char_start, char_end = token_boundaries_to_character_offsets(
                        token_start, token_end, start_map, end_map
                    )
                    surface = text[char_start:char_end].strip()
                    if not surface or (
                        validators
                        and not all(
                            validator.validate(surface)
                            for validator in validators
                        )
                    ):
                        continue
                    spans.append(
                        (surface, probability, char_start, char_end)
                    )
                instance[field_name] = self._format_structure_field(
                    spans,
                    dtype == "str",
                    include_confidence,
                    include_spans,
                )
            if any(value is not None and value != [] for value in instance.values()):
                results[structure_name] = [instance]
        return results

    @staticmethod
    def _record_local_choice_mentions(
        text: str,
        choices,
        anchor_char_spans: List[Optional[Tuple[int, int]]],
    ) -> Tuple[bool, Dict[int, List[Tuple[str, int, int]]]]:
        """Assign literal enum mentions to source-ordered record anchors.

        A choice occurring between two anchors normally belongs to the
        preceding record (for example ``Amazon ... (books). Amazon ...``).
        Mentions before the first anchor bind to that first record. This is more
        reliable than nearest-distance assignment for records whose fields
        follow a short anchor across one or more clauses.
        """
        mentions: List[Tuple[str, int, int]] = []
        for choice in choices:
            mentions.extend(
                (choice, match.start(), match.end())
                for match in re.finditer(
                    rf"(?<!\w){re.escape(choice)}(?!\w)",
                    text,
                    flags=re.IGNORECASE,
                )
            )
        if not mentions:
            return False, {}

        valid_anchors = [
            (index, anchor)
            for index, anchor in enumerate(anchor_char_spans)
            if anchor is not None
        ]
        if not valid_anchors:
            return True, {}
        valid_anchors.sort(key=lambda item: (item[1][0], item[0]))

        assigned: Dict[int, List[Tuple[str, int, int]]] = {}
        for mention in sorted(mentions, key=lambda item: item[1]):
            preceding = [
                item
                for item in valid_anchors
                if item[1][0] <= mention[1]
            ]
            owner = (
                max(preceding, key=lambda item: (item[1][0], item[0]))
                if preceding
                else valid_anchors[0]
            )[0]
            assigned.setdefault(owner, []).append(mention)

        # Choice-list values are semantic sets. Keep one source occurrence per
        # value and record while preserving source order.
        for owner, owned_mentions in assigned.items():
            unique = {}
            for mention in owned_mentions:
                unique.setdefault(mention[0], mention)
            assigned[owner] = sorted(
                unique.values(),
                key=lambda item: item[1],
            )
        return True, assigned

    def _resolve_present_choices(
        self,
        prefix_tokens: List[str],
        choices,
    ) -> List[Tuple[str, int]]:
        present: List[Tuple[str, int]] = []
        seen = set()
        for choice in choices:
            if choice in seen:
                continue
            seen.add(choice)
            index = self._find_choice_idx(choice, prefix_tokens)
            if index >= 0:
                present.append((choice, index))
        return present

    def _precompute_choice_probabilities(
        self,
        batch,
        core: Dict[str, Any],
        metadata_list: List[Dict[str, Any]],
        record_specs,
        record_names_by_sample: List[set],
    ) -> None:
        """Batch all choice-field explicit-span scoring across the batch into one GPU pass."""
        if "score_explicit_spans" in self.boundary_head.__dict__:
            return
        if not isinstance(self.boundary_head, BoundaryHead):
            return
        text_tokens = getattr(batch, "text_tokens", None)
        if not text_tokens:
            return

        max_q = core["query_states"].shape[1]
        requests: List[Tuple[int, int, Tuple[Tuple[str, int], ...]]] = []
        seen_keys = set()

        for sample_index in range(len(batch)):
            if sample_index >= len(text_tokens):
                continue
            field_metadata_all = metadata_list[sample_index].get("field_metadata")
            if not field_metadata_all:
                continue
            offset = core["word_offsets"][sample_index]
            prefix_tokens = text_tokens[sample_index][:offset]
            record_names = (
                record_names_by_sample[sample_index]
                if sample_index < len(record_names_by_sample)
                else set()
            )
            # Legacy structure choice fields
            for query_id, spec in enumerate(core["ext_specs"][sample_index]):
                if (
                    spec["task_type"] != "json_structures"
                    or spec["task_name"] in record_names
                    or query_id >= max_q
                ):
                    continue
                choices = field_metadata_all.get(
                    f'{spec["task_name"]}.{spec["field_name"]}', {}
                ).get("choices")
                if not choices:
                    continue
                present = tuple(
                    self._resolve_present_choices(prefix_tokens, choices)
                )
                if not present:
                    continue
                key = (sample_index, query_id, present)
                if key not in seen_keys:
                    seen_keys.add(key)
                    requests.append(key)

            # Record structure choice fields
            if sample_index < len(record_specs) and record_specs[sample_index]:
                for rspec in record_specs[sample_index].values():
                    for fspec in rspec.fields:
                        if fspec.query_id >= max_q:
                            continue
                        choices = field_metadata_all.get(
                            f"{rspec.task_name}.{fspec.name}", {}
                        ).get("choices")
                        if not choices:
                            continue
                        present = tuple(
                            self._resolve_present_choices(prefix_tokens, choices)
                        )
                        if not present:
                            continue
                        key = (sample_index, fspec.query_id, present)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            requests.append(key)

        if not requests:
            return

        device = core["query_states"].device
        num_req = len(requests)
        max_c = max(len(present) for _, _, present in requests)
        sample_ids_list = [r[0] for r in requests]
        query_ids_list = [r[1] for r in requests]
        is_identity = (
            num_req == len(batch)
            and all(sid == idx for idx, sid in enumerate(sample_ids_list))
        )
        sample_ids = torch.tensor(sample_ids_list, dtype=torch.long, device=device)
        query_ids = torch.tensor(query_ids_list, dtype=torch.long, device=device)

        idx_rows = []
        mask_rows = []
        for _, _, present in requests:
            pairs = [[pos, pos + 1] for _, pos in present]
            pad = max_c - len(pairs)
            if pad:
                pairs.extend([[0, 0]] * pad)
            idx_rows.append([pairs])
            mask_rows.append([[True] * len(present) + [False] * pad])

        indices = torch.tensor(idx_rows, dtype=torch.long, device=device)
        valid_mask = torch.tensor(mask_rows, dtype=torch.bool, device=device)

        req_text_states = (
            core["text_states"]
            if is_identity
            else core["text_states"].index_select(0, sample_ids)
        )
        req_text_mask = (
            core["text_mask"]
            if is_identity
            else core["text_mask"].index_select(0, sample_ids)
        )
        req_query_states = core["query_states"][sample_ids, query_ids].unsqueeze(1)
        req_query_mask = core["query_mask"][sample_ids, query_ids].unsqueeze(1)

        intermediates = core.get("_boundary_intermediates")
        req_enc = None
        req_marg = None
        req_cp = None
        if intermediates is not None:
            enc = intermediates["encoding"]
            marg = intermediates["marginals"]
            cp = intermediates.get("content_prefix")
            if is_identity:
                req_enc = enc
                req_cp = cp
            else:
                req_enc = BoundaryEncoding(
                    states=enc.states.index_select(0, sample_ids),
                    mask=enc.mask.index_select(0, sample_ids),
                )
                req_cp = (
                    (
                        cp[0].index_select(0, sample_ids),
                        cp[1].index_select(0, sample_ids)
                        if cp[1] is not None
                        else None,
                    )
                    if cp is not None
                    else None
                )
            req_marg = BoundaryMarginals(
                start_logits=marg.start_logits[sample_ids, query_ids].unsqueeze(1),
                end_logits=marg.end_logits[sample_ids, query_ids].unsqueeze(1),
                inside_logits=marg.inside_logits[sample_ids, query_ids].unsqueeze(1),
                inside_prefix=marg.inside_prefix[sample_ids, query_ids].unsqueeze(1),
                inside_prefix_mean=marg.inside_prefix_mean[
                    sample_ids, query_ids
                ].unsqueeze(1),
            )

        logits = self.boundary_head.score_explicit_spans(
            req_text_states,
            req_text_mask,
            req_query_states,
            req_query_mask,
            indices,
            valid_mask=valid_mask,
            encoding=req_enc,
            marginals=req_marg,
            content_prefix=req_cp,
        )[:, 0]
        probs_cpu = torch.sigmoid(
            logits / self.boundary_settings.pair_temperature
        ).float().cpu()
        cache: Dict[Tuple[int, int, Tuple[Tuple[str, int], ...]], torch.Tensor] = {}
        for row_idx, key in enumerate(requests):
            cache[key] = probs_cpu[row_idx, :len(key[2])]
        core["_choice_probs"] = cache

    def _decode_choice_field(
        self,
        batch,
        sample_index: int,
        core: Dict[str, Any],
        query_id: int,
        choices,
        dtype: str,
        configured_threshold: Optional[float],
        default_threshold: float,
        prefix_length: int,
        include_confidence: bool,
        preferred_choices: Optional[List[Tuple[str, int, int]]] = None,
        include_spans: bool = False,
    ):
        """Score enum values at their schema-prefix positions."""
        prefix_tokens = batch.text_tokens[sample_index][:prefix_length]
        present = self._resolve_present_choices(prefix_tokens, choices)
        if not present:
            return [] if dtype == "list" else None

        cache_key = (sample_index, query_id, tuple(present))
        probabilities = core.get("_choice_probs", {}).get(cache_key)
        if probabilities is None:
            device = core["query_states"].device
            choice_pairs = torch.tensor(
                [(index, index + 1) for _, index in present],
                dtype=torch.long,
                device=device,
            )
            indices = choice_pairs.view(1, 1, len(present), 2)
            intermediates = core.get("_boundary_intermediates")
            if (
                intermediates is not None
                and "score_explicit_spans" not in self.boundary_head.__dict__
            ):
                enc = intermediates["encoding"]
                marg = intermediates["marginals"]
                cp = intermediates.get("content_prefix")
                s_slice = slice(sample_index, sample_index + 1)
                q_slice = slice(query_id, query_id + 1)
                sub_enc = BoundaryEncoding(
                    states=enc.states[s_slice],
                    mask=enc.mask[s_slice],
                )
                sub_marg = BoundaryMarginals(
                    start_logits=marg.start_logits[s_slice, q_slice],
                    end_logits=marg.end_logits[s_slice, q_slice],
                    inside_logits=marg.inside_logits[s_slice, q_slice],
                    inside_prefix=marg.inside_prefix[s_slice, q_slice],
                    inside_prefix_mean=marg.inside_prefix_mean[s_slice, q_slice],
                )
                sub_cp = (
                    (
                        cp[0][s_slice],
                        cp[1][s_slice] if cp[1] is not None else None,
                    )
                    if cp is not None
                    else None
                )
                logits = self.boundary_head.score_explicit_spans(
                    core["text_states"][s_slice],
                    core["text_mask"][s_slice],
                    core["query_states"][s_slice, q_slice],
                    core["query_mask"][s_slice, q_slice],
                    indices,
                    encoding=sub_enc,
                    marginals=sub_marg,
                    content_prefix=sub_cp,
                )[0, 0]
            else:
                logits = self.boundary_head.score_explicit_spans(
                    core["text_states"][sample_index:sample_index + 1],
                    core["text_mask"][sample_index:sample_index + 1],
                    core["query_states"][
                        sample_index:sample_index + 1, query_id:query_id + 1
                    ],
                    core["query_mask"][
                        sample_index:sample_index + 1, query_id:query_id + 1
                    ],
                    indices,
                )[0, 0]
            probabilities = torch.sigmoid(
                logits / self.boundary_settings.pair_temperature
            ).float().cpu()
        if preferred_choices:
            probability_by_choice = {
                choice: float(probabilities[index])
                for index, (choice, _) in enumerate(present)
            }
            preferred_choices = [
                item
                for item in preferred_choices
                if item[0] in probability_by_choice
            ]

            def format_preferred(item):
                choice, char_start, char_end = item
                probability = probability_by_choice.get(choice, 0.0)
                if include_confidence or include_spans:
                    value = {"text": choice}
                    if include_confidence:
                        value["confidence"] = probability
                    if include_spans:
                        value["start"] = char_start
                        value["end"] = char_end
                    return value
                return choice

            if dtype == "list" and preferred_choices:
                return [
                    format_preferred(item)
                    for item in preferred_choices
                ]
            if preferred_choices:
                return format_preferred(preferred_choices[0])
        field_threshold = (
            float(configured_threshold)
            if configured_threshold is not None
            else float(default_threshold)
        )
        if dtype == "list":
            return [
                (
                    {"text": choice, "confidence": float(probabilities[index])}
                    if include_confidence
                    else choice
                )
                for index, (choice, _) in enumerate(present)
                if float(probabilities[index]) >= field_threshold
            ]
        best = int(probabilities.argmax())
        if float(probabilities[best]) < field_threshold:
            return None
        choice = present[best][0]
        return (
            {"text": choice, "confidence": float(probabilities[best])}
            if include_confidence
            else choice
        )

    def _format_structure_field(
        self,
        spans: List[Tuple[str, float, int, int]],
        is_scalar: bool,
        include_confidence: bool,
        include_spans: bool,
    ):
        if not is_scalar:
            return self._format_spans(
                spans,
                include_confidence,
                include_spans,
                already_finalized=True,
            )
        if not spans:
            return None
        surface, probability, char_start, char_end = spans[0]
        if include_spans and include_confidence:
            return {
                "text": surface,
                "confidence": probability,
                "start": char_start,
                "end": char_end,
            }
        if include_spans:
            return {
                "text": surface, "start": char_start, "end": char_end
            }
        if include_confidence:
            return {"text": surface, "confidence": probability}
        return surface

    def _decode_relations(
        self,
        sample_index: int,
        core: Dict[str, Any],
        candidates,
        metadata: Dict[str, Any],
        threshold: float,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        include_confidence: bool,
        include_spans: bool,
    ) -> Dict[str, Any]:
        """Decode sparse relation pairs for one sample."""
        if not getattr(self, "enable_relations", False) or candidates is None:
            return {}
        rel_specs = core["rel_specs"][sample_index]
        if not rel_specs:
            return {}
        sample_candidates = self._single_sample_candidates(candidates, sample_index)
        pairs = self.relation_pair_generator.generate(
            sample_candidates,
            [QueryLayout(queries=())],
            [entry["spec"] for entry in rel_specs],
        )
        if not len(pairs):
            return {}
        query_states = torch.stack(
            [entry["query_state"] for entry in rel_specs]
        ).unsqueeze(0)
        logits = self.relation_scorer(
            core["text_states"][sample_index:sample_index + 1],
            query_states,
            sample_candidates,
            pairs,
        )
        probabilities = torch.sigmoid(
            logits / self.boundary_settings.relation_temperature
        )
        edges: Dict[str, List[Dict[str, Any]]] = {}
        relation_metadata = metadata.get("relation_metadata", {})
        relation_aliases = {
            f"{name}: {description}": name
            for name, description in metadata.get(
                "relation_descriptions",
                {},
            ).items()
            if description
        }
        # One host copy for all fields: element-wise reads of device tensors sync per pair.
        scores, head_start, head_end, tail_start, tail_end, head_prob, tail_prob = (
            tensor.tolist() for tensor in _copy_tensors_to_cpu([
                probabilities, pairs.head_start, pairs.head_end, pairs.tail_start,
                pairs.tail_end, pairs.head_prob, pairs.tail_prob,
            ])
        )
        rel_default_thr = (metadata.get("_per_head_thresholds") or {}).get(
            "relation", threshold
        )
        for pair_index, score in enumerate(scores):
            relation_type = relation_aliases.get(
                pairs.relation_types[pair_index],
                pairs.relation_types[pair_index],
            )
            relation_threshold = relation_metadata.get(relation_type, {}).get(
                "threshold", rel_default_thr
            )
            if relation_threshold is None:
                relation_threshold = rel_default_thr
            if score < relation_threshold:
                continue
            hs = head_start[pair_index] - offset
            he = head_end[pair_index] - offset
            ts = tail_start[pair_index] - offset
            te = tail_end[pair_index] - offset
            if not (0 <= hs < he <= text_len and 0 <= ts < te <= text_len):
                continue
            h0, h1 = token_boundaries_to_character_offsets(hs, he, start_map, end_map)
            t0, t1 = token_boundaries_to_character_offsets(ts, te, start_map, end_map)
            head, tail = text[h0:h1].strip(), text[t0:t1].strip()
            if not head or not tail:
                continue
            edges.setdefault(relation_type, []).append({
                "score": score,
                "head": (head, h0, h1, head_prob[pair_index]),
                "tail": (tail, t0, t1, tail_prob[pair_index]),
            })

        out: Dict[str, Any] = {}
        for relation_type, relation_edges in edges.items():
            relation_edges = self._deduplicate_relation_edges(relation_edges)
            for edge in relation_edges:
                score = edge["score"]
                head, h0, h1, head_score = edge["head"]
                tail, t0, t1, tail_score = edge["tail"]
                if include_spans:
                    value = {
                        "head": {"text": head, "start": h0, "end": h1},
                        "tail": {"text": tail, "start": t0, "end": t1},
                    }
                    if include_confidence:
                        value["head"]["confidence"] = head_score
                        value["tail"]["confidence"] = tail_score
                        value["confidence"] = score
                elif include_confidence:
                    value = {
                        "head": {"text": head, "confidence": head_score},
                        "tail": {"text": tail, "confidence": tail_score},
                        "confidence": score,
                    }
                else:
                    value = (head, tail)
                out.setdefault(relation_type, []).append(value)
        return out

    @staticmethod
    def _deduplicate_relation_edges(
        edges: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Collapse overlap and repeated-mention relation cross-products.

        Relation proposals intentionally score a capped head×tail cross-product.
        Public decoding should nevertheless emit semantic edges, not every
        occurrence combination or contained partial mention.
        """
        if len(edges) < 2:
            return edges

        def canonical_mentions(side: str):
            mentions = {
                (edge[side][1], edge[side][2]): edge[side]
                for edge in edges
            }
            canonical = {}
            for coordinates, mention in mentions.items():
                start, end = coordinates
                containing = [
                    candidate
                    for candidate in mentions.values()
                    if candidate[1] <= start
                    and candidate[2] >= end
                ]
                canonical[coordinates] = max(
                    containing,
                    key=lambda candidate: (
                        candidate[2] - candidate[1],
                        -candidate[1],
                    ),
                )
            return canonical

        head_canonical = canonical_mentions("head")
        tail_canonical = canonical_mentions("tail")
        exact: Dict[Tuple[int, int, int, int], Dict[str, Any]] = {}
        for edge in edges:
            head = head_canonical[(edge["head"][1], edge["head"][2])]
            tail = tail_canonical[(edge["tail"][1], edge["tail"][2])]
            normalized = {**edge, "head": head, "tail": tail}
            key = (head[1], head[2], tail[1], tail[2])
            previous = exact.get(key)
            if previous is None or edge["score"] > previous["score"]:
                exact[key] = normalized

        def semantic_text(value: str) -> str:
            return " ".join(value.casefold().split())

        semantic: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for edge in exact.values():
            key = (
                semantic_text(edge["head"][0]),
                semantic_text(edge["tail"][0]),
            )
            previous = semantic.get(key)
            if previous is None:
                semantic[key] = edge
                continue

            def rank(candidate):
                _, hs, he, _ = candidate["head"]
                _, ts, te, _ = candidate["tail"]
                distance = max(hs - te, ts - he, 0)
                return (distance, -candidate["score"], hs, ts)

            if rank(edge) < rank(previous):
                semantic[key] = edge

        # If one argument is a strict token-subset of another prediction with
        # the same opposite endpoint, retain the more complete mention.
        kept: List[Dict[str, Any]] = []
        values = list(semantic.values())
        for edge in values:
            head_tokens = set(semantic_text(edge["head"][0]).split())
            tail_tokens = set(semantic_text(edge["tail"][0]).split())
            dominated = False
            for other in values:
                if other is edge:
                    continue
                other_head = set(semantic_text(other["head"][0]).split())
                other_tail = set(semantic_text(other["tail"][0]).split())
                if (
                    head_tokens < other_head
                    and tail_tokens == other_tail
                ) or (
                    tail_tokens < other_tail
                    and head_tokens == other_head
                ):
                    dominated = True
                    break
            if not dominated:
                kept.append(edge)

        return sorted(
            kept,
            key=lambda edge: (
                edge["head"][1],
                edge["tail"][1],
                -edge["score"],
            ),
        )

    def _decode_records(
        self,
        batch,
        sample_index: int,
        core: Dict[str, Any],
        candidates,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        include_confidence: bool,
        include_spans: bool,
        threshold: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
        overlap_policy: Optional[str] = None,
        cluster_context: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """Decode record/event groups into public structure output shapes."""
        if not getattr(self, "enable_records", False):
            return {}
        if candidates is None or candidates.candidate_states is None:
            return {}
        record_specs = getattr(batch, "record_specs", ())
        if sample_index >= len(record_specs) or not record_specs[sample_index]:
            return {}

        settings = self.boundary_settings
        metadata = metadata or {}
        per_head = metadata.get("_per_head_thresholds") or {}
        query_states_i = core["query_states"][sample_index]
        out: Dict[str, Any] = {}

        def _format_field(
            spans,
            fspec,
            structure_name,
            assignment_scores=None,
            record_index=None,
            record_anchors=None,
        ):
            field_metadata = metadata.get("field_metadata", {}).get(
                f"{structure_name}.{fspec.name}",
                {},
            )
            dtype = field_metadata.get("dtype")
            # `or dtype == "str"` stood here and was load-bearing: dtypes never reached
            # `compile_record_specs`, so a str field compiled ZERO_OR_MORE and this line
            # was the only thing making greedy look right. It also hid the divergence --
            # the joint path had no equivalent rescue and emitted lists for the same
            # field. The dtype now reaches the compiler (processor.py), so cardinality is
            # correct at the source and both paths read the one answer.
            is_scalar = fspec.cardinality.is_scalar
            choices = field_metadata.get("choices")
            validators = field_metadata.get("validators", ())
            formatted: List[Tuple[str, float, int, int]] = []
            prefix_choice_by_token: Optional[Dict[int, str]] = None
            for span_index, (ts_raw, te_raw) in enumerate(spans):
                ts, te = ts_raw - offset, te_raw - offset
                if choices and te_raw <= offset:
                    # decode_group()/RecordHead already picked this record's
                    # own instance-conditioned candidate for the field, but
                    # for a `choices=` field that candidate is one of the
                    # literal enum tokens embedded once in the schema prefix
                    # (e.g. "positive" in "sentiment(positive|negative|
                    # neutral)"), not a document mention. Those tokens live
                    # before `offset`, so token_boundaries_to_character_offsets
                    # (which only maps *document*-range tokens to characters)
                    # can't resolve them -- falling through to the `ts < 0`
                    # check below would silently drop every choice answer.
                    # That forced every record to fall back to
                    # _decode_choice_field()'s document/field-level scoring
                    # (same query_id, no per-record signal), so every record
                    # in the document received the exact same choice value
                    # and confidence regardless of which one actually asked.
                    # Resolve the surface from the schema prefix tokens
                    # instead, so the record's own already-correct
                    # per-instance score and choice survive into `formatted`.
                    if prefix_choice_by_token is None:
                        prefix_tokens = batch.text_tokens[sample_index][:offset]
                        prefix_choice_by_token = {}
                        for choice in choices:
                            idx = self._find_choice_idx(choice, prefix_tokens)
                            if idx >= 0:
                                prefix_choice_by_token[idx] = choice
                    surface = prefix_choice_by_token.get(ts_raw, "")
                    if not surface:
                        continue
                    candidate_probability = self._candidate_span_probability(
                        candidates,
                        sample_index,
                        fspec.query_id,
                        ts_raw,
                        te_raw,
                    )
                    assignment_probability = (
                        assignment_scores[span_index]
                        if assignment_scores is not None
                        and span_index < len(assignment_scores)
                        else None
                    )
                    decision = record_field_decision_score(
                        assignment_probability, candidate_probability
                    )
                    configured_threshold = field_metadata.get("threshold")
                    if (
                        configured_threshold is None
                        or decision >= float(configured_threshold)
                    ) and (
                        not validators
                        or all(
                            validator.validate(surface)
                            for validator in validators
                        )
                    ):
                        anchor_span = (
                            record_anchors[record_index]
                            if record_anchors is not None
                            and record_index is not None
                            and record_index < len(record_anchors)
                            else None
                        )
                        # An anchor outside the document (a schema-prefix token) has no
                        # character span: treat it as no anchor, as the list path below does.
                        if (
                            anchor_span is not None
                            and 0 <= anchor_span[0] - offset < anchor_span[1] - offset <= text_len
                        ):
                            cs, ce = token_boundaries_to_character_offsets(
                                anchor_span[0] - offset,
                                anchor_span[1] - offset,
                                start_map,
                                end_map,
                            )
                        else:
                            cs, ce = 0, 0
                        formatted.append((surface, decision, cs, ce))
                    continue
                if ts < 0 or te > text_len or te <= ts:
                    continue
                cs, ce = token_boundaries_to_character_offsets(ts, te, start_map, end_map)
                surface = text[cs:ce].strip()
                candidate_probability = self._candidate_span_probability(
                    candidates,
                    sample_index,
                    fspec.query_id,
                    ts_raw,
                    te_raw,
                )
                assignment_probability = (
                    assignment_scores[span_index]
                    if assignment_scores is not None
                    and span_index < len(assignment_scores)
                    else None
                )
                configured_threshold = field_metadata.get("threshold")
                decision = record_field_decision_score(
                    assignment_probability, candidate_probability
                )
                if (
                    surface
                    and (
                        not fspec.allows_absent
                        or decision >= field_threshold
                    )
                    and (
                        configured_threshold is None
                        or decision >= float(configured_threshold)
                    )
                    and (
                        not validators
                        or all(
                            validator.validate(surface)
                            for validator in validators
                        )
                    )
                ):
                    formatted.append((surface, decision, cs, ce))
            formatted = finalize_spans(
                formatted,
                dtype="str" if is_scalar else "list",
                overlap_policy=self._resolved_overlap_policy(overlap_policy),
            )
            if choices:
                anchor_char_spans = []
                for anchor_span in record_anchors or ():
                    if anchor_span is None:
                        anchor_char_spans.append(None)
                        continue
                    anchor_start = anchor_span[0] - offset
                    anchor_end = anchor_span[1] - offset
                    if not 0 <= anchor_start < anchor_end <= text_len:
                        anchor_char_spans.append(None)
                        continue
                    anchor_char_spans.append(
                        token_boundaries_to_character_offsets(
                            anchor_start,
                            anchor_end,
                            start_map,
                            end_map,
                        )
                    )
                has_literal_choices = False
                local_choices = {}
                if (
                    record_index is not None
                    and record_index < len(anchor_char_spans)
                    and anchor_char_spans[record_index] is not None
                ):
                    (
                        has_literal_choices,
                        local_choices,
                    ) = self._record_local_choice_mentions(
                        text,
                        choices,
                        anchor_char_spans,
                    )
                    preferred_choices = local_choices.get(record_index, [])
                    if is_scalar and preferred_choices:
                        anchor_start, anchor_end = anchor_char_spans[record_index]

                        def distance_from_anchor(mention):
                            _, mention_start, mention_end = mention
                            return max(
                                anchor_start - mention_end,
                                mention_start - anchor_end,
                                0,
                            )

                        preferred_choices = [min(
                            preferred_choices,
                            key=distance_from_anchor,
                        )]
                    if preferred_choices:
                        return self._decode_choice_field(
                            batch,
                            sample_index,
                            core,
                            fspec.query_id,
                            choices,
                            "str" if is_scalar else "list",
                            field_metadata.get("threshold"),
                            field_threshold,
                            offset,
                            include_confidence,
                            preferred_choices=preferred_choices,
                            include_spans=include_spans,
                        )
                    if has_literal_choices:
                        return None if is_scalar else []

                choice_lookup = {
                    choice.casefold(): choice
                    for choice in choices
                }
                matched_choices = [
                    (
                        choice_lookup[surface.casefold()],
                        probability,
                        char_start,
                        char_end,
                    )
                    for surface, probability, char_start, char_end in formatted
                    if surface.casefold() in choice_lookup
                ]
                if matched_choices:
                    return self._format_structure_field(
                        matched_choices,
                        is_scalar,
                        include_confidence,
                        include_spans,
                    )
                return self._decode_choice_field(
                    batch,
                    sample_index,
                    core,
                    fspec.query_id,
                    choices,
                    "str" if is_scalar else "list",
                    field_metadata.get("threshold"),
                    field_threshold,
                    offset,
                    include_confidence,
                    include_spans=include_spans,
                )
            return self._format_structure_field(
                formatted, is_scalar, include_confidence, include_spans
            )

        sample_sentence_ids = None
        if (
            hasattr(self.record_decoder, "needs_sentence_ids")
            and self.record_decoder.needs_sentence_ids()
        ):
            from gliner2.models.boundary.records import build_word_sentence_ids

            sample_sentence_ids = build_word_sentence_ids(
                batch, sample_index, offset, query_states_i.device
            )
        sample_token_states = None
        if (
            hasattr(self.record_decoder, "needs_token_states")
            and self.record_decoder.needs_token_states()
        ):
            t_len_i = (
                int(core["text_lengths"][sample_index].item())
                if "text_lengths" in core
                else core["text_states"].shape[1]
            )
            sample_token_states = core["text_states"][sample_index, :t_len_i]

        sample_ent_role_cache = None
        if (
            (
                getattr(self.record_decoder, "seed_roles_from_entities", False)
                or getattr(self.record_decoder, "role_entity_compat", None) is not None
            )
            and hasattr(self.record_decoder, "prepare_entity_role_cache")
        ):
            from gliner2.models.boundary.records import extract_entity_query_ids
            ent_qids = extract_entity_query_ids(batch, sample_index)
            if ent_qids:
                sample_ent_role_cache = self.record_decoder.prepare_entity_role_cache(
                    query_states_i, candidates, sample_index, ent_qids, doc_offset=offset
                )

        for task_index, spec in record_specs[sample_index].items():
            if getattr(spec, "task_type", None) == "events":
                record_threshold, field_threshold = _event_thresholds(
                    metadata, spec.task_name, threshold, settings
                )
            else:
                record_threshold = resolve_record_threshold(settings, per_head.get("structure", threshold))
                field_threshold = resolve_record_field_threshold(settings, record_threshold)
            fg_kwargs: Dict[str, Any] = {}
            if cluster_context:
                fg_kwargs["cluster_context"] = cluster_context
            if sample_sentence_ids is not None:
                fg_kwargs["sentence_ids"] = sample_sentence_ids
            if sample_token_states is not None:
                fg_kwargs["token_states"] = sample_token_states
            if sample_ent_role_cache is not None:
                fg_kwargs["entity_role_cache"] = sample_ent_role_cache
            if fg_kwargs:
                group = self.record_decoder.forward_group(
                    spec, query_states_i, candidates, sample_index, **fg_kwargs
                )
            else:
                group = self.record_decoder.forward_group(
                    spec, query_states_i, candidates, sample_index
                )
            decoded = decode_group(
                group,
                anchor_threshold=record_threshold,
                field_threshold=field_threshold,
                object_threshold=record_threshold,
                temperature=settings.record_temperature,
                merge_coreferent=settings.record_merge_coreferent,
                coref_threshold=settings.record_coref_link_threshold,
                max_field_tokens=getattr(settings, "record_field_max_tokens", 48),
                min_field_pair_logit=getattr(settings, "record_field_min_pair_logit", -10.0),
                doc_offset=offset,
                within_instance_role_exclusive=getattr(
                    settings, "record_within_instance_role_exclusive", False
                ),
            )
            decoded = self._drop_prefix_anchored(decoded, spec, metadata, offset)
            instances = []
            record_anchors = [record.anchor_span for record in decoded]
            for record_index, rec in enumerate(decoded):
                inst: "OrderedDict[str, Any]" = OrderedDict()
                # Emit every declared field in schema order (legacy shape):
                # scalar -> str/None, list -> list[str] (possibly empty).
                for fspec in spec.fields:
                    spans = rec.fields.get(fspec.query_id, [])
                    if (spec.mode == "natural" and fspec.query_id == spec.anchor_query_id
                            and len(spans) > 1):
                        # COREFERENT TRIGGERS (record_merge_coreferent): the anchor is a scalar
                        # field, so formatting it whole keeps ONE span -- the merged record's other
                        # mentions vanished (traced: 61 -> 49 events, 0 with >1 trigger). Format
                        # each mention and keep them all; one span formats exactly as before.
                        scores = rec.field_scores.get(fspec.query_id) or [None] * len(spans)
                        values = [_format_field([sp], fspec, spec.task_name, [sc], record_index, record_anchors)
                                  for sp, sc in zip(spans, scores)]
                        inst[fspec.name] = [v for v in values if v]
                        continue
                    value = _format_field(
                        spans,
                        fspec,
                        spec.task_name,
                        rec.field_scores.get(fspec.query_id),
                        record_index,
                        record_anchors,
                    )
                    inst[fspec.name] = value
                if any(v is not None and v != [] for v in inst.values()):
                    if include_confidence:
                        inst["confidence"] = rec.score
                    instances.append(inst)
            if instances:
                out[spec.task_name] = instances
        return out

    @staticmethod
    def _drop_prefix_anchored(decoded, spec, metadata: Dict[str, Any], offset: int):
        """Drop records whose anchor starts in the schema prefix, unless the anchor field takes ``choices``.

        A ``choices=`` field embeds its literals before the document, and every query's
        candidates cover them, so a document-span anchor can land on schema text
        (``neutral )``) and emit a record anchored on nothing in the document.
        """
        anchor = next((f for f in spec.fields if f.query_id == spec.anchor_query_id), None)
        field_metadata = metadata.get("field_metadata", {})
        if anchor is None or field_metadata.get(f"{spec.task_name}.{anchor.name}", {}).get("choices"):
            return decoded
        return [r for r in decoded if r.anchor_span is None or r.anchor_span[0] >= offset]

    def _candidate_span_probability(
        self,
        candidates,
        sample_index: int,
        query_id: int,
        start: int,
        end: int,
    ) -> float:
        """Return the calibrated score of an exact candidate span."""
        if candidates is None or query_id >= candidates.indices.shape[1]:
            return 0.0
        exact = (
            candidates.valid_mask[sample_index, query_id]
            & (candidates.indices[sample_index, query_id, :, 0] == start)
            & (candidates.indices[sample_index, query_id, :, 1] == end)
        )
        if not bool(exact.any()):
            return 0.0
        probabilities = torch.sigmoid(
            candidates.pair_logits[sample_index, query_id, exact]
            / self.boundary_settings.pair_temperature
        )
        return float(probabilities.max())

    def _should_run_in_engine_entity_coref(
        self, metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        """Whether in-engine ``MentionLink`` clustering can affect outputs or was requested."""
        settings = self.boundary_settings
        if (
            getattr(settings, "entity_coref_threshold", None) is None
            or getattr(self, "mention_link", None) is None
        ):
            return False
        copy_mode = getattr(settings, "record_argument_coref_copy", "all")
        boost = float(getattr(settings, "record_argument_coref_boost", 0.0) or 0.0)
        merge_mode = getattr(settings, "record_merge_coreferent", "off")
        emit_mode = getattr(settings, "record_argument_coref_emit", "all")
        pool_mode = getattr(settings, "record_argument_coref_pool", "off")
        canon_mode = bool(getattr(settings, "record_argument_coref_canonical", False))
        cand_mode = getattr(settings, "entity_coref_candidates", "default")
        if (
            copy_mode != "none"
            or boost > 0.0
            or merge_mode == "link"
            or emit_mode != "all"
            or pool_mode != "off"
            or canon_mode
            or cand_mode != "default"
        ):
            return True
        meta = metadata or {}
        if meta.get("_include_coref") or os.environ.get("COREF_READOUT") == "1":
            return True
        return False

    def _extract_proposer_spans(
        self,
        candidates,
        sample_index: int,
        offset: int,
        start_map,
        end_map,
        text_len: int,
        max_toks: int,
        min_pair_logit: float,
        limit: int = 64,
    ) -> List[Tuple[int, int]]:
        """Top-K non-prefix proposer spans from ``candidates`` sorted by descending pair_logit."""
        if candidates is None:
            return []
        valid = candidates.valid_mask[sample_index]
        logits = candidates.pair_logits[sample_index]
        indices = candidates.indices[sample_index]
        mask = valid & (logits >= min_pair_logit)
        if not bool(mask.any()):
            return []
        flat_logits = logits[mask].detach().float().cpu().tolist()
        flat_spans = indices[mask].detach().cpu().tolist()
        best: Dict[Tuple[int, int], float] = {}
        for lg, (ts_raw, te_raw) in zip(flat_logits, flat_spans):
            ts, te = ts_raw - offset, te_raw - offset
            if not (0 <= ts < te <= text_len):
                continue
            if max_toks > 0 and (te - ts) > max_toks:
                continue
            cs, ce = token_boundaries_to_character_offsets(ts, te, start_map, end_map)
            if cs < ce and lg > best.get((cs, ce), float("-inf")):
                best[(cs, ce)] = lg
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0][0], -item[0][1]))
        return [sp for sp, _ in ranked[:limit]]

    def _build_inference_cluster_context(
        self,
        sample_index: int,
        core: Dict[str, Any],
        candidates,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        entities: Any,
        events: Any = None,
    ) -> Optional[Dict[Tuple[int, int], torch.Tensor]]:
        """Build predicted cluster context for ``RecordHead`` when ``cluster_ctx`` is active.

        ``entities`` and ``events`` are the decoded mentions. Passing neither leaves
        only pronouns, which is not the mention set ``MentionLink`` trains on.
        """
        if (
            self.record_decoder is None
            or getattr(self.record_decoder, "cluster_ctx", None) is None
            or getattr(self, "mention_link", None) is None
        ):
            return None
        settings = self.boundary_settings
        coref_thr = getattr(settings, "entity_coref_threshold", None)
        if coref_thr is None:
            return None
        from gliner2.inference.entity_coref import candidate_mentions, resolve_from_states
        from gliner2.models.boundary.records import build_cluster_context
        from gliner2.processing import coref

        cand_mode = getattr(settings, "entity_coref_candidates", "default")
        extra_spans = None
        if cand_mode == "proposer":
            max_toks = int(getattr(settings, "record_field_max_tokens", 48) or 0)
            min_pair_logit = float(getattr(settings, "record_field_min_pair_logit", -10.0))
            extra_spans = self._extract_proposer_spans(
                candidates, sample_index, offset, start_map, end_map, text_len, max_toks, min_pair_logit
            )
        mentions = candidate_mentions(
            text,
            entities,
            events,
            extra_spans=extra_spans,
            multilingual_pronouns=(cand_mode in ("multilingual", "proposer")),
        )
        doc_states = core["text_states"][sample_index, offset : offset + text_len]
        clusters = [
            c
            for c in resolve_from_states(
                self.mention_link, doc_states, start_map, end_map, mentions, float(coref_thr)
            )
            if len(c) > 1
        ]
        if not clusters:
            return None
        wm = coref.word_mentions(clusters, start_map, end_map, text_len)
        return build_cluster_context(doc_states, wm, offset) or None

    def _inference_cluster_context_active(self) -> bool:
        """Whether this decode should build MentionLink context for ``RecordHead``."""
        if (
            self.record_decoder is None
            or getattr(self.record_decoder, "cluster_ctx", None) is None
            or getattr(self, "mention_link", None) is None
        ):
            return False
        return getattr(self.boundary_settings, "entity_coref_threshold", None) is not None

    def _attach_in_engine_entity_coref(
        self,
        sample: Dict[str, Any],
        sample_index: int,
        core: Dict[str, Any],
        candidates,
        batch,
        offset: int,
        start_map,
        end_map,
        text: str,
        text_len: int,
        threshold: float,
        metadata: Optional[Dict[str, Any]],
        include_confidence: bool,
        include_spans: bool,
        cluster_context: Optional[Dict[Tuple[int, int], torch.Tensor]] = None,
    ) -> None:
        """Cluster candidate mentions from ``core["text_states"]`` and attach to event arguments."""
        if not self._should_run_in_engine_entity_coref(metadata):
            return
        settings = self.boundary_settings
        coref_thr = getattr(settings, "entity_coref_threshold", None)
        from gliner2.inference.argument_coref import (
            attach_argument_clusters,
            dedupe_cluster_arguments,
            pool_cluster_logits,
        )
        from gliner2.inference.entity_coref import (
            candidate_mentions,
            prune_unanchored_clusters,
            resolve_from_states,
        )

        metadata = metadata or {}
        event_names = set(metadata.get("event_order", ()))
        event_block: Dict[str, List[Dict[str, Any]]] = {}
        for k, v in sample.items():
            if k == "entities" or not isinstance(v, list):
                continue
            if k in event_names or (
                v and isinstance(v[0], dict) and "triggers" in v[0] and "arguments" in v[0]
            ):
                event_block[k] = v

        cand_mode = getattr(settings, "entity_coref_candidates", "default")
        max_toks = int(getattr(settings, "record_field_max_tokens", 48) or 0)
        min_pair_logit = float(getattr(settings, "record_field_min_pair_logit", -10.0))
        extra_spans = None
        if cand_mode == "proposer":
            extra_spans = self._extract_proposer_spans(
                candidates, sample_index, offset, start_map, end_map, text_len, max_toks, min_pair_logit
            )
        mentions = candidate_mentions(
            text,
            sample.get("entities"),
            event_block,
            extra_spans=extra_spans,
            multilingual_pronouns=(cand_mode in ("multilingual", "proposer")),
        )
        doc_states = core["text_states"][sample_index, offset : offset + text_len]
        clusters = [
            c
            for c in resolve_from_states(
                self.mention_link, doc_states, start_map, end_map, mentions, float(coref_thr)
            )
            if len(c) > 1
        ]
        if cand_mode == "proposer" and clusters:
            # Anchors = predicted entities + predicted event arguments (exclude bare pronouns).
            anchor_spans: List[Tuple[int, int]] = []
            ents = sample.get("entities")
            if isinstance(ents, list):
                ents = ents[0] if ents and isinstance(ents[0], dict) else {}
            if isinstance(ents, dict):
                for vals in ents.values():
                    if isinstance(vals, list):
                        for sp in vals:
                            if isinstance(sp, dict) and isinstance(sp.get("start"), int) and isinstance(sp.get("end"), int):
                                anchor_spans.append((sp["start"], sp["end"]))
            for evs in event_block.values():
                for ev in evs:
                    if isinstance(ev, dict) and isinstance(ev.get("arguments"), list):
                        for arg in ev["arguments"]:
                            ent = arg.get("entity") if isinstance(arg, dict) else None
                            if isinstance(ent, dict) and isinstance(ent.get("start"), int) and isinstance(ent.get("end"), int):
                                anchor_spans.append((ent["start"], ent["end"]))
            clusters = prune_unanchored_clusters(clusters, anchor_spans)
        sample["coref_clusters"] = clusters
        if not event_block or not clusters:
            if not include_spans:
                self._strip_temporary_spans(sample, include_confidence)
            return

        copy_mode = getattr(settings, "record_argument_coref_copy", "all")
        match_mode = getattr(settings, "record_argument_coref_match", "strict")
        min_score = float(getattr(settings, "record_argument_coref_min_score", 0.0) or 0.0)
        boost = float(getattr(settings, "record_argument_coref_boost", 0.0) or 0.0)
        emit_mode = getattr(settings, "record_argument_coref_emit", "all")
        pool_mode = getattr(settings, "record_argument_coref_pool", "off")
        canon_mode = bool(getattr(settings, "record_argument_coref_canonical", False))

        role_scores: Dict[Tuple[str, Tuple[int, int], str, Tuple[int, int]], float] = {}
        role_cands: Dict[Tuple[str, Tuple[int, int], str], Dict[Tuple[int, int], float]] = {}
        record_specs = getattr(batch, "record_specs", ())
        field_thresholds = {}
        if (
            (copy_mode == "gated" or boost > 0.0 or emit_mode == "best" or pool_mode != "off")
            and candidates is not None
            and sample_index < len(record_specs)
            and record_specs[sample_index]
        ):
            query_states_i = core["query_states"][sample_index]
            sample_ent_role_cache = None
            if (
                (
                    getattr(self.record_decoder, "seed_roles_from_entities", False)
                    or getattr(self.record_decoder, "role_entity_compat", None) is not None
                )
                and hasattr(self.record_decoder, "prepare_entity_role_cache")
            ):
                from gliner2.models.boundary.records import extract_entity_query_ids
                ent_qids = extract_entity_query_ids(batch, sample_index)
                if ent_qids:
                    sample_ent_role_cache = self.record_decoder.prepare_entity_role_cache(
                        query_states_i, candidates, sample_index, ent_qids, doc_offset=offset
                    )
            for _, spec in record_specs[sample_index].items():
                if getattr(spec, "task_type", None) != "events":
                    continue
                rec_thr, field_thresholds[spec.task_name] = _event_thresholds(
                    metadata, spec.task_name, threshold, settings
                )
                fg_kwargs: Dict[str, Any] = {}
                if cluster_context:
                    fg_kwargs["cluster_context"] = cluster_context
                if sample_ent_role_cache is not None:
                    fg_kwargs["entity_role_cache"] = sample_ent_role_cache
                if fg_kwargs:
                    group = self.record_decoder.forward_group(
                        spec, query_states_i, candidates, sample_index, **fg_kwargs
                    )
                else:
                    group = self.record_decoder.forward_group(
                        spec, query_states_i, candidates, sample_index
                    )
                obj_probs = torch.sigmoid(
                    group.object_logits / settings.record_temperature
                ).cpu().tolist()
                f_spans = [sp.cpu().tolist() for sp in group.field_spans]
                f_pair_logits = [
                    lg.detach().cpu().tolist() for lg in (group.field_cand_logits or ())
                ]
                for inst_idx, obj_p in enumerate(obj_probs):
                    if obj_p < rec_thr:
                        continue
                    trig_sp = group.instance_spans[inst_idx]
                    if trig_sp is None:
                        continue
                    t_ts, t_te = trig_sp[0] - offset, trig_sp[1] - offset
                    if not (0 <= t_ts < t_te <= text_len):
                        continue
                    t_cs, t_ce = token_boundaries_to_character_offsets(
                        t_ts, t_te, start_map, end_map
                    )
                    for f_idx, fspec in enumerate(group.field_specs):
                        if fspec.cardinality.is_scalar:
                            continue
                        c_logits = group.assign_logits[f_idx][inst_idx, 1:].detach().cpu()
                        if c_logits.numel() == 0:
                            continue
                        c_probs = torch.sigmoid(
                            c_logits / settings.record_temperature
                        ).tolist()
                        pair_logits_f = (
                            f_pair_logits[f_idx] if f_idx < len(f_pair_logits) else None
                        )
                        for c_i, (ts_raw, te_raw) in enumerate(f_spans[f_idx]):
                            ts, te = ts_raw - offset, te_raw - offset
                            if not (0 <= ts < te <= text_len):
                                continue
                            if max_toks > 0 and (te - ts) > max_toks:
                                continue
                            if (
                                pair_logits_f is not None
                                and te_raw > offset
                                and pair_logits_f[c_i] < min_pair_logit
                            ):
                                continue
                            cs, ce = token_boundaries_to_character_offsets(
                                ts, te, start_map, end_map
                            )
                            key = (spec.task_name, (t_cs, t_ce), fspec.name, (cs, ce))
                            p_val = c_probs[c_i]
                            if p_val > role_scores.get(key, 0.0):
                                role_scores[key] = p_val
                            cmap = role_cands.setdefault(
                                (spec.task_name, (t_cs, t_ce), fspec.name), {}
                            )
                            if p_val > cmap.get((cs, ce), 0.0):
                                cmap[(cs, ce)] = p_val

            # Lever 2A: Cluster co-evidence rescue when >=2 coreferent mentions in the
            # candidate pool support the same (event, trigger, role) below field_threshold.
            if boost > 0.0:
                for etype, ev_list in event_block.items():
                    if etype not in field_thresholds:
                        continue
                    fld_thr = field_thresholds[etype]
                    support_floor = max(min_score, fld_thr * 0.5)
                    for ev in ev_list:
                        if not isinstance(ev, dict):
                            continue
                        trigs = ev.get("triggers") or []
                        t_sp = (
                            (trigs[0]["start"], trigs[0]["end"])
                            if trigs
                            and isinstance(trigs[0], dict)
                            and isinstance(trigs[0].get("start"), int)
                            and isinstance(trigs[0].get("end"), int)
                            else None
                        )
                        if t_sp is None:
                            continue
                        args = ev.setdefault("arguments", [])
                        present = {
                            (a.get("role"), (a["entity"]["start"], a["entity"]["end"]))
                            for a in args
                            if isinstance(a, dict)
                            and isinstance(a.get("entity"), dict)
                            and isinstance(a["entity"].get("start"), int)
                        }
                        for (et, ts, role), cmap in role_cands.items():
                            if et != etype or ts != t_sp:
                                continue
                            for ci, cluster in enumerate(clusters):
                                scored = [
                                    (m, cmap[(m["start"], m["end"])])
                                    for m in cluster
                                    if (m["start"], m["end"]) in cmap
                                ]
                                if len(scored) < 2:
                                    continue
                                scored.sort(key=lambda x: x[1], reverse=True)
                                best_m, best_p = scored[0]
                                _, sec_p = scored[1]
                                if (
                                    best_p < fld_thr
                                    and sec_p >= support_floor
                                    and (best_p + boost * sec_p) >= fld_thr
                                ):
                                    bsp = (best_m["start"], best_m["end"])
                                    if (role, bsp) not in present:
                                        ent_dict: Dict[str, Any] = {
                                            "text": best_m["text"],
                                            "start": bsp[0],
                                            "end": bsp[1],
                                        }
                                        if include_confidence:
                                            ent_dict["confidence"] = best_p
                                        args.append({
                                            "role": role,
                                            "entity": ent_dict,
                                            "coref_cluster": ci,
                                        })
                                        present.add((role, bsp))

        wrapper = {"event_extraction": event_block, "coref_clusters": clusters}
        attach_argument_clusters(
            wrapper,
            match_mode=match_mode,
            copy_mode=copy_mode,
            min_member_score=min_score,
            role_scores=role_scores if role_scores else None,
            include_canonical=canon_mode,
        )
        dropped = (
            dedupe_cluster_arguments(wrapper, role_scores=role_scores if role_scores else None)
            if emit_mode == "best"
            else 0
        )
        rescued = (
            pool_cluster_logits(
                wrapper,
                role_scores,
                field_thresholds,
                method=pool_mode,
                include_confidence=include_confidence,
            )
            if pool_mode != "off"
            else 0
        )
        if emit_mode != "all" or pool_mode != "off":
            stats = getattr(self, "_argument_coref_stats", None)
            if stats is None:
                stats = {"samples": 0, "dropped": 0, "rescued": 0, "logged_mode": None}
                self._argument_coref_stats = stats
            stats["samples"] += 1
            stats["dropped"] += dropped
            stats["rescued"] += rescued
            mode_key = (emit_mode, pool_mode)
            if stats["logged_mode"] != mode_key:
                stats["logged_mode"] = mode_key
                logger.info(
                    "[argument-coref-decode] emit=%s pool=%s (first active sample: dropped=%d rescued=%d)",
                    emit_mode,
                    pool_mode,
                    dropped,
                    rescued,
                )
        if not include_spans:
            self._strip_temporary_spans(sample, include_confidence)

    @staticmethod
    def _strip_temporary_spans(sample: Dict[str, Any], include_confidence: bool) -> None:
        """Strip temporary ``start``/``end`` offsets added for in-engine coref when ``include_spans=False``."""
        from gliner2.inference.chunking import _strip_span_metadata

        for k in list(sample.keys()):
            if k == "coref_clusters":
                continue
            sample[k] = _strip_span_metadata(sample[k], include_confidence=include_confidence, include_spans=False)


__all__ = ["BoundaryExtractor"]
