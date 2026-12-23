"""Instance Formation and Record Disambiguation: schema-neutral record specs.

This module is the operational core of the "replace ``count_pred`` with instance
identity and field-to-instance assignment" contract for the boundary
architecture. It is deliberately torch-free so it can be reused by the
processor, target builder, model, and inference engine without pulling in the ML
stack.

Three record-formation modes are supported, selected per schema group:

* ``natural``    - one instance per detected anchor mention; non-anchor fields
  are assigned to anchors by sparse edge scores.
* ``latent``     - no declared anchor; a learned selector chooses which field /
  mention seeds each instance, supervised only by record grouping.
* ``anchorless`` - document-conditioned learned instance queries predict
  object/``NO_OBJECT`` plus one candidate pointer per field.

The central operational point: record *count* is never predicted directly. It is
**derived** from the set of instances selected by global decoding.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# Task types supported by the boundary record decoder. Sparse relation decoding
# is a separate deferred surface, so relation groups must not be compiled into
# record specs merely because a raw schema supplies record_metadata.
RECORD_TASK_TYPES = ("json_structures",)

VALID_MODES = ("natural", "latent", "anchorless")
VALID_OCCURRENCE_POLICIES = ("all", "first", "error_on_ambiguous", "latent_all")


class FieldCardinality(str, Enum):
    """How many mentions a field may bind within a single record instance."""

    OPTIONAL_ONE = "optional_one"   # 0 or 1 (scalar, may be ABSENT)
    REQUIRED_ONE = "required_one"   # exactly 1 (scalar, never ABSENT)
    ZERO_OR_MORE = "zero_or_more"   # list, may be empty
    ONE_OR_MORE = "one_or_more"     # list, at least one

    @property
    def is_scalar(self) -> bool:
        return self in (FieldCardinality.OPTIONAL_ONE, FieldCardinality.REQUIRED_ONE)

    @property
    def is_multi(self) -> bool:
        return not self.is_scalar

    @property
    def allows_absent(self) -> bool:
        return self in (FieldCardinality.OPTIONAL_ONE, FieldCardinality.ZERO_OR_MORE)


def _event_record_cfg(queries) -> Dict[str, Any]:
    """The record config an events group implies, without any stored metadata.

    Events never emit ``record_metadata`` -- ``InputExample.to_dict`` builds it only from
    ``Structure`` objects -- but an events group does not need it: the shape is fixed by
    construction. ``_process_events`` builds ``field_names = ["trigger"] + roles``, so
    role_index 0 is always the trigger and is always the anchor, and the remaining roles
    take the default multi-filler cardinality (a role legitimately has several fillers).

    Synthesizing it here rather than storing it per record is what keeps this from being a
    corpus rebuild across RAMS, CASIE, WikiEvents, MAVEN, DuEE and CMNEE alike.
    """
    return {"mode": "natural", "anchor": queries[0].role_name, "fields": {}}


def _default_cardinality(dtype: Optional[str], is_anchor: bool) -> FieldCardinality:
    if is_anchor:
        return FieldCardinality.REQUIRED_ONE
    if dtype == "str":
        return FieldCardinality.OPTIONAL_ONE
    return FieldCardinality.ZERO_OR_MORE


# =============================================================================
# Immutable specs (compiled once per sample, consumed by model + engine)
# =============================================================================

@dataclass(frozen=True)
class RecordFieldSpec:
    """One field of a record schema, bound to its boundary query id."""

    query_id: int
    name: str
    role_index: int
    cardinality: FieldCardinality = FieldCardinality.OPTIONAL_ONE
    is_anchor: bool = False
    exclusive: bool = False   # a mention bound here cannot bind elsewhere
    max_fillers: Optional[int] = None

    def __post_init__(self) -> None:
        if self.max_fillers is not None and (
            isinstance(self.max_fillers, bool) or self.max_fillers < 1
        ):
            raise ValueError(
                f"field {self.name!r} max_fillers must be None or int >= 1, "
                f"got {self.max_fillers!r}"
            )

    @property
    def is_scalar(self) -> bool:
        return self.cardinality.is_scalar

    @property
    def allows_absent(self) -> bool:
        return self.cardinality.allows_absent


@dataclass(frozen=True)
class RecordSpec:
    """A record/event schema group compiled against a concrete query layout."""

    task_index: int
    task_name: str
    task_type: str
    mode: str
    fields: Tuple[RecordFieldSpec, ...]
    anchor_query_id: Optional[int] = None
    occurrence_policy: str = "latent_all"
    within_instance_role_exclusive: Optional[bool] = None
    shared_role_pairs: Tuple[Tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"unknown record mode {self.mode!r}")
        if self.occurrence_policy not in VALID_OCCURRENCE_POLICIES:
            raise ValueError(
                f"unknown occurrence_policy {self.occurrence_policy!r}"
            )
        if self.mode == "natural":
            if self.anchor_query_id is None:
                raise ValueError(
                    f"record {self.task_name!r} mode='natural' requires an anchor"
                )
            if not any(f.is_anchor and f.query_id == self.anchor_query_id
                       for f in self.fields):
                raise ValueError(
                    f"record {self.task_name!r} anchor_query_id "
                    f"{self.anchor_query_id} does not match any anchor field"
                )
        else:
            if self.anchor_query_id is not None:
                raise ValueError(
                    f"record {self.task_name!r} mode={self.mode!r} must not "
                    "declare a fixed anchor query"
                )

    @property
    def field_query_ids(self) -> Tuple[int, ...]:
        return tuple(f.query_id for f in self.fields)

    def field_for_query(self, query_id: int) -> Optional[RecordFieldSpec]:
        for f in self.fields:
            if f.query_id == query_id:
                return f
        return None


# =============================================================================
# Record metadata normalization (schema dict <-> validated form)
# =============================================================================

def structure_field_dtypes(schema: Optional[Mapping[str, Any]]) -> Dict[str, Dict[str, str]]:
    """``{task_name: {field_name: dtype}}`` for a schema dict, from either carrier.

    WHY THIS EXISTS. `compile_record_specs` has always accepted `field_dtypes` and
    `_default_cardinality` has always mapped ``dtype == "str"`` to a SCALAR cardinality --
    but `field_dtypes_list` was a parameter no caller ever passed. So every non-anchor
    field compiled ZERO_OR_MORE whatever its declared dtype, and only the greedy decoder
    looked right, because it re-read the dtype at format time
    (`engine.py`: ``is_scalar = fspec.cardinality.is_scalar or dtype == "str"``). The joint
    decoder had no such rescue and emitted lists where greedy emitted scalars -- and the
    beam's scalar machinery (``logit - absent``, ``slot=role``) never engaged at all.

    Two carriers because there are two ways to declare a structure, and both are supported
    input: the fluent builder writes `field_dtypes` in `Schema.build()`, and a raw dict
    schema may spell its fields as ``[{"name": ..., "dtype": ...}]``.
    """
    if not isinstance(schema, Mapping):
        return {}
    declared = schema.get("field_dtypes")
    if isinstance(declared, Mapping):
        return {str(task): {str(f): str(d) for f, d in fields.items()}
                for task, fields in declared.items()
                if isinstance(fields, Mapping)}
    out: Dict[str, Dict[str, str]] = {}
    for item in schema.get("json_structures") or []:
        if not isinstance(item, Mapping):
            continue
        for task, fields in item.items():
            if not isinstance(fields, (list, tuple)):
                continue
            for f in fields:
                if isinstance(f, Mapping) and f.get("name") and f.get("dtype"):
                    out.setdefault(str(task), {})[str(f["name"])] = str(f["dtype"])
    return out


def normalize_record_metadata(
    raw: Optional[Mapping[str, Any]],
    *,
    field_dtypes: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Validate and canonicalize a schema ``record_metadata`` mapping.

    ``raw`` maps a record/task name to a config with keys ``mode``, optional
    ``anchor``, optional ``occurrence_policy`` and optional per-field ``fields``
    metadata (``cardinality``, ``exclusive``). ``field_dtypes`` optionally maps
    ``task_name -> {field_name -> dtype}`` so cardinality defaults can follow the
    declared dtype. Returns a fully-populated, JSON-serializable dict.

    Absence of an entry means the record group keeps legacy behavior; this
    function never invents a mode for groups the user did not annotate.
    """
    if not raw:
        return {}
    field_dtypes = field_dtypes or {}
    out: Dict[str, Dict[str, Any]] = {}
    for name, cfg in raw.items():
        if not isinstance(cfg, Mapping):
            raise ValueError(f"record_metadata[{name!r}] must be a mapping")
        mode = cfg.get("mode")
        if mode is None:
            continue  # unannotated -> legacy
        if mode not in VALID_MODES:
            raise ValueError(
                f"record_metadata[{name!r}].mode must be one of {VALID_MODES}, "
                f"got {mode!r}"
            )
        anchor = cfg.get("anchor")
        if mode == "natural" and not anchor:
            raise ValueError(
                f"record_metadata[{name!r}] mode='natural' requires 'anchor'"
            )
        if mode != "natural" and anchor:
            raise ValueError(
                f"record_metadata[{name!r}] mode={mode!r} must not set 'anchor'"
            )
        policy = cfg.get("occurrence_policy", "latent_all")
        if policy not in VALID_OCCURRENCE_POLICIES:
            raise ValueError(
                f"record_metadata[{name!r}].occurrence_policy must be one of "
                f"{VALID_OCCURRENCE_POLICIES}, got {policy!r}"
            )
        dtypes = field_dtypes.get(name, {})
        fields_cfg_in = cfg.get("fields", {}) or {}
        fields_cfg_out: Dict[str, Dict[str, Any]] = {}
        for fname, fcfg in fields_cfg_in.items():
            fcfg = fcfg or {}
            is_anchor = bool(anchor) and fname == anchor
            card = fcfg.get("cardinality")
            if card is None:
                card = _default_cardinality(dtypes.get(fname), is_anchor).value
            elif card not in {c.value for c in FieldCardinality}:
                raise ValueError(
                    f"record_metadata[{name!r}].fields[{fname!r}].cardinality "
                    f"invalid: {card!r}"
                )
            fields_cfg_out[fname] = {
                "cardinality": card,
                "exclusive": bool(fcfg.get("exclusive", False)),
            }
            max_fillers = fcfg.get("max_fillers")
            if max_fillers is not None:
                if isinstance(max_fillers, bool) or not isinstance(max_fillers, int) or max_fillers < 1:
                    raise ValueError(
                        f"record_metadata[{name!r}].fields[{fname!r}].max_fillers "
                        f"must be int >= 1, got {max_fillers!r}"
                    )
                fields_cfg_out[fname]["max_fillers"] = int(max_fillers)
        entry_out: Dict[str, Any] = {
            "mode": mode,
            "anchor": anchor,
            "occurrence_policy": policy,
            "fields": fields_cfg_out,
        }
        role_excl = cfg.get("within_instance_role_exclusive")
        if role_excl is not None:
            if not isinstance(role_excl, bool):
                raise ValueError(
                    f"record_metadata[{name!r}].within_instance_role_exclusive "
                    f"must be a bool, got {role_excl!r}"
                )
            entry_out["within_instance_role_exclusive"] = role_excl
        raw_pairs = cfg.get("shared_role_pairs")
        if raw_pairs:
            if not isinstance(raw_pairs, (list, tuple)):
                raise ValueError(
                    f"record_metadata[{name!r}].shared_role_pairs must be a sequence of role pairs"
                )
            norm_pairs = set()
            for pair in raw_pairs:
                if (
                    not isinstance(pair, (list, tuple))
                    or len(pair) != 2
                    or not all(isinstance(r, str) and r.strip() for r in pair)
                    or pair[0] == pair[1]
                ):
                    raise ValueError(
                        f"record_metadata[{name!r}].shared_role_pairs entries must be "
                        f"pairs of distinct role names, got {pair!r}"
                    )
                a, b = sorted((pair[0], pair[1]))
                norm_pairs.add((a, b))
            entry_out["shared_role_pairs"] = [list(p) for p in sorted(norm_pairs)]
        out[name] = entry_out
    return out


# =============================================================================
# Compilation against a concrete query layout
# =============================================================================

def compile_record_specs(
    *,
    query_layout,
    record_metadata: Optional[Mapping[str, Any]],
    field_dtypes: Optional[Mapping[str, Mapping[str, str]]] = None,
    event_records: bool = False,
) -> Dict[int, RecordSpec]:
    """Compile ``record_metadata`` into ``RecordSpec`` objects keyed by task_index.

    ``event_records`` opts event groups in, synthesizing their config (see
    :func:`_event_record_cfg`). **Off by default and deliberately so** -- it changes what
    the record head is supervised on, so the defaults reproduce the older numbers. It is
    what lifts the one-instance-per-event-type cap, which costs 78.8% of gold instances on
    CASIE, 62.5% on WikiEvents and 38.3% on MAVEN, and exactly 0.0% on RAMS (100%
    single-event documents). Sized in JOINT_IE_SCALING, Tier 2.

    Only groups with an explicit mode are compiled; everything else is left to
    the legacy path. Field order/query ids come from the concrete
    ``query_layout`` so the result is correct even when training shuffles task
    and field order.
    """
    normalized = normalize_record_metadata(record_metadata, field_dtypes=field_dtypes)
    if not normalized and not event_records:
        return {}

    # Group extractive queries by (task_index, task_name).
    by_task: Dict[int, List[Any]] = {}
    task_names: Dict[int, str] = {}
    task_types: Dict[int, str] = {}
    for q in query_layout.queries:
        if not q.extractive:
            continue
        by_task.setdefault(q.task_index, []).append(q)
        task_names[q.task_index] = q.task_name
        task_types[q.task_index] = q.task_type

    specs: Dict[int, RecordSpec] = {}
    for task_index, queries in by_task.items():
        name = task_names[task_index]
        task_type = task_types[task_index]
        is_event = task_type == "events"
        if task_type not in RECORD_TASK_TYPES and not (event_records and is_event):
            continue
        queries = sorted(queries, key=lambda q: q.role_index)
        cfg = normalized.get(name)
        if cfg is None and event_records and is_event:
            cfg = _event_record_cfg(queries)
        if cfg is None:
            continue
        mode = cfg["mode"]
        anchor_name = cfg.get("anchor")
        fields_cfg = cfg.get("fields", {})
        fields: List[RecordFieldSpec] = []
        anchor_query_id: Optional[int] = None
        for q in queries:
            fcfg = fields_cfg.get(q.role_name, {})
            is_anchor = mode == "natural" and q.role_name == anchor_name
            card_raw = fcfg.get("cardinality")
            card = (
                FieldCardinality(card_raw)
                if card_raw is not None
                else _default_cardinality(
                    (field_dtypes or {}).get(name, {}).get(q.role_name),
                    is_anchor,
                )
            )
            fields.append(
                RecordFieldSpec(
                    query_id=q.query_id,
                    name=q.role_name,
                    role_index=q.role_index,
                    cardinality=card,
                    is_anchor=is_anchor,
                    exclusive=bool(fcfg.get("exclusive", False)),
                    max_fillers=fcfg.get("max_fillers"),
                )
            )
            if is_anchor:
                anchor_query_id = q.query_id
        if mode == "natural" and anchor_query_id is None:
            raise ValueError(
                f"record {name!r} declares anchor {anchor_name!r} but no matching "
                f"field query was found in the layout; the extractive fields present "
                f"are {[q.role_name for q in queries]}"
            )
        specs[task_index] = RecordSpec(
            task_index=task_index,
            task_name=name,
            task_type=task_types[task_index],
            mode=mode,
            fields=tuple(fields),
            anchor_query_id=anchor_query_id,
            occurrence_policy=cfg.get("occurrence_policy", "latent_all"),
            within_instance_role_exclusive=cfg.get("within_instance_role_exclusive"),
            shared_role_pairs=tuple(
                (str(a), str(b)) for a, b in cfg.get("shared_role_pairs", ())
            ),
        )
    return specs


__all__ = [
    "RECORD_TASK_TYPES",
    "VALID_MODES",
    "VALID_OCCURRENCE_POLICIES",
    "FieldCardinality",
    "RecordFieldSpec",
    "RecordSpec",
    "normalize_record_metadata",
    "compile_record_specs",
    "structure_field_dtypes",
]
