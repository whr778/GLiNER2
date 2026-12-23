"""
Torch-free schema and validator primitives.

This module contains the Schema builder, StructureBuilder, and RegexValidator
classes that have no dependency on torch, transformers, or any ML libraries.
They can be used standalone for schema construction, validation, and
serialization without installing the ``[local]`` extras.
"""

from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Literal, Optional, Pattern, Tuple, Union

from pydantic import BaseModel

from gliner2.inference.schema_model import SchemaInput


# Beyond this many distinct labels a dimension is open-vocabulary, not a fixed
# ontology: the broad gliner corpora carry ~19k-40k distinct entity strings, so
# unioning them yields a meaningless "schema". Its concrete labels are omitted
# (not capped -- a truncated list would look like a complete ontology) and the
# task type is instead recorded under the ``open_vocab`` marker. The largest
# curated ontology here is docee at 356 entity types, so 1000 keeps real
# ontologies with generous headroom.
_OPEN_VOCAB_LIMIT = 1000

# Wildcard tokens ("*" or "any") expand to the 125-type general-domain entity taxonomy
# from tools/data/synthetic/schema_spec.py (and tools/train/config/menus/news55.json).
ENTITY_WILDCARD_TOKENS = frozenset({"*", "any"})

DEFAULT_OPEN_VOCAB_ENTITIES: Tuple[str, ...] = (
    # people and roles (14)
    "person", "job title", "nationality", "ethnic group", "religious group",
    "political affiliation", "academic degree", "military rank", "occupation",
    "family relationship", "pseudonym", "honorific", "team role", "witness",
    # organizations (12)
    "organization", "company", "government agency", "political party",
    "non-profit organization", "educational institution", "sports team",
    "media outlet", "military unit", "criminal organization", "trade union",
    "regulatory body",
    # places (12)
    "location", "geopolitical entity", "facility", "address", "region",
    "body of water", "mountain", "road", "airport", "landmark", "border",
    "postal code",
    # time (7)
    "date", "time", "duration", "frequency", "age", "era", "deadline",
    # numbers and measures (13)
    "money", "quantity", "percent", "ordinal", "cardinal", "measurement",
    "temperature", "distance", "weight", "area", "speed", "voltage", "dosage",
    # products and works (13)
    "product", "work of art", "book", "film", "song", "software", "brand",
    "model number", "vehicle", "aircraft", "vessel", "video game", "publication",
    # legal (10)
    "law", "court case", "contract", "patent", "regulation", "crime",
    "sentence", "license", "treaty", "verdict",
    # science, medicine, nature (16)
    "disease", "symptom", "medication", "chemical", "organism", "gene",
    "protein", "medical procedure", "anatomical structure", "species",
    "mineral", "clinical trial", "diagnosis", "pathogen", "vaccine", "allergen",
    # technology (10)
    "programming language", "algorithm", "hardware component", "protocol",
    "file format", "database", "operating system", "api", "framework",
    "security vulnerability",
    # finance (9)
    "currency", "stock ticker", "financial instrument", "tax", "credit rating",
    "market index", "interest rate", "fiscal quarter", "budget line",
    # events and misc (9)
    "event", "holiday", "conference", "sports competition", "natural disaster",
    "war", "award", "language", "weapon",
)


def expand_entity_wildcards(entities: Any) -> Any:
    """Expand ``"*"`` or ``"any"`` in an entities specification to :data:`DEFAULT_OPEN_VOCAB_ENTITIES`."""
    if isinstance(entities, str):
        if entities.strip().lower() in ENTITY_WILDCARD_TOKENS:
            return list(DEFAULT_OPEN_VOCAB_ENTITIES)
        return entities
    if isinstance(entities, (list, tuple)):
        out: List[Any] = []
        seen: set = set()
        for item in entities:
            if isinstance(item, str) and item.strip().lower() in ENTITY_WILDCARD_TOKENS:
                for default_ent in DEFAULT_OPEN_VOCAB_ENTITIES:
                    cf = default_ent.casefold()
                    if cf not in seen:
                        seen.add(cf)
                        out.append(default_ent)
            else:
                key = item.casefold() if isinstance(item, str) else None
                if key is not None:
                    if key not in seen:
                        seen.add(key)
                        out.append(item)
                else:
                    out.append(item)
        return out
    if isinstance(entities, dict):
        if any(isinstance(k, str) and k.strip().lower() in ENTITY_WILDCARD_TOKENS for k in entities):
            out_dict: Dict[str, Any] = OrderedDict()
            seen_cf: set = set()
            for k, v in entities.items():
                if not (isinstance(k, str) and k.strip().lower() in ENTITY_WILDCARD_TOKENS):
                    if isinstance(k, str):
                        seen_cf.add(k.casefold())
            for k, v in entities.items():
                if isinstance(k, str) and k.strip().lower() in ENTITY_WILDCARD_TOKENS:
                    cfg = v if isinstance(v, dict) else ({} if not v else {"description": v})
                    for default_ent in DEFAULT_OPEN_VOCAB_ENTITIES:
                        cf = default_ent.casefold()
                        if cf not in seen_cf:
                            seen_cf.add(cf)
                            out_dict[default_ent] = dict(cfg)
                else:
                    out_dict[k] = v
            return out_dict
        return entities
    return entities


# Extraction output is a FLAT namespace: these three are fixed container keys, while
# classification TASK names and structure NAMES are hoisted to the top level beside them.
# So user-chosen names compete with these and with each other, and every collision used to
# resolve by SILENT LOSS -- measured on a real model: a classification task named
# ``entities`` replaced the whole entity block with a label string; a structure sharing a
# name with a task was dropped entirely. Nothing raised, at build time or at extraction, and
# eval then mis-scored both heads because it reads a classification from ``pred[task]``.
# Scanned across 130 corpora before adding this: nothing in the repository collides.
_RESERVED_OUTPUT_KEYS = ("entities", "relation_extraction", "event_extraction")

# Eval build order from SchemaTransformer._infer_from_json, under the key names
# config.json already uses. `structures` is that file's name for `json_structures`.
# Training may permute groups when shuffle_task_order is on; this schema must not.
_DEFAULT_SCHEMA_TASK_KEYS = (
    "structures",
    "entities",
    "relations",
    "events",
    "classifications",
)


def order_default_schema(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return ``default_schema`` with task groups in eval build order.

    ``open_vocab`` and any other key stay after those groups, in the order
    they already had. An empty schema stays empty.
    """
    if not schema:
        return {}
    ordered: Dict[str, Any] = {}
    for key in _DEFAULT_SCHEMA_TASK_KEYS:
        if key in schema:
            ordered[key] = schema[key]
    for key, value in schema.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def _classification_entries(labels_by_task: Dict[str, set], multi_label_tasks: set) -> List[Dict[str, Any]]:
    """A task stays multi-label if any source declares it multi-label."""
    entries = []
    for task, labels in sorted(labels_by_task.items()):
        if 2 <= len(labels) <= _OPEN_VOCAB_LIMIT:
            entry = {"task": task, "labels": sorted(labels)}
            if task in multi_label_tasks:
                entry["multi_label"] = True
            entries.append(entry)
    return entries


def derive_schema(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Union a multi-task extraction schema from the gold ``output`` of records.

    Collects every entity label, every event type with its argument roles, every
    relation name, and every classification task + labels seen across the records.
    Trigger-only event types have an empty role list, matching eval. A dimension
    with more than ``_OPEN_VOCAB_LIMIT`` distinct labels is open-vocabulary: its
    concrete labels are omitted and the task type is listed under an ``open_vocab``
    marker instead, so consumers still see the model does that task (and can
    scaffold the field) while the concrete dims stay runnable. ``Schema.from_dict``
    ignores ``open_vocab``. Used to co-locate the schema a model was trained on
    into its config, and by the viewer to derive corpus presets. Task-group
    keys are emitted in eval build order.
    """
    from collections import Counter

    entities: set = set()
    events: Dict[str, set] = {}
    event_descs: Dict[str, str] = {}
    event_role_descs: Dict[str, Dict[str, str]] = {}
    relations: set = set()
    classifications: Dict[str, set] = {}
    multi_label_tasks = set()
    struct_fields: Dict[str, List[str]] = {}
    struct_meta: Dict[str, Counter] = {}
    for rec in records:
        out = (rec or {}).get("output") or {}
        for src in (out.get("event_descriptions"), (rec or {}).get("event_descriptions")):
            if isinstance(src, dict):
                for etype, desc in src.items():
                    if isinstance(etype, str) and isinstance(desc, str) and desc.strip() and etype not in event_descs:
                        event_descs[etype] = desc.strip()
        for src in (out.get("event_role_descriptions"), (rec or {}).get("event_role_descriptions")):
            if isinstance(src, dict):
                for etype, rmap in src.items():
                    if not isinstance(etype, str) or not isinstance(rmap, dict):
                        continue
                    dst = event_role_descs.setdefault(etype, {})
                    for role, desc in rmap.items():
                        if isinstance(role, str) and isinstance(desc, str) and desc.strip() and role not in dst:
                            dst[role] = desc.strip()
        ents = out.get("entities") or {}
        if isinstance(ents, dict):
            entities.update(k for k in ents if isinstance(k, str))
        elif isinstance(ents, list):
            for item in ents:
                if isinstance(item, dict):
                    entities.update(k for k in item if isinstance(k, str))
                elif isinstance(item, str):
                    entities.add(item)
        for ev in out.get("events") or []:
            if not isinstance(ev, dict):
                continue
            etype = ev.get("event_type")
            if not etype:
                continue
            roles = events.setdefault(etype, set())
            args = ev.get("arguments") or []
            if isinstance(args, dict):
                roles.update(r for r in args if isinstance(r, str) and r)
            elif isinstance(args, list):
                for arg in args:
                    if isinstance(arg, dict) and arg.get("role"):
                        roles.add(arg["role"])
        for etype, rlist in (out.get("absent_events") or {}).items():
            if etype and isinstance(rlist, list):
                events.setdefault(etype, set()).update(r for r in rlist if isinstance(r, str) and r)
        for rel in out.get("relations") or []:
            if isinstance(rel, dict):
                if isinstance(rel.get("relation"), str) and ("head" in rel or "tail" in rel):
                    relations.add(rel["relation"])
                else:
                    relations.update(k for k in rel if isinstance(k, str))
            elif isinstance(rel, str):
                relations.add(rel)
        for c in out.get("classifications") or []:
            if isinstance(c, dict) and c.get("task") and c.get("labels"):
                classifications.setdefault(c["task"], set()).update(c["labels"])
                if c.get("multi_label"):
                    multi_label_tasks.add(c["task"])
        rmeta = out.get("record_metadata") if isinstance(out.get("record_metadata"), dict) else {}
        for inst in out.get("json_structures") or []:
            if not isinstance(inst, dict):
                continue
            for sname, body in inst.items():
                if not isinstance(sname, str) or not isinstance(body, dict):
                    continue
                known = struct_fields.setdefault(sname, [])
                for fname in body:
                    if isinstance(fname, str) and fname not in known:
                        known.append(fname)
                declared = rmeta.get(sname)
                if isinstance(declared, dict):
                    key = (declared.get("mode"), declared.get("anchor"), declared.get("occurrence_policy"))
                    struct_meta.setdefault(sname, Counter())[key] += 1

    schema: Dict[str, Any] = {}
    open_vocab: list = []
    if len(entities) > _OPEN_VOCAB_LIMIT:
        open_vocab.append("entities")
    elif entities:
        schema["entities"] = sorted(entities)
    if len(events) > _OPEN_VOCAB_LIMIT:
        open_vocab.append("events")
    elif events:
        schema["events"] = {t: sorted(events[t]) for t in sorted(events)}
        kept_ed = {t: event_descs[t] for t in sorted(events) if t in event_descs}
        if kept_ed:
            schema["event_descriptions"] = kept_ed
        kept_erd: Dict[str, Dict[str, str]] = {}
        for t in sorted(events):
            rmap = event_role_descs.get(t) or {}
            sub = {r: rmap[r] for r in sorted(rmap)}
            if sub:
                kept_erd[t] = sub
        if kept_erd:
            schema["event_role_descriptions"] = kept_erd
    if len(relations) > _OPEN_VOCAB_LIMIT:
        open_vocab.append("relations")
    elif relations:
        # relations schema is a list of relation names (Schema.from_dict form).
        schema["relations"] = sorted(relations)
    entries = _classification_entries(classifications, multi_label_tasks)
    if entries:
        schema["classifications"] = entries
    if any(len(labels) > _OPEN_VOCAB_LIMIT for labels in classifications.values()):
        open_vocab.append("classifications")
    if len(struct_fields) > _OPEN_VOCAB_LIMIT:
        open_vocab.append("structures")
    elif struct_fields:
        structures: Dict[str, Any] = {}
        for sname in sorted(struct_fields):
            fields = struct_fields[sname]
            if not fields:
                continue
            spec: Dict[str, Any] = {"fields": [{"name": f, "dtype": "str"} for f in fields]}
            counts = struct_meta.get(sname)
            if counts:
                mode, anchor, occ = counts.most_common(1)[0][0]
                if mode:
                    spec["mode"] = mode
                if anchor and anchor in fields:
                    spec["anchor"] = anchor
                if occ:
                    spec["occurrence_policy"] = occ
            structures[sname] = spec
        if structures:
            schema["structures"] = structures
    # Task types seen in training but too open-vocabulary to pin to a label set:
    # recorded (not dropped) so consumers advertise the capability and scaffold the
    # field. Concrete dims above stay runnable; Schema.from_dict ignores this key.
    if open_vocab:
        schema["open_vocab"] = open_vocab
    return order_default_schema(schema)


def merge_schemas(
    base_schema: Optional[Dict[str, Any]],
    added_schema: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Union two ``default_schema`` dicts, respecting ``open_vocab`` and ``_OPEN_VOCAB_LIMIT``.

    Task-group keys come back in eval build order.
    """
    base = dict(base_schema or {})
    added = dict(added_schema or {})
    if not base:
        return order_default_schema(dict(added))
    if not added:
        return order_default_schema(dict(base))

    out: Dict[str, Any] = {}
    open_vocab: List[str] = []
    ov_in = set(base.get("open_vocab") or ()) | set(added.get("open_vocab") or ())

    def _merge_list_dim(dim: str) -> None:
        if dim in ov_in:
            open_vocab.append(dim)
            return
        items = sorted(set(base.get(dim) or ()) | set(added.get(dim) or ()))
        if len(items) > _OPEN_VOCAB_LIMIT:
            open_vocab.append(dim)
        elif items:
            out[dim] = items

    _merge_list_dim("entities")

    if "events" in ov_in:
        open_vocab.append("events")
    else:
        ev_map: Dict[str, set] = {}
        for src in (base.get("events") or {}, added.get("events") or {}):
            if isinstance(src, dict):
                for etype, roles in src.items():
                    ev_map.setdefault(etype, set()).update(roles or ())
        if len(ev_map) > _OPEN_VOCAB_LIMIT:
            open_vocab.append("events")
        elif ev_map:
            out["events"] = {t: sorted(ev_map[t]) for t in sorted(ev_map)}
            merged_ed: Dict[str, str] = {}
            for src in (base.get("event_descriptions") or {}, added.get("event_descriptions") or {}):
                if isinstance(src, dict):
                    for t, desc in src.items():
                        if t in ev_map and isinstance(desc, str) and desc.strip() and t not in merged_ed:
                            merged_ed[t] = desc.strip()
            if merged_ed:
                out["event_descriptions"] = {t: merged_ed[t] for t in sorted(merged_ed)}
            merged_erd: Dict[str, Dict[str, str]] = {}
            for src in (base.get("event_role_descriptions") or {}, added.get("event_role_descriptions") or {}):
                if isinstance(src, dict):
                    for t, rmap in src.items():
                        if t not in ev_map or not isinstance(rmap, dict):
                            continue
                        dst = merged_erd.setdefault(t, {})
                        for r, desc in rmap.items():
                            if r in ev_map[t] and isinstance(desc, str) and desc.strip() and r not in dst:
                                dst[r] = desc.strip()
            merged_erd = {t: {r: merged_erd[t][r] for r in sorted(merged_erd[t])} for t in sorted(merged_erd) if merged_erd[t]}
            if merged_erd:
                out["event_role_descriptions"] = merged_erd

    _merge_list_dim("relations")

    cls_map: Dict[str, set] = {}
    multi_label_tasks = set()
    for src in (base.get("classifications") or [], added.get("classifications") or []):
        for entry in src:
            if isinstance(entry, dict) and entry.get("task") and entry.get("labels"):
                cls_map.setdefault(entry["task"], set()).update(entry["labels"])
                if entry.get("multi_label"):
                    multi_label_tasks.add(entry["task"])
    cls_ov = "classifications" in ov_in or any(len(v) > _OPEN_VOCAB_LIMIT for v in cls_map.values())
    entries = _classification_entries(cls_map, multi_label_tasks)
    if entries:
        out["classifications"] = entries
    if cls_ov:
        open_vocab.append("classifications")

    if "structures" in ov_in:
        open_vocab.append("structures")
    else:
        st_out: Dict[str, Any] = {}
        b_st = base.get("structures") if isinstance(base.get("structures"), dict) else {}
        a_st = added.get("structures") if isinstance(added.get("structures"), dict) else {}
        for sname in sorted(set(b_st) | set(a_st)):
            fields: List[Dict[str, Any]] = []
            seen: set = set()
            merged_spec: Dict[str, Any] = {}
            for spec in (b_st.get(sname), a_st.get(sname)):
                if not isinstance(spec, dict):
                    continue
                for f in spec.get("fields") or []:
                    fn = f.get("name") if isinstance(f, dict) else f
                    if isinstance(fn, str) and fn not in seen:
                        seen.add(fn)
                        fields.append(dict(f) if isinstance(f, dict) else {"name": fn, "dtype": "str"})
                for k in ("mode", "anchor", "occurrence_policy"):
                    if spec.get(k):
                        merged_spec[k] = spec[k]
            if fields:
                merged_spec["fields"] = fields
                if merged_spec.get("anchor") and merged_spec["anchor"] not in seen:
                    merged_spec.pop("anchor", None)
                st_out[sname] = merged_spec
        if len(st_out) > _OPEN_VOCAB_LIMIT:
            open_vocab.append("structures")
        elif st_out:
            out["structures"] = st_out

    if open_vocab:
        out["open_vocab"] = open_vocab
    return order_default_schema(out)


def _configs_to_builder(
    value: Union[List[str], Dict[str, Union[str, BaseModel]]],
) -> Union[List[str], Dict[str, Union[str, Dict[str, Any]]]]:
    """Turn validated entity/relation configs into the builder's dict form."""
    if isinstance(value, list):
        return value
    return {
        name: config.model_dump(exclude_none=True) if isinstance(config, BaseModel) else config
        for name, config in value.items()
    }


def _compact_config(config: Dict[str, Any]) -> Union[str, Dict[str, Any]]:
    """Collapse a description-only config to its description string."""
    if set(config) == {"description"}:
        return config["description"]
    return config


# =============================================================================
# Validators
# =============================================================================


@dataclass
class RegexValidator:
    """Regex-based span filter for post-processing."""

    pattern: str | Pattern[str]
    mode: Literal["full", "partial"] = "full"
    exclude: bool = False
    flags: int = re.IGNORECASE
    _compiled: Pattern[str] = field(init=False, repr=False)

    def __post_init__(self):
        if self.mode not in {"full", "partial"}:
            raise ValueError(f"mode must be 'full' or 'partial', got {self.mode!r}")
        try:
            compiled = (
                self.pattern
                if isinstance(self.pattern, re.Pattern)
                else re.compile(self.pattern, self.flags)
            )
        except re.error as err:
            raise ValueError(f"Invalid regex: {self.pattern!r}") from err
        object.__setattr__(self, "_compiled", compiled)

    def __call__(self, text: str) -> bool:
        return self.validate(text)

    def validate(self, text: str) -> bool:
        matcher = self._compiled.fullmatch if self.mode == "full" else self._compiled.search
        matched = matcher(text) is not None
        return not matched if self.exclude else matched


# =============================================================================
# Schema Builder
# =============================================================================


@dataclass
class AttributeGroup:
    """Labels assigned as attributes of extracted entity spans.

    Args:
        labels: Values available in this attribute group.
        multi_label: Use independent sigmoid decisions instead of forcing one value.
        threshold: Selection cutoff for multi-label groups.
        applies_to: Optional entity types to which this group applies.
        qualify_labels: Prefix model-facing values with the group name to reduce
            ambiguity, while keeping returned values unqualified.
    """

    labels: List[str]
    multi_label: bool = False
    threshold: float = 0.5
    applies_to: Optional[List[str]] = None
    qualify_labels: bool = False


class StructureBuilder:
    """Builder for structured data schemas."""

    def __init__(
        self,
        schema: "Schema",
        parent: str,
        *,
        mode: Optional[str] = None,
        anchor: Optional[str] = None,
        occurrence_policy: Optional[str] = None,
    ):
        self.schema = schema
        self.parent = parent
        self.fields = OrderedDict()
        self.descriptions = OrderedDict()
        self.field_order = []
        self._finished = False
        # Instance Formation metadata (optional; absence == legacy behavior).
        self._mode = mode
        self._anchor = anchor
        self._occurrence_policy = occurrence_policy
        self._field_records: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def field(
        self,
        name: str,
        dtype: Literal["str", "list"] = "list",
        choices: Optional[List[str]] = None,
        description: Optional[str] = None,
        threshold: Optional[float] = None,
        validators: Optional[List[RegexValidator]] = None,
        cardinality: Optional[str] = None,
        exclusive: bool = False,
    ) -> "StructureBuilder":
        """Add a field to the structure.

        ``cardinality`` (``"optional_one" | "required_one" | "zero_or_more" |
        "one_or_more"``) and ``exclusive`` refine record decoding when the
        structure declares a record ``mode``; they are ignored otherwise.
        """
        self.fields[name] = {"value": "", "choices": choices} if choices else ""
        self.field_order.append(name)

        if description:
            self.descriptions[name] = description

        if cardinality is not None or exclusive:
            entry: Dict[str, Any] = {}
            if cardinality is not None:
                entry["cardinality"] = cardinality
            if exclusive:
                entry["exclusive"] = True
            self._field_records[name] = entry

        self.schema._store_field_metadata(self.parent, name, dtype, threshold, choices, validators)
        return self

    def _auto_finish(self):
        if not self._finished:
            self.schema._store_field_order(self.parent, self.field_order)
            self.schema.schema["json_structures"].append({self.parent: self.fields})

            if self.descriptions:
                if "json_descriptions" not in self.schema.schema:
                    self.schema.schema["json_descriptions"] = {}
                self.schema.schema["json_descriptions"][self.parent] = self.descriptions

            # A structure that declares no mode still gets record_metadata. Without it
            # `compile_record_specs` returns {}, the boundary record head decodes
            # NOTHING, and no error is raised -- the extraction is simply empty. That
            # silent failure is what made `structure` read exactly 0.0000 on every model
            # this project has measured, and the plain builder form was its last
            # surviving instance: `Schema().structure(n).field(...)` produced no metadata
            # at all, so anyone following the obvious API got silence.
            #
            # "natural" anchored on the first declared field is not a new convention --
            # `_store_record_metadata` already picks exactly that when a caller sets mode
            # and omits anchor. This makes the plain form agree with the declared form
            # instead of failing quietly. Span models are unaffected: their decoder
            # ignores record metadata entirely.
            mode = self._mode
            if mode is None and self.field_order:
                mode = "natural"
            if mode is not None:
                self.schema._store_record_metadata(
                    self.parent,
                    mode=mode,
                    anchor=self._anchor,
                    occurrence_policy=self._occurrence_policy,
                    fields=dict(self._field_records),
                )

            self._finished = True

    def __getattr__(self, name):
        if hasattr(self.schema, name):
            self._auto_finish()
            return getattr(self.schema, name)
        raise AttributeError(f"'{type(self).__name__}' has no attribute '{name}'")


class Schema:
    """Schema builder for extraction tasks."""

    def __init__(self):
        self.schema = {
            "json_structures": [],
            "classifications": [],
            "entities": OrderedDict(),
            "relations": [],
            "events": OrderedDict(),
            "json_descriptions": {},
            "entity_descriptions": OrderedDict(),
            "relation_descriptions": OrderedDict(),
        }
        self._field_metadata = {}
        self._entity_metadata = {}
        self._relation_metadata = {}
        self._event_metadata = {}
        self._event_role_descriptions = {}
        self._record_metadata: Dict[str, Dict[str, Any]] = {}
        self._field_orders = {}
        self._entity_order = []
        self._relation_order = []
        self._event_order = []
        self._entity_attribute_groups: Dict[str, AttributeGroup] = {}
        self._entity_attribute_prompt_labels: Dict[str, str] = {}
        self._entity_attribute_labels = set()
        self._active_builder = None

    def _claim_output_name(self, name: str, kind: str) -> None:
        """Refuse a name that would silently overwrite something in the output namespace.

        ``kind`` is "classification task" or "structure", used only in the message.
        """
        if name in _RESERVED_OUTPUT_KEYS:
            raise ValueError(
                f"{kind} name {name!r} collides with a reserved extraction output key "
                f"({', '.join(_RESERVED_OUTPUT_KEYS)}). Extraction output is a flat dict, so "
                f"this would silently replace that block. Rename it."
            )
        tasks = {c.get("task") for c in self.schema["classifications"] if isinstance(c, dict)}
        structures = set(self._record_metadata) | {
            k for item in self.schema["json_structures"] if isinstance(item, dict) for k in item
        }
        clash = ("structure" if name in structures else
                 "classification task" if name in tasks else None)
        if clash and clash != kind:
            raise ValueError(
                f"{kind} name {name!r} is already used by a {clash}. Extraction output is a "
                f"flat dict keyed by these names, so one would silently drop the other."
            )

    def _store_field_metadata(self, parent, field, dtype, threshold, choices, validators=None):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError(f"Threshold must be 0-1, got {threshold}")
        self._field_metadata[f"{parent}.{field}"] = {
            "dtype": dtype,
            "threshold": threshold,
            "choices": choices,
            "validators": validators or [],
        }

    def _store_entity_metadata(self, entity, dtype, threshold, validators=None):
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError(f"Threshold must be 0-1, got {threshold}")
        self._entity_metadata[entity] = {
            "dtype": dtype,
            "threshold": threshold,
            "validators": validators or [],
        }

    def _store_field_order(self, parent, order):
        self._field_orders[parent] = order

    def _store_record_metadata(
        self,
        parent,
        *,
        mode,
        anchor,
        occurrence_policy,
        fields,
        within_instance_role_exclusive: Optional[bool] = None,
        shared_role_pairs: Optional[List[List[str]]] = None,
    ):
        from gliner2.processing.records import VALID_MODES, VALID_OCCURRENCE_POLICIES

        if mode not in VALID_MODES:
            raise ValueError(f"structure mode must be one of {VALID_MODES}, got {mode!r}")
        if mode == "natural":
            order = self._field_orders.get(parent, [])
            if not anchor:
                # Default anchor = first declared field, in declaration order
                # (captured before any training-time field shuffling).
                if not order:
                    raise ValueError(
                        f"structure {parent!r} mode='natural' requires at least one field"
                    )
                anchor = order[0]
            if anchor not in order:
                raise ValueError(f"structure {parent!r} anchor {anchor!r} is not a declared field")
        elif anchor:
            raise ValueError(f"structure {parent!r} mode={mode!r} must not set an anchor")
        if occurrence_policy is not None and occurrence_policy not in VALID_OCCURRENCE_POLICIES:
            raise ValueError(
                f"structure {parent!r} occurrence_policy must be one of "
                f"{VALID_OCCURRENCE_POLICIES}, got {occurrence_policy!r}"
            )
        entry: Dict[str, Any] = {"mode": mode}
        if anchor is not None:
            entry["anchor"] = anchor
        if occurrence_policy is not None:
            entry["occurrence_policy"] = occurrence_policy
        if fields:
            entry["fields"] = fields
        if within_instance_role_exclusive is not None:
            entry["within_instance_role_exclusive"] = bool(within_instance_role_exclusive)
        if shared_role_pairs:
            entry["shared_role_pairs"] = shared_role_pairs
        self._record_metadata[parent] = entry

    def structure(
        self,
        name: str,
        *,
        mode: Optional[str] = None,
        anchor: Optional[str] = None,
        occurrence_policy: Optional[str] = None,
    ) -> StructureBuilder:
        """Start building a structure schema.

        ``mode`` selects Instance Formation behavior: ``"natural"`` (requires
        ``anchor``), ``"latent"``, or ``"anchorless"``. Omitting ``mode`` keeps
        the legacy structure behavior.
        """
        if self._active_builder:
            self._active_builder._auto_finish()
        self._claim_output_name(name, "structure")
        self._active_builder = StructureBuilder(
            self, name, mode=mode, anchor=anchor, occurrence_policy=occurrence_policy
        )
        return self._active_builder

    def classification(
        self,
        task: str,
        labels: Union[List[str], Dict[str, str]],
        multi_label: bool = False,
        cls_threshold: float = 0.5,
        top_k: Optional[int] = None,
        **kwargs,
    ) -> "Schema":
        """Add classification task.

        Args:
            task: Task name.
            labels: Label names, or a mapping of label name to description.
            multi_label: Allow more than one label.
            cls_threshold: Multi-label selection cutoff in [0, 1].
            top_k: Keep at most this many labels, highest probability first.
                Only multi-label tasks can return more than one label.
            **kwargs: Extra task options (``class_act``, ``prompt``, ``examples``).

        Returns:
            This schema, for chaining.

        Raises:
            ValueError: ``cls_threshold`` is outside [0, 1] or ``top_k`` < 1.
        """
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None
        if not 0 <= cls_threshold <= 1:
            raise ValueError(f"cls_threshold must be 0-1, got {cls_threshold}")
        if top_k is not None and top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")

        self._claim_output_name(task, "classification task")

        label_names = list(labels.keys()) if isinstance(labels, dict) else labels
        label_descs = labels if isinstance(labels, dict) else None

        config = {
            "task": task,
            "labels": label_names,
            "multi_label": multi_label,
            "cls_threshold": cls_threshold,
            **kwargs,
        }
        if top_k is not None:
            config["top_k"] = top_k
        if label_descs:
            config["label_descriptions"] = label_descs

        self.schema["classifications"].append(config)
        return self

    def entities(
        self,
        entity_types: Union[str, List[str], Dict[str, Union[str, Dict]]],
        dtype: Literal["str", "list"] = "list",
        threshold: Optional[float] = None,
        validators: Optional[List[RegexValidator]] = None,
    ) -> "Schema":
        """Add entity extraction task."""
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None

        entities = self._parse_entity_input(entity_types)

        for name, config in entities.items():
            self.schema["entities"][name] = ""
            if name not in self._entity_order:
                self._entity_order.append(name)

            self._store_entity_metadata(
                name,
                config.get("dtype", dtype),
                config.get("threshold", threshold),
                config.get("validators", validators),
            )

            if "description" in config:
                self.schema["entity_descriptions"][name] = config["description"]

        return self

    def entity_attributes(self, groups: Dict[str, AttributeGroup]) -> "Schema":
        """Attach attribute groups to entities declared by this schema.

        Model-facing attribute labels are added to the internal entity schema, but
        are excluded from the public entity order and decoded as span attributes.
        """
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None
        if not self._entity_order:
            raise ValueError("entity_attributes() requires entities() to be called first")

        groups = groups or {}
        reserved = {"text", "confidence", "start", "end"}
        seen: Dict[str, str] = {}
        content_entities = set(self._entity_order)
        for group_name, group in groups.items():
            if not isinstance(group, AttributeGroup):
                raise TypeError(f"Attribute group '{group_name}' must be an AttributeGroup")
            if not group_name or group_name in reserved:
                raise ValueError(
                    f"Invalid attribute group name {group_name!r}: must be non-empty "
                    f"and not one of {sorted(reserved)}"
                )
            if not group.labels:
                raise ValueError(f"Attribute group '{group_name}' has no labels")
            if not 0.0 <= group.threshold <= 1.0:
                raise ValueError(
                    f"Attribute group '{group_name}' threshold must be in [0, 1], "
                    f"got {group.threshold}"
                )
            if group.applies_to is not None:
                unknown = set(group.applies_to) - content_entities
                if unknown:
                    raise ValueError(
                        f"Attribute group '{group_name}' applies to unknown entities: "
                        f"{sorted(unknown)}"
                    )
            group_seen = set()
            for label in group.labels:
                if not label or not label.strip():
                    raise ValueError(f"Attribute group '{group_name}' has an empty label")
                if label in group_seen:
                    raise ValueError(f"Label '{label}' is duplicated within group '{group_name}'")
                group_seen.add(label)
                if label in seen:
                    raise ValueError(
                        f"Label '{label}' is in both '{seen[label]}' and '{group_name}'"
                    )
                seen[label] = group_name

        prompt_labels = {
            label: f"{group_name}: {label}" if group.qualify_labels else label
            for group_name, group in groups.items()
            for label in group.labels
        }
        attribute_labels = set(prompt_labels.values())
        collisions = attribute_labels & content_entities
        if collisions:
            raise ValueError(
                "Attribute labels collide with entity labels: "
                f"{sorted(collisions)}; use qualify_labels=True"
            )

        # Replace prior configuration cleanly when this method is called again.
        for label in self._entity_attribute_labels:
            if label not in content_entities:
                self.schema["entities"].pop(label, None)
                self._entity_metadata.pop(label, None)
        for label in sorted(attribute_labels):
            self.schema["entities"].setdefault(label, "")
            self._store_entity_metadata(label, "list", None)

        self._entity_attribute_groups = dict(groups)
        self._entity_attribute_prompt_labels = prompt_labels
        self._entity_attribute_labels = attribute_labels
        return self

    def _parse_entity_input(self, entity_types):
        entity_types = expand_entity_wildcards(entity_types)
        if isinstance(entity_types, str):
            return {entity_types: {}}
        elif isinstance(entity_types, list):
            return {name: {} for name in entity_types}
        elif isinstance(entity_types, dict):
            result = {}
            for name, config in entity_types.items():
                if isinstance(config, str):
                    result[name] = {"description": config}
                elif isinstance(config, dict):
                    result[name] = config
                else:
                    result[name] = {}
            return result
        raise ValueError("Invalid entity_types format")

    def relations(
        self,
        relation_types: Union[str, List[str], Dict[str, Union[str, Dict]]],
        threshold: Optional[float] = None,
    ) -> "Schema":
        """Add relation extraction task."""
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None

        if isinstance(relation_types, str):
            relations = {relation_types: {}}
        elif isinstance(relation_types, list):
            relations = {name: {} for name in relation_types}
        elif isinstance(relation_types, dict):
            relations = {}
            for name, config in relation_types.items():
                relations[name] = (
                    {"description": config}
                    if isinstance(config, str)
                    else (config if isinstance(config, dict) else {})
                )
        else:
            raise ValueError("Invalid relation_types format")

        for name, config in relations.items():
            self.schema["relations"].append({name: {"head": "", "tail": ""}})
            if name not in self._relation_order:
                self._relation_order.append(name)
            self._field_orders[name] = ["head", "tail"]

            rel_threshold = config.get("threshold", threshold)
            if rel_threshold is not None and not 0 <= rel_threshold <= 1:
                raise ValueError(f"Threshold must be 0-1, got {rel_threshold}")
            self._relation_metadata[name] = {"threshold": rel_threshold}
            description = config.get("description")
            if description:
                self.schema["relation_descriptions"][name] = description

        return self

    def events(
        self,
        event_types: Union[Dict[str, Union[List[str], Dict[str, Any]]], List[Dict[str, Any]]],
        trigger_threshold: Optional[float] = None,
        argument_threshold: Optional[float] = None,
    ) -> 'Schema':
        """Add an event-extraction task (ACE-style trigger + typed arguments).

        Args:
            event_types: Either a dict ``{event_type: [role1, role2, ...]}`` or a
                richer ``{event_type: {"roles": [...], "description": ...,
                "role_descriptions": {role: desc}, "trigger_threshold": float,
                "argument_threshold": float, "exclusive_roles": [role, ...]}}``.
                A list of ``{"name": ..., "roles": [...], ...}`` dicts is also
                accepted. Use an empty role list for trigger-only events.
            trigger_threshold: Trigger cutoff (0-1), overriding the event head default.
            argument_threshold: Argument cutoff (0-1), overriding the argument head default.
                A per-type cutoff takes precedence over either schema-wide default.

        ``exclusive_roles`` marks roles where a candidate span bound to one event
        instance cannot ALSO be bound to another (e.g. a victim cannot belong to two
        separate attack instances at once). Decode then resolves those roles with a
        global optimal assignment (Hungarian algorithm) across instances of this event
        type in the document, instead of scoring each (instance, candidate) pair
        independently -- the same mechanism ``.structure(..., mode="natural")``
        already exposes via ``.field(..., exclusive=True)``. Only meaningful when the
        model was trained with ``boundary_head.event_records: true``; requires no
        retraining to turn on or off, since it is a decode-time reconciliation rule,
        not a model change.

        Returns:
            self, for chaining.
        """
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None

        normalised: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        if isinstance(event_types, dict):
            if not event_types:
                raise ValueError("events dict cannot be empty")
            iterable = event_types.items()
        elif isinstance(event_types, list):
            if not event_types:
                raise ValueError("events list cannot be empty")
            iterable = []
            for item in event_types:
                if not isinstance(item, dict) or "name" not in item:
                    raise ValueError(
                        "events list entries must be dicts with a 'name' key"
                    )
                name = item["name"]
                config = {k: v for k, v in item.items() if k != "name"}
                iterable.append((name, config))
        else:
            raise ValueError("Invalid event_types format")

        for name, config in iterable:
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Event type names must be non-empty strings")
            if isinstance(config, list):
                config = {"roles": list(config)}
            elif not isinstance(config, dict):
                raise ValueError(
                    f"Event '{name}' config must be a list of roles or a dict"
                )
            roles = config.get("roles")
            if not isinstance(roles, list):
                raise ValueError(f"Event '{name}' must include a roles list")
            if not all(isinstance(r, str) and r.strip() for r in roles):
                raise ValueError(f"Event '{name}' role names cannot be empty strings")
            if len(set(roles)) != len(roles):
                raise ValueError(f"Event '{name}' has duplicate roles")
            exclusive_roles = config.get("exclusive_roles") or []
            if not isinstance(exclusive_roles, list) or not all(
                isinstance(r, str) for r in exclusive_roles
            ):
                raise ValueError(f"Event '{name}' exclusive_roles must be a list of strings")
            unknown = set(exclusive_roles) - set(roles)
            if unknown:
                raise ValueError(
                    f"Event '{name}' exclusive_roles {sorted(unknown)} not in its roles"
                )
            within_inst_excl = config.get("within_instance_role_exclusive")
            if within_inst_excl is not None and not isinstance(within_inst_excl, bool):
                raise ValueError(
                    f"Event '{name}' within_instance_role_exclusive must be a bool"
                )
            raw_shared_pairs = config.get("shared_role_pairs") or []
            if not isinstance(raw_shared_pairs, (list, tuple)):
                raise ValueError(
                    f"Event '{name}' shared_role_pairs must be a list of [role_a, role_b] pairs"
                )
            norm_shared_pairs = set()
            role_set = set(roles)
            for pair in raw_shared_pairs:
                if (
                    not isinstance(pair, (list, tuple))
                    or len(pair) != 2
                    or not all(isinstance(r, str) and r in role_set for r in pair)
                    or pair[0] == pair[1]
                ):
                    raise ValueError(
                        f"Event '{name}' shared_role_pairs entry {pair!r} must name two distinct declared roles"
                    )
                norm_shared_pairs.add(tuple(sorted((pair[0], pair[1]))))
            role_max_fillers = config.get("role_max_fillers") or {}
            if not isinstance(role_max_fillers, dict):
                raise ValueError(f"Event '{name}' role_max_fillers must be a dict")
            for r, cap in role_max_fillers.items():
                if r not in role_set:
                    raise ValueError(f"Event '{name}' role_max_fillers role {r!r} not in its roles")
                if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
                    raise ValueError(f"Event '{name}' role_max_fillers[{r!r}] must be int >= 1, got {cap!r}")
            role_cardinalities = config.get("role_cardinalities") or {}
            if not isinstance(role_cardinalities, dict):
                raise ValueError(f"Event '{name}' role_cardinalities must be a dict")
            from gliner2.processing.records import FieldCardinality
            valid_cards = {c.value for c in FieldCardinality}
            for r, card in role_cardinalities.items():
                if r not in role_set:
                    raise ValueError(f"Event '{name}' role_cardinalities role {r!r} not in its roles")
                if card not in valid_cards:
                    raise ValueError(
                        f"Event '{name}' role_cardinalities[{r!r}] invalid: {card!r}"
                    )
            normalised[name] = {
                "roles": list(roles),
                "description": config.get("description"),
                "role_descriptions": config.get("role_descriptions") or {},
                "trigger_threshold": config.get("trigger_threshold", trigger_threshold),
                "argument_threshold": config.get("argument_threshold", argument_threshold),
                "exclusive_roles": list(exclusive_roles),
                "within_instance_role_exclusive": within_inst_excl,
                "shared_role_pairs": [list(p) for p in sorted(norm_shared_pairs)],
                "role_max_fillers": {r: int(cap) for r, cap in role_max_fillers.items()},
                "role_cardinalities": dict(role_cardinalities),
            }

        for name, cfg in normalised.items():
            t = cfg["trigger_threshold"]
            a = cfg["argument_threshold"]
            if t is not None and not 0 <= t <= 1:
                raise ValueError(f"trigger_threshold for '{name}' must be 0-1, got {t}")
            if a is not None and not 0 <= a <= 1:
                raise ValueError(f"argument_threshold for '{name}' must be 0-1, got {a}")
            self.schema["events"][name] = list(cfg["roles"])
            if name not in self._event_order:
                self._event_order.append(name)
            self._event_metadata[name] = {
                "description": cfg["description"],
                "trigger_threshold": t,
                "argument_threshold": a,
            }
            for role, desc in (cfg["role_descriptions"] or {}).items():
                if isinstance(desc, str) and desc.strip():
                    self._event_role_descriptions[(name, role)] = desc

            has_record_cfg = bool(
                cfg["exclusive_roles"]
                or cfg["role_max_fillers"]
                or cfg["role_cardinalities"]
                or cfg["within_instance_role_exclusive"] is not None
                or cfg["shared_role_pairs"]
            )
            if has_record_cfg:
                # `_store_record_metadata` validates the anchor against a per-name
                # field-order registry that only `.structure()`/`.field()` populate.
                # Register it here so an event name passes the same check a
                # structure would, instead of duplicating that validation.
                fields_meta: Dict[str, Dict[str, Any]] = {}
                for role in cfg["exclusive_roles"]:
                    fields_meta.setdefault(role, {})["exclusive"] = True
                for role, cap in cfg["role_max_fillers"].items():
                    fields_meta.setdefault(role, {})["max_fillers"] = cap
                for role, card in cfg["role_cardinalities"].items():
                    fields_meta.setdefault(role, {})["cardinality"] = card
                self._store_field_order(name, ["trigger"] + cfg["roles"])
                self._store_record_metadata(
                    name,
                    mode="natural",
                    anchor="trigger",
                    occurrence_policy=None,
                    fields=fields_meta,
                    within_instance_role_exclusive=cfg["within_instance_role_exclusive"],
                    shared_role_pairs=cfg["shared_role_pairs"] or None,
                )

        return self

    def build(self) -> Dict[str, Any]:
        """Build final schema dictionary."""
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None
        if self._record_metadata:
            self.schema["record_metadata"] = self._record_metadata
        # Field dtypes travel WITH the schema, not beside it. `_field_metadata` is a side
        # table the greedy decoder happened to read at format time; the record compiler
        # never saw it, so every non-anchor field compiled ZERO_OR_MORE regardless of
        # `dtype: str` and only greedy's decode-time rescue hid it. One carrier, read by
        # both paths. Keyed task -> field -> dtype, which is what compile_record_specs
        # takes.
        dtypes: Dict[str, Dict[str, str]] = {}
        for key, meta in (self._field_metadata or {}).items():
            task, _, field = key.partition(".")
            dtype = (meta or {}).get("dtype")
            if field and dtype:
                dtypes.setdefault(task, {})[field] = dtype
        if dtypes:
            self.schema["field_dtypes"] = dtypes
        ev_descs = {
            name: meta["description"]
            for name, meta in (self._event_metadata or {}).items()
            if isinstance((meta or {}).get("description"), str) and meta["description"].strip()
        }
        if ev_descs:
            self.schema["event_descriptions"] = ev_descs
        ev_role_descs: Dict[str, Dict[str, str]] = {}
        for (etype, role), desc in (self._event_role_descriptions or {}).items():
            if isinstance(desc, str) and desc.strip():
                ev_role_descs.setdefault(etype, {})[role] = desc
        if ev_role_descs:
            self.schema["event_role_descriptions"] = ev_role_descs
        return self.schema

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Schema":
        """Create a Schema from a dictionary.

        Args:
            data: Dictionary with optional keys: entities, structures,
                  classifications, relations, entity_attributes

        Returns:
            Schema: Constructed schema instance

        Raises:
            ValidationError: If the input data is invalid or has unknown keys
            ValueError: If the builder rejects the validated schema

        Example:
            >>> schema_dict = {
            ...     "entities": ["company", "person"],
            ...     "structures": {
            ...         "product_info": {
            ...             "fields": [
            ...                 {"name": "company", "dtype": "str"},
            ...                 {"name": "product"}
            ...             ]
            ...         }
            ...     },
            ...     "classifications": [
            ...         {"task": "sentiment", "labels": ["positive", "negative"]}
            ...     ],
            ...     "relations": ["works_for", "founded_by"]
            ... }
            >>> schema = Schema.from_dict(schema_dict)
        """
        # `open_vocab` is derive_schema's marker for task types trained but too open to list; it
        # names no labels, so it is dropped here rather than refused as an unknown key.
        cleaned = {k: v for k, v in data.items() if k != "open_vocab"}
        if "entities" in cleaned and cleaned["entities"] is not None:
            cleaned["entities"] = expand_entity_wildcards(cleaned["entities"])
        validated = SchemaInput(**cleaned)

        schema = cls()

        if validated.entities is not None:
            schema.entities(_configs_to_builder(validated.entities))
            if validated.entity_attributes is not None:
                schema.entity_attributes(
                    {
                        name: AttributeGroup(**group.model_dump())
                        for name, group in validated.entity_attributes.items()
                    }
                )

        if validated.structures is not None:
            for struct_name, struct_input in validated.structures.items():
                builder = schema.structure(
                    struct_name,
                    mode=struct_input.mode,
                    anchor=struct_input.anchor,
                    occurrence_policy=struct_input.occurrence_policy,
                )
                for field_input in struct_input.fields:
                    builder.field(
                        name=field_input.name,
                        dtype=field_input.dtype,
                        choices=field_input.choices,
                        description=field_input.description,
                        threshold=field_input.threshold,
                        cardinality=field_input.cardinality,
                        exclusive=field_input.exclusive,
                    )
                builder._auto_finish()

        if validated.classifications is not None:
            for cls_input in validated.classifications:
                extras = cls_input.model_dump(
                    include={"class_act", "prompt", "examples"}, exclude_none=True
                )
                schema.classification(
                    task=cls_input.task,
                    labels=cls_input.labels,
                    multi_label=cls_input.multi_label,
                    cls_threshold=cls_input.cls_threshold,
                    top_k=cls_input.top_k,
                    **extras,
                )

        if validated.relations is not None:
            schema.relations(_configs_to_builder(validated.relations))

        if validated.events is not None:
            schema.events(validated.events)
            if validated.event_descriptions:
                for etype, desc in validated.event_descriptions.items():
                    if etype in schema.schema.get("events", {}) and isinstance(desc, str) and desc.strip():
                        schema._event_metadata.setdefault(etype, {})["description"] = desc.strip()
            if validated.event_role_descriptions:
                for etype, rmap in validated.event_role_descriptions.items():
                    if etype not in schema.schema.get("events", {}) or not isinstance(rmap, dict):
                        continue
                    known = set(schema.schema["events"][etype])
                    for role, desc in rmap.items():
                        if role in known and isinstance(desc, str) and desc.strip():
                            schema._event_role_descriptions[(etype, role)] = desc.strip()

        return schema

    @classmethod
    def from_json(cls, json_str: str) -> "Schema":
        """Create a Schema from a JSON string.

        Args:
            json_str: JSON string with schema definition

        Returns:
            Schema: Constructed schema instance

        Raises:
            ValidationError: If the input data is invalid
            json.JSONDecodeError: If the JSON is malformed

        Example:
            >>> schema_json = '''
            ... {
            ...     "entities": ["company", "person"],
            ...     "classifications": [
            ...         {"task": "sentiment", "labels": ["positive", "negative"]}
            ...     ]
            ... }
            ... '''
            >>> schema = Schema.from_json(schema_json)
        """
        data = json.loads(json_str)
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        """Convert schema to user-friendly dictionary format.

        Returns:
            Dict: Schema in dictionary format compatible with from_dict()

        Example:
            >>> schema = Schema()
            >>> schema.entities(["company", "person"])
            >>> schema_dict = schema.to_dict()
            >>> # schema_dict can be used with Schema.from_dict()
        """
        if self._active_builder:
            self._active_builder._auto_finish()
            self._active_builder = None
        result = {}

        if self._entity_order:
            entity_configs = {}
            for name in self._entity_order:
                config = {}
                description = self.schema["entity_descriptions"].get(name)
                if description:
                    config["description"] = description
                metadata = self._entity_metadata.get(name, {})
                if metadata.get("dtype", "list") != "list":
                    config["dtype"] = metadata["dtype"]
                if metadata.get("threshold") is not None:
                    config["threshold"] = metadata["threshold"]
                entity_configs[name] = config
            result["entities"] = (
                {name: _compact_config(c) for name, c in entity_configs.items()}
                if any(entity_configs.values())
                else list(self._entity_order)
            )

        if self._entity_attribute_groups:
            result["entity_attributes"] = {}
            for group_name, group in self._entity_attribute_groups.items():
                group_def: Dict[str, Any] = {"labels": list(group.labels)}
                if group.multi_label:
                    group_def["multi_label"] = True
                if group.threshold != 0.5:
                    group_def["threshold"] = group.threshold
                if group.applies_to is not None:
                    group_def["applies_to"] = list(group.applies_to)
                if group.qualify_labels:
                    group_def["qualify_labels"] = True
                result["entity_attributes"][group_name] = group_def

        if self.schema["json_structures"]:
            result["structures"] = {}
            for struct_dict in self.schema["json_structures"]:
                for struct_name, struct_fields in struct_dict.items():
                    fields = []
                    field_order = self._field_orders.get(struct_name, [])

                    for field_name in field_order:
                        if field_name not in struct_fields:
                            continue

                        field_key = f"{struct_name}.{field_name}"
                        metadata = self._field_metadata.get(field_key, {})

                        field_def = {"name": field_name}

                        dtype = metadata.get("dtype", "list")
                        if dtype != "list":
                            field_def["dtype"] = dtype

                        choices = metadata.get("choices")
                        if choices:
                            field_def["choices"] = choices

                        desc = (
                            self.schema.get("json_descriptions", {})
                            .get(struct_name, {})
                            .get(field_name)
                        )
                        if desc:
                            field_def["description"] = desc

                        if metadata.get("threshold") is not None:
                            field_def["threshold"] = metadata["threshold"]

                        rec_fields = self._record_metadata.get(struct_name, {}).get("fields", {})
                        fmeta = rec_fields.get(field_name, {})
                        if fmeta.get("cardinality") is not None:
                            field_def["cardinality"] = fmeta["cardinality"]
                        if fmeta.get("exclusive"):
                            field_def["exclusive"] = True

                        fields.append(field_def)

                    struct_out: Dict[str, Any] = {"fields": fields}
                    rec_meta = self._record_metadata.get(struct_name)
                    if rec_meta:
                        struct_out["mode"] = rec_meta["mode"]
                        if rec_meta.get("anchor") is not None:
                            struct_out["anchor"] = rec_meta["anchor"]
                        if rec_meta.get("occurrence_policy") is not None:
                            struct_out["occurrence_policy"] = rec_meta["occurrence_policy"]
                    result["structures"][struct_name] = struct_out

        if self.schema["classifications"]:
            result["classifications"] = []
            for cls_config in self.schema["classifications"]:
                label_descs = cls_config.get("label_descriptions")
                cls_def = {
                    "task": cls_config["task"],
                    "labels": dict(label_descs) if label_descs else list(cls_config["labels"]),
                }
                if cls_config.get("multi_label", False):
                    cls_def["multi_label"] = True
                if cls_config.get("cls_threshold", 0.5) != 0.5:
                    cls_def["cls_threshold"] = cls_config["cls_threshold"]
                for key in ("top_k", "class_act", "prompt"):
                    if cls_config.get(key) is not None:
                        cls_def[key] = cls_config[key]
                if cls_config.get("examples"):
                    cls_def["examples"] = [list(pair) for pair in cls_config["examples"]]
                result["classifications"].append(cls_def)

        if self.schema["relations"]:
            relation_order = (
                self._relation_order
                if self._relation_order
                else [list(rel_dict.keys())[0] for rel_dict in self.schema["relations"]]
            )
            relation_configs = {}
            for name in relation_order:
                config = {}
                description = self.schema["relation_descriptions"].get(name)
                if description:
                    config["description"] = description
                rel_threshold = self._relation_metadata.get(name, {}).get("threshold")
                if rel_threshold is not None:
                    config["threshold"] = rel_threshold
                relation_configs[name] = config
            result["relations"] = (
                relation_configs if any(relation_configs.values()) else relation_order
            )

        if self.schema["events"]:
            event_order = self._event_order or list(self.schema["events"].keys())
            events_out = {}
            for name in event_order:
                roles = list(self.schema["events"].get(name, []))
                meta = self._event_metadata.get(name, {})
                options = {k: v for k, v in meta.items() if v is not None}
                rec_meta = self._record_metadata.get(name, {})
                fields = rec_meta.get("fields", {})
                exclusive = [role for role in roles if fields.get(role, {}).get("exclusive")]
                if exclusive:
                    options["exclusive_roles"] = exclusive
                role_max = {
                    role: fields[role]["max_fillers"]
                    for role in roles
                    if fields.get(role, {}).get("max_fillers") is not None
                }
                if role_max:
                    options["role_max_fillers"] = role_max
                role_cards = {
                    role: fields[role]["cardinality"]
                    for role in roles
                    if fields.get(role, {}).get("cardinality") is not None
                }
                if role_cards:
                    options["role_cardinalities"] = role_cards
                if rec_meta.get("within_instance_role_exclusive") is not None:
                    options["within_instance_role_exclusive"] = rec_meta[
                        "within_instance_role_exclusive"
                    ]
                if rec_meta.get("shared_role_pairs"):
                    options["shared_role_pairs"] = rec_meta["shared_role_pairs"]
                role_descs = {
                    role: self._event_role_descriptions[(name, role)]
                    for role in roles
                    if (name, role) in self._event_role_descriptions
                }
                if role_descs:
                    options["role_descriptions"] = role_descs
                events_out[name] = {"roles": roles, **options} if options else roles
            result["events"] = events_out

        return result
