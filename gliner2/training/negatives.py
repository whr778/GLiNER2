"""Inject ABSENT label queries into a training record's schema.

WHAT AN ABSENT QUERY IS, AND WHY IT IS THE WHOLE POINT. A model trained only on menus built
from its own gold is never shown a label it must reject, so it never learns to. Measured on
this project's incumbent: given a schema containing only event types the document does NOT
have, it fires on 63 of 100 documents, and its real `event_type` precision is 0.5521 where
the blind test reports 1.0000 by construction. The consumers of an absent query are already
live in every run -- `negative_query_ratio` (0.5) selects them into the pair loss and
`abstention_loss` trains a per-query gate whose target is 1 for one -- and have always
selected from an empty set.

THE REPRESENTATION IS ALREADY SUPPORTED: an absent entity query is a label mapped to an EMPTY
LIST. `GuideScores.inject` has emitted exactly that for its cross-record rivals, so the
collator, target builder and losses accept it end to end.

SAFETY IS THE DESIGN, NOT A CHECK BOLTED ON. The corpora annotate different things -- cmnee
carries zero entity gold, biored zero events -- so offering `Organization` to a cmnee document
would supervise a real organisation as absent, at loss weight, thousands of times. Three rules:

  within-corpus     negatives come only from labels the record's OWN corpus annotates
  within-dimension  a dimension is offered only where the corpus annotates that dimension
  never-gold        an injected label is asserted not to appear in this record's gold

Records carry no provenance (`{"input", "output"}` only), so the corpus is identified by
SIGNATURE: the candidate corpora are those whose pool contains every gold label this record
uses, and the usable pool is their INTERSECTION. One candidate means the corpus is known
exactly; several means we offer only what all of them annotate. No candidate means no
negatives. Every direction of that fallback is conservative.
"""
from __future__ import annotations

import hashlib
import json
import random
from bisect import bisect_left
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional

DIMENSIONS = ("entities", "events", "relations", "structures")


def _stable_seed(*parts: Any) -> int:
    """Deterministic across processes, ranks and runs -- `hash()` is not."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


def _sample_excluding(labels: tuple, gold: set, k: int, rng: random.Random) -> List[str]:
    """Sample the sorted pool minus gold without copying it. Gold is a subset of labels."""
    excluded = sorted(bisect_left(labels, label) for label in gold)
    size = len(labels) - len(excluded)
    chosen = []
    for index in rng.sample(range(size), min(k, size)):
        for skip in excluded:
            if skip > index:
                break
            index += 1
        chosen.append(labels[index])
    return chosen


class NegativeLabels:
    """Per-corpus negative pools plus the injection that puts them in a schema."""

    def __init__(self, pools: Dict[str, dict], per_dim: Dict[str, int], seed: int = 42,
                 max_per_record: Optional[int] = None,
                 partial: Optional[Dict[str, list]] = None,
                 gold_free_dims: bool = False, k_sampling: str = "fixed",
                 schedule: Optional[Dict[str, list]] = None, gold_full_roles: bool = False):
        self.pools = pools
        # Fixed-size indexes per corpus, never per record or combination of candidates.
        self._labels = {
            name: {dim: frozenset(pool.get(dim) or ()) for dim in DIMENSIONS}
            for name, pool in pools.items()
        }
        self._ordered_entities = {
            name: tuple(sorted(dims["entities"])) for name, dims in self._labels.items()
        }
        # ROLE-LIST SYMMETRY. An absent event type lists its FULL pool role list, a gold type only the roles
        # argued in its document, so a rarely argued role (CASIE Damage_Amount: 26 gold vs 1,543 absent
        # listings) became an "absent" cue that zeroed its type at inference (2026-10-17). On, every gold
        # type also carries its full pool role list (`event_roles`); the processor lists the unargued ones
        # with empty targets, so the role set says nothing about presence. Off = the historical behaviour.
        self.gold_full_roles = bool(gold_full_roles)
        # DOSE SCHEDULE: {dim: [dose at epoch 0, epoch 1, ...]}; the last value holds after the list ends.
        # Overrides per_dim for the dims it names (an annealing-style ramp, e.g. [1, 5, 20]).
        self.schedule = {d: [int(x) for x in v] for d, v in (schedule or {}).items() if v}
        # MENU_SPEC s4. `gold_free_dims`: a dimension the record has NO gold in still gets
        # absents, from the record's OWN corpus pool, when that corpus annotates the dimension
        # -- an event-free news article (10.8% of sonnet55 train) otherwise never practises
        # firing no events. `k_sampling: loguniform` draws K per record and dimension from 1..K,
        # so menu sizes vary as production menus do. Both off = the historical behaviour.
        if k_sampling not in ("fixed", "loguniform"):
            raise ValueError(f"k_sampling must be fixed|loguniform, got {k_sampling!r}")
        self.gold_free_dims = bool(gold_free_dims)
        self.k_sampling = k_sampling
        self.per_dim = {d: int(n) for d, n in (per_dim or {}).items() if int(n) > 0}
        # PARTIAL ANNOTATION. `{corpus: [dimension, ...]}` -- a corpus whose gold is NOT
        # exhaustive for that dimension. Injecting an absent label there asserts something
        # the corpus cannot support: absent-from-gold is not absent-from-text, so the
        # "negative" may be present and unannotated. cmnee_ner is 9,281 records with entity
        # gold at a measured 32.4% miss rate within an offered label, so honouring this
        # withholds roughly 3,000 would-be false negatives.
        #
        # `build_negative_pools.py` already refuses such a corpus as a SOURCE of negatives.
        # This is the other half, which nothing implemented: refusing it as a TARGET.
        self.partial = {str(c): {str(d) for d in (dims or [])}
                        for c, dims in (partial or {}).items()}
        # TOKEN BUDGET. Every injected label is schema-marker tokens in the prompt: it costs
        # throughput and eats the input budget the text needs. The per-dimension counts bound
        # this already; `max_per_record` is the single number to turn when a run is
        # length-bound, and it truncates in dimension order rather than dropping a dimension.
        self.max_per_record = max_per_record
        self.seed = seed
        # SHARED WITH FORKED DATALOADER WORKERS. Workers are persistent and forked once, so a plain
        # attribute set by the parent's set_epoch never reached them: every epoch re-drew epoch 0's
        # menus, and a dose schedule could not take effect (2026-10-08). Shared values, created before
        # the fork, carry the epoch down and the per-epoch injection counts back up.
        import multiprocessing as _mp
        self._epoch = _mp.Value("i", 0)
        self._epoch_records = _mp.Value("q", 0)
        self._epoch_injected = _mp.Value("q", 0)
        self._epoch_full_roles = _mp.Value("q", 0)
        self._epoch_relations = _mp.Value("q", 0)
        self.stats = {"records": 0, "injected": 0, "records_with_injection": 0,
                      "no_candidate": 0, "partial_skips": 0, "gold_free_injected": 0,
                      "gold_full_role_types": 0, "gold_full_roles_added": 0}

    @classmethod
    def load(cls, path: str, per_dim: Dict[str, int], seed: int = 42,
             max_per_record: Optional[int] = None,
             partial: Optional[Dict[str, list]] = None,
             gold_free_dims: bool = False, k_sampling: str = "fixed",
             schedule: Optional[Dict[str, list]] = None, gold_full_roles: bool = False) -> "NegativeLabels":
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(blob.get("pools") or {}, per_dim, seed, max_per_record, partial, gold_free_dims, k_sampling,
                   schedule, gold_full_roles)

    @property
    def epoch(self) -> int:
        return self._epoch.value

    def set_epoch(self, epoch: int) -> None:
        """Resample every epoch (and step the dose schedule). The trainer calls this, as with
        DistributedSampler; the value is shared, so persistent forked workers see it."""
        self._epoch.value = int(epoch)
        with self._epoch_records.get_lock():
            self._epoch_records.value = 0
        with self._epoch_injected.get_lock():
            self._epoch_injected.value = 0
        with self._epoch_full_roles.get_lock():
            self._epoch_full_roles.value = 0
        with self._epoch_relations.get_lock():
            self._epoch_relations.value = 0

    def dose(self, dim: str) -> int:
        """This epoch's count for a dimension: the schedule's value if it names the dim, else per_dim."""
        steps = self.schedule.get(dim)
        if steps:
            return steps[min(self.epoch, len(steps) - 1)]
        return self.per_dim.get(dim, 0)

    def epoch_line(self) -> str:
        """Injection THIS epoch, counted across every worker -- the per-epoch proof the dose applied."""
        n = self._epoch_records.value
        return (f"[negatives] epoch {self.epoch}: dose {{entities: {self.dose('entities')}, events: "
                f"{self.dose('events')}}} | {self._epoch_injected.value:,} labels injected into {n:,} records "
                f"({self._epoch_injected.value / max(n, 1):.1f} per record)"
                + (f" | gold full roles: {self._epoch_full_roles.value:,} unargued roles listed on gold event types"
                   if self.gold_full_roles else "")
                + (f" | relations dose {self.dose('relations')}: {self._epoch_relations.value:,} absent relations injected"
                   if self.dose("relations") else ""))

    def __getstate__(self):
        """Spawned (non-forked) workers get plain values: shared memory crosses only a fork."""
        state = dict(self.__dict__)
        for key in ("_epoch", "_epoch_records", "_epoch_injected", "_epoch_full_roles", "_epoch_relations"):
            state[key] = state[key].value
        return state

    def __setstate__(self, state):
        import multiprocessing as _mp
        for key, code in (("_epoch", "i"), ("_epoch_records", "q"), ("_epoch_injected", "q"),
                          ("_epoch_full_roles", "q"), ("_epoch_relations", "q")):
            state[key] = _mp.Value(code, state[key])
        self.__dict__.update(state)

    # -- corpus identification -------------------------------------------------------
    @staticmethod
    def _gold_labels(schema: dict) -> Dict[str, set]:
        out = {d: set() for d in DIMENSIONS}
        ents = schema.get("entities")
        if isinstance(ents, dict):
            out["entities"] = set(ents)
        evs = schema.get("events")
        if isinstance(evs, list):
            out["events"] = {e.get("event_type") for e in evs
                             if isinstance(e, dict) and e.get("event_type")}
        elif isinstance(evs, dict):
            out["events"] = set(evs)
        rels = schema.get("relations")
        if isinstance(rels, list):
            out["relations"] = {k for r in rels if isinstance(r, dict) for k in r}
        structs = schema.get("json_structures")
        if isinstance(structs, list):
            out["structures"] = {k for i in structs if isinstance(i, dict) for k in i}
        return out

    def _candidates(self, gold: Dict[str, set]) -> List[str]:
        """Corpora whose pools contain every gold label this record uses."""
        used = {d: g for d, g in gold.items() if g}
        if not used:
            return []
        return [name for name, pool in self._labels.items()
                if all(labels <= pool[dim] for dim, labels in used.items())]

    def _usable_pool(self, dim: str, candidates: List[str]) -> FrozenSet[str]:
        """Intersection across candidates, and only where the corpus ANNOTATES the dim."""
        pool = None
        for name in candidates:
            spec = self.pools[name]
            if not (spec.get("annotates") or {}).get(dim):
                return frozenset()    # one candidate that does not annotate it vetoes the dim
            have = self._labels[name][dim]
            pool = have if pool is None else (pool & have)
        return pool or frozenset()

    def _own_pool(self, dim: str, corpus: Optional[str]):
        """(labels, spec) of the record's OWN corpus pool for a dimension it annotates, else empty."""
        spec = self.pools.get(corpus or "") or {}
        if not (spec.get("annotates") or {}).get(dim):
            return set(), {}
        have = spec.get(dim) or {}
        return self._labels[corpus][dim], (have if isinstance(have, dict) else {})

    # -- injection -------------------------------------------------------------------
    def inject(self, schema: Any, index: int, corpus: Optional[str] = None) -> Any:
        """Return ``schema`` with up to ``per_dim[d]`` absent labels added per dimension.

        ``corpus`` is the record's source. Dimensions this corpus declares PARTIAL are
        skipped: its gold is not exhaustive there, so an "absent" label may simply be
        unannotated, and injecting it would teach the model to reject something present.
        """
        if not isinstance(schema, dict) or not (self.per_dim or self.schedule):
            return schema
        self.stats["records"] += 1
        skip = self.partial.get(corpus or "", frozenset())
        if skip:
            self.stats["partial_skips"] += 1
        gold = self._gold_labels(schema)
        candidates = self._candidates(gold)
        gold_free = self.gold_free_dims and (corpus or "") in self.pools
        if not candidates and not gold_free:
            self.stats["no_candidate"] += 1
            return schema

        rng = random.Random(_stable_seed(self.seed, self.epoch, index))
        out = dict(schema)
        added = 0

        def budget(k: int) -> int:
            """How many more may be injected, honouring the whole-record token budget."""
            if self.max_per_record is None:
                return k
            return max(0, min(k, self.max_per_record - added))

        def k_for(dim: str) -> int:
            """This record's K for a dimension: the configured count, or log-uniform in 1..count."""
            k = self.dose(dim)
            if k and self.k_sampling == "loguniform":
                import math
                k = max(1, min(k, int(math.exp(rng.uniform(0.0, math.log(k + 1))))))
            return budget(k)

        k = 0 if "entities" in skip else k_for("entities")
        from_own = k and not gold["entities"] and gold_free
        if k and (gold["entities"] or from_own):
            sources = [corpus] if from_own else candidates
            usable = self._usable_pool("entities", sources)
            if usable and len(sources) == 1:
                chosen = _sample_excluding(self._ordered_entities[sources[0]], gold["entities"], k, rng)
            else:
                pool = sorted(usable - gold["entities"])
                chosen = rng.sample(pool, min(k, len(pool)))
            if chosen and from_own:
                self.stats["gold_free_injected"] += len(chosen)
            if chosen:
                # An absent entity query is the label mapped to an EMPTY LIST -- the exact
                # shape GuideScores.inject uses, already supported end to end.
                out["entities"] = {**(out.get("entities") or {}),
                                   **{name: [] for name in chosen}}
                added += len(chosen)

        k = 0 if "events" in skip else k_for("events")
        ev_own = k and not gold["events"] and gold_free
        if k and ((gold["events"] and isinstance(schema.get("events"), list)) or ev_own):
            own_types = self._own_pool("events", corpus)[0] if ev_own else set()
            pool_types = (self._usable_pool("events", candidates) - gold["events"]) if not ev_own else own_types
            chosen = rng.sample(sorted(pool_types), min(k, len(pool_types))) if pool_types else []
            if chosen and ev_own:
                self.stats["gold_free_injected"] += len(chosen)
            role_sources = [corpus] if ev_own else candidates
            if chosen:
                # Menu-only event types: roles come from the pool, gold stays empty. The
                # training path skips an Event with no triggers (processor.py:1183), so these
                # ride a separate key the processor reads alongside the gold list.
                roles = {}
                for name in chosen:
                    for cand in role_sources:
                        spec = (self.pools[cand].get("events") or {}).get(name)
                        if spec:
                            roles[name] = list(spec)
                            break
                    roles.setdefault(name, [])
                out["absent_events"] = {**(out.get("absent_events") or {}), **roles}
                added += len(chosen)

        if self.gold_full_roles and "events" not in skip and gold["events"] and isinstance(schema.get("events"), list):
            self._add_gold_event_roles(out, gold["events"], [corpus] + candidates)

        k = 0 if "relations" in skip else budget(self.dose("relations"))
        if k and gold["relations"] and isinstance(schema.get("relations"), list):
            pool = sorted(self._usable_pool("relations", candidates) - gold["relations"])
            chosen = rng.sample(pool, min(k, len(pool))) if pool else []
            if chosen:
                # NOT the inference shape `{name: {"head": "", "tail": ""}}`: the training
                # loop sees head/tail present and appends ["", ""] as a GOLD pair, so an
                # absent relation would arrive as a bogus instance of empty surfaces.
                out["absent_relations"] = sorted(
                    set(out.get("absent_relations") or []) | set(chosen))
                added += len(chosen)
                with self._epoch_relations.get_lock():
                    self._epoch_relations.value += len(chosen)

        k = 0 if "structures" in skip else budget(self.dose("structures"))
        if k and gold["structures"] and isinstance(schema.get("json_structures"), list):
            pool_names = self._usable_pool("structures", candidates) - gold["structures"]
            chosen = rng.sample(sorted(pool_names), min(k, len(pool_names))) if pool_names else []
            if chosen:
                fields, meta = {}, dict(out.get("record_metadata") or {})
                for name in chosen:
                    for cand in candidates:
                        spec = (self.pools[cand].get("structures") or {}).get(name)
                        if spec:
                            fields[name] = list(spec)
                            break
                    if name in fields and fields[name]:
                        # An absent structure needs record_metadata like a present one, or
                        # compile_record_specs builds no spec for it and the record head
                        # never sees the negative -- it would be a schema entry nobody
                        # decodes. Anchor on the first field, as a real record does.
                        meta.setdefault(name, {"mode": "natural", "anchor": fields[name][0]})
                fields = {n: f for n, f in fields.items() if f}
                if fields:
                    out["absent_structures"] = {**(out.get("absent_structures") or {}), **fields}
                    out["record_metadata"] = meta
                    added += len(fields)

        with self._epoch_records.get_lock():
            self._epoch_records.value += 1
        if added:
            with self._epoch_injected.get_lock():
                self._epoch_injected.value += added
            self.stats["injected"] += added
            self.stats["records_with_injection"] += 1
            # A negative that is actually present is the failure this whole design guards
            # against; assert rather than trust the set arithmetic above.
            assert not (set(out.get("entities") or {}) - set(schema.get("entities") or {})) \
                & gold["entities"], "injected an entity label that is in this record's gold"
            assert not set(out.get("absent_events") or {}) & gold["events"], \
                "injected an event type that is in this record's gold"
            assert not set(out.get("absent_relations") or []) & gold["relations"], \
                "injected a relation that is in this record's gold"
            assert not set(out.get("absent_structures") or {}) & gold["structures"], \
                "injected a structure that is in this record's gold"
        return out

    def _add_gold_event_roles(self, out: dict, gold_types: set, sources: list) -> None:
        """Put each gold event type's full pool role list in ``out["event_roles"]`` (own corpus pool first)."""
        argued = {}
        for e in out.get("events") or []:
            if isinstance(e, dict):
                argued.setdefault(e.get("event_type"), set()).update(
                    a.get("role") for a in e.get("arguments") or [] if isinstance(a, dict))
        roles = {}
        for name in sorted(gold_types):
            for src in sources:
                spec = ((self.pools.get(src or "") or {}).get("events") or {}).get(name)
                if spec:
                    roles[name] = list(spec)
                    break
        if roles:
            out["event_roles"] = roles
            added = sum(len(set(r) - argued.get(t, set())) for t, r in roles.items())
            self.stats["gold_full_role_types"] += len(roles)
            self.stats["gold_full_roles_added"] += added
            with self._epoch_full_roles.get_lock():
                self._epoch_full_roles.value += added

    def composition_line(self) -> str:
        """One deterministic line an A/B gate can actually fail on."""
        n = self.stats["records"] or 1
        dims = ", ".join(f"{d} k={k}" for d, k in sorted(self.per_dim.items())) or "NONE"
        pct = 100.0 * self.stats["records_with_injection"] / n
        return (f"[composition]   negatives: {dims} | {self.stats['injected']:,} labels into "
                f"{self.stats['records_with_injection']:,}/{self.stats['records']:,} records "
                f"({pct:.1f}%) | no-candidate {self.stats['no_candidate']:,}"
                f" | partial-protected {self.stats['partial_skips']:,}"
                + (f" | gold full roles: {self.stats['gold_full_role_types']:,} types, "
                   f"{self.stats['gold_full_roles_added']:,} unargued roles listed" if self.gold_full_roles else ""))


__all__ = ["NegativeLabels", "DIMENSIONS"]
