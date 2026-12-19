"""Preflight for the Option 4 retest. Exits non-zero when the pair is not comparable.

The two configs may differ in the train file, the output dir, the experiment
name, and the partial_annotation corpus name. Eval files, the checkpoint, the
schedule, and the selection metric must match. The treatment train file must be
the control's documents with Event<Role> spans added and events unchanged, and
those texts must not appear in the CMNEE val or test files.

    uv run python tools/train/check_roles4_pair.py
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONTROL_YAML = ROOT / "tools/train/config/ab/roles4-control.yaml"
TREATMENT_YAML = ROOT / "tools/train/config/ab/roles4-treatment.yaml"
LABELS = ROOT / "tools/train/config/labels/unified-full-v4.yaml"

ROLE_LABELS = (
    "EventSubject", "EventEquipment", "EventDate", "EventObject", "EventMaterials",
    "EventLocation", "EventMilitaryforce", "EventContent", "EventResult",
    "EventQuantity", "EventArea",
)

_IGNORE = {("training", "output_dir"), ("training", "experiment_name")}


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _flatten(obj, prefix=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _flatten(value, prefix + (str(key),))
    else:
        yield prefix, obj


def assert_pair_configs(control: dict, treatment: dict) -> None:
    """Raise SystemExit unless the configs differ only by the train file."""
    c_data = control.get("data") or {}
    t_data = treatment.get("data") or {}
    c_files = (c_data.get("event_files") or {}).get("cmnee") or {}
    t_files = (t_data.get("event_files") or {}).get("cmnee") or {}
    if c_files.get("val") != "data/cmnee.val.jsonl" or t_files.get("val") != c_files.get("val"):
        raise SystemExit("[roles4] val file differs across arms")
    if c_files.get("test") != "data/cmnee.test.jsonl" or t_files.get("test") != c_files.get("test"):
        raise SystemExit("[roles4] test file differs across arms")
    if c_files.get("train") or t_files.get("train"):
        raise SystemExit("[roles4] event_files train would alias the corpus name away from the file")
    if c_data.get("corpora") != ["data/cmnee_ner_off"]:
        raise SystemExit(f"[roles4] control corpora is {c_data.get('corpora')}")
    if t_data.get("corpora") != ["data/cmnee_roles4"]:
        raise SystemExit(f"[roles4] treatment corpora is {t_data.get('corpora')}")
    if c_data.get("train_only") != ["cmnee_ner_off"] or t_data.get("train_only") != ["cmnee_roles4"]:
        raise SystemExit("[roles4] train_only must keep the train corpus out of val and test")
    if (c_data.get("partial_annotation") or {}) != {"cmnee_ner_off": ["entities"]}:
        raise SystemExit("[roles4] control partial_annotation is not cmnee_ner_off entities")
    if (t_data.get("partial_annotation") or {}) != {"cmnee_roles4": ["entities"]}:
        raise SystemExit("[roles4] treatment partial_annotation is not cmnee_roles4 entities")
    if (control.get("training") or {}).get("metric_for_best") != "eval_event_argument_strict_micro_f1":
        raise SystemExit("[roles4] selection metric is not event_argument strict micro-F1")
    if "entities" in ((control.get("training") or {}).get("negative_labels_per_dim") or {}):
        raise SystemExit("[roles4] entity negatives are on; both train files are partial")

    c_flat = {key: value for key, value in _flatten(control) if key[:1] != ("data",)}
    t_flat = {key: value for key, value in _flatten(treatment) if key[:1] != ("data",)}
    if set(c_flat) != set(t_flat):
        raise SystemExit(f"[roles4] config keys differ: {sorted(set(c_flat) ^ set(t_flat))[:8]}")
    drifted = []
    for key, value in c_flat.items():
        if key[:2] in _IGNORE or key[:1] == ("data",):
            continue
        if t_flat[key] != value:
            drifted.append(".".join(key))
    if drifted:
        raise SystemExit(f"[roles4] arms differ outside the train file: {drifted}")


def _read(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _by_text(records: list[dict], label: str) -> dict[str, dict]:
    out = {}
    for rec in records:
        text = rec.get("input") or ""
        if text in out:
            raise SystemExit(f"[roles4] duplicate text in {label}")
        out[text] = rec
    return out


def assert_train_files(control_path: Path, treatment_path: Path, roles_path: Path,
                       val_path: Path, test_path: Path) -> None:
    """Raise SystemExit unless the treatment adds role spans and nothing else."""
    control = _by_text(_read(control_path), "control train")
    treatment = _by_text(_read(treatment_path), "treatment train")
    roles = _by_text(_read(roles_path), "roles train")
    if set(control) != set(treatment) or set(control) != set(roles):
        raise SystemExit("[roles4] train texts are not the same three ways")
    val = set(_by_text(_read(val_path), "val"))
    test = set(_by_text(_read(test_path), "test"))
    hit_val = len(set(control) & val)
    hit_test = len(set(control) & test)
    if hit_val or hit_test:
        raise SystemExit(f"[roles4] train overlaps eval: val {hit_val} test {hit_test}")

    added = {label: 0 for label in ROLE_LABELS}
    for text, base in control.items():
        base_out = base.get("output") or {}
        treat_out = treatment[text].get("output") or {}
        if (base_out.get("events") or []) != (treat_out.get("events") or []):
            raise SystemExit("[roles4] an event list changed")
        if "coref_clusters" not in base or base["coref_clusters"] != treatment[text].get("coref_clusters"):
            raise SystemExit("[roles4] coreference clusters missing or changed")
        base_ent = base_out.get("entities") or {}
        treat_ent = treat_out.get("entities") or {}
        extra = {k: v for k, v in treat_ent.items() if k not in base_ent}
        missing = [k for k in base_ent if k not in treat_ent or treat_ent[k] != base_ent[k]]
        roles_ent = (roles[text].get("output") or {}).get("entities") or {}
        if missing or extra != roles_ent:
            raise SystemExit("[roles4] entity delta is not the roles file")
        unknown = set(extra) - set(ROLE_LABELS)
        if unknown:
            raise SystemExit(f"[roles4] unexpected entity label {sorted(unknown)}")
        for label, spans in extra.items():
            added[label] += len(spans) if isinstance(spans, list) else 1
    print(f"[roles4] train records {len(control)} events unchanged")
    print("[roles4] overlap val 0 test 0")
    print("[roles4] added " + " ".join(f"{k}={v}" for k, v in added.items()))


def assert_label_map(labels_path: Path) -> None:
    """The eleven spellings each rewrite to their own target, and nothing else does."""
    mapping = (_load_yaml(labels_path).get("labels") or {}).get("entities", {}).get("map") or {}
    targets = {}
    for label in ROLE_LABELS:
        target = mapping.get(label)
        if not target or target == label:
            raise SystemExit(f"[roles4] {label} has no entity rewrite in {labels_path.name}")
        targets.setdefault(target, []).append(label)
    shared = {t: srcs for t, srcs in targets.items() if len(srcs) != 1}
    if shared:
        raise SystemExit(f"[roles4] role labels share a target: {shared}")
    owned = set(targets)
    others = [f"{src}->{tgt}" for src, tgt in mapping.items()
              if tgt in owned and src not in ROLE_LABELS]
    if others:
        raise SystemExit(f"[roles4] another entity label maps onto a role target: {others[:4]}")
    shown = ", ".join(f"{label}->{mapping[label]}" for label in ROLE_LABELS[:2])
    print(f"[roles4] label map {shown} ({len(ROLE_LABELS)} targets, each unique)")


def main() -> None:
    control = _load_yaml(CONTROL_YAML)
    treatment = _load_yaml(TREATMENT_YAML)
    assert_pair_configs(control, treatment)
    print("[roles4] configs: one variable, the train file")
    assert_label_map(LABELS)
    data = ROOT / "data"
    assert_train_files(
        data / "cmnee_ner_off.train.jsonl",
        data / "cmnee_roles4.train.jsonl",
        data / "cmnee_roles_ner.train.jsonl",
        data / "cmnee.val.jsonl",
        data / "cmnee.test.jsonl",
    )
    print("[roles4] PASS")


if __name__ == "__main__":
    main()
