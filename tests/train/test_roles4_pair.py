"""The Option 4 pair is one train file, and the checker fails when that stops being true."""

import copy
import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def _mod():
    path = ROOT / "tools/train/check_roles4_pair.py"
    spec = importlib.util.spec_from_file_location("check_roles4_pair", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _configs():
    module = _mod()
    control = yaml.safe_load(module.CONTROL_YAML.read_text(encoding="utf-8"))
    treatment = yaml.safe_load(module.TREATMENT_YAML.read_text(encoding="utf-8"))
    return module, control, treatment


def test_real_configs_differ_by_the_train_file():
    module, control, treatment = _configs()
    module.assert_pair_configs(control, treatment)


def test_a_second_difference_fails():
    module, control, treatment = _configs()
    treatment = copy.deepcopy(treatment)
    treatment["training"]["num_epochs"] = 9
    with pytest.raises(SystemExit, match="arms differ"):
        module.assert_pair_configs(control, treatment)


def test_loading_the_roles_eval_split_fails():
    module, control, treatment = _configs()
    treatment = copy.deepcopy(treatment)
    treatment["data"]["corpora"] = ["data/cmnee_roles_ner"]
    with pytest.raises(SystemExit, match="treatment corpora"):
        module.assert_pair_configs(control, treatment)


def test_missing_train_only_fails():
    module, control, treatment = _configs()
    treatment = copy.deepcopy(treatment)
    treatment["data"]["train_only"] = []
    with pytest.raises(SystemExit, match="train_only"):
        module.assert_pair_configs(control, treatment)


def test_changed_events_fail(tmp_path):
    module = _mod()
    control = tmp_path / "control.jsonl"
    treatment = tmp_path / "treatment.jsonl"
    roles = tmp_path / "roles.jsonl"
    val = tmp_path / "val.jsonl"
    test = tmp_path / "test.jsonl"
    control.write_text(
        '{"input": "doc", "output": {"events": [{"event_type": "A"}], "entities": {"Person": ["Ann"]}}}\n',
        encoding="utf-8",
    )
    treatment.write_text(
        '{"input": "doc", "output": {"events": [{"event_type": "B"}], "entities": {"Person": ["Ann"], "EventSubject": ["Ann"]}}}\n',
        encoding="utf-8",
    )
    roles.write_text(
        '{"input": "doc", "output": {"entities": {"EventSubject": ["Ann"]}}}\n',
        encoding="utf-8",
    )
    val.write_text('{"input": "other", "output": {}}\n', encoding="utf-8")
    test.write_text('{"input": "held", "output": {}}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="event list changed"):
        module.assert_train_files(control, treatment, roles, val, test)


def test_eval_overlap_fails(tmp_path):
    module = _mod()
    row = '{"input": "doc", "output": {"events": [{"event_type": "A"}], "entities": {"Person": ["Ann"]}}}\n'
    treat = '{"input": "doc", "output": {"events": [{"event_type": "A"}], "entities": {"Person": ["Ann"], "EventSubject": ["Ann"]}}}\n'
    roles = '{"input": "doc", "output": {"entities": {"EventSubject": ["Ann"]}}}\n'
    (tmp_path / "c.jsonl").write_text(row, encoding="utf-8")
    (tmp_path / "t.jsonl").write_text(treat, encoding="utf-8")
    (tmp_path / "r.jsonl").write_text(roles, encoding="utf-8")
    (tmp_path / "v.jsonl").write_text('{"input": "doc", "output": {}}\n', encoding="utf-8")
    (tmp_path / "s.jsonl").write_text('{"input": "held", "output": {}}\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="train overlaps eval"):
        module.assert_train_files(
            tmp_path / "c.jsonl", tmp_path / "t.jsonl", tmp_path / "r.jsonl",
            tmp_path / "v.jsonl", tmp_path / "s.jsonl",
        )
