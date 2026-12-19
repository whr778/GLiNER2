"""CMNEE offset train retains partial entities and the raw argument clusters."""
import json
import sys
from pathlib import Path

import pytest

from tools.train.check_roles4_pair import assert_train_files

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))
from _split import dumps_record  # noqa: E402
from add_event_type_classification import add_event_type_classification  # noqa: E402
from build_cmnee_ner_off import assemble, build  # noqa: E402
from merge_role_entities import merge  # noqa: E402
from restore_cmnee_coref import index_rows, restore  # noqa: E402


def _write(path, rows):
    path.write_text("".join(dumps_record(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def corpus(tmp_path):
    first = {"text": "甲", "offset": [0, 1]}
    second = {"text": "甲", "offset": [3, 4]}
    raw = {"text": "甲\u200b见甲", "coref_arguments": [[first, second]],
           "event_list": [{"event_type": "Meeting", "trigger": {"text": "见", "offset": [2, 3]},
                           "arguments": [dict(second, role="Guest")]}]}
    event = {"event_type": "Meeting", "triggers": ["见"], "arguments": [{"role": "Guest", "entity": "甲"}]}
    ner = {"input": "甲见甲", "output": {"events": [event], "entities": {"Person": ["甲"]}}}
    source = tmp_path / "cmnee/CMNEE/train.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps([raw], ensure_ascii=False), encoding="utf-8")
    _write(tmp_path / "cmnee_ner.train.jsonl", [ner])
    _write(tmp_path / "cmnee.val.jsonl", [{"input": "验证"}])
    _write(tmp_path / "cmnee.test.jsonl", [{"input": "测试"}])
    return raw, ner


def test_rebuild_keeps_annotated_occurrence_and_both_cluster_mentions(tmp_path, corpus):
    _, ner = corpus
    dest = tmp_path / "cmnee_ner_off.train.jsonl"
    first = {"text": "甲", "start": 0, "end": 1}
    second = {"text": "甲", "start": 2, "end": 3}
    event = {"event_type": "Meeting", "triggers": [{"text": "见", "start": 1, "end": 2}],
             "arguments": [{"role": "Guest", "entity": second}]}
    old = dict(ner, output=dict(ner["output"], events=[event]))
    _write(dest, [old])
    build(tmp_path)
    expected = dict(old, coref_clusters=[[first, second]])
    assert json.loads(dest.read_text(encoding="utf-8")) == expected


def test_restore_preserves_legacy_text_and_rebases_classification_offsets(tmp_path, corpus):
    raw, ner = corpus
    path = tmp_path / "legacy.jsonl"
    legacy = dict(ner, input=raw["text"])
    path.write_text(json.dumps(legacy, ensure_ascii=False) + "\n", encoding="utf-8")
    restore(path, index_rows([raw]))
    row = json.loads(path.read_text(encoding="utf-8"))
    assert row["input"] == legacy["input"]
    assert row["coref_clusters"][0][1]["start"] == 3
    classified = json.loads(dumps_record(add_event_type_classification([row])[0]))
    assert classified["input"] == ner["input"]
    assert classified["coref_clusters"][0][1] == {"text": "甲", "start": 2, "end": 3}


def test_restore_mixed_events_matches_offsets_and_leaves_non_events_alone(tmp_path, corpus):
    raw, ner = corpus
    path = tmp_path / "mix.jsonl"
    anchored = next(assemble([raw], [ner]))
    other = {"input": ner["input"], "output": {}, "coref_clusters": []}
    _write(path, [other, ner, dict(anchored, coref_clusters=[])])
    restore(path, index_rows([dict(raw, event_list=[]), raw]), mixed=True)
    rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    assert rows == [other, dict(ner, coref_clusters=anchored["coref_clusters"]), anchored]
    before = path.read_bytes()
    with pytest.raises(ValueError, match="conflicting"):
        restore(path, index_rows([raw, dict(raw, coref_arguments=[])]), mixed=True)
    assert path.read_bytes() == before


def test_role_pair_rejects_a_stale_training_file(tmp_path, corpus):
    build(tmp_path)
    dest = tmp_path / "cmnee_ner_off.train.jsonl"
    roles = tmp_path / "roles.jsonl"
    _write(roles, [{"input": "甲见甲", "output": {"entities": {"EventSubject": ["甲"]}}}])
    treatment = tmp_path / "treatment.jsonl"
    rows = merge(dest, roles)
    paths = dest, treatment, roles, tmp_path / "cmnee.val.jsonl", tmp_path / "cmnee.test.jsonl"
    _write(treatment, rows)
    assert_train_files(*paths)
    del rows[0]["coref_clusters"]
    _write(treatment, rows)
    with pytest.raises(SystemExit, match="coreference clusters"):
        assert_train_files(*paths)


def test_uses_ner_order_and_only_selected_documents(corpus):
    raw, ner = corpus
    extra = dict(raw, text=raw["text"] + "。", coref_arguments=[])
    rows = list(assemble([raw, extra, {"text": "unused"}], [dict(ner, input="甲见甲。"), ner]))
    assert [r["input"] for r in rows] == ["甲见甲。", "甲见甲"]
    assert rows[0]["coref_clusters"] == []


def test_rejects_ambiguous_join_and_lost_mentions(corpus):
    raw, ner = corpus
    with pytest.raises(ValueError, match="Ambiguous"):
        list(assemble([raw, dict(raw, text=ner["input"])], [ner]))
    raw["coref_arguments"][0][1]["offset"] = [2, 3]
    with pytest.raises(ValueError, match="Lost coreference mention"):
        list(assemble([raw], [ner]))


def test_refuses_to_change_existing_labels_or_admit_held_out_text(tmp_path, corpus):
    _, ner = corpus
    dest = tmp_path / "cmnee_ner_off.train.jsonl"
    _write(dest, [ner])
    before = dest.read_bytes()
    with pytest.raises(ValueError, match="Non-coreference data changed"):
        build(tmp_path)
    _write(tmp_path / "cmnee.test.jsonl", [{"input": "甲\u200b见甲"}])
    with pytest.raises(ValueError, match="overlapping"):
        build(tmp_path)
    assert dest.read_bytes() == before
