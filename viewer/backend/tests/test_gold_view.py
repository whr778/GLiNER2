"""gold.py: gold placed as training places it, and every span flagged under the scorer's strict keys."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gold  # noqa: E402
from gliner2.training import eval_metrics as M  # noqa: E402

TEXT = "Ed Smith said Houston-area plants in Houston closed. Smith said more."
ROW = {
    "input": TEXT,
    "output": {
        "entities": {"Person": [{"text": "Ed Smith", "start": 0, "end": 8}],
                     "Location": [{"text": "Houston", "start": 37, "end": 44}]},
        "event_extraction": {"Contact.Communicate": [
            {"triggers": [{"text": "said", "start": 9, "end": 13}],
             "arguments": [{"role": "Speaker", "entity": {"text": "Ed Smith", "start": 0, "end": 8}}]}]},
    },
    "gold": {
        "entities": {"Person": ["Ed Smith", "Smith"], "location": ["Houston"], "Org": ["Acme"]},
        "events": [{"event_type": "Contact.Communicate", "triggers": ["said"],
                    "arguments": [{"role": "Speaker", "entity": "Ed Smith"}]}],
    },
}


def view():
    return gold.record_view(json.loads(json.dumps(ROW)))


def test_thai_gold_surface_is_placed_when_the_sentence_has_no_spaces():
    text = "กรุงเทพเกิดแผ่นดินไหวทำให้มีผู้เสียชีวิตสามคน"
    assert gold.locate(text, "กรุงเทพ") == [(0, 7)]


def test_gold_is_placed_like_training_every_occurrence_and_not_inside_a_hyphenated_word():
    v = view()
    assert [(s["start"], s["end"]) for s in v["gold"]["entities"]["Person"]] == [(0, 8), (3, 8), (53, 58)]
    # "Houston-area" is one word to the splitter, so only the standalone "Houston" is placed.
    assert [(s["start"], s["end"]) for s in v["gold"]["entities"]["location"]] == [(37, 44)]
    assert v["unlocated"] == ["Acme"]


def test_match_flags_agree_with_the_strict_scorer():
    v = view()
    hits = {(label, s["text"]) for label, spans in v["pred"]["entities"].items() for s in spans if s["match"]}
    assert hits == M._gold_entity_set(ROW["gold"]) & M._pred_entity_set(ROW["output"])
    # Case-sensitive like the scorer: gold "location" does not match predicted "Location".
    assert v["pred"]["entities"]["Location"][0]["match"] is False
    mention = v["pred"]["event_extraction"]["Contact.Communicate"][0]
    assert mention["triggers"][0]["match"] and mention["arguments"][0]["entity"]["match"]
    assert v["f1"]["event_argument"] == 1.0


def test_gold_mapped_is_preferred_when_present():
    row = dict(ROW, gold_mapped={"entities": {"Location": ["Houston"]}})
    v = gold.record_view(json.loads(json.dumps(row)))
    assert v["pred"]["entities"]["Location"][0]["match"] is True


def test_record_never_mutates_the_cached_rows(tmp_path):
    path = tmp_path / "preds.jsonl"
    path.write_text(json.dumps(ROW, ensure_ascii=False) + "\n", encoding="utf-8")
    first = gold.record(str(path), 0)
    assert "match" not in json.dumps(gold.rows_of(str(path)))
    assert gold.record(str(path), 0) == first
    assert gold.summary(str(path))["gold_key"] == "gold"


def test_picker_lists_only_infer_outputs_and_flags_files_without_spans(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "spans.jsonl").write_text(json.dumps(ROW) + "\n", encoding="utf-8")
    bare = dict(ROW, output={"entities": {"Person": ["Ed Smith"]}}, gold_mapped={})
    (tmp_path / "bare.jsonl").write_text(json.dumps(bare) + "\n", encoding="utf-8")
    (tmp_path / "corpus.train.jsonl").write_text(json.dumps({"input": TEXT, "output": {}}) + "\n", encoding="utf-8")
    (tmp_path / "broken.jsonl").write_text("{not json\n", encoding="utf-8")
    got = {f["name"]: (f["spans"], f["gold_mapped"]) for f in gold.list_files(str(tmp_path))}
    assert got == {"sub/spans.jsonl": (True, False), "bare.jsonl": (False, True)}


def test_arguments_link_to_their_entity_on_both_sides_and_scores_do_not_move():
    row = json.loads(json.dumps(ROW))
    row["output"]["event_extraction"]["Contact.Communicate"][0]["arguments"].append(
        {"role": "Place", "entity": {"text": "plants", "start": 27, "end": 33}})
    v = gold.record_view(row)
    pred_arg, derived_arg = v["pred"]["event_extraction"]["Contact.Communicate"][0]["arguments"]
    assert pred_arg["entity_id"] == v["pred"]["entities"]["Person"][0]["id"]
    (d,) = v["pred"]["derived_entities"]
    assert (d["text"], d["id"]) == ("plants", derived_arg["entity_id"])
    gold_arg = v["gold"]["event_extraction"]["Contact.Communicate"][0]["arguments"][0]
    assert gold_arg["entity_id"] == v["gold"]["entities"]["Person"][0]["id"]
    assert v["f1"] == gold._f1(row["gold"], row["output"])



def test_a_training_data_row_shows_its_annotations(tmp_path):
    """A train/val/test row has no gold key: its output IS the gold (bare surfaces), with no prediction.
    Read as a prediction, its surfaces reached argument_links as strings and the record endpoint 500'd."""
    row = {"input": TEXT, "output": {"entities": {"Person": ["Ed Smith"]},
                                     "events": [{"event_type": "Contact.Communicate", "triggers": ["said"],
                                                 "arguments": [{"role": "Speaker", "entity": "Ed Smith"}]}]}}
    p = tmp_path / "data.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert gold.summary(str(p))["data_file"]
    r = gold.record(str(p), 0)
    assert r["data_row"] and not r["has_gold"] and r["diffs"] == []
    ent = r["pred"]["entities"]["Person"][0]
    assert (ent["text"], ent["start"], ent["end"]) == ("Ed Smith", 0, 8)
    mention = r["pred"]["event_extraction"]["Contact.Communicate"][0]
    assert mention["triggers"][0]["start"] == 9 and "trigger_key" not in mention


def _m(text, start):
    return {"text": text, "start": start, "end": start + len(text)}


def test_coref_merge_marks_the_smaller_side_and_pairs_score():
    a1, a2, a3, b1 = _m("Ann", 0), _m("she", 10), _m("Ann", 20), _m("Bea", 30)
    gold_c = [[a1, a2, a3], [b1, _m("Bea", 40)]]
    pred_c = gold.coref_view([[a1, a2, a3, b1]])
    gold._mark_coref(pred_c, gold.coref_view(gold_c))
    assert [m["match"] for m in pred_c[0]] == [True, True, True, False]
    assert gold.coref_view([[a1]]) == []
    assert len(gold.coref_pairs(gold_c)) == 4


def test_missing_coref_key_is_not_scored_and_gold_clusters_stay_visible():
    row = json.loads(json.dumps(ROW))
    row["gold_coref"] = [[_m("Ann", 0), _m("she", 9)]]
    assert "coref" not in gold._f1(row["gold"], row["output"], row["gold_coref"])
    v = gold.record_view(row)
    assert v["entity_coref_decoded"] is False
    assert "coref" not in v["f1"]
    assert "coref_clusters" not in v["pred"]
    assert [[m["text"] for m in c] for c in v["gold"]["coref_clusters"]] == [["Ann", "she"]]
    assert "match" not in v["gold"]["coref_clusters"][0][0]


def test_empty_coref_list_scores_mention_pair_f1_at_zero():
    row = json.loads(json.dumps(ROW))
    row["gold_coref"] = [[_m("Ann", 0), _m("she", 9)]]
    row["output"]["coref_clusters"] = []
    v = gold.record_view(row)
    assert v["entity_coref_decoded"] is True
    assert v["f1"]["coref"] == 0.0


def test_multi_trigger_event_keeps_strict_zero_and_adds_cluster_f1():
    text = "They shot Lee then killed him."
    killed = text.index("killed")
    lee = text.index("Lee")
    row = {
        "input": text,
        "output": {"event_extraction": {"Attack": [{
            "triggers": [{"text": "killed", "start": killed, "end": killed + 6}],
            "arguments": [{"role": "Target", "entity": {"text": "Lee", "start": lee, "end": lee + 3}}],
        }]}},
        "gold": {"events": [{"event_type": "Attack", "triggers": ["shot", "killed"],
                             "arguments": [{"role": "Target", "entity": "Lee"}]}]},
    }
    v = gold.record_view(json.loads(json.dumps(row)))
    assert v["f1"]["event_argument"] == 0.0
    assert v["f1"]["event_cluster"] == 1.0
    assert v["f1"]["event_cluster_argument"] == 1.0


def test_data_row_marks_an_argument_span_with_its_cluster():
    text = "Ann said she left."
    base = {"input": text, "output": {"events": [{
        "event_type": "Leave", "triggers": ["left"],
        "arguments": [{"role": "Person", "entity": "Ann"}],
    }]}}
    marked = gold.data_view(dict(base, coref_clusters=[[_m("Ann", 0), _m("she", 9)]]))
    args = marked["pred"]["event_extraction"]["Leave"][0]["arguments"]
    assert [(a["entity"]["text"], a["coref_cluster"], a["role"]) for a in args] == [
        ("Ann", 0, "Person"), ("she", 0, "Person")]
    plain = gold.data_view(base)
    assert "coref_cluster" not in plain["pred"]["event_extraction"]["Leave"][0]["arguments"][0]


def test_data_row_carries_its_coref_clusters(tmp_path):
    row = {"input": "Ann said she left.", "output": {},
           "coref_clusters": [[_m("Ann", 0), _m("she", 9)], [_m("left", 13)]]}
    p = tmp_path / "coref.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    r = gold.record(str(p), 0)
    assert [[m["text"] for m in c] for c in r["pred"]["coref_clusters"]] == [["Ann", "she"]]


def test_offset_gold_events_keep_exact_spans_and_score_strict_matches():
    row = json.loads(json.dumps(ROW))
    row["gold"]["events"] = [{
        "event_type": "Contact.Communicate",
        "triggers": [{"text": "said", "start": 9, "end": 13}],
        "arguments": [{"role": "Speaker", "entity": {"text": "Ed Smith", "start": 0, "end": 8}}],
    }]
    v = gold.record_view(row)
    g_ev = v["gold"]["event_extraction"]["Contact.Communicate"][0]
    assert g_ev["triggers"] == [{"text": "said", "start": 9, "end": 13, "match": True}]
    assert g_ev["arguments"][0]["entity"]["start"] == 0
    assert g_ev["arguments"][0]["entity"]["match"] is True
    assert v["f1"]["event_trigger"] == 1.0
    assert v["f1"]["event_argument"] == 1.0


def test_spanless_predictions_open_without_500_and_coref_does_not_fake_spans(tmp_path):
    """infer.py without --include-spans writes string entities (or confidence-only dicts) while
    in-engine coref still writes span-bearing coref_clusters; viewer must open cleanly and report spans=False."""
    text = "Rebels bombed the bridge. They fled."
    bare_row = {
        "input": text,
        "output": {
            "entities": {"PER.Group": ["Rebels"]},
            "event_extraction": {"Conflict.Attack": [{
                "triggers": ["bombed"],
                "arguments": [{"role": "Attacker", "entity": "Rebels"}],
            }]},
            "coref_clusters": [[_m("Rebels", 0), _m("They", 26)]],
        },
        "gold": {
            "entities": {"PER.Group": ["Rebels"]},
            "events": [{"event_type": "Conflict.Attack", "triggers": ["bombed"],
                        "arguments": [{"role": "Attacker", "entity": "Rebels"}]}],
        },
        "gold_coref": [[_m("Rebels", 0), _m("They", 26)]],
    }
    conf_row = json.loads(json.dumps(bare_row))
    conf_row["output"]["entities"]["PER.Group"] = [{"text": "Rebels", "confidence": 0.9}]

    p_bare = tmp_path / "ace_bare.jsonl"
    p_bare.write_text(json.dumps(bare_row) + "\n", encoding="utf-8")
    p_conf = tmp_path / "ace_conf.jsonl"
    p_conf.write_text(json.dumps(conf_row) + "\n", encoding="utf-8")

    listed = {f["name"]: f["spans"] for f in gold.list_files(str(tmp_path))}
    assert listed == {"ace_bare.jsonl": False, "ace_conf.jsonl": False}

    for path in (p_bare, p_conf):
        s = gold.summary(str(path))
        assert s["records"][0]["f1"]["entity"] == 1.0
        assert s["records"][0]["f1"]["coref"] == 1.0
        rec = gold.record(str(path), 0)
        assert rec["f1"]["event_argument"] == 1.0
        assert rec["pred"]["derived_entities"] == []


def test_record_view_tags_coref_cluster_without_fabricating_args_and_adapts_office_ace():
    text = "Rebels bombed the bridge. They fled."
    row = {
        "input": text,
        "output": {
            "entities": {"PER.Group": [_m("Rebels", 0)]},
            "relation_extraction": {"Phys.Located": [[_m("Rebels", 0), _m("the bridge", 14)]]},
            "event_extraction": {"Conflict.Attack": [{
                "triggers": [_m("bombed", 7)],
                "arguments": [{"role": "Attacker", "entity": _m("Rebels", 0)}],
            }]},
            "coref_clusters": [[_m("Rebels", 0), _m("They", 26)]],
        },
        "gold": {
            "entities": {"PER.Group": ["Rebels"]},
            "relations": [{"Phys.Located": {"head": "Rebels", "tail": "the bridge"}}],
            "events": [{"event_type": "Conflict.Attack", "triggers": ["bombed"],
                        "arguments": [{"role": "Attacker", "entity": "Rebels"}]}],
            "event_facts": [{"event_type": "Conflict.Attack",
                             "triggers": [{"start": 7, "end": 13, "text": "bombed"}],
                             "arguments": [{"role": "Attacker", "start": 0, "end": 6, "text": "Rebels"}]}],
            "clusters": [{"cluster_id": "e1", "mentions": [[0, 6], [26, 30]]}],
        },
    }
    v = gold.record_view(json.loads(json.dumps(row)))
    args = v["pred"]["event_extraction"]["Conflict.Attack"][0]["arguments"]
    assert [(a["entity"]["text"], a["coref_cluster"]) for a in args] == [("Rebels", 0)]
    assert v["pred"]["relation_extraction"]["Phys.Located"][0][0]["match"] is True
    assert v["f1"]["coref"] == 1.0
    assert [[m["text"] for m in c] for c in v["gold"]["coref_clusters"]] == [["Rebels", "They"]]


def test_structures_score_place_strip_instance_confidence_and_handle_unlocated_and_spanless():
    text = "The quake left 6 dead and around 32 injured."
    row = {
        "input": text,
        "output": {
            "casualty_report": [{
                "dead": {"text": "6", "confidence": 0.99, "start": 15, "end": 16},
                "injured": [{"text": "32", "confidence": 0.95, "start": 33, "end": 35}],
                "confidence": 0.97,
            }],
            "sentiment": {"label": "negative", "confidence": 0.9},
            "derived_entities": [{"id": "e1", "text": "quake", "start": 4, "end": 9, "types": ["Event"]}],
        },
        "gold": {
            "json_structures": [{"casualty_report": {"dead": "6", "injured": "32", "missing": "9"}}],
            "classifications": [{"task": "sentiment", "true_label": "negative"}],
        },
    }
    v = gold.record_view(json.loads(json.dumps(row)))
    # 2 TP, 0 FP, 1 FN -> strict micro F1 = 4/5 = 0.8; derived_entities & sentiment are not structures.
    assert set(v["pred"]["structures"]) == {"casualty_report"}
    assert "confidence" not in v["pred"]["structures"]["casualty_report"][0]
    assert v["pred"]["structures"]["casualty_report"][0]["dead"][0]["match"] is True
    assert v["pred"]["structures"]["casualty_report"][0]["injured"][0]["match"] is True
    # Unlocated gold "9" stays spanless in gold.structures so the table shows it, and appears in unlocated.
    assert v["gold"]["structures"]["casualty_report"][0]["missing"] == [{"text": "9", "match": False}]
    assert v["unlocated"] == ["9"]
    assert v["f1"]["structure"] == 0.8
    assert v["f1"]["classification"] == 1.0

    # Spanless structure prediction still scores and populates structures without crashing.
    bare = json.loads(json.dumps(row))
    bare["output"]["casualty_report"] = [{"dead": "6", "injured": "32"}]
    vb = gold.record_view(bare)
    assert vb["f1"]["structure"] == 0.8
    assert vb["pred"]["structures"]["casualty_report"][0]["dead"] == [{"text": "6", "match": True}]


def test_data_row_places_structures_and_classifications(tmp_path):
    row = {
        "input": "Quake left 6 dead and 32 injured.",
        "output": {
            "json_structures": [{"casualty_report": {"dead": "6", "injured": "32"}}],
            "classifications": [{"task": "severity", "true_label": "high"}],
        },
    }
    p = tmp_path / "struct.val.jsonl"
    p.write_text(json.dumps(row) + "\n", encoding="utf-8")
    r = gold.record(str(p), 0)
    assert r["data_row"] and not r["has_gold"] and r["diffs"] == []
    assert r["pred"]["structures"]["casualty_report"][0]["dead"] == [{"text": "6", "start": 11, "end": 12}]
    assert r["classifications"] == [{"task": "severity", "gold": ["high"], "pred": None, "match": False}]


def test_multilabel_classification_overprediction_is_not_a_match():
    rows = gold._classifications(
        {"classifications": [{"task": "topic", "true_label": ["cyber"]}]},
        {"topic": [{"label": "cyber"}, {"label": "finance"}]},
    )
    assert rows[0]["match"] is False
    exact = gold._classifications(
        {"classifications": [{"task": "topic", "true_label": ["cyber"]}]},
        {"topic": [{"label": "cyber"}]},
    )
    assert exact[0]["match"] is True


def test_negative_record_index_raises(tmp_path):
    p = tmp_path / "one.jsonl"
    p.write_text(json.dumps({"input": "x", "output": {}, "gold": {}}) + "\n", encoding="utf-8")
    try:
        gold.record(str(p), -1)
        raise AssertionError("expected IndexError")
    except IndexError:
        pass
