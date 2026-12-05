"""tools/train/score_predictions.py: scoring an infer.py file must equal scoring in compute_metrics."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "train"))
import score_predictions as S  # noqa: E402
import train as T  # noqa: E402

from gliner2.training.eval_metrics import compute_metrics, score_predictions  # noqa: E402

GOLD = {"entities": {"person": ["Olaf Scholz"], "location": ["Berlin"]},
        "events": [{"event_type": "Contact.Meet", "triggers": ["met"],
                    "arguments": [{"role": "Participant", "entity": "Olaf Scholz"}]}]}
PRED = {"entities": {"person": [{"text": "Olaf Scholz", "start": 0, "end": 11, "confidence": 0.9}], "location": []},
        "event_extraction": {"Contact.Meet": [{"triggers": ["met"], "arguments": [{"role": "Participant", "entity": "Olaf Scholz"}]}]}}


class _Model:
    """batch_extract returns fixed predictions, so compute_metrics' scoring half is what differs."""
    def __init__(self, preds):
        self.preds = preds

    def batch_extract(self, texts, schemas, **kw):
        return self.preds[: len(texts)]


def test_score_predictions_equals_compute_metrics():
    golds, preds = [GOLD, {"entities": {"person": ["Ann"]}}], [PRED, {"entities": {"person": ["Bob"]}}]
    data = [("Olaf Scholz met in Berlin.", golds[0]), ("Ann", golds[1])]
    assert compute_metrics(_Model(preds), data, report=False) == score_predictions(golds, preds, report=False)


def test_gold_key_auto_mapped_and_mixed():
    assert S.gold_key([{"gold": {}, "gold_mapped": {}}], "auto") == "gold_mapped"
    assert S.gold_key([{"gold": {}}], "auto") == "gold"
    with pytest.raises(SystemExit):
        S.gold_key([{"gold": {}, "gold_mapped": {}}, {"gold": {}}], "auto")


def test_prepare_drops_no_gold_and_exact_duplicates():
    rows = [{"input": "a", "output": PRED, "gold": GOLD}, {"input": "a", "output": PRED, "gold": GOLD},
            {"input": "b", "output": {}, "gold": {}}]
    records, dropped = S.prepare(rows, "gold")
    assert len(records) == 1 and dropped == {"no_gold": 1, "duplicate": 1, "adapted": 0}


def test_off_menu_counts_predictions_outside_the_gold_menu():
    on = [{"output": GOLD, "pred": PRED}]
    off = [{"output": GOLD, "pred": {"entities": {"weapon": ["gun"]}}}]
    assert S.off_menu(on) == 0 and S.off_menu(off) == 1


def test_by_language_block_projects_and_names_folded():
    block = T.by_language_block({"eng": {"eval_x": 1.0, "eval_y_classification_report": "...", "other": 2}}, {"kor": 1})
    assert block == {"by_language": {"eng": {"eval_x": 1.0}}, "by_language_folded": {"kor": 1}}


def test_cli_end_to_end(tmp_path):
    p = tmp_path / "preds.jsonl"
    p.write_text(json.dumps({"input": "Olaf Scholz met in Berlin.", "output": PRED, "gold": GOLD}) + "\n", encoding="utf-8")
    out = tmp_path / "m.json"
    S.main(["--predictions", str(p), "--out", str(out)])
    m = json.loads(out.read_text())
    assert m["eval_entity_strict_micro_f1"] == score_predictions([GOLD], [PRED], report=False)["eval_entity_strict_micro_f1"]
    assert m["scored_from"]["records"] == 1


def test_card_is_the_metrics_without_model_card_prose():
    m = score_predictions([GOLD], [PRED], report=False)
    table = S.metrics_table(m, "All records (preds.jsonl, gold `gold`, menu app:news55.json)")
    assert "own gold" not in table and "eval.py" not in table and "menu app:news55.json" in table
    assert f"| entity (strict -> relaxed) | {m['eval_entity_strict_micro_precision']:.3f} -> " in table
    assert "| event_argument (strict -> relaxed) |" in table and "| Arg-C (OneIE) |" in table


def test_per_head_is_bound_without_a_threshold_sweep():
    """A run with no threshold sweep still names per_head.

    The Thai NER arm wrote the blind test, then died in the model-card call
    with UnboundLocalError because per_head is only assigned inside the sweep.
    """
    import ast
    tree = ast.parse(Path(__file__).resolve().parents[1].joinpath("tools/train/train.py").read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")

    def is_sweep(node):
        test = getattr(node, "test", None)
        values = getattr(test, "values", ())
        return any(isinstance(v, ast.Name) and v.id == "threshold_sweep_cfg" for v in values)

    idx = next(i for i, n in enumerate(main.body) if isinstance(n, ast.If) and is_sweep(n))
    prior = main.body[:idx]
    assert any(
        isinstance(n, ast.AnnAssign)
        and getattr(n.target, "id", None) == "per_head"
        and isinstance(n.value, ast.Constant)
        and n.value.value is None
        for n in prior
    )


def test_gold_span_dicts_are_counted():
    """Gold ``{text, start, end}`` must score. Dropping those dicts made Thai NER
    report entity strict micro-F1 0.0000 with support 0 and thousands of FPs."""
    span = {"text": "ทักษิณ ชินวัตร", "start": 0, "end": 14}
    gold = {"entities": {"Person": [span]}}
    hit = {"entities": {"Person": [{"text": "ทักษิณ ชินวัตร", "start": 0, "end": 14, "confidence": 0.9}]}}
    miss = {"entities": {"Person": [{"text": "อื่น", "start": 1, "end": 2}]}}
    matched = score_predictions([gold], [hit], report=False)
    missed = score_predictions([gold], [miss], report=False)
    assert matched["eval_entity_strict_support"] == 1
    assert matched["eval_entity_strict_micro_f1"] == 1.0
    assert matched["eval_entity_error_FP"] == 0
    assert missed["eval_entity_strict_support"] == 1
    assert missed["eval_entity_error_FN"] == 1
    assert missed["eval_entity_strict_micro_f1"] == 0.0


def test_span_and_confidence_output_scores_like_plain_output():
    """infer.py --include-spans --include-confidence wraps argument entities as {"text", ...} and
    classification answers as {"label", "confidence"}: Arg-I/Arg-C read 0.000 and every answer
    scored as a structure false positive (2026-10-08)."""
    gold = dict(GOLD, classifications=[{"task": "genre", "labels": ["news", "blog"], "true_label": ["news"]}])
    plain = dict(PRED, genre="news")
    spans = {"entities": PRED["entities"], "genre": {"label": "news", "confidence": 0.9},
             "event_extraction": {"Contact.Meet": [{"triggers": [{"text": "met", "start": 12, "end": 15}],
                                                    "arguments": [{"role": "Participant", "entity": {
                                                        "text": "Olaf Scholz", "start": 0, "end": 11, "confidence": 0.8}}]}]}}
    a, b = score_predictions([gold], [plain], report=False), score_predictions([gold], [spans], report=False)
    assert a["eval_argc_external_micro_f1"] == 1.0 and a == b


def _m(text, start):
    return {"text": text, "start": start, "end": start + len(text)}


def test_office_gold_is_adapted_before_scoring():
    text = "Dallas hired Smith. Dallas lost."
    gold = {
        "events": [{
            "event_type": "Personnel.End-Position",
            "triggers": ["lost"],
            "arguments": [{"role": "Entity", "entity": "Dallas"}],
        }],
        "event_facts": [{
            "event_type": "Personnel.End-Position",
            "triggers": [{"start": 27, "end": 31, "text": "lost"}],
            "arguments": [{"role": "Entity", "start": 20, "end": 26, "text": "Dallas"}],
        }],
        "clusters": [{"cluster_id": "e1", "mentions": [[0, 6], [20, 26]]}],
    }
    records, dropped = S.prepare([{"input": text, "output": {}, "gold": gold}], "gold")
    entity = records[0]["output"]["events"][0]["arguments"][0]["entity"]
    assert entity == {"text": "Dallas", "start": 20, "end": 26}
    assert "event_facts" not in records[0]["output"]
    assert dropped["adapted"] == 1


def test_gold_coref_adds_the_opportunity_count_without_changing_the_argument():
    text = "Dallas lost. It fell."
    gold = {"events": [{
        "event_type": "Personnel.End-Position",
        "triggers": ["lost"],
        "arguments": [{"role": "Entity", "entity": "Dallas"}],
    }]}
    clusters = [[{"text": "Dallas", "start": 0, "end": 6}, {"text": "It", "start": 13, "end": 15}]]
    records, dropped = S.prepare(
        [{"input": text, "output": {}, "gold": gold, "gold_coref": clusters}], "gold")
    assert records[0]["output"]["events"][0]["arguments"] == gold["events"][0]["arguments"]
    assert records[0]["output"]["_argument_coref_opportunities"] == [
        ["Personnel.End-Position", "Entity", "It"]]
    assert dropped["adapted"] == 0


def test_coref_scores_exact_span_pairs_and_pronouns():
    text = "Ann met Bob. She left. Bob stayed."
    gold = [[_m("Ann", 0), _m("She", 13)], [_m("Bob", 8), _m("Bob", 23)]]
    # one right pair (Ann-She), one wrong pair (She-Bob), Bob-Bob missed
    pred = [[_m("Ann", 0), _m("She", 13), _m("Bob", 23)]]
    row = {"input": text, "gold_coref": gold, "output": {"entities": {"person": [_m("Ann", 0), _m("Bob", 8)]},
                                                         "coref_clusters": pred}}
    c = S.coref_scores([row, {"input": "x", "output": {}}])
    assert c["docs"] == 1
    assert c["all"] == {"precision": round(1 / 3, 4), "recall": 0.5, "f1": 0.4}
    assert c["pronoun"]["precision"] == 0.5 and c["pronoun"]["recall"] == 1.0
    # gold multi mentions Ann, She, Bob@8 are candidates (entities + pronoun); Bob@23 is not predicted
    assert c["candidate_recall"] == 0.75


def test_coref_scores_counts_event_argument_spans_as_candidates():
    text = "Rebels bombed the bridge. They fled."
    gold = [[_m("Rebels", 0), _m("They", 26)]]
    row = {
        "input": text,
        "gold_coref": gold,
        "output": {
            "entities": {},
            "event_extraction": {"Attack": [{
                "triggers": [_m("bombed", 7)],
                "arguments": [{"role": "Attacker", "entity": _m("Rebels", 0)}],
            }]},
            "coref_clusters": [],
        },
    }
    assert S.coref_scores([row])["candidate_recall"] == 1.0
