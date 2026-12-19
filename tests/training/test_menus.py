"""Menu modes (MENU_SPEC.md): what is offered per document, and what an application menu refuses."""
import json
import sys
from pathlib import Path

import pytest

from gliner2.training import eval_metrics as E

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "train"))
sys.path.insert(0, str(ROOT / "tools"))
import train as T  # noqa: E402
import score_predictions as S  # noqa: E402
import infer  # noqa: E402

GOLD = {"entities": {"Person": ["Ann"]},
        "events": [{"event_type": "Conflict.Attack", "triggers": ["shelled"],
                    "arguments": [{"role": "Attacker", "entity": "rebels"}, {"role": "Weapon", "entity": "mortar"}]}],
        "relations": [{"works_for": {"head": "Ann", "tail": "UN"}}]}
APP = {"name": "news", "exhaustive_for": ["news_corpus"],
       "schema": {"entities": ["Person", "Location"], "events": {"Conflict.Attack": ["Attacker"], "Sport.Compete": ["Winner"]}}}
POOL = {"entities": ["Person", "Location", "Date"], "events": {"Conflict.Attack": ["Attacker"], "Life.Die": []}}


def test_parse_menu():
    assert E.parse_menu("gold") == ("gold", None) and E.parse_menu("widened:20") == ("widened", "20")
    assert E.parse_menu("app:news55") == ("app", "news55") and E.parse_menu("corpus_full") == ("corpus_full", None)
    assert E.parse_menu("model_schema") == ("model_schema", None)
    for bad in ("widened", "app:", "full", "union", "model_schema:x", "gold:x", "corpus_full:x"):
        with pytest.raises(ValueError):
            E.parse_menu(bad)


def test_widen_offers_dimensions_the_document_lacks():
    """An event-free document of an event corpus is still asked about events."""
    out = E.widen_from_pool({"entities": {"Person": ""}}, POOL, max_absent=10)
    assert set(out["entities"]) == {"Person", "Location", "Date"}
    assert set(out["events"]) == {"Conflict.Attack", "Life.Die"}


def test_widen_caps_absents_and_keeps_gold():
    out = E.widen_from_pool({"entities": {"Person": ""}}, POOL, max_absent=1, index=3)
    assert "Person" in out["entities"] and len(out["entities"]) == 2
    assert out == E.widen_from_pool({"entities": {"Person": ""}}, POOL, max_absent=1, index=3)


def test_project_gold_keeps_only_what_the_menu_asks():
    g = E.project_gold(GOLD, APP["schema"])
    assert g["entities"] == {"Person": ["Ann"]} and "relations" not in g
    assert g["events"][0]["arguments"] == [{"role": "Attacker", "entity": "rebels"}]


def test_build_menus_gold_mode_is_the_gold_menu():
    recs, menus, rep = E.build_menus([{"output": GOLD}], ["c"], "gold")
    assert menus == [E._schema_from_gold(GOLD)] and rep["scored"] == 1


def test_app_menu_refuses_corpora_it_is_not_exhaustive_for():
    recs, menus, rep = E.build_menus([{"output": GOLD}, {"output": GOLD}], ["news_corpus", "casie"], "app:news", app=APP)
    assert rep["scored"] == 1 and rep["refused"] == {"casie": 1}
    assert menus[0] == APP["schema"] and "relations" not in recs[0]["output"]


def test_compute_metrics_offers_the_given_menus():
    seen = []

    class M:
        def batch_extract(self, texts, schemas, **kw):
            seen.extend(schemas)
            return [{} for _ in texts]
    E.compute_metrics(M(), [("Ann shelled.", GOLD)], menus=[APP["schema"]], report=False)
    assert seen == [APP["schema"]]


def test_score_predictions_app_mode_keeps_event_free_docs_and_checks_the_app_menu():
    rows = [{"input": "a", "output": {"entities": {"Location": ["X"]}}, "gold": {}}]
    records, dropped = S.prepare(rows, "gold", APP)
    assert len(records) == 1 and dropped["no_gold"] == 0
    assert S.off_menu(records, APP) == 0
    assert S.off_menu([{"output": {}, "pred": {"entities": {"Weapon": ["gun"]}}}], APP) == 1


def test_corpus_pools_keep_roleless_types_and_skip_partial_dimensions(tmp_path):
    rec = {"input": "x", "output": {"entities": {"Person": ["A"]}, "events": [{"event_type": "Life.Die", "triggers": ["died"]}]}}
    (tmp_path / "c.train.jsonl").write_text(json.dumps(rec) + "\n")
    cfg = {"data": {"corpora": [str(tmp_path / "c")]}}
    assert T.corpus_pools(cfg, str(tmp_path / "x.yaml")) == {"c": {"entities": ["Person"], "events": {"Life.Die": []}}}
    cfg["data"]["partial_annotation"] = {"c": ["entities"]}
    assert T.corpus_pools(cfg, str(tmp_path / "x.yaml")) == {"c": {"events": {"Life.Die": []}}}


def test_check_menus_refuses_an_unknown_mode():
    with pytest.raises(ValueError):
        T.check_menus({"eval": {"menu": "union"}}, "x.yaml")


def test_check_menus_accepts_calibration_model_schema_and_refuses_eval_menu_model_schema():
    T.check_menus({"eval": {"calibration_menu": "model_schema"}}, "x.yaml")
    with pytest.raises(SystemExit, match="eval.model_schema: true"):
        T.check_menus({"eval": {"menu": "model_schema"}}, "x.yaml")


def test_selection_checks_the_checkpoint_menu_before_training():
    from gliner2.configuration import ExtractorConfig

    cfg = {"eval": {"calibration_menu": "model_schema", "threshold_sweep": True},
           "training": {"metric_for_best": "eval_event_trigger_strict_micro_f1"}}
    with pytest.raises(SystemExit, match="non-empty"):
        T._selection_schema(cfg, ExtractorConfig(default_schema={"open_vocab": ["events"]}))
    with pytest.raises(SystemExit, match="no event types"):
        T._selection_schema(cfg, ExtractorConfig(default_schema={"entities": ["Person"]}))
    cfg["eval"]["selection_menu"] = "gold"
    with pytest.raises(SystemExit, match="non-empty"):
        T._selection_schema(cfg, ExtractorConfig())
    with pytest.raises(ValueError, match="selection_menu"):
        T.check_menus({"eval": {"selection_menu": "typo"}}, "x.yaml")


@pytest.mark.parametrize("sweep", [False, True])
def test_selection_menu_controls_offered_types_and_false_positives(sweep):
    from gliner2.configuration import ExtractorConfig

    seen = []
    menu = {"events": {"Conflict.Attack": ["Attacker", "Weapon"], "Life.Die": []}}
    config = ExtractorConfig(default_schema=menu)
    dataset = [("Ann shelled.", GOLD), ("No event.", {})]
    metric = "eval_event_trigger_strict_micro_f1"

    class Model:
        def batch_extract(self, texts, schemas, **kw):
            seen.append(schemas)
            return [{"event_extraction": {
                name: [{"triggers": ["shelled" if name == "Conflict.Attack" else "died"]}]
                for name in schema["events"]
            }} for schema in schemas]

    def score(settings):
        schema = T._selection_schema({"eval": settings}, config)
        if sweep:
            hook = E.make_sweeping_compute_metrics(metric, (0.3, 0.5), selection_schema=schema)
        else:
            hook = E.make_compute_metrics(selection_schema=schema)
        return hook(Model(), dataset)[metric]

    assert score({"calibration_menu": "model_schema"}) == pytest.approx(0.4)
    assert seen == [[menu, menu]] * (2 if sweep else 1)
    assert score({"calibration_menu": "model_schema", "selection_menu": "gold"}) == 1.0
    assert seen[-1] == [E._schema_from_gold(GOLD)]
    assert score({}) == 1.0


def test_infer_reads_an_application_menu_file(tmp_path):
    f = tmp_path / "news.json"
    f.write_text(json.dumps(APP))
    args = infer._parse_args(["--model", "m", "--input", "x", "--schema-json", str(f)])
    assert infer._build_schema(args) == APP["schema"]
