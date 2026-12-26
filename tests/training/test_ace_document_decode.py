"""ACE document TriggerLink and MentionLink through validation, save/reload and inference."""
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from gliner2.training import eval_metrics as metrics
from gliner2.training.trainer import ExtractorDataset, GLiNER2Trainer, apply_coref_clusters_mode
from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model
from tests.test_ace2005_mention_filter import _write_ldc_full_pair, parse_apf
from tools import infer
from tools.data._split import dumps_record
from tools.train import score_predictions as scorer

CONFIG = Path(__file__).resolve().parents[2] / "tools/train/config"


@pytest.fixture
def document(tmp_path):
    return parse_apf(_write_ldc_full_pair(tmp_path), offsets=True, merge_event_mentions=True)


def _arm(base, mode):
    path = CONFIG / f"ace2005/ace2005-{base}-doc-coref-{mode}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    parent = yaml.safe_load((CONFIG / f"base/{base}.yaml").read_text(encoding="utf-8"))
    model = _build_tiny_records_model()
    inherited = {k: v for k, v in parent["model"]["boundary_head"].items()
                 if k.startswith(("entity_coref", "record_coref", "record_argument_coref"))}
    scorer.T._apply_boundary_head_overrides(model, inherited)
    scorer.T._apply_boundary_head_overrides(model, cfg["model"]["boundary_head"])
    config = scorer.T._build_training_config(cfg)
    apply_coref_clusters_mode(model, config)
    model.config.ace_document = cfg["data"]["ace_document"]
    return cfg, config, model


@pytest.mark.parametrize("base", ["eb25a", "eb25b", "eb26a"])
@pytest.mark.parametrize("mode", ["enable", "ignore"])
def test_document_selection_and_shipped_decode(base, mode, document, tmp_path, capsys):
    cfg, config, model = _arm(base, mode)
    enabled = mode == "enable"
    scorer.T._check_ace_coref(model, mode)
    with pytest.raises(ValueError, match="MentionLink"):
        scorer.T._check_ace_coref(model, "ignore" if enabled else "enable")
    assert cfg["data"]["office_ace"] is False and model.config.ace_document
    assert config.eval_full_documents and cfg["training"]["split_hygiene"] == "raise"
    assert not cfg["eval"].get("coref_calibration")
    assert cfg["model"]["boundary_head"]["record_coref_link"] is True
    settings = model.boundary_settings
    assert settings.record_coref_link_weight == 0.3
    assert settings.record_merge_coreferent == "link"
    assert settings.record_coref_link_threshold == 0.5
    assert settings.entity_coref_threshold == (0.5 if enabled else None)
    assert settings.entity_coref_link_weight == (0.3 if enabled else 0.0)

    model.config.default_schema = metrics._schema_from_gold(document["output"])
    model.config.inference_defaults = dict(global_decode=True, threshold=0.0, chunk_size=128, chunk_overlap=0)
    hook = metrics.make_sweeping_compute_metrics(
        config.metric_for_best, thresholds=[0.0], chunk_size=128, chunk_overlap=0,
        global_decode=True, selection_schema=model.config.default_schema,
    )
    config = replace(config, output_dir=str(tmp_path), max_len=10, window_stride=7, num_workers=0,
                     negative_pools=None, bf16=False, fp16=False, save_best=False)
    trainer = GLiNER2Trainer(model, config, compute_metrics=hook)
    windows = trainer._prepare_data([document], is_train=False)
    assert len(windows) > 1
    with patch.object(model, "batch_extract_long", wraps=model.batch_extract_long) as extract:
        result = trainer._evaluate(windows)
        assert extract.call_args.args[0] == [document["input"]]
        assert extract.call_args.kwargs.get("include_coref", False) is enabled
        assert "_coref_clusters" not in extract.call_args.args[1][0]
    if enabled:
        assert result["eval_argument_mention_cluster_graded_documents"] == 1
        assert result["eval_argument_mention_cluster_skipped_documents"] == 0

    model.save_pretrained(str(tmp_path / "best"))
    src, dst = tmp_path / "val.jsonl", tmp_path / "pred.jsonl"
    src.write_text(dumps_record(document) + "\n", encoding="utf-8")
    args = ["--model", str(tmp_path / "best"), "--device", "cpu", "--input", str(src),
            "--model-schema", "--include-spans", "--output", str(dst)]
    infer.main(args)
    assert ("'include_coref': True" in capsys.readouterr().out) is enabled
    row = scorer.read_rows(dst)[0]
    assert ("coref_clusters" in row["output"]) is enabled
    assert any(len(event["triggers"]) > 1 for events in row["output"]["event_extraction"].values()
               for event in events)
    scored = tmp_path / "metrics.json"
    scorer.main(["--predictions", str(dst), "--out", str(scored)])
    saved = json.loads(scored.read_text(encoding="utf-8"))
    assert saved["coref"]["docs"] == int(enabled)
    assert saved["coref"]["skipped_docs"] == int(not enabled)
    assert saved["eval_argument_mention_cluster_skipped_documents"] == int(not enabled)
    assert saved["eval_event_cluster_strict_micro_f1"] == result["eval_event_cluster_strict_micro_f1"]
    if not enabled:
        assert "all" not in saved["coref"]
        with pytest.raises(SystemExit, match="entity_coref_threshold"):
            infer.main([*args, "--include-coref"])
        with pytest.raises(SystemExit, match="ignore checkpoint"):
            infer.main([*args, "--entity-coref", "0.5"])


def test_enable_refuses_missing_mention_link():
    _, _, model = _arm("eb25a", "enable")
    model.mention_link = None
    with pytest.raises(ValueError, match="MentionLink"):
        scorer.T._check_ace_coref(model, "enable")


def test_readout_independent_of_trigger_merge_and_native_per_head(document, monkeypatch):
    monkeypatch.delenv("COREF_READOUT", raising=False)
    _, _, model = _arm("eb25a", "enable")
    metrics.apply_boundary_overrides(model, {"record_merge_coreferent": "off"})
    dataset = ExtractorDataset([document], shuffle=False, validate=False, expand_argument_coref=False)
    thresholds = {"event": 0.2, "entity": 0.3}
    with patch.object(model, "batch_extract", wraps=model.batch_extract) as extract:
        result = metrics.compute_metrics_per_head(model, dataset, thresholds, 0.4, report=False)
        assert extract.call_count == 1
        assert extract.call_args.kwargs["per_head_thresholds"] == thresholds
        assert extract.call_args.kwargs["include_coref"]
    assert result["eval_argument_mention_cluster_graded_documents"] == 1
    model.config.ace_document = False
    args = infer._parse_args(["--model", "fixture", "--input", "text", "--include-coref"])
    assert infer._decode_settings(args, model)["include_coref"]


def test_missing_predictions_do_not_dilute_pair_scores(document):
    absent = infer.prediction_row(document, {})
    null = infer.prediction_row(document, {"coref_clusters": None})
    empty = infer.prediction_row(document, {"coref_clusters": []})
    hit = infer.prediction_row(document, {"coref_clusters": document["coref_clusters"]})
    assert scorer.coref_scores([absent, null]) == {"docs": 0, "skipped_docs": 2, "empty_docs": 0}
    assert scorer.coref_scores([empty])["all"]["f1"] == 0.0
    result = scorer.coref_scores([hit, absent, null, empty])
    assert result["docs"] == 2 and result["skipped_docs"] == 2 and result["empty_docs"] == 1
    assert result["all"] == {"precision": 1.0, "recall": 0.5, "f1": 0.6667}
