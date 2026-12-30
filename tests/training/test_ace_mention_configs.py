"""Mention-level ACE coref_clusters A/B configs for eb25a / eb25b / eb26a."""
from pathlib import Path

import pytest
import yaml

from gliner2.training.trainer import apply_coref_clusters_mode
from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model
from tools.train import score_predictions as scorer

CONFIG = Path(__file__).resolve().parents[2] / "tools/train/config"


def _load(base, mode):
    path = CONFIG / f"ace2005/ace2005-{base}-coref-{mode}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _arm(base, mode):
    cfg = _load(base, mode)
    parent = yaml.safe_load((CONFIG / f"base/{base}.yaml").read_text(encoding="utf-8"))
    model = _build_tiny_records_model()
    inherited = {k: v for k, v in parent["model"]["boundary_head"].items()
                 if k.startswith(("entity_coref", "record_coref", "record_argument_coref"))}
    scorer.T._apply_boundary_head_overrides(model, inherited)
    scorer.T._apply_boundary_head_overrides(model, cfg["model"]["boundary_head"])
    config = scorer.T._build_training_config(cfg)
    apply_coref_clusters_mode(model, config)
    scorer.T.bind_data_flags(cfg)
    return cfg, config, model


@pytest.fixture(autouse=True)
def _reset_ace_flags():
    yield
    scorer.T.bind_data_flags({})


@pytest.mark.parametrize("base", ["eb25a", "eb25b", "eb26a"])
def test_mention_pair_differs_only_in_coref_clusters(base):
    enable, ignore = _load(base, "enable"), _load(base, "ignore")
    assert enable["training"]["coref_clusters"] == "enable"
    assert ignore["training"]["coref_clusters"] == "ignore"
    for block in ("model", "eval", "data", "negative_sampling"):
        assert enable[block] == ignore[block]
    train_diffs = {
        k for k in set(enable["training"]) | set(ignore["training"])
        if enable["training"].get(k) != ignore["training"].get(k)
    }
    assert train_diffs == {"coref_clusters", "output_dir", "experiment_name"}
    assert enable.get("labels_file") == ignore.get("labels_file") == "labels/unified-full-v4.yaml"
    assert "labels" not in enable and "labels" not in ignore


@pytest.mark.parametrize("base", ["eb25a", "eb25b", "eb26a"])
@pytest.mark.parametrize("mode", ["enable", "ignore"])
def test_mention_selection_and_shipped_decode(base, mode):
    cfg, config, model = _arm(base, mode)
    enabled = mode == "enable"
    assert cfg["data"]["office_ace"] is True
    assert not cfg["data"].get("ace_document")
    assert cfg["training"]["split_hygiene"] == "raise"
    assert cfg["model"]["boundary_head"]["record_coref_link_weight"] == 0.0
    settings = model.boundary_settings
    assert settings.record_coref_link_weight == 0.0
    assert settings.record_merge_coreferent == "off"
    assert settings.entity_coref_link_weight == (0.3 if enabled else 0.0)
    assert settings.entity_coref_threshold == (0.5 if enabled else None)
    assert config.coref_clusters == mode
    with pytest.raises(ValueError, match="ACE document gold"):
        scorer.T._check_ace_coref(model, mode)
