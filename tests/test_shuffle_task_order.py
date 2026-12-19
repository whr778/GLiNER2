"""shuffle_task_order permutes schema task groups during training only.

Build order is the order SchemaTransformer._infer_from_json appends groups:
json_structures, entities, relations, events, classifications.
The default is on. Eval and inference set is_training False and do not shuffle.
"""

from __future__ import annotations

import copy
import random
from pathlib import Path

import yaml

from gliner2.processor import SamplingConfig, SchemaTransformer
from gliner2.training.config import TrainingConfig
from gliner2.training.eval_metrics import _schema_from_gold
from gliner2.training.trainer import ExtractorTrainer
from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model

BUILD = [
    "json_structures",
    "entities",
    "relations",
    "events",
    "classifications",
]

# Seed 0, quiet sampler, traced on the real processor before the flag existed.
SEED0_ON = [
    "relations",
    "json_structures",
    "events",
    "entities",
    "classifications",
]

SCHEMA = {
    "entities": {
        "Person": ["Alice", "Bob"],
        "Organization": ["Apple", "Sony"],
        "Money": ["$400 million"],
    },
    "json_structures": [{"order": {"buyer": "Alice", "item": "laptops"}}],
    "record_metadata": {"order": {"mode": "natural", "anchor": "buyer"}},
    "classifications": [{
        "task": "topic",
        "labels": ["business", "sports"],
        "true_label": ["business"],
    }],
    "relations": [{"works_for": {"head": "Alice", "tail": "Apple"}}],
    "events": [{
        "event_type": "business.acquire",
        "triggers": ["acquired"],
        "arguments": [
            {"role": "Acquirer", "entity": "Apple"},
            {"role": "Price", "entity": "$400 million"},
        ],
    }],
}

_QUIET = dict(
    remove_json_structure_prob=0.0,
    remove_json_field_prob=0.0,
    remove_entities_prob=0.0,
    remove_entity_prob=0.0,
    synthetic_entity_label_prob=0.0,
    remove_relations_prob=0.0,
    swap_head_tail_prob=0.0,
    remove_events_prob=0.0,
    shuffle_json_fields=False,
    shuffle_entities=False,
    shuffle_event_roles=False,
    shuffle_classification_labels=False,
    remove_classification_prob=0.0,
    remove_classification_label_prob=0.0,
    synthetic_label_prob=0.0,
)

_WIKI_CONFIGS = [
    "tools/train/config/events/wikievents-eb23a.yaml",
    "tools/train/config/events/wikievents-multi.yaml",
    "tools/train/config/ab/wikievents-eb23a-eventcls.yaml",
    "tools/train/config/ab/wikievents-eb23a-rolecls.yaml",
    "tools/train/config/ab/wikievents-eb23a-eventrole.yaml",
    "tools/train/config/ab/wikievents-eb23a-eventcls-sum.yaml",
    "tools/train/config/ab/wikievents-eb23a-eventcls-perquery.yaml",
    "tools/train/config/ab/wikievents-eb23a-rolecls-sum.yaml",
    "tools/train/config/ab/wikievents-eb23a-rolecls-perquery.yaml",
    "tools/train/config/ab/wikievents-eb23a-eventrole-sum.yaml",
    "tools/train/config/ab/wikievents-eb23a-eventrole-perquery.yaml",
]

ROOT = Path(__file__).resolve().parents[1]


def _types(proc, seed):
    random.seed(seed)
    return proc._infer_from_json(copy.deepcopy(SCHEMA))["task_types"]


def test_defaults_keep_the_shuffle_on():
    assert SamplingConfig().shuffle_task_order is True
    assert TrainingConfig().shuffle_task_order is True


def test_both_arms_on_the_real_processor(tiny_tokenizer):
    """Flag off keeps build order. Flag on (the default) still permutes."""
    off = SchemaTransformer(
        tokenizer=tiny_tokenizer,
        sampling_config=SamplingConfig(shuffle_task_order=False, **_QUIET),
    )
    on = SchemaTransformer(
        tokenizer=tiny_tokenizer,
        sampling_config=SamplingConfig(**_QUIET),
    )
    assert on.sampling_config.shuffle_task_order is True
    off.is_training = True
    on.is_training = True

    for seed in (0, 1, 7):
        assert _types(off, seed) == BUILD

    got = _types(on, 0)
    assert got == SEED0_ON
    assert sorted(got) == sorted(BUILD)
    assert got != BUILD

    on.is_training = False
    assert _types(on, 0) == BUILD


def test_fixed_task_order_still_mixes_absent_events_with_gold(tiny_tokenizer):
    proc = SchemaTransformer(
        tokenizer=tiny_tokenizer,
        sampling_config=SamplingConfig(shuffle_task_order=False, **_QUIET),
    )
    proc.change_mode(True)
    schema = dict(SCHEMA, absent_events={"Meet": [], "Hire": ["Employee"]})
    positions = set()
    for seed in range(12):
        random.seed(seed)
        result = proc._infer_from_json(copy.deepcopy(schema))
        assert result["task_types"] == BUILD[:-1] + ["events", "events", "classifications"]
        events = result["schemas"][3:6]
        counts = [label[0] for label in result["structure_labels"][3:6]]
        names = [tokens[2] for tokens in events]
        assert dict(zip(names, counts)) == {"business.acquire": 1, "Meet": 0, "Hire": 0}
        positions.add(names.index("business.acquire"))
    assert positions == {0, 1, 2}

    proc.change_mode(False)
    result = proc._infer_from_json(copy.deepcopy(schema))
    assert [tokens[2] for tokens in result["schemas"][3:6]] == ["business.acquire", "Meet", "Hire"]


def test_trainer_copies_the_yaml_flag_onto_the_processor(tmp_path):
    model = build_tiny_span_model()
    model.processor.sampling_config.shuffle_task_order = True
    trainer = ExtractorTrainer(
        model=model,
        config=TrainingConfig(
            output_dir=str(tmp_path / "off"),
            num_workers=0,
            fp16=False,
            shuffle_task_order=False,
        ),
    )
    assert trainer.processor.sampling_config.shuffle_task_order is False

    model = build_tiny_span_model()
    model.processor.sampling_config.shuffle_task_order = False
    trainer = ExtractorTrainer(
        model=model,
        config=TrainingConfig(
            output_dir=str(tmp_path / "missing"),
            num_workers=0,
            fp16=False,
        ),
    )
    assert trainer.config.shuffle_task_order is True
    assert trainer.processor.sampling_config.shuffle_task_order is True


def test_wikievents_configs_set_the_flag_true():
    for rel in _WIKI_CONFIGS:
        doc = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
        training = doc["training"]
        assert training["shuffle_task_order"] is True
        assert TrainingConfig(**training).shuffle_task_order is True


def test_noshuffle_config_turns_the_flag_off():
    rel = "tools/train/config/ab/wikievents-eb23a-noshuffle.yaml"
    doc = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
    training = doc["training"]
    assert training["shuffle_task_order"] is False
    assert TrainingConfig(**training).shuffle_task_order is False
    assert doc["model"]["boundary_head"]["loss_reduction"] == "global"


class _StopAfterCollate(Exception):
    pass


def _capture_infer(processor):
    """Record is_training and the schema _infer_from_json actually returns."""
    seen = {}
    orig = processor._infer_from_json

    def wrapped(schema):
        out = orig(schema)
        seen["is_training"] = processor.is_training
        seen["task_types"] = list(out["task_types"])
        seen["schemas"] = [list(tokens) for tokens in out["schemas"]]
        return out

    processor._infer_from_json = wrapped
    return seen, orig


def _blind_extract_order(model, text, schema):
    """Run the real batch_extract collation, which is the blind-test path.

    evaluate_checkpoint scores through compute_metrics -> batch_extract.
    The processor is left in training mode first, the way a live model is
    after train() restores change_mode(True).
    """
    seen, orig_infer = _capture_infer(model.processor)

    def stop(batch, *args, **kwargs):
        seen["batch_task_types"] = [list(row) for row in batch.task_types]
        raise _StopAfterCollate()

    model._extract_from_batch = stop
    model.processor.change_mode(is_training=True)
    try:
        model.batch_extract([text], [schema], batch_size=1, format_results=False)
    except _StopAfterCollate:
        return seen
    finally:
        model.processor._infer_from_json = orig_infer
    raise AssertionError("batch_extract returned before collation")


def test_val_and_blind_test_share_build_order(tmp_path):
    """Val eval and the blind test emit the same build order.

    shuffle_task_order and the within-group shuffles stay at their defaults
    (all true). A missing or true flag must not shuffle either eval path.
    """
    text = "Alice at Apple acquired Sony laptops for $400 million."
    model = build_tiny_span_model()
    trainer = ExtractorTrainer(
        model=model,
        config=TrainingConfig(
            output_dir=str(tmp_path / "order"),
            num_workers=0,
            fp16=False,
        ),
    )
    assert trainer.config.shuffle_task_order is True
    assert trainer.processor is model.processor
    assert trainer.processor.sampling_config.shuffle_task_order is True
    assert trainer.processor.sampling_config.shuffle_entities is True
    assert trainer.processor.sampling_config.shuffle_json_fields is True
    assert trainer.processor.sampling_config.shuffle_event_roles is True
    assert trainer.processor.sampling_config.shuffle_classification_labels is True

    fresh = build_tiny_span_model()
    assert fresh.processor.sampling_config.shuffle_task_order is True

    val_seen = []
    live_seen = []
    fresh_seen = []
    for seed in (0, 1, 7):
        random.seed(seed)
        # Mid-training: the last train collate left the processor in train mode.
        trainer.model.train()
        trainer.processor.change_mode(is_training=True)
        # _evaluate's switch, then the eval dataloader (is_training=False).
        trainer.model.eval()
        trainer.processor.change_mode(is_training=False)
        dataset = trainer._prepare_data(
            [{"input": text, "output": copy.deepcopy(SCHEMA)}],
            is_train=False,
        )
        loader = trainer._create_dataloader(
            dataset, batch_size=1, shuffle=False, is_training=False,
        )
        assert loader.collate_fn.is_training is False
        seen, orig = _capture_infer(trainer.processor)
        try:
            batch = next(iter(loader))
        finally:
            trainer.processor._infer_from_json = orig
        seen["batch_task_types"] = [list(row) for row in batch.task_types]
        val_seen.append(seen)

        # Val F1 uses compute_metrics -> batch_extract on this same model.
        # train() puts the processor back into training mode before that.
        trainer.model.train()
        trainer.processor.change_mode(is_training=True)
        live_seen.append(_blind_extract_order(
            model, text, _schema_from_gold(copy.deepcopy(SCHEMA)),
        ))
        # The blind test loads a checkpoint and calls the same batch_extract.
        fresh_seen.append(_blind_extract_order(
            fresh, text, _schema_from_gold(copy.deepcopy(SCHEMA)),
        ))

    for seen in (*val_seen, *live_seen, *fresh_seen):
        assert seen["is_training"] is False
        assert seen["task_types"] == BUILD
        assert seen["batch_task_types"] == [BUILD]

    val_schemas = [seen["schemas"] for seen in val_seen]
    live_schemas = [seen["schemas"] for seen in live_seen]
    fresh_schemas = [seen["schemas"] for seen in fresh_seen]
    assert val_schemas[0] == val_schemas[1] == val_schemas[2]
    assert live_schemas[0] == live_schemas[1] == live_schemas[2]
    assert fresh_schemas[0] == fresh_schemas[1] == fresh_schemas[2]
    assert val_schemas[0] == live_schemas[0] == fresh_schemas[0]
    # Both eval paths left the training shuffle enabled.
    assert trainer.processor.sampling_config.shuffle_task_order is True
    assert fresh.processor.sampling_config.shuffle_task_order is True
