"""config.json default_schema task groups follow eval build order.

SchemaTransformer._infer_from_json appends json_structures, entities,
relations, events, classifications. Eval leaves is_training false, so the
group permutation does not run. The schema written to config.json uses
``structures`` for that first group and must keep this order even though
training shuffle stays on and the JSON dump sorts every other key.
"""

from __future__ import annotations

import copy
import json

from gliner2.configuration import ExtractorConfig
from gliner2.models.base import rewrite_config_as_utf8
from gliner2.processor import SamplingConfig, SchemaTransformer
from tools.train.train import resolve_default_schema

# config.json names. ``structures`` is the file's name for ``json_structures``.
_KEY_FOR_TASK = {
    "json_structures": "structures",
    "entities": "entities",
    "relations": "relations",
    "events": "events",
    "classifications": "classifications",
}

SCHEMA = {
    "entities": {
        "Person": ["Alice"],
        "Organization": ["Apple"],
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
        "event_type": "Acquire",
        "triggers": ["acquired"],
        "arguments": [{"role": "Acquirer", "entity": "Apple"}],
    }],
}


def _eval_task_keys(tokenizer):
    """Task-group keys in the order a non-training collate actually emits."""
    processor = SchemaTransformer(tokenizer=tokenizer, sampling_config=SamplingConfig())
    assert processor.is_training is False
    assert processor.sampling_config.shuffle_task_order is True
    types = processor._infer_from_json(copy.deepcopy(SCHEMA))["task_types"]
    return [_KEY_FOR_TASK[task] for task in types]


def test_saved_default_schema_matches_eval_build_order(tmp_path, tiny_tokenizer):
    expected = _eval_task_keys(tiny_tokenizer)
    record = {"input": "Alice at Apple acquired laptops.", "output": SCHEMA}
    built = resolve_default_schema("dataset", train_recs=[record], eval_recs=[record])
    assert [key for key in built if key != "open_vocab"] == expected

    # Alphabetical, with the marker between task groups: the dump used to
    # write this, and a shuffled training sample must not stick either.
    alphabetical = {}
    for key in ("classifications", "entities", "events", "open_vocab", "relations", "structures"):
        alphabetical[key] = ["places"] if key == "open_vocab" else built[key]

    out = tmp_path / "saved"
    out.mkdir()
    cfg = ExtractorConfig(
        model_name="bert-base-uncased",
        architecture="span",
        default_schema=alphabetical,
    )
    cfg.save_pretrained(out)
    rewrite_config_as_utf8(out)

    on_disk = json.loads((out / "config.json").read_text(encoding="utf-8"))
    loaded = ExtractorConfig.from_pretrained(out)
    assert list(on_disk["default_schema"]) == expected + ["open_vocab"]
    assert list(loaded.default_schema) == expected + ["open_vocab"]
