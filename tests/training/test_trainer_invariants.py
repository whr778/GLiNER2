"""Trainer generalization: alias, strict config, disjoint optimizer groups."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from gliner2.training.trainer import (
    ExtractorTrainer,
    GLiNER2Trainer,
    TrainingConfig,
)
from tests.fixtures.tiny_span_checkpoint import build_tiny_span_model


def test_gliner2trainer_is_extractor_trainer_alias():
    assert GLiNER2Trainer is ExtractorTrainer


def test_strict_training_defaults():
    config = TrainingConfig()
    assert config.strict_training is True
    assert config.skip_step_errors is False
    assert config.allow_invalid_samples is False
    assert config.log_proposal_metrics is True
    assert config.debug_global_steps == []


def test_optimizer_groups_are_disjoint_and_complete(tmp_path):
    model = build_tiny_span_model()
    config = TrainingConfig(output_dir=str(tmp_path / "out"), num_workers=0, fp16=False)
    trainer = ExtractorTrainer(model=model, config=config)

    optimizer = trainer._create_optimizer()  # asserts disjoint/complete internally
    grouped = sum(len(g["params"]) for g in optimizer.param_groups)
    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    assert grouped == trainable

    # Encoder params land in the encoder LR group, task params in the task group.
    enc_group, task_group = optimizer.param_groups
    assert enc_group["lr"] == config.encoder_lr
    assert task_group["lr"] == config.task_lr


def _trainer_selecting_on(tmp_path, metric_for_best):
    config = TrainingConfig(
        output_dir=str(tmp_path / "out"),
        num_workers=0,
        fp16=False,
        metric_for_best=metric_for_best,
        greater_is_better=True,
    )
    return ExtractorTrainer(model=build_tiny_span_model(), config=config)


def test_absent_metric_for_best_raises_instead_of_falling_back(tmp_path):
    """A missing metric must not silently become eval_loss.

    The MAVEN A/B selected its worst checkpoint this way: compute_metrics
    returned {}, selection fell back to eval_loss, and greater_is_better=True
    then maximized the loss.
    """
    trainer = _trainer_selecting_on(tmp_path, "eval_event_strict_micro_f1")
    metrics = {"eval_loss": 0.88, "step": 91, "epoch": 1}

    with pytest.raises(ValueError, match="eval_event_strict_micro_f1"):
        trainer._selection_metric(metrics)
    with pytest.raises(ValueError, match="eval_event_strict_micro_f1"):
        trainer._check_early_stopping(metrics)


def test_present_metric_for_best_is_used(tmp_path):
    trainer = _trainer_selecting_on(tmp_path, "eval_event_strict_micro_f1")
    metrics = {"eval_loss": 0.88, "eval_event_strict_micro_f1": 0.7327}

    assert trainer._selection_metric(metrics) == 0.7327


def test_default_eval_loss_selection_still_works(tmp_path):
    trainer = _trainer_selecting_on(tmp_path, "eval_loss")

    assert trainer._selection_metric({"eval_loss": 0.42}) == 0.42

def test_failed_batch_records_cpu_side_samples(tmp_path):
    model = build_tiny_span_model()
    output_dir = tmp_path / "out"
    trainer = ExtractorTrainer(
        model=model,
        config=TrainingConfig(output_dir=str(output_dir), num_workers=0, fp16=False),
    )
    trainer.epoch = 2
    trainer.global_step = 476
    batch = SimpleNamespace(
        original_texts=["Alice works at Acme."],
        original_schemas=[{"entities": {"person": ["Alice"]}}],
    )

    trainer._record_failed_batch(
        batch,
        data_loader_step=953,
        error=RuntimeError("device-side assert triggered"),
    )

    record = json.loads((output_dir / "failed_batches.jsonl").read_text())
    assert record["epoch"] == 2
    assert record["global_step"] == 476
    assert record["data_loader_step"] == 953
    assert record["error_type"] == "RuntimeError"
    assert record["samples"][0]["text"] == "Alice works at Acme."
    assert len(record["samples"][0]["sha256"]) == 64


def test_debug_batch_records_complete_preprocessed_state(tmp_path):
    model = build_tiny_span_model()
    output_dir = tmp_path / "out"
    trainer = ExtractorTrainer(
        model=model,
        config=TrainingConfig(output_dir=str(output_dir), num_workers=0, fp16=False),
    )
    trainer.global_step = 477
    batch = SimpleNamespace(
        input_ids=torch.tensor([[1, 2, 3]], dtype=torch.long),
        original_texts=["Alice works at Acme."],
        original_schemas=[{"entities": {"person": ["Alice"]}}],
    )

    trainer._record_debug_batch(
        batch,
        data_loader_step=954,
        micro_batch_in_window=0,
        is_last_micro=False,
    )

    record = json.loads((output_dir / "debug_batches.jsonl").read_text())
    assert record["global_step_before_batch"] == 477
    assert record["data_loader_step"] == 954
    assert record["batch"]["input_ids"] == {
        "__type__": "tensor",
        "dtype": "torch.int64",
        "shape": [1, 3],
        "values": [[1, 2, 3]],
    }
    assert record["batch"]["original_texts"] == ["Alice works at Acme."]


def test_boundary_head_encoders_receive_task_lr(tmp_path):
    from tests.fixtures.tiny_boundary_checkpoint import build_tiny_boundary_model

    model = build_tiny_boundary_model()
    config = TrainingConfig(
        output_dir=str(tmp_path / "out"),
        encoder_lr=1e-5,
        task_lr=5e-4,
        num_workers=0,
        fp16=False,
        bf16=False,
    )
    trainer = ExtractorTrainer(model=model, config=config)
    optimizer = trainer._create_optimizer()

    id_to_name = {id(p): name for name, p in model.named_parameters()}
    enc_names = [id_to_name[id(p)] for p in optimizer.param_groups[0]["params"]]
    task_names = [id_to_name[id(p)] for p in optimizer.param_groups[1]["params"]]

    assert enc_names and all(n.startswith("encoder.") for n in enc_names)
    head_encoders = [
        n for n in task_names
        if n.startswith("boundary_head.boundary_encoder.") or n.startswith("boundary_head.candidate_encoder.")
    ]
    assert head_encoders, "expected boundary_encoder and candidate_encoder parameters in task_lr group"


@pytest.mark.parametrize("strategy", ["file_system", "file_descriptor"])
def test_dataloader_fails_fast_when_cpu_shared_memory_ipc_is_blocked(
    tmp_path, monkeypatch, strategy
):
    import gliner2.training.trainer as trainer_mod
    from gliner2.training.data import InputExample

    class _BlockedStorage:
        def _share_filename_cpu_(self):
            raise RuntimeError("torch_shm_manager: Operation not permitted")

        def _share_fd_cpu_(self):
            raise RuntimeError("shm_open: Operation not permitted")

    class _BlockedTensor:
        def untyped_storage(self):
            return _BlockedStorage()

    model = build_tiny_span_model()
    examples = [
        InputExample(text=f"Sample {i} Alice works at Acme.", entities={"person": ["Alice"]})
        for i in range(6)
    ]

    trainer_w2 = ExtractorTrainer(
        model=model,
        config=TrainingConfig(
            output_dir=str(tmp_path / "w2"),
            num_workers=2,
            fp16=False,
            bf16=False,
        ),
    )
    dataset = trainer_w2._prepare_data(examples, True)

    monkeypatch.setattr(torch.multiprocessing, "get_sharing_strategy", lambda: strategy)
    monkeypatch.setattr(trainer_mod.torch, "empty", lambda *a, **kw: _BlockedTensor())

    with pytest.raises(RuntimeError, match="num_workers=2.*shared-memory IPC failed"):
        trainer_w2._create_dataloader(dataset, batch_size=2, shuffle=False, is_training=True)

    trainer_w0 = ExtractorTrainer(
        model=model,
        config=TrainingConfig(
            output_dir=str(tmp_path / "w0"),
            num_workers=0,
            fp16=False,
            bf16=False,
        ),
    )
    loader = trainer_w0._create_dataloader(dataset, batch_size=2, shuffle=False, is_training=True)
    assert loader.num_workers == 0

