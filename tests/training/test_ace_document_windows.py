"""ACE reconstruction must survive the loader, windowing and selection paths."""

from pathlib import Path

import pytest
import yaml

from gliner2.training import GLiNER2Trainer, TrainingConfig
from gliner2.training.ace_document import require_ace_document
from gliner2.training.chunking import chunk_records, chunk_text_by_subwords
from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer
from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model
from tests.test_ace2005_mention_filter import _write_ldc_full_pair, parse_apf
from tests.test_adapt_ace2005_office import T, _office
from tools.data._split import dumps_record
from tools.data.build_negative_pools import scan
from tools.infer import _read_records


@pytest.fixture
def document(tmp_path):
    return parse_apf(_write_ldc_full_pair(tmp_path), offsets=True, merge_event_mentions=True)


def test_document_contract_applies_before_office_adaptation(tmp_path, document):
    path = tmp_path / "ace2005_doc_eng.train.jsonl"
    cfg_dir = Path(__file__).resolve().parents[2] / "tools/train/config/ace2005"
    configs = sorted(cfg_dir.glob("*-doc-coref-*.yaml"))
    assert len(configs) == 6
    try:
        for config in configs:
            cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
            T.bind_data_flags(cfg)
            assert T._build_training_config(cfg).eval_full_documents
            assert cfg["training"]["split_hygiene"] == "raise"
            fns = T._category_fns(T.load_labels_cfg(cfg, config))
            path.write_text(dumps_record(document) + "\n", encoding="utf-8")
            loaded, = T.read_transformed([str(path)], fns, set())
            assert len(loaded["output"]["events"][1]["triggers"]) == 2
            assert scan(path, fns, 0, T.transform_record, ace_document=True)["records_scanned"] == 1
            assert _read_records(str(path), ace_document=True) == [document]
            path.write_text(dumps_record(_office()) + "\n", encoding="utf-8")
            with pytest.raises(ValueError, match="merged ACE document"):
                T._read_records([str(path)])
            with pytest.raises(ValueError, match="merged ACE document"):
                scan(path, {}, 0, ace_document=True)
            with pytest.raises(ValueError, match="merged ACE document"):
                _read_records(str(path), ace_document=True)
    finally:
        T.bind_data_flags({})


def test_invalid_owners_and_unanchored_targets_are_rejected(document):
    first, second = document["output"]["events"]
    second["event_id"] = first["event_id"]
    with pytest.raises(ValueError, match="event ID"):
        require_ace_document(document, "fixture")
    second["event_id"] = "EV2"
    second["triggers"][0] = "attacked"
    with pytest.raises(ValueError, match="span"):
        require_ace_document(document, "fixture")


def test_windows_use_only_visible_mention_offsets(document):
    chunks = chunk_records([document], build_tiny_tokenizer(), 10, 7, show_progress=False)
    assert any(c["_relation_mentions"] for c in chunks)
    second_dallas = next(c for c in chunks if "Dallas." in c["input"])
    assert "Dallas" not in second_dallas["output"].get("entities", {}).get("GPE", [])
    for chunk in chunks:
        mentions = list(chunk["_entity_mentions"])
        for pair in chunk["_relation_mentions"]:
            mentions.extend((pair["head"], pair["tail"]))
        for span in mentions:
            assert chunk["input"][span["start"]:span["end"]] == span["text"]


def test_sanitizing_does_not_discard_document_ownership(document):
    from gliner2.training.data import DataLoader_Factory

    records = DataLoader_Factory.load([document], shuffle=False, validate=True)
    chunks = chunk_records(records, build_tiny_tokenizer(), 6, 6, show_progress=False)
    triggers = [(e["event_id"], t["text"]) for chunk in chunks
                for e in chunk["output"].get("events", []) for t in e["triggers"]]
    assert triggers == [("EV1", "met"), ("EV2", "attacked"), ("EV2", "strike")]


def test_loss_uses_visible_triggers_but_selection_sees_one_document(tmp_path, document):
    seen = []

    def selection(model, dataset):
        seen.extend(dataset)
        return {"eval_documents": len(dataset)}

    config = TrainingConfig(
        output_dir=str(tmp_path), sliding_window=True, window_stride=6, max_len=6,
        eval_full_documents=True, num_workers=0, fp16=False, bf16=False,
        save_best=False, eval_strategy="epoch", eval_batch_size=8,
    )
    trainer = GLiNER2Trainer(_build_tiny_records_model(), config, compute_metrics=selection)
    windows = trainer._prepare_data([document], is_train=False)
    attacks = [e for _, gold in windows for e in gold.get("events", []) if e["event_id"] == "EV2"]
    assert sorted([t["text"] for t in e["triggers"]] for e in attacks) == [["attacked"], ["strike"]]
    assert trainer._evaluate(windows)["eval_documents"] == 1
    (text, gold), = seen
    assert text == document["input"]
    assert gold["events"] == document["output"]["events"]


def test_unspaced_document_is_not_repeated_whole():
    from tokenizers.pre_tokenizers import BertPreTokenizer
    from tokenizers.normalizers import BertNormalizer

    tokenizer = build_tiny_tokenizer()
    tokenizer.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=True)
    tokenizer.backend_tokenizer.pre_tokenizer = BertPreTokenizer()
    text = "中国电信代表随后访问上海" * 6
    chunks = chunk_text_by_subwords(text, tokenizer, 10, 7)
    assert len(chunks) > 1
    assert all(0 < end - start <= 10 for start, end, _ in chunks)
    assert chunks[-1][1] == len(text)
