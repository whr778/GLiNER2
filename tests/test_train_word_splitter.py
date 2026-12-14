"""A yaml word_splitter reaches the processor, and eval reload keeps it.

A checkpoint that never stored the field still tokenizes with whitespace.
"""

import importlib.util
import json
from pathlib import Path

import pytest

from gliner2 import AutoExtractor, ExtractorConfig
from gliner2.inference.engine import BoundaryExtractor
from gliner2.processing.word_splitter import SegmentingSplitter, WhitespaceTokenSplitter
from gliner2.training.eval_metrics import load_with_overrides
from tests.fixtures.tiny_boundary_checkpoint import (
    TINY_BOUNDARY_HEAD,
    save_tiny_boundary_checkpoint,
)
from tests.fixtures.tiny_encoder import build_tiny_encoder_config
from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer

_TRAIN = Path(__file__).resolve().parents[1] / "tools" / "train" / "train.py"
_THAI = "ทักษิณชินวัตร"


def _train():
    spec = importlib.util.spec_from_file_location("train_cli_word_splitter", _TRAIN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pretrained_build_applies_yaml_word_splitter(tmp_path):
    src = tmp_path / "base"
    save_tiny_boundary_checkpoint(src)
    model = _train()._build_model({
        "pretrained": str(src),
        "architecture": "boundary",
        "word_splitter": "segmented:th",
    })
    splitter = model.processor.word_splitter
    assert isinstance(splitter, SegmentingSplitter)
    assert splitter.languages == ("th",)
    assert model.config.word_splitter == "segmented:th"


def test_pretrained_build_without_the_key_stays_whitespace(tmp_path):
    src = tmp_path / "base"
    save_tiny_boundary_checkpoint(src)
    model = _train()._build_model({
        "pretrained": str(src),
        "architecture": "boundary",
    })
    assert isinstance(model.processor.word_splitter, WhitespaceTokenSplitter)
    assert "word_splitter" not in model.config.to_dict()


def test_eval_reload_keeps_the_stored_splitter(tmp_path):
    src = tmp_path / "base"
    save_tiny_boundary_checkpoint(src)
    model = _train()._build_model({
        "pretrained": str(src),
        "architecture": "boundary",
        "word_splitter": "segmented:th",
    })
    saved = tmp_path / "saved"
    model.save_pretrained(str(saved))
    assert json.loads((saved / "config.json").read_text())["word_splitter"] == "segmented:th"

    # evaluate_checkpoint reloads through this helper, with no word_splitter kwarg.
    reloaded = load_with_overrides(saved)
    splitter = reloaded.processor.word_splitter
    assert isinstance(splitter, SegmentingSplitter)
    assert splitter.languages == ("th",)
    assert reloaded.config.word_splitter == "segmented:th"

    forced = AutoExtractor.from_pretrained(str(saved), word_splitter="whitespace")
    assert isinstance(forced.processor.word_splitter, WhitespaceTokenSplitter)


def test_checkpoint_without_the_field_reloads_whitespace(tmp_path):
    save_tiny_boundary_checkpoint(tmp_path)
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert "word_splitter" not in cfg
    model = load_with_overrides(tmp_path)
    assert isinstance(model.processor.word_splitter, WhitespaceTokenSplitter)
    assert "word_splitter" not in model.config.to_dict()


def test_constructor_reads_a_splitter_stored_on_the_config():
    tok = build_tiny_tokenizer()
    cfg = ExtractorConfig(
        model_name="tiny-bert-fixture",
        architecture="boundary",
        boundary_head=dict(TINY_BOUNDARY_HEAD),
        word_splitter="segmented:th",
    )
    model = BoundaryExtractor(
        cfg, encoder_config=build_tiny_encoder_config(vocab_size=len(tok)), tokenizer=tok,
    )
    assert isinstance(model.processor.word_splitter, SegmentingSplitter)
    assert model.processor.word_splitter.languages == ("th",)


def test_segmented_th_splits_a_whitespace_token(tmp_path):
    pytest.importorskip("pythainlp")
    src = tmp_path / "base"
    save_tiny_boundary_checkpoint(src)
    plain = AutoExtractor.from_pretrained(str(src))
    model = _train()._build_model({
        "pretrained": str(src),
        "architecture": "boundary",
        "word_splitter": "segmented:th",
    })
    saved = tmp_path / "saved"
    model.save_pretrained(str(saved))
    reloaded = load_with_overrides(saved)

    def tokens(splitter):
        return [tok for tok, _, _ in splitter(_THAI, lower=False)]

    assert tokens(plain.processor.word_splitter) == [_THAI]
    assert tokens(model.processor.word_splitter) == ["ทักษิณ", "ชินวัตร"]
    assert tokens(reloaded.processor.word_splitter) == ["ทักษิณ", "ชินวัตร"]


class _ProbeModel:
    def __init__(self, spec, tokens):
        self.config = type("Cfg", (), {"word_splitter": spec})()
        self.processor = type("Proc", (), {})()
        self.processor.word_splitter = lambda text, lower=False: [
            (tok, 0, len(tok)) for tok in tokens
        ]


def test_camel_proof_accepts_the_real_split(capsys):
    _train().prove_camel_splitter(_ProbeModel("segmented:ar", ["و", "الشرطة"]))
    assert "[treatment-gate] word_splitter=segmented:ar والشرطة -> ['و', 'الشرطة']" in capsys.readouterr().out


def test_camel_proof_refuses_a_word_that_stayed_whole():
    with pytest.raises(SystemExit):
        _train().prove_camel_splitter(_ProbeModel("segmented:ar", ["والشرطة"]))


def test_camel_proof_ignores_a_spec_that_does_not_name_arabic():
    def explode(text, lower=False):
        raise AssertionError("splitter should not be called")

    model = _ProbeModel("segmented:th", [])
    model.processor.word_splitter = explode
    _train().prove_camel_splitter(model)


def test_vietnamese_proof_accepts_the_real_split(capsys):
    _train().prove_vietnamese_splitter(
        _ProbeModel("segmented:vi", ["thành phố", "Hồ Chí Minh"])
    )
    assert (
        "[treatment-gate] word_splitter=segmented:vi thành phố Hồ Chí Minh -> "
        "['thành phố', 'Hồ Chí Minh']"
    ) in capsys.readouterr().out


def test_vietnamese_proof_refuses_syllables_that_stayed_separate():
    with pytest.raises(SystemExit):
        _train().prove_vietnamese_splitter(
            _ProbeModel("segmented:vi", ["thành", "phố", "Hồ", "Chí", "Minh"])
        )


def test_indic_proof_accepts_the_hyphen_split(capsys):
    _train().prove_indic_splitter(_ProbeModel("segmented:hi", ["मुंबई", "-", "पुणे"]))
    assert (
        "[treatment-gate] word_splitter=segmented:hi मुंबई-पुणे -> ['मुंबई', '-', 'पुणे']"
    ) in capsys.readouterr().out


def test_indic_proof_refuses_a_word_that_stayed_whole():
    with pytest.raises(SystemExit):
        _train().prove_indic_splitter(_ProbeModel("segmented:hin", ["मुंबई-पुणे"]))


def test_star_spec_runs_the_indic_proof(capsys):
    _train().prove_indic_splitter(_ProbeModel("segmented:*", ["मुंबई", "-", "पुणे"]))
    assert "word_splitter=segmented:*" in capsys.readouterr().out


def test_star_spec_refuses_a_word_that_stayed_whole():
    with pytest.raises(SystemExit):
        _train().prove_indic_splitter(_ProbeModel("segmented:any", ["मुंबई-पुणे"]))


def test_indic_proof_ignores_a_spec_that_does_not_name_devanagari():
    def explode(text, lower=False):
        raise AssertionError("splitter should not be called")

    model = _ProbeModel("segmented:ur", [])
    model.processor.word_splitter = explode
    _train().prove_indic_splitter(model)


def test_vietnamese_proof_ignores_a_spec_that_does_not_name_vietnamese():
    def explode(text, lower=False):
        raise AssertionError("splitter should not be called")

    model = _ProbeModel("segmented:ar", [])
    model.processor.word_splitter = explode
    _train().prove_vietnamese_splitter(model)
