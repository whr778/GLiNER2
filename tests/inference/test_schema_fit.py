"""A shipped schema that overflows max_len is narrowed before inference."""

from __future__ import annotations

from pathlib import Path

import pytest

from gliner2.configuration import ExtractorConfig
from gliner2.inference.schema_fit import fit_schema, measure_schema_tokens

CKPT = Path(__file__).resolve().parents[2] / "out" / "fastino" / "gliner2-base-v1-casie" / "best"


@pytest.fixture
def casie_config():
    return ExtractorConfig.from_pretrained(str(CKPT))


def test_casie_shipped_schema_fits(casie_config):
    schema = dict(casie_config.default_schema or {})
    schema.pop("open_vocab", None)
    tokens = measure_schema_tokens(casie_config, schema, str(CKPT))
    runnable, report = fit_schema(casie_config, schema, str(CKPT))
    assert report["max_len"] == 512
    assert tokens is not None and tokens <= report["max_len"]
    assert report["fits"] is True
    assert report["dropped"] == []
    assert runnable == schema


def test_overflowing_structures_are_dropped(casie_config):
    schema = {
        "entities": ["Person"],
        "structures": {
            f"Record{i}": {"fields": [{"name": f"field_{j}"} for j in range(40)]}
            for i in range(80)
        },
    }
    tokens = measure_schema_tokens(casie_config, schema, str(CKPT))
    runnable, report = fit_schema(casie_config, schema, str(CKPT))
    assert tokens is not None and tokens > report["max_len"]
    assert "structures" in report["dropped"]
    assert "structures" not in (runnable or {})
    assert report["fits"] is True
    assert report["schema_tokens"] <= report["max_len"]
