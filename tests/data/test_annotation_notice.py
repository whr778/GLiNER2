"""The annotation notice is on the corpora this project annotated, and names the text source."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "data"))

from annotation.notice import COPYRIGHT  # noqa: E402
DOCS = ROOT / "tools" / "data" / "docs" / "notices"
SIDECARS = ROOT / "data" / "notices"
CC_SENTENCE = (
    "The underlying text originates from Common Crawl, remains subject to "
    "original publisher copyrights and Common Crawl's Terms of Use "
    "(https://commoncrawl.org/terms-of-use), and must not be exported outside "
    "the research environment."
)
CLOSING = "This reflects standard research data management practices and is not formal legal advice."
QUESTIONNAIRE = "If you'd like help setting up"


def _kinds() -> dict[str, str]:
    text = (DOCS / "README.md").read_text(encoding="utf-8")
    return dict(re.findall(r"\| `([^`]+)` \| (cc|mixed|other) \|", text))


def test_copyright_line():
    assert COPYRIGHT == (
        "Copyright © 2026 William Roe. All Rights Reserved. "
        "Internal Research Use Only — Do Not Redistribute."
    )


def test_every_card_names_its_source():
    kinds = _kinds()
    assert kinds
    cards = {p.stem: p.read_text(encoding="utf-8") for p in DOCS.glob("*.md") if p.name != "README.md"}
    assert set(cards) == set(kinds)
    for name, kind in kinds.items():
        body = cards[name]
        assert COPYRIGHT in body
        assert CLOSING in body
        assert "William Roe" in body
        assert QUESTIONNAIRE not in body
        side = json.loads((SIDECARS / f"{name}.json").read_text(encoding="utf-8"))
        assert side["notice"] == COPYRIGHT
        assert side["annotator"] == "William Roe"
        assert side["year"] == 2026
        assert side["source"] in body
        assert QUESTIONNAIRE not in side["source"]
        if kind == "cc":
            assert CC_SENTENCE in body
            assert CC_SENTENCE == side["source"]
        else:
            assert CC_SENTENCE not in body
            assert "originates from Common Crawl" not in side["source"]
        if kind == "mixed":
            assert "https://commoncrawl.org/terms-of-use" in side["source"]


def test_writers_stamp_the_same_line():
    coref = (ROOT / "tools/data/annotate_coref.py").read_text(encoding="utf-8")
    ru = (ROOT / "tools/data/annotate_ru_ccnews.py").read_text(encoding="utf-8")
    assert "COPYRIGHT" in coref and '"notice": COPYRIGHT' in coref
    assert "COPYRIGHT" in ru and '"notice": COPYRIGHT' in ru


def test_stamped_record_keeps_provenance():
    path = ROOT / "data" / "cc_news_ru_grok47.train.jsonl"
    if not path.exists():
        return
    rec = json.loads(path.open(encoding="utf-8").readline())
    assert rec["provenance"]["notice"] == COPYRIGHT
    assert rec["provenance"]["model"] == "grok-4.7"
    assert rec["input"][0] == "С"
