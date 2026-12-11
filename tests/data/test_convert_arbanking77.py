"""ArBanking77 and AraFinNLP keep the published splits and the English intents."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "data"))

from convert_arbanking77 import INTENTS, convert  # noqa: E402


def _write(cache: Path) -> None:
    cache.mkdir(parents=True)
    (cache / INTENTS).write_text(
        "label_en,label_ar\n"
        + "\n".join(f"intent {i},نية {i}" for i in range(77))
        + "\n",
        encoding="utf-8",
    )
    files = {
        "Banking77_Arabized_MSA_PAL_train.csv": [
            ("نية 0", "قطار"),
            ("نية 1", "نفس النص"),
        ],
        "Banking77_Arabized_MSA_PAL_val.csv": [("نية 2", "تطوير")],
        "Banking77_Arabized_MSA_test.csv": [("نية 3", "اختبار")],
        "Banking77_Arabized_PAL_test.csv": [("نية 4", "فلسطيني")],
        "Banking77_Arabized_Moroccan_test.csv": [
            ("نية 1", "نفس النص"),
            ("نية 5", "دارجة"),
            ("نية 6", "خلاف"),
        ],
        "Banking77_Arabized_Saudi_test.csv": [("نية 7", "خلاف")],
        "Banking77_Arabized_Tunisian_test.csv": [("نية 8", "تونسي")],
    }
    for name, rows in files.items():
        body = "label,text\n" + "\n".join(f"{label},{text}" for label, text in rows) + "\n"
        (cache / name).write_text(body, encoding="utf-8")


def test_english_menu_and_the_dialect_split(tmp_path):
    cache = tmp_path / "src"
    _write(cache)
    original, _ = convert(cache, "arbanking77")
    shared, stats = convert(cache, "arafinnlp2024")
    train_text = original["train"][0]["input"]
    assert train_text == "قطار"
    gold = original["train"][0]["output"]["classifications"][0]
    assert gold["task"] == "banking intent"
    assert gold["true_label"] == ["intent 0"]
    assert gold["labels"][0] == "intent 0" and len(gold["labels"]) == 77
    assert {row["input"] for row in original["train"]} == {"قطار", "نفس النص"}
    assert {row["input"] for row in shared["train"]} == {"قطار"}
    assert "دارجة" in {row["input"] for row in shared["test"]}
    assert "دارجة" not in {row["input"] for row in original["test"]}
    assert stats["intent_conflicts"] == 1
    assert "خلاف" not in {row["input"] for row in shared["test"]}
