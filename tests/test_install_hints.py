"""Install docs and ImportError hints must name extras the package declares."""

from __future__ import annotations

import re
from importlib.metadata import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HINT_FILES = (
    ROOT / "README.md",
    ROOT / "RELEASE.md",
    ROOT / "gliner2" / "processor.py",
    ROOT / "gliner2" / "training" / "lora.py",
    ROOT / "gliner2" / "models" / "base.py",
)
EXTRA = re.compile(r"""gliner2\[([^\]]+)\]""")


def test_requires_python_is_312_or_newer():
    assert metadata("gliner2")["Requires-Python"] == ">=3.12"
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    release = (ROOT / "RELEASE.md").read_text(encoding="utf-8")
    assert "Python 3.12" in readme
    assert "Python 3.10" not in readme
    assert "Python 3.12" in release
    assert "Python 3.10" not in release


def test_install_hints_name_only_declared_extras():
    declared = set(metadata("gliner2").get_all("Provides-Extra") or ())
    assert declared == {"segment", "local"}
    named = set()
    for path in HINT_FILES:
        named.update(EXTRA.findall(path.read_text(encoding="utf-8")))
    unknown = named - declared
    assert not unknown, f"hints name undeclared extras: {sorted(unknown)}"
    assert "local" in named
