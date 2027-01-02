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


def test_docs_do_not_claim_torch_free_base_install_when_base_deps_pull_torch():
    base_reqs = [
        r for r in (metadata("gliner2").get_all("Requires-Dist") or ())
        if "extra ==" not in r
    ]
    base_names = {re.split(r"[<>=!~;\[\s]", r, maxsplit=1)[0].lower() for r in base_reqs}
    if base_names & {"torch", "gliner", "peft", "kernels"}:
        readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
        release = (ROOT / "RELEASE.md").read_text(encoding="utf-8").lower()
        assert "no torch required" not in readme
        assert "without pulling in pytorch" not in readme
        assert "remain torch-free" not in release
