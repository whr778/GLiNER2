"""EKF path resolution jails feed, rollup, and truth paths inside the repository."""

import sys
from pathlib import Path

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402
import ekf  # noqa: E402


def test_resolve_repo_path_accepts_inside_repo_and_rejects_escapes(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    feed = repo / "feed.jsonl"
    feed.write_text('{"t_hours": 0, "text": "hello"}\n', encoding="utf-8")
    monkeypatch.setattr(ekf, "REPO", repo)

    assert ekf.resolve_feed("feed.jsonl") == feed.resolve()
    assert ekf.resolve_repo_path("rollup.json", kind="rollup", must_exist=False) == (repo / "rollup.json").resolve()

    for bad in ("/etc/passwd", "../outside.json", ""):
        try:
            ekf.resolve_repo_path(bad, kind="rollup", must_exist=False)
            raise AssertionError(f"expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_ekf_track_rejects_escaping_rollup_and_truth_before_starting(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    feed = repo / "feed.jsonl"
    feed.write_text('{"t_hours": 0, "text": "hello"}\n', encoding="utf-8")
    monkeypatch.setattr(ekf, "REPO", repo)
    started = []
    monkeypatch.setattr(ekf, "start", lambda params: started.append(params))

    for kwargs in (
        {"feed": "feed.jsonl", "rollup": "/etc/passwd"},
        {"feed": "feed.jsonl", "truth": "../../etc/passwd"},
    ):
        try:
            app.ekf_track(app.EkfRequest(**kwargs))
            raise AssertionError(f"expected 400 for {kwargs}")
        except HTTPException as exc:
            assert exc.status_code == 400
    assert started == []
