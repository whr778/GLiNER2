"""Non-converter writers emit normalized JSONL through dumps_record."""
import json

from tools.data._split import dumps_record
from tools.data.vote_annotations import main as vote_main


def test_vote_annotations_writes_dumps_record(tmp_path, monkeypatch):
    rec = {
        "input": "foo\u00adbar",
        "output": {"events": [{"event_type": "Attack", "triggers": ["hit"], "arguments": []}]},
    }
    runs = []
    for name in ("a.jsonl", "b.jsonl"):
        path = tmp_path / name
        path.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        runs.append(str(path))
    out = tmp_path / "voted.jsonl"
    monkeypatch.setattr(
        "sys.argv",
        ["vote_annotations.py", "--runs", *runs, "--out", str(out), "--min-votes", "2"],
    )
    vote_main()
    line = out.read_text(encoding="utf-8").splitlines()[0]
    assert "\u00ad" not in line
    voted = json.loads(line)
    assert voted["input"] == "foobar"
    assert voted["output"]["events"][0]["votes"] == 2
    assert line == dumps_record(voted)
