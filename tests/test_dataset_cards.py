"""Dataset cards list gold labels by category and keep the rest of a README."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "data"))
import dataset_cards as C  # noqa: E402


def _write(path: Path, record: dict) -> None:
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")


def test_labels_cover_each_category(tmp_path):
    record = {
        "input": "Ada met Bob.",
        "output": {
            "entities": {"PERSON": ["Ada", "Bob"]},
            "relations": [{"works_at": {"head": "Ada", "tail": "Bob"}}],
            "classifications": [{"task": "topic", "true_label": ["news"]}],
            "json_structures": [{"Company": {"name": "Bob"}}],
            "events": [{
                "event_type": "Contact.Meet",
                "triggers": ["met"],
                "arguments": [{"role": "Participant", "entity": "Ada"}],
            }],
        },
    }
    _write(tmp_path / "sample.train.jsonl", record)
    data = C.measure_paths([tmp_path / "sample.train.jsonl"])
    text = C.labels_section(data["sample"])
    assert "### NER" in text and "PERSON" in text
    assert "### Relations" in text and "works_at" in text
    assert "### Events" in text and "Contact.Meet" in text
    assert "### Event roles" in text and "Contact.Meet / Participant" in text
    assert "### Classifications" in text and "topic / news" in text
    assert "### Structures" in text and "Company / name" in text
    card = C.card_body("whr778/sample", data, {
        "sample": {"papers": ["El-Haj, arXiv:2610.25854."], "source_url": "https://example.test/src"},
    })
    assert "sample" in card and "records" in card and "| 1 |" in card
    assert "arXiv:2610.25854" in card and "https://example.test/src" in card


def test_slice_and_unsplit_copies_are_not_a_second_corpus(tmp_path):
    (tmp_path / "cmnee.train.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "cmnee.j10k.train.jsonl").write_text("{}\n", encoding="utf-8")
    (tmp_path / "cmnee.jsonl").write_text("{}\n", encoding="utf-8")
    registry = {"datasets": {"cmnee": {"hf_jsonl": "whr778/cmnee"}}}
    jobs = C.repo_paths(registry, tmp_path)
    names = [p.name for p in jobs["whr778/cmnee"]]
    assert names == ["cmnee.train.jsonl"]


def test_a_long_card_keeps_the_full_census_beside_a_short_readme():
    data = {"sample": {"train": _metrics()}}
    readme, sidecar = C.card_files("whr778/sample", data, {})
    assert sidecar is None
    assert "PERSON" in readme
    C.README_MAX = 80
    try:
        readme, sidecar = C.card_files("whr778/sample", data, {})
    finally:
        C.README_MAX = 700_000
    assert sidecar is not None and "PERSON" in sidecar
    assert "dataset_metrics.md" in readme
    assert len(readme.encode("utf-8")) <= 80 or "top labels" in readme


def _metrics():
    from collections import Counter
    m = C.M.new_metrics()
    m["entities"]["PERSON"] = 2
    m["entities"]["ORG"] = 1
    m["records"] = 1
    m["hashes"].add("a")
    m["words"].append(3)
    return m


def test_label_table_names_the_omitted_tail():
    text = C.labels_section({"train": _metrics()}, top=1)
    assert "PERSON" in text
    assert "1 further labels" in text
    assert "dataset_metrics.md" in text


def test_document_label_is_counted_as_an_event_type(tmp_path):
    path = tmp_path / "ev.train.jsonl"
    path.write_text(json.dumps({"input": "bir deprem", "label": "Earthquakes"}) + "\n", encoding="utf-8")
    data = C.measure_paths([path], prepare=C.promote_document_label)
    text = C.labels_section(data["ev"])
    assert "event_type / Earthquakes" in text
    bare = C.labels_section(C.measure_paths([path])["ev"])
    assert "None. Unit: true_label answers." in bare


def test_front_matter_keeps_one_spdx_license_and_drops_a_note():
    thai = C.front_matter(["thainer_v2_2"], {"thainer_v2_2": {"license": "cc-by-3.0", "language": ["th"]}})
    assert "license: cc-by-3.0" in thai and "- th" in thai
    note = C.front_matter(["pile"], {"pile": {"license": "see card", "language": ["en"]}})
    assert "license:" not in note and "- en" in note
    mixed = C.front_matter(
        ["a", "b"],
        {"a": {"license": "mit"}, "b": {"license": "see card"}},
    )
    assert "license:" not in mixed


def test_merge_replaces_the_card_block_and_keeps_the_rest():
    existing = "---\nlicense: mit\n---\n\nKept note.\n"
    once = C.merge_readme(existing, "LABELS\n")
    twice = C.merge_readme(once, "NEW\n")
    assert twice.startswith("---\nlicense: mit\n---\n")
    assert "NEW" in twice and "LABELS" not in twice
    assert "Kept note." in twice
