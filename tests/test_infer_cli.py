"""Tests for the tools/infer.py CLI helpers (no model load)."""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import infer  # noqa: E402


def _office_record():
    text = "Dallas hired Smith. Dallas lost."
    return {
        "input": text,
        "output": {
            "entities": {"GPE": ["Dallas"]},
            "events": [{
                "event_type": "Personnel.End-Position",
                "triggers": ["lost"],
                "arguments": [{"role": "Entity", "entity": "Dallas"}],
            }],
            "event_facts": [{
                "event_type": "Personnel.End-Position",
                "triggers": [{"start": 27, "end": 31, "text": "lost"}],
                "arguments": [{"role": "Entity", "start": 20, "end": 26, "text": "Dallas"}],
            }],
            "clusters": [{"cluster_id": "e1", "mentions": [[0, 6], [20, 26]]}],
        },
    }


class TestOfficeAce:
    def test_jsonl_adapts_fact_spans_and_leaves_a_gliner_record(self, tmp_path, capsys):
        path = tmp_path / "ace.jsonl"
        plain = {"input": "met", "output": {"events": [{"event_type": "Attack", "triggers": ["met"], "arguments": []}]}}
        path.write_text(
            json.dumps(_office_record(), ensure_ascii=False) + "\n" + json.dumps(plain) + "\n",
            encoding="utf-8",
        )
        records = infer._read_records(str(path))
        event = records[0]["output"]["events"][0]
        assert event["triggers"][0] == {"text": "lost", "start": 27, "end": 31}
        assert event["arguments"][0]["entity"] == {"text": "Dallas", "start": 20, "end": 26}
        assert records[0]["coref_clusters"][0][1]["start"] == 20
        assert "event_facts" not in records[0]["output"]
        assert records[1] == plain
        assert "adapted=1" in capsys.readouterr().out

    def test_json_object_is_read(self, tmp_path):
        path = tmp_path / "ace.json"
        path.write_text(json.dumps(_office_record(), ensure_ascii=False), encoding="utf-8")
        records = infer._read_records(str(path))
        assert records[0]["output"]["events"][0]["arguments"][0]["entity"]["start"] == 20

    def test_written_gold_is_the_adapted_record(self, tmp_path, monkeypatch):
        src = tmp_path / "ace.jsonl"
        src.write_text(json.dumps(_office_record(), ensure_ascii=False) + "\n", encoding="utf-8")
        stub = _StubModel()
        import gliner2
        monkeypatch.setattr(gliner2.AutoExtractor, "from_pretrained", staticmethod(lambda *a, **k: stub))
        out = tmp_path / "preds.jsonl"
        infer.main(["--model", "m", "--input", str(src), "--output", str(out), "--gold-schema"])
        row = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
        assert row["gold"]["events"][0]["arguments"][0]["entity"]["start"] == 20
        assert row["gold_coref"][0][0]["text"] == "Dallas"
        assert "event_facts" not in row["gold"]


class TestReadTexts:
    def test_literal_string(self):
        assert infer._read_texts("hello world") == ["hello world"]

    def test_txt_file(self, tmp_path):
        p = tmp_path / "d.txt"
        p.write_text("a document", encoding="utf-8")
        assert infer._read_texts(str(p)) == ["a document"]

    def test_jsonl_file(self, tmp_path):
        p = tmp_path / "d.jsonl"
        p.write_text('{"input": "doc one"}\n{"input": "doc two"}\n', encoding="utf-8")
        assert infer._read_texts(str(p)) == ["doc one", "doc two"]


class TestBuildSchema:
    def _args(self, **kw):
        ns = argparse.Namespace(entities=None, events=None, schema_json=None,
                                model_schema=False, tasks=None)
        for k, v in kw.items():
            setattr(ns, k, v)
        return ns

    def test_entities_comma_split_and_trim(self):
        assert infer._build_schema(self._args(entities="person, org ,loc")) == {
            "entities": ["person", "org", "loc"]
        }

    def test_events_json(self):
        assert infer._build_schema(self._args(events='{"Attack":["Target"]}')) == {
            "events": {"Attack": ["Target"]}
        }

    def test_schema_json_overrides_others(self, tmp_path):
        p = tmp_path / "s.json"
        p.write_text('{"entities":["a"]}', encoding="utf-8")
        assert infer._build_schema(self._args(entities="x", schema_json=str(p))) == {
            "entities": ["a"]
        }

    def test_empty_errors(self):
        with pytest.raises(SystemExit):
            infer._build_schema(self._args())


class TestParseArgs:
    def test_flags_and_defaults(self):
        ns = infer._parse_args(
            ["--model", "m", "--input", "hi", "--entities", "a", "--global-decode"]
        )
        assert ns.global_decode is True
        assert ns.beam_width == 8
        assert ns.threshold is None and ns.chunk_size is None and ns.chunk_overlap is None

    def test_unset_global_decode_is_none(self):
        ns = infer._parse_args(["--model", "m", "--input", "hi", "--entities", "a"])
        assert ns.global_decode is None
        assert ns.word_splitter is None

    def test_word_splitter_flag(self):
        ns = infer._parse_args(
            ["--model", "m", "--input", "hi", "--entities", "a", "--word-splitter", "segmented:*"]
        )
        assert ns.word_splitter == "segmented:*"


class TestWordSplitterFlag:
    def _run(self, tmp_path, monkeypatch, *argv):
        src = tmp_path / "in.jsonl"
        src.write_text(json.dumps({"input": "中国国家主席", "output": {}}) + "\n", encoding="utf-8")
        seen = {}

        def capture(*_a, **kwargs):
            seen.update(kwargs)
            return _StubModel()

        import gliner2
        monkeypatch.setattr(gliner2.AutoExtractor, "from_pretrained", staticmethod(capture))
        infer.main(["--model", "m", "--input", str(src), "--entities", "Person",
                    "--output", str(tmp_path / "p.jsonl"), *argv])
        return seen

    def test_flag_is_passed_to_from_pretrained(self, tmp_path, monkeypatch, capsys):
        seen = self._run(tmp_path, monkeypatch, "--word-splitter", " segmented:* ")
        assert seen["word_splitter"] == "segmented:*"
        assert "[infer] word_splitter segmented:*" in capsys.readouterr().out

    def test_omitted_flag_leaves_the_checkpoint_splitter(self, tmp_path, monkeypatch, capsys):
        seen = self._run(tmp_path, monkeypatch)
        assert "word_splitter" not in seen
        assert "[infer] word_splitter whitespace (checkpoint)" in capsys.readouterr().out

    def test_flag_spec_segments_a_real_sentence(self):
        ns = infer._parse_args(
            ["--model", "m", "--input", "x", "--entities", "a", "--word-splitter", "segmented:zh"]
        )
        from gliner2.processing.word_splitter import WhitespaceTokenSplitter, resolve_word_splitter
        text = "中国国家主席访问美国"
        splitter = resolve_word_splitter(ns.word_splitter.strip())
        got = [token for token, start, end in splitter(text, lower=False)]
        white = [token for token, _, _ in WhitespaceTokenSplitter()(text, lower=False)]
        assert "".join(got) == text
        assert all(text[start:end] == token for token, start, end in splitter(text, lower=False))
        assert got == ["中国", "国家", "主席", "访问", "美国"]
        assert len(got) < len(white)


SHIPPED = {"open_vocab": ["entities"], "events": {"Attack": ["Target"]},
           "relations": ["works_for"], "classifications": [{"task": "t", "labels": ["a"]}]}


def _model(inference_defaults=None, default_schema=None, max_len=None):
    return SimpleNamespace(config=SimpleNamespace(
        inference_defaults=inference_defaults, default_schema=default_schema, max_len=max_len))


class TestModelSchema:
    def test_drops_open_vocab_marker(self):
        assert "open_vocab" not in infer._model_schema(_model(default_schema=SHIPPED).config)

    def test_tasks_narrow_it(self):
        assert infer._model_schema(_model(default_schema=SHIPPED).config, "events") == {
            "events": {"Attack": ["Target"]}}

    def test_cli_entities_fill_the_open_vocab(self):
        args = argparse.Namespace(entities="Person", events=None, schema_json=None,
                                  model_schema=True, tasks="events")
        assert infer._build_schema(args, _model(default_schema=SHIPPED).config) == {
            "events": {"Attack": ["Target"]}, "entities": ["Person"]}

    def test_no_shipped_schema_errors(self):
        with pytest.raises(SystemExit):
            infer._model_schema(_model().config)


class TestDecodeSettings:
    STORED = {"threshold": 0.3, "chunk_size": 4096, "chunk_overlap": 0, "global_decode": True}

    def _args(self, *argv):
        return infer._parse_args(["--model", "m", "--input", "hi", "--entities", "a", *argv])

    def test_checkpoint_defaults_fill_unset_flags(self):
        assert infer._decode_settings(self._args(), _model(self.STORED)) == self.STORED

    def test_explicit_flags_win(self):
        got = infer._decode_settings(
            self._args("--threshold", "0.5", "--chunk-size", "200", "--no-global-decode"),
            _model(self.STORED))
        assert got == {"threshold": 0.5, "chunk_size": 200, "chunk_overlap": 0, "global_decode": False}

    def test_no_stored_defaults_falls_back(self):
        got = infer._decode_settings(self._args(), _model(max_len=600))
        assert got == {"threshold": 0.5, "chunk_size": 400, "chunk_overlap": 0, "global_decode": False}


class _StubModel:
    """batch_extract_long echoes each text's schema keys, so ordering and chunking are checkable."""
    def __init__(self):
        self.config = SimpleNamespace(inference_defaults={"threshold": 0.3, "chunk_size": 64,
                                                          "chunk_overlap": 0, "global_decode": False},
                                      label_map=None, default_schema=None, max_len=None)
        self.calls = []

    def batch_extract_long(self, texts, schemas, **kw):
        self.calls.append(len(texts))
        return [{"echo": t, "schema": sorted(s), "schema_full": s} for t, s in zip(texts, schemas)]


class TestOutputJsonl:
    RECS = [{"input": "a", "output": {"entities": {"Person": ["a"]}}},
            {"input": "b", "output": {}},
            {"input": "c", "output": {"events": [{"event_type": "Attack", "triggers": ["c"], "arguments": []}]}}]

    def _run(self, tmp_path, monkeypatch, *argv):
        src = tmp_path / "in.jsonl"
        src.write_text("".join(json.dumps(r) + "\n" for r in self.RECS), encoding="utf-8")
        stub = _StubModel()
        import gliner2
        monkeypatch.setattr(gliner2.AutoExtractor, "from_pretrained", staticmethod(lambda *a, **k: stub))
        out = tmp_path / "preds.jsonl"
        infer.main(["--model", "m", "--input", str(src), "--output", str(out), *argv])
        return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()], stub

    def test_one_line_per_record_in_order_with_gold(self, tmp_path, monkeypatch):
        rows, _ = self._run(tmp_path, monkeypatch, "--gold-schema")
        assert [r["input"] for r in rows] == ["a", "b", "c"]
        assert [r["gold"] for r in rows] == [r["output"] for r in self.RECS]

    def test_gold_schema_is_per_record_and_empty_gold_is_not_decoded(self, tmp_path, monkeypatch):
        rows, stub = self._run(tmp_path, monkeypatch, "--gold-schema")
        assert rows[0]["output"]["schema"] == ["entities"]
        assert rows[1]["output"] == {}
        assert rows[2]["output"]["schema"] == ["events"]
        assert sum(stub.calls) == 2

    def test_written_in_chunks(self, tmp_path, monkeypatch):
        _, stub = self._run(tmp_path, monkeypatch, "--entities", "Person", "--docs-per-write", "2")
        assert stub.calls == [2, 1]

    def test_gold_schema_refuses_other_schema_options(self, tmp_path, monkeypatch):
        with pytest.raises(SystemExit):
            self._run(tmp_path, monkeypatch, "--gold-schema", "--entities", "Person")


class TestLabelsFile:
    LABELS = "labels:\n  entities:\n    rollup: false\n    separator: .\n    map:\n      Company Name: CompanyName\n"
    RECS = [{"input": "a", "output": {"entities": {"Company Name": ["Acme"], "Person": ["Bo"]}}}]

    def _run(self, tmp_path, monkeypatch, *argv):
        (tmp_path / "labels.yaml").write_text(self.LABELS, encoding="utf-8")
        return TestOutputJsonl._run(self, tmp_path, monkeypatch,
                                    "--labels-file", str(tmp_path / "labels.yaml"), *argv)

    def test_gold_mapped_carries_the_transformed_labels_and_gold_stays_raw(self, tmp_path, monkeypatch):
        rows, _ = self._run(tmp_path, monkeypatch, "--gold-schema")
        assert rows[0]["gold"] == self.RECS[0]["output"]
        assert rows[0]["gold_mapped"]["entities"] == {"CompanyName": ["Acme"], "Person": ["Bo"]}

    def test_gold_schema_is_built_from_the_mapped_gold(self, tmp_path, monkeypatch):
        rows, _ = self._run(tmp_path, monkeypatch, "--gold-schema")
        assert set(rows[0]["output"]["schema_full"]["entities"]) == {"CompanyName", "Person"}

    def test_mismatch_counts_differing_entries(self):
        block = {"entities": {"map": {"a": "A", "b": "B"}}}
        assert infer._map_mismatch(block, {"entities": {"map": {"a": "A", "b": "X"}}}) == {"entities": 1}
        assert infer._map_mismatch(block, {"entities": {"map": {"a": "A", "b": "B"}}}) == {}


class _BoundaryStub(_StubModel):
    """A boundary-shaped stub: records the coreference settings IN FORCE when decode runs."""
    def __init__(self, coref_link=True):
        super().__init__()
        from gliner2.configuration import BoundaryHeadSettings
        self.config.boundary_head = {"record_coref_link": coref_link}
        self.boundary_settings = BoundaryHeadSettings(record_coref_link=coref_link)
        self.seen = None

    def modules(self):
        return []

    def batch_extract_long(self, texts, schemas, **kw):
        s = self.boundary_settings
        self.seen = (s.record_merge_coreferent, s.record_coref_link_threshold)
        return super().batch_extract_long(texts, schemas, **kw)


class TestCoreferentMerge:
    def _run(self, tmp_path, monkeypatch, stub, *argv):
        src = tmp_path / "in.jsonl"
        src.write_text(json.dumps({"input": "a", "output": {}}) + "\n", encoding="utf-8")
        import gliner2
        monkeypatch.setattr(gliner2.AutoExtractor, "from_pretrained", staticmethod(lambda *a, **k: stub))
        infer.main(["--model", "m", "--input", str(src), "--entities", "Person",
                    "--output", str(tmp_path / "p.jsonl"), *argv])
        return stub

    def test_flags_are_the_settings_decode_runs_with(self, tmp_path, monkeypatch):
        stub = self._run(tmp_path, monkeypatch, _BoundaryStub(),
                         "--merge-coreferent", "link", "--coref-threshold", "0.7")
        assert stub.seen == ("link", 0.7)
        assert stub.config.boundary_head["record_merge_coreferent"] == "link"

    def test_no_flags_keep_the_checkpoint_settings(self, tmp_path, monkeypatch):
        stub = self._run(tmp_path, monkeypatch, _BoundaryStub())
        assert stub.seen == ("off", 0.5)

    def test_link_on_a_checkpoint_without_the_link_refuses(self, tmp_path, monkeypatch):
        with pytest.raises(ValueError, match="record_coref_link"):
            self._run(tmp_path, monkeypatch, _BoundaryStub(coref_link=False), "--merge-coreferent", "link")

    def test_overrides_only_name_what_was_passed(self):
        args = infer._parse_args(["--model", "m", "--input", "x", "--coref-threshold", "0.6"])
        assert infer._coref_overrides(args) == {"record_coref_link_threshold": 0.6}
        assert infer._coref_overrides(infer._parse_args(["--model", "m", "--input", "x"])) == {}

    def test_unknown_mode_is_refused(self):
        with pytest.raises(SystemExit):
            infer._parse_args(["--model", "m", "--input", "x", "--merge-coreferent", "union"])


class TestDevice:
    def test_default_is_auto(self):
        assert infer._parse_args(["--model", "m", "--input", "x"]).device == "auto"

    def test_explicit_cpu(self):
        assert infer._parse_args(["--model", "m", "--input", "x", "--device", "cpu"]).device == "cpu"

    def test_unknown_device_is_rejected(self):
        with pytest.raises(SystemExit):
            infer._parse_args(["--model", "m", "--input", "x", "--device", "gpu"])


class TestSubfolderAndStructures:
    def test_split_model_subfolder_at_and_colon(self, tmp_path):
        assert infer._split_model_subfolder("whr778/gliner2-eb22g@checkpoint-epoch-1") == (
            "whr778/gliner2-eb22g", {"subfolder": "checkpoint-epoch-1"}
        )
        assert infer._split_model_subfolder("whr778/gliner2-eb22g:checkpoint-epoch-2") == (
            "whr778/gliner2-eb22g", {"subfolder": "checkpoint-epoch-2"}
        )
        assert infer._split_model_subfolder("whr778/gliner2-eb22g") == ("whr778/gliner2-eb22g", {})
        local = tmp_path / "a:b"
        local.mkdir()
        assert infer._split_model_subfolder(str(local)) == (str(local), {})

    def test_declare_records_defaults_mode_and_anchor(self):
        sc = {"structures": {"r": {"fields": [{"name": "a"}, {"name": "b"}]}}}
        out = infer._declare_records(sc)
        assert out["structures"]["r"]["mode"] == "natural"
        assert out["structures"]["r"]["anchor"] == "a"

    def test_declare_records_accepts_list_shorthand_and_preserves_explicit_mode(self):
        sc = {
            "structures": {
                "s1": ["dead", "injured"],
                "s2": {"mode": "anchorless", "fields": [{"name": "x"}]},
            }
        }
        out = infer._declare_records(sc)
        assert out["structures"]["s1"] == {
            "fields": [{"name": "dead"}, {"name": "injured"}],
            "mode": "natural",
            "anchor": "dead",
        }
        assert out["structures"]["s2"]["mode"] == "anchorless"
        assert "anchor" not in out["structures"]["s2"]

    def test_cli_relations_and_structures_flags(self):
        ns = infer._parse_args([
            "--model", "m", "--input", "x",
            "--relations", "located_in, part_of",
            "--structures", '{"casualty": ["dead", "injured"]}',
        ])
        sc = infer._build_schema(ns)
        assert sc["relations"] == ["located_in", "part_of"]
        assert sc["structures"]["casualty"]["mode"] == "natural"
        assert sc["structures"]["casualty"]["anchor"] == "dead"

    def test_decode_settings_per_head_thresholds_and_head_spans(self):
        from types import SimpleNamespace
        model = SimpleNamespace(config=SimpleNamespace(
            max_len=4096,
            inference_defaults={
                "threshold": 0.9,
                "chunk_size": 2730,
                "chunk_overlap": 0,
                "global_decode": False,
                "per_head_thresholds": {"entity": 0.9, "relation": 0.3, "event": 0.7},
            },
        ))
        # Default: loads per_head_thresholds from inference_defaults
        ns = infer._parse_args(["--model", "m", "--input", "x", "--entities", "Person"])
        d = infer._decode_settings(ns, model)
        assert d["threshold"] == 0.9
        assert d["per_head_thresholds"] == {"entity": 0.9, "relation": 0.3, "event": 0.7}
        assert "head_spans" not in d

        # Explicit --threshold disables stored per_head_thresholds unless --per-head-thresholds is given
        ns_thr = infer._parse_args(["--model", "m", "--input", "x", "--entities", "Person", "--threshold", "0.5"])
        d_thr = infer._decode_settings(ns_thr, model)
        assert d_thr["threshold"] == 0.5
        assert "per_head_thresholds" not in d_thr

        # --no-per-head-thresholds disables stored per_head_thresholds
        ns_no = infer._parse_args(["--model", "m", "--input", "x", "--entities", "Person", "--no-per-head-thresholds"])
        d_no = infer._decode_settings(ns_no, model)
        assert "per_head_thresholds" not in d_no

        # Explicit --per-head-thresholds and --head-spans
        ns_custom = infer._parse_args([
            "--model", "m", "--input", "x", "--entities", "Person",
            "--per-head-thresholds", '{"entity": 0.8, "event": 0.4}',
            "--head-spans",
        ])
        d_custom = infer._decode_settings(ns_custom, model)
        assert d_custom["per_head_thresholds"] == {"entity": 0.8, "event": 0.4}
        assert d_custom["head_spans"] is True


class TestHeadSpansPostProcessing:
    def test_strip_leading_stopwords_preserves_offsets_and_quantifiers(self):
        from gliner2.inference.head_spans import (
            strip_leading_stopwords_from_results,
            strip_leading_stopwords_text,
        )
        doc = "In the northern province, the hackers attacked the hospital and killed at least 246 people in New York on May 15."
        s1, d1 = strip_leading_stopwords_text("the hackers")
        assert (s1, d1) == ("hackers", 4)
        s2, d2 = strip_leading_stopwords_text("In the northern province")
        assert (s2, d2) == ("northern province", 7)
        # Quantifier and proper-noun guards
        assert strip_leading_stopwords_text("at least 246 people") == ("at least 246 people", 0)
        assert strip_leading_stopwords_text("a dozen people") == ("a dozen people", 0)
        assert strip_leading_stopwords_text("New York") == ("New York", 0)
        assert strip_leading_stopwords_text("May 15") == ("May 15", 0)

        h_idx = doc.index("the hackers")
        hosp_idx = doc.index("the hospital")
        toll_idx = doc.index("at least 246 people")
        raw = {
            "entities": {
                "Person": [{"text": "the hackers", "start": h_idx, "end": h_idx + 11, "confidence": 0.9}],
                "Organization": [
                    {"text": "the hospital", "start": hosp_idx, "end": hosp_idx + 12, "confidence": 0.8},
                    {"text": "hospital", "start": hosp_idx + 4, "end": hosp_idx + 12, "confidence": 0.7},
                ],
            },
            "event_extraction": {
                "Attack": [{
                    "triggers": [{"text": "attacked", "start": 38, "end": 46}],
                    "arguments": [
                        {"role": "Attacker", "entity": {"text": "the hackers", "start": h_idx, "end": h_idx + 11}},
                        {"role": "Victim", "entity": {"text": "the hospital", "start": hosp_idx, "end": hosp_idx + 12}},
                        {"role": "Casualties", "entity": {"text": "at least 246 people", "start": toll_idx, "end": toll_idx + 19}},
                    ],
                }],
            },
            "relation_extraction": {
                "targeted": [(
                    "the hackers",
                    "the hospital",
                )],
            },
        }
        cleaned = strip_leading_stopwords_from_results(raw)
        ent_p = cleaned["entities"]["Person"][0]
        assert ent_p["text"] == "hackers"
        assert doc[ent_p["start"]:ent_p["end"]] == "hackers"
        # Deduplicated after stripping "the hospital" -> "hospital" at identical offsets
        assert len(cleaned["entities"]["Organization"]) == 1
        assert cleaned["entities"]["Organization"][0]["text"] == "hospital"

        args = {a["role"]: a["entity"] for a in cleaned["event_extraction"]["Attack"][0]["arguments"]}
        assert args["Attacker"]["text"] == "hackers"
        assert doc[args["Attacker"]["start"]:args["Attacker"]["end"]] == "hackers"
        assert args["Victim"]["text"] == "hospital"
        assert doc[args["Victim"]["start"]:args["Victim"]["end"]] == "hospital"
        assert args["Casualties"]["text"] == "at least 246 people"
        assert cleaned["relation_extraction"]["targeted"] == [("hackers", "hospital")]

    def test_entity_wildcard_expansion_in_schema_and_label_map(self):
        from gliner2.inference.label_map import apply_label_map
        from gliner2.inference.schema import DEFAULT_OPEN_VOCAB_ENTITIES, Schema

        assert len(DEFAULT_OPEN_VOCAB_ENTITIES) == 125
        for token in ("*", "any", ["*"], ["any", "custom_type"]):
            s = Schema.from_dict({"entities": token})
            built = s.build()
            assert "person" in built["entities"]
            assert "organization" in built["entities"]
            if isinstance(token, list) and "custom_type" in token:
                assert len(built["entities"]) == 126
                assert "custom_type" in built["entities"]
            else:
                assert len(built["entities"]) == 125

        mapped, rewrites = apply_label_map(
            {"entities": ["*"]},
            {"entities": {"map": {"person": "Person"}}},
            {"name": "title_snake"},
        )
        assert "Person" in mapped["entities"]
        assert "Geopolitical_Entity" in mapped["entities"]
        assert len(mapped["entities"]) == 125

    def test_quantifier_particles_trailing_whitespace_and_max_confidence_dedupe(self):
        from gliner2.inference.head_spans import (
            strip_leading_stopwords_from_results,
            strip_leading_stopwords_text,
        )

        for preserved in (
            "as many as 40 people",
            "as few as 3",
            "El Paso",
            "La Paz",
            "de Gaulle",
            "da Silva",
            "Al Qaeda",
        ):
            assert strip_leading_stopwords_text(preserved) == (preserved, 0)

        assert strip_leading_stopwords_text("el presidente") == ("presidente", 3)
        assert strip_leading_stopwords_text("la ministra") == ("ministra", 3)

        doc = "Ships near the port  and the Red Sea or Red Sea in El Paso."
        port_start = doc.index("the port ")
        port_end = port_start + len("the port ")
        r1_start = doc.index("the Red Sea")
        r1_end = r1_start + len("the Red Sea")
        r2_start = doc.rindex("Red Sea")
        r2_end = r2_start + len("Red Sea")

        raw = {
            "entities": {
                "Location": [
                    {"text": "the port ", "start": port_start, "end": port_end, "confidence": 0.75},
                    {"text": "the Red Sea", "start": r1_start, "end": r1_end, "confidence": 0.41},
                    {"text": "Red Sea", "start": r1_start + 4, "end": r1_end, "confidence": 0.91},
                ],
            },
            "structures_demo": [
                {"status": "in progress", "confidence": 0.8},
            ],
            "event_extraction": {
                "Attack": [{
                    "triggers": [{"text": "the strike", "start": 0, "end": 10}],
                    "arguments": [
                        {"role": "Place", "entity": {"text": "the Red Sea", "start": r2_start - 4, "end": r2_end, "confidence": 0.35}},
                        {"role": "Place", "entity": {"text": "Red Sea", "start": r2_start, "end": r2_end, "confidence": 0.88}},
                    ],
                }],
            },
        }
        cleaned = strip_leading_stopwords_from_results(raw)
        locs = cleaned["entities"]["Location"]
        assert len(locs) == 2
        assert locs[0]["text"] == "port "
        assert doc[locs[0]["start"]:locs[0]["end"]] == locs[0]["text"]
        assert locs[1]["text"] == "Red Sea"
        assert locs[1]["confidence"] == 0.91
        assert cleaned["structures_demo"][0]["status"] == "in progress"
        ev_args = cleaned["event_extraction"]["Attack"][0]["arguments"]
        assert len(ev_args) == 1
        assert ev_args[0]["entity"]["confidence"] == 0.88

    def test_entity_wildcard_case_insensitive_dedupe(self):
        from gliner2.inference.schema import expand_entity_wildcards

        expanded = expand_entity_wildcards(["Person", "*"])
        person_variants = [x for x in expanded if x.lower() == "person"]
        assert person_variants == ["Person"]
        assert len(expanded) == 125

        expanded_dict = expand_entity_wildcards({"Person": "human", "*": ""})
        dict_variants = [k for k in expanded_dict if k.lower() == "person"]
        assert dict_variants == ["Person"]
        assert expanded_dict["Person"] == "human"
        assert len(expanded_dict) == 125

    def test_classification_per_head_threshold_multi_vs_single_label(self):
        import torch
        from gliner2.inference.runtime import ExtractorRuntimeMixin

        res_multi = {}
        ExtractorRuntimeMixin._decode_classification_probabilities(
            res_multi,
            "topics",
            {"labels": ["politics", "sports", "tech"], "multi_label": True, "cls_threshold": 0.5},
            torch.tensor([0.92, 0.65, 0.20]),
            per_head_threshold=0.9,
        )
        assert [lbl for lbl, _ in res_multi["topics"]] == ["politics"]

        res_single = {}
        ExtractorRuntimeMixin._decode_classification_probabilities(
            res_single,
            "sentiment",
            {"labels": ["pos", "neg"], "multi_label": False, "cls_threshold": 0.5},
            torch.tensor([0.60, 0.40]),
            per_head_threshold=0.9,
        )
        assert res_single["sentiment"][0] == "pos"

    def test_batch_extract_long_strips_head_spans_once_after_merge(self):
        from gliner2.inference.runtime import ExtractorRuntimeMixin

        calls = []

        class DummyExtractor(ExtractorRuntimeMixin):
            config = None

            def _resolved_overlap_policy(self, policy):
                return "allow"

            def batch_extract(self, texts, schemas, **kwargs):
                calls.append(("batch_extract", kwargs.get("head_spans")))
                return [
                    {"entities": {"Person": [{"text": "the hackers", "start": 0, "end": 11, "confidence": 0.9}]}}
                    for _ in texts
                ]

        ext = DummyExtractor()
        doc = "the hackers attacked the system"
        out = ext.batch_extract_long(
            [doc],
            {"entities": ["Person"]},
            chunk_size=64,
            chunk_overlap=0,
            include_spans=True,
            include_confidence=True,
            head_spans=True,
        )
        assert calls == [("batch_extract", False)]
        ent = out[0]["entities"]["Person"][0]
        assert ent["text"] == "hackers"
        assert doc[ent["start"]:ent["end"]] == "hackers"

    def test_strip_bare_space_subword_in_schema_transformer(self):
        import pickle
        from gliner2.processor import SchemaTransformer
        from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer

        tok = build_tiny_tokenizer()
        orig_tokenize = tok.tokenize

        def mock_sentencepiece_tokenize(word):
            if word == "2026":
                return ["▁", "2", "0", "2", "6"]
            if word == "俄":
                return ["▁", "俄"]
            return orig_tokenize(word)

        tok.tokenize = mock_sentencepiece_tokenize

        proc_off = SchemaTransformer(tokenizer=tok, strip_bare_space_subword=False)
        proc_on = SchemaTransformer(tokenizer=tok, strip_bare_space_subword=True)

        assert proc_off._tokenize_cached("2026") == ["▁", "2", "0", "2", "6"]
        assert proc_off._tokenize_cached("俄") == ["▁", "俄"]
        assert proc_on._tokenize_cached("2026") == ["2", "0", "2", "6"]
        assert proc_on._tokenize_cached("俄") == ["俄"]

        fmt_on = proc_on._format_input_with_mapping(
            [[proc_on.P_TOKEN, "entities", proc_on.E_TOKEN, "Date"]],
            ["2026", "俄"],
        )
        pooled = [fmt_on["subword_list"][i] for i in fmt_on["text_word_first_positions"]]
        assert pooled == ["2", "俄"]

        # Verify __getstate__ / __setstate__ preserves strip_bare_space_subword behavior
        state = proc_on.__getstate__()
        restored = SchemaTransformer.__new__(SchemaTransformer)
        restored.__setstate__(state)
        assert restored.strip_bare_space_subword is True
        assert restored._tokenize_cached("2026") == ["2", "0", "2", "6"]


class TestArgumentCorefSettings:
    def test_inherits_checkpoint_boundary_settings_when_cli_flags_omitted(self):
        ns = infer._parse_args(["--model", "m", "--input", "hi", "--entities", "a"])
        assert ns.argument_coref_match is None
        assert ns.argument_coref_copy is None
        assert ns.argument_coref_min_score is None
        assert infer._coref_overrides(ns) == {}
        ace_model = SimpleNamespace(boundary_settings=SimpleNamespace(
            record_argument_coref_match="relaxed",
            record_argument_coref_copy="none",
            record_argument_coref_min_score=0.25,
        ))
        assert infer._argument_coref_settings(ns, ace_model) == ("relaxed", "none", 0.25)

    def test_explicit_cli_flags_override_checkpoint_settings(self):
        ns = infer._parse_args([
            "--model", "m", "--input", "hi", "--entities", "a",
            "--argument-coref-match", "strict",
            "--argument-coref-copy", "canonical",
            "--argument-coref-min-score", "0.4",
        ])
        assert infer._coref_overrides(ns) == {
            "record_argument_coref_match": "strict",
            "record_argument_coref_copy": "canonical",
            "record_argument_coref_min_score": 0.4,
        }
        ace_model = SimpleNamespace(boundary_settings=SimpleNamespace(
            record_argument_coref_match="relaxed",
            record_argument_coref_copy="none",
            record_argument_coref_min_score=0.25,
        ))
        assert infer._argument_coref_settings(ns, ace_model) == ("strict", "canonical", 0.4)




