"""APF mention identity through the real dataset and boundary collator."""

import html
import re
import xml.etree.ElementTree as ET

import pytest

from gliner2.processor import SchemaTransformer
from gliner2.training.negatives import NegativeLabels
from gliner2.training.trainer import ExtractorCollator, ExtractorDataset, apply_schema_dropout
from tests.fixtures.tiny_tokenizer import build_tiny_tokenizer
from tests.test_ace2005_mention_filter import _write_ldc_full_pair, parse_apf
from tools.data._split import dumps_record
from tools.train.train import _category_fns, read_transformed


@pytest.fixture
def apf(tmp_path):
    """Dallas is a GPE in the headline and an ORG in the body."""
    path = _write_ldc_full_pair(tmp_path)
    text = html.unescape(re.sub(r"<[^>]+>", "", (tmp_path / "doc.sgm").read_text(encoding="utf-8")))
    tree = ET.parse(path)
    doc = tree.find("document")
    for label, mid, name, start in (
        ("ORG", "D", "Dallas", text.rindex("Dallas")),
        ("PER", "S", "Smith", text.index("Smith")),  # nested inside John Smith
    ):
        entity = ET.SubElement(doc, "entity", TYPE=label)
        mention = ET.SubElement(entity, "entity_mention", ID=mid, TYPE="NAM")
        ET.SubElement(ET.SubElement(mention, "head"), "charseq",
                      START=str(start), END=str(start + len(name) - 1)).text = name
    relation = ET.SubElement(doc, "relation", TYPE="PHYS")
    for head, tail in (("D", "E3-1"), ("E3-1", "D"), ("E1-3", "E3-1"), ("E1-3", "D")):
        pair = ET.SubElement(relation, "relation_mention")
        ET.SubElement(pair, "relation_mention_argument", ROLE="Arg-2", REFID=tail)
        ET.SubElement(pair, "relation_mention_argument", ROLE="Arg-1", REFID=head)
    tree.write(path, encoding="utf-8")
    return path


def test_only_merged_offset_documents_add_mention_targets(apf):
    for offsets, merged in ((False, False), (True, False), (False, True)):
        record = parse_apf(apf, offsets=offsets, merge_event_mentions=merged)
        assert "_entity_mentions" not in record and "_relation_mentions" not in record
        assert [r["PHYS"] for r in record["output"]["relations"] if "PHYS" in r] == [
            {"head": "Smith", "tail": "Dallas"}
        ]


@pytest.mark.parametrize("coref,validate,pair_mode", [(False, False, "nearest"), (True, True, "all")])
def test_document_training_uses_annotated_occurrences(apf, tmp_path, coref, validate, pair_mode):
    raw = parse_apf(apf, offsets=True, merge_event_mentions=True)
    path = tmp_path / "ace.train.jsonl"
    path.write_text(dumps_record(raw) + "\n", encoding="utf-8")
    fns = _category_fns({
        "entities": {"map": {"GPE": "Region"}},
        "relations": {"map": {"PHYS": "near", "ORG-AFF": None}},
    })
    records = read_transformed([str(path)], fns, set())
    record = records[0]
    assert [(m["label"], m["start"], m["end"]) for m in record["_entity_mentions"]
            if m["text"] == "Dallas"] == [("Region", 31, 37), ("ORG", 72, 78)]
    assert [(m["label"], m["head"]["start"], m["tail"]["start"])
            for m in record["_relation_mentions"]] == [
        ("near", 72, 31), ("near", 31, 72), ("near", 121, 31), ("near", 121, 72)
    ]
    assert record["output"]["relations"] == [
        {"near": {"head": "Dallas", "tail": "Dallas"}},
        {"near": {"head": "Smith", "tail": "Dallas"}},
    ]
    negatives = NegativeLabels({"ace": {
        "annotates": {"entities": True}, "entities": ["PER", "Region", "ORG", "FAC", "LOC"],
        "events": ["Contact.Meet", "Conflict.Attack"], "relations": ["near"],
    }}, {"entities": 1})
    dataset = ExtractorDataset(records, shuffle=False, use_coref_clusters=coref,
                               validate=validate, negatives=negatives)
    processor = SchemaTransformer(tokenizer=build_tiny_tokenizer())
    apply_schema_dropout(processor.sampling_config, False)
    processor.sampling_config.swap_head_tail_prob = 1.0
    collate = ExtractorCollator(processor, architecture="boundary", event_records=True,
                                relation_gold_pairs=pair_mode)
    batch = collate([dataset[0]])
    targets = batch.targets
    mentions = {
        (q.task_name, q.role_name): targets.mention_pairs[0, i][targets.mention_mask[0, i]].tolist()
        for i, q in enumerate(batch.query_layouts[0].queries)
    }
    assert mentions["entities", "Region"] == [[7, 8], [23, 24]]
    assert mentions["entities", "ORG"] == [[0, 3], [12, 16], [17, 18]]
    assert mentions["entities", "LOC"] == []
    assert [8, 10] in mentions["entities", "PER"] and [9, 10] in mentions["entities", "PER"]
    assert mentions["near", "head"] == [[17, 18], [7, 8], [29, 30]]
    assert mentions["near", "tail"] == [[7, 8], [17, 18]]
    pairs, mask = targets.edge_targets[:2]
    assert pairs[mask].tolist() == [
        [17, 18, 7, 8], [7, 8, 17, 18], [29, 30, 7, 8], [29, 30, 17, 18],
    ]
