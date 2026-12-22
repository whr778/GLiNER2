"""Offset-anchored event gold (TODO #26): `{text, start, end}` marks ONE occurrence; windows keep and re-base it."""
import random

import pytest

from gliner2.training.chunking import _filter_events
from gliner2.training.eval_metrics import compute_metrics, score_predictions
from gliner2.training.trainer import ExtractorCollator
from tests.models.boundary.test_record_head_pipeline import _build_tiny_records_model

TEXT = "Police said the bomb killed Ahmed in Kabul . Kabul police were slow ."


def span(text, start):
    return {"text": text, "start": start, "end": start + len(text)}


def _meeting(trigger, person):
    return {"event_type": "Meeting", "triggers": [trigger],
            "arguments": [{"role": "person", "entity": person}]}


def test_offset_f1_distinguishes_repeated_triggers_and_arguments():
    first, second = span("met", 0), span("met", 8)
    ann, bob = span("Ann", 4), span("Bob", 12)
    gold = {"events": [_meeting(first, ann), _meeting(second, bob)]}
    swapped = [_meeting(first, bob), _meeting(second, ann)]
    for events, expected in [(gold["events"], 1.0), (swapped, 0.0)]:
        pred = {"event_extraction": {"Meeting": events}}
        m = score_predictions([gold], [pred], report=False)
        assert m["eval_event_argument_strict_micro_f1"] == 1.0
        assert m["eval_overall_strict_micro_f1"] == 1.0
        assert m["eval_overall_strict_head_count"] == 3
        assert m["eval_event_argument_offset_micro_f1"] == expected
    pred = {"event_extraction": {"Meeting": [_meeting(first, span("Ann", 12))]}}
    m = score_predictions([{"events": [gold["events"][0]]}], [pred], report=False)
    assert m["eval_event_argument_offset_micro_f1"] == 0.0


def test_offset_f1_skips_partial_gold_but_charges_unanchored_predictions():
    event = _meeting(span("met", 0), span("Ann", 4))
    partial = _meeting(span("met", 8), "Bob")
    mixed = {"events": [event, partial]}
    pred = {"event_extraction": {"Meeting": [event, partial]}}
    skipped = score_predictions([mixed], [pred], report=False)
    assert "eval_event_argument_offset_micro_f1" not in skipped
    assert "eval_event_argument_coref_micro_f1" not in skipped
    m = score_predictions([mixed, {"events": [event]}], [pred, pred], report=False)
    assert m["eval_event_argument_offset_documents"] == 1
    assert m["eval_event_argument_offset_skipped_documents"] == 1
    assert m["eval_event_argument_offset_missing_predictions"] == 1
    assert m["eval_event_argument_offset_support"] == 1
    assert m["eval_event_argument_offset_micro_precision"] == 0.5
    assert m["eval_event_argument_offset_micro_recall"] == 1.0
    assert m["eval_event_argument_coref_micro_precision"] == 0.5
    assert m["eval_event_argument_coref_cluster_documents"] == 0


def test_coref_credit_preserves_exact_matches_and_charges_surplus_mentions():
    trigger = span("met", 0)
    ann, she, her = span("Ann", 4), span("she", 12), span("her", 19)
    gold = {"events": [_meeting(trigger, ann)], "_coref_clusters": [[ann, she, her]]}
    pred = {"event_extraction": {"Meeting": [_meeting(trigger, x) for x in (she, her)]}}
    m = score_predictions([gold], [pred], report=False)
    assert m["eval_event_argument_coref_alternative_matches"] == 1
    assert m["eval_event_argument_coref_micro_f1"] == pytest.approx(2 / 3)
    assert m["eval_event_argument_offset_micro_f1"] == 0
    assert m["eval_event_argument_strict_micro_f1"] == 0
    assert m["eval_overall_strict_head_count"] == 3
    gold["events"].append(_meeting(trigger, she))
    m = score_predictions([gold], [pred], report=False)
    assert m["eval_event_argument_coref_micro_f1"] == 1
    assert m["eval_event_argument_coref_support"] == 2
    assert m["eval_event_argument_coref_alternative_matches"] == 1


def test_coref_credit_requires_unique_gold_membership_and_the_same_role_type_and_trigger():
    ann, she, bob = span("Ann", 4), span("she", 12), span("Bob", 21)
    trigger = span("met", 0)
    gold = {"events": [_meeting(trigger, ann)], "_coref_clusters": [[ann, she]]}
    for case in ("trigger", "role", "type", "ambiguous", "predicted_only"):
        event = _meeting(span("met", 8) if case == "trigger" else trigger, she)
        if case == "role":
            event["arguments"][0]["role"] = "other"
        name = "Other" if case == "type" else "Meeting"
        pred = {"event_extraction": {name: [event]}, "coref_clusters": [[ann, she]]}
        clusters = {"ambiguous": [[ann, she], [she, bob]], "predicted_only": []}
        ref = dict(gold, _coref_clusters=clusters.get(case, gold["_coref_clusters"]))
        m = score_predictions([ref], [pred], report=False)
        assert m["eval_event_argument_coref_micro_f1"] == 0, case


@pytest.mark.parametrize("chunk_size", [None, 512])
def test_offset_evaluation_requests_spans(chunk_size):
    event = _meeting(span("met", 0), span("Ann", 4))

    class Model:
        def batch_extract(self, texts, schemas, *, include_spans, **kwargs):
            assert include_spans
            return [{"event_extraction": {"Meeting": [event]}}]

        batch_extract_long = batch_extract

    metrics = compute_metrics(Model(), [("met Ann", {"events": [event]})],
                              chunk_size=chunk_size, report=False)
    assert metrics["eval_event_argument_offset_micro_f1"] == 1.0


def _place_fields(gold, text=TEXT):
    import gliner2.processing.boundary_preprocessing as BP
    captured = []
    original = BP._build_sample_records
    BP._build_sample_records = lambda *a, **k: (captured.append(original(*a, **k)) or captured[-1])
    try:
        model = _build_tiny_records_model()
        coll = ExtractorCollator(model.processor, is_training=True, architecture="boundary", max_gold_per_query=64,
                                 on_capacity_exceeded="raise", error_policy="raise", event_records=True)
        random.seed(0)
        out = coll([(text, gold)])
    finally:
        BP._build_sample_records = original
    toks = out.text_tokens[0]
    return {
        f.query_id: [((s, e), " ".join(toks[s:e])) for v in f.values for (s, e) in v]
        for f in captured[0][0].fields
    }


def _place_values(gold, text=TEXT):
    return {qid: [surface for _, surface in spans] for qid, spans in _place_fields(gold, text).items()}


def test_offset_argument_marks_one_occurrence_string_marks_nearest():
    """String gold used to mark EVERY occurrence (supervision inflation, TODO #26);
    it now marks the occurrence nearest the trigger, as the event-span builder
    documents. Offset gold always marked one."""
    strings = {"events": [{"event_type": "Attack", "triggers": ["killed"], "arguments": [{"role": "Place", "entity": "Kabul"}]}]}
    offsets = {"events": [{"event_type": "Attack", "triggers": [span("killed", TEXT.index("killed"))],
                           "arguments": [{"role": "Place", "entity": span("Kabul", TEXT.index("Kabul"))}]}]}
    assert sorted(map(len, _place_values(strings).values())) == [1, 1]   # trigger x1, nearest "Kabul" x1
    assert sorted(map(len, _place_values(offsets).values())) == [1, 1]


def test_repeated_string_trigger_marks_the_occurrence_nearest_a_unique_argument():
    text = "Ann killed Bob . later Carol killed Dave ."
    gold = {"events": [{"event_type": "Attack", "triggers": ["killed"],
                        "arguments": [{"role": "person", "entity": "Carol"}]}]}
    fields = _place_fields(gold, text)
    assert fields[0] == [((6, 7), "killed")], "Carol is unique, so the later killed is the gold trigger"
    assert fields[1] == [((5, 6), "carol")]


def test_repeated_string_trigger_without_a_unique_argument_keeps_the_first_match():
    from gliner2.processor import event_trigger_first_match_count

    text = "killed once . killed twice ."
    gold = {"events": [{"event_type": "Attack", "triggers": ["killed"], "arguments": []}]}
    before = event_trigger_first_match_count()
    fields = _place_fields(gold, text)
    assert fields[0] == [((0, 1), "killed")]
    assert event_trigger_first_match_count() == before + 1


def test_two_listed_string_triggers_each_keep_one_span():
    text = "competition today . contest now . competition later . contest again ."
    gold = {"events": [{"event_type": "Compete",
                        "triggers": ["competition", "contest"],
                        "arguments": [{"role": "Place", "entity": "today"}]}]}
    fields = _place_fields(gold, text)
    assert [surface for _, surface in fields[0]] == ["competition", "contest"]
    assert [pos for pos, _ in fields[0]] == [(0, 1), (3, 4)]


def test_offset_trigger_still_names_the_later_occurrence():
    text = "Ann killed Bob . later Carol killed Dave ."
    start = text.rindex("killed")
    gold = {"events": [{"event_type": "Attack", "triggers": [span("killed", start)],
                        "arguments": [{"role": "person", "entity": "Carol"}]}]}
    fields = _place_fields(gold, text)
    assert fields[0] == [((6, 7), "killed")]


def test_windows_keep_and_rebase_offset_gold_inside_and_drop_it_outside():
    doc = "aaa bbb killed Kabul ccc ddd"
    ev = [{"event_type": "Attack", "triggers": [span("killed", 8)], "arguments": [{"role": "Place", "entity": span("Kabul", 15)}]}]
    inside = _filter_events(ev, doc[4:], c_start=4, c_end=len(doc))
    assert inside[0]["triggers"] == [span("killed", 4)] and inside[0]["arguments"][0]["entity"] == span("Kabul", 11)
    assert doc[4:][4:10] == "killed"
    assert _filter_events(ev, doc[:12], c_start=0, c_end=12) == []          # trigger crosses the window edge


def test_string_gold_windowing_is_unchanged():
    ev = [{"event_type": "Attack", "triggers": ["killed"], "arguments": [{"role": "Place", "entity": "Kabul"}]}]
    assert _filter_events(ev, "x killed Kabul y") == [{"event_type": "Attack", "triggers": ["killed"],
                                                      "arguments": [{"role": "Place", "entity": "Kabul"}]}]


def test_a_wrong_offset_drops_the_whole_record_under_skip():
    """Why converters must gate every span: one bad offset silently loses the record (kept_indices shows it)."""
    model = _build_tiny_records_model()
    coll = ExtractorCollator(model.processor, is_training=True, architecture="boundary", max_gold_per_query=64,
                             on_capacity_exceeded="raise", error_policy="skip", event_records=True)
    good = {"events": [{"event_type": "Die", "triggers": [span("killed", TEXT.index("killed"))]}]}
    bad = {"events": [{"event_type": "Die", "triggers": [{"text": "killed", "start": 1, "end": 7}]}]}
    random.seed(0)
    assert coll([(TEXT, good), (TEXT, bad)]).kept_indices == [0]
