"""An argument span records the coreference cluster it matches (strict or relaxed), and the link score can fail."""
from gliner2.inference.argument_coref import attach_argument_clusters, score_argument_clusters
from gliner2.training import eval_metrics as M


def _sp(text, start):
    return {"text": text, "start": start, "end": start + len(text)}


def _pred(span=_sp("Paul", 0), clusters=None):
    return {
        "event_extraction": {"Leave": [{
            "triggers": [_sp("left", 10)],
            "arguments": [{"role": "Person", "entity": span}],
        }]},
        "coref_clusters": clusters if clusters is not None else [[_sp("Paul", 0), _sp("he", 5)]],
    }


def _gold():
    return {
        "events": [{"event_type": "Leave", "triggers": ["left"],
                    "arguments": [{"role": "Person", "entity": "Paul"}]}],
        "coref_clusters": [[_sp("Paul", 0), _sp("he", 5)]],
    }


def test_one_exact_span_writes_the_cluster_index_and_copies_the_other_mentions():
    pred = _pred()
    counts = attach_argument_clusters(pred)
    args = pred["event_extraction"]["Leave"][0]["arguments"]
    assert [(a["entity"]["text"], a["coref_cluster"]) for a in args] == [("Paul", 0), ("he", 0)]
    assert counts == {"linked": 1, "ambiguous": 0, "none": 0}
    attach_argument_clusters(pred)
    args = pred["event_extraction"]["Leave"][0]["arguments"]
    assert [(a["entity"]["text"], a["coref_cluster"]) for a in args] == [("Paul", 0), ("he", 0)]


def test_a_span_in_two_clusters_writes_nothing():
    paul = _sp("Paul", 0)
    pred = _pred(paul, [[paul, _sp("he", 5)], [paul, _sp("him", 20)]])
    counts = attach_argument_clusters(pred)
    args = pred["event_extraction"]["Leave"][0]["arguments"]
    assert "coref_cluster" not in args[0]
    assert len(args) == 1
    assert counts["ambiguous"] == 1 and counts["linked"] == 0


def test_no_shared_span_is_none():
    pred = _pred(_sp("Mary", 30))
    counts = attach_argument_clusters(pred)
    assert "coref_cluster" not in pred["event_extraction"]["Leave"][0]["arguments"][0]
    assert counts["none"] == 1


def test_missing_clusters_empty_clusters_and_a_string_entity_do_not_raise():
    missing = _pred()
    del missing["coref_clusters"]
    assert attach_argument_clusters(missing)["none"] == 1
    assert "coref_cluster" not in missing["event_extraction"]["Leave"][0]["arguments"][0]
    empty = _pred(clusters=[])
    assert attach_argument_clusters(empty)["none"] == 1
    string_arg = _pred()
    string_arg["event_extraction"]["Leave"][0]["arguments"][0]["entity"] = "Paul"
    assert attach_argument_clusters(string_arg)["none"] == 1
    assert "coref_cluster" not in string_arg["event_extraction"]["Leave"][0]["arguments"][0]


def test_the_copied_mention_is_an_argument_of_the_same_role():
    pred = _pred()
    before = M._pred_event_argument_set(pred)
    attach_argument_clusters(pred)
    after = M._pred_event_argument_set(pred)
    assert before < after
    assert any(item[2] == "he" for item in after)


def test_score_is_strict_micro_f1_when_gold_clusters_exist():
    pred = _pred()
    metrics = score_argument_clusters([_gold()], [pred])
    assert metrics["eval_argument_cluster_link_strict_micro_f1"] == 1.0
    assert metrics["eval_argument_cluster_link_strict_micro_precision"] == 1.0
    assert metrics["eval_argument_cluster_link_strict_micro_recall"] == 1.0
    assert metrics["eval_argument_cluster_link_relaxed_micro_f1"] == 1.0
    assert metrics["eval_argument_cluster_link_support"] == 2
    assert metrics["eval_argument_cluster_link_gold_documents"] == 1
    args = pred["event_extraction"]["Leave"][0]["arguments"]
    assert [(a["entity"]["text"], a["coref_cluster"]) for a in args] == [("Paul", 0), ("he", 0)]


def test_a_miss_scores_zero_recall():
    pred = _pred()
    del pred["coref_clusters"]
    metrics = score_argument_clusters([_gold()], [pred])
    assert metrics["eval_argument_cluster_link_strict_micro_recall"] == 0.0
    assert metrics["eval_argument_cluster_link_strict_micro_f1"] == 0.0
    assert metrics["eval_argument_cluster_link_relaxed_micro_recall"] == 0.0
    assert metrics["eval_argument_cluster_link_relaxed_micro_f1"] == 0.0
    assert metrics["eval_argument_cluster_link_support"] == 2


def test_a_copied_mention_outside_the_gold_cluster_is_a_false_positive():
    gold = _gold()
    gold["coref_clusters"] = [[_sp("Paul", 0), _sp("Mary", 30)]]
    metrics = score_argument_clusters([gold], [_pred()])
    assert metrics["eval_argument_cluster_link_strict_micro_precision"] == 0.5
    assert metrics["eval_argument_cluster_link_strict_micro_recall"] == 0.5
    assert metrics["eval_argument_cluster_link_strict_micro_f1"] == 0.5
    assert metrics["eval_argument_cluster_link_support"] == 2


def test_every_document_without_clusters_omits_f1():
    gold = {"events": _gold()["events"]}
    metrics = score_argument_clusters([gold], [_pred()])
    assert "eval_argument_cluster_link_strict_micro_f1" not in metrics
    assert "eval_argument_cluster_link_relaxed_micro_f1" not in metrics
    assert metrics["eval_argument_cluster_link_gold_documents"] == 0
    assert metrics["eval_argument_cluster_link_ungraded_documents"] == 1
    assert metrics["eval_argument_cluster_link_support"] == 0


def test_relaxed_match_links_overlapping_span_when_unambiguous_and_refuses_when_ambiguous():
    # "President Paul" (0..14) overlaps cluster mention "Paul" (10..14)
    clusters = [[_sp("Paul", 10), _sp("he", 25)]]
    pred_strict = _pred(_sp("President Paul", 0), clusters)
    assert attach_argument_clusters(pred_strict, match_mode="strict") == {"linked": 0, "ambiguous": 0, "none": 1}

    pred_rel = _pred(_sp("President Paul", 0), clusters)
    counts = attach_argument_clusters(pred_rel, match_mode="relaxed")
    assert counts == {"linked": 1, "ambiguous": 0, "none": 0}
    args = pred_rel["event_extraction"]["Leave"][0]["arguments"]
    assert args[0]["coref_cluster"] == 0 and args[0]["coref_match"] == "relaxed"
    assert [a["entity"]["text"] for a in args] == ["President Paul", "Paul", "he"]

    # Ambiguous overlap ("Paul and Mary" overlapping two clusters) must NOT link
    two_clusters = [[_sp("Paul", 0), _sp("he", 25)], [_sp("Mary", 9), _sp("she", 35)]]
    pred_amb = _pred(_sp("Paul and Mary", 0), two_clusters)
    assert attach_argument_clusters(pred_amb, match_mode="relaxed") == {"linked": 0, "ambiguous": 1, "none": 0}
    assert "coref_cluster" not in pred_amb["event_extraction"]["Leave"][0]["arguments"][0]


def test_copy_modes_canonical_gated_and_none():
    clusters = [[_sp("James Whitey Bulger", 0), _sp("Bulger", 25), _sp("he", 40), _sp("him", 60)]]
    # 1. copy_mode="canonical" on pronoun "he" copies only "James Whitey Bulger"
    pred_can = _pred(_sp("he", 40), clusters)
    attach_argument_clusters(pred_can, copy_mode="canonical")
    args_can = pred_can["event_extraction"]["Leave"][0]["arguments"]
    assert [a["entity"]["text"] for a in args_can] == ["he", "James Whitey Bulger"]

    # On non-pronoun "Bulger", copy_mode="canonical" does not flood with pronouns
    pred_nonpro = _pred(_sp("Bulger", 25), clusters)
    attach_argument_clusters(pred_nonpro, copy_mode="canonical")
    args_nonpro = pred_nonpro["event_extraction"]["Leave"][0]["arguments"]
    assert [a["entity"]["text"] for a in args_nonpro] == ["Bulger"]

    # 2. copy_mode="gated" copies only members meeting min_member_score
    pred_gated = _pred(_sp("he", 40), clusters)
    trig_sp = (10, 14)
    role_scores = {
        ("Leave", trig_sp, "Person", (0, 19)): 0.45,
        ("Leave", trig_sp, "Person", (25, 31)): 0.20,
        ("Leave", trig_sp, "Person", (60, 63)): 0.02,
    }
    attach_argument_clusters(
        pred_gated, copy_mode="gated", min_member_score=0.30, role_scores=role_scores
    )
    args_gated = pred_gated["event_extraction"]["Leave"][0]["arguments"]
    assert [a["entity"]["text"] for a in args_gated] == ["he", "James Whitey Bulger"]

    # 3. copy_mode="none" tags coref_cluster without copying
    pred_none = _pred(_sp("he", 40), clusters)
    attach_argument_clusters(pred_none, copy_mode="none")
    args_none = pred_none["event_extraction"]["Leave"][0]["arguments"]
    assert len(args_none) == 1 and args_none[0]["coref_cluster"] == 0


def test_cluster_identity_scores_the_span_set_and_leaves_event_argument_alone():
    from gliner2.inference.argument_coref import score_argument_cluster_identity

    gold = _gold()
    paul = _sp("Paul", 0)
    right = _pred(paul)
    right["event_extraction"]["Leave"][0]["arguments"][0]["coref_cluster"] = 0
    hit = score_argument_cluster_identity([gold], [right])
    assert hit["eval_argument_mention_cluster_strict_micro_f1"] == 1.0
    assert hit["eval_argument_mention_cluster_support"] == 1

    wrong = _pred(paul, clusters=[[paul, _sp("other", 20)]])
    wrong["event_extraction"]["Leave"][0]["arguments"][0]["coref_cluster"] = 0
    miss = score_argument_cluster_identity([gold], [wrong])
    assert miss["eval_argument_mention_cluster_strict_micro_f1"] == 0.0
    assert 0.0 < miss["eval_argument_mention_cluster_b3_f1"] < 1.0

    # Empty coref_clusters list is graded (not skipped); missing key is skipped.
    empty_pred = _pred(paul, clusters=[])
    graded_empty = score_argument_cluster_identity([gold], [empty_pred])
    assert graded_empty["eval_argument_mention_cluster_graded_documents"] == 1
    assert graded_empty["eval_argument_mention_cluster_skipped_documents"] == 0
    assert graded_empty["eval_argument_mention_cluster_strict_micro_f1"] == 0.0

    no_key_pred = _pred(paul)
    no_key_pred.pop("coref_clusters", None)
    skipped = score_argument_cluster_identity([gold], [no_key_pred])
    assert "eval_argument_mention_cluster_strict_micro_f1" not in skipped
    assert skipped["eval_argument_mention_cluster_skipped_documents"] == 1

    # Non-coref gold documents return {} (no zero-valued keys).
    assert score_argument_cluster_identity([{"events": gold["events"]}], [right]) == {}

    # Surface fallback when include_spans=False (entity is a bare string).
    no_span_pred = {
        "event_extraction": {"Leave": [{"triggers": ["left"], "arguments": [{"role": "Person", "entity": "Paul", "coref_cluster": 0}]}]},
        "coref_clusters": [[_sp("Paul", 0), _sp("he", 5)]],
    }
    no_span_hit = score_argument_cluster_identity([gold], [no_span_pred])
    assert no_span_hit["eval_argument_mention_cluster_strict_micro_f1"] == 1.0
    assert no_span_hit["eval_argument_mention_cluster_b3_f1"] == 1.0

    # Multi-instance trigger separation: wrong trigger cannot claim another trigger's TP.
    multi_gold = {
        "events": [
            {"event_type": "Leave", "triggers": [_sp("left", 10)], "arguments": [{"role": "Person", "entity": _sp("Paul", 0)}]},
            {"event_type": "Leave", "triggers": [_sp("fled", 30)], "arguments": [{"role": "Person", "entity": _sp("Paul", 0)}]},
        ],
        "coref_clusters": [[_sp("Paul", 0), _sp("he", 5)]],
    }
    single_trig_pred = {
        "event_extraction": {
            "Leave": [
                {"triggers": [_sp("left", 10)], "arguments": [{"role": "Person", "entity": _sp("Paul", 0), "coref_cluster": 0}]},
            ]
        },
        "coref_clusters": [[_sp("Paul", 0), _sp("he", 5)]],
    }
    multi_score = score_argument_cluster_identity([multi_gold], [single_trig_pred])
    assert multi_score["eval_argument_mention_cluster_tp"] == 1
    assert multi_score["eval_argument_mention_cluster_fn"] == 1

    # In-pool B3 restricts gold cluster to spans present in candidate_pools.
    in_pool = score_argument_cluster_identity(
        [gold], [wrong], candidate_pools=[{(0, 4)}]
    )
    assert in_pool["eval_argument_mention_cluster_in_pool_b3_f1"] == 1.0

    wrong["entities"] = {"person": ["Paul"]}
    scored = M.score_predictions([dict(gold, entities={"person": ["Paul"]})], [wrong], report=False)
    assert scored["eval_event_argument_strict_micro_f1"] == 1.0
    assert scored["eval_argument_mention_cluster_strict_micro_f1"] == 0.0


def test_dedupe_keeps_the_higher_score_and_pool_rescues_unfilled_role_cluster():
    from gliner2.inference.argument_coref import (
        attach_argument_clusters,
        dedupe_cluster_arguments,
        pool_cluster_logits,
    )

    # Dedupe ranks by role_scores even when include_confidence=False.
    pred = _pred()
    pred["event_extraction"]["Leave"][0]["arguments"] = [
        {"role": "Person", "entity": _sp("Paul", 0), "coref_cluster": 0},
        {"role": "Person", "entity": _sp("he", 5), "coref_cluster": 0},
    ]
    rs = {("Leave", (10, 14), "Person", (0, 4)): 0.4, ("Leave", (10, 14), "Person", (5, 7)): 0.9}
    assert dedupe_cluster_arguments(pred, role_scores=rs) == 1
    assert [a["entity"]["text"] for a in pred["event_extraction"]["Leave"][0]["arguments"]] == ["he"]

    # Pool rescues at most ONE member when unfilled, without leaking confidence or private keys.
    unfilled = {
        "event_extraction": {"Leave": [{"triggers": [_sp("left", 10)], "arguments": []}]},
        "coref_clusters": [[_sp("Paul", 0), _sp("he", 5)]],
    }
    scores = {
        ("Leave", (10, 14), "Person", (0, 4)): 0.25,
        ("Leave", (10, 14), "Person", (5, 7)): 0.20,
    }
    assert pool_cluster_logits(unfilled, scores, 0.35, method="noisy_or", include_confidence=False) == 1
    args = unfilled["event_extraction"]["Leave"][0]["arguments"]
    assert len(args) == 1
    assert args[0]["entity"]["text"] == "Paul"
    assert "confidence" not in args[0]["entity"]
    assert "_pooled_from_cluster" not in args[0]
    # Second call does not double-emit (cluster already fills role).
    assert pool_cluster_logits(unfilled, scores, 0.35, method="noisy_or") == 0

    # Pool does NOT fire when a member already cleared field_threshold.
    already_high = {
        "event_extraction": {"Leave": [{"triggers": [_sp("left", 10)], "arguments": []}]},
        "coref_clusters": [[_sp("Paul", 0), _sp("he", 5)]],
    }
    assert pool_cluster_logits(already_high, {
        ("Leave", (10, 14), "Person", (0, 4)): 0.5,
        ("Leave", (10, 14), "Person", (5, 7)): 0.2,
    }, 0.4, method="logsumexp") == 0

    # Alternative 3: non-destructive canonical_mention metadata (including pronoun-only clusters).
    canon_pred = _pred(_sp("he", 5))
    attach_argument_clusters(canon_pred, copy_mode="none", include_canonical=True)
    c_args = canon_pred["event_extraction"]["Leave"][0]["arguments"]
    assert len(c_args) == 1
    assert c_args[0]["canonical_mention"] == {"text": "Paul", "start": 0, "end": 4}
    # Pronoun-only cluster must not crash and must not attach canonical_mention.
    pro_only = _pred(_sp("he", 5), clusters=[[_sp("he", 5), _sp("him", 12)]])
    attach_argument_clusters(pro_only, copy_mode="none", include_canonical=True)
    assert "canonical_mention" not in pro_only["event_extraction"]["Leave"][0]["arguments"][0]
    # Idempotent on second call.
    attach_argument_clusters(canon_pred, copy_mode="none", include_canonical=False)
    assert "canonical_mention" not in c_args[0]


def test_repeated_trigger_word_matches_spans_and_triggerless_args_are_ungraded():
    """WikiEvents/CASIE/CMNEE reuse trigger words. Spans keep the events apart.

    A prediction whose trigger span is the second event must not take the first
    event's true positive. String-only triggers (RAMS, DuEE, WikiEvents dev)
    align by span order. An event with no trigger is ungraded, not dropped.
    """
    from gliner2.inference.argument_coref import score_argument_cluster_identity

    paul = _sp("Paul", 0)
    mary = _sp("Mary", 20)
    gold = {
        "events": [
            {"event_type": "Life.Die", "triggers": [_sp("killed", 10)],
             "arguments": [{"role": "Victim", "entity": paul}]},
            {"event_type": "Life.Die", "triggers": [_sp("killed", 40)],
             "arguments": [{"role": "Victim", "entity": mary}]},
        ],
        "coref_clusters": [[paul, _sp("he", 8)], [mary, _sp("she", 30)]],
    }
    # Paul's cluster is attached to the second trigger. The first event is a miss.
    swapped = {
        "event_extraction": {"Life.Die": [
            {"triggers": [_sp("killed", 40)], "arguments": [
                {"role": "Victim", "entity": paul, "coref_cluster": 0},
            ]},
        ]},
        "coref_clusters": gold["coref_clusters"],
    }
    swapped_score = score_argument_cluster_identity([gold], [swapped])
    assert swapped_score["eval_argument_mention_cluster_tp"] == 0
    assert swapped_score["eval_argument_mention_cluster_fn"] == 2

    # Same span twice (CMNEE): occurrence order, not one overwritten bucket.
    same = {
        "events": [
            {"event_type": "Attack", "triggers": [_sp("hit", 5)],
             "arguments": [{"role": "Target", "entity": paul}]},
            {"event_type": "Attack", "triggers": [_sp("hit", 5)],
             "arguments": [{"role": "Target", "entity": mary}]},
        ],
        "coref_clusters": gold["coref_clusters"],
    }
    same_pred = {
        "event_extraction": {"Attack": [
            {"triggers": [_sp("hit", 5)], "arguments": [
                {"role": "Target", "entity": paul, "coref_cluster": 0},
            ]},
            {"triggers": [_sp("hit", 5)], "arguments": [
                {"role": "Target", "entity": mary, "coref_cluster": 1},
            ]},
        ]},
        "coref_clusters": gold["coref_clusters"],
    }
    same_score = score_argument_cluster_identity([same], [same_pred])
    assert same_score["eval_argument_mention_cluster_tp"] == 2

    # String triggers, predictions listed late-span first, align by span start.
    string_gold = {
        "events": [
            {"event_type": "Life.Die", "triggers": ["killed"],
             "arguments": [{"role": "Victim", "entity": "Paul"}]},
            {"event_type": "Life.Die", "triggers": ["killed"],
             "arguments": [{"role": "Victim", "entity": "Mary"}]},
        ],
        "coref_clusters": gold["coref_clusters"],
    }
    reversed_preds = {
        "event_extraction": {"Life.Die": [
            {"triggers": [_sp("killed", 40)], "arguments": [
                {"role": "Victim", "entity": "Mary", "coref_cluster": 1},
            ]},
            {"triggers": [_sp("killed", 10)], "arguments": [
                {"role": "Victim", "entity": "Paul", "coref_cluster": 0},
            ]},
        ]},
        "coref_clusters": gold["coref_clusters"],
    }
    ordered = score_argument_cluster_identity([string_gold], [reversed_preds])
    assert ordered["eval_argument_mention_cluster_tp"] == 2

    bare = {
        "events": [{"event_type": "Life.Die", "triggers": [],
                    "arguments": [{"role": "Victim", "entity": "Paul"}]}],
        "coref_clusters": [[paul]],
    }
    bare_pred = {"event_extraction": {}, "coref_clusters": []}
    bare_score = score_argument_cluster_identity([bare], [bare_pred])
    assert bare_score["eval_argument_mention_cluster_ungraded"] == 1
    assert "eval_argument_mention_cluster_strict_micro_f1" not in bare_score


def test_multilingual_pronouns_and_proposer_candidate_pruning():
    from gliner2.inference.entity_coref import candidate_mentions, prune_unanchored_clusters

    zh_text = "王明离开了。他去了北京。"
    zh_cands = candidate_mentions(zh_text, multilingual_pronouns=True)
    assert any(c["text"] == "他" for c in zh_cands)
    # Real pronoun before a verb, and the false friends measured on CMNEE/DuEE.
    said = candidate_mentions("王明说他离开了", multilingual_pronouns=True)
    assert any(c["text"] == "他" for c in said)
    friends = candidate_mentions("其他国家应该帮助土耳其，尤其是其中的人。", multilingual_pronouns=True)
    assert [c["text"] for c in friends] == []
    assert any(c["text"] == "他们" for c in candidate_mentions("他们离开", multilingual_pronouns=True))

    ar_text = "غادر علي. هو ذهب."
    ar_cands = candidate_mentions(ar_text, multilingual_pronouns=True)
    assert any(c["text"] == "هو" for c in ar_cands)
    # الهيئة contains هو. The word boundary keeps it out (Wojood).
    assert candidate_mentions("الهيئة الدولية", multilingual_pronouns=True) == []

    from gliner2.inference.argument_coref import _canonical_mention
    assert _canonical_mention([{"text": "他", "start": 0, "end": 1}, {"text": "王明", "start": 2, "end": 4}])[1] == "王明"
    assert _canonical_mention([{"text": "هو", "start": 0, "end": 2}, {"text": "علي", "start": 3, "end": 6}])[1] == "علي"

    en_text = "The suspect fled. The gunman escaped."
    extra = [(0, 11), (18, 28)]
    cands = candidate_mentions(en_text, extra_spans=extra)
    assert [(c["start"], c["end"]) for c in cands] == extra

    clusters = [
        [{"text": "The suspect", "start": 0, "end": 11}, {"text": "The gunman", "start": 18, "end": 28}],
        [{"text": "background", "start": 40, "end": 50}, {"text": "noise", "start": 60, "end": 65}],
    ]
    pruned = prune_unanchored_clusters(clusters, anchor_spans=[(0, 11)])
    assert len(pruned) == 1
    assert pruned[0][0]["text"] == "The suspect"


def test_inference_cluster_context_sees_entities_arguments_and_rescores_with_it():
    """Greedy decode used to build cluster context from pronouns only, and the
    dedupe rescore called ``forward_group`` without that context."""
    import dataclasses
    import torch
    from tests.inference.test_in_engine_entity_coref import _build_tiny_records_model

    model = _build_tiny_records_model()
    model.enable_mention_link()
    model.record_decoder.enable_cluster_context()
    with torch.no_grad():
        model.mention_link.w.weight.zero_()
        model.mention_link.w.bias.fill_(5.0)
    model.boundary_settings = dataclasses.replace(
        model.boundary_settings,
        entity_coref_threshold=0.0,
        event_records=True,
        record_argument_coref_copy="none",
        record_argument_coref_boost=0.0,
        record_argument_coref_emit="best",
        record_argument_coref_pool="off",
    )
    sentinel = {(-1, -1): torch.zeros(model.record_decoder.hidden_size)}
    seen = []
    calls = []
    orig_build = model._build_inference_cluster_context
    orig_forward = model.record_decoder.forward_group

    def build(*args, **kwargs):
        entities = args[8] if len(args) > 8 else kwargs.get("entities")
        events = args[9] if len(args) > 9 else kwargs.get("events")
        seen.append((entities, events))
        return sentinel

    def forward(*args, **kwargs):
        calls.append(kwargs.get("cluster_context", None))
        return orig_forward(*args, **kwargs)

    model._build_inference_cluster_context = build
    model.record_decoder.forward_group = forward
    text = "Alice met Bob. She left."
    schema = {"entities": ["Person"], "events": {"Leave": ["Person"]}}
    model.batch_extract([text], [schema], threshold=0.01, include_spans=True)[0]

    assert seen, "cluster context was not built"
    entities, events = seen[0]
    assert isinstance(entities, list) and entities and "Person" in entities[0]
    assert any(span["text"] == "Alice" for span in entities[0]["Person"])
    assert isinstance(events, dict) and events
    assert any(
        arg["entity"]["text"] == "Alice"
        for evs in events.values() for ev in evs for arg in ev.get("arguments", [])
        if isinstance(arg.get("entity"), dict)
    )
    assert calls[-1] is sentinel
    model._build_inference_cluster_context = orig_build
    model.record_decoder.forward_group = orig_forward


def test_end_to_end_engine_argument_coref_modes_and_span_confidence_flags():
    import dataclasses
    import torch
    from tests.inference.test_in_engine_entity_coref import _build_tiny_records_model

    model = _build_tiny_records_model()
    model.enable_mention_link()
    with torch.no_grad():
        model.mention_link.w.weight.zero_()
        model.mention_link.w.bias.fill_(5.0)
    text = "Alice met Bob. She left."
    schema = {"entities": ["Person"], "events": {"Leave": ["Person"]}}

    for emit, pool, canon, cands in [
        ("best", "off", False, "default"),
        ("all", "noisy_or", False, "default"),
        ("all", "logsumexp", False, "default"),
        ("all", "off", True, "default"),
        ("all", "off", False, "proposer"),
    ]:
        model.boundary_settings = dataclasses.replace(
            model.boundary_settings,
            entity_coref_threshold=0.0,
            record_argument_coref_copy="none",
            record_argument_coref_emit=emit,
            record_argument_coref_pool=pool,
            record_argument_coref_canonical=canon,
            entity_coref_candidates=cands,
        )
        for inc_spans in (False, True):
            for inc_conf in (False, True):
                out = model.batch_extract(
                    [text],
                    [schema],
                    threshold=0.01,
                    include_spans=inc_spans,
                    include_confidence=inc_conf,
                )[0]
                assert "coref_clusters" in out
                for evs in (out.get("event_extraction") or {}).values():
                    for ev in evs:
                        for arg in ev.get("arguments", []):
                            assert "_pooled_from_cluster" not in arg
                            ent = arg.get("entity")
                            if not inc_spans and not inc_conf:
                                assert isinstance(ent, str)
                            elif isinstance(ent, dict):
                                assert ("confidence" in ent) == inc_conf
                                assert ("start" in ent) == inc_spans
