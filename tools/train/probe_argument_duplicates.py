"""Compare repeated-argument policies on saved validation predictions, without changing inference.

    uv run python -m tools.train.probe_argument_duplicates validation_predictions.jsonl

Use infer.py rows with gold offsets, predicted spans and confidences. Each event keeps
its own arguments. Neither treatment sees gold, even when equal strings denote different
entities. Lost exact matches are counted separately from removed false positives.
"""
import argparse
import json
from collections import Counter

from gliner2.training.eval_metrics import (
    _gold_offset_bindings, _pred_offset_bindings, _pred_event_argument_set, score_predictions,
)


def suppress(pred, policy):
    """Keep one occurrence per (role, verbatim text) within each predicted event."""
    def reduce_event(event):
        best = {}
        for arg in event.get("arguments", []):
            entity = arg["entity"]
            key = arg["role"], entity["text"]
            rank = (entity["confidence"] if policy == "confidence" else 0, -entity["start"])
            if key not in best or rank > best[key][0]:
                best[key] = rank, arg
        return dict(event, arguments=[arg for _, arg in best.values()])

    events = {name: [reduce_event(event) for event in group]
              for name, group in pred.get("event_extraction", {}).items()}
    return dict(pred, event_extraction=events)


def measure(golds, preds):
    """Use identical offset-eligible documents for all scores and all policies."""
    if len(golds) != len(preds):
        raise ValueError("Different numbers of gold and prediction documents")
    pairs = [(g, p) for g, p in zip(golds, preds)
             if ("events" in g or p.get("event_extraction")) and _gold_offset_bindings(g) is not None]
    if not pairs:
        raise ValueError("No documents with complete gold offsets")
    refs, original = zip(*pairs)
    report = {"documents": len(refs), "skipped": len(golds) - len(refs)}
    for policy in ("unchanged", "earliest", "confidence"):
        arm = original if policy == "unchanged" else [suppress(p, policy) for p in original]
        counts = Counter()
        for gold, before, after in zip(refs, original, arm):
            old, missing = _pred_offset_bindings(before)
            if missing:
                raise ValueError("Predicted trigger and argument offsets required")
            if any("confidence" not in arg["entity"] for group in before.get("event_extraction", {}).values()
                   for event in group for arg in event.get("arguments", [])):
                raise ValueError("Predicted argument confidences required")
            new, _ = _pred_offset_bindings(after)
            if not new <= old or _pred_event_argument_set(before) != _pred_event_argument_set(after):
                raise ValueError("Suppression changed a surface binding or added an occurrence")
            removed = old - new
            correct = removed & _gold_offset_bindings(gold)
            counts.update(changed_documents=bool(removed), lost_exact=len(correct),
                          removed_false_positives=len(removed - correct))
        if policy != "unchanged" and not counts["changed_documents"]:
            raise ValueError("No duplicate occurrences suppressed")
        scores = score_predictions(refs, arm, report=False)
        report[policy] = {
            **counts,
            **{key: scores[f"eval_event_argument_{key}"] for key in (
                "strict_micro_f1", "offset_micro_precision", "offset_micro_recall",
                "offset_micro_f1", "coref_micro_f1", "coref_alternative_matches",
            )},
        }
    return report


def main():
    from tools.train.score_predictions import gold_key, prepare, read_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation_predictions")
    rows = read_rows(parser.parse_args().validation_predictions)
    records, dropped = prepare(rows, gold_key(rows, "auto"))
    report = measure([r["output"] for r in records], [r["pred"] for r in records])
    print(json.dumps({"input": dropped, **report}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
