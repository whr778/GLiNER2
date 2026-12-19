"""Score a ``tools/infer.py --output`` predictions file exactly as the blind test scores.

    uv run tools/train/score_predictions.py --predictions test.preds.jsonl --by-language \\
        --out test.scored.json --card

Same scorer (``eval_metrics.score_predictions``, the scoring half of ``compute_metrics``), same
record filter (records with no gold labels are skipped), same exact-duplicate drop, and the same
language buckets (``train.language_groups``). Gold is ``gold_mapped`` when every line carries it
(``infer.py --labels-file``), else ``gold``.

The numbers equal the blind test's only when the predictions were made the same way:
``infer.py --gold-schema``, the checkpoint's own decode settings, on CPU or ``--batch-size 1``
on MPS. The blind test also drops test documents shared with train/val; this file cannot see
those splits, so that drop is the one thing it does not reproduce.

Gold that still carries the office ACE side lists is adapted before the score, the same
way ``infer.py`` adapts a record before it writes ``gold``. ``gold_coref`` supplies the
argument-coref opportunity count the blind test reads off ``_coref_clusters``. It is a
side count and does not enter ``event_argument`` strict micro-F1.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train as T  # noqa: E402
from model_card import CATEGORIES, ONEIE_CRITERIA, _metric  # noqa: E402

from gliner2.inference.entity_coref import PRONOUNS, candidate_mentions  # noqa: E402
from gliner2.inference.label_map import apply_label_map  # noqa: E402
from gliner2.training.eval_metrics import (  # noqa: E402
    _print_micro_report, _schema_from_gold, parse_menu, project_gold, score_predictions)
from gliner2.training.split_hygiene import _record_key  # noqa: E402


def read_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def gold_key(rows: List[Dict[str, Any]], which: str) -> str:
    """``gold_mapped`` when every row has it (auto), else ``gold``; refuse a file that mixes them."""
    if which != "auto":
        return which
    mapped = sum("gold_mapped" in r for r in rows)
    if mapped and mapped != len(rows):
        raise SystemExit(f"[score] {mapped} of {len(rows)} lines carry gold_mapped: one infer.py run per file")
    return "gold_mapped" if mapped else "gold"


def load_menu(path: str, labels_file: str = None) -> Dict[str, Any]:
    """An application menu file, its schema mapped into the gold's spellings when ``labels_file`` is
    given -- the same transform ``infer.py --labels-file`` applied to make ``gold_mapped``."""
    menu = json.loads(Path(path).read_text(encoding="utf-8"))
    if labels_file:
        import yaml
        doc = yaml.safe_load(Path(labels_file).read_text(encoding="utf-8")) or {}
        menu["schema"], _ = apply_label_map(menu["schema"], doc.get("labels", doc), doc.get("style"))
    return menu


def _office():
    """The office ACE adapter."""
    import sys
    data_dir = str(Path(__file__).resolve().parents[1] / "data")
    if data_dir not in sys.path:
        sys.path.insert(0, data_dir)
    from adapt_ace2005_office import adapt_record, is_office_record
    return adapt_record, is_office_record


def _gold_record(row: Dict[str, Any], gold: Dict[str, Any]) -> Tuple[Dict[str, Any], Any, bool]:
    """``(gold, clusters, adapted)``. Office side lists become GLiNER2 spans first."""
    adapt_record, is_office_record = _office()
    record = {"input": row.get("input") or "", "output": gold if isinstance(gold, dict) else {}}
    if row.get("clusters"):
        record["clusters"] = row["clusters"]
    if not is_office_record(record):
        return gold if isinstance(gold, dict) else {}, row.get("gold_coref"), False
    adapted = adapt_record(record)
    return adapted["output"], adapted.get("coref_clusters") or row.get("gold_coref"), True


def _with_coref_opportunities(gold: Dict[str, Any], clusters, text: str) -> Dict[str, Any]:
    """Retain cluster references and opportunity counts without expanding event arguments."""
    if not clusters or not isinstance(gold, dict):
        return gold
    from gliner2.processing.argument_coref import added_argument_mentions
    mentions = added_argument_mentions(gold, clusters, text or "")
    out = dict(gold, _coref_clusters=clusters)
    if mentions:
        out["_argument_coref_opportunities"] = [list(mention) for mention in mentions]
    return out


def prepare(rows: List[Dict[str, Any]], key: str, menu: Dict[str, Any] = None
            ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Records ``{input, output: gold, pred}`` the blind test would score, and what was dropped.

    Under an application ``menu`` the gold is projected onto the menu, and a document with no gold is
    KEPT: it was asked the whole menu, so anything fired on it is a measured false positive.
    ``dropped['adapted']`` is how many rows still carried office ACE side lists."""
    seen, out, dropped = set(), [], {"no_gold": 0, "duplicate": 0, "adapted": 0}
    for r in rows:
        gold, clusters, adapted = _gold_record(r, r.get(key) or {})
        if adapted:
            dropped["adapted"] += 1
        if menu is not None:
            gold = project_gold(gold, menu["schema"])
        elif not _schema_from_gold(gold):
            dropped["no_gold"] += 1
            continue
        gold = _with_coref_opportunities(gold, clusters, r.get("input") or "")
        rec = {"input": r["input"], "output": gold}
        k = _record_key(rec)
        if k in seen:
            dropped["duplicate"] += 1
            continue
        seen.add(k)
        out.append(dict(rec, pred=r.get("output") or {}))
    return out, dropped


def off_menu(records: List[Dict[str, Any]], app: Dict[str, Any] = None) -> int:
    """Records whose prediction names an entity, relation or event type outside the menu they were scored
    under (their own gold, or the application menu): the predictions were made with a different menu."""
    n = 0
    for r in records:
        menu, p = (app["schema"] if app else _schema_from_gold(r["output"])), r["pred"]
        relations = {n for r in menu.get("relations") or [] for n in (r if isinstance(r, dict) else [r])}
        offered = set(menu.get("entities") or {}) | relations | set(menu.get("events") or {})
        named = set(p.get("entities") or {}) | set(p.get("relation_extraction") or {}) | set(p.get("event_extraction") or {})
        n += bool(named - offered)
    return n


def score(records: List[Dict[str, Any]], by_language: bool) -> Dict[str, Any]:
    golds, preds = [r["output"] for r in records], [r["pred"] for r in records]
    metrics = score_predictions(golds, preds, report=False)
    if by_language:
        groups, tiny = T.language_groups(records)
        per_lang = {lang: score_predictions([r["output"] for r in rs], [r["pred"] for r in rs], report=False)
                    for lang, rs in sorted(groups.items())}
        print("\n===== Blind test summary by language =====")
        for lang, m in per_lang.items():
            _print_micro_report(m, label=lang)
        metrics.update(T.by_language_block(per_lang, tiny))
    _print_micro_report(metrics, label="all")
    return metrics


def _pairs(clusters: List[list]) -> set:
    """Co-clustered mention pairs, each mention its (start, end) span."""
    return {tuple(sorted(((a["start"], a["end"]), (b["start"], b["end"]))))
            for c in clusters for i, a in enumerate(c) for b in c[i + 1:]}


def _prf(tp: int, npred: int, ngold: int) -> Dict[str, float]:
    p, r = tp / max(npred, 1), tp / max(ngold, 1)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / max(p + r, 1e-9), 4)}


def _row_gold_coref(row: Dict[str, Any]):
    """Gold coref clusters for one predictions row, adapting office ``clusters`` when needed."""
    if "gold_coref" in row:
        return row["gold_coref"]
    gold = row.get("gold") if isinstance(row.get("gold"), dict) else {}
    _, clusters, adapted = _gold_record(row, gold)
    return clusters if adapted and clusters else None


def coref_scores(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """End-to-end entity coref on rows carrying ``gold_coref``: mention-pair
    P/R/F1 with EXACT spans -- a predicted pair is a hit only when both spans are gold mentions of one gold
    cluster -- over all pairs and over pairs with a pronoun. ``candidate_recall`` is the share of gold
    mentions in multi-mention clusters that were candidates at all (predicted entity span or pronoun):
    the ceiling mention detection puts on recall. Missing predictions are skipped;
    an explicit empty list is graded as zero predicted pairs."""
    tp, npred, ngold = {"all": 0, "pronoun": 0}, {"all": 0, "pronoun": 0}, {"all": 0, "pronoun": 0}
    covered = linked = docs = skipped = empty = 0
    for r in rows:
        gold = _row_gold_coref(r)
        if gold is None:
            continue
        out = r.get("output") or {}
        pred = out.get("coref_clusters")
        if not isinstance(pred, list):
            skipped += 1
            continue
        docs += 1
        empty += not pred
        text = {(m["start"], m["end"]): m["text"].casefold() for c in gold + pred for m in c}
        gp, pp = _pairs(gold), _pairs(pred)
        pron = {q for q in gp | pp if text[q[0]] in PRONOUNS or text[q[1]] in PRONOUNS}
        for k, keep in (("all", gp | pp), ("pronoun", pron)):
            tp[k] += len(gp & pp & keep)
            npred[k] += len(pp & keep)
            ngold[k] += len(gp & keep)
        cands = {(m["start"], m["end"])
                 for m in candidate_mentions(r["input"], out.get("entities") or {}, out.get("event_extraction"))}
        multi = [(m["start"], m["end"]) for c in gold if len(c) > 1 for m in c]
        covered += sum(m in cands for m in multi)
        linked += len(multi)
    counts = {"docs": docs, "skipped_docs": skipped, "empty_docs": empty}
    if not docs:
        return counts
    return {**counts, **{k: _prf(tp[k], npred[k], ngold[k]) for k in tp},
            "candidate_recall": round(covered / max(linked, 1), 4)}


def metrics_table(metrics: Dict[str, Any], title: str) -> str:
    """The blind test's metrics as a plain table: micro P / R / F1 (strict -> relaxed), support, and the
    OneIE criteria. No model-card prose: the card describes how ITS numbers were made, not this file's."""
    rows = [f"### {title}", "", "| Metric | Precision | Recall | F1 | Support |", "|---|--:|--:|--:|--:|"]
    for c in (c for c in CATEGORIES if _metric(metrics, c, "strict", "f1") is not None):
        def cell(m):
            s, r = _metric(metrics, c, "strict", m), _metric(metrics, c, "relaxed", m)
            return f"{s:.3f} -> {r:.3f}" if r is not None else f"{s:.3f}"
        rows.append(f"| {c} (strict -> relaxed) | {cell('precision')} | {cell('recall')} | {cell('f1')} | "
                    f"{metrics.get(f'eval_{c}_strict_support', '-')} |")
    for key, label, _ in ONEIE_CRITERIA:
        g = lambda m: metrics.get(f"eval_{key}_external_micro_{m}")
        if g("f1") is not None:
            rows.append(f"| {label} (OneIE) | {g('precision'):.3f} | {g('recall'):.3f} | {g('f1'):.3f} | "
                        f"{metrics.get(f'eval_{key}_external_support', '-')} |")
    return "\n".join(rows) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--predictions", required=True, help="an infer.py --output JSONL")
    ap.add_argument("--gold", choices=["auto", "gold", "gold_mapped"], default="auto")
    ap.add_argument("--by-language", action="store_true", help="per-language buckets, as eval.by_language")
    ap.add_argument("--out", help="write the metrics JSON (test_metrics.json shape) here")
    ap.add_argument("--card", action="store_true", help="print the metrics as tables (the blind test's metrics)")
    ap.add_argument("--menu", default="gold", help="gold (default) or app:<menu file>, the menu the predictions "
                                                   "were made with (infer.py --schema-json <menu file>)")
    ap.add_argument("--corpus", help="with --menu app: the corpus this file covers; refused unless the menu "
                                     "is exhaustive for it")
    ap.add_argument("--labels-file", help="with --menu app and gold_mapped: map the menu into the gold's spellings")
    args = ap.parse_args(argv)

    rows = read_rows(args.predictions)
    key = gold_key(rows, args.gold)
    kind, path = parse_menu(args.menu)
    menu = None
    if kind == "app":
        menu = load_menu(path, args.labels_file if key == "gold_mapped" else None)
        if args.corpus not in menu["exhaustive_for"]:
            raise SystemExit(f"[score] menu {menu['name']} is exhaustive for {menu['exhaustive_for']}, not "
                             f"{args.corpus!r}: its gold was never asked this menu's question (pass --corpus)")
        if key == "gold_mapped" and not args.labels_file:
            raise SystemExit("[score] gold_mapped needs --labels-file to map the menu into the same spellings")
    elif kind != "gold":
        raise SystemExit(f"[score] --menu {args.menu}: only gold and app:<file> can be scored from a file")
    records, dropped = prepare(rows, key, menu)
    print(f"[score] {args.predictions}: {len(rows)} lines, scored {len(records)} against `{key}` under menu "
          f"{args.menu} (dropped {dropped['no_gold']} with no gold, {dropped['duplicate']} exact duplicates)")
    if dropped["adapted"]:
        print(f"[office_ace] {args.predictions}: records={len(rows)} adapted={dropped['adapted']}")
    stray = off_menu(records, menu)
    if stray:
        print(f"[score] WARNING: {stray} records predict labels outside the menu they are scored under -- the "
              f"predictions were made with a different menu, so this is NOT the {args.menu} number")
    metrics = score(records, args.by_language)
    c = coref_scores(rows)
    if c["docs"] or c["skipped_docs"]:
        metrics["coref"] = c
        print(f"[score] entity coref: graded={c['docs']} empty={c['empty_docs']} skipped={c['skipped_docs']}")
    if c["docs"]:
        print(f"[score] mention-pair (exact span) "
              f"all P {c['all']['precision']:.3f} R {c['all']['recall']:.3f} F1 {c['all']['f1']:.3f} | pronoun "
              f"P {c['pronoun']['precision']:.3f} R {c['pronoun']['recall']:.3f} F1 {c['pronoun']['f1']:.3f} | "
              f"candidate recall {c['candidate_recall']:.3f}")
    metrics["scored_from"] = {"predictions": args.predictions, "gold": key, "menu": args.menu, "lines": len(rows),
                              "records": len(records), "dropped": dropped, "off_menu_records": stray}
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[score] wrote {args.out}")
    if args.card:
        src = f"{args.predictions}, gold `{key}`, menu {args.menu}"
        print("\n" + metrics_table(metrics, f"All records ({src})"))
        for lang, m in (metrics.get("by_language") or {}).items():
            print(metrics_table(m, f"{lang} ({src})"))


if __name__ == "__main__":
    main()
