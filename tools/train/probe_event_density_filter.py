"""Per-type Gaussian / GMM filter vs a trigger-confidence threshold, at matched recall.

Decode already keeps an event instance when trigger confidence clears a threshold.
This instrument asks whether a density fitted to gold-matching instances of the SAME
event type drops false instances the threshold keeps, without dropping more gold.

Fit on train. Pick on val. Test is scored only with --score-test, after the val pick.

    uv run python tools/train/probe_event_density_filter.py \\
        --checkpoint whr778/gliner2-casie-eb23a --extract --splits train,val \\
        --out /Volumes/Development/tmp/event_density_filter
    uv run python tools/train/probe_event_density_filter.py \\
        --score --out /Volumes/Development/tmp/event_density_filter
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FEATURE_NAMES = (
    "trigger_conf",
    "n_args",
    "mean_arg_conf",
    "max_arg_conf",
    "trigger_len",
)
MIN_GOLD_PER_TYPE = 20
DEFAULT_DATA = {
    "train": ROOT / "data/casie_off.train.jsonl",
    "val": ROOT / "data/casie_off.val.jsonl",
    "test": ROOT / "data/casie_off.test.jsonl",
}
THRESHOLD_GRID = tuple(round(x, 2) for x in np.linspace(0.30, 0.95, 14))
PERCENTILE_GRID = tuple(range(1, 100))
MATCH_RECALL_TOL = 0.05


def trigger_text(trig) -> str:
    if isinstance(trig, dict):
        return str(trig.get("text") or "").strip()
    return str(trig or "").strip()


def trigger_conf(trig) -> float:
    if isinstance(trig, dict) and isinstance(trig.get("confidence"), (int, float)):
        return float(trig["confidence"])
    return float("nan")


def arg_confidences(arguments) -> list[float]:
    out = []
    for arg in arguments or []:
        ent = arg.get("entity") if isinstance(arg, dict) else None
        fillers = ent if isinstance(ent, list) else [ent]
        for item in fillers:
            if isinstance(item, dict) and isinstance(item.get("confidence"), (int, float)):
                out.append(float(item["confidence"]))
    return out


def map_type(etype: str, type_fn) -> str:
    mapped = type_fn(etype) if type_fn else etype
    return mapped if mapped else etype


def gold_triggers(rec: dict, type_fn) -> list[tuple[str, str]]:
    out = []
    for event in (rec.get("output") or {}).get("events") or []:
        etype = map_type(event.get("event_type") or "", type_fn)
        for trig in event.get("triggers") or []:
            text = trigger_text(trig)
            if etype and text:
                out.append((etype, text))
    return out


def relaxed_match(etype: str, text: str, gold: list[tuple[str, str]]) -> bool:
    t = text.lower()
    return any(gt == etype and (t in g.lower() or g.lower() in t) for gt, g in gold)


def features(row: dict) -> np.ndarray:
    return np.array([float(row[name]) for name in FEATURE_NAMES], dtype=float)


def auc(pos, neg) -> float:
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def fit_gaussian(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    x = np.stack([features(r) for r in rows])
    mean = x.mean(axis=0)
    cov = np.cov(x, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov = cov + np.eye(mean.shape[0]) * 1e-4
    return mean, cov


def gaussian_logpdf(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    d = mean.shape[0]
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return np.full(len(x), -np.inf)
    inv = np.linalg.inv(cov)
    delta = x - mean
    quad = np.einsum("ij,jk,ik->i", delta, inv, delta)
    return -0.5 * (d * math.log(2 * math.pi) + logdet + quad)


def score_set(kept_keys: set, gold_keys: set) -> dict:
    tp = len(kept_keys & gold_keys)
    fp = len(kept_keys - gold_keys)
    fn = len(gold_keys - kept_keys)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1,
            "n_kept": len(kept_keys), "n_gold": len(gold_keys)}


def instance_key(row: dict) -> tuple:
    return (row["split"], row["doc"], row["type"], row["trigger"].lower())


def gold_key(split: str, doc: int, etype: str, text: str) -> tuple:
    return (split, doc, etype, text.lower())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rows_from_pred(split: str, doc: int, pred: dict, gold: list[tuple[str, str]]) -> list[dict]:
    gold_strict = {(t, s.lower()) for t, s in gold}
    rows = []
    for etype, insts in (pred.get("event_extraction") or {}).items():
        for inst in insts or []:
            args = inst.get("arguments") or []
            confs = arg_confidences(args)
            for trig in inst.get("triggers") or []:
                text = trigger_text(trig)
                if not text:
                    continue
                rows.append({
                    "split": split,
                    "doc": doc,
                    "type": etype,
                    "trigger": text,
                    "trigger_conf": trigger_conf(trig),
                    "n_args": len(args),
                    "mean_arg_conf": (sum(confs) / len(confs)) if confs else 0.0,
                    "max_arg_conf": max(confs) if confs else 0.0,
                    "trigger_len": len(text),
                    "gold": (etype, text.lower()) in gold_strict,
                    "relaxed_gold": relaxed_match(etype, text, gold),
                })
    return rows


def extract_split(model, split: str, recs: list[dict], schema: dict, type_fn, floor: float,
                  batch_size: int) -> tuple[list[dict], list[dict]]:
    gold_rows = []
    pred_rows = []
    schema_dict = {"events": schema}
    for start in range(0, len(recs), batch_size):
        chunk = recs[start:start + batch_size]
        preds = model.batch_extract_long(
            [r["input"] for r in chunk], schema_dict, batch_size=batch_size,
            threshold=floor, chunk_size=4096, chunk_overlap=0, global_decode=True,
            include_confidence=True, include_spans=True,
        )
        for i, (rec, pred) in enumerate(zip(chunk, preds)):
            doc = start + i
            gold = gold_triggers(rec, type_fn)
            for etype, text in gold:
                gold_rows.append({"split": split, "doc": doc, "type": etype, "trigger": text})
            pred_rows.extend(rows_from_pred(split, doc, pred, gold))
            if split and doc == 0:
                print(f"[extract] {split} doc0 gold={gold}", flush=True)
                for row in pred_rows[:6]:
                    print(f"[extract] {split} doc0 pred type={row['type']} trigger={row['trigger']!r} "
                          f"conf={row['trigger_conf']:.3f} n_args={row['n_args']} "
                          f"gold={row['gold']} relaxed={row['relaxed_gold']}", flush=True)
        print(f"[extract] {split} {min(start + batch_size, len(recs))}/{len(recs)} "
              f"preds={len(pred_rows)} gold={len(gold_rows)}", flush=True)
    return gold_rows, pred_rows


def fit_type_models(train_rows: list[dict], min_gold: int) -> dict:
    gold = [r for r in train_rows if r["gold"]]
    if not gold:
        raise SystemExit("[gate] fit gold count is 0; refuse")
    pooled_mean, pooled_cov = fit_gaussian(gold)
    by_type = defaultdict(list)
    for row in gold:
        by_type[row["type"]].append(row)
    models = {"__pooled__": (pooled_mean, pooled_cov, len(gold), False)}
    means = []
    for etype, rows in sorted(by_type.items()):
        if len(rows) < min_gold:
            models[etype] = (pooled_mean, pooled_cov, len(rows), True)
            print(f"[fit] {etype}: gold={len(rows)} < {min_gold}, fallback to pooled", flush=True)
            continue
        mean, cov = fit_gaussian(rows)
        models[etype] = (mean, cov, len(rows), False)
        means.append(tuple(np.round(mean, 6)))
        print(f"[fit] {etype}: gold={len(rows)} mean="
              f"{dict(zip(FEATURE_NAMES, [round(float(v), 3) for v in mean]))}", flush=True)
    fitted = [m for m in means]
    if len(fitted) >= 2 and len(set(fitted)) == 1:
        raise SystemExit("[gate] every per-type gold mean vector is identical; refuse")
    if len(fitted) >= 2:
        print(f"[gate] per-type means differ: {len(set(fitted))} distinct of {len(fitted)}", flush=True)
    return models


def density_scores(rows: list[dict], models: dict) -> np.ndarray:
    scores = np.empty(len(rows), dtype=float)
    for i, row in enumerate(rows):
        mean, cov, _, _ = models.get(row["type"], models["__pooled__"])
        scores[i] = float(gaussian_logpdf(features(row)[None, :], mean, cov)[0])
    return scores


def gmm_scores(train_rows: list[dict], score_rows: list[dict], k: int, min_gold: int) -> np.ndarray:
    from sklearn.mixture import GaussianMixture

    gold = [r for r in train_rows if r["gold"]]
    by_type = defaultdict(list)
    for row in gold:
        by_type[row["type"]].append(row)
    pooled = GaussianMixture(n_components=k, covariance_type="full", random_state=0, reg_covar=1e-4)
    pooled.fit(np.stack([features(r) for r in gold]))
    models = {}
    for etype, rows in by_type.items():
        if len(rows) < max(min_gold, k + 1):
            models[etype] = pooled
            continue
        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=0, reg_covar=1e-4)
        gmm.fit(np.stack([features(r) for r in rows]))
        models[etype] = gmm
    out = np.empty(len(score_rows), dtype=float)
    for i, row in enumerate(score_rows):
        model = models.get(row["type"], pooled)
        out[i] = float(model.score_samples(features(row)[None, :])[0])
    return out


def keys_kept_by_threshold(rows: list[dict], threshold: float) -> set:
    return {instance_key(r) for r in rows if r["trigger_conf"] >= threshold}


def keys_kept_by_density(rows: list[dict], scores: np.ndarray, eps: float) -> set:
    return {instance_key(r) for r, s in zip(rows, scores) if s >= eps}


def gold_keys_of(gold_rows: list[dict], split: str) -> set:
    return {gold_key(r["split"], r["doc"], r["type"], r["trigger"]) for r in gold_rows if r["split"] == split}


def pick_threshold(rows: list[dict], gold_keys: set) -> tuple[float, dict]:
    best_t, best = THRESHOLD_GRID[0], None
    for t in THRESHOLD_GRID:
        metrics = score_set(keys_kept_by_threshold(rows, t), gold_keys)
        if best is None or metrics["f1"] > best["f1"] or (
            metrics["f1"] == best["f1"] and metrics["precision"] > best["precision"]
        ):
            best_t, best = t, metrics
    return best_t, best


def pick_density_matched(rows: list[dict], scores: np.ndarray, gold_keys: set,
                         target_recall: float) -> tuple[float, dict]:
    best = None
    for pct in PERCENTILE_GRID:
        eps = float(np.percentile(scores, pct))
        metrics = score_set(keys_kept_by_density(rows, scores, eps), gold_keys)
        gap = abs(metrics["recall"] - target_recall)
        cand = (gap, -metrics["precision"], eps, metrics)
        if best is None or cand < best:
            best = cand
    return best[2], best[3]


def pick_density_best_f1(rows: list[dict], scores: np.ndarray, gold_keys: set) -> tuple[float, dict]:
    best_eps, best = None, None
    for pct in PERCENTILE_GRID:
        eps = float(np.percentile(scores, pct))
        metrics = score_set(keys_kept_by_density(rows, scores, eps), gold_keys)
        if best is None or metrics["f1"] > best["f1"] or (
            metrics["f1"] == best["f1"] and metrics["precision"] > best["precision"]
        ):
            best_eps, best = eps, metrics
    return best_eps, best


def report_metrics(tag: str, metrics: dict) -> None:
    print(f"[{tag}] kept={metrics['n_kept']} gold={metrics['n_gold']} "
          f"tp={metrics['tp']} fp={metrics['fp']} fn={metrics['fn']} "
          f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}",
          flush=True)


def report_relaxed(tag: str, rows: list[dict], kept: set) -> None:
    by_key = {}
    for row in rows:
        key = instance_key(row)
        if key in kept:
            by_key[key] = row
    kept_rows = list(by_key.values())
    hits = sum(r["relaxed_gold"] for r in kept_rows)
    print(f"[{tag} relaxed] kept={len(kept_rows)} relaxed_hits={hits} "
          f"strict_hits={sum(r['gold'] for r in kept_rows)}", flush=True)


def extract_main(args) -> None:
    from gliner2 import AutoExtractor
    from gliner2.inference.label_map import label_fn
    from gliner2.inference.label_style import styler

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if "test" in splits and not args.score_test:
        raise SystemExit("[gate] refusing to extract test without --score-test")
    print(f"[extract] loading {args.checkpoint} on {args.device}", flush=True)
    model = AutoExtractor.from_pretrained(args.checkpoint)
    model.to(args.device)
    schema = model.config.default_schema["events"]
    type_fn = label_fn((model.config.label_map or {}).get("events") or {},
                       styler(getattr(model.config, "label_style", None)))
    print(f"[extract] schema types={list(schema)} floor={args.floor}", flush=True)
    print(f"[extract] gold type map sample: DiscoverVulnerability -> "
          f"{type_fn('Cyber.DiscoverVulnerability')}", flush=True)
    for split in splits:
        path = Path(args.data_dir) / f"casie_off.{split}.jsonl" if args.data_dir else DEFAULT_DATA[split]
        recs = load_jsonl(path)
        if args.max_docs:
            recs = recs[: args.max_docs]
        gold_rows, pred_rows = extract_split(
            model, split, recs, schema, type_fn, args.floor, args.batch_size,
        )
        (out / f"{split}.gold.json").write_text(json.dumps(gold_rows, ensure_ascii=False), encoding="utf-8")
        (out / f"{split}.pred.json").write_text(json.dumps(pred_rows, ensure_ascii=False), encoding="utf-8")
        print(f"[extract] wrote {split}: gold={len(gold_rows)} pred={len(pred_rows)}", flush=True)


def load_cached(out: Path, split: str) -> tuple[list[dict], list[dict]]:
    gold_path, pred_path = out / f"{split}.gold.json", out / f"{split}.pred.json"
    if not gold_path.exists() or not pred_path.exists():
        raise SystemExit(f"[gate] missing cached {split} rows under {out}")
    return json.loads(gold_path.read_text(encoding="utf-8")), json.loads(pred_path.read_text(encoding="utf-8"))


def score_main(args) -> None:
    out = Path(args.out)
    train_gold, train_pred = load_cached(out, args.fit_split)
    val_gold, val_pred = load_cached(out, args.pick_split)
    models = fit_type_models(train_pred, args.min_gold)
    train_scores = density_scores(train_pred, models)
    val_scores = density_scores(val_pred, models)
    gold_train = [s for s, r in zip(train_scores, train_pred) if r["gold"]]
    false_train = [s for s, r in zip(train_scores, train_pred) if not r["gold"]]
    print(f"[auc] {args.fit_split} density gold vs false AUC={auc(gold_train, false_train):.3f}", flush=True)
    print(f"[auc] {args.fit_split} trigger_conf AUC="
          f"{auc([r['trigger_conf'] for r in train_pred if r['gold']], [r['trigger_conf'] for r in train_pred if not r['gold']]):.3f}",
          flush=True)

    val_gold_keys = gold_keys_of(val_gold, args.pick_split)
    t_star, control = pick_threshold(val_pred, val_gold_keys)
    report_metrics(f"val control t={t_star:.2f}", control)
    report_relaxed(f"val control t={t_star:.2f}", val_pred, keys_kept_by_threshold(val_pred, t_star))
    eps, treatment = pick_density_matched(val_pred, val_scores, val_gold_keys, control["recall"])
    report_metrics(f"val treatment matched-recall eps={eps:.3f}", treatment)
    report_relaxed("val treatment matched-recall", val_pred, keys_kept_by_density(val_pred, val_scores, eps))
    recall_gap = abs(treatment["recall"] - control["recall"])
    print(f"[gate] matched-recall gap={recall_gap:.4f} tol={MATCH_RECALL_TOL}", flush=True)
    if recall_gap > MATCH_RECALL_TOL:
        raise SystemExit("[gate] treatment recall did not match control recall; refuse")
    eps_f1, treatment_f1 = pick_density_best_f1(val_pred, val_scores, val_gold_keys)
    report_metrics(f"val treatment best-F1 eps={eps_f1:.3f}", treatment_f1)

    control_keys = keys_kept_by_threshold(val_pred, t_star)
    treat_keys = keys_kept_by_density(val_pred, val_scores, eps)
    if control_keys == treat_keys:
        raise SystemExit("[gate] control and treatment keep the same val instances; arms did not differ")
    print(f"[gate] val arms differ: control_only={len(control_keys - treat_keys)} "
          f"treatment_only={len(treat_keys - control_keys)}", flush=True)

    gmm_val = gmm_scores(train_pred, val_pred, 2, args.min_gold)
    gmm_eps, gmm_metrics = pick_density_matched(val_pred, gmm_val, val_gold_keys, control["recall"])
    report_metrics(f"val gmm-k2 matched-recall eps={gmm_eps:.3f}", gmm_metrics)
    gmm_gap = abs(gmm_metrics["recall"] - control["recall"])
    print(f"[gate] gmm matched-recall gap={gmm_gap:.4f} tol={MATCH_RECALL_TOL}", flush=True)
    if gmm_gap > MATCH_RECALL_TOL:
        raise SystemExit("[gate] GMM recall did not match control recall; refuse")

    unsupervised_mean, unsupervised_cov = fit_gaussian(train_pred)
    unsupervised = gaussian_logpdf(np.stack([features(r) for r in val_pred]), unsupervised_mean, unsupervised_cov)
    print("[auc] val unsupervised density AUC="
          f"{auc([float(s) for s, r in zip(unsupervised, val_pred) if r['gold']], [float(s) for s, r in zip(unsupervised, val_pred) if not r['gold']]):.3f}",
          flush=True)

    pick = {
        "control_threshold": t_star,
        "treatment_eps": eps,
        "treatment_best_f1_eps": eps_f1,
        "gmm_eps": gmm_eps,
        "control_val": control,
        "treatment_val": treatment,
        "treatment_best_f1_val": treatment_f1,
        "gmm_val": gmm_metrics,
        "fit_split": args.fit_split,
        "pick_split": args.pick_split,
    }
    (out / "val_pick.json").write_text(json.dumps(pick, indent=2), encoding="utf-8")
    print(f"[pick] froze val pick to {out / 'val_pick.json'}", flush=True)

    if not args.score_test:
        print("[score] test unread; pass --score-test after the val pick", flush=True)
        return
    pick_path = out / "val_pick.json"
    if not pick_path.exists():
        raise SystemExit("[gate] test scored without a frozen val pick; refuse")
    test_gold, test_pred = load_cached(out, "test")
    test_gold_keys = gold_keys_of(test_gold, "test")
    test_scores = density_scores(test_pred, models)
    report_metrics("test control", score_set(keys_kept_by_threshold(test_pred, t_star), test_gold_keys))
    report_metrics("test treatment matched-recall",
                   score_set(keys_kept_by_density(test_pred, test_scores, eps), test_gold_keys))
    test_gmm = gmm_scores(train_pred, test_pred, 2, args.min_gold)
    report_metrics("test gmm-k2 matched-recall",
                   score_set(keys_kept_by_density(test_pred, test_gmm, gmm_eps), test_gold_keys))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default="whr778/gliner2-casie-eb23a")
    ap.add_argument("--out", default="/Volumes/Development/tmp/event_density_filter")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--fit-split", default="train")
    ap.add_argument("--pick-split", default="val")
    ap.add_argument("--score-test", action="store_true")
    ap.add_argument("--floor", type=float, default=0.3)
    ap.add_argument("--max-docs", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--min-gold", type=int, default=MIN_GOLD_PER_TYPE)
    args = ap.parse_args()
    if not args.extract and not args.score:
        raise SystemExit("pass --extract and/or --score")
    if args.extract:
        extract_main(args)
    if args.score:
        score_main(args)


if __name__ == "__main__":
    main()
