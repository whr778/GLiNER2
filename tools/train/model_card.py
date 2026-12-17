"""Generate a MODEL_CARD.md for a trained GLiNER2 model.

``build_model_card(...)`` is a pure function: it takes the resolved training
inputs (config, hyperparameters, the datasets actually used, and the metrics)
and returns a Markdown string. The train.py hook gathers the inputs and writes
the result to ``<output_dir>/best/MODEL_CARD.md``.

License handling is deliberately conservative. Dataset license strings are
copied verbatim from ``dataset_registry.yaml`` and classified; the effective
license is the MOST RESTRICTIVE constraint across every dataset and the base
model. An unverified license ("see card" / "see source" / "other" / anything
unrecognized) is NEVER upgraded to a named license -- it stays unverified and is
flagged. A model card that asserts the wrong license is worse than none.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REGISTRY_PATH = Path(__file__).resolve().parent / "dataset_registry.yaml"

# Must track `categories` in gliner2/training/eval_metrics.py. `structure` was missing
# here, so a card could never report it even when the eval had computed it -- one of
# three independent defects that each hid the record head (the others: runtime.py
# dropping `record_metadata` before the processor so nothing decoded, and a default
# record_anchor_threshold of 0.5 against a head whose max object probability is 0.178).
CATEGORIES = (
    "entity", "relation", "classification", "structure",
    "event_type", "event_trigger", "event_argument", "event",
)


def load_registry(path: Path = REGISTRY_PATH) -> Dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# ---------------------------------------------------------------------------
# License engine
# ---------------------------------------------------------------------------

@dataclass
class License:
    raw: str                 # verbatim license string
    klass: str               # permissive | share-alike | non-commercial | research-only | unverified
    commercial: Optional[bool]   # True / False / None(unknown)
    share_alike: bool
    verified: bool


def classify_license(raw: Optional[str]) -> License:
    """Classify a verbatim license string. Never upgrades unknown to named."""
    s = (raw or "").strip()
    low = s.lower()
    parts = low.replace("/", "-").replace(" ", "-").split("-")

    if "nc" in parts or "noncommercial" in low or "non-commercial" in low:
        return License(s or "unknown", "non-commercial", False, False, True)
    if "research" in low or "ldc" in low:
        return License(s or "unknown", "research-only", False, False, True)
    if not s or low.startswith("see ") or low in {"other", "unknown"}:
        return License(s or "unspecified", "unverified", None, False, False)
    if "sa" in parts or "share" in low:
        return License(s, "share-alike", True, True, True)
    permissive = (
        low in {"mit", "bsd", "cc0", "odc-by", "isc", "unlicense", "zlib"}
        or low.startswith("apache")
        or low.startswith("cc-by-4")
        or low.startswith("cc-by-3")
        or low == "cc-by"
        or low.startswith("bsd-")
    )
    if permissive:
        return License(s, "permissive", True, False, True)
    # Unrecognized named terms (e.g. "NLM / NCBI"): do not guess.
    return License(s, "unverified", None, False, False)


@dataclass
class LicenseVerdict:
    headline: str
    commercial: str          # "Permitted" | "Not permitted" | "Unverified"
    share_alike: bool
    all_verified: bool
    reasons: Dict[str, List[str]]   # klass -> ["<name> (<license>)", ...]


def summarize_licenses(named: List[tuple]) -> LicenseVerdict:
    """``named`` is a list of (display_name, License). Returns the verdict."""
    lic_by = [(n, classify_license(l) if isinstance(l, str) else l) for n, l in named]
    reasons: Dict[str, List[str]] = {}
    for name, lic in lic_by:
        reasons.setdefault(lic.klass, []).append(f"{name} ({lic.raw})")

    any_nc = "non-commercial" in reasons
    any_research = "research-only" in reasons
    any_unverified = "unverified" in reasons
    any_sa = "share-alike" in reasons

    if any_nc or any_research:
        commercial = "Not permitted"
    elif any_unverified:
        commercial = "Unverified"
    else:
        commercial = "Permitted"

    if any_nc:
        headline = "Non-commercial"
    elif any_research:
        headline = "Research use only"
    elif any_unverified:
        headline = "Unverified — review required"
    elif any_sa:
        headline = "Share-alike (copyleft)"
    else:
        headline = "Permissive"
    if any_unverified and headline not in ("Non-commercial", "Research use only", "Unverified — review required"):
        headline += " (with unverified datasets)"

    return LicenseVerdict(headline, commercial, any_sa, not any_unverified, reasons)


# ---------------------------------------------------------------------------
# Small rendering helpers
# ---------------------------------------------------------------------------


def git_commit() -> str:
    """The commit the code was AT, or "unknown".

    Recorded because its absence has cost real reasoning twice: establishing whether a
    published model predated the bf16 consistency-loss fix (5af9e00) had to be done by
    arithmetic on push timestamps, because no card and no metrics file recorded what code
    built the weights. A model is a function of its code as much as its data.
    """
    import subprocess
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"

def _fmt_duration(seconds: Optional[float]) -> str:
    if not seconds or seconds <= 0:
        return "—"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {sec}s"
    return f"{sec}s"


_SLICE_SUFFIX = re.compile(r"\.j\d+k$")

# A config's `event_files` key is a free label, so some configs name a corpus something
# shorter than its registry key. Same dataset, same license -- without the map the card
# reports it as an unknown dataset and the license verdict is computed from a gap.
_KEY_ALIASES = {
    "synthetic_coerced": "synthetic_haiku45_5k_coerced",
    "synthetic_sonnet5": "synthetic_sonnet5_1k",
    # corefB evaluates on eb21's exact val/test: the corpus's FULL split beside eb21's slice entry
    # (docee's slice shares no record with its full val), so the full one needs its own label.
    **{f"{c}_full": c for c in ("casie", "chfinann", "docee", "docfee", "events_biotech", "maven", "text2json")},
}


def canonical_dataset_key(key: str) -> str:
    """Resolve a config's dataset label to its registry key.

    Strips a scaling-slice suffix (``sentence_rex.j10k`` -> ``sentence_rex``) and then
    applies ``_KEY_ALIASES`` for configs that label a corpus with a short name.

    Scaling configs point ``data.corpora`` at sliced copies of a corpus (see
    ``build_joint_scaling_mix.py``), and ``corpora`` derives its registry key from
    the path rather than a map key. A slice is the same dataset under the same
    license, so the card must credit the parent -- otherwise every sliced corpus
    reports as an unknown dataset with no license and the license verdict is wrong.
    """
    key = _SLICE_SUFFIX.sub("", key)
    return _KEY_ALIASES.get(key, key)


def _resolve_datasets(registry: Dict[str, Any], keys: List[str]) -> List[tuple]:
    """Return [(key, entry_or_None)] preserving order, deduped."""
    ds = registry.get("datasets") or {}
    seen, out = set(), []
    for raw in keys:
        k = canonical_dataset_key(raw)
        if k in seen:
            continue
        seen.add(k)
        out.append((k, ds.get(k)))
    return out


def _metric(metrics: Dict[str, Any], cat: str, regime: str, m: str) -> Optional[float]:
    return metrics.get(f"eval_{cat}_{regime}_micro_{m}")


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def _is_hub_id(name: str) -> bool:
    """True for a Hugging Face repo id (``owner/model``), false for a local path.

    Hub ids are exactly two non-empty segments with no path syntax; anything with a
    leading ``.``/``/``, a backslash, or extra segments is a checkpoint on disk.
    """
    if not isinstance(name, str) or name.startswith((".", "/", "~")) or "\\" in name:
        return False
    parts = name.split("/")
    return len(parts) == 2 and all(p and not p.startswith(".") for p in parts)


def _frontmatter(model_name, base_model, lang_codes, hf_ids, verdict) -> str:
    # HF card YAML: with `license: other`, license_name must match
    # /^[a-z0-9-.]+$/ (no spaces/em-dash) and license_link, if present, must be a
    # valid https URI. Slugify the headline; omit the link (an in-card anchor is
    # not a URI -- the human-readable license summary lives in the card body).
    slug = re.sub(r"[^a-z0-9.]+", "-", verdict.headline.lower()).strip("-") or "other"
    lines = ["---", "library_name: gliner2", "license: other",
             f"license_name: {slug}"]
    # `base_model` must be a Hub repo id. A warm start trains from a LOCAL checkpoint
    # ("./out/joint-boundary-mmbert-10k/best"), and emitting that path makes the Hub
    # reject the whole upload with "Invalid metadata in README.md" -- which would block
    # every warm-start model in a scaling curve. Keep the provenance in the card body
    # (it is rendered there regardless) and omit the invalid YAML key.
    if base_model and _is_hub_id(base_model):
        lines.append(f"base_model: {base_model}")
    if lang_codes:
        lines.append("language:")
        lines += [f"  - {c}" for c in lang_codes]
    if hf_ids:
        lines.append("datasets:")
        lines += [f"  - {d}" for d in hf_ids]
    lines += [
        "tags:",
        "  - gliner2",
        "  - information-extraction",
        "  - named-entity-recognition",
        "  - relation-extraction",
        "  - event-extraction",
        "  - text-classification",
        "metrics:",
        "  - f1",
        "  - precision",
        "  - recall",
        "pipeline_tag: token-classification",
        "---",
    ]
    return "\n".join(lines)


def _data_section(datasets: List[tuple], counts: Optional[Dict[str, Dict[str, int]]] = None) -> str:
    has_counts = bool(counts)
    n = len(datasets)

    summary = f"**{n}** dataset{'s' if n != 1 else ''} used for this run."
    if has_counts:
        total_train = sum(c.get("train", 0) for c in counts.values())
        total_val = sum(c.get("val", 0) for c in counts.values())
        total_test = sum(c.get("test", 0) for c in counts.values())
        if total_train:
            extras = []
            if total_val:
                extras.append(f"val: {total_val:,}")
            if total_test:
                extras.append(f"test: {total_test:,}")
            detail = f"{total_train:,} training records"
            if extras:
                detail += f" ({', '.join(extras)})"
            summary += f" {detail}."

    if has_counts:
        header = ("| Dataset | Task(s) | Train | Val | Test | Language | License | Source |",
                  "|---|---|--:|--:|--:|---|---|---|")
    else:
        header = ("| Dataset | Task(s) | Language | License | Source |",
                  "|---|---|---|---|---|")

    rows = ["## Training data", "", summary, ""] + list(header)

    for key, entry in datasets:
        if entry is None:
            if has_counts:
                rows.append(f"| ⚠️ `{key}` | unknown | — | — | — | — | **UNKNOWN — not in registry** | — |")
            else:
                rows.append(f"| ⚠️ `{key}` | unknown | — | **UNKNOWN — not in registry** | — |")
            continue
        lang = ", ".join(entry.get("language") or []) or "—"
        src = entry.get("source_url")
        src_md = f"[link]({src})" if src else "—"
        name = entry.get("name", key)
        tasks = entry.get("tasks", "—")
        lic = entry.get("license", "—")
        if has_counts:
            c = counts.get(key, {})
            tr = f"{c['train']:,}" if c.get("train") else "—"
            vl = f"{c['val']:,}" if c.get("val") else "—"
            te = f"{c['test']:,}" if c.get("test") else "—"
            rows.append(f"| {name} | {tasks} | {tr} | {vl} | {te} | {lang} | {lic} | {src_md} |")
        else:
            rows.append(f"| {name} | {tasks} | {lang} | {lic} | {src_md} |")

    notes = [
        (entry.get("name", key), entry["description"])
        for key, entry in datasets
        if entry and entry.get("description")
    ]
    if notes:
        rows += ["", "**Dataset notes**", ""]
        for name, desc in notes:
            rows.append(f"- **{name}** — {desc}")

    return "\n".join(rows)


def _annotation_notice_section(datasets: List[tuple]) -> str:
    """Notice for each annotated training set. Empty when the run uses none."""
    from annotation_notice import notice_body
    blocks = []
    for key, entry in datasets:
        body = notice_body(key)
        if not body:
            continue
        name = entry.get("name", key) if entry else key
        blocks.append(f"### {name}\n\n{body}")
    if not blocks:
        return ""
    return "## Annotation notice\n\n" + "\n\n".join(blocks)


def _license_section(verdict: LicenseVerdict, base_name, base_license) -> str:
    order = ["non-commercial", "research-only", "unverified", "share-alike", "permissive"]
    titles = {
        "non-commercial": "Non-commercial (no commercial use)",
        "research-only": "Research use only",
        "unverified": "Unverified — verify the upstream terms before redistribution",
        "share-alike": "Share-alike / copyleft (derivatives must keep a compatible license)",
        "permissive": "Permissive",
    }
    out = ["## License", "",
           f"**Effective license: {verdict.headline}.** This model is a derivative of "
           "its base model and every training dataset, so the most restrictive term "
           "across all of them governs the whole model.", "",
           f"- **Commercial use:** {verdict.commercial}",
           f"- **Share-alike obligation:** {'Yes' if verdict.share_alike else 'No'}",
           f"- **All licenses verified:** {'Yes' if verdict.all_verified else 'No'}",
           f"- **Base model:** {base_name} — {base_license}", ""]
    for klass in order:
        names = verdict.reasons.get(klass)
        if not names:
            continue
        out.append(f"**{titles[klass]}**")
        out += [f"- {n}" for n in sorted(names)]
        out.append("")
    out.append(
        "> License strings are copied verbatim from each dataset's card/source and "
        "from `tools/train/dataset_registry.yaml`. \"see card\"/\"see source\"/\"other\" "
        "mean the upstream declares no clear license — treat as unverified. This summary "
        "is informational, not legal advice; confirm terms before redistribution or "
        "commercial use."
    )
    return "\n".join(out)



ONEIE_CRITERIA = (
    ("trigi", "Trig-I", "trigger span identified, type ignored"),
    ("trigc", "Trig-C", "trigger span AND event type both correct"),
    ("argi", "Arg-I", "argument span AND event type correct, role ignored"),
    ("argc", "Arg-C", "argument span, event type AND role all correct (trigger not required)"),
)


def _oneie_table(metrics: Dict[str, Any], title: str) -> str:
    """OneIE's four criteria, in their OWN table and never merged into the heads.

    These exist to be comparable with published OneIE-style work, and they read HIGHER
    than our corpus heads BY CONSTRUCTION -- different matching, not a better model. They
    are deliberately kept out of `primitive_heads`, so they can never reach `head_min` and
    influence checkpoint selection. Quoting one beside a corpus-head number without saying
    which is which is the mistake this separation exists to prevent.
    """
    present = [(k, lbl, note) for k, lbl, note in ONEIE_CRITERIA
               if f"eval_{k}_external_micro_f1" in metrics]
    if not present:
        # A run with event results but no OneIE keys predates the metric. Say so: a table
        # that silently vanishes reads the same as "not applicable", and eb17's published
        # card lost it exactly this way.
        if "eval_event_argument_strict_micro_f1" in metrics:
            return (f"### {title}\n\n_Not measured for this checkpoint: these metrics "
                    "predate the OneIE criteria (added 2026-09-29)._\n")
        return ""
    rows = [f"### {title}", "",
            "OneIE's own criteria, for comparison with published work using them. "
            "**Not** the corpus heads above and not interchangeable with them: the "
            "matching differs, so these read higher by construction.", "",
            "| Criterion | Precision | Recall | F1 | What it requires |",
            "|---|--:|--:|--:|---|"]
    for key, label, note in present:
        def g(m):
            v = metrics.get(f"eval_{key}_external_micro_{m}")
            return f"{v:.4f}" if isinstance(v, (int, float)) else "—"
        rows.append(f"| {label} | {g('precision')} | {g('recall')} | {g('f1')} | {note} |")
    lo = metrics.get("eval_event_argument_strict_micro_f1")
    hi = metrics.get("eval_event_argument_relaxed_micro_f1")
    ac = metrics.get("eval_argc_external_micro_f1")
    if all(isinstance(v, (int, float)) for v in (lo, hi, ac)):
        ok = lo - 1e-9 <= ac <= hi + 1e-9
        # Arg-C lowercases before matching, so gold arguments differing only by case ("We"/"we")
        # merge into one key; a SMALLER Arg-C gold support proves such a merge happened.
        s_ac = metrics.get("eval_argc_external_support")
        s_hi = metrics.get("eval_event_argument_relaxed_support")
        merged = ac > hi and isinstance(s_ac, int) and isinstance(s_hi, int) and s_ac < s_hi
        verdict = ("holds." if ok else
                   f"exceeded by {ac - hi:.5f}: Arg-C lowercases, so gold arguments differing only by "
                   f"case merge (Arg-C support {s_ac} vs relaxed {s_hi}). Not a scoring fault." if merged else
                   "**VIOLATED**, so the two accountings disagree and Arg-C here is not trustworthy.")
        rows += ["", f"> **Sanity bound:** `event_argument` strict {lo:.4f} ≤ Arg-C "
                     f"{ac:.4f} ≤ relaxed {hi:.4f} — " + verdict]
    tl_g = metrics.get("eval_argc_external_triggerless_gold")
    tl_p = metrics.get("eval_argc_external_triggerless_pred")
    if isinstance(tl_g, (int, float)) or isinstance(tl_p, (int, float)):
        rows += ["", f"> **Triggerless:** {tl_g or 0:.0f} gold and {tl_p or 0:.0f} predicted "
                     "events carried no trigger, so they contribute no Arg-C pair at all."]
    return "\n".join(rows) + "\n"

def _model_schema_note(ms: Dict[str, Any]) -> str:
    counts = ms.get("schema_counts") or {}
    dims = ", ".join(f"{k}={v}" for k, v in counts.items()) if counts else "default_schema"
    thr = ms.get("threshold")
    ph = ms.get("per_head_thresholds")
    op = f", threshold **{thr}**" if thr is not None else ""
    if isinstance(ph, dict) and ph:
        op += " (per-head: " + ", ".join(f"{h} {v}" for h, v in ph.items()) + ")"
    return (
        "> **Menu (`--model-schema`):** every record in the split — including empty-gold "
        f"records — is offered the checkpoint's shipped `config.json` `default_schema` ({dims}{op}), "
        "matching production and pipeline inference where gold labels do not exist. "
        "`event_type` precision here measures real false-positive rejection."
    )


def _metrics_table(metrics: Dict[str, Any], title: str, menu_note: Optional[str] = None) -> str:
    present = [c for c in CATEGORIES if f"eval_{c}_strict_micro_f1" in metrics]
    if not present:
        return ""
    default_note = (
        "> **Menu:** these are scored against a menu built from each document's own gold, "
        "so the model is never asked to reject a label that is not there. For "
        "`event_type`, which has no span to get wrong, that pins precision at 1.0000 and "
        "makes `F1 = 2R/(1+R)` exactly — read it as **recall**. `eval.py --model-schema` "
        "scores against the checkpoint's shipped `default_schema`."
    )
    rows = [f"### {title}", "",
            "Micro precision / recall / F1, strict → relaxed.", "",
            menu_note or default_note,
            "",
            "| Category | Precision | Recall | F1 | Support |",
            "|---|--:|--:|--:|--:|"]
    for c in present:
        def cell(m):
            s = _metric(metrics, c, "strict", m)
            r = _metric(metrics, c, "relaxed", m)
            if s is None:
                return "—"
            return f"{s:.3f} → {r:.3f}" if r is not None else f"{s:.3f}"
        sup = metrics.get(f"eval_{c}_strict_support", "—")
        rows.append(f"| {c} | {cell('precision')} | {cell('recall')} | {cell('f1')} | {sup} |")

    fair_parts = []
    for fc in ("event_trigger", "event_argument"):
        fv = metrics.get(f"eval_{fc}_fair_micro_f1")
        if isinstance(fv, (int, float)):
            fair_parts.append(f"`{fc}` **{fv:.4f}**")
    if fair_parts:
        rows += ["", "> **Fair (Ortmann) micro-F1:** " + ", ".join(fair_parts) + "."]

    # The record head has its own cutoffs, swept separately, so a structure number is
    # read at a DIFFERENT operating point from every other row. Say so on the card --
    # a single-valued row under a "strict → relaxed" caption otherwise looks like an
    # omission rather than the deliberate refusal to report an unmeasured relaxed score.
    thr = metrics.get("structure_record_threshold")
    if thr is not None:
        note = (f"> `structure` is measured at its own record-head thresholds "
                f"(`record_anchor_threshold` = `record_field_threshold` = **{thr}**), "
                f"not at the decision threshold above.")
        # Quote THIS model's score at the 0.5 default rather than a blanket fraction --
        # the penalty is 100% at 10k and 32% at 137k, so one sentence cannot cover both.
        f1_def = metrics.get("structure_f1_at_default_threshold")
        f1_best = _metric(metrics, "structure", "strict", "f1")
        if f1_def is not None and f1_best:
            note += (f" At the 0.5 default this checkpoint scores **{f1_def:.4f}** "
                     f"versus {f1_best:.4f} here, so the default costs "
                     f"{1 - f1_def / f1_best:.0%} of the attainable F1.")
        note += (" Strict exact-match only: the relaxed variant was not re-measured.")
        rows += ["", note]
    return "\n".join(rows)


def selected_checkpoint_text(results, config) -> str:
    """'epoch 4 of 5 (step 59,036), <metric> = 0.1069' -- which checkpoint best/ is, or '—'."""
    r = results or {}
    epoch, step = r.get("best_epoch"), r.get("best_step")
    if epoch is None:
        return "—"
    total = getattr(config, "num_epochs", None)
    value = r.get("best_metric")
    return (f"epoch {epoch}" + (f" of {total}" if total else "") + f" (step {step:,})"
            + (f", {getattr(config, 'metric_for_best', 'metric')} = {value:.4f}" if value is not None else ""))


def _training_section(config, cfg, results, generated_at) -> str:
    m = cfg.get("model") or {}
    arch = []
    for k in ("max_width", "max_len", "struct_loss", "struct_pos_weight",
              "focal_gamma", "focal_alpha"):
        if k in m:
            arch.append(f"`{k}={m[k]}`")
    rt = (results or {}).get("total_time_seconds")
    sps = (results or {}).get("samples_per_second")
    rows = ["## Training procedure", "",
            "| Setting | Value |", "|---|---|",
            f"| Trained on | {generated_at} |",
            f"| Code commit | `{git_commit()}` |",
            f"| Duration | {_fmt_duration(rt)} |"]
    if sps:
        rows.append(f"| Throughput | {sps:.1f} samples/s |")
    rows += [
        f"| Epochs | {getattr(config, 'num_epochs', '—')} |",
        f"| Batch size | {getattr(config, 'batch_size', '—')} (× {getattr(config, 'gradient_accumulation_steps', 1)} grad-accum) |",
        f"| Encoder LR | {getattr(config, 'encoder_lr', '—')} |",
        f"| Task-head LR | {getattr(config, 'task_lr', '—')} |",
        f"| Weight decay | {getattr(config, 'weight_decay', '—')} |",
        f"| Scheduler | {getattr(config, 'scheduler_type', '—')} (warmup {getattr(config, 'warmup_ratio', '—')}) |",
        f"| Precision | {'bf16' if getattr(config, 'bf16', False) else 'fp16' if getattr(config, 'fp16', False) else 'fp32'} |",
        f"| Max grad norm | {getattr(config, 'max_grad_norm', '—')} |",
        f"| Best-checkpoint metric | {getattr(config, 'metric_for_best', '—')} |",
        f"| Selected checkpoint | {selected_checkpoint_text(results, config)} |",
        f"| Seed | {getattr(config, 'seed', '—')} |",
    ]
    schema_mode = getattr(config, "default_schema_mode", None)
    if schema_mode:
        rows.append(f"| Default schema mode | `{schema_mode}` |")
    if getattr(config, "use_lora", False):
        targets = ", ".join(getattr(config, "lora_target_modules", None) or [])
        rows.append(
            f"| LoRA | `r={getattr(config, 'lora_r', '—')}`, "
            f"`alpha={getattr(config, 'lora_alpha', '—')}`, "
            f"`targets=[{targets}]` |"
        )
    if arch:
        rows.append(f"| Architecture | {', '.join(arch)} |")
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Top-level builder
# ---------------------------------------------------------------------------

def build_model_card(
    *,
    model_name: str,
    base_model: Optional[str],
    cfg: Dict[str, Any],
    config: Any,
    dataset_keys: List[str],
    results: Optional[Dict[str, Any]],
    eval_metrics: Optional[Dict[str, Any]],
    test_metrics: Optional[Dict[str, Any]],
    generated_at: str,
    registry: Optional[Dict[str, Any]] = None,
    dataset_counts: Optional[Dict[str, Dict[str, int]]] = None,
    threshold: Optional[float] = None,
    threshold_calibrated: bool = False,
    limitations: Optional[str] = None,
    oneie_metrics: Optional[Dict[str, Any]] = None,
    oneie_source: Optional[str] = None,
    per_head_thresholds: Optional[Dict[str, float]] = None,
) -> str:
    """Render a complete MODEL_CARD.md as a Markdown string.

    ``limitations`` is free Markdown placed ABOVE the metrics tables. Held-out F1
    describes the test splits and nothing else; where a run has measured that the
    model behaves differently on its actual target distribution, that belongs next
    to the numbers rather than in a commit message nobody reads.
    """
    registry = registry or load_registry()
    datasets = _resolve_datasets(registry, dataset_keys)

    base_entry = (registry.get("base_models") or {}).get(base_model or "", {})
    base_name = base_entry.get("name", base_model or "—")
    base_license = base_entry.get("license", "see model card")

    # License verdict over base model + every dataset.
    named = [(base_name, base_license)]
    for key, entry in datasets:
        name = entry.get("name", key) if entry else f"{key} (unknown)"
        named.append((name, entry.get("license", "") if entry else ""))
    verdict = summarize_licenses(named)

    # Frontmatter inputs.
    lang_codes, hf_ids = [], []
    for _key, entry in datasets:
        if not entry:
            continue
        for c in entry.get("language") or []:
            if c not in lang_codes:
                lang_codes.append(c)
        if entry.get("hf_id"):
            hf_ids.append(entry["hf_id"])

    parts: List[str] = [
        _frontmatter(model_name, base_model, lang_codes, hf_ids, verdict),
        "",
        f"# {model_name}",
        "",
        "A [GLiNER2](https://github.com/fastino-ai/GLiNER2) multi-task "
        "information-extraction model (entities, relations, events, and "
        "classification) fine-tuned from "
        f"`{base_model}`.",
        "",
        "## ⚠️ License at a glance",
        "",
        f"- **Effective license:** {verdict.headline}",
        f"- **Commercial use:** {verdict.commercial}",
        f"- **All dataset licenses verified:** {'Yes' if verdict.all_verified else 'No'}",
        "",
        "See [License](#license) for the full determination and per-dataset terms.",
        "",
        "## Model details",
        "",
        f"- **Base model:** [`{base_model}`]({base_entry.get('source_url', '')})"
        if base_entry.get("source_url") else f"- **Base model:** `{base_model}`",
        "- **Library:** `gliner2`",
        f"- **Tasks:** entity, relation, event, and classification extraction",
        f"- **Experiment:** `{getattr(config, 'experiment_name', '—')}`",
        "",
        _data_section(datasets, dataset_counts),
    ]
    notice = _annotation_notice_section(datasets)
    if notice:
        parts += ["", notice]
    parts += [
        "",
        _training_section(config, cfg, results, generated_at),
        "",
        "## Evaluation",
        "",
    ]

    if limitations:
        parts += ["### Intended use and limitations", "", limitations.strip(), ""]

    if threshold is not None:
        source = "calibrated against the validation set" if threshold_calibrated else "config default"
        parts += [f"Decision threshold: **{threshold}** ({source}).", ""]
        if threshold_calibrated:
            # A per-model calibrated threshold is right for shipping THIS checkpoint and
            # wrong for comparing checkpoints: the operating point then moves along with
            # whatever is being compared. Two sibling models in one scaling curve landed
            # at 0.1 and 0.3, which alone reversed the apparent ordering of their F1.
            parts += [
                "> **Comparing models?** This threshold was calibrated for *this* "
                "checkpoint alone. Sibling models often calibrate elsewhere, so numbers "
                "quoted at each model's own threshold are read at different operating "
                "points and are not directly comparable. Fix one threshold across models "
                "before drawing a comparison; `best/threshold_sweep.json` holds the full "
                "sweep for exactly this.",
                "",
            ]
        if per_head_thresholds:
            picks = ", ".join(f"{head} {t}" for head, t in per_head_thresholds.items())
            parts += [f"Per-head thresholds (one per decode head, picked on the validation set): {picks}. "
                      "The blind-test table below is read at the single decision threshold; the per-head "
                      "operating point sits beside it under `per_head` in `test_metrics.json`.", ""]

    blind = _metrics_table(test_metrics or {}, "Blind test (held-out test splits)")
    ms_test_dict = (test_metrics or {}).get("model_schema")
    blind_ms = (
        _metrics_table(ms_test_dict, "Blind test (--model-schema)", menu_note=_model_schema_note(ms_test_dict))
        if isinstance(ms_test_dict, dict) and ms_test_dict else ""
    )
    blind_ms_oneie = (
        _oneie_table(ms_test_dict, "OneIE criteria (blind test, --model-schema)")
        if isinstance(ms_test_dict, dict) and ms_test_dict else ""
    )
    val = _metrics_table(eval_metrics or {}, "Best checkpoint (validation)")
    ms_val_dict = (eval_metrics or {}).get("model_schema")
    val_ms = (
        _metrics_table(ms_val_dict, "Best checkpoint (validation, --model-schema)", menu_note=_model_schema_note(ms_val_dict))
        if isinstance(ms_val_dict, dict) and ms_val_dict else ""
    )
    val_ms_oneie = (
        _oneie_table(ms_val_dict, "OneIE criteria (validation, --model-schema)")
        if isinstance(ms_val_dict, dict) and ms_val_dict else ""
    )
    # `oneie_metrics` lets a card carry OneIE numbers from a LATER re-score of the same
    # checkpoint (the training-time test predates the metric); `oneie_source` names it.
    blind_oneie = (_oneie_table(oneie_metrics, f"OneIE criteria (blind test, {oneie_source})")
                   if oneie_metrics else
                   _oneie_table(test_metrics or {}, "OneIE criteria (blind test)"))
    val_oneie = _oneie_table(eval_metrics or {}, "OneIE criteria (validation)")
    if blind_ms:
        parts += [blind_ms, ""]
    if blind_ms_oneie:
        parts += [blind_ms_oneie, ""]
    if blind:
        parts += [blind, ""]
    if blind_oneie:
        parts += [blind_oneie, ""]
    if val_ms:
        parts += [val_ms, ""]
    if val_ms_oneie:
        parts += [val_ms_oneie, ""]
    if val:
        parts += [val, ""]
    if val_oneie:
        parts += [val_oneie, ""]
    if not blind and not blind_ms and not val and not val_ms:
        parts += ["_No evaluation metrics were produced for this run._", ""]

    parts += [
        _license_section(verdict, base_name, base_license),
        "",
        "## Citation",
        "",
        "If you use this model, please cite GLiNER2 and the underlying datasets "
        "(linked in [Training data](#training-data)).",
        "",
        "---",
        f"_Model card generated automatically at the end of training ({generated_at})._",
        "",
    ]
    return "\n".join(parts)
