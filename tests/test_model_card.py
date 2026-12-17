"""Model-card generation: license engine, registry completeness, rendering."""

import glob
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools" / "train"))
from model_card import (  # noqa: E402
    build_model_card,
    canonical_dataset_key,
    classify_license,
    load_registry,
    summarize_licenses,
)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "tools" / "train" / "config"


# --- license classification ------------------------------------------------

def test_classify_license_classes():
    assert classify_license("MIT").klass == "permissive"
    assert classify_license("Apache-2.0").klass == "permissive"
    assert classify_license("cc-by-4.0").klass == "permissive"
    assert classify_license("ODC-BY").klass == "permissive"
    assert classify_license("cc-by-sa-4.0").klass == "share-alike"
    assert classify_license("cc-by-nc-4.0").klass == "non-commercial"
    assert classify_license("research use (AI2)").klass == "research-only"
    assert classify_license("LDC (LDC2006T06)").klass == "research-only"


def test_unverified_is_never_upgraded():
    for raw in ("see card", "see source", "other", "NLM / NCBI", "", None):
        lic = classify_license(raw)
        assert lic.klass == "unverified" and lic.verified is False


def test_most_restrictive_wins():
    # non-commercial dominates everything
    v = summarize_licenses([("A", "MIT"), ("B", "cc-by-nc-4.0"), ("C", "see card")])
    assert v.headline == "Non-commercial"
    assert v.commercial == "Not permitted"
    assert v.all_verified is False
    # all permissive -> permissive, commercial permitted
    v2 = summarize_licenses([("A", "MIT"), ("B", "Apache-2.0")])
    assert v2.headline == "Permissive" and v2.commercial == "Permitted" and v2.all_verified


# --- registry completeness (single source of truth) ------------------------

def test_every_config_corpus_has_a_registry_entry():
    reg = load_registry()
    ds, base = reg["datasets"], reg["base_models"]
    missing = set()
    # RGLOB. Configs live in purpose subfolders; a non-recursive glob sees only
    # stopwords.yaml at the root and this test passes VACUOUSLY -- the registry guard
    # silently stops guarding, which is worse than failing.
    for f in glob.glob(str(CONFIG_DIR / "**" / "*.yaml"), recursive=True):
        if Path(f).name in ("stopwords.yaml", "unified.yaml"):
            continue
        cfg = yaml.safe_load(Path(f).read_text()) or {}
        data = cfg.get("data") or {}
        for c in data.get("corpora") or []:
            # Scaling configs point at sliced copies (sentence_rex.j10k); the card
            # credits the parent dataset, so the registry is checked the same way.
            key = canonical_dataset_key(c.split("/")[-1])
            if key not in ds:
                missing.add(key)
        for name in (data.get("event_files") or {}):
            key = canonical_dataset_key(name)
            if key not in ds:
                missing.add(key)
        model = cfg.get("model") or {}
        bm = model.get("encoder") or model.get("pretrained")
        if bm and bm not in base:
            missing.add(bm)
    assert not missing, f"registry missing entries for: {sorted(missing)}"


# --- acceptance: the real mmbert-base mix is non-commercial + unverified ----

def test_mmbert_base_verdict_is_non_commercial_and_unverified():
    # Located by SEARCH, not by a hardcoded folder: configs move between purpose
    # subfolders, and pinning the path makes this acceptance test a path assertion.
    hits = sorted(CONFIG_DIR.rglob("mmbert-base.yaml"))
    assert hits, "mmbert-base.yaml not found anywhere under the config tree"
    cfg = yaml.safe_load(hits[0].read_text())
    reg = load_registry()
    corpora = [c.split("/")[-1] for c in cfg["data"]["corpora"]]
    named = [(reg["datasets"][k]["name"], reg["datasets"][k]["license"]) for k in corpora]
    v = summarize_licenses(named)
    assert v.headline == "Non-commercial", v.headline
    assert any("FiNER-ORD" in r for r in v.reasons["non-commercial"])
    assert len(v.reasons.get("unverified", [])) >= 3


# --- rendering -------------------------------------------------------------

def _metrics(prefix):
    return {f"eval_{prefix}_strict_micro_f1": 0.79, f"eval_{prefix}_relaxed_micro_f1": 0.86,
            f"eval_{prefix}_strict_micro_precision": 0.81, f"eval_{prefix}_relaxed_micro_precision": 0.88,
            f"eval_{prefix}_strict_micro_recall": 0.78, f"eval_{prefix}_relaxed_micro_recall": 0.85,
            f"eval_{prefix}_strict_support": 1234}


def test_build_model_card_structure_and_honesty():
    card = build_model_card(
        model_name="demo-model", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=type("C", (), {"experiment_name": "demo", "num_epochs": 3, "batch_size": 4,
                              "encoder_lr": 1e-5, "task_lr": 3e-4, "seed": 42, "bf16": True})(),
        dataset_keys=["nuner_full", "finer_ord", "ace2005"],
        results={"total_time_seconds": 3661.0},
        eval_metrics=_metrics("entity"), test_metrics={"eval_loss": 0.2, **_metrics("entity")},
        generated_at="2026-06-25",
    )
    # frontmatter never asserts a clean SPDX for a non-commercial mix
    assert card.startswith("---\n")
    assert "license: other" in card
    assert "license: apache-2.0" not in card
    # required sections
    for heading in ("# demo-model", "## Training data", "## Training procedure",
                    "## Evaluation", "## License", "Trained on", "2026-06-25"):
        assert heading in card, heading
    # honest license determination surfaces the restrictive datasets
    assert "Effective license: Non-commercial" in card
    assert "FiNER-ORD (cc-by-nc-4.0)" in card
    assert "ACE 2005" in card
    assert "## Annotation notice" not in card


def test_annotation_notice_appears_only_for_an_annotated_dataset():
    """A run on Roe's annotations quotes the notice. A converted benchmark does not."""
    from annotation_notice import notice_body
    config = type("C", (), {"experiment_name": "demo"})()
    common = dict(
        model_name="m", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=config, results={}, eval_metrics=None, test_metrics=None,
        generated_at="2026-12-17",
    )
    card = build_model_card(dataset_keys=["cc_news_haiku45"], **common)
    body = notice_body("cc_news_haiku45")
    assert body and "Internal Research Use Only" in body
    assert "## Annotation notice" in card
    assert "Internal Research Use Only" in card
    assert "commoncrawl.org/terms-of-use" in card
    plain = build_model_card(dataset_keys=["wikievents"], **common)
    assert "## Annotation notice" not in plain
    assert "Internal Research Use Only" not in plain


def test_build_model_card_with_counts_and_descriptions():
    counts = {
        "nuner_full": {"train": 790202, "val": 98373, "test": 98464},
        "finer_ord": {"train": 900, "val": 300},
    }
    card = build_model_card(
        model_name="demo-model", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=type("C", (), {"experiment_name": "demo"})(),
        dataset_keys=["nuner_full", "finer_ord"],
        results={}, eval_metrics=None, test_metrics=None,
        generated_at="2026-06-25",
        dataset_counts=counts,
    )
    # Summary line shows combined train count; table row shows per-dataset count
    assert "791,102" in card   # nuner (790202) + finer (900) combined in summary
    assert "790,202" in card   # NuNER row in table
    # Table has Train/Val/Test columns
    assert "| Train |" in card
    # Description notes section present
    assert "Dataset notes" in card
    assert "Synthetic NER" in card          # NuNER description
    assert "Financial NER" in card          # FiNER-ORD description


def test_threshold_omitted_when_not_given():
    card = build_model_card(
        model_name="m", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=type("C", (), {"experiment_name": "m"})(),
        dataset_keys=["nuner_full"],
        results={}, eval_metrics=None, test_metrics=None, generated_at="2026-06-25",
    )
    assert "Decision threshold" not in card


def test_threshold_reports_config_default_vs_calibrated():
    default_card = build_model_card(
        model_name="m", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=type("C", (), {"experiment_name": "m"})(),
        dataset_keys=["nuner_full"],
        results={}, eval_metrics=None, test_metrics=None, generated_at="2026-06-25",
        threshold=0.5, threshold_calibrated=False,
    )
    assert "Decision threshold: **0.5** (config default)" in default_card

    calibrated_card = build_model_card(
        model_name="m", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=type("C", (), {"experiment_name": "m"})(),
        dataset_keys=["nuner_full"],
        results={}, eval_metrics=None, test_metrics=None, generated_at="2026-06-25",
        threshold=0.3, threshold_calibrated=True,
    )
    assert "Decision threshold: **0.3** (calibrated against the validation set)" in calibrated_card


def test_unknown_dataset_is_flagged_not_silently_dropped():
    card = build_model_card(
        model_name="m", base_model="jhu-clsp/mmBERT-base", cfg={"model": {}},
        config=type("C", (), {"experiment_name": "m"})(),
        dataset_keys=["nuner_full", "totally_unknown_corpus"],
        results={}, eval_metrics=None, test_metrics=None, generated_at="2026-06-25",
    )
    assert "totally_unknown_corpus" in card
    assert "UNKNOWN" in card


# ---------------------------------------------------------------------------
# OneIE criteria live in their OWN table
# ---------------------------------------------------------------------------

def test_oneie_table_is_separate_and_never_merged_into_the_heads():
    """They read HIGHER than the corpus heads by construction, so they must not mix.

    Arg-C on eb17-best's blind test is 0.2027 against `event_argument` strict 0.1752.
    Quoting one where the other is expected overstates the model, which is why these
    are a separate table and are kept out of `primitive_heads` so they can never reach
    `head_min` and steer checkpoint selection.
    """
    from model_card import _oneie_table, _metrics_table

    metrics = {
        "eval_trigi_external_micro_precision": 0.7512,
        "eval_trigi_external_micro_recall": 0.4261,
        "eval_trigi_external_micro_f1": 0.5438,
        "eval_argc_external_micro_precision": 0.6053,
        "eval_argc_external_micro_recall": 0.1217,
        "eval_argc_external_micro_f1": 0.2027,
        "eval_event_argument_strict_micro_f1": 0.1752,
        "eval_event_argument_relaxed_micro_f1": 0.2288,
    }
    table = _oneie_table(metrics, "OneIE criteria (blind test)")
    assert "Trig-I" in table and "Arg-C" in table
    assert "0.2027" in table
    # the corpus-head table must NOT pick these up
    assert "Trig-I" not in _metrics_table(metrics, "heads")


def test_the_arg_c_sanity_bound_can_fail():
    """A bound that cannot report a violation is decoration."""
    from model_card import _oneie_table

    base = {
        "eval_argc_external_micro_f1": 0.2027,
        "eval_argc_external_micro_precision": 0.6053,
        "eval_argc_external_micro_recall": 0.1217,
        "eval_event_argument_strict_micro_f1": 0.1752,
        "eval_event_argument_relaxed_micro_f1": 0.2288,
    }
    assert "holds." in _oneie_table(base, "t")

    broken = dict(base, eval_argc_external_micro_f1=0.9000)
    assert "VIOLATED" in _oneie_table(broken, "t")

    below = dict(base, eval_argc_external_micro_f1=0.0100)
    assert "VIOLATED" in _oneie_table(below, "t")


def test_no_oneie_metrics_means_no_table():
    """A model trained without events must not grow an empty section."""
    from model_card import _oneie_table

    assert _oneie_table({"eval_entity_strict_micro_f1": 0.5}, "t") == ""


def test_oneie_table_says_not_measured_when_event_metrics_predate_it():
    """A card with event results but no OneIE keys must say so, not silently drop the table."""
    from model_card import _oneie_table
    out = _oneie_table({"eval_event_argument_strict_micro_f1": 0.18}, "OneIE criteria (blind test)")
    assert "Not measured for this checkpoint" in out


def test_oneie_table_absent_without_event_metrics():
    """Runs with no event heads at all have nothing to say about OneIE."""
    from model_card import _oneie_table
    assert _oneie_table({"eval_entity_strict_micro_f1": 0.5}, "OneIE criteria") == ""


def test_arg_i_criterion_names_the_event_type():
    """Arg-I keys on (event_type, entity); describing it as span-only understates it."""
    from model_card import ONEIE_CRITERIA
    note = dict((k, n) for k, _, n in ONEIE_CRITERIA)["argi"]
    assert "event type" in note


def test_arg_c_above_relaxed_is_explained_only_when_case_merging_shrank_its_support():
    """Arg-C lowercases, so "We"/"we" merge: a smaller Arg-C gold support explains Arg-C above relaxed
    (real case 2026-10-07: 0.0513 vs 0.0507, support 266 vs 269). Anything else stays VIOLATED."""
    from model_card import _oneie_table

    m = {"eval_argc_external_micro_f1": 0.0513, "eval_argc_external_micro_precision": 1.0,
         "eval_argc_external_micro_recall": 0.0263, "eval_event_argument_strict_micro_f1": 0.0276,
         "eval_event_argument_relaxed_micro_f1": 0.0507,
         "eval_argc_external_support": 266, "eval_event_argument_relaxed_support": 269}
    line = _oneie_table(m, "t")
    assert "case merge" in line and "266 vs relaxed 269" in line and "VIOLATED" not in line
    assert "VIOLATED" in _oneie_table(dict(m, eval_argc_external_support=269), "t")
    assert "VIOLATED" in _oneie_table(dict(m, eval_argc_external_micro_f1=0.0100), "t")


def test_model_card_and_format_metrics_render_model_schema_blind_test():
    import format_metrics

    test_metrics = {
        "eval_event_type_strict_micro_precision": 1.0,
        "eval_event_type_strict_micro_recall": 0.90,
        "eval_event_type_strict_micro_f1": 0.9474,
        "eval_event_type_relaxed_micro_precision": 1.0,
        "eval_event_type_relaxed_micro_recall": 0.90,
        "eval_event_type_relaxed_micro_f1": 0.9474,
        "eval_event_type_strict_support": 100,
        "eval_event_argument_strict_micro_precision": 0.45,
        "eval_event_argument_strict_micro_recall": 0.52,
        "eval_event_argument_strict_micro_f1": 0.4825,
        "eval_event_argument_relaxed_micro_precision": 0.62,
        "eval_event_argument_relaxed_micro_recall": 0.66,
        "eval_event_argument_relaxed_micro_f1": 0.6394,
        "eval_event_argument_fair_micro_f1": 0.6361,
        "eval_event_argument_strict_support": 500,
        "model_schema": {
            "schema_counts": {"events": 8},
            "threshold": 0.5,
            "per_head_thresholds": {"event": 0.5},
            "eval_event_type_strict_micro_precision": 0.84,
            "eval_event_type_strict_micro_recall": 0.89,
            "eval_event_type_strict_micro_f1": 0.8643,
            "eval_event_type_relaxed_micro_precision": 0.84,
            "eval_event_type_relaxed_micro_recall": 0.89,
            "eval_event_type_relaxed_micro_f1": 0.8643,
            "eval_event_type_strict_support": 100,
            "eval_event_argument_strict_micro_precision": 0.42,
            "eval_event_argument_strict_micro_recall": 0.50,
            "eval_event_argument_strict_micro_f1": 0.4565,
            "eval_event_argument_relaxed_micro_precision": 0.59,
            "eval_event_argument_relaxed_micro_recall": 0.64,
            "eval_event_argument_relaxed_micro_f1": 0.6140,
            "eval_event_argument_fair_micro_f1": 0.6100,
            "eval_event_argument_strict_support": 500,
            "eval_argc_external_micro_precision": 0.51,
            "eval_argc_external_micro_recall": 0.55,
            "eval_argc_external_micro_f1": 0.5292,
        },
    }
    cfg_obj = type(
        "C", (),
        {
            "experiment_name": "cmnee_lora_eb23a",
            "default_schema_mode": "dataset",
            "use_lora": True,
            "lora_r": 16,
            "lora_alpha": 32.0,
            "lora_target_modules": ["encoder", "boundary_head", "record_decoder"],
        },
    )()
    card = build_model_card(
        model_name="cmnee_lora_eb23a",
        base_model="jhu-clsp/mmBERT-base",
        cfg={"model": {}},
        config=cfg_obj,
        dataset_keys=["cmnee"],
        results={},
        eval_metrics=None,
        test_metrics=test_metrics,
        generated_at="2026-11-17",
        threshold=0.5,
        threshold_calibrated=True,
        per_head_thresholds={"event": 0.5},
    )
    assert "### Blind test (--model-schema)" in card
    assert "### OneIE criteria (blind test, --model-schema)" in card
    assert "### Blind test (held-out test splits)" in card
    assert "events=8, threshold **0.5**" in card
    assert "| Default schema mode | `dataset` |" in card
    assert "0.840 → 0.840" in card  # --model-schema event_type precision (not pinned at 1.000)

    text_card = format_metrics.format_card("cmnee", {"test_metrics.json": test_metrics})
    assert "model_schema (events=8)" in text_card
    structured = format_metrics.structure_card("cmnee", {"test_metrics.json": test_metrics})
    assert structured["sections"][0]["model_schema"]["schema_counts"] == {"events": 8}
    assert any(m["menu"] == "--model-schema" for m in structured["sections"][0]["by_menu"])
