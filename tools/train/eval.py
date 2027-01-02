"""Evaluate a saved GLiNER2 checkpoint against a config's val or test split,
without retraining. Reuses train.py's blind-test path; flags override the
config's ``eval:`` settings, which is handy for ablations (e.g. whole-doc vs.
windowed vs. global decode on a fixed checkpoint).

Examples:
  # blind test the config's checkpoint with its own eval settings
  uv run python tools/train/eval.py --config tools/train/config/span/archive/gliner2-base-v1-wikievents.yaml

  # score the val split instead
  uv run python tools/train/eval.py --config <cfg> --split val

  # windowing/global-decode ablation on a fixed checkpoint
  uv run python tools/train/eval.py --config <cfg> --chunk-size 0                     # whole-doc
  uv run python tools/train/eval.py --config <cfg> --chunk-size 384 --no-global-decode  # chunk + simple merge
  uv run python tools/train/eval.py --config <cfg> --chunk-size 384 --global-decode     # chunk + beam

Every run prints the COMPOSITION of the split it scored before scoring it -- record
counts, per-task totals, and per-field coverage for each structure type. A
``<split>_metrics.json`` otherwise records the numbers and nothing about the corpus
behind them, and a metric computed over a split with no ``location`` gold says nothing
about location while reading identically to one that does.

Standalone corpus stats, without a checkpoint or a config:

  uv run python scripts/dataset_metrics.py casualty_natural
  uv run python scripts/dataset_metrics.py --json metrics.json     # machine-readable
"""

import argparse

from train import evaluate_config


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate a GLiNER2 checkpoint against a config split (no retraining).")
    p.add_argument("--config", required=True, help="Training config YAML.")
    p.add_argument("--split", choices=["val", "test"], default="test", help="Which split to score.")
    p.add_argument("--checkpoint", help="Checkpoint dir (default: <output_dir>/best).")
    p.add_argument("--threshold", type=float, help="Override eval.threshold.")
    p.add_argument("--abstention-threshold", dest="abstention_threshold", type=float,
                   help="Override boundary_head.abstention_threshold (ships at 0.5). An "
                        "eval-time operating point over one trained model, like --decode-mode.")
    p.add_argument("--menu-negatives", dest="menu_negatives", type=int, default=20,
                   help="absent labels per dimension under --full-menu (default 20). "
                        "TRAINING injects negative_labels_per_dim -- 1 per dimension on "
                        "eb16 -- so 20 is NOT the condition the model was trained under, "
                        "and the gold menu (0) is not either. Set 1 to score at the "
                        "training dose.")
    p.add_argument("--full-menu", dest="full_menu", action="store_true",
                   help="Also score with the model's own default_schema as the menu, "
                        "emitting eval_fullmenu_* keys. Gold-menu precision is 1.0000 by "
                        "construction for event_type; this is the honest pass.")
    p.add_argument("--menu", help="Also score under this menu, beside the gold keys (MENU_SPEC.md): "
                                  "widened:K | corpus_full | app:<name or menu file>. Results under by_menu.")
    p.add_argument("--model-schema", action=argparse.BooleanOptionalAction, default=None, dest="model_schema",
                   help="Also score offering the checkpoint's exact config.json default_schema on every "
                        "record (including empty-gold records), emitting metrics['model_schema'].")
    p.add_argument("--batch-size", type=int, dest="batch_size",
                   help="Override eval.batch_size. Scores MUST NOT change with this -- if "
                        "they do, padding is leaking into the result. It exists because "
                        "eval blocks on a device sync per batch (model.py:1108, "
                        "keep.nonzero), so a larger batch amortises the same stall over "
                        "more documents.")
    p.add_argument("--record-field-threshold", dest="record_field_threshold", type=float,
                   help="Override boundary_head.record_field_threshold AND turn on "
                        "record_field_threshold_wins: the ARGUMENT gate, separate from the "
                        "record (instance) gate. Off, fields use the record gate (TODO 22).")
    p.add_argument("--record-field-min-pair-logit", dest="record_field_min_pair_logit", type=float,
                   help="Override boundary_head.record_field_min_pair_logit (use -inf to disable).")
    p.add_argument("--record-anchor-threshold", dest="record_anchor_threshold", type=float,
                   help="Override boundary_head.record_anchor_threshold AND turn on "
                        "record_anchor_threshold_wins, which is what makes it reachable: "
                        "without that flag the record gate is the SPAN gate and this value "
                        "changes nothing. Also clamps record_anchor_proposal_threshold, "
                        "since validate_boundary_head enforces proposal <= anchor and "
                        "would otherwise refuse any value below 0.2.")
    p.add_argument("--decode-mode", dest="decode_mode", choices=("greedy", "joint"),
                   help="Override boundary_head.decode_mode for this eval only. 'joint' "
                        "routes entities+relations through the joint_ie typed-constraint "
                        "beam over candidate scores; 'greedy' is the shipped per-query "
                        "decode. Same checkpoint either way -- that is the point. "
                        "Joint eval skips the model_schema pass.")
    p.add_argument("--joint-beam-width", type=int, dest="joint_beam_width",
                   help="Beam width for --decode-mode joint (default 16).")
    p.add_argument("--chunk-size", type=int, dest="chunk_size",
                   help="Override eval.chunk_size (word window); 0 = whole-doc (no chunking).")
    p.add_argument("--chunk-overlap", type=int, dest="chunk_overlap", help="Override eval.chunk_overlap.")
    gd = p.add_mutually_exclusive_group()
    gd.add_argument("--global-decode", dest="global_decode", action="store_true", default=None,
                    help="Force OneIE-style global event decoding on.")
    gd.add_argument("--no-global-decode", dest="global_decode", action="store_false",
                    help="Force it off (chunk + simple merge).")
    args = p.parse_args()

    overrides = {}
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.abstention_threshold is not None:
        overrides["abstention_threshold"] = args.abstention_threshold
    if args.full_menu:
        overrides["full_menu"] = True
        overrides["menu_negatives"] = args.menu_negatives
    if args.threshold is not None:
        overrides["threshold"] = args.threshold
    if args.record_field_threshold is not None:
        overrides["record_field_threshold"] = args.record_field_threshold
        overrides["record_field_threshold_wins"] = True
    if args.record_field_min_pair_logit is not None:
        overrides["record_field_min_pair_logit"] = args.record_field_min_pair_logit
    if args.record_anchor_threshold is not None:
        overrides["record_anchor_threshold"] = args.record_anchor_threshold
        overrides["record_anchor_threshold_wins"] = True
        overrides["record_anchor_proposal_threshold"] = args.record_anchor_threshold
    if args.decode_mode is not None:
        overrides["decode_mode"] = args.decode_mode
    if args.joint_beam_width is not None:
        overrides["joint_beam_width"] = args.joint_beam_width
    if args.chunk_size is not None:
        overrides["chunk_size"] = None if args.chunk_size == 0 else args.chunk_size
    if args.chunk_overlap is not None:
        overrides["chunk_overlap"] = args.chunk_overlap
    if args.global_decode is not None:
        overrides["global_decode"] = args.global_decode

    if args.menu:
        overrides["menu"] = args.menu
    if args.model_schema is not None:
        overrides["model_schema"] = args.model_schema
    evaluate_config(args.config, split=args.split, checkpoint=args.checkpoint, overrides=overrides)


if __name__ == "__main__":
    main()
