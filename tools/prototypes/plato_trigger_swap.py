"""Self-swap ceiling for a Plato's Key trigger-state swap.

The post's reference is a within-model swap: write one trigger's hidden state
onto another trigger and see whether the arguments follow the state. A
matched-norm noise replacement is the control. Ordinary decode leaves
``_plato_anchor_swap`` unset.

This is not a cross-model rotation. If the self-swap does not move arguments
more than noise, a rotation fitted between two models has no ceiling to beat.
"""

from __future__ import annotations

import argparse
import json
from typing import Dict, List, Tuple

TEXTS = [
    "A bomb killed three soldiers in Aleppo. A shooting killed two guards in Paris.",
    "The quake injured fifty people in Hatay. The blast injured twelve people in Kyiv.",
    "Fire killed four workers in Houston. Smoke killed one resident in Tampa.",
]
SCHEMA = {
    "Killed": ["Victim", "Place"],
    "Injured": ["Victim", "Place"],
}


def _surface(value):
    if isinstance(value, dict):
        return value.get("text", value.get("entity"))
    return value


def _arg_sets(prediction: Dict) -> Dict[Tuple, set]:
    """Arguments keyed by trigger. The formatted block is ``event_extraction``."""
    block = prediction.get("event_extraction") or {}
    grouped: Dict[Tuple, set] = {}
    for event_type, events in block.items():
        for event in events or []:
            triggers = event.get("triggers") or []
            if not triggers:
                continue
            trigger = triggers[0]
            if isinstance(trigger, dict):
                key = (
                    event_type,
                    trigger.get("start"),
                    trigger.get("end"),
                    trigger.get("text", _surface(trigger)),
                )
            else:
                key = (event_type, None, None, str(trigger))
            args = grouped.setdefault(key, set())
            for argument in event.get("arguments") or []:
                if isinstance(argument, dict):
                    args.add((argument.get("role"), _surface(argument.get("entity"))))
                else:
                    args.add(("argument", str(argument)))
    return grouped


def _overlap(left: set, right: set) -> int:
    return len(left & right)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="/Volumes/Development/tmp/gliner2-eb23a",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threshold", type=float, default=0.3)
    args = parser.parse_args()

    from gliner2 import AutoExtractor

    print(f"[plato] loading {args.model} on {args.device}", flush=True)
    model = AutoExtractor.from_pretrained(args.model, map_location=args.device)
    print("[plato] loaded", flush=True)
    head = model.record_decoder
    schema = model.create_schema().events(SCHEMA)
    rows = []
    for text in TEXTS:
        arms = {}
        proofs = {}
        for mode in (None, "swap", "noise"):
            head._plato_anchor_swap = mode
            head._plato_proof = None
            head._plato_proofs = []
            prediction = model.extract(
                text, schema, threshold=args.threshold, include_spans=True
            )
            arms[mode or "identity"] = _arg_sets(prediction)
            proofs[mode or "identity"] = list(head._plato_proofs)
        head._plato_anchor_swap = None
        identity = arms["identity"]
        row = {
            "text": text,
            "identity": {str(k): sorted(v) for k, v in identity.items()},
            "swap": {str(k): sorted(v) for k, v in arms["swap"].items()},
            "noise": {str(k): sorted(v) for k, v in arms["noise"].items()},
            "proof_swap": proofs["swap"],
            "proof_noise": proofs["noise"],
        }
        keys = list(identity)
        if len(keys) >= 2:
            a, b = keys[0], keys[1]
            swap_follows = _overlap(arms["swap"].get(a, set()), identity[b])
            swap_stays = _overlap(arms["swap"].get(a, set()), identity[a])
            noise_follows = _overlap(arms["noise"].get(a, set()), identity[b])
            noise_stays = _overlap(arms["noise"].get(a, set()), identity[a])
            row["trigger_a"] = str(a)
            row["swap_follows_other"] = swap_follows
            row["swap_stays"] = swap_stays
            row["noise_follows_other"] = noise_follows
            row["noise_stays"] = noise_stays
        else:
            row["trigger_a"] = None
            row["swap_follows_other"] = None
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    fired = sum(
        1 for row in rows for proof in (row["proof_swap"] or []) if proof.get("changed")
    )
    followed = sum(
        1 for row in rows
        if row["swap_follows_other"] is not None
        and row["swap_follows_other"] > row["swap_stays"]
        and row["swap_follows_other"] > row["noise_follows_other"]
    )
    print(
        f"[plato] docs={len(rows)} swap_fired={fired} "
        f"args_followed_other_trigger={followed}",
        flush=True,
    )


if __name__ == "__main__":
    main()
