"""Convert Universal-NER/Pile-NER-definition to GLiNER2 JSONL.

Each record in Pile-NER-definition is a ShareGPT-style conversation:

    turns[0]: human  -> "Text: <passage>"
    turns[1]: gpt    -> "I've read this text."
    turns[2k+0]: human -> "What describes <DEFINITION> in the text?"
    turns[2k+1]: gpt   -> '["surface_1", "surface_2", ...]'   (or "[]")

Each pair of (human, gpt) turns after the first two is one entity-type
query whose "type" is a natural-language definition. The default writes
synthetic per-record keys (`e_0`, `e_1`, ...) and stores the definition
under ``entity_descriptions``. ``--phrase-keys`` instead uses the definition
phrase as the key, copied exactly (case included), and stores that same
string under ``entity_descriptions``. A phrase that repeats inside one
document keeps a single key; its span lists are concatenated in encounter
order and no span is dropped. Case-different phrases stay two keys.

``tools/data/run_all_converters.sh`` calls this script without
``--phrase-keys`` and writes ``data/pile_ner_def.jsonl``, so a reconversion
keeps the ``e_N`` corpus.

Empty answers (`[]`) are negative samples for the source GPT prompt and are
dropped here, since GLiNER2's training format only emits positive entities.

Usage::

    uv run python tools/data/convert_pile_ner_definition.py --out data/pile_ner_def.jsonl
    uv run python tools/data/convert_pile_ner_definition.py --out data/pile_ner_phrase.jsonl --phrase-keys
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _split import SplitWriter, add_split_args


def strip_definition(human_value: str) -> str | None:
    """Extract the definition from a 'What describes X in the text?' turn."""
    prefix = "What describes "
    suffix = " in the text?"
    if not (human_value.startswith(prefix) and human_value.endswith(suffix)):
        return None
    return human_value[len(prefix):-len(suffix)].strip()


def add_phrase(entities: dict, descriptions: dict, phrase: str, spans: list) -> bool:
    """Store ``spans`` under ``phrase``. A repeated phrase merges spans and returns True."""
    if phrase in entities:
        entities[phrase].extend(spans)
        return True
    entities[phrase] = list(spans)
    descriptions[phrase] = phrase
    return False


def rekey_output(output: dict) -> tuple[dict, int]:
    """Replace each entity key with its description phrase.

    Key order follows the source dict. Identical phrases in one record merge
    their span lists in that order. The description value is the phrase itself.
    Other output fields are copied through.
    """
    entities: dict[str, list] = {}
    descriptions: dict[str, str] = {}
    merges = 0
    for key, spans in output["entities"].items():
        if add_phrase(entities, descriptions, output["entity_descriptions"][key], spans):
            merges += 1
    rewritten = dict(output)
    rewritten["entities"] = entities
    rewritten["entity_descriptions"] = descriptions
    return rewritten, merges


def convert_record(record: dict, phrase_keys: bool = False) -> dict | None:
    """Convert one Pile-NER record to a GLiNER2 record; None if no positive entities.

    ``phrase_keys`` defaults off. On, the definition phrase replaces ``e_N``.
    """
    turns = record.get("conversations") or []
    if len(turns) < 3:
        return None
    text_turn = turns[0].get("value", "")
    if not text_turn.startswith("Text: "):
        return None
    text = text_turn[len("Text: "):]

    entities: dict[str, list[str]] = {}
    descriptions: dict[str, str] = {}
    next_key = 0

    qa_turns = turns[2:]
    for i in range(0, len(qa_turns) - 1, 2):
        human = qa_turns[i].get("value", "")
        gpt = qa_turns[i + 1].get("value", "")
        definition = strip_definition(human)
        if not definition:
            continue
        try:
            spans = json.loads(gpt)
        except json.JSONDecodeError:
            continue
        if not isinstance(spans, list) or not spans:
            continue

        # Verbatim filter
        spans = [s for s in spans if isinstance(s, str) and s in text]
        # Dedupe preserving order
        seen: set[str] = set()
        spans = [s for s in spans if not (s in seen or seen.add(s))]
        if not spans:
            continue

        key = f"e_{next_key}"
        next_key += 1
        entities[key] = spans
        descriptions[key] = definition

    if not entities:
        return None

    output = {"entities": entities, "entity_descriptions": descriptions}
    if phrase_keys:
        output, _merges = rekey_output(output)
    return {"input": text, "output": output}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path,
                        help="Output JSONL base path (writes <base>.train.jsonl, "
                             ".val.jsonl, .test.jsonl).")
    parser.add_argument("--max-records", type=int, default=-1,
                        help="Maximum input records to read (-1 = all)")
    parser.add_argument("--repo", default="Universal-NER/Pile-NER-definition",
                        help="HuggingFace dataset repo")
    parser.add_argument("--phrase-keys", action="store_true",
                        help="Use each definition phrase as the entity key. "
                             "Default: e_0, e_1, ... with the phrase in entity_descriptions.")
    add_split_args(parser)
    args = parser.parse_args()

    from datasets import load_dataset

    print(f"Streaming {args.repo}...")
    print(f"keys={'phrase' if args.phrase_keys else 'e_N'}")
    ds = load_dataset(args.repo, split="train", streaming=True)

    emitted = 0
    skipped_empty = 0
    total_entities = 0

    with SplitWriter(args.out, ratios=args.split_ratios, seed=args.split_seed) as writer:
        for idx, record in enumerate(ds):
            if 0 <= args.max_records <= idx:
                break
            converted = convert_record(record, phrase_keys=args.phrase_keys)
            if converted is None:
                skipped_empty += 1
                continue
            writer.write(converted)
            emitted += 1
            total_entities += sum(len(v) for v in converted["output"]["entities"].values())

            if emitted % 2000 == 0:
                print(f"  emitted={emitted}  skipped_empty={skipped_empty}  entities={total_entities}")

    print(f"Done. emitted={emitted} skipped_empty={skipped_empty} "
          f"total_entities={total_entities} {writer.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
