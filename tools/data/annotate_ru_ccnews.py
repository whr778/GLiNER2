"""Annotate Russian Common Crawl news with Grok 4.7: five tasks, then coref.

Labels stay English, matching cc_news_haiku45. Spans must be verbatim slices
of the Russian article. Coreference uses Russian pronouns; the model clusters
numbered mentions and never writes a span.

Writes one JSONL line per finished document and skips keys already in
``--out``, so a later buy appends. Needs ``XAI_API_KEY``. Nothing is sent
with ``--dry-run``.

    .venv/bin/python tools/data/annotate_ru_ccnews.py \\
        --raw data/cc_news_ru_1000_raw.jsonl \\
        --out data/cc_news_ru_grok47.jsonl --limit 3
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _split import dumps_record, normalize_group_key  # noqa: E402
from annotation import rules  # noqa: E402
from annotation.notice import COPYRIGHT  # noqa: E402
from annotate_coref import clusters, parse as parse_clusters, render  # noqa: E402
from annotate_long_news import (  # noqa: E402
    CLASSIFICATION_TASKS, ENTITY_SEEDS, EVENT_SEEDS, RELATION_SEEDS,
    STRUCTURE_SEEDS, _parse_why, clean,
)

MODEL = "grok-4.7"
BASE_URL = "https://api.x.ai/v1"
# Public xAI rates below 200k prompt tokens, USD per million tokens.
PRICE_IN = 2.00
PRICE_OUT = 6.00
# Personal pronouns and the который series. "что" and "это" match too widely.
PRONOUNS = {
    "он", "она", "оно", "они", "его", "её", "ее", "ему", "ей", "им", "их",
    "него", "неё", "нее", "ним", "ней", "них", "себя", "себе", "собой",
    "свой", "своя", "своё", "свое", "свои",
    "который", "которая", "которое", "которые", "которого", "которой",
    "которому", "которым", "которых", "которую",
}

SYSTEM = (
    "You annotate Russian news articles for an information-extraction dataset."
) + " " + rules("json_only", "verbatim", "no_inference", "minority", "ambiguity",
                "uncertain_field")

USER = """Annotate this Russian news article for five tasks at once.

TWO LANGUAGES, DELIBERATELY. Every LABEL — entity types, relation names, event types, roles, classification answers, structure and field names — must be in ENGLISH. Every SPAN you copy out of the article must stay in the article's own Russian, character for character.

CRITICAL RULE — copy spans verbatim. Do not translate, normalise, reformat, or add words. If you cannot find an exact span, omit that item.

1. "entities" — a map of English entity type to the list of Russian surfaces. Types are lowercase. Use these where they fit and add others in the same style when they do not: {entity_seeds}

2. "relations" — a list of {{"relation": "...", "head": "...", "tail": "..."}}. The relation name is English snake_case. Head and tail are verbatim Russian spans. Common names: {relation_seeds}

3. "events" — a list of {{"event_type": "...", "triggers": ["..."], "arguments": [{{"role": "...", "entity": "..."}}]}}. Event types are English and dotted, e.g. {event_seeds}. Roles are English words such as Agent, Victim, Place, Time. Triggers and argument entities are verbatim Russian spans. Omit an event that has no trigger in the text.

4. "classifications" — an object mapping EACH task below to exactly one of its English labels. Answer every task. Do not invent labels.
{classification_block}

5. "structures" — a list of records, each {{"record_name": {{"field": "value"}}}}. Record and field names are English snake_case. Values are verbatim Russian spans. Emit a record only when the article states a compact set of facts that belong together. Common records: {structure_seeds}

Reply as one JSON object:
{{"entities": {{}}, "relations": [], "events": [], "classifications": {{}}, "structures": []}}

ARTICLE:
{text}"""

COREF_SYSTEM = (
    "You resolve entity coreference in Russian news text."
) + " " + rules("json_only", "coreference")
COREF_USER = """In the text below, candidate mentions are tagged <m id=N>...</m>. Group the ids that refer to the same entity.

Reply as {{"clusters": [[id, id, ...], ...]}} listing only groups of 2 or more ids; every id not listed is its own entity. An id appears in at most one group.

Text:
{text}"""


def load_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                text = json.loads(line).get("input")
                if isinstance(text, str):
                    keys.add(normalize_group_key(text))
    return keys


def load_raw(path: Path, limit: int, exclude: set[str]) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            text = rec.get("input") or ""
            if not text.strip() or normalize_group_key(text) in exclude:
                continue
            rows.append(rec)
            if limit and len(rows) >= limit:
                break
    return rows


def mention_spans(text: str, names: set[str]) -> list[dict]:
    forms = {n for n in names if n} | PRONOUNS | {p[:1].upper() + p[1:] for p in PRONOUNS}
    pattern = "|".join(sorted((re.escape(f) for f in forms if f), key=len, reverse=True))
    spans = []
    for m in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)", text):
        if spans and m.start() < spans[-1]["end"]:
            continue
        spans.append({"start": m.start(), "end": m.end(), "text": text[m.start():m.end()]})
    return spans


def five_task_prompt(text: str) -> str:
    block = "\n".join(f"   - {t}: {', '.join(v)}" for t, v in CLASSIFICATION_TASKS.items())
    return USER.format(
        text=text,
        entity_seeds=", ".join(ENTITY_SEEDS),
        relation_seeds=", ".join(RELATION_SEEDS),
        event_seeds=", ".join(EVENT_SEEDS),
        structure_seeds=", ".join(STRUCTURE_SEEDS),
        classification_block=block,
    )


def client():
    key = os.environ.get("XAI_API_KEY") or os.environ.get("XAI_KEY")
    if not key:
        raise SystemExit("XAI_API_KEY or XAI_KEY is not set. Nothing was sent.")
    from openai import OpenAI
    return OpenAI(base_url=BASE_URL, api_key=key)


def _reason(exc: BaseException) -> str:
    """Class and status code only. The message can echo a request and must not be printed."""
    status = getattr(exc, "status_code", None)
    name = type(exc).__name__
    return f"{name}:{status}" if status else name


def _usage(usage) -> tuple[int, int, int]:
    tin = int(getattr(usage, "prompt_tokens", 0) or 0)
    tout = int(getattr(usage, "completion_tokens", 0) or 0)
    details = getattr(usage, "completion_tokens_details", None)
    reasoning = int(getattr(details, "reasoning_tokens", 0) or 0) if details else 0
    return tin, tout, reasoning


def complete(api, system: str, user: str, max_tokens: int, effort: str) -> tuple[str, int, int, int, int]:
    resp = api.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        extra_body={"reasoning_effort": effort},
    )
    usage = resp.usage
    tin, tout, reasoning = _usage(usage)
    # xAI's own meter. 1e10 ticks = $1. Reasoning is not inside completion_tokens.
    ticks = int(getattr(usage, "cost_in_usd_ticks", 0) or 0)
    return (resp.choices[0].message.content or ""), tin, tout, reasoning, ticks


def annotate_one(api, rec: dict, max_tokens: int, effort: str) -> tuple[dict | None, str, int, int, int, int]:
    text = rec["input"]
    try:
        raw, tin, tout, reasoning, ticks = complete(
            api, SYSTEM, five_task_prompt(text), max_tokens, effort)
    except Exception as exc:
        return None, _reason(exc), 0, 0, 0, 0
    obj, reason = _parse_why(raw)
    if obj is None:
        return None, reason, tin, tout, reasoning, ticks
    output, kept, dropped = clean(obj, text)
    if not output:
        return None, "no_verbatim", tin, tout, reasoning, ticks
    names = set()
    for surfaces in (output.get("entities") or {}).values():
        names.update(surfaces)
    for event in output.get("events") or []:
        for arg in event.get("arguments") or []:
            if arg.get("entity"):
                names.add(arg["entity"])
    cands = mention_spans(text, names)
    coref: list = []
    coref_status = "too_few_mentions"
    if len(cands) >= 2:
        try:
            marked = render(text, cands)
            craw, cin, cout, creason, cticks = complete(
                api, COREF_SYSTEM, COREF_USER.format(text=marked), 4000, effort)
            ticks += cticks
            tin, tout, reasoning = tin + cin, tout + cout, reasoning + creason
            labels = parse_clusters(craw, len(cands))
            if labels is None:
                coref_status = "coref_unusable"
            else:
                coref = clusters(labels, cands)
                bad = any(text[m["start"]:m["end"]] != m["text"] for g in coref for m in g)
                coref_status = "coref_not_a_slice" if bad else "ok"
                if bad:
                    coref = []
        except Exception as exc:
            coref_status = _reason(exc)
    row = {
        "input": text,
        "output": output,
        "coref_clusters": coref,
        "source": rec.get("source") or {},
        "provenance": {"model": MODEL, "annotator": "annotate_ru_ccnews.py",
                       "reasoning_effort": effort,
                       "verbatim_kept": kept, "verbatim_dropped": dropped,
                       "coref": coref_status,
                       "notice": COPYRIGHT},
    }
    status = "ok" if coref_status in ("ok", "too_few_mentions") else "partial"
    return row, status, tin, tout, reasoning, ticks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/cc_news_ru_grok47.jsonl"))
    ap.add_argument("--limit", type=int, default=0, help="0 means every raw row not already in --out")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=8000)
    ap.add_argument("--reasoning-effort", default="low", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--max-usd", type=float, default=0.0,
                    help="Stop once xAI's own meter reaches this many dollars. 0 means no cap.")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    held = load_keys(args.out)
    rows = load_raw(args.raw, args.limit, held)
    chars = sum(len(r["input"]) for r in rows)
    print(f"[ru-ann] {len(rows)} documents to annotate, {len(held)} already in {args.out}, "
          f"{chars:,} characters", flush=True)
    if args.dry_run or not rows:
        tin = chars / 4.08 + len(rows) * 2500
        tout = chars * 0.315 / 3.0 * 1.35 + len(rows) * 400
        print(f"[ru-ann] DRY estimate at ${PRICE_IN:.2f}/${PRICE_OUT:.2f} per million: "
              f"~${tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT:.2f} "
              f"(five tasks plus one coref call; thinking tokens would add to output)")
        return 0

    api = client()
    lock = threading.Lock()
    stats: Counter = Counter()
    tokens = {"in": 0, "out": 0, "reasoning": 0, "ticks": 0}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fh = args.out.open("a", encoding="utf-8")

    def work(rec: dict):
        return annotate_one(api, rec, args.max_tokens, args.reasoning_effort)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, rec) for rec in rows]
        for fut in as_completed(futures):
            row, reason, tin, tout, reasoning, ticks = fut.result()
            with lock:
                tokens["in"] += tin
                tokens["out"] += tout
                tokens["reasoning"] += reasoning
                tokens["ticks"] += ticks
                stats[reason] += 1
                if row is not None:
                    fh.write(dumps_record(row) + "\n")
                    fh.flush()
                done = sum(stats.values())
                spent = tokens["ticks"] / 1e10
                print(f"[ru-ann] {done}/{len(rows)} {reason} effort={args.reasoning_effort} "
                      f"in={tokens['in']:,} out={tokens['out']:,} "
                      f"reasoning={tokens['reasoning']:,} ${spent:.4f}", flush=True)
                if args.max_usd and spent >= args.max_usd:
                    for pending in futures:
                        pending.cancel()
                    print(f"[ru-ann] stopped at ${spent:.2f}, cap ${args.max_usd:.2f}", flush=True)
                    break
    fh.close()
    print(f"[ru-ann] {dict(stats)}")
    print(f"[ru-ann] {args.out}")
    return 0 if stats["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
