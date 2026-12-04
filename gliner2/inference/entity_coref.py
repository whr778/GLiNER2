"""Entity coreference at inference: cluster a document's mentions with the trained mention link.

Mentions are character spans ``{text, start, end}``. They are placed on the model's words and encoded
exactly as training and the readout do (``coref.attach`` -> ``collate_fn_inference`` -> ``_encode_core``
-> mean word states, tools/train/coref_readout.py), so the link scores what it was trained on. Clustering
is BEST ANTECEDENT: left to right, each mention joins the cluster of its highest-scoring earlier
mention when that logit clears the threshold. Joining every pair over the threshold would let one
ambiguous pronoun linked to two people merge them; best antecedent links each mention once.
Mentions the encoder window cannot hold are returned as singletons and counted.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

import torch

from gliner2.models.boundary.mention_link import mention_states
from gliner2.processing import coref

PRONOUNS = {"he", "she", "they", "him", "her", "them", "his", "their", "hers", "theirs", "its", "it", "we",
            "us", "our", "i", "me", "my", "you", "your", "who", "whom", "whose", "himself", "herself",
            "themselves", "itself"}

ZH_PRONOUNS = {"他", "她", "它", "他们", "她们", "它们", "我", "我们", "你", "你们", "其", "自己", "该"}

AR_PRONOUNS = {"هو", "هي", "هم", "هن", "هما", "أنا", "نحن", "أنت", "أنتم", "نفسه", "نفسها", "أنفسهم"}

MULTILINGUAL_PRONOUNS = PRONOUNS | ZH_PRONOUNS | AR_PRONOUNS

# Closed words in which 他/其/该 occur and are not pronouns. Measured on CMNEE and DuEE:
# 其中, 其他/其它, 其余, 土耳其, 尤其, 应该. A CJK boundary would also drop real
# pronouns in 他说 and 他表示, which have no space before the verb.
_ZH_FALSE_FRIENDS = (
    "其他", "其它", "其中", "其实", "其余", "其次", "及其", "与其",
    "应该", "不该", "活该", "理该", "该当", "其一", "其后",
    "土耳其", "尤其",
)


def _zh_false_friend_spans(text: str) -> list[tuple[int, int]]:
    """Spans of words that contain a Chinese pronoun character and are not pronouns."""
    found: list[tuple[int, int]] = []
    for word in _ZH_FALSE_FRIENDS:
        start = 0
        while True:
            at = text.find(word, start)
            if at < 0:
                break
            found.append((at, at + len(word)))
            start = at + len(word)
    return found


def _iter_event_argument_spans(events: dict[str, list] | None) -> list[tuple[int, int]]:
    if not isinstance(events, dict):
        return []
    found: set[tuple[int, int]] = set()
    for mentions in events.values():
        if not isinstance(mentions, list):
            continue
        for ev in mentions:
            if not isinstance(ev, dict):
                continue
            for arg in ev.get("arguments") or ():
                if not isinstance(arg, dict):
                    continue
                ent = arg.get("entity")
                if (
                    isinstance(ent, dict)
                    and isinstance(ent.get("start"), int)
                    and not isinstance(ent.get("start"), bool)
                    and isinstance(ent.get("end"), int)
                    and not isinstance(ent.get("end"), bool)
                    and ent["start"] < ent["end"]
                ):
                    found.add((ent["start"], ent["end"]))
    return sorted(found, key=lambda s: (s[0], -s[1]))


def candidate_mentions(
    text: str,
    entities: dict[str, list] | list[dict[str, list]] | None = None,
    events: dict[str, list] | None = None,
    *,
    extra_spans: Sequence[tuple[int, int]] | None = None,
    multilingual_pronouns: bool = False,
) -> list[dict]:
    """Predicted entity spans, event argument spans, optional proposer spans, then pronouns.

    Priority order: entity > event argument > ``extra_spans`` > pronoun.
    """
    if isinstance(entities, list):
        entities = entities[0] if entities and isinstance(entities[0], dict) else {}
    spans = sorted(
        {(sp["start"], sp["end"]) for v in (entities or {}).values() if isinstance(v, list)
         for sp in v if isinstance(sp, dict) and isinstance(sp.get("start"), int)
         and not isinstance(sp.get("start"), bool) and isinstance(sp.get("end"), int)
         and not isinstance(sp.get("end"), bool) and sp["start"] < sp["end"]},
        key=lambda s: (s[0], -s[1]),
    )
    taken: list[tuple[int, int]] = []
    for s, e in spans:
        if not any(a < e and s < b for a, b in taken):
            taken.append((s, e))
    for s, e in _iter_event_argument_spans(events):
        if not any(a < e and s < b for a, b in taken):
            taken.append((s, e))
    if extra_spans:
        for s, e in extra_spans:
            if isinstance(s, int) and isinstance(e, int) and 0 <= s < e <= len(text):
                if not any(a < e and s < b for a, b in taken):
                    taken.append((s, e))
    forms = PRONOUNS | {p.capitalize() for p in PRONOUNS}
    if multilingual_pronouns:
        forms = forms | AR_PRONOUNS
    for m in re.finditer(r"(?<!\w)(" + "|".join(sorted(forms, key=len, reverse=True)) + r")(?!\w)", text):
        if not any(a < m.end() and m.start() < b for a, b in taken):
            taken.append((m.start(), m.end()))
    if multilingual_pronouns:
        blocked = _zh_false_friend_spans(text)
        zh_pat = "|".join(sorted(ZH_PRONOUNS, key=len, reverse=True))
        for m in re.finditer(zh_pat, text):
            if any(a < m.end() and m.start() < b for a, b in blocked):
                continue
            if not any(a < m.end() and m.start() < b for a, b in taken):
                taken.append((m.start(), m.end()))
    return [{"text": text[s:e], "start": s, "end": e} for s, e in sorted(taken)]


def prune_unanchored_clusters(
    clusters: list[list[dict]],
    anchor_spans: Sequence[tuple[int, int]],
) -> list[list[dict]]:
    """Keep only clusters containing at least one mention overlapping ``anchor_spans``."""
    if not clusters or not anchor_spans:
        return []
    kept: list[list[dict]] = []
    for cluster in clusters:
        if any(
            isinstance(m.get("start"), int) and isinstance(m.get("end"), int)
            and any(a < m["end"] and m["start"] < b for a, b in anchor_spans)
            for m in cluster if isinstance(m, dict)
        ):
            kept.append(cluster)
    return kept


@torch.no_grad()
def link_logits(model, text: str, mentions: Sequence[dict]) -> tuple:
    """([P, P] link logits, indices into ``mentions`` of the P placed ones)."""
    batch = model.processor.collate_fn_inference(
        [(text, coref.attach({}, [[m] for m in mentions]))], architecture="boundary",
        max_len=None, event_records=True, ignore_missing_entities=True)
    placed = batch.coref_mentions[0] if batch.coref_mentions else []
    if len(placed) < 2:
        return torch.zeros(len(placed), len(placed)), [c for _, _, c in placed]
    core = model._encode_core(batch)
    states, mid = mention_states(core["text_states"][0], placed)
    return model.mention_link(states, mid).float().cpu(), [c for _, _, c in placed]


def best_antecedent(logits: torch.Tensor, threshold: float) -> list[int]:
    """Cluster id per row: each mention joins its best earlier mention when that logit >= threshold."""
    label = list(range(logits.shape[0]))
    for j in range(1, logits.shape[0]):
        i = int(logits[j, :j].argmax())
        if float(logits[j, i]) >= threshold:
            label[j] = label[i]
    return label


def resolve(model, text: str, mentions: Sequence[dict], threshold: float) -> list[list[dict]]:
    """Clusters of ``mentions`` (singletons included), in document order."""
    logits, idx = link_logits(model, text, mentions)
    label = {m: m for m in range(len(mentions))}
    for row, lab in zip(idx, best_antecedent(logits, threshold)):
        label[row] = idx[lab]
    groups: dict[int, list[dict]] = {}
    for m in range(len(mentions)):
        groups.setdefault(label[m], []).append(dict(mentions[m]))
    return list(groups.values())


@torch.no_grad()
def resolve_from_states(
    mention_link,
    doc_text_states: torch.Tensor,
    starts: Sequence[int],
    ends: Sequence[int],
    mentions: Sequence[dict],
    threshold: float,
) -> list[list[dict]]:
    """Cluster ``mentions`` directly from already-encoded document word states ``[W, H]``.

    Reuses the forward pass's ``core["text_states"][b, offset : offset + n_words]`` so
    in-engine entity coreference runs without re-tokenizing or re-encoding the document.
    """
    n_words = min(int(doc_text_states.shape[0]), len(starts), len(ends))
    placed = coref.word_mentions([[m] for m in mentions], starts, ends, n_words) if n_words > 0 else []
    label = {m: m for m in range(len(mentions))}
    if len(placed) >= 2 and mention_link is not None:
        states, mid = mention_states(doc_text_states[:n_words], placed)
        logits = mention_link(states, mid).float().cpu()
        idx = [c for _, _, c in placed]
        for row, lab in zip(idx, best_antecedent(logits, threshold)):
            label[row] = idx[lab]
    groups: dict[int, list[dict]] = {}
    for m in range(len(mentions)):
        groups.setdefault(label[m], []).append(dict(mentions[m]))
    return list(groups.values())
