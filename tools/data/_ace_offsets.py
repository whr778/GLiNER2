"""Measure ACE character displacement without exporting text or source identifiers."""

import json
from collections import Counter
from functools import cached_property

from gliner2.training.ace_document import require_ace_document
from tools.data._split import dumps_record


def check_record(row):
    """Verify normalized spans and their links, both before writing and on reload."""
    require_ace_document(row, "ACE")
    if not row["input"].strip():
        raise ValueError("empty input")

    def span(m):
        return m["start"], m["end"]

    entities = {span(m) for m in row["_entity_mentions"]}
    clustered = {span(m) for c in row.get("coref_clusters", []) for m in c}
    if clustered != entities:
        raise ValueError("entity mentions and coreference spans disagree")
    for pair in row["_relation_mentions"]:
        head, tail = span(pair["head"]), span(pair["tail"])
        if head == tail or head not in entities or tail not in entities:
            raise ValueError("invalid directed relation endpoints")
    for event in row["output"].get("events", []):
        if len(set(map(span, event["triggers"]))) != len(event["triggers"]):
            raise ValueError("duplicate trigger in one event")


def scan_offsets(paths, parse, mode):
    """Audit every source pair. Only the correction mode retains validated rows."""
    records, findings = [], []
    checked = Counter()
    scanned = failed = 0
    for scanned, path in enumerate(paths, 1):
        issues = []
        try:
            row = parse(path, offset_issues=issues, correct_offsets=mode != "diagnose")
            if row is not None:
                row = json.loads(dumps_record(row))
                check_record(row)
            elif not issues:
                issues.append(dict(kind="missing_or_empty_source", applied=False))
        except (ValueError, OSError):
            issues.append(dict(kind="invalid_document", applied=False))
            row = None
        if issues:
            findings.append(dict(document=scanned, issues=issues))
        if row is None:
            failed += 1
            continue
        events = row["output"].get("events", [])
        checked.update(entities=len(row["_entity_mentions"]), relations=len(row["_relation_mentions"]),
                       coref=sum(map(len, row.get("coref_clusters", []))),
                       triggers=sum(len(e["triggers"]) for e in events),
                       arguments=sum(len(e["arguments"]) for e in events))
        if mode == "correct":
            records.append(row)
    issues = [issue for item in findings for issue in item["issues"]]
    report = dict(mode=mode, status="PASS" if scanned and not failed else "FAIL",
                  documents=scanned, failed_documents=failed, verified_spans=checked,
                  corrected=sum(i["applied"] for i in issues),
                  unresolved=sum(not i["applied"] for i in issues), findings=findings)
    return report, records if report["status"] == "PASS" else []


def project(cs, text, ldc_map):
    """Return inclusive APF coordinates and a half-open normalized span."""
    if cs is None:
        return None, None
    try:
        start, end = int(cs.get("START", "")), int(cs.get("END", ""))
    except ValueError:
        return None, None
    original = (start, end)
    last = next(reversed(ldc_map), -1)  # The SGML reader inserts positions in source order.
    if start < 0 or end < start or start > last:
        return original, None
    mapped = [ldc_map[k] for k in range(start, min(end, last) + 1) if k in ldc_map]
    if not mapped:
        return original, None
    left, right = mapped[0][0], mapped[-1][1]
    while left < right and text[left].isspace():
        left += 1
    while right > left and text[right - 1].isspace():
        right -= 1
    return original, (left, right) if left < right else None


def occurrences(text, surface):
    """Include overlapping occurrences."""
    if not surface:
        return
    pos = text.find(surface)
    while pos != -1:
        yield pos
        pos = text.find(surface, pos + 1)


class OffsetEvidence:
    """Only independently unique APF surfaces may establish a local displacement."""

    def __init__(self, root, text, ldc_map, normalize):
        self.root = root
        self.text = text
        self.ldc_map = ldc_map
        self.normalize = normalize

    @cached_property
    def anchors(self):
        anchors = set()
        for cs in self.root.iter("charseq"):
            _, span = project(cs, self.text, self.ldc_map)
            surface = self.normalize(cs.text or "")
            if not span or not surface or span[1] - span[0] != len(surface):
                continue
            hits = occurrences(self.text, surface)
            first = next(hits, None)
            if first is not None and next(hits, None) is None:
                anchors.add((*span, first - span[0]))
        return anchors

    def neighbors(self, start, end):
        """Require matching shifts on both sides, including any tied neighbors."""
        before = [(b, d) for a, b, d in self.anchors if b <= start]
        after = [(a, d) for a, b, d in self.anchors if a >= end]
        left = max((b for b, _ in before), default=None)
        right = min((a for a, _ in after), default=None)
        shifts = {d for b, d in before if b == left} | {d for a, d in after if a == right}
        if left is None or right is None or len(shifts) != 1:
            return None
        return left, right, shifts.pop()

    def measure(self, cs, kind, scope=None):
        """Propose only an exact, unique match inside a corroborated interval."""
        surface = self.normalize(cs.text or "") if cs is not None else ""
        original, span = project(cs, self.text, self.ldc_map)
        hits = list(occurrences(self.text, surface))
        shifts = sorted((pos - span[0] for pos in hits), key=abs) if span else []
        detail = dict(kind=kind, apf=original, projected=span, length=len(surface),
                      occurrences=len(hits), nearest_shifts=shifts[:5], correction=None)
        if not span or span[1] - span[0] != len(surface) or not hits:
            return detail
        evidence = self.neighbors(*span)
        if not evidence:
            return detail
        left, right, delta = evidence
        start, end = span[0] + delta, span[1] + delta
        if scope and not (scope[0] <= start and end <= scope[1]):
            return detail
        candidates = [p for p in hits if left + delta <= p and p + len(surface) <= right + delta]
        if delta and candidates == [start] and self.text[start:end] == surface:
            detail["correction"] = (start, end)
            detail["shift"] = delta
        return detail
