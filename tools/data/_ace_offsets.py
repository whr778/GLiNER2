"""Measure ACE character displacement without exporting text or source identifiers."""

import json
import unicodedata
from collections import Counter
from functools import cached_property

from gliner2.training.ace_document import require_ace_document
from tools.data._ace_boundaries import boundary_summary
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


def scan_offsets(paths, parse, mode, *, quarantine=None):
    """Audit every source pair before publishing any records."""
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
        if quarantine is not None:
            quarantine.add(scanned, path, row, issues)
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
        if mode == "correct" and quarantine is None:
            records.append(row)
    issues = [issue for item in findings for issue in item["issues"]]
    shifts = Counter(i["apf_shift"] for i in issues if i["applied"] and "apf_shift" in i)
    repairs = Counter(i.get("boundary_repair") for i in issues if i["applied"])
    report = dict(mode=mode, status="PASS" if scanned and not failed else "FAIL",
                  documents=scanned, failed_documents=failed, verified_spans=checked,
                  corrected=sum(i["applied"] for i in issues),
                  apf_minus_one=shifts[-1], apf_plus_one=shifts[1],
                  cluster_end=repairs["cluster_end"], local_plus_one=repairs["local_plus_one"],
                  boundaries=boundary_summary(issues),
                  unresolved=sum(not i["applied"] for i in issues), findings=findings)
    return report, records if report["status"] == "PASS" else []


def _coordinates(cs):
    if cs is None:
        return None
    try:
        return int(cs.get("START", "")), int(cs.get("END", ""))
    except ValueError:
        return None


def project(cs, text, ldc_map, *, apf_shift=0):
    """Shift inclusive source coordinates before mapping and trimming; retain the originals."""
    original = _coordinates(cs)
    if original is None:
        return None, None
    start, end = original
    if start < 0 or end < start:
        return original, None
    start += apf_shift
    end += apf_shift
    last = next(reversed(ldc_map), -1)  # The SGML reader inserts positions in source order.
    if start < 0 or start > last or (apf_shift and end > last):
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
    """Use independently located annotations to measure source and normalized shifts."""

    def __init__(self, root, text, ldc_map, normalize):
        self.root = root
        self.text = text
        self.ldc_map = ldc_map
        self.normalize = normalize

    @cached_property
    def unique_annotations(self):
        """Locate independent evidence without relying on any proposed offset adjustment."""
        unique = []
        for cs in self.root.iter("charseq"):
            surface = self.normalize(cs.text or "")
            hits = occurrences(self.text, surface)
            first = next(hits, None)
            if first is not None and next(hits, None) is None:
                unique.append((cs, (first, first + len(surface))))
        return unique

    def source_anchors(self):
        """Yield unnormalized targets with their original inclusive APF endpoints."""
        for cs, _ in self.unique_annotations:
            original = _coordinates(cs)
            if original is not None:
                yield original, cs.text

    @cached_property
    def anchors(self):
        anchors = set()
        for cs, (first, end) in self.unique_annotations:
            _, span = project(cs, self.text, self.ldc_map)
            if span and span[1] - span[0] == end - first:
                anchors.add((*span, first - span[0]))
        return anchors

    @cached_property
    def apf_votes(self):
        """Only a unique winning source shift can vote, including the unchanged control."""
        votes = set()
        for cs, exact in self.unique_annotations:
            matches = []
            for delta in (-1, 0, 1):
                original, span = project(cs, self.text, self.ldc_map, apf_shift=delta)
                if span == exact:
                    matches.append(delta)
            if len(matches) == 1:
                votes.add((*original, matches[0]))
        return sorted(votes, key=lambda vote: vote[1])

    def independent_votes(self, original):
        """Exclude the target and count disjoint APF intervals, not copies of a head or extent."""
        counts = Counter()
        last = {}
        for start, end, delta in self.apf_votes:
            if start <= original[1] and end >= original[0]:
                continue
            if start > last.get(delta, -1):
                counts[delta] += 1
                last[delta] = end
        return counts

    def source_correction(self, cs, surface, scope, votes):
        """Require two independent votes and no support for another source convention."""
        if len(votes) != 1:
            return None
        delta = next(iter(votes))
        if not delta or votes[delta] < 2:
            return None
        return self._shifted_span(cs, surface, scope, delta)

    def _shifted_span(self, cs, surface, scope, delta):
        """Verify the adjusted source interval against the actual normalized input."""
        _, candidate = project(cs, self.text, self.ldc_map, apf_shift=delta)
        if not candidate:
            return None
        start, end = candidate
        if scope and not (scope[0] <= start and end <= scope[1]):
            return None
        if self.text[start:end] == surface:
            return candidate, delta
        return None

    def boundary_correction(self, cs, issue, scope):
        """Preserve an exact source end or use an independently bracketed +1 shift."""
        boundary = issue["boundary"]
        surface = self.normalize(cs.text)
        if boundary["source"] == "exact":
            if boundary["split_start"] or not boundary["split_end"] or not issue["projected"]:
                return
            start, stop = issue["projected"]
            end = start + len(surface)
            cluster_start, cluster_end = self.ldc_map[issue["apf"][1]]
            if not (cluster_start < end < stop == cluster_end):
                return
            if scope and not (scope[0] <= start and end <= scope[1]):
                return
            if self.text[start:end] == surface and all(unicodedata.combining(c) for c in self.text[end:stop]):
                issue.update(correction=(start, end), boundary_repair="cluster_end")
            return

        if boundary["source_matches"] != [(1, 1)] or not boundary["corroborated"]:
            return
        if issue["apf"][0] < 0 or issue["apf_votes"]["-1"]:
            return
        shifted = self._shifted_span(cs, surface, scope, 1)
        if shifted:
            issue.update(correction=shifted[0], apf_shift=1, boundary_repair="local_plus_one")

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
        """Try a corroborated APF shift before the local normalized-coordinate repair."""
        surface = self.normalize(cs.text or "") if cs is not None else ""
        original, span = project(cs, self.text, self.ldc_map)
        hits = list(occurrences(self.text, surface))
        shifts = sorted((pos - span[0] for pos in hits), key=abs) if span else []
        detail = dict(kind=kind, apf=original, projected=span, length=len(surface),
                      occurrences=len(hits), nearest_shifts=shifts[:5], correction=None)
        if not original or not hits:
            return detail
        votes = self.independent_votes(original)
        detail["apf_votes"] = {str(d): votes[d] for d in (-1, 0, 1)}
        source = self.source_correction(cs, surface, scope, votes)
        if source:
            detail["correction"], detail["apf_shift"] = source
            return detail
        if not span or span[1] - span[0] != len(surface):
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
