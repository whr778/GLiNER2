"""Text-free ACE boundary evidence for diagnosis and verified span repairs."""

import html
import unicodedata
from collections import Counter
from itertools import product


def _matches(text, start, stop, target, decode=False):
    """Compare all nine endpoint pairs, including the unmodified half-open slice."""
    matches = []
    for left, right in product((-1, 0, 1), repeat=2):
        a, b = start + left, stop + right
        if 0 <= a < b <= len(text):
            value = text[a:b]
            if (html.unescape(value) if decode else value) == target:
                matches.append((left, right))
    return matches


def _without_marks(text):
    return "".join(c for c in unicodedata.normalize("NFD", text)
                   if not unicodedata.category(c).startswith("M"))


def _comparison(value, target, normalize):
    """Report the first comparison that agrees; mark removal is diagnostic only."""
    if value is None:
        return "unavailable"
    if value == target:
        return "exact"
    if unicodedata.normalize("NFKC", value) == unicodedata.normalize("NFKC", target):
        return "nfkc"
    if normalize(value) == normalize(target):
        return "normalized"
    if _without_marks(value) == _without_marks(target):
        return "marks_only"
    return "different"


def _consensus(neighbors):
    """Tied nearest annotations must each have the same single exact adjustment."""
    if not neighbors:
        return "missing"
    if any(len(matches) != 1 for matches in neighbors):
        return "inconclusive"
    votes = {matches[0] for matches in neighbors}
    return votes.pop() if len(votes) == 1 else "conflict"


class BoundaryDiagnostics:
    """Compare original tagless SGML coordinates separately from normalized input."""

    def __init__(self, source, literal_escapes, evidence):
        self.source = source
        self.literal = literal_escapes
        self.evidence = evidence
        self.anchors = [
            (a, b, _matches(source, a, b + 1, target, self.literal))
            for (a, b), target in evidence.source_anchors() if 0 <= a <= b < len(source)
        ]

    def neighbors(self, start, end):
        """Use only disjoint, globally unique annotations on either side in APF order."""
        left = max((b for a, b, _ in self.anchors if b < start), default=None)
        right = min((a for a, b, _ in self.anchors if a > end), default=None)
        return (_consensus([m for a, b, m in self.anchors if b == left]),
                _consensus([m for a, b, m in self.anchors if a == right]))

    def measure(self, cs, issue):
        start, end = issue["apf"]
        target = cs.text
        text, mapping = self.evidence.text, self.evidence.ldc_map
        normalize = self.evidence.normalize
        surface = normalize(target)
        raw = None
        if 0 <= start <= end < len(self.source):
            raw = self.source[start:end + 1]
            if self.literal:
                raw = html.unescape(raw)
        source_matches = _matches(self.source, start, end + 1, target, self.literal)
        left, right = self.neighbors(start, end)
        span = issue["projected"]
        projected = text[slice(*span)] if span else None
        return dict(
            source=_comparison(raw, target, normalize),
            projected=_comparison(projected, surface, normalize),
            source_matches=source_matches,
            projected_matches=_matches(text, *span, surface) if span else None,
            left=left, right=right,
            corroborated=left == right and left in source_matches,
            split_start=start in mapping and mapping[start] == mapping.get(start - 1),
            split_end=end in mapping and mapping[end] == mapping.get(end + 1),
        )


def _pattern(matches):
    if matches is None:
        return "unavailable"
    if len(matches) != 1:
        return "multiple" if matches else "none"
    a, b = matches[0]
    return f"{a},{b}"


def _neighbor(vote):
    return vote if isinstance(vote, str) else _pattern([vote])


def boundary_summary(issues):
    """Count annotations, never dependent relation errors or applied corrections."""
    rows = [i["boundary"] for i in issues if "boundary" in i and not i["applied"]]
    summary = dict(annotations=len(rows))
    for key in ("source", "projected"):
        summary[key] = Counter(r[key] for r in rows)
        summary[key + "_matches"] = Counter(_pattern(r[key + "_matches"]) for r in rows)
    summary["corroborated"] = Counter(_pattern([r["left"]]) for r in rows if r["corroborated"])
    summary["plus_one_neighbors"] = Counter(
        f"{_neighbor(r['left'])}/{_neighbor(r['right'])}"
        for r in rows if r["source_matches"] == [(1, 1)]
    )
    for key in ("split_start", "split_end"):
        summary[key] = sum(r[key] for r in rows)
    return summary
