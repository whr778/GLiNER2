"""Account for whole ACE documents excluded before per-language stratification."""

import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

from tools.data._split import normalize_group_key


LANGUAGES = {"eng": "English", "ara": "Arabic", "zho": "Chinese"}
ANNOTATION_ERRORS = {
    "entity", "entity_type", "entity_id", "relation_type", "relation_endpoints",
    "event_type", "trigger", "argument", "argument_role",
}


def can_quarantine(issues):
    """Never treat a missing source, parser failure or failed record check as bad gold."""
    unresolved = {i["kind"] for i in issues if not i["applied"]}
    return bool(unresolved) and unresolved <= ANNOTATION_ERRORS


def _excluded_gold(path, subtypes):
    """Count raw APF annotations, including those lost downstream of a broken endpoint."""
    tree = ET.parse(path)
    counts, labels = Counter(), set()
    for tag in ("entity", "relation", "event"):
        for node in tree.iter(tag):
            mentions = node.findall(f"{tag}_mention")
            if not mentions:
                continue
            name = node.get("TYPE", "").strip()
            subtype = node.get("SUBTYPE", "").strip()
            if name and subtypes[tag] and subtype:
                name += "." + subtype
            if name:
                labels.add(f"{tag}:{name}")
            if tag == "entity":
                counts["entities"] += len(mentions)
                counts["coref_clusters"] += 1
                counts["coref_pairs"] += len(mentions) * (len(mentions) - 1) // 2
            elif tag == "relation":
                counts["relations"] += len(mentions)
            else:
                counts["events"] += 1
                counts["triggers"] += len(mentions)
                for arg in node.iter("event_mention_argument"):
                    counts["arguments"] += 1
                    role = arg.get("ROLE", "").strip()
                    if name and role:
                        labels.add(f"role:{name}:{role}")
    return counts, labels


def _labels(row):
    yield from (f"entity:{m['label']}" for m in row["_entity_mentions"])
    yield from (f"relation:{m['label']}" for m in row["_relation_mentions"])
    for event in row["output"].get("events", []):
        name = event["event_type"]
        yield f"event:{name}"
        yield from (f"role:{name}:{a['role']}" for a in event["arguments"])


class Quarantine:
    """Track source ordinals, never copy or move licensed files."""

    def __init__(self, root, subtypes):
        self.root = root
        self.subtypes = subtypes
        self.folders = {name: code for code, name in LANGUAGES.items() if (root / name).is_dir()}
        single = next((code for code, name in LANGUAGES.items() if root.name == name), "single")
        self.rows = {code: [] for code in self.folders.values() or [single]}
        self.excluded = {code: [] for code in self.rows}
        self.annotations = {code: Counter() for code in self.rows}
        self.labels = {code: set() for code in self.rows}

    def add(self, ordinal, path, row, issues):
        if self.folders:
            code = self.folders.get(path.relative_to(self.root).parts[0])
            if code is None:
                raise ValueError("Unexpected adjudicated document outside ACE language folders")
        else:
            code = next(iter(self.rows))
        if row is not None:
            self.rows[code].append(row)
        elif can_quarantine(issues):
            counts, labels = _excluded_gold(path, self.subtypes)
            self.excluded[code].append(ordinal)
            self.annotations[code].update(counts)
            self.labels[code].update(labels)

    def verify(self, report, partitions):
        """Gate the entire output together, including duplicates across languages."""
        seen, kept_labels, languages = defaultdict(set), set(), {}
        totals = Counter()
        within = 0
        for code, splits in partitions.items():
            labels = set()
            sizes = {split: len(rows) for split, rows in splits.items()}
            totals.update(sizes)
            for split, rows in splits.items():
                for row in rows:
                    key = normalize_group_key(row["input"])
                    within += split in seen[key]
                    seen[key].add(split)
                    labels.update(_labels(row))
            kept_labels.update(labels)
            languages[code] = dict(
                excluded=len(self.excluded[code]), ordinals=self.excluded[code],
                excluded_annotations=self.annotations[code], splits=sizes,
                lost_labels=sorted(self.labels[code] - labels),
            )
        excluded = sum(map(len, self.excluded.values()))
        retained = sum(totals.values())
        across = sum(len(splits) > 1 for splits in seen.values())
        empty = [code for code, rows in self.rows.items() if not rows]
        report["quarantine"] = dict(
            excluded=excluded, retained=retained, languages=languages, splits=totals,
            lost_labels=sorted(set().union(*self.labels.values()) - kept_labels),
            unique_documents=len(seen), within_split_duplicates=within, cross_split_duplicates=across,
            unquarantinable=report["failed_documents"] - excluded, empty_languages=empty,
        )
        if (empty or within or across or excluded != report["failed_documents"]
                or retained + excluded != report["documents"]):
            report["status"] = "FAIL"
        elif excluded:
            report["status"] = "QUARANTINED"
