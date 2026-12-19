"""Input contract for document-level ACE supervision, before label mapping."""


def require_ace_document(record: dict, source: str) -> None:
    """Reject mention-level and lossy reconstructions before they become training gold."""
    output = record.get("output") or {}
    if record.get("_ace_document") is not True or "clusters" in record or any(
        key in output for key in ("event_facts", "entity_facts", "relation_facts", "clusters")
    ):
        raise ValueError(
            f"{source}: expected merged ACE document gold, not Office or mention-level data. "
            "Rebuild with convert_ace2005.py --offsets --merge-event-mentions."
        )
    text = record["input"]

    def check_span(span):
        if isinstance(span, dict):
            start, end = span["start"], span["end"]
            if 0 <= start < end <= len(text) and text[start:end] == span["text"]:
                return
        raise ValueError(f"{source}: missing or inconsistent ACE document span")

    owners = set()
    for event in output.get("events", []):
        owner = event.get("event_id")
        if not owner or owner in owners or not event.get("triggers"):
            raise ValueError(f"{source}: expected one trigger group per ACE event ID")
        owners.add(owner)
        for trigger in event["triggers"]:
            check_span(trigger)
        for argument in event["arguments"]:
            check_span(argument["entity"])
    for cluster in record.get("coref_clusters", []):
        for mention in cluster:
            check_span(mention)
    entities = record.get("_entity_mentions", [])
    relations = record.get("_relation_mentions", [])
    for entity in entities:
        check_span(entity)
    for relation in relations:
        check_span(relation["head"])
        check_span(relation["tail"])
    entity_gold = {(label, value) for label, values in output.get("entities", {}).items() for value in values}
    relation_gold = {(label, pair["head"], pair["tail"])
                     for rel in output.get("relations", []) for label, pair in rel.items()}
    if entity_gold != {(m["label"], m["text"]) for m in entities}:
        raise ValueError(f"{source}: _entity_mentions do not match ACE entity gold")
    if relation_gold != {(m["label"], m["head"]["text"], m["tail"]["text"]) for m in relations}:
        raise ValueError(f"{source}: _relation_mentions do not match ACE relation gold")
