"""Gates for the case graph. A disagreement with no shared surface must not contradict."""

from tools.prototypes.case_graph import (
    CASE_IDS,
    CONTROL_IDS,
    RAW_DEV,
    build_case,
    load_raw,
)


def test_same_surface_in_two_documents_corroborates_and_keeps_span_and_score():
    graph = build_case(
        [
            {
                "doc_id": "a",
                "events": [
                    {
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [
                            {"role": "Victim", "entity": "Anna M.", "start": 4, "end": 11, "score": 0.8}
                        ],
                    }
                ],
            },
            {
                "doc_id": "b",
                "events": [
                    {
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [
                            {"role": "Victim", "entity": "anna m.", "start": 0, "end": 7, "score": 0.6}
                        ],
                    }
                ],
            },
        ]
    )
    assert len(graph["corroboration"]) == 1
    assert graph["contradiction"] == []
    item = graph["corroboration"][0]
    assert item["surface"] == "anna m."
    assert item["documents"] == ["a", "b"]
    assert [(edge["doc_id"], edge["start"], edge["end"], edge["score"]) for edge in item["support"]] == [
        ("a", 4, 11, 0.8),
        ("b", 0, 7, 0.6),
    ]


def test_shared_anchor_and_a_different_filler_is_a_contradiction():
    graph = build_case(
        [
            {
                "doc_id": "a",
                "events": [
                    {
                        "id": "e1",
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [
                            {"role": "Victim", "entity": "Anna M."},
                            {"role": "Place", "entity": "station"},
                        ],
                    }
                ],
            },
            {
                "doc_id": "b",
                "events": [
                    {
                        "id": "e2",
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [
                            {"role": "Victim", "entity": "Anna M."},
                            {"role": "Place", "entity": "airport"},
                        ],
                    }
                ],
            },
        ]
    )
    assert len(graph["corroboration"]) == 1
    assert graph["corroboration"][0]["role"] == "Victim"
    assert len(graph["contradiction"]) == 1
    item = graph["contradiction"][0]
    assert item["role"] == "Place"
    assert item["anchor"] == [{"role": "Victim", "surface": "anna m."}]
    assert item["left"]["surfaces"] == ["station"]
    assert item["right"]["surfaces"] == ["airport"]


def test_disagreement_without_a_shared_anchor_is_not_a_contradiction():
    graph = build_case(
        [
            {
                "doc_id": "a",
                "events": [
                    {
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [
                            {"role": "Victim", "entity": "Anna M."},
                            {"role": "Place", "entity": "station"},
                        ],
                    }
                ],
            },
            {
                "doc_id": "b",
                "events": [
                    {
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [
                            {"role": "Victim", "entity": "Markus K."},
                            {"role": "Place", "entity": "airport"},
                        ],
                    }
                ],
            },
        ]
    )
    assert graph["corroboration"] == []
    assert graph["contradiction"] == []


def test_one_document_does_not_corroborate_itself():
    graph = build_case(
        [
            {
                "doc_id": "a",
                "events": [
                    {
                        "id": "e1",
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [{"role": "Victim", "entity": "Anna M."}],
                    },
                    {
                        "id": "e2",
                        "event_type": "Life.Die.Unspecified",
                        "arguments": [{"role": "Victim", "entity": "Anna M."}],
                    },
                ],
            }
        ]
    )
    assert graph["corroboration"] == []
    assert graph["contradiction"] == []


def test_extraction_block_is_read_with_its_span_and_score():
    graph = build_case(
        [
            {
                "doc_id": "a",
                "event_extraction": {
                    "Life.Die.Unspecified": [
                        {
                            "triggers": [{"text": "killed", "start": 10, "end": 16}],
                            "arguments": [
                                {
                                    "role": "Victim",
                                    "entity": {"text": "Anna M.", "start": 0, "end": 7, "confidence": 0.4},
                                }
                            ],
                        }
                    ]
                },
            },
            {
                "doc_id": "b",
                "event_extraction": {
                    "Life.Die.Unspecified": [
                        {
                            "arguments": [
                                {
                                    "role": "Victim",
                                    "entity": {"text": "Anna M.", "start": 3, "end": 10, "confidence": 0.9},
                                }
                            ],
                        }
                    ]
                },
            },
        ]
    )
    assert len(graph["corroboration"]) == 1
    scores = sorted(edge["score"] for edge in graph["corroboration"][0]["support"])
    assert scores == [0.4, 0.9]


def test_wikievents_dev_case_fires_and_the_unrelated_pair_does_not():
    if not RAW_DEV.is_file():
        return
    case = build_case(load_raw(RAW_DEV, CASE_IDS))
    control = build_case(load_raw(RAW_DEV, CONTROL_IDS))
    assert len(case["corroboration"]) == 5
    assert len(case["contradiction"]) == 3
    assert control["corroboration"] == []
    assert control["contradiction"] == []
    for mention in case["asserted"]:
        if mention["start"] is None:
            continue
        assert case_text(mention) == mention["text"]


def case_text(mention):
    docs = {doc["doc_id"]: doc for doc in load_raw(RAW_DEV, CASE_IDS)}
    text = docs[mention["doc_id"]]["text"]
    return text[mention["start"] : mention["end"]]
