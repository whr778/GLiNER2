# Annotation notices

Annotations produced in this project by William Roe (Hugging Face `whr778`).
Each card is the dataset note for that corpus. A JSON copy sits in `data/notices/`.
Records that already have a `provenance` object also carry `provenance.notice`,
the copyright line only.

The notice applies to the annotations: labels, events, relations, classifications,
structures, votes, and coreference, as the card names them. It does not relicense
the source text.

Copyright line, 2026, William Roe:

Copyright © 2026 William Roe. All Rights Reserved. Internal Research Use Only — Do Not Redistribute.

## Included

| corpus | text source | year | name |
| --- | --- | --- | --- |
| `cc_news_haiku45` | cc | 2026 | William Roe |
| `cc_news_events_haiku45` | cc | 2026 | William Roe |
| `cc_news_events_sonnet55_v2` | cc | 2026 | William Roe |
| `cc_news_long` | cc | 2026 | William Roe |
| `cc_news_ru_grok47` | cc | 2026 | William Roe |
| `cas_ann_ccnews` | cc | 2026 | William Roe |
| `cc_news_haiku45_coref_llm` | cc | 2026 | William Roe |
| `cc_news_events_haiku45_coref_llm` | cc | 2026 | William Roe |
| `cc_news_events_sonnet55_v2_coref_llm` | cc | 2026 | William Roe |
| `cas_ann_en` | other | 2026 | William Roe |
| `turkish_event` | other | 2026 | William Roe |
| `turkish_event_type` | other | 2026 | William Roe |
| `cas_ann_tr` | other | 2026 | William Roe |
| `gate_ann_tr` | other | 2026 | William Roe |
| `cas_ann_zh` | other | 2026 | William Roe |
| `gate_ann_zh` | other | 2026 | William Roe |
| `zh_multitask` | other | 2026 | William Roe |
| `gate_ann` | mixed | 2026 | William Roe |
| `gate2` | mixed | 2026 | William Roe |
| `gate2_tr` | mixed | 2026 | William Roe |
| `gate3` | mixed | 2026 | William Roe |
| `casualty_ml` | mixed | 2026 | William Roe |
| `cmnee_ner` | other | 2026 | William Roe |
| `duee_ner` | other | 2026 | William Roe |
| `wikievents_coref_llm` | other | 2026 | William Roe |

`cc` means the text is Common Crawl news, and the card uses the Common Crawl sentence.
`mixed` means only part of the text is Common Crawl, and the card names each source.
`other` means the text is not Common Crawl, and the card names that source.

## Excluded

Public benchmarks converted in this repo are not these annotations. That includes
WikiEvents, ACE 2005, CASIE, CMNEE, DocEE, DocEE-zh, RAMS, MAVEN, DuEE, ChFinAnn,
DocFEE, and Mendeley, and the other `convert_*.py` corpora. `wikievents_coref_llm`
is listed above because the coreference layer was produced here. The WikiEvents
event and entity files are not.

Also excluded: unlabelled pools (`cc_news_long.pool.jsonl`, `turkish_pool_general`),
synthetic generation (`synthetic_*`, `casualty_ft`, `casualty_multi`, `casualty_docee`),
and replay mixtures that copy public-benchmark labels (`replay_*`, `warmstart_mix`,
`mix_natural`, `mix_anchorless`).

This reflects standard research data management practices and is not formal legal advice.
