# LDC datasets

**Status 2026-12-26:** historical record of the work named in this file. Current event-line state is in `WHITE_PAPER_EVENTS.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, and `EXPERIMENT_CATALOG.md`. Claims in this file that name a live base or a next run are frozen at the date of the work.

LDC corpora are usable for research only under an LDC license. They are not
redistributed, not mirrored to the Hub, and not downloaded by
`run_all_converters.sh`. Convert from a licensed copy already on disk.

This note covers the LDC sets named while importing the Arabic NER corpora
from Alrufaye, Rashed, and Sulaiman
([doi:10.55810/2313-0083.1158](https://doi.org/10.55810/2313-0083.1158)),
the 2024 Ukrainian and Russian AIDA releases, and the LDC sets named by
AMPERE (Hsu et al., ACL 2023,
[arXiv:2305.16734](https://arxiv.org/abs/2305.16734)).

Tasks below are the annotation layers in the release, named the way this
repo names them: NER, relations, events, coreference, entity linking.

## Held

| catalog | name | languages | tasks | local status |
| --- | --- | --- | --- | --- |
| [LDC2006T06](https://catalog.ldc.upenn.edu/LDC2006T06) | ACE 2005 Multilingual Training Corpus | English, Arabic, Chinese | NER (7 entity types, plus values and TIMEX2); relations (6 types); events (33 subtypes, trigger + arguments); entity coreference | Converter `tools/data/convert_ace2005.py` is in the repo. Registry keys `ace2005`, `ace2005_eng`, `ace2005_ara`, `ace2005_zho`, `ace2005_off`, `ace2005_doc_*`. The source is not in `data/` on this machine. Training configs live in `tools/train/config/ace2005/` and `ACE2005_TRAINING_CONFIGS.md`. |

ACE 2005 is the LDC corpus cited by the Iraqi NER paper. AMWAL, Wojood,
WojoodFine, and Wojood Hadath from that paper's comparison set are not LDC.
AMPERE also evaluates on ACE05-E, the English event split of this same
catalog item. That split is not a separate LDC release.

## AMPERE: ERE and AMR 3.0

AMPERE is trigger-conditioned English event argument extraction. It trains
and scores on ACE05-E and ERE-EN, and it parses each sentence with SPRING,
a parser trained on AMR 3.0. AMRBART, one of the two AMR encoders, is also
pretrained on AMR 3.0. None of these ERE or AMR packages is in this repo.

The paper footnote for ERE-EN points at
[LDC2020T19](https://catalog.ldc.upenn.edu/LDC2020T19). That catalog item
is DEFT Chinese Light and Rich ERE Annotation: 157 Mandarin discussion-forum
documents, not the English split. AMPERE's code
([PlusLabNLP/AMPERE](https://github.com/PlusLabNLP/AMPERE)) reads three
DEFT Rich ERE packages and keeps the English side:

| package named by AMPERE code | name | languages | tasks | local status |
| --- | --- | --- | --- | --- |
| LDC2015E29 | DEFT Rich ERE English Training Annotation V2 | English | NER (entities and fillers); relations; events (Rich ERE triggers, arguments, hoppers); entity coreference | not downloaded; DEFT evaluation release, later folded into LDC2023T04 |
| LDC2015E68 | DEFT Rich ERE English Training Annotation R2 V2 | English | same Rich ERE layers | not downloaded; later folded into LDC2023T04 |
| LDC2015E78 | DEFT Rich ERE Chinese and English Parallel Annotation V2 | Mandarin Chinese, English | same Rich ERE layers, annotated independently on the Chinese source and the English translation | not downloaded; later folded into LDC2026T04. AMPERE uses the English files |

`process_ere.py` also names LDC2015E107, DEFT Rich ERE Spanish Annotation
V2. The English batch list does not load it. After OneIE / DEGREE
preprocessing, AMPERE reports ERE-EN as 396 / 31 / 31 documents and 38
event types with 21 argument roles.

Current catalog items that republish those packages, plus the AMR release
the parser was trained on:

| catalog | name | languages | tasks | local status |
| --- | --- | --- | --- | --- |
| [LDC2023T04](https://catalog.ldc.upenn.edu/LDC2023T04) | DEFT English Light and Rich ERE Annotation | English | NER; relations; events; entity coreference; event coreference (Light) or event hoppers (Rich) | not downloaded. 902 Light ERE documents and 288 Rich ERE documents. README: previously distributed as LDC2014E31, LDC2015E29, and LDC2015E68 |
| [LDC2026T04](https://catalog.ldc.upenn.edu/LDC2026T04) | DEFT Chinese and English Light and Rich ERE Parallel Annotation | Mandarin Chinese, English | NER; relations; events; entity coreference; event coreference or hoppers | not downloaded. 179 Light pairs, 171 also Rich. README: previously distributed as LDC2014E114 and LDC2015E78 |
| [LDC2020T19](https://catalog.ldc.upenn.edu/LDC2020T19) | DEFT Chinese Light and Rich ERE Annotation | Mandarin Chinese | NER; relations; events; entity coreference; event coreference or hoppers | not downloaded. Cited by AMPERE for ERE-EN; the release is Chinese |
| [LDC2020T02](https://catalog.ldc.upenn.edu/LDC2020T02) | Abstract Meaning Representation (AMR) Annotation Release 3.0 | English | AMR graphs: PropBank frames, named entities, within-sentence coreference | not downloaded. 59,255 sentences. AMPERE uses a released SPRING parser trained on this sembank; it does not train on the AMR gold |

Related later ERE catalog items, not used by AMPERE and not downloaded:

| catalog | name | languages | tasks | note |
| --- | --- | --- | --- | --- |
| LDC2014E31 | DEFT ERE English Discussion Forum Annotation | English | Light ERE | named by the LDC2023T04 README as a predecessor; AMPERE reads Rich ERE XML. No current public catalog page |
| [LDC2025T04](https://catalog.ldc.upenn.edu/LDC2025T04) | DEFT Spanish Light and Rich ERE Annotation | Spanish | NER; relations; events; coreference | 158 documents. Current Spanish ERE catalog item. AMPERE's preprocessor names LDC2015E107 and does not load it |
| [LDC2026T12](https://catalog.ldc.upenn.edu/LDC2026T12) | DEFT Multilingual Rich ERE Annotation | Mandarin Chinese, English, Spanish | NER; relations; events; hoppers | 153 discussion-forum threads from LDC2019T02 |

A licensed copy of LDC2023T04 plus the English side of LDC2026T04 would
cover the English Rich ERE documents AMPERE used. The annotation is XML
(`.rich_ere.xml`), not ACE APF and not CoNLL.

## 2024 Ukrainian and Russian

AIDA Phase 1 is political relations between Russia and Ukraine in the 2010s.
The annotation packages are mention, slot, and KB-linking tables over LTF
source documents. They are information extraction, not a CoNLL NER release.

| catalog | name | languages | tasks | local status |
| --- | --- | --- | --- | --- |
| [LDC2023T11](https://catalog.ldc.upenn.edu/LDC2023T11) | AIDA Scenario 1 Practice Topic Source Data | English, Russian, Ukrainian | source documents only (text, image, video); no gold NER, relations, or events | not downloaded |
| [LDC2024T02](https://catalog.ldc.upenn.edu/LDC2024T02) | AIDA Scenario 1 Practice Topic Annotation | English, Russian, Ukrainian | NER (entity and filler mentions); relations + argument slots; events + argument slots; entity linking to LDC2023T10; NIL clustering of entities, events, and relations | not downloaded |
| [LDC2023T10](https://catalog.ldc.upenn.edu/LDC2023T10) | AIDA Scenario 1 and 2 Reference Knowledge Base | — | entity linking KB; not a mention corpus | not downloaded |
| [LDC2024T04](https://catalog.ldc.upenn.edu/LDC2024T04) | AIDA Scenario 2 Practice Topic Source Data | English, Spanish, Russian | source documents only (text, image, video); no gold NER, relations, or events | not downloaded |
| [LDC2024T06](https://catalog.ldc.upenn.edu/LDC2024T06) | AIDA Scenario 2 Practice Topic Annotation | English, Spanish, Russian | NER (entity and filler mentions); relations + argument slots; events + argument slots; entity linking to LDC2023T10 | not downloaded |

LDC2024T02 annotates 212 documents from LDC2023T11 (the README counts 233
unique documents across topics). LDC2024T06 annotates 29 documents from
LDC2024T04 (ENG 9, RUS 10, SPA 10). LDC2024T02 is the 2024 Ukrainian and
Russian IE release. LDC2024T06 is the other 2024 AIDA annotation release;
its third language is Spanish, and it still includes Russian.

Related later AIDA packages, also LDC and not downloaded:

| catalog | name | languages | tasks | note |
| --- | --- | --- | --- | --- |
| [LDC2025T13](https://catalog.ldc.upenn.edu/LDC2025T13) | AIDA Scenario 1 Evaluation Topic Source Data, Annotation, and Assessment | English, Russian, Ukrainian | NER; relations; events; entity linking / cross-document coreference; hypothesis linking; system assessment | 10,522 source documents, annotation for 386 |
| [LDC2025T02](https://catalog.ldc.upenn.edu/LDC2025T02) | AIDA Phase 3 Practice Topic Source Data and Annotation | COVID-19 scenario | NER; relations; events; claim frames | 1,417 documents, annotation for 279 |

Speech, not IE: [LDC2023S01](https://catalog.ldc.upenn.edu/LDC2023S01) is
Ukrainian broadcast and telephone audio with transcripts. Tasks: speech
recognition and transcription. It is not an extraction corpus.

## Other LDC sets already named in this repo

| catalog | name | languages | tasks | note |
| --- | --- | --- | --- | --- |
| [LDC2013T19](https://catalog.ldc.upenn.edu/LDC2013T19) | OntoNotes Release 5.0 | English, Chinese, Arabic | NER; coreference; semantic role labeling; parse; word sense | Listed as unused in `COREF_DATA_SOURCES.md` because it is LDC-licensed |

## What was not done

- No LDC archive was downloaded in this import, or in the AMPERE review.
- No LDC JSONL was written under `data/`.
- No LDC mirror was created on the Hub.
- The LDC catalog was in maintenance on 2026-12-21 and again on 2026-12-23.
  The AIDA tables use the catalog text cached in
  `/Volumes/Development/tmp/aida_docs/` and the public catalog pages
  retrieved earlier. The AMPERE tables use the public catalog pages and
  LDC README text retrieved before this maintenance window, the AMPERE
  paper footnotes, and `preprocessing/process_ere.py`.

A licensed copy of LDC2024T02 plus LDC2023T11 would be needed before a
converter could be written. The annotation is tab-separated mentions and
slots, not the nested CoNLL used by Wojood.
