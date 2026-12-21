# LDC datasets

LDC corpora are usable for research only under an LDC license. They are not
redistributed, not mirrored to the Hub, and not downloaded by
`run_all_converters.sh`. Convert from a licensed copy already on disk.

This note covers the LDC sets named while importing the Arabic NER corpora
from Alrufaye, Rashed, and Sulaiman
([doi:10.55810/2313-0083.1158](https://doi.org/10.55810/2313-0083.1158)),
plus the 2024 Ukrainian and Russian AIDA releases.

Tasks below are the annotation layers in the release, named the way this
repo names them: NER, relations, events, coreference, entity linking.

## Held

| catalog | name | languages | tasks | local status |
| --- | --- | --- | --- | --- |
| [LDC2006T06](https://catalog.ldc.upenn.edu/LDC2006T06) | ACE 2005 Multilingual Training Corpus | English, Arabic, Chinese | NER (7 entity types, plus values and TIMEX2); relations (6 types); events (33 subtypes, trigger + arguments); entity coreference | Converter `tools/data/convert_ace2005.py` is in the repo. Registry keys `ace2005`, `ace2005_eng`, `ace2005_ara`, `ace2005_zho`, `ace2005_off`, `ace2005_doc_*`. The source is not in `data/` on this machine. Training configs live in `tools/train/config/ace2005/` and `ACE2005_TRAINING_CONFIGS.md`. |

ACE 2005 is the LDC corpus cited by the Iraqi NER paper. AMWAL, Wojood,
WojoodFine, and Wojood Hadath from that paper's comparison set are not LDC.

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

- No LDC archive was downloaded in this import.
- No LDC JSONL was written under `data/`.
- No LDC mirror was created on the Hub.
- The LDC catalog was in maintenance on 2026-12-21; the table above uses the
  catalog text cached in `/Volumes/Development/tmp/aida_docs/` and the public
  catalog pages retrieved earlier.

A licensed copy of LDC2024T02 plus LDC2023T11 would be needed before a
converter could be written. The annotation is tab-separated mentions and
slots, not the nested CoNLL used by Wojood.
