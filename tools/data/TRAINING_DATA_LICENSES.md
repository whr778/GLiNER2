# Training Data: Research Use vs. Redistribution

Cross-referenced from [`TRAINING_DATA.md`](TRAINING_DATA.md), [`../train/dataset_registry.yaml`](../train/dataset_registry.yaml), [`../train/TRAINING.md`](../train/TRAINING.md) (§3a), and the license classifier in [`../train/model_card.py`](../train/model_card.py).

**"Usable for research"** and **"not redistributable"** overlap: several academic benchmarks and news-derived corpora permit internal research use (or institutionally licensed research use in the case of LDC) while prohibiting public republication of the underlying text.

---

## 1. Training Data Usable for Research Purposes

All corpora listed in `TRAINING_DATA.md` can be used for **internal / non-commercial research**, subject to holding an institutional LDC license for `ace2005`:

### Permissive Open Licenses (Research + Commercial + Redistributable with Attribution)
- `nuner_full` (`NuNER`) — `MIT` ([`numind/NuNER`](https://huggingface.co/datasets/numind/NuNER))
- `docred` (`DocRED`) — `MIT` ([`thunlp/docred`](https://huggingface.co/datasets/thunlp/docred))
- `chfinann` (`ChFinAnn`) — `MIT` in `dataset_registry.yaml` / `see source` in `TRAINING_DATA.md` ([Doc2EDAG](https://github.com/dolphin-zs/Doc2EDAG))
- `knowledgator_gliner` (`GLiNER multi-task synthetic`) — `Apache-2.0` ([`knowledgator/GLINER-multi-task-synthetic-data`](https://huggingface.co/datasets/knowledgator/GLINER-multi-task-synthetic-data))
- `biomed_ner` (`biomed_NER`) — `Apache-2.0` ([`knowledgator/biomed_NER`](https://huggingface.co/datasets/knowledgator/biomed_NER))
- `pubmed_abstracts_ner` (`PubMedAbstractsNER`) — `Apache-2.0` ([`knowledgator/PubMedAbstractsNER`](https://huggingface.co/datasets/knowledgator/PubMedAbstractsNER))
- `sentence_rex` — `Apache-2.0` ([`knowledgator/sentence_rex`](https://huggingface.co/datasets/knowledgator/sentence_rex))
- `gliclass_logic` (`GLiClass v3 logic`) — `Apache-2.0` ([`knowledgator/gliclass-v3-logic-dataset`](https://huggingface.co/datasets/knowledgator/gliclass-v3-logic-dataset))
- `gliclass_rac` (`GLiClass v2.0-RAC`) — `Apache-2.0` ([`knowledgator/gliclass-v2.0-RAC`](https://huggingface.co/datasets/knowledgator/gliclass-v2.0-RAC))
- `paraloq_json` (`json_data_extraction`) — `Apache-2.0` ([`paraloq/json_data_extraction`](https://huggingface.co/datasets/paraloq/json_data_extraction))
- `gap_coref` (`GAP`) — `Apache-2.0` ([`coref-data/gap_raw`](https://huggingface.co/datasets/coref-data/gap_raw))
- `kaznerd` (`KazNERD`) — `cc-by-4.0` ([`yeshpanovrustem/kaznerd`](https://huggingface.co/datasets/yeshpanovrustem/kaznerd))
- `nerel` (`NEREL v1.1`) — Wikinews text is CC BY 2.5; the paper is CC BY 4.0 (Loukachevitch et al., LRE 2023, [doi:10.1007/s10579-023-09674-z](https://doi.org/10.1007/s10579-023-09674-z)). The [GitHub repo](https://github.com/nerel-ds/NEREL) has no LICENSE file. The private mirror [`whr778/nerel`](https://huggingface.co/datasets/whr778/nerel) is how `restore_from_hf.py` brings the converted splits back. Cite the LRE paper when the corpus is used.
- `runne` (`RuNNE`) — the same Wikinews text, CC BY 2.5 ([RuNNE](https://github.com/dialogue-evaluation/RuNNE)). Private mirror [`whr778/runne`](https://huggingface.co/datasets/whr778/runne), for restore. Every converted RuNNE document is also in NEREL; both are kept.
- `thainer_v2_2` (`Thai NER v2.2`) — `cc-by-3.0` ([`pythainlp/thainer-corpus-v2.2`](https://huggingface.co/datasets/pythainlp/thainer-corpus-v2.2); [Zenodo](https://doi.org/10.5281/zenodo.10795907))
- `docfee` (`DocFEE`) — `cc-by-4.0` ([`tongzhou21/DocFEE`](https://github.com/tongzhou21/DocFEE))
- `mendeley_ed` / `mendeley_ner` (`Mendeley-ED`) — `cc-by-4.0` ([Mendeley `7d54rvzxkr`](https://doi.org/10.17632/7d54rvzxkr.1))
- `litbank_coref` (`LitBank` via CorefUD 1.2) — `CC-BY-4.0`
- `events_biotech` (`events_classification_biotech`) — `ODC-BY` ([`knowledgator/events_classification_biotech`](https://huggingface.co/datasets/knowledgator/events_classification_biotech))
- `masakhaner` (`MasakhaNER 2.0` + per-language `masakhaner_*`) — `afl-3.0` ([`masakhane/masakhaner2`](https://huggingface.co/datasets/masakhane/masakhaner2))
- `masakhanews` (`MasakhaNEWS` + per-language `masakhanews_*`) — `afl-3.0` ([`masakhane/masakhanews`](https://huggingface.co/datasets/masakhane/masakhanews))
- `biored` (`BioRED`) — `NLM / NCBI` ([NCBI BioRED](https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/))
- Purely synthetic corpora generated in-repo: `casualty_ft`, `casualty_multi`, `synthetic_haiku45_5k`, `synthetic_haiku45_5k_coerced`, `synthetic_sonnet5_1k`, `synthetic_events_capped`, `lg_onecall`, `lg_twostage` — `generated here`

### CC-BY-4.0 with an extra use restriction
- `wojood_hadath` (`Wojood Hadath`) — CC-BY-4.0 plus the authors' additional limit to non-malicious, peaceful, and non-military use ([Aljabari et al., ArabicNLP 2024](https://www.jarrar.info/publications/ADJK24.pdf); [download](https://sina.birzeit.edu/relations/)). Cite that paper when the corpus is used. The registry license string is `peaceful-use (CC-BY-4.0, non-military)` so a model card does not treat the file as unrestricted CC-BY.
- `wojood`, `wojood_fine`, `wojood_gaza` — the release license files say CC-BY-4.0 and also link CC-BY-ND-4.0, plus the same peaceful-use limit ([SinaLab](https://sina.birzeit.edu/wojood/); Jarrar, Khalilia, and Ghanem, LREC 2022). The registry license string is `peaceful-use (CC-BY-4.0, non-military)`. Private mirrors [`whr778/wojood`](https://huggingface.co/datasets/whr778/wojood), [`whr778/wojood_fine`](https://huggingface.co/datasets/whr778/wojood_fine), [`whr778/wojood_gaza`](https://huggingface.co/datasets/whr778/wojood_gaza).

### Share-Alike & Non-Commercial Open Licenses (Research Permitted)
- `stockmark_jpn` (`stockmark-jpn`) — `cc-by-sa-3.0` ([`stockmark/ner-wikipedia-dataset`](https://huggingface.co/datasets/stockmark/ner-wikipedia-dataset))
- `klue_ner` (`KLUE-NER`) — `cc-by-sa-4.0` ([KLUE GitHub](https://github.com/KLUE-benchmark/KLUE))
- `klue_re` (`KLUE-RE`) — `cc-by-sa-4.0` ([KLUE GitHub](https://github.com/KLUE-benchmark/KLUE))
- `arbanking77` (`ArBanking77`) — `cc-by-sa-4.0` (Jarrar et al., [ArabicNLP 2023](https://aclanthology.org/2023.arabicnlp-1.22/); [SinaLab/ArBanking77](https://github.com/SinaLab/ArBanking77)). Discussed in El-Haj, [arXiv:2610.25854](https://arxiv.org/abs/2610.25854). Private mirror [`whr778/arbanking77`](https://huggingface.co/datasets/whr778/arbanking77). Cite both papers when the corpus is used.
- `arafinnlp2024` (`AraFinNLP 2024`) — `cc-by-sa-4.0`, the same GitHub release plus the dialect test files (Malaysha et al., [ArabicNLP 2024](https://aclanthology.org/2024.arabicnlp-1.34/)). Discussed in El-Haj, [arXiv:2610.25854](https://arxiv.org/abs/2610.25854). Private mirror [`whr778/arafinnlp2024`](https://huggingface.co/datasets/whr778/arafinnlp2024). Do not train it together with `arbanking77`. Cite the papers when the corpus is used.
- `finer_ord` (`FiNER-ORD`) — `cc-by-nc-4.0` (research / non-commercial permitted; commercial prohibited; [`gtfintechlab/finer-ord`](https://huggingface.co/datasets/gtfintechlab/finer-ord))
- `vietnamese_ecommerce_ner` (`ViEcomNER`) — `cc-by-nc-sa-4.0` ([`tnhyen/vietnamese-ecommerce-ner`](https://huggingface.co/datasets/tnhyen/vietnamese-ecommerce-ner))
- `ner_uk` (`NER-UK 2.0`) — `cc-by-nc-sa-4.0` (Chaplynskyi and Romanyshyn, [UNLP 2024](https://aclanthology.org/2024.unlp-1.4/); [lang-uk/ner-uk](https://github.com/lang-uk/ner-uk)). Cite that paper when the corpus is used. Private mirror [`whr778/ner_uk`](https://huggingface.co/datasets/whr778/ner_uk) is how `restore_from_hf.py` brings the converted splits back. Do not make it public.
- `bkee` (`BKEE`) — `cc-by-nc-4.0` ([Nguyen et al., LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.217/); [GitHub](https://github.com/nhungnt7/BKEE)). Cite that paper when the corpus is used.
- `gum_coref` (`GUM` via CorefUD 1.2) — per-genre `CC-BY` / `CC-BY-SA` / `CC-BY-NC-SA` (4 genres unverified; annotations `CC-BY-4.0`)

### Research-Only / Licensed / Publisher-Text Caches (Research Permitted, NOT Redistributable)
- `ace2005` (`ace2005_eng`, `ace2005_ara`, `ace2005_zho`, `ace2005_off`) — `LDC (LDC2006T06)` (**usable for research only by organizations/seats holding the LDC2006T06 license**; [LDC2006T06](https://catalog.ldc.upenn.edu/LDC2006T06))
- `phoner_covid19` (`PhoNER COVID-19`) — research and education only; the VinAI terms forbid redistribution in any original or modified form. The private mirror [`whr778/phoner_covid19`](https://huggingface.co/datasets/whr778/phoner_covid19) exists only so `restore_from_hf.py` can recover the converted splits. Do not make it public. Cite Truong, Dao, and Nguyen (NAACL 2021) when the corpus is used. ([source](https://github.com/VinAIResearch/PhoNER_COVID19))
- `scierc` (`SciERC`) — `research use (AI2)` ([AI2 SciIE](http://nlp.cs.washington.edu/sciIE/))
- `docee` & `docee_zh` (`DocEE`) — academic benchmark over third-party publisher-copyright news text ([`tongmeihan1995/docee`](https://github.com/tongmeihan1995/docee))
- `amwal` (`AMWAL`) — no LICENSE file. The articles are Almal, Al-Sharq, and Aljazeera text (Abdo, Hatekar, and Cavar, [FinNLP 2025](https://aclanthology.org/2025.finnlp-1.20/); [GitHub](https://github.com/Muhsabrys/AMWAL)). Discussed in El-Haj, [arXiv:2610.25854](https://arxiv.org/abs/2610.25854). The private mirror [`whr778/amwal`](https://huggingface.co/datasets/whr778/amwal) exists only so `restore_from_hf.py` can recover the converted splits. Do not make it public. Cite both papers when the corpus is used.
- `turkish_event` (`turkish_event_type`, `turkish_pool_general`) — LLM-annotated Turkish news ([`umutertugrul/turkish-news-1.8M-tokenized`](https://huggingface.co/datasets/umutertugrul/turkish-news-1.8M-tokenized))
- `cc_news_haiku45`, `cc_news_events_haiku45`, `cc_news_events_sonnet55_v2` (and `*_coref_llm`) — private research caches over [`vblagoje/cc_news`](https://huggingface.co/datasets/vblagoje/cc_news)
- `cc_news_ru_grok47` — private research cache over [`hotchpotch/multilingual_cc_news`](https://huggingface.co/datasets/hotchpotch/multilingual_cc_news) config `ru`. Mirror [`whr778/cc_news_ru_grok47`](https://huggingface.co/datasets/whr778/cc_news_ru_grok47)
- `gate2` (`gate2_tr`, `gate3`, `gate3_eb22g`) & `casualty_docee`, `casualty_events`, `casualty_ml` (`casualty_ml_eb22g`, `casualty_full_ml`) — real-news casualty/gate corpora derived from `docee`, `cc_news`, `duee`, and Turkish/Chinese news

### Public Academic / Hugging Face Benchmarks with Unspecified Redistribution Terms (Research Permitted Under Upstream Release Terms)
- **NER**: `pile_ner_def` (`Universal-NER/Pile-NER-definition`), `pile_ner_standard_labels` (same upstream card; private mirror [`whr778/pile_ner_standard_labels`](https://huggingface.co/datasets/whr778/pile_ner_standard_labels)), `gliner_multilingual` (`knowledgator/gliner-multilingual-synthetic`), `bc4chemd` (`chintagunta85/bc4chemd`), `bc5cdr` (`tner/bc5cdr`), `wikiann` (`unimelb-nlp/wikiann`, streamed)
- `collection3` (`Collection3`) — Hub card license is `other` ([`RCC-MSU/collection3`](https://huggingface.co/datasets/RCC-MSU/collection3)). Private mirror [`whr778/collection3`](https://huggingface.co/datasets/whr778/collection3) is for restore only. Do not treat `other` as a grant to republish.
- `factrueval` (`FactRuEval-2016`) — the [repository LICENSE](https://github.com/dialogue-evaluation/factRuEval-2016) is MIT and covers the software. The news text has no license in that file, so the articles are not MIT. Private mirror [`whr778/factrueval`](https://huggingface.co/datasets/whr778/factrueval). Do not republish the text as MIT.
- **MTL-Bioinformatics-2016** (`anatem`, `bc2gm`, `bionlp09`, `bionlp11epi`, `bionlp11id`, `bionlp13cg`, `bionlp13ge`, `bionlp13pc`, `craft`, `ex_ptm`, `jnlpba`, `ncbi_disease`, `linnaeus`) — wrapper repository is `cc-by-4.0`, while `TRAINING.md` §3a and `dataset_registry.yaml` keep individual shared-task sets as `see source` / research-use
- **Relations / Classification / Structured**: `bio_ner_relations`, `redocred` (`tonytan48/Re-DocRED`), `professorbob_re` (`ProfessorBob/relation_extraction`), `scientific_text` (`knowledgator/Scientific-text-classification`), `text2json` (`knowledgator/text2json-training-data`)
- **Events & Derived Event Views**: `wikievents` (`wikievents_off`, `wikievents_coref_llm`), `rams` (`rams_merged`), `maven` (`maven_ner`), `casie` (`casie_off`), `cmnee` (`cmnee_ner`, `cmnee_ner_off`), `duee` (`duee_ner`), `mee_english` (`mee_spanish`, `mee_portuguese`, `mee_polish`, `mee_turkish`, `mee_hindi`, `mee_japanese`, `mee_korean`)

---

## 2. Not Redistributable (Do Not Republish Publicly)

### A. Explicitly Non-Redistributable (Restricted by LDC, Research-Only Terms, or Publisher Copyright)
- `ace2005` (`ace2005_eng`, `ace2005_ara`, `ace2005_zho`, `ace2005_off`) — `LDC (LDC2006T06)`; explicitly barred from redistribution and kept off Hugging Face entirely (`TRAINING.md` §3a).
- `phoner_covid19` (`PhoNER COVID-19`) — VinAI terms forbid redistribution in any original or modified form. `whr778/phoner_covid19` is a private restore mirror only, the same rule as SciERC. Do not republish it.
- `scierc` (`SciERC`) — `research use (AI2)`; explicitly marked non-redistributable in `TRAINING.md` §3a (any Hub mirror must remain private for internal recovery only).
- `turkish_event` (plus `turkish_event_type`, `turkish_event_type_pilots`, `turkish_pool_general`) — `not redistributable`; underlying news text remains publisher copyright.
- `cc_news_haiku45`, `cc_news_events_haiku45`, `cc_news_events_sonnet55_v2` (and `*_coref_llm`) — `unknown` upstream card license + publisher-copyright news text; documented in `TRAINING_DATA.md` as *"a private research cache and not redistributable"*.
- `cc_news_ru_grok47` — same constraint on Russian CC-News text. Private mirror [`whr778/cc_news_ru_grok47`](https://huggingface.co/datasets/whr778/cc_news_ru_grok47).
- `docee` & `docee_zh` (`DocEE`) — `none declared (see source; not redistributable)` in `dataset_registry.yaml`; underlying news text is third-party publisher copyright.
- `gate2` (`gate2_tr`, `gate3`, `gate3_eb22g`) — `none declared (derived; not redistributable)`; inherits `docee`, `cc_news`, `duee`, and Turkish news text.
- `casualty_docee`, `casualty_events`, `casualty_loc_muted`, `casualty_loc_split`, `casualty_loc_probe_focal_last`, `casualty_multi_loc`, `casualty_natural`, `casualty_anchorless`, `casualty_ml` (`casualty_ml_eb22g`, `casualty_full_ml`, `tr_dose*`, `loc_control`) — inherit `docee`, `cc_news`, and Turkish/Chinese publisher news text (`TRAINING.md` §3a).
- `zh_multitask` & `zh_multitask_noreplay` — inherit `shaowenchen/news_zh` publisher news text.
- `bionlp09`, `bionlp11epi`, `bionlp11id`, `bionlp13cg`, `bionlp13ge`, `bionlp13pc`, `anatem`, `ex_ptm` — explicitly flagged in `TRAINING.md` §3a alongside `ace2005` and `casualty_full_ml` as *"none of them may be REDISTRIBUTED"* due to upstream shared-task source restrictions.
- Mixed replay / warm-start slices (`replay_137k30`, `replay_eb21_*`, `replay_eb22g_*`, `warmstart_mix`, `mix_natural`, `mix_anchorless`) — inherit the most restrictive non-redistributable corpus in their pool (`docee`, `cc_news_*`, `turkish_event`, `scierc`).

### Inspected and not converted

Figshare [10.6084/m9.figshare.23254856](https://doi.org/10.6084/m9.figshare.23254856) version 3 is the current version of that record. Neuman and Cohen, Scientific Data 2023 ([doi:10.1038/s41597-023-02406-6](https://doi.org/10.1038/s41597-023-02406-6), CC BY 4.0) cites version 2 of the same deposit. Version 3 is Yohai Cohen, "Set-Fit model for the Q-Sort of FUNDER by GPT": 10,000 English GPT situation sentences for the Riverside Situational Q-sort, with no character spans. The Figshare license field is empty. It is not the Russian Situations-1000 event corpus and it is not in the training catalog.

AIDA Scenario 1 practice data, [LDC2024T02](https://catalog.ldc.upenn.edu/LDC2024T02) (source LDC2023T11), includes 76 Ukrainian documents with mentions and argument slots. It is LDC-licensed and was not downloaded. MCECR (Pouran Ben Veyseh et al., Findings of NAACL 2024, [2024.findings-naacl.245](https://aclanthology.org/2024.findings-naacl.245/)) annotates Ukrainian event triggers and coreference. No public download was found, and it was not converted. The LDC holdings and the 2024 Ukrainian/Russian AIDA releases are listed in [`../events_working_papers/LDC_DATASETS.md`](../events_working_papers/LDC_DATASETS.md).

Konooz ([Findings of ACL 2025](https://aclanthology.org/2025.findings-acl.382/); [SinaLab](https://sina.birzeit.edu/wojood/)) is CC-BY-4.0. The download form emails an official address and does not embed a file link. It was not converted. WojoodRelations is the same. The Iraqi dialect NER corpus of Alrufaye, Rashed, and Sulaiman ([doi:10.55810/2313-0083.1158](https://doi.org/10.55810/2313-0083.1158)) is request-only.

### B. Unverified License — Treat as Non-Redistributable Until Verified Upstream (`TRAINING_DATA.md` Footnote `‡`)
Per `TRAINING_DATA.md` (`‡` *"verify before redistribution"*) and `model_card.py` (never upgrade an unverified license to a named SPDX license):
- **Hugging Face `"see card"` / `"other"` (no explicit SPDX license declared on card)**:
  - `pile_ner_def` (and `replay_pile30`, `pile_ner_standard_labels`), `gliner_multilingual`, `bc4chemd`, `bc5cdr` (`other`), `collection3` (`other`), `wikiann`, `bio_ner_relations`, `redocred`, `professorbob_re`, `scientific_text`, `text2json`
- **Academic manual/scripted downloads (`"see source"`)**:
  - `wikievents` (`wikievents_off`, `wikievents_coref_llm`), `rams` (`rams_merged`), `maven` (`maven_ner`), `casie` (`casie_off`, `casie_typed`), `cmnee` (`cmnee_ner`, `cmnee_ner_off`, `cmnee_typed`, `cmnee_roles_ner`), `duee` (`duee_ner`, `duee_typed`), `factrueval` (MIT covers the repository software; the news text is see source), and the remaining MTL-Bioinformatics-2016 corpora (`bc2gm`, `craft`, `jnlpba`, `ncbi_disease`, `linnaeus`, recorded as `see source` in `dataset_registry.yaml`)
  - `mee_english`, `mee_spanish`, `mee_portuguese`, `mee_polish`, `mee_turkish`, `mee_hindi`, `mee_japanese`, `mee_korean` — MEE (Pouran Ben Veyseh et al., [EMNLP 2022](https://aclanthology.org/2022.emnlp-main.652/); [arXiv:2211.05955](https://arxiv.org/abs/2211.05955)). The zip has no LICENSE file. The sentences are Wikipedia text. The official URL timed out; the converter uses the Internet Archive copy. Private mirror [`whr778/mee`](https://huggingface.co/datasets/whr778/mee). Cite the paper when the corpus is used. Do not make the mirror public.
- **Partially unverified per-genre corpora**:
  - `gum_coref` (`conversation`, `speech`, `textbook`, `vlog` genres carry `UNVERIFIED` text provenance in `run_all_converters.sh`)
