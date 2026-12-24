# Training Data

The corpora used to train GLiNER2, converted to the unified JSONL format by the
scripts under [`tools/data/`](.) (see [TRAINING.md](../train/TRAINING.md) §2 for
the conversion commands). Sample counts below are the **actual line counts of the
generated `data/*.jsonl` splits**; type statistics are computed from the same
files. Most corpora are partitioned 80/10/10 by a seeded `SplitWriter` (or a
greedy stratified splitter for CASIE and ACE 2005); corpora that ship official
train/dev/test splits — including WikiEvents, RAMS, CMNEE, DocEE, DuEE, Re-DocRED,
the MTL-Bioinformatics-2016 corpora, and the MasakhaNER 2.0 / MasakhaNEWS
benchmarks — keep their canonical splits (noted per corpus below).

> **Splits are grouped by document (2026-08-15), and all known contamination was
> REPAIRED 2026-08-18.** `SplitWriter` routes on a normalized hash of
> `record["input"]`, so a source emitting one document several times keeps every copy
> in one split. It previously drew one random *per row*, and corpora built before that
> fix leaked into their own evals.
>
> **45 corpora were repaired in place** by `tools/data/dedupe_splits.py` (precedence
> test > val > train, so the blind test keeps its documents), dropping 21,553 records
> of 2.3M (0.94%). Worst were gliclass_logic 25.7%, knowledgator_gliner 15.6%,
> klue_re 11.3%; the smallest were single documents. `check_leakage.py` now passes
> repo-wide on the within-split gate. Pre-repair originals are in
> `data/_backup_pre_dedupe_20260818/`, and all 45 are mirrored private on the Hub with
> per-corpus cards carrying their own pre-repair overlap counts.
>
> **Consequence: results measured before 2026-08-18 used the contaminated splits** —
> including the 137k scaling curve. Do not compare new numbers against them.
>
> Two defects that let this persist, both fixed: `check_leakage.py` in scan mode always
> exited 0 (it printed findings and returned None, so a build could report "ALL DONE"
> over contaminated splits — now has `--gate-within`), and
> `run_all_converters.sh` had not executed at all since 2026-08-06 because of an
> unclosed quote.
>
> Verify before use, and gate a whole config rather than one corpus at a time — a mix
> pools corpora, so A's train can hold a document in B's test while neither file
> overlaps itself:
>
> ```bash
> uv run python tools/data/check_leakage.py --config <config.yaml>
> ```
>
> `tools/train/train.py` also runs this before every training run and repairs it;
> `training.split_hygiene: warn` reproduces a pre-gate run unchanged.

## Where the data lives

`data/` and `datasets/` are **both gitignored**, so the JSONL below is not in the repository.
Every corpus is mirrored to a **private** Hub dataset repo; the table gives the local
path and the mirror for each. The census of each dataset is in [`docs/`](docs/) and is
tracked. The inventory's last column links a census when that row is one dataset file.
[Datasets by language](#datasets-by-language) lists every census.

Only a `hf_jsonl` entry in [`dataset_registry.yaml`](../train/dataset_registry.yaml) makes
the trainer fetch a corpus automatically — `_fetch_if_missing` looks the corpus up by
`Path(path).name`, so files must keep their exact local basename at the repo root. Rows
marked *archive only* are backed up but have no registry entry, so a fresh box will not
pull them until one is added.

Non-corpus artifacts are mirrored too, and matter more than their size suggests:

| local | Hub repo | why it cannot be regenerated |
|---|---|---|
| `datasets/{aegean2020,helene2024,turkey2023}` | [`whr778/ekf-feed-caches`](https://huggingface.co/datasets/whr778/ekf-feed-caches) | harvested publisher article text — news URLs rot, so a re-harvest returns a different corpus, and the frozen `tracked_*.json` baselines could not be reproduced at all |
| `data/guide_scores.*` | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | 21.2 hours of precompute |
| `data/cc_news_parts/*_raw.jsonl` | [`whr778/cc-news-raw-pulls`](https://huggingface.co/datasets/whr778/cc-news-raw-pulls) | the raw pulls behind a $53 annotation run; re-pulling needs `--exclude` and the yield degrades |
| `data/turkish_translation_cache.json`, `data/*.pool.json` | [`whr778/ekf-feed-caches`](https://huggingface.co/datasets/whr778/ekf-feed-caches) (`caches/`) | cached API output and sampling pools |

Deliberately **not** mirrored: `data/_prerepair_backup_20260818/` (3.4 GB, superseded by
the repaired splits) and the raw upstream archives (`RAMS_1.0c.tar.gz`, the CMNEE zip),
which are public downloads.

Push with [`push_corpus_hf.py`](push_corpus_hf.py) for split files and
[`push_dir_hf.py`](push_dir_hf.py) for everything else. Verify with
`HfApi().repo_info(repo, repo_type="dataset", files_metadata=True)` and check both
`private=True` and the real file count — the uploader's own summary is not proof.

| local | splits | private Hub mirror | fetched by trainer? | census |
|---|---|---|---|---|
| `data/amwal.*.jsonl` | test/train | [`whr778/amwal`](https://huggingface.co/datasets/whr778/amwal) | registry `hf_jsonl` | [census](docs/amwal.md) |
| `data/arbanking77.*.jsonl` | test/train/val | [`whr778/arbanking77`](https://huggingface.co/datasets/whr778/arbanking77) | registry `hf_jsonl` | [census](docs/arbanking77.md) |
| `data/arafinnlp2024.*.jsonl` | test/train/val | [`whr778/arafinnlp2024`](https://huggingface.co/datasets/whr778/arafinnlp2024) | registry `hf_jsonl` | [census](docs/arafinnlp2024.md) |
| `data/anatem.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/anatem.md) |
| `data/bc2gm.*.jsonl` | test/train/val | [`whr778/bc2gm`](https://huggingface.co/datasets/whr778/bc2gm) | registry `hf_jsonl` | [census](docs/bc2gm.md) |
| `data/bc4chemd.*.jsonl` | test/train/val | [`whr778/bc4chemd`](https://huggingface.co/datasets/whr778/bc4chemd) | registry `hf_jsonl` | [census](docs/bc4chemd.md) |
| `data/bc5cdr.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bc5cdr.md) |
| `data/bio_ner_relations.*.jsonl` | single/test/train/val | [`whr778/bio_ner_relations`](https://huggingface.co/datasets/whr778/bio_ner_relations) | registry `hf_jsonl` | [census](docs/bio_ner_relations.md) |
| `data/biomed_ner.*.jsonl` | single/test/train/val | [`whr778/biomed_ner`](https://huggingface.co/datasets/whr778/biomed_ner) | registry `hf_jsonl` | [census](docs/biomed_ner.md) |
| `data/bionlp09.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bionlp09.md) |
| `data/bionlp11epi.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bionlp11epi.md) |
| `data/bionlp11id.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bionlp11id.md) |
| `data/bionlp13cg.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bionlp13cg.md) |
| `data/bionlp13ge.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bionlp13ge.md) |
| `data/bionlp13pc.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/bionlp13pc.md) |
| `data/biored.*.jsonl` | test/train/val | [`whr778/biored`](https://huggingface.co/datasets/whr778/biored) | registry `hf_jsonl` | [census](docs/biored.md) |
| `data/bkee.*.jsonl` | test/train/val | [`whr778/bkee`](https://huggingface.co/datasets/whr778/bkee) | registry `hf_jsonl` | [census](docs/bkee.md) |
| `data/casie.*.jsonl` | test/train/val | [`whr778/casie`](https://huggingface.co/datasets/whr778/casie) | registry `hf_jsonl` | [census](docs/casie.md) |
| `data/casualty_anchorless.*.jsonl` | train | [`whr778/casualty_anchorless`](https://huggingface.co/datasets/whr778/casualty_anchorless) | registry `hf_jsonl` | [census](docs/casualty_anchorless.md) |
| `data/casualty_docee.*.jsonl` | test/train/val | [`whr778/casualty_docee`](https://huggingface.co/datasets/whr778/casualty_docee) | registry `hf_jsonl` | [census](docs/casualty_docee.md) |
| `data/casualty_events.*.jsonl` | test/train/val | [`whr778/casualty_events`](https://huggingface.co/datasets/whr778/casualty_events) | registry `hf_jsonl` | [census](docs/casualty_events.md) |
| `data/casualty_ft.*.jsonl` | test/train/val | [`whr778/casualty_ft`](https://huggingface.co/datasets/whr778/casualty_ft) | registry `hf_jsonl` | [census](docs/casualty_ft.md) |
| `data/casualty_loc_muted.*.jsonl` | test/train/val | [`whr778/casualty_loc_muted`](https://huggingface.co/datasets/whr778/casualty_loc_muted) | registry `hf_jsonl` | [census](docs/casualty_loc_muted.md) |
| `data/casualty_loc_probe_focal_last.*.jsonl` | test | [`whr778/casualty_loc_probe_focal_last`](https://huggingface.co/datasets/whr778/casualty_loc_probe_focal_last) | registry `hf_jsonl` | [census](docs/casualty_loc_probe_focal_last.md) |
| `data/casualty_loc_split.*.jsonl` | test/train/val | [`whr778/casualty_loc_split`](https://huggingface.co/datasets/whr778/casualty_loc_split) | registry `hf_jsonl` | [census](docs/casualty_loc_split.md) |
| `data/casualty_multi.*.jsonl` | test/train/val | [`whr778/casualty_multi`](https://huggingface.co/datasets/whr778/casualty_multi) | registry `hf_jsonl` | [census](docs/casualty_multi.md) |
| `data/casualty_multi_loc.*.jsonl` | train | [`whr778/casualty_multi_loc`](https://huggingface.co/datasets/whr778/casualty_multi_loc) | registry `hf_jsonl` | [census](docs/casualty_multi_loc.md) |
| `data/casualty_ml.*.jsonl` | test/train/val | [`whr778/casualty_ml`](https://huggingface.co/datasets/whr778/casualty_ml) | registry `hf_jsonl` | [census](docs/casualty_ml.md) |
| `data/cas_ann_en.jsonl` | (unsplit) | [`whr778/cas_ann_en`](https://huggingface.co/datasets/whr778/cas_ann_en) | direct upload | [census](docs/cas_ann_en.md) |
| `data/cas_ann_ccnews.jsonl` | (unsplit) | none; an input to [`whr778/casualty_ml`](https://huggingface.co/datasets/whr778/casualty_ml) | no separate registry entry | [census](docs/cas_ann_ccnews.md) |
| `data/casualty_natural.*.jsonl` | train | [`whr778/casualty_natural`](https://huggingface.co/datasets/whr778/casualty_natural) | registry `hf_jsonl` | [census](docs/casualty_natural.md) |
| `data/cc_news_haiku45.*.jsonl` | test/train/val | [`whr778/cc_news_haiku45`](https://huggingface.co/datasets/whr778/cc_news_haiku45) | registry `hf_jsonl` | [census](docs/cc_news_haiku45.md) |
| `data/cc_news_ru_grok47.*.jsonl` | test/train/val | [`whr778/cc_news_ru_grok47`](https://huggingface.co/datasets/whr778/cc_news_ru_grok47) | registry `hf_jsonl` | [census](docs/cc_news_ru_grok47.md) |
| `data/chfinann.*.jsonl` | test/train/val | [`whr778/chfinann`](https://huggingface.co/datasets/whr778/chfinann) | registry `hf_jsonl` | [census](docs/chfinann.md) |
| `data/cmnee.*.jsonl` | test/train/val | [`whr778/cmnee`](https://huggingface.co/datasets/whr778/cmnee) | registry `hf_jsonl` | [census](docs/cmnee.md) |
| `data/collection3.*.jsonl` | test/train/val | [`whr778/collection3`](https://huggingface.co/datasets/whr778/collection3) | registry `hf_jsonl` | [census](docs/collection3.md) |
| `data/craft.*.jsonl` | test/train/val | [`whr778/craft`](https://huggingface.co/datasets/whr778/craft) | registry `hf_jsonl` | [census](docs/craft.md) |
| `data/docee.*.jsonl` | test/train/val | [`whr778/docee`](https://huggingface.co/datasets/whr778/docee) | registry `hf_jsonl` | [census](docs/docee.md) |
| `data/docfee.*.jsonl` | test/train/val | [`whr778/docfee`](https://huggingface.co/datasets/whr778/docfee) | registry `hf_jsonl` | [census](docs/docfee.md) |
| `data/docred.*.jsonl` | test/train/val | [`whr778/docred`](https://huggingface.co/datasets/whr778/docred) | registry `hf_jsonl` | [census](docs/docred.md) |
| `data/duee.*.jsonl` | train/val | [`whr778/duee`](https://huggingface.co/datasets/whr778/duee) | registry `hf_jsonl` | [census](docs/duee.md) |
| `data/events_biotech.*.jsonl` | single/test/train/val | [`whr778/events_biotech`](https://huggingface.co/datasets/whr778/events_biotech) | registry `hf_jsonl` | [census](docs/events_biotech.md) |
| `data/ex_ptm.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/ex_ptm.md) |
| `data/factrueval.*.jsonl` | test/train | [`whr778/factrueval`](https://huggingface.co/datasets/whr778/factrueval) | registry `hf_jsonl` | [census](docs/factrueval.md) |
| `data/finer_ord.*.jsonl` | test/train/val | [`whr778/finer_ord`](https://huggingface.co/datasets/whr778/finer_ord) | registry `hf_jsonl` | [census](docs/finer_ord.md) |
| `data/gate2.*.jsonl` | test/train/val | [`whr778/gate2-casualty-relevance`](https://huggingface.co/datasets/whr778/gate2-casualty-relevance) | registry `hf_jsonl` | [census](docs/gate2.md) |
| `data/gate_ann.*.jsonl` | single | [`whr778/gate2-casualty-relevance`](https://huggingface.co/datasets/whr778/gate2-casualty-relevance) | raw adjudication | [census](docs/gate_ann.md) |
| `data/gliclass_logic.*.jsonl` | single/test/train/val | [`whr778/gliclass_logic`](https://huggingface.co/datasets/whr778/gliclass_logic) | registry `hf_jsonl` | [census](docs/gliclass_logic.md) |
| `data/gliclass_rac.*.jsonl` | test/train/val | [`whr778/gliclass_rac`](https://huggingface.co/datasets/whr778/gliclass_rac) | registry `hf_jsonl` | [census](docs/gliclass_rac.md) |
| `data/gliner_multilingual.*.jsonl` | single/test/train/val | [`whr778/gliner_multilingual`](https://huggingface.co/datasets/whr778/gliner_multilingual) | registry `hf_jsonl` | [census](docs/gliner_multilingual.md) |
| `data/guide_scores.mix_natural.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.mix_natural.md) |
| `data/guide_scores.mix_natural.dedup.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.mix_natural.dedup.md) |
| `data/guide_scores.mix_natural.shard0.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.mix_natural.shard0.md) |
| `data/guide_scores.mix_natural.shard1.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.mix_natural.shard1.md) |
| `data/guide_scores.mix_natural.shard2.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.mix_natural.shard2.md) |
| `data/guide_scores.mix_natural.shard3.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.mix_natural.shard3.md) |
| `data/guide_scores.rams_baseword.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.rams_baseword.md) |
| `data/guide_scores.rams_baseword.dedup.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.rams_baseword.dedup.md) |
| `data/guide_scores.rams_baseword.shard0.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.rams_baseword.shard0.md) |
| `data/guide_scores.rams_baseword.shard1.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.rams_baseword.shard1.md) |
| `data/guide_scores.rams_baseword.shard2.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.rams_baseword.shard2.md) |
| `data/guide_scores.rams_baseword.shard3.*.jsonl` | single | [`whr778/gliner2-guide-scores`](https://huggingface.co/datasets/whr778/gliner2-guide-scores) | precompute | [census](docs/guide_scores.rams_baseword.shard3.md) |
| `data/jnlpba.*.jsonl` | test/train/val | [`whr778/jnlpba`](https://huggingface.co/datasets/whr778/jnlpba) | registry `hf_jsonl` | [census](docs/jnlpba.md) |
| `data/kaznerd.*.jsonl` | test/train/val | [`whr778/kaznerd`](https://huggingface.co/datasets/whr778/kaznerd) | registry `hf_jsonl` | [census](docs/kaznerd.md) |
| `data/klue_ner.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/klue_ner.md) |
| `data/klue_re.*.jsonl` | test/train/val | [`whr778/klue_re`](https://huggingface.co/datasets/whr778/klue_re) | registry `hf_jsonl` | [census](docs/klue_re.md) |
| `data/knowledgator_gliner.*.jsonl` | single/test/train/val | [`whr778/knowledgator_gliner`](https://huggingface.co/datasets/whr778/knowledgator_gliner) | registry `hf_jsonl` | [census](docs/knowledgator_gliner.md) |
| `data/linnaeus.*.jsonl` | test/train/val | [`whr778/linnaeus`](https://huggingface.co/datasets/whr778/linnaeus) | registry `hf_jsonl` | [census](docs/linnaeus.md) |
| `data/masakhaner.*.jsonl` | test/train/val | [`whr778/masakhaner`](https://huggingface.co/datasets/whr778/masakhaner) | registry `hf_jsonl` | [census](docs/masakhaner.md) |
| `data/masakhaner_bam.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_bam.md) |
| `data/masakhaner_bbj.*.jsonl` | test/train/val | [`whr778/masakhaner_bbj`](https://huggingface.co/datasets/whr778/masakhaner_bbj) | registry `hf_jsonl` | [census](docs/masakhaner_bbj.md) |
| `data/masakhaner_ewe.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_ewe.md) |
| `data/masakhaner_fon.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_fon.md) |
| `data/masakhaner_hau.*.jsonl` | test/train/val | [`whr778/masakhaner_hau`](https://huggingface.co/datasets/whr778/masakhaner_hau) | registry `hf_jsonl` | [census](docs/masakhaner_hau.md) |
| `data/masakhaner_ibo.*.jsonl` | test/train/val | [`whr778/masakhaner_ibo`](https://huggingface.co/datasets/whr778/masakhaner_ibo) | registry `hf_jsonl` | [census](docs/masakhaner_ibo.md) |
| `data/masakhaner_kin.*.jsonl` | test/train/val | [`whr778/masakhaner_kin`](https://huggingface.co/datasets/whr778/masakhaner_kin) | registry `hf_jsonl` | [census](docs/masakhaner_kin.md) |
| `data/masakhaner_lug.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_lug.md) |
| `data/masakhaner_luo.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_luo.md) |
| `data/masakhaner_mos.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_mos.md) |
| `data/masakhaner_nya.*.jsonl` | test/train/val | [`whr778/masakhaner_nya`](https://huggingface.co/datasets/whr778/masakhaner_nya) | registry `hf_jsonl` | [census](docs/masakhaner_nya.md) |
| `data/masakhaner_pcm.*.jsonl` | test/train/val | [`whr778/masakhaner_pcm`](https://huggingface.co/datasets/whr778/masakhaner_pcm) | registry `hf_jsonl` | [census](docs/masakhaner_pcm.md) |
| `data/masakhaner_sna.*.jsonl` | test/train/val | [`whr778/masakhaner_sna`](https://huggingface.co/datasets/whr778/masakhaner_sna) | registry `hf_jsonl` | [census](docs/masakhaner_sna.md) |
| `data/masakhaner_swa.*.jsonl` | test/train/val | [`whr778/masakhaner_swa`](https://huggingface.co/datasets/whr778/masakhaner_swa) | registry `hf_jsonl` | [census](docs/masakhaner_swa.md) |
| `data/masakhaner_tsn.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_tsn.md) |
| `data/masakhaner_twi.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_twi.md) |
| `data/masakhaner_wol.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_wol.md) |
| `data/masakhaner_xho.*.jsonl` | test/train/val | [`whr778/masakhaner_xho`](https://huggingface.co/datasets/whr778/masakhaner_xho) | registry `hf_jsonl` | [census](docs/masakhaner_xho.md) |
| `data/masakhaner_yor.*.jsonl` | test/train/val | [`whr778/masakhaner_yor`](https://huggingface.co/datasets/whr778/masakhaner_yor) | registry `hf_jsonl` | [census](docs/masakhaner_yor.md) |
| `data/masakhaner_zul.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhaner_zul.md) |
| `data/masakhanews.*.jsonl` | test/train/val | [`whr778/masakhanews`](https://huggingface.co/datasets/whr778/masakhanews) | registry `hf_jsonl` | [census](docs/masakhanews.md) |
| `data/masakhanews_amh.*.jsonl` | test/train/val | [`whr778/masakhanews_amh`](https://huggingface.co/datasets/whr778/masakhanews_amh) | registry `hf_jsonl` | [census](docs/masakhanews_amh.md) |
| `data/masakhanews_eng.*.jsonl` | test/train/val | [`whr778/masakhanews_eng`](https://huggingface.co/datasets/whr778/masakhanews_eng) | registry `hf_jsonl` | [census](docs/masakhanews_eng.md) |
| `data/masakhanews_fra.*.jsonl` | test/train/val | [`whr778/masakhanews_fra`](https://huggingface.co/datasets/whr778/masakhanews_fra) | registry `hf_jsonl` | [census](docs/masakhanews_fra.md) |
| `data/masakhanews_hau.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_hau.md) |
| `data/masakhanews_ibo.*.jsonl` | test/train/val | [`whr778/masakhanews_ibo`](https://huggingface.co/datasets/whr778/masakhanews_ibo) | registry `hf_jsonl` | [census](docs/masakhanews_ibo.md) |
| `data/masakhanews_lin.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_lin.md) |
| `data/masakhanews_lug.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_lug.md) |
| `data/masakhanews_orm.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_orm.md) |
| `data/masakhanews_pcm.*.jsonl` | test/train/val | [`whr778/masakhanews_pcm`](https://huggingface.co/datasets/whr778/masakhanews_pcm) | registry `hf_jsonl` | [census](docs/masakhanews_pcm.md) |
| `data/masakhanews_run.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_run.md) |
| `data/masakhanews_sna.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_sna.md) |
| `data/masakhanews_som.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_som.md) |
| `data/masakhanews_swa.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_swa.md) |
| `data/masakhanews_tir.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_tir.md) |
| `data/masakhanews_xho.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_xho.md) |
| `data/masakhanews_yor.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/masakhanews_yor.md) |
| `data/maven.*.jsonl` | test/train/val | [`whr778/maven`](https://huggingface.co/datasets/whr778/maven) | registry `hf_jsonl` | [census](docs/maven.md) |
| `data/maven_ner.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/maven_ner.md) |
| `data/mee_english.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_english.md) |
| `data/mee_hindi.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_hindi.md) |
| `data/mee_japanese.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_japanese.md) |
| `data/mee_korean.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_korean.md) |
| `data/mee_polish.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_polish.md) |
| `data/mee_portuguese.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_portuguese.md) |
| `data/mee_spanish.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_spanish.md) |
| `data/mee_turkish.*.jsonl` | test/train/val | [`whr778/mee`](https://huggingface.co/datasets/whr778/mee) | registry `hf_jsonl` | [census](docs/mee_turkish.md) |
| `data/mendeley_ed.*.jsonl` | test/train/val | [`whr778/mendeley_ed`](https://huggingface.co/datasets/whr778/mendeley_ed) | registry `hf_jsonl` | [census](docs/mendeley_ed.md) |
| `data/mendeley_ner.*.jsonl` | test/train/val | [`whr778/mendeley_ner`](https://huggingface.co/datasets/whr778/mendeley_ner) | registry `hf_jsonl` | [census](docs/mendeley_ner.md) |
| `data/mix_anchorless.*.jsonl` | test/train/val | [`whr778/mix_anchorless`](https://huggingface.co/datasets/whr778/mix_anchorless) | registry `hf_jsonl` | [census](docs/mix_anchorless.md) |
| `data/mix_natural.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/mix_natural.md) |
| `data/ncbi_disease.*.jsonl` | test/train/val | [`whr778/ncbi_disease`](https://huggingface.co/datasets/whr778/ncbi_disease) | registry `hf_jsonl` | [census](docs/ncbi_disease.md) |
| `data/ner_uk.*.jsonl` | test/train | [`whr778/ner_uk`](https://huggingface.co/datasets/whr778/ner_uk) | registry `hf_jsonl` | [census](docs/ner_uk.md) |
| `data/nerel.*.jsonl` | test/train/val | [`whr778/nerel`](https://huggingface.co/datasets/whr778/nerel) | registry `hf_jsonl` | [census](docs/nerel.md) |
| `data/nuner_full.*.jsonl` | single/test/train/val | [`whr778/nuner_full`](https://huggingface.co/datasets/whr778/nuner_full) | registry `hf_jsonl` | [census](docs/nuner_full.md) |
| `data/paraloq_json.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/paraloq_json.md) |
| `data/phoner_covid19.*.jsonl` | test/train/val | [`whr778/phoner_covid19`](https://huggingface.co/datasets/whr778/phoner_covid19) | registry `hf_jsonl` | [census](docs/phoner_covid19.md) |
| `data/pile_ner_def.*.jsonl` | single/test/train/val | [`whr778/pile_ner_def`](https://huggingface.co/datasets/whr778/pile_ner_def) | registry `hf_jsonl` | [census](docs/pile_ner_def.md) |
| `data/pile_ner_def_ab.*.jsonl` | test/train/val | [`whr778/pile_ner_def_ab`](https://huggingface.co/datasets/whr778/pile_ner_def_ab) | registry `hf_jsonl` | [census](docs/pile_ner_def_ab.md) |
| `data/pile_ner_phrase_labels.*.jsonl` | test/train/val | [`whr778/pile_ner_phrase_labels`](https://huggingface.co/datasets/whr778/pile_ner_phrase_labels) | registry `hf_jsonl` | [census](docs/pile_ner_phrase_labels.md) |
| `data/pile_ner_standard_labels.*.jsonl` | test/train/val | [`whr778/pile_ner_standard_labels`](https://huggingface.co/datasets/whr778/pile_ner_standard_labels) | registry `hf_jsonl` | [census](docs/pile_ner_standard_labels.md) |
| `data/professorbob_re.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/professorbob_re.md) |
| `data/pubmed_abstracts_ner.*.jsonl` | test/train/val | [`whr778/pubmed_abstracts_ner`](https://huggingface.co/datasets/whr778/pubmed_abstracts_ner) | registry `hf_jsonl` | [census](docs/pubmed_abstracts_ner.md) |
| `data/rams.*.jsonl` | dev/test/train/val | [`whr778/rams`](https://huggingface.co/datasets/whr778/rams) | registry `hf_jsonl` | [census](docs/rams.md) |
| `data/redocred.*.jsonl` | test/train/val | [`whr778/redocred`](https://huggingface.co/datasets/whr778/redocred) | registry `hf_jsonl` | [census](docs/redocred.md) |
| `data/replay_137k30.*.jsonl` | test/train/val | [`whr778/replay_137k30`](https://huggingface.co/datasets/whr778/replay_137k30) | registry `hf_jsonl` | [census](docs/replay_137k30.md) |
| `data/replay_pile30.*.jsonl` | test/train/val | [`whr778/replay_pile30`](https://huggingface.co/datasets/whr778/replay_pile30) | registry `hf_jsonl` | [census](docs/replay_pile30.md) |
| `data/runne.*.jsonl` | test/train | [`whr778/runne`](https://huggingface.co/datasets/whr778/runne) | registry `hf_jsonl` | [census](docs/runne.md) |
| `data/scientific_text.*.jsonl` | single/test/train/val | [`whr778/scientific_text`](https://huggingface.co/datasets/whr778/scientific_text) | registry `hf_jsonl` | [census](docs/scientific_text.md) |
| `data/scierc.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/scierc.md) |
| `data/sentence_rex.*.jsonl` | single/test/train/val | [`whr778/sentence_rex`](https://huggingface.co/datasets/whr778/sentence_rex) | registry `hf_jsonl` | [census](docs/sentence_rex.md) |
| `data/stockmark_jpn.*.jsonl` | test/train/val | [`whr778/gliner2-corpora-archive`](https://huggingface.co/datasets/whr778/gliner2-corpora-archive) | archive only | [census](docs/stockmark_jpn.md) |
| `data/synthetic_haiku45_5k.*.jsonl` | test/train/val | [`whr778/synthetic_haiku45_5k`](https://huggingface.co/datasets/whr778/synthetic_haiku45_5k) | registry `hf_jsonl` | [census](docs/synthetic_haiku45_5k.md) |
| `data/synthetic_haiku45_5k_coerced.*.jsonl` | test/train/val | [`whr778/synthetic_haiku45_5k-coerced`](https://huggingface.co/datasets/whr778/synthetic_haiku45_5k-coerced) | registry `hf_jsonl` | [census](docs/synthetic_haiku45_5k_coerced.md) |
| `data/synthetic_sonnet5_1k.*.jsonl` | test/train/val | [`whr778/synthetic_sonnet5_1k`](https://huggingface.co/datasets/whr778/synthetic_sonnet5_1k) | registry `hf_jsonl` | [census](docs/synthetic_sonnet5_1k.md) |
| `data/text2json.*.jsonl` | test/train/val | [`whr778/text2json`](https://huggingface.co/datasets/whr778/text2json) | registry `hf_jsonl` | [census](docs/text2json.md) |
| `data/thainer_v2_2.*.jsonl` | test/train/val | [`whr778/thainer_v2_2`](https://huggingface.co/datasets/whr778/thainer_v2_2) | registry `hf_jsonl` | [census](docs/thainer_v2_2.md) |
| `data/vietnamese_ecommerce_ner.*.jsonl` | test/train/val | [`whr778/vietnamese_ecommerce_ner`](https://huggingface.co/datasets/whr778/vietnamese_ecommerce_ner) | registry `hf_jsonl` | [census](docs/vietnamese_ecommerce_ner.md) |
| `data/warmstart_mix.*.jsonl` | train/val | [`whr778/warmstart_mix`](https://huggingface.co/datasets/whr778/warmstart_mix) | registry `hf_jsonl` | [census](docs/warmstart_mix.md) |
| `data/wikievents.*.jsonl` | dev/test/train | [`whr778/wikievents`](https://huggingface.co/datasets/whr778/wikievents) | registry `hf_jsonl` | [census](docs/wikievents.md) |
| `data/wojood.*.jsonl` | test/train/val | [`whr778/wojood`](https://huggingface.co/datasets/whr778/wojood) | registry `hf_jsonl` | [census](docs/wojood.md) |
| `data/wojood_fine.*.jsonl` | test/train/val | [`whr778/wojood_fine`](https://huggingface.co/datasets/whr778/wojood_fine) | registry `hf_jsonl` | [census](docs/wojood_fine.md) |
| `data/wojood_gaza.*.jsonl` | test/val | [`whr778/wojood_gaza`](https://huggingface.co/datasets/whr778/wojood_gaza) | registry `hf_jsonl` | [census](docs/wojood_gaza.md) |
| `data/wojood_hadath.*.jsonl` | test/train/val | [`whr778/wojood_hadath`](https://huggingface.co/datasets/whr778/wojood_hadath) | registry `hf_jsonl` | [census](docs/wojood_hadath.md) |

## Datasets by language

One language per record, from the census (`lumi`, ISO 639-2), the same detector `eval_by_language` uses. A dataset is listed under a language when that language is at least 5% of its records. The count is records in that language, and the share is of that dataset. A language under 5% stays in the dataset's own census. `und` means the detector did not decide.

### ara — Arabic

| dataset | records | share |
|---|--:|--:|
| [wojood](docs/wojood.md) | 25,392 | 98.87% |
| [wojood_fine](docs/wojood_fine.md) | 22,720 | 98.74% |
| [wojood_gaza](docs/wojood_gaza.md) | 789 | 99.50% |
| [wojood_hadath](docs/wojood_hadath.md) | 1,766 | 100.00% |
| [amwal](docs/amwal.md) | 26,094 | 99.98% |
| [arafinnlp2024](docs/arafinnlp2024.md) | 38,754 | 99.24% |
| [arbanking77](docs/arbanking77.md) | 31,146 | 99.18% |

### deu — German

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 17,954 | 9.47% |

### eng — English

| dataset | records | share |
|---|--:|--:|
| [nuner_full](docs/nuner_full.md) | 1,576,178 | 96.00% |
| [gliclass_rac](docs/gliclass_rac.md) | 539,121 | 98.15% |
| [docred](docs/docred.md) | 104,804 | 99.89% |
| [scientific_text](docs/scientific_text.md) | 99,781 | 99.78% |
| [pile_ner_def](docs/pile_ner_def.md) | 87,947 | 92.63% |
| [sentence_rex](docs/sentence_rex.md) | 83,284 | 97.15% |
| [mix_natural](docs/mix_natural.md) | 68,996 | 80.23% |
| [mix_anchorless](docs/mix_anchorless.md) | 68,702 | 80.26% |
| [warmstart_mix](docs/warmstart_mix.md) | 68,702 | 80.26% |
| [pile_ner_def_ab](docs/pile_ner_def_ab.md) | 43,951 | 92.64% |
| [pile_ner_phrase_labels](docs/pile_ner_phrase_labels.md) | 43,951 | 92.64% |
| [pile_ner_standard_labels](docs/pile_ner_standard_labels.md) | 43,951 | 92.64% |
| [pubmed_abstracts_ner](docs/pubmed_abstracts_ner.md) | 34,607 | 99.92% |
| [casualty_ft](docs/casualty_ft.md) | 31,539 | 100.00% |
| [casualty_multi](docs/casualty_multi.md) | 31,350 | 100.00% |
| [casualty_anchorless](docs/casualty_anchorless.md) | 29,324 | 100.00% |
| [casualty_multi_loc](docs/casualty_multi_loc.md) | 29,324 | 100.00% |
| [casualty_natural](docs/casualty_natural.md) | 29,324 | 100.00% |
| [casualty_loc_split](docs/casualty_loc_split.md) | 29,321 | 100.00% |
| [casualty_loc_split_card](docs/casualty_loc_split_card.md) | 29,321 | 100.00% |
| [casualty_loc_muted](docs/casualty_loc_muted.md) | 29,290 | 100.00% |
| [casualty_events](docs/casualty_events.md) | 29,145 | 100.00% |
| [docee](docs/docee.md) | 27,287 | 99.93% |
| [knowledgator_gliner](docs/knowledgator_gliner.md) | 23,559 | 99.18% |
| [tr_dose31263](docs/tr_dose31263.md) | 22,564 | 36.09% |
| [gliner_multilingual](docs/gliner_multilingual.md) | 21,469 | 11.32% |
| [casualty_ml](docs/casualty_ml.md) | 20,908 | 33.34% |
| [casualty_ml_eb22g](docs/casualty_ml_eb22g.md) | 20,631 | 33.34% |
| [cc_news_haiku45](docs/cc_news_haiku45.md) | 19,835 | 99.39% |
| [tr_dose15000](docs/tr_dose15000.md) | 19,424 | 46.62% |
| [jnlpba](docs/jnlpba.md) | 19,192 | 97.12% |
| [cc_news_haiku45_coref_llm](docs/cc_news_haiku45_coref_llm.md) | 19,065 | 99.44% |
| [replay_eb22g_casualty](docs/replay_eb22g_casualty.md) | 18,506 | 56.00% |
| [casualty_docee](docs/casualty_docee.md) | 17,708 | 100.00% |
| [gate_ann](docs/gate_ann.md) | 17,626 | 99.98% |
| [professorbob_re](docs/professorbob_re.md) | 17,203 | 98.92% |
| [tr_dose5000](docs/tr_dose5000.md) | 17,203 | 62.67% |
| [tr_dose0](docs/tr_dose0.md) | 16,139 | 79.35% |
| [loc_control](docs/loc_control.md) | 16,049 | 85.35% |
| [craft](docs/craft.md) | 15,854 | 95.02% |
| [en_cas_candidates](docs/en_cas_candidates.md) | 14,948 | 99.98% |
| [gate3](docs/gate3.md) | 14,511 | 65.47% |
| [gate3_eb22g](docs/gate3_eb22g.md) | 14,511 | 65.47% |
| [replay_eb21_rolesym](docs/replay_eb21_rolesym.md) | 14,511 | 49.57% |
| [gate2_tr](docs/gate2_tr.md) | 14,329 | 74.80% |
| [bc4chemd](docs/bc4chemd.md) | 14,059 | 96.97% |
| [gate2](docs/gate2.md) | 14,039 | 95.86% |
| [mee_english](docs/mee_english.md) | 12,962 | 99.75% |
| [cas_ann_ccnews](docs/cas_ann_ccnews.md) | 12,488 | 99.98% |
| [bc2gm](docs/bc2gm.md) | 9,957 | 97.09% |
| [cas_ann_en](docs/cas_ann_en.md) | 9,645 | 99.97% |
| [biomed_ner](docs/biomed_ner.md) | 9,586 | 99.13% |
| [replay_137k30](docs/replay_137k30.md) | 9,423 | 51.87% |
| [rams](docs/rams.md) | 9,122 | 99.98% |
| [gliclass_logic](docs/gliclass_logic.md) | 8,777 | 88.90% |
| [replay_pile30](docs/replay_pile30.md) | 8,651 | 92.42% |
| [cc_news_events_haiku45](docs/cc_news_events_haiku45.md) | 8,256 | 99.95% |
| [cc_news_events_haiku45_coref_llm](docs/cc_news_events_haiku45_coref_llm.md) | 8,072 | 99.95% |
| [replay_eb21_coref34free](docs/replay_eb21_coref34free.md) | 7,714 | 50.97% |
| [bionlp11epi](docs/bionlp11epi.md) | 7,681 | 97.55% |
| [text2json](docs/text2json.md) | 7,399 | 75.97% |
| [bionlp09](docs/bionlp09.md) | 7,195 | 96.90% |
| [replay_eb21_coref34](docs/replay_eb21_coref34.md) | 7,129 | 50.96% |
| [anatem](docs/anatem.md) | 6,748 | 97.18% |
| [rams_merged](docs/rams_merged.md) | 6,320 | 99.97% |
| [cc_news_events_sonnet55_v2](docs/cc_news_events_sonnet55_v2.md) | 5,594 | 99.95% |
| [bionlp13cg](docs/bionlp13cg.md) | 5,588 | 97.54% |
| [events_biotech](docs/events_biotech.md) | 5,506 | 99.78% |
| [cc_news_events_sonnet55_v2_coref_llm](docs/cc_news_events_sonnet55_v2_coref_llm.md) | 5,477 | 99.95% |
| [synthetic_haiku45_5k_coerced](docs/synthetic_haiku45_5k_coerced.md) | 5,000 | 100.00% |
| [synthetic_haiku45_5k](docs/synthetic_haiku45_5k.md) | 4,997 | 100.00% |
| [bio_ner_relations](docs/bio_ner_relations.md) | 4,947 | 95.19% |
| [replay_eb22g_gate4](docs/replay_eb22g_gate4.md) | 4,924 | 55.90% |
| [bionlp13ge](docs/bionlp13ge.md) | 4,867 | 95.28% |
| [synthetic_events_capped](docs/synthetic_events_capped.md) | 4,727 | 100.00% |
| [bionlp13pc](docs/bionlp13pc.md) | 4,594 | 96.68% |
| [gap_coref](docs/gap_coref.md) | 4,454 | 100.00% |
| [redocred](docs/redocred.md) | 4,049 | 99.93% |
| [ncbi_disease](docs/ncbi_disease.md) | 3,796 | 96.15% |
| [bionlp11id](docs/bionlp11id.md) | 3,758 | 98.25% |
| [bc5cdr](docs/bc5cdr.md) | 3,722 | 95.07% |
| [maven](docs/maven.md) | 3,623 | 100.00% |
| [linnaeus](docs/linnaeus.md) | 2,981 | 96.32% |
| [maven_ner](docs/maven_ner.md) | 2,913 | 100.00% |
| [casualty_loc_probe_focal_last](docs/casualty_loc_probe_focal_last.md) | 2,873 | 100.00% |
| [ex_ptm](docs/ex_ptm.md) | 2,233 | 97.26% |
| [synthetic_sonnet5_1k](docs/synthetic_sonnet5_1k.md) | 1,882 | 100.00% |
| [mendeley_ed](docs/mendeley_ed.md) | 1,722 | 99.42% |
| [mendeley_ner](docs/mendeley_ner.md) | 1,722 | 99.42% |
| [finer_ord](docs/finer_ord.md) | 1,590 | 96.25% |
| [zh_multitask](docs/zh_multitask.md) | 1,487 | 17.03% |
| [cc_news_long](docs/cc_news_long.md) | 1,381 | 97.12% |
| [casie](docs/casie.md) | 1,000 | 100.00% |
| [casie_off](docs/casie_off.md) | 1,000 | 100.00% |
| [casie_typed](docs/casie_typed.md) | 1,000 | 100.00% |
| [cc_news_long.pool](docs/cc_news_long.pool.md) | 736 | 96.34% |
| [tr_dose](docs/tr_dose.md) | 667 | 29.91% |
| [replay_eb21_coref30](docs/replay_eb21_coref30.md) | 527 | 50.82% |
| [lg_twostage](docs/lg_twostage.md) | 500 | 100.00% |
| [lg_twostage_text](docs/lg_twostage_text.md) | 500 | 100.00% |
| [lg_onecall](docs/lg_onecall.md) | 499 | 100.00% |
| [paraloq_json](docs/paraloq_json.md) | 458 | 94.82% |
| [biored](docs/biored.md) | 400 | 100.00% |
| [short_form_probe](docs/short_form_probe.md) | 389 | 97.25% |
| [scierc](docs/scierc.md) | 349 | 100.00% |
| [wikievents_coref_llm](docs/wikievents_coref_llm.md) | 250 | 100.00% |
| [wikievents](docs/wikievents.md) | 239 | 100.00% |
| [wikievents_off](docs/wikievents_off.md) | 199 | 100.00% |
| [gum_coref](docs/gum_coref.md) | 191 | 100.00% |
| [litbank_coref](docs/litbank_coref.md) | 90 | 100.00% |

### fra — French

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 22,408 | 11.81% |

### hin — Hindi

| dataset | records | share |
|---|--:|--:|
| [mee_hindi](docs/mee_hindi.md) | 1,487 | 99.53% |

### ita — Italian

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 22,404 | 11.81% |

### jpn — Japanese

| dataset | records | share |
|---|--:|--:|
| [stockmark_jpn](docs/stockmark_jpn.md) | 4,846 | 99.73% |
| [mee_japanese](docs/mee_japanese.md) | 1,471 | 100.00% |

### kaz — Kazakh

| dataset | records | share |
|---|--:|--:|
| [kaznerd](docs/kaznerd.md) | 57,004 | 96.00% |

### kor — Korean

| dataset | records | share |
|---|--:|--:|
| [klue_re](docs/klue_re.md) | 28,801 | 99.99% |
| [klue_ner](docs/klue_ner.md) | 20,999 | 99.99% |
| [mee_korean](docs/mee_korean.md) | 1,484 | 100.00% |

### nld — Dutch

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 18,912 | 9.97% |

### pol — Polish

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 21,397 | 11.28% |
| [mee_polish](docs/mee_polish.md) | 4,464 | 99.93% |

### por — Portuguese

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 21,474 | 11.32% |
| [mee_portuguese](docs/mee_portuguese.md) | 1,493 | 99.93% |

### rus — Russian

| dataset | records | share |
|---|--:|--:|
| [collection3](docs/collection3.md) | 10,481 | 99.75% |
| [cc_news_ru_grok47](docs/cc_news_ru_grok47.md) | 1,000 | 100.00% |
| [nerel](docs/nerel.md) | 933 | 100.00% |
| [runne](docs/runne.md) | 554 | 100.00% |
| [factrueval](docs/factrueval.md) | 254 | 100.00% |

### spa — Spanish

| dataset | records | share |
|---|--:|--:|
| [gliner_multilingual](docs/gliner_multilingual.md) | 22,850 | 12.05% |
| [mee_spanish](docs/mee_spanish.md) | 3,263 | 99.85% |

### tha — Thai

| dataset | records | share |
|---|--:|--:|
| [thainer_v2_2](docs/thainer_v2_2.md) | 6,034 | 98.90% |

### tur — Turkish

| dataset | records | share |
|---|--:|--:|
| [turkish_pool_general](docs/turkish_pool_general.md) | 253,682 | 99.99% |
| [turkish_pool_general_holdout](docs/turkish_pool_general_holdout.md) | 56,018 | 99.97% |
| [tr_dose31263](docs/tr_dose31263.md) | 31,273 | 50.03% |
| [turkish_event](docs/turkish_event.md) | 30,132 | 99.99% |
| [ev_ann_tr](docs/ev_ann_tr.md) | 29,077 | 99.99% |
| [casualty_ml](docs/casualty_ml.md) | 20,901 | 33.33% |
| [casualty_ml_eb22g](docs/casualty_ml_eb22g.md) | 20,624 | 33.33% |
| [tr_dose15000](docs/tr_dose15000.md) | 16,565 | 39.76% |
| [tr_dose5000](docs/tr_dose5000.md) | 6,564 | 23.91% |
| [turkish_news_candidates](docs/turkish_news_candidates.md) | 5,712 | 100.00% |
| [gate_ann_tr_rest](docs/gate_ann_tr_rest.md) | 4,649 | 100.00% |
| [mee_turkish](docs/mee_turkish.md) | 4,460 | 99.62% |
| [gate3](docs/gate3.md) | 4,278 | 19.30% |
| [gate3_eb22g](docs/gate3_eb22g.md) | 4,278 | 19.30% |
| [gate2_tr](docs/gate2_tr.md) | 4,220 | 22.03% |
| [replay_eb21_rolesym](docs/replay_eb21_rolesym.md) | 3,046 | 10.40% |
| [replay_eb22g_casualty](docs/replay_eb22g_casualty.md) | 2,991 | 9.05% |
| [tr_dose0](docs/tr_dose0.md) | 1,564 | 7.69% |
| [tr_dose](docs/tr_dose.md) | 1,563 | 70.09% |
| [replay_eb21_coref34free](docs/replay_eb21_coref34free.md) | 1,527 | 10.09% |
| [replay_eb21_coref34](docs/replay_eb21_coref34.md) | 1,412 | 10.09% |
| [turkish_eval_candidates](docs/turkish_eval_candidates.md) | 1,134 | 100.00% |
| [gate_ann_tr_pilot](docs/gate_ann_tr_pilot.md) | 989 | 100.00% |
| [replay_eb22g_gate4](docs/replay_eb22g_gate4.md) | 798 | 9.06% |
| [ev_ann_tr_pilot2](docs/ev_ann_tr_pilot2.md) | 575 | 100.00% |
| [ev_ann_tr_pilot](docs/ev_ann_tr_pilot.md) | 480 | 100.00% |
| [replay_eb21_coref30](docs/replay_eb21_coref30.md) | 104 | 10.03% |

### ukr — Ukrainian

| dataset | records | share |
|---|--:|--:|
| [ner_uk](docs/ner_uk.md) | 558 | 100.00% |

### vie — Vietnamese

| dataset | records | share |
|---|--:|--:|
| [phoner_covid19](docs/phoner_covid19.md) | 9,367 | 100.00% |
| [bkee](docs/bkee.md) | 5,910 | 99.92% |
| [vietnamese_ecommerce_ner](docs/vietnamese_ecommerce_ner.md) | 2,792 | 93.28% |

### zho — Chinese

| dataset | records | share |
|---|--:|--:|
| [docee_zh](docs/docee_zh.md) | 33,654 | 99.25% |
| [chfinann](docs/chfinann.md) | 32,040 | 100.00% |
| [casualty_ml](docs/casualty_ml.md) | 20,879 | 33.30% |
| [casualty_ml_eb22g](docs/casualty_ml_eb22g.md) | 20,602 | 33.30% |
| [docfee](docs/docfee.md) | 19,007 | 100.00% |
| [mix_anchorless](docs/mix_anchorless.md) | 14,333 | 16.74% |
| [warmstart_mix](docs/warmstart_mix.md) | 14,333 | 16.74% |
| [mix_natural](docs/mix_natural.md) | 14,324 | 16.66% |
| [cmnee](docs/cmnee.md) | 13,610 | 99.99% |
| [cmnee_roles_ner](docs/cmnee_roles_ner.md) | 13,610 | 99.99% |
| [cmnee_typed](docs/cmnee_typed.md) | 13,610 | 99.99% |
| [cmnee_ner](docs/cmnee_ner.md) | 13,605 | 99.99% |
| [duee](docs/duee.md) | 11,443 | 87.65% |
| [duee_typed](docs/duee_typed.md) | 11,443 | 87.65% |
| [duee_ner](docs/duee_ner.md) | 11,178 | 87.76% |
| [replay_eb21_rolesym](docs/replay_eb21_rolesym.md) | 11,161 | 38.12% |
| [replay_eb22g_casualty](docs/replay_eb22g_casualty.md) | 10,969 | 33.19% |
| [cmnee_ner_off](docs/cmnee_ner_off.md) | 9,281 | 100.00% |
| [replay_137k30](docs/replay_137k30.md) | 8,172 | 44.98% |
| [tr_dose31263](docs/tr_dose31263.md) | 8,170 | 13.07% |
| [zh_multitask](docs/zh_multitask.md) | 7,149 | 81.89% |
| [zh_multitask_noreplay](docs/zh_multitask_noreplay.md) | 5,854 | 99.69% |
| [replay_eb21_coref34free](docs/replay_eb21_coref34free.md) | 5,581 | 36.88% |
| [tr_dose15000](docs/tr_dose15000.md) | 5,326 | 12.78% |
| [replay_eb21_coref34](docs/replay_eb21_coref34.md) | 5,153 | 36.83% |
| [tr_dose5000](docs/tr_dose5000.md) | 3,441 | 12.54% |
| [gate3](docs/gate3.md) | 3,368 | 15.20% |
| [gate3_eb22g](docs/gate3_eb22g.md) | 3,368 | 15.20% |
| [replay_eb22g_gate4](docs/replay_eb22g_gate4.md) | 2,926 | 33.22% |
| [loc_control](docs/loc_control.md) | 2,588 | 13.76% |
| [tr_dose0](docs/tr_dose0.md) | 2,469 | 12.14% |
| [replay_eb21_coref30](docs/replay_eb21_coref30.md) | 381 | 36.74% |

### MasakhaNER and MasakhaNEWS

Each `masakhaner_<code>` and `masakhanews_<code>` file is one Masakha split. The code in the filename is the language of that split. The detector leaves many of these files `und`, and a share it does assign is often a different language, so these files are not filed under the detected code. The combined `masakhaner` and `masakhanews` files mix every split.

| language | dataset | records | detected share of this code | und share |
|---|---|--:|--:|--:|
| amh — Amharic | [masakhanews_amh](docs/masakhanews_amh.md) | 1,735 | 100.00% | 0.00% |
| bam — Bambara | [masakhaner_bam](docs/masakhaner_bam.md) | 3,033 | 0.00% | 58.46% |
| bbj — Ghomala | [masakhaner_bbj](docs/masakhaner_bbj.md) | 2,558 | 0.00% | 49.14% |
| eng — English | [masakhanews_eng](docs/masakhanews_eng.md) | 4,728 | 100.00% | 0.00% |
| ewe | [masakhaner_ewe](docs/masakhaner_ewe.md) | 3,739 | 0.00% | 82.96% |
| fon | [masakhaner_fon](docs/masakhaner_fon.md) | 3,425 | 0.00% | 56.79% |
| fra — French | [masakhanews_fra](docs/masakhanews_fra.md) | 2,105 | 100.00% | 0.00% |
| hau — Hausa | [masakhaner_hau](docs/masakhaner_hau.md) | 6,369 | 0.00% | 72.41% |
| hau — Hausa | [masakhanews_hau](docs/masakhanews_hau.md) | 3,173 | 0.00% | 70.22% |
| ibo — Igbo | [masakhaner_ibo](docs/masakhaner_ibo.md) | 5,793 | 0.00% | 63.94% |
| ibo — Igbo | [masakhanews_ibo](docs/masakhanews_ibo.md) | 1,834 | 0.00% | 84.84% |
| kin — Kinyarwanda | [masakhaner_kin](docs/masakhaner_kin.md) | 6,993 | 0.00% | 78.59% |
| lin — Lingala | [masakhanews_lin](docs/masakhanews_lin.md) | 870 | 0.00% | 12.64% |
| lug — Ganda | [masakhaner_lug](docs/masakhaner_lug.md) | 5,757 | 0.00% | 72.92% |
| lug — Ganda | [masakhanews_lug](docs/masakhanews_lug.md) | 1,104 | 0.00% | 71.92% |
| luo — Luo (Kenya and Tanzania) | [masakhaner_luo](docs/masakhaner_luo.md) | 5,499 | 0.00% | 76.60% |
| mixed | [masakhaner](docs/masakhaner.md) | 96,987 | — | 65.17% |
| mixed | [masakhanews](docs/masakhanews.md) | 30,829 | — | 39.78% |
| mos — Mossi | [masakhaner_mos](docs/masakhaner_mos.md) | 3,104 | 0.00% | 82.28% |
| nya — Nyanja | [masakhaner_nya](docs/masakhaner_nya.md) | 6,209 | 0.00% | 66.98% |
| orm — Oromo | [masakhanews_orm](docs/masakhanews_orm.md) | 1,615 | 0.00% | 73.50% |
| pcm — Nigerian Pidgin | [masakhaner_pcm](docs/masakhaner_pcm.md) | 4,810 | 0.00% | 46.34% |
| pcm — Nigerian Pidgin | [masakhanews_pcm](docs/masakhanews_pcm.md) | 1,511 | 0.00% | 32.03% |
| run — Rundi | [masakhanews_run](docs/masakhanews_run.md) | 1,598 | 0.00% | 55.38% |
| sna — Shona | [masakhaner_sna](docs/masakhaner_sna.md) | 7,602 | 0.00% | 94.54% |
| sna — Shona | [masakhanews_sna](docs/masakhanews_sna.md) | 1,842 | 0.00% | 100.00% |
| som — Somali | [masakhanews_som](docs/masakhanews_som.md) | 1,463 | 6.43% | 93.51% |
| swa — Swahili | [masakhaner_swa](docs/masakhaner_swa.md) | 7,552 | 89.78% | 9.31% |
| swa — Swahili | [masakhanews_swa](docs/masakhanews_swa.md) | 2,371 | 99.87% | 0.08% |
| tir — Tigrinya | [masakhanews_tir](docs/masakhanews_tir.md) | 1,356 | 0.00% | 0.00% |
| tsn — Tswana | [masakhaner_tsn](docs/masakhaner_tsn.md) | 3,352 | 0.00% | 53.28% |
| twi | [masakhaner_twi](docs/masakhaner_twi.md) | 2,779 | 0.00% | 89.49% |
| wol — Wolof | [masakhaner_wol](docs/masakhaner_wol.md) | 3,590 | 0.00% | 66.10% |
| xho — Xhosa | [masakhaner_xho](docs/masakhaner_xho.md) | 4,760 | 0.00% | 87.18% |
| xho — Xhosa | [masakhanews_xho](docs/masakhanews_xho.md) | 1,476 | 0.00% | 98.64% |
| yor — Yoruba | [masakhaner_yor](docs/masakhaner_yor.md) | 6,086 | 7.99% | 31.50% |
| yor — Yoruba | [masakhanews_yor](docs/masakhanews_yor.md) | 2,050 | 61.46% | 17.27% |
| zul — Zulu | [masakhaner_zul](docs/masakhaner_zul.md) | 4,188 | 0.00% | 83.57% |

### und — undetermined

No detected language reaches 5% of these records. The guide-score files are precomputes; the detector returned `und` on every record.

| dataset | records | und share |
|---|--:|--:|
| [guide_scores.mix_natural](docs/guide_scores.mix_natural.md) | 46,581 | 100.00% |
| [guide_scores.mix_natural.dedup](docs/guide_scores.mix_natural.dedup.md) | 46,149 | 100.00% |
| [guide_scores.rams_baseword](docs/guide_scores.rams_baseword.md) | 12,602 | 100.00% |
| [guide_scores.mix_natural.shard3](docs/guide_scores.mix_natural.shard3.md) | 11,751 | 100.00% |
| [guide_scores.mix_natural.shard1](docs/guide_scores.mix_natural.shard1.md) | 11,690 | 100.00% |
| [guide_scores.mix_natural.shard2](docs/guide_scores.mix_natural.shard2.md) | 11,610 | 100.00% |
| [guide_scores.mix_natural.shard0](docs/guide_scores.mix_natural.shard0.md) | 11,530 | 100.00% |
| [guide_scores.rams_baseword.dedup](docs/guide_scores.rams_baseword.dedup.md) | 9,536 | 100.00% |
| [guide_scores.rams_baseword.shard0](docs/guide_scores.rams_baseword.shard0.md) | 3,162 | 100.00% |
| [guide_scores.rams_baseword.shard3](docs/guide_scores.rams_baseword.shard3.md) | 3,151 | 100.00% |
| [guide_scores.rams_baseword.shard1](docs/guide_scores.rams_baseword.shard1.md) | 3,149 | 100.00% |
| [guide_scores.rams_baseword.shard2](docs/guide_scores.rams_baseword.shard2.md) | 3,140 | 100.00% |
## Language balance in the casualty line (2026-09-03)

Every casualty corpus in this repo was 100% English and 100% LLM-written text, so the
extractor learned the register of synthetic disaster copy rather than real wire copy.
Measured on the EKF front end's own mix: **71.4% of English trigger+argument records are
synthetic**, and `casualty_events` alone supplies 62% of them.

`casualty_ml` balances three languages by DOWNSAMPLING to the smallest, so no arm wins on
volume:

| language | source | text | field fills |
|---|---|---|---|
| Turkish | `turkish_gate/cas_ann_tr` (31,263 available) | **real news** | location 36,461 · dead 26,919 · injured 20,234 |
| Chinese | `chinese_gate/cas_ann_zh*` | **real news** | location 26,163 · dead 21,830 · injured 8,242 |
| English | `cas_ann_en` (DocEE) | **real news** | location 13,777 · dead 10,101 · injured 3,414 · missing 534 |
| English | `cas_ann_ccnews` (CC-News) | **real news** | location 14,933 · dead 12,175 · injured 3,951 · missing 328 |

Built by `tools/train/build_casualty_multilingual.py`. Verified 0 duplicates within each
split, 0 overlap across splits, 0 overlap across languages, 100% carrying
`record_metadata` (its absence fails silently on the boundary path), and **33.3% per
language in train, val AND test** -- an unbalanced test set lets a monolingual model score
well.

**A correction worth keeping.** An earlier version of `casualty-full-multilingual.yaml`
stated "Chinese -- there is none. 4 of 818,776 casualty_report structures across every
corpus on disk are Chinese." That was wrong: 20,901 real Chinese casualty records were in
`data/chinese_gate/`, a subdirectory the scan treated as scratch rather than as a corpus.
The English arm was synthetic for the same reason in reverse -- nobody had asked for real
English casualty annotation until `cas_ann_en` and `cas_ann_ccnews`, both bought 2026-09-03.

## How well does the base encoder already know each corpus? (2026-09-21)

Masked pseudo-perplexity of `jhu-clsp/mmBERT-base` on raw corpus text, 30 documents each,
15% of tokens masked. This is a property of the DATA against a given base, and it says where
fine-tuning has the most to teach. Regenerate with
`tools/train/measure_corpus_familiarity.py`.

| corpus | lang | domain | NLL | pseudo-perplexity |
|---|---|---|---|---|
| chfinann | zh | finance | 1.258 | **3.5** |
| biored | en | biomedical | 1.343 | 3.8 |
| docee | en | news | 1.492 | 4.4 |
| cmnee_typed | zh | news | 1.548 | 4.7 |
| casie_typed | en | cyber | 1.765 | 5.8 |
| cc_news_haiku45 | en | news | 1.773 | 5.9 |
| duee_typed | zh | news | 1.872 | 6.5 |
| scierc | en | science | 1.908 | 6.7 |
| anatem | en | biomedical | 2.386 | 10.9 |
| bionlp13cg | en | biomedical | 2.452 | 11.6 |
| bc5cdr | en | biomedical | 2.521 | 12.4 |
| bc2gm | en | biomedical | 2.936 | **18.8** |

**LANGUAGE ALONE PREDICTS NOTHING.** The most familiar cell here is CHINESE finance (3.5) and
the least is ENGLISH biomedical (18.8), a 5.4x range. Two Chinese news corpora differ by 1.4x
(cmnee 4.7, duee 6.5). Only the (language, domain) CELL expresses "knows Chinese medical but
not English medical", which is why a per-language prior table would be the wrong object.

**The biomedical cluster is the outlier**, 10.9-18.8 against 3.5-6.7 for everything else --
except `biored` at 3.8, which is far more general in its prose than the other five. If you are
choosing where to spend annotation or fine-tuning budget, this column is the ranking.

**It correlates with something downstream, but not perfectly.** Base-encoder perplexity
rank-predicts the RERANK listwise logit sd at Spearman **rho = -0.797** across all twelve
corpora (t=-4.18, p ~ 0.002): the less familiar the cell, the flatter the model's ranking.
An earlier reading on only four corpora gave -1.000; that was partly luck. Note the FLOOR --
across the biomedical cluster perplexity spans 5x (3.8 to 18.8) while rerank sd stays flat at
2.87-4.54 -- so this column ranks where fine-tuning has most to teach, but does not linearly
predict how the model will behave. The proposal path shows rho = -0.133, i.e. nothing. See
`tools/events_working_papers/OPTION_2_TYPED_ROLE_CONSTRAINTS.md`.

**Mask, or the number is meaningless.** Scoring a masked LM with `labels=input_ids` and no
masking lets it see the token it is predicting: that reads NLL 0.001 on English clinical text
and 0.213 on pure gibberish. With real masking the same two read 1.84 and 7.47.

## Target structure of event and relation corpora (2026-10-19)

What each corpus actually asks the model to learn, after the collator turns text-level gold into span targets.
Gold arguments and relation endpoints are STRINGS, so the collator marks every occurrence: an event argument
becomes a separate REQUIRED value of its (list) role at each occurrence, and a relation edge becomes every
head-occurrence x tail-occurrence pair. That inflation, plus how often same-type events or relations share a
document (pairing load), decided whether eb21's relation head could fit even its own training data (TODO #40:
it could not; `relation_gold_pairs: nearest` + labels v4 + the biaffine scorer let it fit,
`overfit_relations.py`). The event-side placements were first measured in `measure_occurrence_ambiguity.py`
(`events_working_papers/EVENT_ARGUMENT_DIAGNOSIS.md` s4l); the real fix there is offset-anchored gold (TODO #26:
WikiEvents and RAMS ship offsets; the LLM-annotated cc_news corpora do not).

[records] compiled 3 field spec(s): 1 scalar, 2 list; 0 of 1 schema(s) declared field dtypes
[records] compiled 3 field spec(s): 1 scalar, 2 list; 0 of 1 schema(s) declared field dtypes
Measured by `tools/data/measure_target_structure.py --config tools/train/config/base/eb22b.yaml --docs 200` (first 200 train records per corpus that carry the task; inflation through eb21's collator, training schema sampling OFF so counts are exact).

**Event corpora**

| corpus | docs | argument inflation | events sharing a doc with a same-type event | of their arguments, shared with a sibling | null-like labels |
|---|--:|--:|--:|--:|---|
| duee_ner | 200 | x1.06 | 7% | 83% | none |
| cmnee_ner | 200 | x1.79 | 51% | 45% | none |
| maven | 200 | x0.00 | 59% | 0% | none |
| casie | 200 | x2.14 | 95% | 14% | none |
| rams_merged | 200 | x1.54 | 1% | 38% | none |
| wikievents | 191 | x4.11 | 83% | 29% | none |
| cc_news_haiku45 | 200 | x2.55 | 28% | 39% | none |
| cc_news_events_haiku45 | 200 | x2.27 | 32% | 27% | none |
| synthetic_events_capped | 200 | x2.07 | 18% | 21% | none |
| cc_news_events_sonnet55_v2 | 200 | x2.90 | 59% | 21% | none |

**Relation corpora**

| corpus | docs | pair inflation, all | pair inflation, nearest | pairing ambiguity | null-like labels |
|---|--:|--:|--:|--:|---|
| sentence_rex | 200 | x1.12 | x1.00 | 1.00 | none |
| bio_ner_relations | 200 | x0.88 | x0.51 | 1.35 | none |
| biored | 200 | x7.46 | x0.94 | 2.41 | none |
| professorbob_re | 200 | x18.18 | x0.98 | 1.00 | no relation |
| scierc | 200 | x2.20 | x0.99 | 3.31 | none |
| cc_news_haiku45 | 200 | x5.34 | x0.99 | 2.11 | none |
| synthetic_events_capped | 200 | x3.18 | x0.99 | 1.25 | none |
| cc_news_events_sonnet55_v2 | 200 | x9.98 | x1.00 | 1.70 | none |

Offset-anchored gold removes the event inflation: `wikievents_off` (the same train documents, triggers and arguments as `{text, start, end}`, TODO #26) measures x1.00 against x3.48 for `wikievents` on the same 40 documents. Reading the table: `maven` carries triggers only (inflation x0.00 = no arguments). A `nearest` inflation below
1.0 means some text-level edges have no alignable occurrence pair at all (bio_ner_relations: half). `pairing
ambiguity` 1.0 is one head and one tail per relation type per document; above 1.0 the scorer must choose which
head goes with which tail (scierc 3.31) -- what the biaffine content term helps. Null-like labels: only
professorbob_re's `no relation` (37% of its gold), dropped in `labels/unified-full-v4.yaml`.

## Summary

| Dataset | Task(s) | Train | Val† | Test | License‡ | Source | Census |
|---|---|--:|--:|--:|---|---|---|
| **NER** | | | | | | | |
| NuNER | NER | 790,202 | 98,373 | 98,464 | MIT | [HF](https://huggingface.co/datasets/numind/NuNER) | [census](docs/nuner_full.md) |
| Pile-NER-definition | NER (typed + definitions) | 38,048 | 4,740 | 4,715 | see card | [HF](https://huggingface.co/datasets/Universal-NER/Pile-NER-definition) | [census](docs/pile_ner_def.md) |
| GLiNER multi-task synthetic | NER (multi-task) | 10,319 | 1,276 | 1,288 | Apache-2.0 | [HF](https://huggingface.co/datasets/knowledgator/GLINER-multi-task-synthetic-data) | [census](docs/knowledgator_gliner.md) |
| GLiNER multilingual synthetic | NER (multilingual) | 77,259 | 9,598 | 9,749 | see card | [HF](https://huggingface.co/datasets/knowledgator/gliner-multilingual-synthetic) | [census](docs/gliner_multilingual.md) |
| biomed_NER | NER (biomedical) | 3,875 | 485 | 470 | Apache-2.0 | [HF](https://huggingface.co/datasets/knowledgator/biomed_NER) | [census](docs/biomed_ner.md) |
| PubMedAbstractsNER | NER (biomedical + descriptions) | 28,051 | 3,486 | 3,450 | Apache-2.0 | [HF](https://huggingface.co/datasets/knowledgator/PubMedAbstractsNER) | [census](docs/pubmed_abstracts_ner.md) |
| KazNERD | NER (Kazakh, 25 types) | 47,536 | 5,884 | 5,961 | cc-by-4.0 | [HF](https://huggingface.co/datasets/yeshpanovrustem/kaznerd) | [census](docs/kaznerd.md) |
| BC4CHEMD | NER (chemical) | 11,604 | 1,436 | 1,459 | see card | [HF](https://huggingface.co/datasets/chintagunta85/bc4chemd) | [census](docs/bc4chemd.md) |
| BC5CDR | NER (chemical + disease) | 3,126 | 394 | 395 | other | [HF](https://huggingface.co/datasets/tner/bc5cdr) | [census](docs/bc5cdr.md) |
| stockmark-jpn | NER (Japanese, 8 types) | 3,900 | 486 | 473 | cc-by-sa-3.0 | [HF](https://huggingface.co/datasets/stockmark/ner-wikipedia-dataset) | [census](docs/stockmark_jpn.md) |
| FiNER-ORD | NER (financial, PER/LOC/ORG) | 1,427 | 184 | 171 | **cc-by-nc-4.0** | [HF](https://huggingface.co/datasets/gtfintechlab/finer-ord) | [census](docs/finer_ord.md) |
| KLUE-NER | NER (Korean, 6 types) | 16,782 | 2,116 | 2,104 | cc-by-sa-4.0 | [GitHub](https://github.com/KLUE-benchmark/KLUE) | [census](docs/klue_ner.md) |
| Thai NER v2.2 | NER (Thai, 16 types) | 3,627 | 1,223 | 1,251 | cc-by-3.0 | [HF](https://huggingface.co/datasets/pythainlp/thainer-corpus-v2.2) | [census](docs/thainer_v2_2.md) |
| MasakhaNER 2.0 | NER (20 African langs, 4 types) | 67,865 | 9,951 | 20,511 | afl-3.0 | [HF](https://huggingface.co/datasets/masakhane/masakhaner2) | [census](docs/masakhaner.md) |
| WikiANN (PAN-X) | NER (176 langs) | _streamed_§ | _streamed_§ | _streamed_§ | see card | [HF](https://huggingface.co/datasets/unimelb-nlp/wikiann) | |
| **NER (biomedical — MTL-Bioinformatics-2016)** | | | | | | | |
| AnatEM | NER (anatomy) | 3,514 | 1,122 | 2,308 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/anatem.md) |
| BC2GM | NER (genes) | 6,404 | 1,283 | 2,568 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bc2gm.md) |
| BioNLP09 | NER (proteins) | 4,711 | 1,014 | 1,700 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bionlp09.md) |
| BioNLP11EPI | NER (proteins) | 3,797 | 1,241 | 2,836 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bionlp11epi.md) |
| BioNLP11ID | NER (4 types) | 1,850 | 586 | 1,389 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bionlp11id.md) |
| BioNLP13CG | NER (16 types) | 2,936 | 964 | 1,829 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bionlp13cg.md) |
| BioNLP13GE | NER (proteins) | 1,504 | 1,663 | 1,941 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bionlp13ge.md) |
| BioNLP13PC | NER (4 types) | 2,365 | 812 | 1,575 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/bionlp13pc.md) |
| CRAFT | NER (6 ontologies) | 8,291 | 2,742 | 5,652 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/craft.md) |
| Ex-PTM | NER (proteins) | 857 | 279 | 1,160 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/ex_ptm.md) |
| JNLPBA | NER (5 types) | 15,058 | 1,514 | 3,189 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/jnlpba.md) |
| NCBI-disease | NER (disease) | 2,923 | 489 | 539 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/ncbi_disease.md) |
| linnaeus | NER (species) | 1,546 | 520 | 1,029 | cc-by-4.0 | [GitHub](https://github.com/cambridgeltl/MTL-Bioinformatics-2016) | [census](docs/linnaeus.md) |
| **Relation extraction** | | | | | | | |
| sentence_rex | Relation extraction | 34,314 | 4,268 | 4,283 | Apache-2.0 | [HF](https://huggingface.co/datasets/knowledgator/sentence_rex) | [census](docs/sentence_rex.md) |
| bio-NER-relations | NER + relations | 2,085 | 256 | 258 | see card | [HF](https://huggingface.co/datasets/knowledgator/bio-NER-relations) | [census](docs/bio_ner_relations.md) |
| DocRED | NER + relations (doc-level) | 83,940 | 10,421 | 10,554 | MIT | [HF](https://huggingface.co/datasets/thunlp/docred) | [census](docs/docred.md) |
| Re-DocRED | NER + relations (doc-level) | 3,053 | 500 | 500 | see card | [HF](https://huggingface.co/datasets/tonytan48/Re-DocRED) | [census](docs/redocred.md) |
| KLUE-RE | NER + relations (Korean) | 26,028 | 3,237 | 3,205 | cc-by-sa-4.0 | [GitHub](https://github.com/KLUE-benchmark/KLUE) | [census](docs/klue_re.md) |
| BioRED | NER + relations (biomedical) | 308 | 47 | 45 | NLM / NCBI | [NCBI](https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/) | [census](docs/biored.md) |
| SciERC | NER + relations (scientific) | 265 | 46 | 38 | research use (AI2) | [AI2](http://nlp.cs.washington.edu/sciIE/) | [census](docs/scierc.md) |
| ProfessorBob relation_extraction | Relation extraction (passage-level) | 13,926 | 1,737 | 1,728 | see card | [HF](https://huggingface.co/datasets/ProfessorBob/relation_extraction) | [census](docs/professorbob_re.md) |
| **Classification** | | | | | | | |
| GLiClass v3 logic | Classification (multiple-choice) | 4,566 | 550 | 548 | Apache-2.0 | [HF](https://huggingface.co/datasets/knowledgator/gliclass-v3-logic-dataset) | [census](docs/gliclass_logic.md) |
| GLiClass v2.0-RAC | Classification (multi-label) | 439,354 | 54,718 | 55,293 | Apache-2.0 | [HF](https://huggingface.co/datasets/knowledgator/gliclass-v2.0-RAC) | [census](docs/gliclass_rac.md) |
| Scientific-text-classification | Classification (single-label) | 40,047 | 4,997 | 4,956 | see card | [HF](https://huggingface.co/datasets/knowledgator/Scientific-text-classification) | [census](docs/scientific_text.md) |
| events_classification_biotech | Classification (multi-label) | 2,217 | 279 | 263 | ODC-BY | [HF](https://huggingface.co/datasets/knowledgator/events_classification_biotech) | [census](docs/events_biotech.md) |
| MasakhaNEWS | Classification (16 African langs, 7 topics) | 21,499 | 3,094 | 6,236 | afl-3.0 | [HF](https://huggingface.co/datasets/masakhane/masakhanews) | [census](docs/masakhanews.md) |
| gate2 (casualty relevance gate) | Classification (2-label relevance) | 11,781 | 1,419 | 1,446 | none declared (derived; not redistributable) | local — [Hub](https://huggingface.co/datasets/whr778/gate2-casualty-relevance) | [census](docs/gate2.md) |
| **Structured extraction** | | | | | | | |
| text2json-training-data | **Structured extraction (json_structures)** | 7,976 | 891 | 872 | see card | [HF](https://huggingface.co/datasets/knowledgator/text2json-training-data) | [census](docs/text2json.md) |
| json_data_extraction | Schema-driven structured extraction | 378 | 55 | 50 | Apache-2.0 | [HF](https://huggingface.co/datasets/paraloq/json_data_extraction) | [census](docs/paraloq_json.md) |
| cas_ann_en | Structured extraction (`casualty_report`, unsplit) | 9,648 | — | — | DocEE text, model gold | [Hub](https://huggingface.co/datasets/whr778/cas_ann_en) | [census](docs/cas_ann_en.md) |
| cas_ann_ccnews | Structured extraction (`casualty_report`, unsplit) | 12,491 | — | — | CC-News text, model gold | local | [census](docs/cas_ann_ccnews.md) |
| **Event extraction** (manual download) | | | | | | | |
| WikiEvents | NER + event extraction | 200 | 20 | 20 | see source | [gen-arg](https://github.com/raspberryice/gen-arg) | [census](docs/wikievents.md) |
| RAMS | Event extraction (trigger + args) | 7,329 | 924 | 871 | see source | [JHU](https://nlp.jhu.edu/rams/) | [census](docs/rams.md) |
| MAVEN | Event detection (trigger) | 2,913 | — | — | see source | [GitHub](https://github.com/THU-KEG/MAVEN-dataset) | [census](docs/maven.md) |
| CASIE | Event extraction (cybersecurity) | 798 | 95 | 107 | see source | [GitHub](https://github.com/Ebiquity/CASIE) | [census](docs/casie.md) |
| CMNEE | Event extraction (Chinese military) | 9,281 | 1,606 | 2,724 | see source | [GitHub](https://github.com/2086482524/CMNEE) | [census](docs/cmnee.md) |
| DocEE | Event extraction (doc-level) | 21,842 | 2,721 | 2,744 | see source | [GitHub](https://github.com/tongmeihan1995/docee) | [census](docs/docee.md) |
| ChFinAnn | Event extraction (Chinese financial) | 25,632 | 3,204 | 3,204 | see source | [Doc2EDAG](https://github.com/dolphin-zs/Doc2EDAG) | [census](docs/chfinann.md) |
| DocFEE | Event extraction (Chinese financial) | 16,384 | 1,823 | 800 | cc-by-4.0 | [GitHub](https://github.com/tongzhou21/DocFEE) | [census](docs/docfee.md) |
| DuEE 1.0 | Event extraction (Chinese) | 11,603 | 1,453 | — | see source | [LUGE](https://www.luge.ai/) | [census](docs/duee.md) |
| Mendeley-ED | Event detection (English, trigger-only) | 1,431 | 159 | 156 | cc-by-4.0 | [Mendeley](https://doi.org/10.17632/7d54rvzxkr.1) | [census](docs/mendeley_ed.md) |
| ACE 2005 | NER + relations + events | — | — | — | LDC (LDC2006T06) | [LDC](https://catalog.ldc.upenn.edu/LDC2006T06) | |
| **Real text, model annotations** | | | | | | | |
| cc_news_haiku45 | Multi-task IE (NER, rel, evt, cls, struct) | 15,839 | 2,075 | 2,043 | unknown ‡ | [HF](https://huggingface.co/datasets/vblagoje/cc_news) | [census](docs/cc_news_haiku45.md) |
| cc_news_events_haiku45 | Events + entities, full event menu (English) | 6,562 | 803 | 895 | unknown ‡ | [HF](https://huggingface.co/datasets/vblagoje/cc_news) | [census](docs/cc_news_events_haiku45.md) |
| cc_news_events_sonnet55_v2 | Events + entities + classification, news55 menu, eval voted 2-of-3 | 4,597 | 500 | 500 | unknown ‡ | [HF](https://huggingface.co/datasets/vblagoje/cc_news) | [census](docs/cc_news_events_sonnet55_v2.md) |
| turkish_event | Classification + entities (Turkish news) | 24,028 | 3,016 | 3,090 | not redistributable | [HF](https://huggingface.co/datasets/umutertugrul/turkish-news-1.8M-tokenized) | [census](docs/turkish_event.md) |
| **Derived from corpora above** (added 2026-10; not in the total) | | | | | | | |
| cmnee_ner | Entities typed over CMNEE (Chinese) | 9,281 | 1,601 | 2,724 | derived from CMNEE | local | [census](docs/cmnee_ner.md) |
| duee_ner | Entities typed over DuEE (Chinese) | 11,323 | 1,414 | — | derived from DuEE | local | [census](docs/duee_ner.md) |
| docee_zh | DocEE-zh, classification + entities, DocEE-en label space | 27,122 | 3,390 | 3,398 | DocEE | local | [census](docs/docee_zh.md) |
| rams_merged | RAMS, one record per passage | 6,322 | — | — | derived from RAMS | local | [census](docs/rams_merged.md) |
| synthetic_events_capped | LLM multi-task slice, capped by argument gold | 4,727 | — | — | generated here | local | [census](docs/synthetic_events_capped.md) |
| **EKF disaster tracking** (synthetic) | | | | | | | |
| casualty_ft | Structured extraction (single-event) | 29,198 | 1,303 | 1,038 | generated here | [`disaster_streams/`](../../datasets/disaster_streams) | [census](docs/casualty_ft.md) |
| casualty_multi | Structured extraction (multi-event) | 29,030 | 1,297 | 1,023 | generated here | [`disaster_streams/`](../../datasets/disaster_streams) | [census](docs/casualty_multi.md) |
| **Total (generated)** | | **1,933,577** | **249,880** | **276,572** | | | |
| Rows added 2026-10-14 (the eight above, not in the total) | | 93,962 | 10,724 | 10,607 | | | |
| **Russian (added 2026-12-08; not in the total above)** | | | | | | | |
| NEREL v1.1 | NER + relations (nested) | 746 | 94 | 93 | CC BY 2.5 (Wikinews text); paper CC BY 4.0 | [GitHub](https://github.com/nerel-ds/NEREL) | [census](docs/nerel.md) |
| RuNNE | NER (nested, 29 types) | 461 | — | 93 | CC BY 2.5 (Wikinews text) | [GitHub](https://github.com/dialogue-evaluation/RuNNE) | [census](docs/runne.md) |
| FactRuEval-2016 | NER + relations + occupation events | 122 | — | 132 | MIT (software); news text see source | [GitHub](https://github.com/dialogue-evaluation/factRuEval-2016) | [census](docs/factrueval.md) |
| Collection3 | NER (PER/ORG/LOC) | 7,308 | 1,637 | 1,562 | other | [HF](https://huggingface.co/datasets/RCC-MSU/collection3) | [census](docs/collection3.md) |
| Rows added 2026-12-08 (the four above, not in the total) | | 8,637 | 1,731 | 1,880 | | | |
| **Vietnamese (added 2026-12-08; not in the total above)** | | | | | | | |
| PhoNER COVID-19 | NER (vi, 10 types) | 4,582 | 1,900 | 2,885 | research use (VinAI); not redistributable | [GitHub](https://github.com/VinAIResearch/PhoNER_COVID19) | [census](docs/phoner_covid19.md) |
| ViEcomNER | NER (vi, 24 types) | 2,396 | 298 | 299 | cc-by-nc-sa-4.0 | [HF](https://huggingface.co/datasets/tnhyen/vietnamese-ecommerce-ner) | [census](docs/vietnamese_ecommerce_ner.md) |
| BKEE | NER + events (vi) | 3,395 | 1,307 | 1,213 | cc-by-nc-4.0 | [GitHub](https://github.com/nhungnt7/BKEE) | [census](docs/bkee.md) |
| Rows added 2026-12-08 (the three above, not in the total) | | 10,373 | 3,505 | 4,397 | | | |
| **Pile-NER standard labels (added 2026-12-08; not in the total above)** | | | | | | | |
| Pile-NER-definition (v4 entity labels) | NER | 37,991 | 4,739 | 4,715 | see card | [HF](https://huggingface.co/datasets/Universal-NER/Pile-NER-definition) | [census](docs/pile_ner_standard_labels.md) |
| Rows added 2026-12-08 (the one above, not in the total) | | 37,991 | 4,739 | 4,715 | | | |
| **Russian CC-News, Grok 4.7 (added 2026-12-08; not in the total above)** | | | | | | | |
| cc_news_ru_grok47 | Multi-task IE + coref (ru) | 799 | 100 | 101 | see source | [HF](https://huggingface.co/datasets/hotchpotch/multilingual_cc_news) | [census](docs/cc_news_ru_grok47.md) |
| Rows added 2026-12-08 (the one above, not in the total) | | 799 | 100 | 101 | | | |
| **Ukrainian (added 2026-12-09; not in the total above)** | | | | | | | |
| NER-UK 2.0 | NER (uk, 13 types, nested) | 389 | — | 169 | cc-by-nc-sa-4.0 | [GitHub](https://github.com/lang-uk/ner-uk) | [census](docs/ner_uk.md) |
| Rows added 2026-12-09 (the one above, not in the total) | | 389 | — | 169 | | | |
| **Arabic financial (added 2026-12-11; not in the total above)** | | | | | | | |
| AMWAL | NER (ar, 21 types) | 19,896 | — | 6,202 | see source | [GitHub](https://github.com/Muhsabrys/AMWAL) | [census](docs/amwal.md) |
| ArBanking77 | Classification (ar, 77 banking intents) | 21,559 | 2,464 | 7,381 | cc-by-sa-4.0 | [GitHub](https://github.com/SinaLab/ArBanking77) | [census](docs/arbanking77.md) |
| AraFinNLP 2024 | Classification (ar, 77 intents, five varieties) | 21,557 | 2,464 | 15,030 | cc-by-sa-4.0 | [GitHub](https://github.com/SinaLab/ArBanking77) | [census](docs/arafinnlp2024.md) |
| Rows added 2026-12-11 (the three above, not in the total) | | 63,012 | 4,928 | 28,613 | | | |
| **Arabic Wojood NER (added 2026-12-21; not in the total above)** | | | | | | | |
| Wojood | NER (ar, nested, 21 types) | 17,868 | 2,595 | 5,219 | peaceful-use (CC-BY-4.0, non-military) | [SinaLab](https://sina.birzeit.edu/wojood/) | [census](docs/wojood.md) |
| WojoodFine | NER (ar, nested, subtypes) | 16,031 | 2,325 | 4,654 | peaceful-use (CC-BY-4.0, non-military) | [SinaLab](https://sina.birzeit.edu/wojood/) | [census](docs/wojood_fine.md) |
| WojoodGaza | NER (ar, nested, Gaza) | — | 241 | 552 | peaceful-use (CC-BY-4.0, non-military) | [SinaLab](https://sina.birzeit.edu/wojood/) | [census](docs/wojood_gaza.md) |
| Rows added 2026-12-21 (the three above, not in the total) | | 33,899 | 5,161 | 10,425 | | | |
| **MEE (added 2026-12-23; not in the total above)** | | | | | | | |
| MEE English | NER + events (en) | 10,394 | 1,300 | 1,300 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_english.md) |
| MEE Spanish | NER + events (es) | 2,614 | 327 | 327 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_spanish.md) |
| MEE Portuguese | NER + events (pt) | 1,196 | 150 | 148 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_portuguese.md) |
| MEE Polish | NER + events (pl) | 3,574 | 446 | 447 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_polish.md) |
| MEE Turkish | NER + events (tr) | 3,580 | 448 | 448 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_turkish.md) |
| MEE Hindi | NER + events (hi) | 1,195 | 149 | 150 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_hindi.md) |
| MEE Japanese | NER + events (ja) | 1,177 | 147 | 147 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_japanese.md) |
| MEE Korean | NER + events (ko) | 1,186 | 148 | 150 | see source | [Archive](https://web.archive.org/web/20231117062854/http://nlp.uoregon.edu/download/MEE/MEE.zip) | [census](docs/mee_korean.md) |
| Rows added 2026-12-23 (the eight above, not in the total) | | 24,917 | 3,115 | 3,117 | | | |

† Val column includes the `dev` split for WikiEvents and RAMS. MAVEN ships only a
labelled train split (dev/test labels are held out for the leaderboard).
ACE 2005 is LDC-licensed and not generated here.

DocEE counts are **post-repair** (2026-08-17). Its published
`normal_setting/{train,dev,test}.json` splits overlap each other (56 train/val, 12
train/test, 26 val/test, plus 84 within-split duplicates); `dedupe_splits.py` resolves
them test > val > train, taking 21,966/2,748/2,771 -> 21,842/2,721/2,744. **The blind
test lost 27 duplicate rows, so DocEE numbers measured before this date sit on a
different denominator.**

‡ "see card" = the HuggingFace dataset card declares no explicit license — verify
before redistribution. "see source" = manual-download corpora governed by their
original release terms.

§ WikiANN is **streamed at train time**, not written to `data/`, so it has no
generated split counts and is excluded from the generated total. See
[README.md](README.md) → *unimelb-nlp/wikiann* and the `data.hf_streaming` config
block.

---

## NER

### NuNER — `numind/NuNER`
Large-scale synthetic NER (~987k records) with LLM-generated entity types and
descriptions. Converter drops spans that don't appear verbatim in the text.
*Stats (120k-record sample): ~59,993 distinct entity types, avg 3.1 types/record, 100% of records carry entities.*

### Pile-NER-definition — `Universal-NER/Pile-NER-definition`
NER where each "type" is a long natural-language definition. The converter mints
synthetic per-record keys (`e_0`, `e_1`, …) and stores the definition in
`entity_descriptions`, so the model conditions on compact keys with rich text.
*Stats: up to 40 synthetic keys/record (avg 10.2), 100% carry entities; the type "vocabulary" is per-record, not a fixed schema.*

### GLiNER multi-task synthetic — `knowledgator/GLINER-multi-task-synthetic-data`
Dense multi-type synthetic NER (~10 types/record on average), open vocabulary.
*Stats: ~40,336 distinct entity types, avg 5.8 types/record, 100% carry entities.*

### GLiNER multilingual synthetic — `knowledgator/gliner-multilingual-synthetic`
Multilingual NER (German, French, Polish, …) — essential when training on
`mmBERT` so the multilingual encoder doesn't drift toward English-only.
*Stats: ~18,767 distinct entity types, avg 2.5 types/record, 100% carry entities.*

### cc_news_haiku45 — real text, model annotations — `vblagoje/cc_news`
The counterpart to the synthetic corpora above: the **text is real**, only the labels
are generated. English CC-News articles (LID-filtered with `lumi_language_id`; the
corpus is ~98.75% `en`, remainder `und` junk) annotated by `claude-haiku-4-5` through
`synthetic/generate.py --annotate-from`. Built by `tools/data/fetch_cc_news.py`.

19,957 records, built as two 10k batches ($26.66 + $26.65 = **$53.32** total, ~15 and
~31 min). Deduplicated on the document key **at collection, before annotation was paid
for** — news syndication republishes the same wire story, and the first 10k pull dropped
512 copies. The second pull used `--exclude` against the first, so the two are disjoint
by construction (verified: A n B = 0). Verified 0 overlap against every other corpus.

The raw pulls and per-batch splits live in `data/cc_news_parts/`, deliberately **not** in
`data/` — they are provenance, and leaving them alongside the merged corpus invites a
glob like `data/cc_news*` to double-count every document.

*Caveats: the upstream card declares `license: unknown` and articles remain publisher
copyright, so this is a private research cache and not redistributable. Domain coverage
is skewed — 244 domains, but `taiwannews.com.tw` alone is 18%. Events (0.26/doc) and
structures (0.08/doc) are sparse on real news, where the synthetic corpora guarantee
them by construction; entity annotations are dense (~222k per 10k documents, ~5%
dropped by the verbatim check).*

**REPAIRED 2026-09-07/08, and published 2026-09-08.** Two passes ran over this corpus,
both label-level, so the record counts above are unchanged:

1. **Contradicted seeded negatives removed** (2,336 here, 564 in `synthetic_haiku45_5k`).
   `mint_entity_negatives` seeds 12 absent types per record with `[]`, asserting "the
   annotator saw this type and declined to use it". `repair_contradicted_negatives.py`
   audits that assertion where it is checkable — a record claiming type T is absent while
   containing a surface the corpus labels T elsewhere — and drops only those. The
   threshold is proportional (`--min-share 0.30`), not a raw count: the corpus calls "26"
   an ordinal twice in 164 uses, and auditing on counts alone flagged 3.8% of all
   negatives, overwhelmingly legitimate.
2. **`record_metadata` stamped**, so its 1,033 structures can decode at all (`STRUCT`
   in `audit_corpora.py`; see `TRAINING.md` §3d-2).

**This corpus does NOT carry `uncertain_types`** — it was annotated before the field
existed, and the doubt cannot be recovered from an output that records only what was
chosen. Nothing in `data/` carries it yet; the field fires on data annotated after
2026-09-07.

*Local and Hub now agree byte-for-byte on all six files, and all six differ from the
`.prerepair` backups sitting beside them — verified by size against both. The repair history
is appended to each dataset card on the Hub, so it travels with the data rather than living
only here.*

### lg_onecall / lg_twostage — the generation A/B — `whr778/gliner2-generation-ab`
500 documents per arm, `claude-haiku-4-5` in batch mode (~$9 for both), testing whether
**separating writing from annotating** produces text that distributes its labels more like
real news. Arm A writes and annotates in ONE call, so the model picks labels and then
writes text satisfying them. Arm B writes with the ontology never shown to the writer
(`--write-only`), then annotates that text cold (`--annotate-from`).

**Two-stage wins 8 of 12 classification tasks**, mean TVD 0.2661 against 0.3032, scored by
`tools/data/compare_label_distributions.py` against `cc_news_haiku45`. `sentiment` shows
the mechanism directly: one-call comes back *positive 53%* — a generator writing upbeat
text to fit labels it chose — against two-stage's *neutral 62%* and real news's *neutral
49%* (TVD 0.3296 → 0.1319). See `METRICS.md` for TVD.

*A FRESH DRAW, not a restoration: an earlier pair was lost with a disk, LLM output is not
reproducible from a seed, and both arms were regenerated together — which is what keeps the
A/B internally valid. Not comparable to the 160-document pilot that preceded it. Both arms
carry `record_metadata` on every structure (137 and 100), verified; neither is trained on
yet.*

### biomed_NER — `knowledgator/biomed_NER`
Domain-specific biomedical NER with a fixed 33-class schema (CHEMICALS, DISORDER,
GENE AND GENE PRODUCTS, …).
*Stats: 33 entity types, avg 6.9 types/record, 100% carry entities.*

### PubMedAbstractsNER — `knowledgator/PubMedAbstractsNER`
~35k PubMed abstracts with ~470 UMLS-style biomedical types; descriptions are
parsed out of the label string into `entity_descriptions`.
*Stats: ~5,698 distinct entity types (open UMLS-style), avg 10.3 types/record, 100% carry entities.*

### KazNERD — `yeshpanovrustem/kaznerd`
Kazakh NER (Wikipedia + news), 25 entity types. BIO token tags folded into
`{type: [surface]}` entities (sentences with no entities are dropped).
*Stats: 25 entity types, avg 1.6 types/record; ~84.7k mentions over 47.5k train sentences.*

### BC4CHEMD — `chintagunta85/bc4chemd`
BioCreative IV chemical NER (PubMed abstracts). Read from the parquet revision;
token/tag lengths are off by one in the source, so the converter aligns on the
common prefix.
*Stats: 1 type (CHEMICAL), avg 1.0/record; ~29k mentions over 11.6k train sentences.*

### BC5CDR — `tner/bc5cdr`
BioCreative V chemical-disease NER (the tner token-tagged version; NER only, no
relations). Bare int tags mapped via the dataset's `dataset/label.json`.
*Stats: 2 types (Chemical, Disease), avg 1.4/record; ~7.0k mentions over 3.1k train sentences.*

### stockmark-jpn — `stockmark/ner-wikipedia-dataset`
Japanese Wikipedia NER, 8 entity types (人名, 法人名, 地名, 製品名, …). Already
span-based; surfaces grouped by type, kept when verbatim in the text.
*Stats: 8 entity types, avg 1.8 types/record; ~10.3k mentions over 3.9k train sentences.*

### FiNER-ORD — `gtfintechlab/finer-ord`
Financial NER (PER/LOC/ORG) over financial news. **cc-by-nc-4.0 (non-commercial)** —
its inclusion in `mmbert-base` makes that mix non-commercial. Token-per-row source
regrouped into sentences by `(doc_idx, sent_idx)`.
*Stats: 3 types (PER, LOC, ORG), avg 1.4/record; ~2.9k mentions over 1.4k train sentences.*

### KLUE-NER — KLUE-benchmark (Korean)
Korean NER read from the canonical [KLUE GitHub](https://github.com/KLUE-benchmark/KLUE)
release (the HF loader is broken). Char-level BIO; text is the concatenated chars,
6 entity types (PS, LC, OG, DT, TI, QT).
*Stats: 6 entity types, avg 1.7 types/record; ~39.8k mentions over 16.8k train sentences.*

### Thai NER v2.2 — `pythainlp/thainer-corpus-v2.2`
Thai news NER, CC-BY-3.0 ([Zenodo](https://doi.org/10.5281/zenodo.10795907)). Already
newmm-tokenized: the space is its own word, and the text is `"".join(words)`. BIO
spans are `{text, start, end}` into the NFKC-cleaned input. Official
train/validation/test are kept. Parquet rows are 4,379 / 1,475 / 1,472 (the card
prose says 3,938 / 1,313 / 1,313). Empty-entity rows and texts shared with a
held-out split are dropped, so the written splits are 3,627 / 1,223 / 1,251 and
no input is shared. `tools/train/config/ner/thainer-v2.2-eb23a.yaml` sets
`model.word_splitter: segmented:th`. On the converted train the whitespace
span-edge hit rate is 0.4953 (5,514 / 11,132); `segmented:th` is 0.9757
(10,861 / 11,132) and drops 0. `labels/unified-full-v4.yaml` yields Person,
Organization, Location, Date, Time, Money, Facility, URL, Percent, Phone, Email,
LEN, AGO, Law, ZIP, Temperature. LEN, AGO, and ZIP stay those spellings. The
registry fetch target is the private mirror [`whr778/thainer_v2_2`](https://huggingface.co/datasets/whr778/thainer_v2_2).
*Stats: 16 entity types; 11,132 mentions over 3,627 train records.*

### Russian — NEREL, RuNNE, FactRuEval-2016, Collection3

Added 2026-12-08. These four rows are **not** in the frozen generated total above.
Record counts are lines in the written JSONL. Mention counts below are mention
counts, not F1. Within each corpus, cross-split overlap of the normalized text
is 0. Russian is space-separated, so no segmenter was added.

**NEREL v1.1** ([GitHub](https://github.com/nerel-ds/NEREL); Loukachevitch et al.,
[LRE 2023](https://doi.org/10.1007/s10579-023-09674-z)). Wikinews text is CC BY 2.5
and the paper is CC BY 4.0. The repo has no LICENSE file. Official train/dev/test
are 746 / 94 / 93 documents, all kept. Entity mentions written: 44,737 / 5,583 /
5,810 (56,130). Relations: 31,166 / 4,001 / 4,067 (39,234). 151 discontinuous
Brat spans were dropped, and 262 relations whose head or tail was one of those
spans were dropped with them. 0 contiguous slices failed. 38,325 Wikidata link
lines were skipped. 3 exact duplicate spans were collapsed. `EVENT` stays an
entity type. Private mirror [`whr778/nerel`](https://huggingface.co/datasets/whr778/nerel).

**RuNNE** ([GitHub](https://github.com/dialogue-evaluation/RuNNE)). Same Wikinews
text, CC BY 2.5. Train is 461 documents. Dev is unlabeled and was not converted,
so there is no val file. The labeled test is `test_with_answers.jsonl` joined to
`test.jsonl` by id: 93 / 93 joined, 0 missing. Entity mentions: 27,727 train and
5,838 test. Ends are inclusive. 21 exact duplicate spans were collapsed. Every
converted RuNNE text is also a NEREL text: all 461 train documents match NEREL
train, and all 93 test documents match NEREL test. 461 of those 554 documents
have the same entity-mention set; the other 93 differ by 186 mentions present
only in RuNNE and 28 present only in NEREL (NEREL drops a discontinuous span;
RuNNE keeps the pieces as separate spans). NEREL also carries the relations.
Neither corpus was deleted. Private mirror [`whr778/runne`](https://huggingface.co/datasets/whr778/runne).

**FactRuEval-2016** ([GitHub](https://github.com/dialogue-evaluation/factRuEval-2016)).
The repository LICENSE is MIT and covers the software. The news text has no
license in that file. `devset` is train (122) and `testset` is test (132). There
is no official val, and none was invented. `testset/list.txt` is a filename
index and was skipped. Entity mentions: 2,597 train and 4,962 test (7,559),
after dropping 65 mentions with a letter or digit in a span gap and collapsing
6 exact duplicate spans. Relations: 68 train and 382 test (450), covering
Ownership, isPartOf, Deal, and Meeting. Events are Occupation only, and only
when a Position or Job span can be the trigger: 198 / 409 events (607), with
395 / 815 arguments. 48 occupations had no trigger and were not written as
events. Eight isPartOf facts are encoded as two Company lines; those are read
in order as part then whole. Private mirror [`whr778/factrueval`](https://huggingface.co/datasets/whr778/factrueval).

**Collection3** ([`RCC-MSU/collection3`](https://huggingface.co/datasets/RCC-MSU/collection3)).
The Hub card license is `other`. Source sentences are 9,301 / 2,153 / 1,922,
matching the card. One record is one sentence, not one document. Sentences with
no entity are dropped (2,671). After held-out dedupe the written splits are
7,308 / 1,637 / 1,562. Leakage drops: train duplicate 105, train held in val 41,
train held in test 31, val duplicate 7, val held in test 5, test duplicate 9.
Entity mentions: 17,882 / 4,091 / 3,981. Labels stay PER, ORG, and LOC.
Private mirror [`whr778/collection3`](https://huggingface.co/datasets/whr778/collection3).

**Not converted: Figshare 23254856.** Version 3 is the current version of that
record (versions 1–3 exist; the article endpoint returns version 3,
[10.6084/m9.figshare.23254856.v3](https://doi.org/10.6084/m9.figshare.23254856.v3)).
The Scientific Data article that cites it, Neuman and Cohen,
["A Dataset of 10,000 Situations…"](https://doi.org/10.1038/s41597-023-02406-6)
(CC BY 4.0), cites version 2. Version 3 is Yohai Cohen, "Set-Fit model for the
Q-Sort of FUNDER by GPT". `Situations_Dataset.csv` is 10,000 English
GPT-generated situation sentences (columns `index`, `FUNDER_idx`,
`FUNDER_sub_idx`, `FUNDER_text`) for the Riverside Situational Q-sort. There is
no Cyrillic and there are no character spans. The Figshare license field is
empty. It is not Situations-1000 and it was not converted.

### Vietnamese — PhoNER COVID-19, ViEcomNER, BKEE

Added 2026-12-08. These three rows are **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). Language is `vi`. Record counts are lines in
the written JSONL. Mention counts below are mention counts, not F1. Within
each corpus, cross-split overlap of the normalized text is 0, and every stored
span is a slice of that record's input.

**PhoNER COVID-19** ([GitHub](https://github.com/VinAIResearch/PhoNER_COVID19);
Truong, Dao, and Nguyen, NAACL 2021). NER, 10 types. Official train/dev/test
written as 4,582 / 1,900 / 2,885. Entity mentions: 15,719 / 7,464 / 11,733.
Research and education only; the VinAI terms forbid redistribution. Private
mirror [`whr778/phoner_covid19`](https://huggingface.co/datasets/whr778/phoner_covid19).

**ViEcomNER** (`vietnamese_ecommerce_ner`;
[`tnhyen/vietnamese-ecommerce-ner`](https://huggingface.co/datasets/tnhyen/vietnamese-ecommerce-ner)).
NER, 24 types, CC-BY-NC-SA-4.0. Official train/validation/test written as
2,396 / 298 / 299. Entity mentions: 15,006 / 1,888 / 1,935. The test split has
no `SKIN_TYPE` mention (31 train, 1 val). Private mirror
[`whr778/vietnamese_ecommerce_ner`](https://huggingface.co/datasets/whr778/vietnamese_ecommerce_ner).

**BKEE** ([GitHub](https://github.com/nhungnt7/BKEE); Nguyen et al.,
[LREC-COLING 2024](https://aclanthology.org/2024.lrec-main.217/)). NER plus
events, CC-BY-NC-4.0. Official train/dev/test written as 3,395 / 1,307 / 1,213.
Entity mentions: 7,046 / 2,716 / 2,630. Events: 4,410 / 1,660 / 1,508 (33 event
types, 28 roles, 12 entity types). Private mirror
[`whr778/bkee`](https://huggingface.co/datasets/whr778/bkee).

### Ukrainian — NER-UK 2.0

Added 2026-12-09. This row is **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). Language is `uk`. Record counts are lines in
the written JSONL. Mention counts below are mention counts, not F1. The
normalized text does not overlap across splits, and every stored span is a
slice of that record's input.

**NER-UK 2.0** ([GitHub](https://github.com/lang-uk/ner-uk); Chaplynskyi and
Romanyshyn, [UNLP 2024](https://aclanthology.org/2024.unlp-1.4/)). NER, 13
types, nested spans kept. CC-BY-NC-SA-4.0. The split file is a DEV section of
391 ids and a TEST section of 169. DEV is written as train and TEST as test.
There is no third split and no val file. Two DEV texts (`605bc326eeaf`,
`d027e35c242d`) have a zero-byte `.ann` and are absent, so train is 389.
Entity mentions: 15,054 / 6,929. The README's 21,993 lines include 10 repeated
`(type, start, end)` pairs, which are dropped, and 49 surfaces that were split
across a newline in the `.ann` file, which are joined back. Written mention
counts: PERS 6,230, ORG 5,213, LOC 2,997, DATE 2,046, JOB 1,982, MON 943, ART
635, PERIOD 596, MISC 514, QUANT 382, PCT 263, DOC 142, TIME 40. Private
mirror [`whr778/ner_uk`](https://huggingface.co/datasets/whr778/ner_uk).
Training config `tools/train/config/ukrainian/ukrainian-eb23a.yaml`.

### Arabic financial — AMWAL, ArBanking77, AraFinNLP 2024

Added 2026-12-11. These rows are **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). The registry language is `ar`. The
detector calls 26,094 AMWAL records, 31,146 ArBanking77 records, and 38,754
AraFinNLP records `ara` (99.98%, 99.18%, 99.24%). Everything else is under 5%
and stays in the census. Record counts are lines in
the written JSONL. Mention counts below are mention counts, not F1. El-Haj,
[arXiv:2610.25854](https://arxiv.org/abs/2610.25854), discusses these resources
and does not release them. BORSAH (Alshahrani et al., FNP 2018) and FinAraSum
(Zmandar, El-Haj, and Rayson, LDK 2023) are in that chapter and have no public
download, so they were not converted.

**AMWAL** ([GitHub](https://github.com/Muhsabrys/AMWAL); Abdo, Hatekar, and
Cavar, [FinNLP 2025](https://aclanthology.org/2025.finnlp-1.20/)). Arabic
financial-news NER. The repository has no LICENSE file. The articles are from
Almal, Al-Sharq, and Aljazeera, so the mirror stays private. The published
DocBins are 19,982 train docs and 6,224 test docs. The paper's 20,984 / 5,247
file split is not what those files contain. Empty docs (75 train, 21 test)
are dropped. 11 duplicate train texts and 1 duplicate test text are dropped.
Written records: 19,896 train, 6,202 test. No val. Entity mentions: 611,198 /
395,792. Every stored span is a slice of that record's input. The spaCy label
`GPE` is stored as `AMWAL_GPE` (19,799 mentions). Its spans include الأزمة
المالية and الحزب الوطني, not geopolitical entities, and `GPE` is already the
OntoNotes type. `Events` is stored as `AMWAL_Events` (176,796 mentions). Its
spans are words such as تمويل and استيراد, not the named events already called
`Events`. `Metrics` is kept (revenue, profit), the same kind of mention as the
existing `metrics` label. Private mirror
[`whr778/amwal`](https://huggingface.co/datasets/whr778/amwal).

**ArBanking77** ([GitHub](https://github.com/SinaLab/ArBanking77); Jarrar et
al., [ArabicNLP 2023](https://aclanthology.org/2023.arabicnlp-1.22/)).
CC-BY-SA-4.0. MSA and Palestinian banking queries. Arabic intent names are
stored as the 77 English names from `Banking77_intents.csv`. Official splits:
21,559 train, 2,464 val, 7,381 test (3,574 MSA and 3,807 Palestinian). No
cross-split overlap. Private mirror
[`whr778/arbanking77`](https://huggingface.co/datasets/whr778/arbanking77).

**AraFinNLP 2024** (Malaysha et al.,
[ArabicNLP 2024](https://aclanthology.org/2024.arabicnlp-1.34/)). The same
GitHub release, plus the Moroccan, Saudi, and Tunisian test files. CC-BY-SA-4.0.
Written records: 21,557 train, 2,464 val, 15,030 test. The val split is the
ArBanking77 val split. The test split contains every ArBanking77 test query.
Two train queries also appear in a dialect test file and are dropped from this
train only; they remain in `arbanking77` train. Five texts carry two intents
and are dropped. 493 duplicate test texts are dropped. Do not train
`arbanking77` and `arafinnlp2024` together: the trains differ by those two
queries, and the ArBanking77 test is inside the AraFinNLP test. Private mirror
[`whr778/arafinnlp2024`](https://huggingface.co/datasets/whr778/arafinnlp2024).

AIDA Scenario 1 practice (LDC2024T02, source LDC2023T11) includes Ukrainian
documents with mentions and argument slots. It is LDC-licensed and was not
downloaded. MCECR (Pouran Ben Veyseh et al., Findings of NAACL 2024) is
Ukrainian event triggers and coreference only, and no public download was
found. It was not converted.

### Arabic Wojood NER — Wojood, WojoodFine, WojoodGaza

Added 2026-12-21. These rows are **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). The registry language is `ar`. The detector
calls 25,392 Wojood records, 22,720 WojoodFine records, and 789 WojoodGaza
records `ara` (98.87%, 98.74%, 99.50%). Record counts are lines in the
written JSONL. Mention counts below are mention counts, not F1. Nested
mentions stay separate spans. A sentence with no entity is dropped. Official
splits leak; held-out copy wins. Every stored span is a slice of that
record's input.

**Wojood** ([SinaLab](https://sina.birzeit.edu/wojood/); Jarrar, Khalilia,
and Ghanem, [LREC 2022](https://aclanthology.org/2022.lrec-1.387/)). Nested
Arabic NER, 21 types. Source sentences: 23,125 / 3,304 / 6,606. Empty
sentences dropped: 6,971 across the three splits. Written records: 17,868 /
2,595 / 5,219. Entity mentions: 62,223 / 8,986 / 18,155. Train labels: GPE
14,933, ORG 13,658, DATE 11,285, PERS 4,979, NORP 3,924, OCC 3,777, ORDINAL
3,263, EVENT 1,910, CARDINAL 1,308, FAC 843, LOC 631, WEBSITE 412, TIME 311,
LAW 261, CURR 173, MONEY 169, LANGUAGE 140, PERCENT 92, PRODUCT 62, QUANTITY
46, UNIT 46. The license file says CC-BY-4.0 and also links CC-BY-ND-4.0,
plus non-malicious, peaceful, and non-military use. Private mirror
[`whr778/wojood`](https://huggingface.co/datasets/whr778/wojood). Do not
train Wojood with `wojood_hadath` without checking shared sentences: 347
Hadath test sentences sit in Wojood train, and 201 Wojood test sentences sit
in Hadath train.

**WojoodFine** (Liqreina, Jarrar, Khalilia, El-Shangiti, and Abdul-Mageed,
[ArabicNLP 2023](https://aclanthology.org/2023.arabicnlp-1.25/)). Nested tags
plus subtypes. The Fine annotation revised GPE, ORG, LOC, and FAC toward the
ACE guidelines, so a shared sentence is not required to carry the Wojood tags.
Source sentences: 19,484 / 2,828 / 5,748. Written records: 16,031 / 2,325 /
4,654. Entity mentions: 96,528 / 13,922 / 28,112. Train stores both
`CLUSTER` (204) and `Cluster` (18), and both `PATH` (51) and `Path` (1).
15,661 written sentences are also in Wojood. Fine train overlaps only
Wojood train (10,953), Fine val only Wojood val (1,565), Fine test only
Wojood test (3,143). Private mirror
[`whr778/wojood_fine`](https://huggingface.co/datasets/whr778/wojood_fine).

**WojoodGaza.** Nested files `split2K-val` and `split10K-test`. There is no
train split and none is invented. Written records: 241 val, 552 test.
Entity mentions: 1,265 / 6,125. One val mention is tagged `GOV`. No shared
sentence with Wojood or WojoodFine. Private mirror
[`whr778/wojood_gaza`](https://huggingface.co/datasets/whr778/wojood_gaza).

Konooz (Hamad, Khalilia, and Jarrar, Findings of ACL 2025) is on the same
download page. The form sends the link to an official email and does not
embed a Dropbox URL. It was not converted. WojoodRelations is the same.
The Iraqi dialect NER corpus in Alrufaye, Rashed, and Sulaiman
([doi:10.55810/2313-0083.1158](https://doi.org/10.55810/2313-0083.1158)) is
available only by request to Faiez.Alrufaye@mtu.edu.iq.

### MEE — multilingual event extraction

Added 2026-12-23. These rows are **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). Pouran Ben Veyseh, Ebrahimi, Dernoncourt,
and Nguyen, [EMNLP 2022](https://aclanthology.org/2022.emnlp-main.652/),
[arXiv:2211.05955](https://arxiv.org/abs/2211.05955). Wikipedia sentences in
English, Spanish, Portuguese, Polish, Turkish, Hindi, Japanese, and Korean,
with entity mentions, event triggers, and argument roles. The zip has no
LICENSE file. The official URL `http://nlp.uoregon.edu/download/MEE/MEE.zip`
timed out. The converter falls back to the
[Internet Archive copy](https://web.archive.org/web/20231117062854id_/http://nlp.uoregon.edu/download/MEE/MEE.zip)
of that zip. Private mirror [`whr778/mee`](https://huggingface.co/datasets/whr778/mee).
Cite the paper when the corpus is used.

The files contain 31,198 sentences. The paper's Table 2 says 31,226:
Japanese is 1,473 against 1,500, and Korean is 1,499 against 1,500.
Mention counts in the files match the paper: 415,975 entities, 50,011
triggers, 38,748 arguments. Official train/dev/test are kept. Dev is
written as val. 48 sentences with no entity and no trigger are dropped.
One Turkish train sentence is duplicated; the first copy stays. After span
repair, one Turkish train sentence whose only trigger could not be placed
on a token edge is dropped. No text crosses splits inside a language, and
no text is shared across languages. Written records: 24,916 train, 3,115
val, 3,117 test.

The input is the space-joined tokens, including Japanese and Korean, which
are already space-tokenized. A span is stored only when a slice of that
input can be trusted. 20 English entities have a reordered surface, such as
`half southern` against `southern half`, and are dropped. Two Japanese
entities sit equally far from two copies of the same surface and are
dropped. 12 entity mentions collapse onto a span already stored. 68
arguments repeat a role and a span already stored on that event and are
dropped. Spans are then repaired onto `segmented:*` token edges: edge
spaces are trimmed, a near-complete partial word is expanded onto its
covering tokens, a Japanese particle trigger is moved onto the next content
word, and a Japanese fragment whose compact form ends with a prefix of the
covering lexicon word is moved onto that word. A span that still misses a
token edge is dropped. Written mentions: 414,922 entities, 49,715 triggers,
38,306 arguments. Every stored span is a slice of that record's input and
lands on `segmented:*` token edges.

`GEO` is mapped to `GPE`. Its surfaces include Burgundy, Croatia, and
Venice. `LOCATION` stays `Location`; its surfaces include landscapes and
Puget Sound. `GEO` is not mapped to `Location`. `Life_Attack` stays
`Life.Attack` and is not merged into `Conflict_Attack`. Event types are
mapped onto the dotted ACE spellings already in the label file, such as
`Conflict_Attack` to `Conflict.Attack` and `Business_START-ORG` to
`Business.Start_Org`.

| corpus | train | val | test | entities | triggers | arguments |
|---|--:|--:|--:|--:|--:|--:|
| mee_english | 10,394 | 1,300 | 1,300 | 190,519 | 17,568 | 13,507 |
| mee_spanish | 2,614 | 327 | 327 | 48,001 | 6,046 | 802 |
| mee_portuguese | 1,196 | 150 | 148 | 25,374 | 1,928 | 12,090 |
| mee_polish | 3,574 | 446 | 447 | 62,109 | 10,859 | 3,374 |
| mee_turkish | 3,580 | 448 | 448 | 38,458 | 8,348 | 1,409 |
| mee_hindi | 1,195 | 149 | 150 | 18,793 | 1,799 | 2,109 |
| mee_japanese | 1,177 | 147 | 147 | 19,164 | 2,043 | 3,274 |
| mee_korean | 1,186 | 148 | 150 | 12,504 | 1,124 | 1,741 |

The detector calls 12,962 English records `eng` (99.75%), 3,263 Spanish
records `spa` (99.85%), 1,493 Portuguese records `por` (99.93%), 4,464
Polish records `pol` (99.93%), 4,460 Turkish records `tur` (99.62%),
1,487 Hindi records `hin` (99.53%), 1,471 Japanese records `jpn`
(100.00%), and 1,484 Korean records `kor` (100.00%).

### Russian CC-News, Grok 4.7

Added 2026-12-08. This row is **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). Language is `ru`. Record counts are lines in
the written JSONL. Mention counts below are mention counts, not F1. The
normalized text does not overlap across splits, and every coreference mention
satisfies `input[start:end] == text`.

**cc_news_ru_grok47.** 1,000 articles from
[`hotchpotch/multilingual_cc_news`](https://huggingface.co/datasets/hotchpotch/multilingual_cc_news)
config `ru`, annotated by `grok-4.7` (reasoning effort low; one earlier
document has no effort field). Five tasks plus `coref_clusters`. Labels are
English and spans are verbatim Russian. `split_cc_news_ru_grok47.py` writes
the seeded 80/10/10 split, seed 42: **799 / 100 / 101**. Train mention counts:
entities 24,064, events 3,851, relations 5,016, coreference clusters 18,829.
Train label counts: 222 entity types, 334 relation types, 903 event types
(620 occur once), 511 structure types, 12 classification tasks. The upstream
card license is unknown and the articles stay publisher copyright, so the
mirror is private.
[`whr778/cc_news_ru_grok47`](https://huggingface.co/datasets/whr778/cc_news_ru_grok47).

### Pile-NER standard labels

Added 2026-12-08. This row is **not** in the frozen generated total
(1,933,577 / 249,880 / 276,572). Same documents as
`data/pile_ner_phrase_labels.{train,val,test}.jsonl`. Each entity key is
replaced by the v4 label in `tools/train/config/labels/pile_phrase_to_entity.py`.
A phrase absent from that map is omitted (`classify` returns None). Spans stay
the source strings. `entity_descriptions` is the standard label, the same
string as the key. License is the upstream card (`see card`), the same entry
as `pile_ner_def`.

Record counts are 37,991 / 4,739 / 4,715. Source mention counts are
509,897 / 63,623 / 63,163. Written mention counts are
109,175 / 13,651 / 13,498: remapped mention counts
109,079 / 13,633 / 13,479, and already-standard mention counts
96 / 18 / 19 (`Person`, `Country`, `Organization`, and the other keys that
already spelled the v4 label). Unmapped mention counts are
400,722 / 49,972 / 49,665 (distinct phrases 227,319 / 31,504 / 31,840).
Frequent omitted phrases include `concept`, `location`, `event`, `date`, and
`measurement`. Empty-entity record counts are 10,246 / 1,285 / 1,249.
Every written span is a string that still occurs in that record's input.
Exact and whitespace-normalized inputs are unique within each split, and
cross-split overlap is 0. Private mirror
[`whr778/pile_ner_standard_labels`](https://huggingface.co/datasets/whr778/pile_ner_standard_labels).

### MasakhaNER 2.0 — `masakhane/masakhaner2`
Human-annotated NER over **20 African languages** (Adelani et al., EMNLP 2022),
four entity types mapped to `person`/`organization`/`location`/`date`. BIO token
tags fold into `{type: [surface]}` entities via the shared `bio_to_entities` helper
(sentences with no entities are dropped). Loaded from the datasets-server parquet
export and kept on the **official** per-language train/validation/test splits;
`--langs` selects a subset (default all 20). Per-language corpora are also written
to `data/masakhaner_<lang>.*` so a config can train on one language or a subset.
*Stats: 4 entity types, avg 1.6 types/record; ~152.4k mentions over 67.9k train sentences (20 languages combined).*

### WikiANN (PAN-X) — `unimelb-nlp/wikiann` (streamed)
Token-BIO NER over **176 languages** (Pan et al. 2017; Rahimi et al. 2019 balanced
splits), three entity types (PER/ORG/LOC → person/organization/location).
**Streamed lazily from HF at train time — never written to `data/`** — via
`tools/data/hf_stream.py` and a config `data.hf_streaming` block, so the train set
is never fully resident. Select a subset of languages or `all`; val/test are
bounded in-memory samples capped by label class (`eval_min_per_class`). See
[README.md](README.md) → *unimelb-nlp/wikiann*. Configs:
`tools/train/config/{gliner2-multi-v1,mmbert-base}-wikiann.yaml`.
*Stats: 3 entity types; silver-standard (Wikipedia-derived).*

### MTL-Bioinformatics-2016 (13 biomedical NER corpora) — [cambridgeltl/MTL-Bioinformatics-2016](https://github.com/cambridgeltl/MTL-Bioinformatics-2016)
The Crichton et al. (2017) multi-task benchmark: CoNLL BIO biomedical NER corpora,
converted by `convert_mtl_bio.py` on their **canonical** train/devel/test splits
(the `-IOB` folders; JNLPBA from its plain folder). Each corpus keeps its own entity
types — single-type (BC2GM: GENE; NCBI-disease: Disease; linnaeus: Species; AnatEM:
Anatomy; the BioNLP protein sets) through rich multi-type (BioNLP13CG: 16 types;
CRAFT: 6 ontologies CHEBI/CL/GGP/GO/SO/Taxon; JNLPBA: 5). BC4CHEMD and BC5CDR are
covered separately above; the POS corpus (GENIA-pos) and per-entity-type subset
folders are excluded. All-`O` sentences are dropped.
*Stats: 13 corpora, ~55.9k train sentences, ~243k entity mentions; CC BY 4.0.*

## Relation extraction

### sentence_rex — `knowledgator/sentence_rex`
Sentence-level relation extraction over Wikidata-property labels (`<e1>`/`<e2>`
markup stripped).
*Stats: 818 distinct relation types, 100% of records carry relations.*

### bio-NER-relations — `knowledgator/bio-NER-relations`
Document-level biomedical NER + relation extraction (noisy `umlsterm` entities
dropped by default).
*Stats: 48 entity types, 5 relation types, avg 2.0 entity types/record, 80.3% of records carry relations.*

### DocRED — `thunlp/docred`
Document-level NER + relation extraction. Relations use human-readable names; the
parquet `train` split merges ~3k gold-annotated docs with ~102k distant-supervised
(noisy) docs (see [TRAINING.md](../train/TRAINING.md) for the caveat).
*Stats: 6 entity types, 96 relation types, avg 4.6 entity types/record, 99.7% of records carry relations.*

### Re-DocRED — `tonytan48/Re-DocRED`
Revised DocRED with corrected gold annotations (Tan et al., 2022). Unlike DocRED's
train split (which mixes ~3k gold + ~102k noisy distant-supervised docs), Re-DocRED
ships only clean gold annotations in canonical train/validation/test splits. Relation
text labels are mapped from Wikidata P-IDs using the same strings as DocRED's
`relation_text` field, so both corpora share the same 96 relation-type vocabulary.
*Stats: 6 entity types, 96 relation types, avg 4.5 entity types/record, 99.9% of records carry relations.*

### KLUE-RE — KLUE-benchmark (Korean)
Korean relation extraction from the canonical [KLUE GitHub](https://github.com/KLUE-benchmark/KLUE)
release. Each record contributes its two typed entities plus a `{label: {head, tail}}`
relation (records labelled `no_relation` keep entities only).
*Stats: 6 entity types, 29 relation types; 70.7% of records carry a relation, ~18.4k relations over 26k train sentences.*

### BioRED — NCBI
Biomedical document-level NER + RE from the [NCBI release](https://ftp.ncbi.nlm.nih.gov/pub/lu/BioRED/)
(BioC.JSON). 6 entity types (Gene, Disease, Chemical, Variant, CellLine, Species);
relations link normalized entity identifiers, so head/tail are representative mentions.
*Stats: 6 entity types, 8 relation types (Association, Positive/Negative_Correlation, Bind, …), avg 3.8 entity types/doc; 99% carry relations, ~2.9k relations over 308 train docs.*

### SciERC — AI2
Scientific NER + RE over abstracts, from the [AI2 release](http://nlp.cs.washington.edu/sciIE/)
(processed JSON). 6 entity types (Task, Method, Material, Metric, OtherScientificTerm,
Generic), 7 relation types (USED-FOR, CONJUNCTION, HYPONYM-OF, …).
*Stats: 6 entity types, 7 relation types, avg 4.4 entity types/doc; 99% carry relations, ~2.4k relations over 265 train docs.*

### ProfessorBob relation_extraction — `ProfessorBob/relation_extraction`
Passage-level relation extraction over Wikidata-style properties. The source ships
one `[subject, relation, object]` triple per row; `convert_professorbob_re.py` groups
triples by passage into multi-relation records (`{label: {head, tail}}`), keeping only
triples whose surfaces appear verbatim (~47% of source triples name canonical entities
absent from the passage text and are dropped). No license is declared on the card.
*Stats: 198 relation types, ~39k relations over 17.4k passages, 100% carry relations.*

## Classification

### GLiClass v3 logic — `knowledgator/gliclass-v3-logic-dataset`
Multiple-choice classification with arbitrary per-record candidate label sets.
*Stats: 1 task, ~66,972 distinct candidate labels (open per-record candidate sets), 100% classification.*

### GLiClass v2.0-RAC — `knowledgator/gliclass-v2.0-RAC`
General-domain multi-label classification (largest classification corpus). Reuses
the v3-logic converter with `--repo` / `--task-name` overrides.
*Stats (120k-record sample): 1 task, ~214,567 distinct candidate labels (open candidate sets), 100% classification.*

### Scientific-text-classification — `knowledgator/Scientific-text-classification`
Single-label classification of scientific abstracts over 10 broad domains.
*Stats: 1 task, 10 labels (fixed vocabulary), 100% classification.*

### events_classification_biotech — `knowledgator/events_classification_biotech`
Multi-label biotech "event-type" classification (despite the name, no structured
event extraction).
*Stats: 1 task, 29 labels, 100% classification.*

### MasakhaNEWS — `masakhane/masakhanews`
News-topic classification over **16 African languages** (Adelani et al.,
IJCNLP-AACL 2023). Each article's `category` becomes the true label under a single
`news topic` task; the candidate `labels` set is the union of categories over the
selected languages (7 topics: business, entertainment, health, politics, religion,
sports, technology). Input is `headline + text` by default (`--text-field` to change).
Kept on the official per-language splits; `--langs` selects a subset (default all 16),
with per-language corpora in `data/masakhanews_<lang>.*`.
*Stats: 1 task, 7 labels (fixed vocabulary), single-label, 100% classification (21.7k train articles, 16 languages combined).*

### gate2 — casualty-report relevance gate — local

The stage-0 filter for the EKF casualty-tracking pipeline, answering one question:
**does this document report a CURRENT toll for a group of people?** Labels are
`mass_casualty` / `other` under a single `relevance` task. Built by
[`build_gate_corpus.py`](build_gate_corpus.py) from DocEE, CC-News and DuEE; **all text
is real**, and both classes are drawn from all three sources.

**This corpus replaces one that failed, and the failure is the reason it is built the way
it is.** The previous version drew positives from `casualty_events`, which is SYNTHETIC —
99.9% of those documents are dated 2026 and 86.5% carry generation templates ("A major
news outlet reported…") — while every negative was real. The classes were separable on
*provenance*, so a gate trained on it scored **F1 1.0000 on its own test split and then
admitted 0 of 590 expert-annotated messages and 0 of 71 real news articles**. Length,
sentence-ending punctuation and CJK script were all downstream symptoms of that one split.

Labels are adjudicated by `claude-haiku-4-5` four ways via
[`annotate_gate.py`](annotate_gate.py), because a pattern cannot do this job — all three
of these match "N dead/injured" and all three must be rejected:

- "220,000 earthquake victims have been **served meals**" — exposure, not a toll
- "**in 1999** … deaths of over 17,000" — a different event, cited as background
- "cholera symptoms … **can lead to** death if untreated" — no toll at all

`current_toll` is the positive class; `historical_toll` (1,686), `exposure_only` (691)
and `no_toll` become hard negatives. Cue-free documents are free negatives, never sent to
the API, and capped at 25% of the negative class so "contains a casualty word" cannot be
the rule. Scoring a numeric-toll regex against the resulting labels gives **precision
0.824 but recall 0.317** — it misses 5,005 of 7,323 real tolls.

Balance is by CONSTRUCTION: within every (source, length-decile) cell the two classes are
equalised, so P(positive | source, length band) = 0.5. Aggregate matching is not enough —
the previous corpus had 52.8% length-only accuracy and was still 99.3% separable overall.
Verify with [`check_gate_corpus.py`](check_gate_corpus.py), which scores surface,
lexical and provenance shortcuts separately:

| check | gate2 | the version it replaces |
|---|---|---|
| non-lexical surface features, held out | **57.8%** | 99.3% |
| best single geometric feature | 54.9% | 83.3% (`ends_on_punct`) |
| numeric-toll pattern alone | 62.5% | 94.3% |
| generated-text marker gap across classes | **0.0 pts** | 91.2 pts |

**Caveats.** `gate2.test` is 69.7% contained in `docee.train` because the corpus is built
from DocEE — train/val/test have zero overlap with each other (on exact text and on the
normalized 300-char lead, which is also the split routing key, so syndicated retellings
stay together), but fine-tune from a stock encoder and treat any DocEE-trained model's
score here as inflated. Chinese is thin (602 rows) and Turkish, the deployment target
language, is absent entirely. Labels are model-written, not human gold; a 24-document
hand audit across all six sampling strata found all 24 defensible.

*Stats: 1 task, 2 labels (fixed vocabulary), single-label, 100% classification;
14,646 records, balanced 7,323 positive / 7,323 negative. Sources: DocEE 11,938,
CC-News 2,106, DuEE 602.*

## Structured extraction

### text2json-training-data — `knowledgator/text2json-training-data`
Schema-driven structured extraction; each record defines its own field names
(nested objects skipped).
*Stats: ~9,060 distinct field names (per-record schemas), avg 5.3 fields/record.*

### json_data_extraction — `paraloq/json_data_extraction`
Schema-driven structured extraction: each row is a `(text, JSON Schema, item)`
triple. The converter walks the extracted `item` recursively and maps every leaf
scalar / list-of-scalars to a `{field: [value]}` entity, keeping only values that
appear verbatim in the text. Small but field-diverse, and Apache-2.0 (clean license).
*Stats: ~1,634 distinct leaf field names, ~7,400 extracted values over 483 documents.*

### cas_ann_en — real DocEE casualty reports
`data/cas_ann_en.jsonl` · 9,648 records, unsplit.
[Census](docs/cas_ann_en.md).

DocEE documents screened by the toll regex and annotated as `casualty_report`
(`annotate_casualty.py`). Bought 2026-09-03 for about $20: 14,850 documents
screened, yield 65.0%, 0 duplicate documents. The first real-text English
casualty corpus in this repo. Rows carry a DocEE split tag because the base
trained on `docee.train`, so a blind test has to be carved from the val and test
rows. With `cas_ann_ccnews`, it is the English arm of `casualty_ml`.

*Stats, measured 2026-11-24: 15,097 `casualty_report` structures on 9,648 records.
Field coverage of structures: location 13,777 (91.26%), dead 10,101 (66.91%),
injured 3,414 (22.61%), missing 534 (3.54%). Every record carries `record_metadata`.
Language: eng 9,645 (99.97%), und 3.*

### cas_ann_ccnews — real CC-News casualty reports
`data/cas_ann_ccnews.jsonl` · 12,491 records, unsplit.
[Census](docs/cas_ann_ccnews.md).

English CC-News screened for a casualty toll, then annotated as `casualty_report`.
The screen is a regex and then `whr778/gliner2-base-v1-casualty-docee`
(`screen_ccnews_candidates.py`): on 488,710 documents the regex kept 24.7%, the
extractor kept 28.0% of those, and 12,491 rows were annotated (37.5% of 33,516
unique candidates). About $45. One input, with `cas_ann_en`, to the English arm of
`casualty_ml`. CC-News is absent from the base mix, so these rows may sit in val
and test; DocEE-derived rows are pinned to train.

*Stats, measured 2026-11-24: 16,521 `casualty_report` structures on 12,491 records.
Field coverage of structures: location 14,933 (90.39%), dead 12,175 (73.69%),
injured 3,951 (23.92%), missing 328 (1.99%). Every record carries `record_metadata`.
Language: eng 12,488 (99.98%), und 3.*

## Event extraction

These corpora require manual or scripted download (see [TRAINING.md](../train/TRAINING.md)
§2) and keep their canonical splits.

### WikiEvents — [gen-arg](https://github.com/raspberryice/gen-arg)
KAIROS-ontology event extraction co-trained with typed entity mentions;
auto-downloads from a public S3 bucket.
*Stats: 17 entity types, 49 event types, 57 argument roles, 94.2% of records carry events.*

### RAMS — [nlp.jhu.edu/rams](https://nlp.jhu.edu/rams/)
Multi-sentence event extraction with triggers + typed arguments.
*Stats: 139 event types, 65 argument roles, 100% of records carry events.*

### MAVEN — [THU-KEG/MAVEN-dataset](https://github.com/THU-KEG/MAVEN-dataset)
Large general-domain trigger detection (trigger-only — arguments are empty, so
only the trigger-detection path of the joint loss benefits).
*Stats: 168 event types, trigger-only (no arguments).*

### CASIE — [Ebiquity/CASIE](https://github.com/Ebiquity/CASIE)
Cybersecurity event extraction co-trained with typed entity mentions;
auto-downloads the GitHub tarball and emits a stratified 80/10/10 split.
*Stats: 21 entity types, 5 event types, 26 argument roles, 100% of records carry events.*

### CMNEE — [CMNEE](https://github.com/2086482524/CMNEE)
Chinese military news event extraction with triggers + typed arguments (manual
Google Drive download).
*Stats: 8 event types, 11 argument roles, 100% of records carry events.*

### DocEE — [tongmeihan1995/docee](https://github.com/tongmeihan1995/docee)
Largest doc-level event corpus; one event per doc, no triggers — mapped to
role-typed entities + 59-way document classification (manual Google Drive download).
*Stats: 356 role-entity types, 59 document classes, avg 4.7 types/record, 100% carry both entity and classification annotations.*

### ChFinAnn — [Doc2EDAG](https://github.com/dolphin-zs/Doc2EDAG)
Large Chinese financial document-level event extraction (Zheng et al., EMNLP 2019);
trigger-free (an event is an event-type label plus a role→value table). Auto-downloads
the release zip.
*Stats: 5 event types, 24 role types; 25.6k train docs.*

### DocFEE — [tongzhou21/DocFEE](https://github.com/tongzhou21/DocFEE)
Chinese financial document-level event extraction (Chen et al., Scientific Data 2025);
trigger-free and offset-free. Auto-downloads the GitHub zip.
*Stats: 9 event types; 16.4k train docs. CC BY 4.0.*

### DuEE 1.0 — [Baidu LUGE](https://www.luge.ai/)
Sentence-level Chinese event extraction (Li et al., NLPCC 2020) with triggers + typed
argument roles. Public test labels are held out (no test split).
*Stats: 65 event types, 121 argument roles; 11.6k train sentences.*

### Mendeley Event Detection — [Mendeley 7d54rvzxkr](https://doi.org/10.17632/7d54rvzxkr.1)
English ongoing-event **trigger detection** over NYT economic/crisis news (Maisonnave
et al., 2020); word-level triggers only (no argument roles). Auto-downloads the tarball.
*Stats: trigger-only; 1.4k train sentences. CC BY 4.0.*

### MEE — [arXiv:2211.05955](https://arxiv.org/abs/2211.05955)
Multilingual Wikipedia event extraction (Pouran Ben Veyseh et al., EMNLP 2022):
entities, triggers, and argument roles in eight languages. The official zip URL
timed out; the converter uses the Internet Archive copy. The zip has no LICENSE
file. Private mirror [`whr778/mee`](https://huggingface.co/datasets/whr778/mee).
*Stats: 12 entity types, 17 event types, 23 argument roles.*

### ACE 2005 — [LDC2006T06](https://catalog.ldc.upenn.edu/LDC2006T06)
LDC-licensed; not redistributable and not generated here. Convert from your own
licensed copy via `tools/data/convert_ace2005.py` (emits a stratified 80/10/10
split covering entity, relation, and event types).

### Derived and LLM-annotated event corpora (2026-09 to 2026-10)

All in eb21's mix. Several are **train_only** (excluded from val/test in eb21): docee_zh, cmnee_ner,
duee_ner, rams_merged, cc_news_events_haiku45, synthetic_events_capped and cc_news_events_sonnet55_v2.

- **cc_news_events_haiku45** -- real English CC-News documents annotated by Haiku 4.5 against the full event
  menu: 33,538 argument gold for $26.25. Private on the Hub.
- **cc_news_events_sonnet55_v2** -- 5,597 English CC-News documents annotated by Sonnet 5.5, exhaustive for the
  **news55** application menu (125 entity types, 55 event types). Relations were SAMPLED (10 of 72 per
  document), so they are declared `partial_annotation`. val/test are three runs voted 2-of-3;
  classifications are voted only among runs asked the SAME menu (`vote_annotations.vote_classifications`; the
  repair is `repair_voted_classifications.py`). $89.21; private.
- **turkish_event** -- Turkish news with Haiku event-type and entity passes, joined by
  `merge_turkish_event.py`; lemmatised gold repaired to 99.83% aligned. Text not redistributable.
- **cmnee_ner / duee_ner** -- entity types purchased over the CMNEE and DuEE texts
  (`annotate_entities_zh.py`); CMNEE's entities are partial, so they are declared `partial_annotation`.
- **docee_zh** -- DocEE-zh mapped into DocEE-en's label space (`prepare_docee_zh.py`), classification and
  entities only.
- **rams_merged** -- RAMS stores one event per example, so a passage with several events appeared as several
  records, each teaching that the others are absent; merged to one record per passage
  (`merge_rams_passages.py`).
- **synthetic_events_capped** -- a seeded, argument-capped slice of the Sonnet 5 / Haiku 4.5 synthetic
  multi-task corpora (`build_capped_slice.py`).

## What changed in the training data, 2026-10-08 to 2026-10-14

Measured on 200 train records from each of eb21's 23 corpora.

- **Labels** -- `unified-full-v3.yaml`: one Title_Snake spelling per label, with acronyms and dotted event
  types kept, and a collision gate (`LABEL_STYLE_SPEC.md`). The map is applied at training and shipped in
  `config.json` (`label_map`, `label_style`).
- **Entity label order** -- labels are now shuffled before synthetic naming (be581a1). Before, gold labels
  were always first, and models learned their position.
- **Classification** -- 22.6% of training views (13,476 of 59,720) offered the real gold label as a NEGATIVE.
  Fixed upstream (v2.1.0, fbf18fb); arrives with the merge.
- **Entity gold** -- upstream's contained-span dedupe (`dedupe_contained_entity_spans`, kept ON) drops 9.8% of
  entity token matches. These are phantoms: a short listed surface re-matched inside a longer gold mention of
  the same type (wikievents 15.9%, bio_ner_relations 16.7%, biored 13.1%; e.g. "North" inside
  "North Waziristan").
- **Word splitting** -- combining marks (Indic scripts) now stay inside words. Effect on eb21's corpora: 2 of
  4,600 records.

## EKF disaster tracking

Training data for the casualty structure model that feeds the EKF tracker. Unlike every
other corpus here it is **generated, not downloaded** — and unlike them it is built to be
*consumed by a filter*, so its ground truth is a time series rather than a label set.

The generation chain, and why each stage exists:

```
generate.py          parametric streams, seeded      free, exact ground truth
      |              dead/injured -> asymptote, missing decays, hedged noisy reports
      v
realize.py           Sonnet-5 news snippets          COSTS MONEY (--provider mock is free)
      |              one MULTI-FACT snippet per report time
      v
build_finetune_corpus.py  /  build_multievent_corpus.py    -> data/casualty_{ft,multi}.*
```

**Why synthetic at all.** The tracker needs `(t, role, value, qualifier, source)` tuples
with known truth over time. No public corpus carries a *trajectory* — real reporting gives
you one snapshot per article and no answer key for the state between them. Generating it
parametrically makes ground truth exact and free; the only paid step is turning structured
observations into realistic prose.

**Why the text is realized by a model rather than templated.** Templated text is trivially
parseable and hides the actual failure. Each report time becomes **one snippet carrying
several roles plus distractor numbers**, so extraction has to *bind* each figure to the right
role amid dates, magnitudes and competing figures. The conditioning tuple stays known truth —
the snippet states the exact digits with the hedge — so a correct extractor recovers it.

### casualty_ft — single-event
`data/casualty_ft.{train,val,test}.jsonl` · 29,198 / 1,303 / 1,038

One `casualty_report` per document. **Verified: 1.00 records/doc.** That is the corpus's
defining limitation — the count head only ever saw "1", so on a document describing several
incidents the model must blend competing figures into one forced instance. Measured
consequence on multi-event text: value binding collapses from **1.000 → 0.369**, with
**22.6%** of readings bound to the *wrong* event's number.

### casualty_multi — multi-event
`data/casualty_multi.{train,val,test}.jsonl` · 29,030 / 1,297 / 1,023

Several incidents per document, one record each. **Verified: mean 2.35 records/doc**,
distribution `{1: 1366, 2: 1425, 3: 1292, 4: 917}` over a 5,000-record sample. Single-event
documents are deliberately kept in the mix so 1.000 single-event binding cannot silently
regress while multi-event improves. Document lengths run median 132 / max 258 words, so **0%
exceed the 384-word training window** — no multi-event document is ever split across windows,
which would sever a record.

Build it from **`train` streams only**. The showcase feeds are drawn from `test`, and that
separation is the only thing keeping the evaluation uncontaminated.

### Real events — evaluation only, never training
`datasets/helene2024/`, `datasets/turkey2023/`, `datasets/venezuela_2026/`

Held-out validation, each with a `rollup.json` declaring the scope hierarchy. Helene pairs a
**Wikipedia per-state casualty table** (ground truth) with **AP prose** (feed) — deliberately
different sources, which is what makes `est_last_value` a genuine baseline. In the earlier
Türkiye–Syria run truth was read from the same sentence the extractor reads, so that baseline
scored 0.000 by construction and the filter was unmeasurable.

Sibling `datasets/disaster_streams_*` directories are alternative generations of the same
pipeline (`_docee` / `_docee250` real DocEE contexts, `_hard`, `_scaled`, `_sonnet5` realized
text, `_model` / `_model_ft` model-extracted arms), kept so ablations remain reproducible.

Conversion and training commands: [TRAINING.md](../train/TRAINING.md) §6.

---

*Statistics were computed by scanning the generated `data/*.jsonl` train splits;
counts for NuNER and GLiClass v2.0-RAC are over a 120k-record sample (their full
train splits exceed that). Regenerate everything with `tools/data/run_all_converters.sh`.*
