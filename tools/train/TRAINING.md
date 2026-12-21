# Training GLiNER2

This is the working guide for the **boundary architecture** — the one under active
development — and for the **EKF/MHT disaster-tracking** pipeline built on top of it. The
older span architecture still trains and still ships models; it is covered in §10.

Everything here is measured. Where a setting exists because an experiment failed without
it, the experiment is named so you can check the claim rather than trust it.

---

## 1. Which architecture, and why

| | **boundary** | span |
|---|---|---|
| how a mention is scored | start and end **endpoints**, then candidate pairs | every `(start, width)` pair |
| cost in document length | near-linear | quadratic in `max_width` |
| longest mention | unbounded | capped by `max_width` |
| events | triggers + typed role edges, decoded as records | role-typed entities |
| loads with | `AutoExtractor.from_pretrained` | `GLiNER2.from_pretrained` |
| config key | `architecture: boundary` | default |

Use **boundary** for anything document-length or event-shaped. The span head has to
enumerate `(start, width)` candidates, so a 40-token argument means `max_width >= 40` and
the candidate set explodes; the boundary head scores `L` starts and `L` ends and pairs only
the survivors. Removing the width cap is the point.

> **Load a boundary checkpoint with `AutoExtractor`, never `GLiNER2`.** `GLiNER2` *is* the
> span class. A boundary checkpoint fails on `config.max_width` long after the download
> succeeded, so the traceback reads like a bad repo id when it is nothing of the sort.

```python
from gliner2 import AutoExtractor
model = AutoExtractor.from_pretrained("./out/joint-boundary-mmbert-137k/best")
```

---

## 2. Install

```bash
uv sync --extra local
```

The `local` extra carries `torch`, `transformers` and `peft`. Two pins move **together** and
you cannot bump one alone:

```
transformers>=5.6,<5.7     # in the [local] extra
kernels>=0.12,<0.13        # core
```

`uv pip install -e .` (without `[local]`) resolves transformers 5.13 against the core
`kernels` pin, which breaks FlashAttention 2 — see below for what that costs and how to
catch it.

### `kernels-community/flash-attn2`: two failures with the same name

That string appears in both, and they need opposite fixes. **Check which one you have
before changing anything.**

**On CUDA — FA2 silently never hooks.** transformers reads `flash_attention_2` as the
*pip* package, whose prebuilt wheels stop at cp313/torch2.9, so on this stack it is always
rejected; the kernel that actually loads is served from the Hub registry under the repo id
`kernels-community/flash-attn2`, which needs `kernels` at a version compatible with the
installed transformers. When that pin slips the loader degrades to sdpa with one warning in
a log full of them, and on a bf16 ModernBERT encoder **sdpa is a correctness failure, not a
slowdown**: ~11× slower and non-finite losses around step 50. Fix by installing the extra
that pins both together, and by making the degrade loud:

```bash
uv sync --extra local          # NOT `uv pip install -e .`, which resolves transformers 5.13
export GLINER2_STRICT_ATTN=1   # turn the silent fallback into a load-time error
```

**Do not `uv add flash-attn`.** The pip package is not the path this stack uses and is
not in the lockfile: its prebuilt wheels stop at cp313/torch2.9, so on Python 3.12 +
torch 2.11 there is no wheel to match and the install falls back to a source build that
needs `nvcc` (and cannot work on a Mac at all). FA2 comes from the Hub registry via
`kernels`. The confusion is that both are called the same thing — transformers reads the
string `flash_attention_2` as *the pip package*, fails to find it, and only then retries
under the Hub repo id, which is the attempt that succeeds.

**Off CUDA (Mac, CPU box) — `KeyError: 'kernels-community/flash-attn2'` on the first
forward.** Loading a checkpoint that was *trained* with FA2 — every mmBERT checkpoint here
stores `attn_implementation: flash_attention_2`. Off CUDA transformers accepts the plain
name at load, normalizes it to the hub repo id, and nothing raises until the first forward
looks the kernel up and does not find it. Construction alone looks healthy. Fixed in
`8af9c5f`: off CUDA both spellings now degrade to sdpa *at load*. On an older checkout,
pass a config whose `attn_implementation` is `sdpa`.

**Verify what you actually got — the model config reports the REQUEST, not the result:**

```python
m = AutoExtractor.from_pretrained(ckpt, map_location="cpu")
m.config.attn_implementation           # 'flash_attention_2'  <- what the checkpoint asked for
m.encoder.config._attn_implementation  # 'sdpa'               <- what actually loaded
```

Reading only the first is how a run gets recorded as "FA2" while training on sdpa.

On **MPS**, sdpa is swapped for Metal FlashAttention automatically whenever the device
resolves to mps (`mps-flash-attn`, a darwin-only dependency). Nothing to configure; if the
package is missing you get a warning and stock sdpa.

On a fresh GPU box: system Python is often 3.10 and this project needs >=3.12
(`uv venv --python 3.12`), and current drivers reject the default cu130 wheel — pin
`torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`.

---

## 3. Data: convert, then prove the splits are clean

### 3a. Rebuilding `data/` from scratch

`data/` is gitignored and holds ~12 GB that converters, bought annotation and several
label-unification passes produced. Restore it from the private Hub mirrors; only convert
what is not mirrored.

```bash
# what would be pulled, and what CANNOT be
uv run python tools/data/restore_from_hf.py --all --dry-run

# just one run's data, or everything
uv run python tools/data/restore_from_hf.py --config tools/train/config/base/joint-boundary-mmbert-137k.yaml
uv run python tools/data/restore_from_hf.py --all
```

535 files are mirrored and the 137k config restores 36/36. Files already present are
skipped, so this is safe to re-run — `--force` re-downloads.

The script is **registry-driven**: it restores whatever carries an `hf_jsonl` in
`dataset_registry.yaml`, so a corpus added to the registry is covered without the script
being touched. That is why `docee_zh`, `turkish_event`, `casualty_ml`, `gate3` and
`gate2_tr` needed no change to it.

Every `--all` run prints an UNRECOVERABLE list. **Most of that list is not a backup gap.**
`ace2005` is LDC, the eight BioNLP sets are "see source" / research-use, and
`casualty_full_ml` inherits publisher news text; none of them may be REDISTRIBUTED. Read the
list as "these die with the disk", then check the licence column before treating any one
entry as something to fix.

**2026-09-18 — three corpora left that list, and one of them needs its reasoning stated.**
A fresh box has no `data/`, and `_fetch_corpus` RETURNS SILENTLY for a corpus with no
`hf_jsonl`, so an unregistered corpus is not merely un-backed-up: it kills any run that needs
it, in the data phase, on a billing box. That is how two A100s died on 2026-09-18.

| corpus | licence | now mirrored | note |
|---|---|---|---|
| `paraloq_json` | Apache-2.0 | `whr778/paraloq_json` (private) | freely redistributable; it was simply never registered |
| `cmnee_roles_ner` | derived from CMNEE | `whr778/cmnee_roles_ner` (private) | DERIVED here, and PARTIAL — declare it under `data.partial_annotation` |
| `scierc` | research use (AI2) | `whr778/scierc` (**private**) | **a PRIVATE MIRROR FOR OUR OWN RECOVERY, NOT REDISTRIBUTION** |

`scierc` is the one worth being explicit about. It sits under a research-use licence and must
not be redistributed, and that has not changed: the mirror is private, is readable only by
this account, and exists so a box we own can restore data we already hold. **Do not make it
public, and do not add it to any public listing.** The same reasoning would extend to the
BioNLP sets and `casualty_full_ml` if a run ever needs them on a box; `ace2005` (LDC) should
stay off the Hub entirely.

Check any config against this before launching:

```bash
uv run python tools/train/check_corpora_fetchable.py --config <config.yaml>
```

**To rebuild from source instead of the Hub, do not hand-run the converters.**
`tools/data/run_all_converters.sh` runs every one of them in the right order, logs each
step, applies the zh→en label map, and refuses to finish if Chinese labels or contaminated
splits survive:

```bash
tools/data/run_all_converters.sh          # log: /Volumes/Development/tmp/converters.log
```

It builds BASE corpora only — it does not build the derived corpora and never runs the
`annotate_*` scripts, which cost money. Its exact invocations and build order are the
reference for the per-corpus commands below.

**CMNEE offset train:** run `uv run python tools/data/build_cmnee_ner_off.py`
with raw `data/cmnee/CMNEE/train.json`, deduplicated `cmnee_ner.train.jsonl` and
the `cmnee` validation/test files under `data/`. Older copies of `cmnee_ner_off`
lack top-level `coref_clusters`. Rebuild from raw offsets, not `cmnee.train.jsonl`:
invisible characters shift some mentions. Expect 55,465 mentions on 8,728 of
9,281 documents. Rebuild `cmnee_roles4` (`merge_role_entities.py`) and
`cmnee_cls_role` (`add_event_type_classification.py`, event_type then event_role)
from the corrected train file before comparing variants.

**Existing splits:** preserve membership and order when restoring missing clusters.
For example, `uv run python tools/data/restore_cmnee_coref.py --source val data/scaling_joint/cmnee.val.jsonl`
uses raw CMNEE validation. For event-bearing replay rows use `--source train --mixed`
even when the replay file is named `val` or `test`: its source was CMNEE train.
Do not combine those replay evaluation sets with CMNEE training.
For SciERC, use `uv run python tools/data/convert_scierc.py --restore-coref --json processed_data/json/train.json --out data/scierc.jsonl`.
Without `--restore-coref` the current splitter repartitions the historical 265/46/38 documents.
FactRuEval's standard converter retains the official split and restores placed mentions.

**What the Hub cannot give you, and what rebuilds it:**

| corpus | rebuild with |
| --- | --- |
| `anatem`, `bionlp09/11epi/11id/13cg/13ge/13pc`, `ex_ptm` | `convert_mtl_bio.py --dataset <AnatEM\|BioNLP09\|Ex-PTM\|…>` |
| `bc5cdr` | `convert_hf_token_ner.py --repo tner/bc5cdr --revision refs/convert/parquet` |
| `ace2005` | `convert_ace2005.py` — LDC licence, source not redistributable |
| `klue_ner` / `scierc` / `paraloq_json` / `stockmark_jpn` | `convert_klue.py` / `convert_scierc.py` / `convert_paraloq_json.py` / `convert_stockmark_ner.py` |
| `thainer_v2_2` | `convert_thainer.py` — public parquet, official splits |
| `wojood`, `wojood_fine`, `wojood_gaza` | `convert_wojood.py --corpus <name>` — Dropbox from the SinaLab form; nested NER |
| `maven_ner` | `events_to_entities.py`, derived from `maven` |
| `wikiann` | never stored — streamed at train time |

**A fresh conversion re-emits the ORIGINAL labels, and that is the trap.**
`convert_duee.py` and `convert_docfee.py` produce Chinese entity keys, event types, roles
and classification MENUS — exactly the state the unification removed. A corpus rebuilt
from source and dropped into a config trains a label space the base never learned:

```bash
uv run python tools/data/apply_label_map.py --map tools/data/label_map_zh_all.json \
  data/duee.*.jsonl data/docfee.*.jsonl data/text2json.*.jsonl
```

Then verify the three ways CLAUDE.md requires: zero variant clusters, zero label uses
lost, and the map CLOSED (no target is itself a key).

**Order matters — every derived corpus is built FROM the base ones, so a stale base
propagates silently:**

1. base corpora — restore, or the converters in 3b
2. label map applied (above)
3. **the trilingual DocEE arm, in this order** — `docee` (en) must exist first because the
   other two derive their label space from it:
   - `prepare_docee_zh.py` → `convert_docee.py --keep-classification-only` → `docee_zh`.
     Two steps: the first is a *preprocessor* that unwraps the upstream
     one-record-per-list shape and maps 26 zh event-type spellings onto en's canonical 59.
     **`--keep-classification-only` is load-bearing** — without it 17,013 of 36,729
     documents are dropped *without error*, and the corpus simply arrives smaller.
   - `merge_turkish_event.py` → `turkish_event`, the deterministic join of the two bought
     annotation passes (type + per-type role spans).
   - `unify_docee_menus.py` **last**, because it reads all three: the arms present 59 en /
     58 zh / 60 tr menus, and labels are an INPUT at inference, so a model whose English
     menu lacks `none` cannot answer it.
4. slices — `build_scaling_mix.py` → `data/scaling/`, `build_joint_scaling_mix.py` → `data/scaling_joint/`
5. mixes and replay — `build_warmstart_mix.py`, `build_137k_replay.py`,
   `build_turkish_dose_mix.py` (`mix_natural`, `tr_dose*`), `build_loc_control.py`,
   `build_zh_multitask_mix.py`, `build_casualty_multilingual.py` (`casualty_ml`)
6. `check_leakage.py --config <yaml>` before any of it reaches a run

**Order dependence here has already bitten once.** `merge_turkish_event` derives its menu
from `data/docee.train.jsonl`. Once `unify_docee_menus` rewrote that menu to the union —
which contains `none` — re-running the merge appended `none` to a list that already had
it: 61 entries, 60 unique. Nothing downstream errors on a duplicated label; the model is
just shown it twice. Fixed by taking a set union, but the lesson generalises: any step that
reads a corpus it also runs after is not idempotent until you prove it is.

**`stamp_record_metadata.py` is the other REPAIR tool, and the defect it fixes is
invisible.** A structure schema with no `record_metadata` is VALID and silently
undecodable on the boundary path: the record head cannot decode it, the rows train
nothing, and nothing errors. They still appear in every composition print as structure
supervision. Measured 2026-09-06 across `data/`: **60,948 structure records reach a
BOUNDARY config and supply none** — `mix_natural` 28,736 (11 configs, the whole
`warmstart-natural-*` family), `warmstart_mix` 28,718, plus the three synthetic sets that
`warmstart-137k-realsynth-replay30` consumes.

The root cause is upstream, not in the mixes: `casualty_multi_loc` carries the field on
**0 of 29,324** rows, and `build_warmstart_mix.py` passes structures through untouched —
so *rebuilding a mix does not fix it*. Repair the corpus in place instead; that also keeps
composition and split membership identical, so runs before and after stay comparable on
everything except the defect.

The `casualty_*` family is span-only and NOT exposed — the span path does not need the
field. This bites exactly when a span-era corpus is reused on the boundary path.

**`interleave_splits.py` is a REPAIR tool, not a pipeline step.** It rewrites a corpus
whose splits were written in per-source blocks — `build_casualty_multilingual` accumulated
per language and wrote in accumulation order, giving blockiness 0.398 against gate3's
0.007. That builder now shuffles before writing, so a fresh build never needs it. Training
never saw the defect (the samplers shuffle); *measurement* did, and a prefix read of a
blocked file returned 89.5% English for a corpus that is 32.9%. **Any prefix-based
measurement of a blocked file is meaningless.**

**Restoring by basename alone is unsafe and the tool refuses to.**
`data/scaling_joint/chfinann.val.jsonl` is a 150-record slice while `whr778/chfinann`
holds the 3,204-record val under that same name. Subdirectories resolve through
`jsonl_dirs` in `dataset_registry.yaml`; an unregistered one refuses rather than fetching
the parent's file. Parent repos also still carry stale copies of the slices at their root
— `whr778/docfee` serves a `docfee.j100k.test.jsonl` with 1,983 Chinese labels — so slice
files are only ever taken from the directory mirror.

### 3b. Convert

Converters live in `tools/data/` and all share the same split flags. See
[`tools/data/README.md`](../data/README.md) for the full corpus list and licences.

```bash
uv run python tools/data/convert_nuner.py --split full --out data/nuner_full.jsonl
uv run python tools/data/convert_text2json.py --emit structures --out data/text2json.jsonl
```

Each writes `<base>.train.jsonl`, `.val.jsonl`, `.test.jsonl` (default 80/10/10, seed 42).

**Splits are grouped by document.** `SplitWriter` routes on a normalized hash of
`record["input"]`, so a source that emits one document several times — text2json emits one
document up to 10 times with 8 different extraction schemas — keeps all its rows in one
split. This is the default and you should not turn it off; `group=None` restores the old
per-row routing and exists only as an escape hatch.

That default is recent, and the corpora predating it leaked badly: text2json's val was
**99.0%** contained in its train, gliclass_logic 38.3%, knowledgator_gliner 27.1%,
events_biotech 21.6%, klue_re 17.3%. **Regenerate a corpus before trusting its eval.**

### 3b-2. Buying annotation: select candidates, then submit

Adding a language means buying labels. The cost is per DOCUMENT and the value is per
POSITIVE, so **the filter's precision is the price** — see
[`tools/data/notes/ANNOTATION_ECONOMICS.md`](../data/notes/ANNOTATION_ECONOMICS.md) for
the full method and the measured table.

**Step 1 — build the candidate pool.** Never submit a raw corpus. Only the *ambiguous*
region is worth paying for: text with no casualty cue is a free negative and must never
reach the API.

```bash
# Turkish: 18 of 31 parquet shards, chosen for outlet spread
uv run python tools/data/build_turkish_pool.py \
  --out /Volumes/Development/data/turkish_pool.jsonl \
  --exclude data/turkish_gate/gate_ann_tr_heldout_full.jsonl   # never re-buy what you own

# Simplified Chinese: streams shaowenchen/news_zh, filters cue + script
uv run python tools/data/build_chinese_candidates.py --limit 5000
```

Three things every candidate builder must do, each of which has cost real money here:

- **Cue-filter.** The cue selects what gets *adjudicated*; the adjudication, not the
  regex, assigns the label. Keep it broad — a narrow cue pre-judges the cases you are
  paying to resolve.
- **Exclude what you already own**, by normalised group key. An eval document that
  re-enters the training pool is the cross-set contamination the split rule forbids.
- **Filter script/language explicitly**, rather than assuming. `news_zh` is 93.93%
  Simplified and 0.03% Traditional; that 0.03% would still train characters the
  deployment never sees.

**Step 2 — price it before you buy.** Measure purity on a labelled sample of the POOL,
not of a similar corpus:

```bash
uv run python tools/data/gate_purity_curve.py --model whr778/gliner2-gate2-mmbert-tr
```

This exists because the first Turkish estimate was wrong by 3x: it used a base rate from a
different source (42.3% vs the real 25.1%) and an *assumed* gate purity of 75% that
measured 37.3%. Composing a free regex with the model gate reached 78.8% purity — better
than either alone, and it halves what the model must score.

**Step 3 — submit as a batch.** Always `--batch` (50% cheaper). Two annotators:

```bash
# stage-0 gate labels: current_toll / historical_toll / exposure_only / no_toll
uv run python tools/data/annotate_gate.py --batch \
  --corpora data/chinese_gate/zh_candidates.jsonl \
  --cue "$(uv run python -c 'import sys;sys.path.insert(0,"tools/data");from build_chinese_candidates import CUE;print(CUE.pattern)')" \
  --out data/chinese_gate/zh_gate_sample

# stage-2 field-level records: location / dead / injured / missing
uv run python tools/data/annotate_casualty.py --batch \
  --corpora data/turkish_gate/cas_candidates_top38k.jsonl \
  --out data/turkish_gate/cas_ann_tr
```

**RECORD THE BATCH ID IMMEDIATELY**, in
[`tools/data/notes/TURKISH_BATCHES.md`](../data/notes/TURKISH_BATCHES.md). A killed poller
does not lose the money — the batch completes server-side — but only if the id survives:

```bash
uv run python tools/data/annotate_casualty.py --fetch-batch msgbatch_... --out <same-out>
```

Resubmitting pays twice for identical output. `data/` is gitignored, so an id written
there is not durable; commit it under `tools/`.

**Step 4 — verify before training.** `annotate_casualty.py` enforces the two contracts
that make a record trainable and prints the drop rate: values must be VERBATIM substrings
(the boundary head locates fields as spans, so a paraphrase trains nothing and reports no
error) and counts must be bare numerals keeping the source's own scale words, so Turkish
`29 bin 313` survives. Then check split hygiene against everything you already own —
0 overlap, 0 duplicates — before the data reaches a config.

### 3c. Prove it

```bash
# every corpus: within-split duplicates, cross-corpus overlap
uv run python tools/data/check_leakage.py --pattern 'data/*.jsonl'

# the real gate: does THIS config's aggregated train/val/test overlap?
uv run python tools/data/check_leakage.py --config tools/train/config/base/joint-boundary-mmbert-137k.yaml
```

The `--config` form is the one that matters and it exits non-zero on contamination. Checking
corpora one at a time is not sufficient: a training mix pools many corpora, and corpus A's
train can hold a document sitting in corpus B's test — neither file overlaps itself, yet the
blind test is contaminated. The report attributes every overlap to the file pair responsible.

### 3c-2. `train_only`: a treatment corpus must not move the test set

An A/B arm that adds a corpus adds that corpus's TEST split too, and then the two arms are
scored on different denominators. That is not a comparison, and `compare_runs.py` refuses it.

```yaml
data:
  train_only: [cmnee_roles_ner]   # contributes to TRAIN and to nothing else
```

The log says so per corpus: `[data] cmnee_roles_ner is train_only; it contributes nothing to
test.` This went unnoticed through two runs -- supports of 79,912 against 96,306 -- and the
entity row of that comparison was void.

### 3d. The trainer gates it anyway

`tools/train/train.py` runs the same check before a single step and repairs it:

```
[split hygiene] REPAIRED
    train    135087 records  (dropped 1093 exact duplicate(s))
    val        5818 records  (dropped 26 exact duplicate(s))
    test      15371 records  (dropped 115 exact duplicate(s))
    removed 21 document(s) from train: also present in test
    removed 746 document(s) from train: also present in val
    removed 22 document(s) from val: also present in test
```

Two rules, and conflating them destroys real supervision:

- **within** a split, only an exact repeat — same text **and** same target — is dropped;
- **across** splits, any shared **text** is contamination whatever the targets say.

**Test is authoritative and never modified.** Val yields to test, train yields to both, so
removal always comes out of the lower-priority split and the blind set stays exactly what
the corpus declared.

`training.split_hygiene:` selects `drop` (default), `raise`, `warn` or `off`. Use `warn` to
reproduce a pre-gate run unchanged.

---

### 3d-2. Structures: two fields decide whether they train at all

A structure that looks like supervision and supplies none is this project's most expensive
silent failure — 60,948 rows across 13 models — so both checks below run before a mix is
trusted.

**`record_metadata` is REQUIRED and its absence is silent.** The boundary record head
decodes a structure only when `compile_record_specs` receives
`{name: {"mode": ..., "anchor": ...}}`. Without it the call returns `{}`: no spec, nothing
decodes, no error from the loader, none from the trainer, and the rows still count as
supervision in every composition print. The `structure` metric then reads exactly 0.0000
while looking like a model problem.

```bash
# the standing check -- STRUCT flags any structure with no record_metadata
uv run python tools/data/audit_corpora.py

# repair a corpus in place (anchor from the INTERSECTION of each structure's instances)
uv run python tools/data/stamp_record_metadata.py data/<corpus> --dry-run
```

Producers must stamp at the source: `tools/data/synthetic/validate.py` does,
`convert_text2json`, `annotate_casualty` and `annotate_multitask` do. A converter that
emits `json_structures` without it reproduces the defect in every corpus it writes.

**`dtype` decides CARDINALITY, which reaches further than output shape.** `dtype: str`
compiles `OPTIONAL_ONE` (scalar), anything else `ZERO_OR_MORE` (list), and an anchor is
always `REQUIRED_ONE`. That one flag selects the training loss (`_scalar_field_nll`, a
softmax over candidates plus `ABSENT`, against `_list_field_bce`), the occurrence policy,
the joint beam's utility and its exclusivity slot, and the emitted shape. A run prints what
it actually compiled, once:

```
[records] compiled 6 field spec(s): 6 scalar, 0 list; 2 of 2 schema(s) declared field dtypes
```

**Read that line before reading any structure metric.** It exists because a fix to this
exact path was tested, deployed and measured on a GPU while never executing — the schema
carrier was dropped a layer above — and its execution had to be inferred from the numbers
it was supposed to move. *(`BOUNDARY_ARCHITECTURE.md` §6, §13 item 10.)*

**Corpora declare mode and anchor, never per-field cardinality**, so on the training path a
`dtype: str` field is still supervised as a list. Changing that moves every model's
structure numbers and is a decision with an A/B in front of it, not a patch. *(`TODO.md`.)*

### 3d-3. The annotation contract, when a model does the labelling

`tools/data/annotation/GUIDELINES.md` **is** the prompt, not a description of it —
`annotation/rules("json_only", "verbatim", ...)` injects the bytes between its markers
verbatim, so reviewing that file is reviewing what the annotator was sent. A rule earns its
place there by being needed by two or more annotators, or by guarding a failure actually
observed.

**`uncertain_types` and `uncertain_labels` are FIELDS, never labels, and that distinction is
the whole design.** An annotator that cannot record doubt must resolve it, and all three
ways of resolving it inject *systematic* bias: a catch-all builds a sink with no semantic
centre, a guess is deterministic (median type purity on repeated surfaces is 100% — an LLM
applies the same prior every time, it does not flip a coin), and an omission is not neutral
because `mint_entity_negatives` converts roughly one absent type in nine into an explicit
"not present". Naming a type as uncertain suppresses that false negative and is then
**dropped** — an abstain that is routed, not trained. A trained `Uncertain` class would
rebuild the sink the field exists to avoid.

Both generation paths ask for them in the same words, enforced by a test: the block lived
only in the annotate prompt for a day, which silently made any one-call-vs-two-stage
comparison a two-treatment experiment. *(`LABEL_SPACE_COLLAPSE.md`.)*

## 3d. Gold that never reaches the model, and the false negatives it manufactures

A mention is supervision only if its surface aligns to the **tokenized** text. The training
path is `word_splitter(text, lower=True)` -> `_tokenize_text(surface)` -> `_find_sublist`.
A miss decodes to `(-1, -1)` and is skipped: no error, no counter in the run log.

**`surface in text` is NOT that test, and it is the test most converters use.** On docee the
substring check says 100.00% and the real path says 99.19%. `convert_docee.py` guards with
`if surface not in text: continue`, so `'ood services'` passes at build time (it IS inside
`"...food services..."`) and fails at train time. Tighten new converters to a word-boundary
or token-alignment check, not a substring one.

```bash
# how much gold never aligns, split by what would fix it; --fail-over gates a launch
uv run python tools/data/measure_surface_alignment.py --checkpoint <ckpt> \
    --config tools/train/config/base/eb17-best.yaml --fail-over 2.0
```

Measured across the eb17 mix: **1.34% of gold surfaces never align** (2,277 of 170,533).
Worst `bio_ner_relations` **4.77%**, `paraloq_json` 3.31%, `chfinann` 3.03%, `biored` 2.56%,
`text2json` 2.40%; clean `scierc` 0.00%, `cmnee_ner` 0.02%, `duee_ner` 0.06%,
`turkish_event` 0.13% (the repaired corpus).

The split is by **what would fix it**, because three of the four are not "repair the gold":

| category | share | what it is | action |
|---|---:|---|---|
| `EXTENDABLE` | 8.2% | truncated span -- `'ood services'` -> `'food services'` | repairable |
| `SUBTOKEN` | 24.7% | inside a longer word -- `'artist'` -> `'artists'`, `'66'` -> `'66th'` | **never repair** |
| `RUNON` | 29.4% | no word boundary there: CJK, concatenated tables, a missing space in the source | no repair |
| `TOKENIZATION` | 37.7% | clean boundaries, splitter disagrees | splitter question |
| `ABSTRACTIVE` | 0 | nothing is inferred-only | — |

**Repair on WORDHOOD, never on edit distance.** `'ood'->'food'` and `'artist'->'artists'`
are both a single edit; only the first is safe, because `'ood'` is not a word and no
annotator meant it. Extending `'artist'` changes the referent -- the same trap as biored's
`'mannose'` inside `'mannose-binding'`, a chemical inside a binding property.

**Where does the truncation come from? Not from us, and not from our offsets.** Traced to
source: DocEE's own annotations are self-consistent -- `mention["text"] == body[start:end]`
for **45,553 of 45,553** -- and the truncated surfaces (`'ood services'`, `'New Delh'`,
`'he child’s skeleton'`) appear **verbatim in the raw file**. So DocEE's annotation tool
recorded `start+1`, and its text field faithfully records the wrong offset. Our converter
copied it correctly. The signature is a tool bug, not an annotator: **84.2% of repairable
cases need exactly ONE character** (112 of 133), split trailing 54.9% / leading 44.4%, and
it reproduces across corpora with different annotators (casie 21/21 at +1, biored 2/2,
docee 82.4%). *(The classifier caps expansion at 4 characters, so that distribution is
truncated by construction.)*

**Why this is not merely lost supervision -- it is WRONG supervision.** The mention is
skipped but the label's QUERY survives, so the label is still offered with nothing to
find. Measured over 46,122 label queries: **1.41% ORPHANED** (the unaligned surface was the
label's only one, so it trains as ABSENT while the entity is in the text) and 1.17%
PARTIAL. Worst `chfinann` 1.98%, cleanest `casie` 0.07%. Since nothing is abstractive,
every one of those is a false negative.

So there are three actions, and the third is usually right:

1. **repair** where the fragment is not a word (`EXTENDABLE`);
2. **suppress the query** where it is -- `suppress_orphaned_queries: true` drops a label
   from that document's menu when every one of its surfaces fails to align, teaching
   nothing instead of teaching a falsehood. ENTITIES ONLY and deliberately: dropping a
   structure field or event role removes an anchor's field query, which is the
   `record 'record' declares anchor 'type' but no matching field query` abort. An
   INTENTIONALLY injected negative is an EMPTY gold list and is never suppressed;
3. **never assert absence** for a surface you know is in the text.

> `partial_annotation` does NOT do this. It is read only by `build_negative_pools.py`, to
> refuse a corpus as a SOURCE of negatives; the trainer never reads it, so declaring it
> protects nothing at training time.

## 3e. One label space, shared by a base and everything warm-started from it

A label is an INPUT to GLiNER2 at inference, so two spellings of one concept are two
different queries. `CompanyName` (chfinann) and `Company Name` (docfee) are one field of
one taxonomy written twice, and a model warm-started from a base that learned the first
will be asked for the second.

Unify in the CONFIG, never by rewriting corpora:

```yaml
labels_file: labels/unified.yaml     # resolved relative to the config
```

`tools/train/config/labels/unified.yaml` is GENERATED. Regenerate after any data change:

```bash
uv run python tools/train/build_label_maps.py <configs and/or jsonl...> \
    --canonical tools/train/config/base/joint-boundary-mmbert-137k.yaml \
    --out tools/train/config/labels/unified.yaml
```

`--canonical` names the corpora whose spellings WIN, and it is not optional for a base
with downstream models: without it, cc_news_haiku45's 427,160 lowercase `location`
outvoted the base and flipped the canonical spelling to one the base never learned.

**Five categories**, each with `rollup` / `separator` / `map`: `entities`, `relations`,
`events` (types AND argument roles), `classifications` (menu AND answers), and
`structures` -- json_structures names AND field names, carrying `record_metadata` keys and
`anchor` with the rename. Without the last one the EKF surface was the only label surface
with no lever, and a missed `anchor` decodes to `{}` in silence.

### Four ways this goes wrong quietly

- **An EMPTY inline `labels:` block OVERRIDES `labels_file`.** 21 of the 27 warm-started
  configs carried `{rollup: false, map: {}}`; wiring the file without deleting the block
  is a no-op that looks done. `tests/test_train_configs.py` pins that every config
  warm-started from the base resolves the SAME maps.
- **The map must be CLOSED.** It is applied ONCE, so `LOC: Location` beside
  `Location: location` leaves both spellings alive. `build_label_maps` refuses to emit a
  map whose target is itself a key.
- **Roll-up runs BEFORE the map**, so a map key containing the separator can never fire.
  Pinned by a test.
- **A missing input is refused, not skipped.** The map has twice been built from fewer
  corpora than intended -- once because zsh does not word-split an unquoted `$VAR`, once
  because a file list did not survive a reboot -- and both times it looked like a clean
  run while silently dropping a corpus.

### What must NOT be merged

Prove two labels mean the same thing by reading the surfaces they tag. Known keeps:
`GPE` != `Location` (Thailand vs the Indian Ocean), `NORP` != `Organization`
(nationalities), `FAC` != `Location` (buildings), redocred's `TIME` holds dates, and
docee's `Target` (who an attack hit) != bio_ner_relations' `target` (a kinase substrate).
Only TAXONOMY corpora may drive the map: `mix_natural` is 58% placeholder labels
(`e_0` x30,034) and `zh_multitask` is 70% singletons.

---

## 4. The boundary recipe

Two stages. Train a base on a large mixed corpus, then warm-start the downstream from it.

### Stage 1 — the base

```bash
uv run torchrun --standalone --nproc_per_node=2 tools/train/train.py \
  --config tools/train/config/base/joint-boundary-mmbert-137k.yaml
```

`batch_size` is **per GPU** and accumulation is halved so the effective batch stays 32 on one
GPU or two. Moving to a single GPU without restoring accumulation silently halves your batch.

The curve `{10k, 40k, 100k, 137k}` exists because base training volume is the variable under
test — see [`JOINT_IE_SCALING.md`](../events_working_papers/JOINT_IE_SCALING.md) §4.

### Stage 2 — warm-start the downstream

```bash
uv run torchrun --standalone --nproc_per_node=2 tools/train/train.py \
  --config tools/train/config/base/joint-boundary-rams-137k.yaml
```

`model.pretrained` points at `./out/joint-boundary-mmbert-137k/best` and `architecture:
boundary` is checked against the checkpoint — warm-starting a span checkpoint raises rather
than silently training the wrong architecture.

**Warm-starting forgets.** Training only on the added task destroys the ones you are not
training: the casualty fine-tune used a narrow homogeneous schema with zero replay and
afterwards returned a digit when asked for a `location`. Mix 5–10% of the original
distribution back in — `build_warmstart_mix.py` samples replay across **both** old task
families, because taking only events preserves one head and starves the other.

### LoRA on a frozen checkpoint

`training.use_lora: true` freezes the loaded checkpoint and trains adapters. Every trainable
tensor uses `task_lr`. `encoder_lr` is stored and unused. The log says which one is live:

```
Optimizer: LoRA params only = 144, LR=0.0005
LoRA setup complete: 636,864 trainable / 318,634,585 total (0.20%)
```

That second line is the CMNEE adapter on `whr778/gliner2-eb23a` (`lora_r: 16`,
`lora_alpha: 32`, dropout 0), logged 2026-11-16. The worked config is
`tools/train/config/ab/cmnee-lora-eb23a.yaml`.

```bash
uv run python tools/train/train.py --config tools/train/config/ab/cmnee-lora-eb23a.yaml
```

The default `lora_target_modules` is `encoder`, `span_rep`, `classifier`, `count_embed`,
`count_pred`. On a boundary model that adapts the encoder linears and `classifier`, and
leaves `boundary_head` and `record_decoder` frozen. Name those modules. Aliases:
`extractive_head` is `boundary_head` on a boundary model, `record_head` is
`record_decoder`, `relation_head` is `relation_scorer`, `classification_head` is
`classifier`, `all_task_heads` is every task module the architecture built.
`encoder.query`, `encoder.key`, `encoder.value`, and `encoder.dense` narrow the encoder.

`save_adapter_only: true` (the default) writes `adapter_config.json`,
`adapter_model.safetensors`, and the extractor `config.json` (`default_schema`, `label_map`,
`inference_defaults`). It does not write the base weights.
`training.default_schema_mode` controls what `default_schema` is saved into `config.json`:
- `dataset` (default): only the target dataset's menu (excludes `replay_*` / `data.replay_corpora`
  and drops `partial_annotation` dimensions that have zero gold in `val`).
- `train`: literal union over every record in `train_data`.
- `union_base`: unions the loaded base model's `default_schema` with `train_data`.

`eval.model_schema` (`auto` default, or `true` / `false`) scores the blind test (and `eval.py --model-schema`)
offering `config.json` `default_schema` on every record, including empty-gold records, and
renders the **`Blind test (--model-schema)`** table on `MODEL_CARD.md`.
`base_model_name_or_path` in the adapter file is the checkpoint the run loaded.
`AutoExtractor.from_pretrained` on that directory loads the base, then the adapter. A
directory that also contains `model.safetensors` is a full checkpoint and loads as one.
The same directory is what `tools/infer.py --model` takes; see `INFER.md`.

The progress-bar `loss` is not the `[losses] total_loss`. The bar sums the full
micro-batch loss (span, classification, record, relation, coreference) across the
accumulation window and divides by `logging_steps`. With accumulation 4 and
`logging_steps: 20` it is about four times the mean micro-batch loss. `[losses]
total_loss` is the span part of the last micro-batch only. `record_field_loss` on that
line is the argument term. The from-scratch "starts near 500" note in §11 does not
apply to an adapter on a trained base.

Score the adapter against the base on the same val and test files. eb23a's mixed-val
event_argument F1 is a different set. The first CMNEE adapter (2026-11-15) trained and
then failed to publish: `from_pretrained` joined a missing `config.json` and treated
that path as a Hub repo id. Current checkouts write the extractor `config.json` beside
the adapter and load a directory that has `adapter_config.json` and no full weights.

### The current bases (2026-10 to 2026-11) and the runbook fixes that bit a run

The 137k joint configs above are the recipe's origin; the bases trained since are in
[`MODEL_LINEAGE.md`](../events_working_papers/MODEL_LINEAGE.md) Stage 6 and
[`PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`](../events_working_papers/PAPER_3_DOCUMENT_EVENTS_AND_COREF.md).
As of 2026-11-05:
- **eb21** (`base/eb21.yaml`, Hub `whr778/gliner2-eb21`): first base with `record_link_mode: junction`, `record_coreferent_ownership: true`, `record_coref_link: true`, and `entity_coref_link: true`.
- **eb22c / eb22d** (`base/eb22d.yaml`, Hub `whr778/gliner2-eb22d-trace-epoch`): added `boundary_marginal_loss: bce` and `coref_link_distance: mlp` (width 64) after the `EB22C_SCORE_LEVEL_AUTOPSY.md` diagnosis.
- **eb22e** (`base/eb22e.yaml`, Hub `whr778/gliner2-eb22e-epoch`): added `span_residual_zero_init: true` and `enable_rotary_endpoints: false`.
- **eb22f** (`base/eb22f.yaml`, Hub `whr778/gliner2-eb22f-epoch`): fixed `_list_field_bce` $(1+K)$ gradient dilution (split positive/hard-negative mean), withheld unresolved gold roles, masked overlapping candidates on partial matches, added `record_drop_anchor_field_loss: true`, and stored assignment probability as field confidence in `engine.py`.
- **eb22g** (`base/eb22g.yaml`, Hub `whr778/gliner2-eb22g`, 5-epoch base run): added `pair_split_reduction: true`, `hard_negative_keep_all_when_absent: false`, `remove_events_prob: 0.0`, and occurrence/coreferent target grouping (`RecordFieldTarget.values`), solving the 7,700× absent-query positive-gradient dilution in `candidate_pair_loss`.

Six runbook and trainer fixes from the `eb22c`–`eb22g` era, each of which had silently changed a run:

- **DDP never averaged gradients** (`0b21629`, upstream PR #199): upstream's `static_graph` DDP saw the output
  dataclass as a leaf, so ranks drifted apart. Plain DDP with the dataclass registered;
  `tools/lambda/ddp_sync_probe.sh` and the in-run `[ddp-sync]` checksum gate verify all 33 module groups match across ranks at every eval.
- **Warm-start resume restored Adam moments to the wrong parameters** (`21088c7`): the optimizer
  state was loaded positionally against late-registered link modules. Restored by name now;
  checkpoints written before the fix resume weights-only.
- **Unused `shared_pool_*` parameters under `candidate_pool: per_query`** (`8d9f6f8`): `_sync_candidate_pool_grad` freezes the 70 `shared_pool_*` tensors when `candidate_pool: per_query` so AdamW and DDP only register live parameters (`[optim] encoder_lr 2.0e-05: 164 tensors | task_lr 5.0e-04: 100 tensors`).
- **Standalone `evaluate_config` (`eval.py`) vs `train.py` split hygiene** (`0607b29`): `evaluate_config` now routes through `_eval_split_records`, excluding `data.train_only` corpora and running `check_and_clean(None, val, test)` so standalone evaluation and in-run evaluation score the exact same 19,286 val and 20,602 test records.
- **Resuming a run**: `training.checkpoint_restart: last|highest` picks a `checkpoint-*` dir
  carrying `training_state.pt` in `output_dir`; on Lambda `RESUME_FROM=<repo>:<checkpoint>` on
  `trace_launch.sh` fetches it through `fetch_resume_checkpoint.sh`, which refuses unless the
  run can use it, and the job is killed if it steps without printing `Resumed at epoch`.
- **H100 cuDNN SDPA recompiles per sequence length** (1.2-1.5 s each; eb22c ran at 2.9
  samples/s with the GPU 2% busy). The trainer now disables the cuDNN SDPA backend.

### What the `eb22g` boundary config encodes, and why

| Setting | Reason |
|---|---|
| `event_records: true`, `candidate_pool: per_query` | Individuates event instances by trigger anchor span (`record_instance_queries = 32`); `per_query` preserves 2.4× higher span reachability at 4096 tokens than `shared`. |
| `record_link_mode: junction`, `record_link_column_weight: 0.3` | Role-gated bilinear + relative-geometry trigger×argument join and contrastive column loss (`JUNCTION_LAYER_SPEC.md`). |
| `record_coreferent_ownership: true`, `record_coref_link: true`, `coref_link_distance: mlp` (64) | Every coreferent trigger mention owns its event's arguments; `TriggerLink` scores trigger pairs for validation-calibrated cluster merging (`COREFERENT_LINK_SPEC.md`). |
| `pair_split_reduction: true`, `hard_negative_keep_all_when_absent: false` | Prevents absent queries (`~85–90%` of queries under `k=20` negative sampling) from diluting positive `candidate_pair_loss` gradients by 7,700× (`PAPER_3_DOCUMENT_EVENTS_AND_COREF.md` §5.3). |
| `record_role_hard_negatives: 8`, `record_drop_anchor_field_loss: true` | Splits positive and hard-negative BCE means in `_list_field_bce`, withholds unresolved gold roles, and drops the trigger anchor self-row from `record_field_loss`. |
| `span_residual_zero_init: true`, `enable_rotary_endpoints: false` | Starts post-`eb21` span residual terms at zero so initial span logits equal the clean `eb21` pair logit. |
| `bf16: true` + FlashAttention 2 | On mmBERT, **sdpa + bf16 produces NaN** (reproduced on 1×H100 at step 15). FA2 is also 11× faster. |
| `metric_for_best: eval_overall_strict_head_min_f1`, `metric_sweep: true` | Selects checkpoints by the weakest primitive head across the swept threshold grid (`[0.1, 0.3, 0.5, 0.7, 0.9]`). |

### Overrides on the `pretrained` path

`model.boundary_head:` keys are merged into the loaded checkpoint's settings and
`boundary_settings` is rebuilt — **including the head's own reference**, which is a separate
object built in `BoundaryHead.__init__`. Rebuilding only `model.boundary_settings` left every
knob the head reads through `self.settings` pinned at its checkpoint value, which produced a
treatment arm identical to its control.

**Some values are COPIED at construction and a fresh settings object does not move them.**
Three so far: `hard_negatives_per_positive`, `minimum_hard_negatives`, and
`use_inside_evidence` — the last of which is copied into *two* places, the head and the pair
scorer it is passed to, and **both** are what the forward pass reads. Measured on
`fastino/gliner2.5-multi-v1`: overriding it to `false` left config and settings at `false`
and both readers at `true`. An arm identical to its control, reported as applied. Each is
re-copied explicitly; if you add a knob the head caches, add it there too.

**Structural keys raise instead of being applied**, because the modules they size are
already built. There are 26, and the set is a verified **superset** of what
`from_pretrained` itself refuses to load — whatever the loader won't load, the trainer
won't save.

Refusing is not merely conservative; unguarded is *worse than an error*. The override still
lands on `model.config` and is **saved**, so the run trains the checkpoint's architecture
while writing a config describing a different one, and the *next* `from_pretrained` dies on
a state-dict mismatch. **It poisons the checkpoint, not the run.**

Whether a key is structural is a measurement, not a judgement: build the model twice and
diff the `state_dict`. Diff the **keys** to catch flags that add or remove tensors
(`enable_records` moves 24), and diff the **shapes** to catch flags that resize an
always-built module — `enable_rotary_endpoints`, `record_dim` and `record_instance_queries`
are invisible to a key diff and were missed by the first audit because of it.

---

## 5. Loss balance: measure before you tune

The boundary loss decomposes by **mechanism** (start / end / pair / inside / soft-IoU /
rerank / proposal / abstention / count), not by task. Every task's supervision is comingled
into one scalar, so "is the event signal too small?" is not answerable by reading the loss.

### 5a. Look at where the gradient actually goes

```bash
uv run python tools/train/probe_task_losses.py \
  --config tools/train/config/warmstart/warmstart-natural.yaml \
  --checkpoint out/.../final --batches 100 --gold-injection 0.25
```

It runs the **training** path — train mode, the training collator, the scheduled gold
injection — and splits every query-typed term into per-task contributions that sum back to
the scalar the optimizer sees (reconciliation is reported; expect ~1e-7).

Measured on a converged warm-start checkpoint:

| task | share of the training gradient |
|---|--:|
| entities | 77.2% |
| json_structures | 11.5% |
| **events** | **6.6%** |
| relations | 2.5% |

Entities dominate. That is the imbalance, and it is not visible without the buckets.

### 5b. Three levers, and their reach

```yaml
model:
  boundary_head:
    task_loss_weights:        {entities: 1.0, relations: 1.0, events: 2.0, json_structures: 1.0}
    task_loss_weight_scope:   all      # "span" (default) | "all"
    task_pos_weights:         {events: 8.0}
    report_task_losses:       true     # diagnostic only, no gradient effect
```

- **`task_loss_weights`** scales a task's whole term — magnitude only.
- **`task_loss_weight_scope`** decides what that reaches. `span` (default) is start/end/pair
  = **18.5%** of the loss; `all` adds inside, soft-IoU, rerank, proposal, abstention and
  count for **94.3%**. A dose sweep at `span` reach was null on every metric precisely
  because `w=4` moved events from 6.6% to 10.6% of the gradient while three quarters of it
  sat untouched.
- **`task_pos_weights`** scales **positives against negatives inside** a task's queries —
  direction, not magnitude. Applies to start/end/pair/inside. Not soft-IoU (fractional
  targets, so "the positive term" is undefined) and **ignored** by the
  `asymmetric_focal` marginal path, which never calls `_safe_bce`.

Dose a `pos_weight` from the measurement, not a hunch: `k` multiplies a task's contribution
by `(k*pos + neg) / (pos + neg)`, and the probe prints `pos` and `neg`. The regime matters —
at **initialization** the event positive fraction is 0.052 (balance at `k≈18`), but at
convergence it is 0.562, where `k>1` does not correct an imbalance so much as create the
opposite one.

**Defaults are exactly inert.** An all-ones weight map takes the original code path, not a
numerically-equivalent one, so an arm-to-arm difference is the treatment and not the
plumbing.

---

## 5c. Ranking-loss levers: label negatives and the typed margin (2026-09)

Three switches reach the LISTWISE losses. All default off. None of them were documented here
before, and the first one cost a 16-hour A/B by being silently inert.

### The switches

```yaml
data:
  negative_pools: labels/negative_pools.json   # built by tools/data/build_negative_pools.py
  negative_labels_per_dim: {entities: 1, events: 1}
  negative_label_seed: 42

model:
  absent_negatives_in_denominator: true   # pool absent-label queries into the listwise denominator
  role_type_map: labels/role_types.yaml   # built by tools/data/build_role_type_map.py
  typed_margin_proposal_k: 0.0            # +k*sd on type-incompatible candidates, proposal path
  typed_margin_rerank_k: 0.0              # same, rerank path
```

`negative_*` INJECTS labels the document does not have, so the model learns to decline. It is
a PRECISION intervention, which is why it is structurally invisible under a gold menu -- score
it with `--full-menu` or do not score it (see METRICS.md).

`absent_negatives_in_denominator` is a different mechanism with a similar name: it pools those
absent-label queries into the listwise denominator, per task, so they compete for rank rather
than only for presence.

`typed_margin_*` adds `k * sd` to candidates whose entity type the role-type map disallows,
making the gold filler out-score them by that much more. **Gold is never penalised** -- 4.0% of
gold arguments carry a type the map disallows.

### THE GATE: a configured injector that never arrives now stops the run

`negatives=` was passed at exactly ONE of the two dataset branches in `_prepare_data` from
`f89ebfd` (2026-09-16) to `78dd190` (2026-09-19). Every config with `sliding_window: true` --
which is most of them -- declared negatives and trained without them. It cost a 16-hour A/B
and put an inert treatment arm into a published verdict.

Why it hid: `label negatives ON: {...}` is logged by the LOADER when the pools file is read,
and is true whether or not the dataset ever receives the injector. That was the line everyone
checked. `ExtractorTrainer._wired` now refuses to start:

```
[negatives] configured (negative_pools + negative_labels_per_dim) but the training dataset
carries NO injector -- the run would train without them. Refusing to start.
```

**The lesson generalises past negatives:** three features in this programme were added to one
call site of two. Grep for the second branch before believing a feature is wired.

### Calibrating `k`, and checking whether it can do anything at all

The margin's effect on the loss has a closed form:

```
p_gold' / p_gold  =  1 / (1 + (e^d - 1) * w_S)      w_S = probability mass on disallowed candidates
```

**The logit sd does not appear.** `k * sd` sets the UNITS of `k`; what decides whether the
margin does anything is `w_S`, and `w_S` depends on where disallowed candidates sit in the
score order. Measure both before spending:

```bash
# per-corpus logit scale, EMA-stabilised CV, implied k, mixed-stream dose, clamp sweep
PYTHONHASHSEED=0 uv run python tools/train/measure_logit_scale.py     --checkpoint <ckpt> --corpora data/cmnee_typed data/scierc --batches 8

# the ceiling: how much mass the margin could move at all
PYTHONHASHSEED=0 uv run python tools/train/measure_margin_ceiling.py     --checkpoint <ckpt> --corpora data/cmnee_typed data/scierc --split val
```

Measured on the eb16 event base, held-out val, 3 seeds: if disallowed fillers are TOP
competitors the margin moves gold 18.1-19.5% on cmnee but **0.0% on casie in every seed**; if
they are randomly placed it never exceeds 1.1% anywhere. So the intervention is conditional,
and the condition is not yet measurable -- `typed_margin_mask` is still a placeholder.

**Reproducibility is not free here.** Seed torch, Python's `random` (the processor uses it) AND
`PYTHONHASHSEED` (label order derives from sets, so the query COUNT moves without it). Dropout
must stay ON: in eval mode the proposal loss is never called at all.

### Scale is a familiarity signal

Base-encoder masked pseudo-perplexity rank-predicts the rerank logit sd perfectly across four
cells (Spearman rho = -1.000, n=4). Language alone predicts nothing -- Chinese finance is the
most familiar cell measured and English biomedical the least. `tools/train/measure_corpus_familiarity.py`
produces the (language, domain) table; the values are in `tools/data/TRAINING_DATA.md`.

## 6. EKF/MHT disaster tracking

**The EKF has no learned parameters.** `est_ekf` is a censoring-aware random-walk smoother
whose smoothing strength is a hand-set constant (`q_rel = 0.20`), with fixed source/qualifier
fusion weights. There is no fitting step and no checkpoint. What you *train* is the
**casualty structure model** whose observations the filter consumes; everything else is
generation, configuration and measurement.

Full stage map, including what is off by default:
[`PIPELINES.md`](../events_working_papers/PIPELINES.md) §2.

### Step 1 — generate synthetic streams (free, seeded, exact ground truth)

```bash
uv run python datasets/disaster_streams/generate.py \
  --out datasets/disaster_streams --n-train 400 --n-val 60 --n-test 60 --seed 42
```

Each stream is one disaster whose true state evolves (dead/injured approach an asymptote,
missing decays) observed by noisy, *hedged* reports. Parametric and deterministic, so ground
truth is exact and it costs nothing.

### Step 2 — realize the streams as news text (this costs money)

```bash
uv run python datasets/disaster_streams/realize.py --split train --provider anthropic \
  --model claude-sonnet-5 --estimate          # price it first
uv run python datasets/disaster_streams/realize.py --split train \
  --provider anthropic --model claude-sonnet-5 --out datasets/disaster_streams_sonnet5
```

`--provider mock` spends nothing and is the smoke-test path. Observations are grouped into
one multi-fact snippet per report, so extraction has to bind each figure to the right role
amid competing numbers.

### Step 3 — build the structure corpus

```bash
uv run python datasets/disaster_streams/build_multievent_corpus.py \
  --data datasets/disaster_streams_sonnet5 --split train \
  --out data/casualty_multi.train.jsonl --max-interference 3 --record-mode natural
```

**Build from `train` streams only** — the showcase feeds come from `test`, and that
separation is what keeps the evaluation uncontaminated.

Use the multi-event build unless you have a reason not to. The single-event corpus has
exactly one record in all 31,539 documents, so the count head only ever saw "1"; on a
multi-incident document value binding collapses from **1.000 to 0.369**, with **22.6%** of
readings bound to the wrong event's number.

### Step 4 — fine-tune the structure model

```bash
uv run python tools/train/train.py --config tools/train/config/casualty/casualty-multievent.yaml
```

`casualty-finetune.yaml` is the single-event recipe that closed ~75% of the gap to the
structured ceiling; `casualty-multievent.yaml` holds it fixed and changes **only the
corpus**. Note `fp16: true` — the sdpa+bf16 defect is a ModernBERT problem and does not
apply to DeBERTa-v3.

### Steps 5–8 — real feed, scope hierarchy, run, score

```bash
uv run python tools/ekf_showcase/harvest_helene_gt.py --out datasets/helene2024/ground_truth.json
uv run python tools/ekf_showcase/build_helene_feed.py --max-articles 120

uv run python tools/ekf_showcase/run_pipeline.py \
  --feed datasets/helene2024/_cache/feed.jsonl \
  --truth datasets/helene2024/ground_truth.json \
  --out datasets/helene2024/_cache/tracked.json \
  --casualty-model ./out/casualty-multievent/best \
  --record-mode natural --associate record \
  --rollup datasets/helene2024/rollup.json --event-year 2024 \
  --window article --device cpu

uv run python tools/ekf_showcase/score_helene.py \
  --tracked datasets/helene2024/_cache/tracked.json \
  --truth datasets/helene2024/ground_truth.json --role dead
```

Ground truth and feed are **deliberately different sources** (Wikipedia's per-state casualty
table vs AP prose). That is what makes `est_last_value` a real baseline rather than an
oracle: in the Türkiye–Syria run truth was read from the same sentence the extractor reads,
so the baseline scored 0.000 by construction and the filter was unmeasurable.

**Everything from the temporal filter down is OFF unless you pass it** — `--event-year`,
`--rollup`, `--record-mode`, `--associate`. The defaults reproduce the older numbers, so a
run that omits them is not the current pipeline.

- `--associate record` takes the location from the record's own field; `envelope` falls back
  to nearest-location-by-character-distance.
- `--event-year 2024` drops figures dated before the event — Izmit 1999's 17,500 was being
  bound as a 2023 observation 15 times.
- `--device cpu` is usually right: **MPS is 3–4× slower** here, from per-op sync overhead.

### The known weak point

Association is the research blocker, **not** the filter. Proximity, GPE tags, record-location
and admin rollup have all been tried; the scope gate was the first thing that moved it
(per-state nRMSE 5.247 → 0.591, against a random-removal control at 4.427). **No MHT is
built** — `PIPELINES.md` §4 has the measurement showing the oracle headroom does not
currently justify one.

---

## 7. Evaluate

```bash
uv run python tools/train/eval.py --config <config> --checkpoint out/<run>/best --split test
uv run python tools/train/format_metrics.py <checkpoint>
```

`<checkpoint>` is a local directory (a checkpoint dir or `best/`), a Hub id, or
`repo@subfolder`. The command prints the strict micro precision, recall, and F1
already stored in `val_metrics.json`, `test_metrics.json`, and `eval_metrics.json`,
plus `eval_provenance` and `config.json` `inference_defaults`. It does not download
weights. The viewer's Model card button prints the same text.

Seven rules that have each changed a conclusion in this project:

1. **Sweep the threshold per checkpoint, then compare at matched thresholds.**
   `metric_sweep: true` selects each checkpoint at *its own* best threshold — right for
   shipping one model, **wrong for a curve**. Re-DocRED alternated 0.1/0.3 and looked
   non-monotonic until split by threshold. `test_metrics.json` records the threshold under
   `eval_provenance`; the full grid is in `best/threshold_sweep.json`.
   **One threshold per decode head, beside the global one (2026-10-24).** The same sweep
   also picks each head's own best (entity, relation, classification, structure, event --
   the three event categories share one `event_extraction` decode); a head whose score is
   flat across the grid (classification is argmax over the menu) keeps the global pick.
   The picks go to `threshold_sweep.json` (`per_head_thresholds`, `per_head_report`) and to
   `best/config.json` `inference_defaults` (which now also carries the SWEPT global
   threshold, not the config's pre-sweep value). The blind test is then scored once more at
   the per-head operating point -- combined over all languages only -- and the result sits
   BESIDE the global-threshold keys under `per_head` in `test_metrics.json`; the published
   keys do not move. `eval.threshold_per_head: false` skips that extra pass (one test decode
   per distinct pick). For an existing checkpoint:
   `uv run tools/train/per_head_thresholds.py --config <cfg> --checkpoint <dir> --test --out picks.json`
   (`--per-corpus N` for a laptop read; the `--test` pass prints a splice gate that fails if
   any head's spliced metrics differ from the single-threshold run at that head's value).
2. **Judge deltas against a measured noise floor, not a guess.** Re-running an identical
   control on a second seed gave relation strict **±0.041** on `mix_natural`, four times the
   0.01 that had been assumed — large enough to void a published-looking result.
3. **Report per capability.** A single aggregate hides which capability moved which way.
4. **A flat aggregate is not a null result — but rule 1 still applies to the paired test.**
   gate2 v2 scored `relevance` 0.8341 against v1's 0.8368 and was written off. Scored on
   identical rows stratified toward the hard classes it wins 37 to 17, exact McNemar
   p = 0.0091 — and that result does **not** survive: with each model at the threshold its
   own validation split chooses, the score is **18 / 18, p = 1.0000**. The models are
   indistinguishable; the p = 0.0091 was measuring the gap between two *operating points*
   that a shared argmax happened to put in different places. Paired testing is necessary and
   not sufficient — pair the rows *and* match the thresholds, or the test just launders a
   calibration difference into a capability claim.
5. **Give every class enough rows to have an opinion.** That same gate's `exposure_only`
   accuracy was recorded at 0.250 from a 16-row sample; on all 72 rows in the split it is
   0.431. Part of the gap being chased did not exist. Take *every* row of the scarce classes
   and cap only the plentiful ones.
6. **`argmax` is an operating point, not a neutral default, and a saturated softmax makes
   it a bad one.** The same gate needs threshold **0.998** to sit at its stated recall bar;
   0.5 falls deep inside its positive region. Moving there takes false positives on
   exposure text (`220,000 victims have been served meals`) from **0.556 to 0.097** and
   overall accuracy from 0.719 to 0.847, at 0.70 recall — no retraining. Every number
   recorded for this gate before that, including a 21.5% Turkish FP rate, was measured at
   the broken default. Choose the threshold on **val**, then report test once.
7. **An event curve is read at one threshold, on the event heads.** `metric_sweep: true`
   selects each checkpoint at its own best threshold, and a selection metric tied at 0
   across the grid makes the sweep keep the first point. `eb22d-trace.yaml` sets
   `metric_sweep: false`, so each 500-step eval is at `eval.threshold` (0.3). Read
   `eval_event_trigger_strict_micro_f1` and `eval_event_argument_strict_micro_f1`. A
   single run carries about ±0.02. `eval_overall_strict_head_min_f1` stays the selector
   for a finished base, and it stays 0 while any primitive head is 0, which relations
   were at step 1,500 of the eb22d smoke. The event roll-up hides a dead argument head
   behind event type. `eval_argument_coref_recall` is the extra-filler count beside the
   annotated argument F1; it is not the selection metric. Score the full val once on the
   epoch checkpoint with `uv run python tools/train/eval.py --config <cfg> --checkpoint <dir> --split val --threshold 0.3`.

`tools/ekf_showcase/gate_perclass.py --sweep` does 4, 5 and 6 for the relevance gate — stratified
sampling, paired scoring, exact McNemar (the normal approximation reports p = 1.32 at three
discordant pairs each way). Its per-class p-values are labelled exploratory in the output:
five uncorrected comparisons are not five results.

Structures **are** scored by `compute_metrics` (`eval_structure_strict_micro_f1` and `eval_structure_relaxed_micro_f1`) whenever `record_metadata` (`mode` and `anchor`) is present on the corpus's `json_structures` (repaired repo-wide on 2026-09-08 and gated by `audit_corpora.py`). Use `tools/train/probe_records.py` to decompose structure quality into instance separation, value binding, and field fill.

---

### 7c. Two confounds that have each voided a verdict here

**`metric_for_best: eval_loss` selects arms on an objective they do not share.** If the
treatment adds a loss term, the two arms are not comparable on loss, and they ship DIFFERENT
EPOCHS -- epoch 2 against epoch 4/5 in the absneg and roles2 pairs. Select on the task metric
the experiment is about (`eval_event_argument_strict_micro_f1`, `eval_entity_strict_micro_f1`),
never on loss, whenever the arms' objectives differ.

**A changed test set voids the delta entirely.** Comparing the incumbent against ITSELF across
two splits reported relation +0.0517 "UP", every point of it from support falling 9,428 to
5,258. `<split>_metrics.json` now carries `eval_provenance` (threshold, full_menu,
menu_negatives, split, record count, checkpoint, config path), written by
`tools/train/train.py`. ONE helper serves BOTH writers deliberately: when this was first
fixed only the `eval` subcommand got it, so every file the TRAINING path produced -- which is
what the Lambda runners publish -- still carried bare numbers.
`compare_runs.py` REFUSES across differing operating points and warns when provenance is
absent. Files written before 2026-09-18 have none -- for those, grep the runner that produced
them.

## 8. Push to the Hub

```bash
uv run huggingface-cli login          # write-scope token, once per machine
# or: export HF_TOKEN=hf_xxx          # headless; never pass a token in argv

uv run python tools/train/push_to_hub.py \
  --checkpoint ./out/joint-boundary-mmbert-137k/best \
  --repo-id <username>/gliner2-joint-boundary-mmbert-137k \
  --private
```

**Verify the token can WRITE before a run starts, not when it tries to push.**
`create_repo(..., exist_ok=True)` is *not* a write check — on a repo that already exists it
succeeds for a READ-scoped token, so the obvious pre-flight reports success and the run
finds out hours later. Measured 2026-09-05: a 6h47m casualty run trained cleanly, then
403'd on its model, metrics and log, after a pre-flight that had printed "write OK".

```bash
uv run python tools/train/check_hf_write.py --repo whr778/gliner2-run-logs --repo-type dataset
```

It uploads a real file and deletes it — the only check that separates read from write. Put
it in every box runner ahead of the training call.

`--private` is the default. The repo layout matches what `from_pretrained` expects
(`config.json` + `encoder_config/config.json` + `model.safetensors` + tokenizer files). A
`MODEL_CARD.md` is generated at the end of training with the datasets actually used, their
licences, and an effective-licence determination from `dataset_registry.yaml`.

An adapter directory is a different layout. `push_to_hub.py` sees a `PeftModel` and
uploads `adapter_config.json`, `adapter_model.safetensors`, and the extractor
`config.json`, then checks that `adapter_config.json` is on the Hub. Load it with the
same `AutoExtractor.from_pretrained` call (§4, LoRA).

Sanity-check with `AutoExtractor`, not `GLiNER2`, for boundary checkpoints.

---

## 9. Hardware

**`batch_size` is PER-GPU, so one config is two different recipes.** This is the single
most expensive gotcha in this file: the same YAML launched two ways trains two different
models, and only the launch command differs.

    1 GPU : batch 4 x accum 4       = effective 16, 42,730 steps
    2 GPUs: batch 4 x accum 4 x 2   = effective 32, 21,365 steps  <- HALF the updates

Measured on joint-boundary-mmbert-137k. The 2-GPU launch was read as a label-space
regression for a day: relation strict F1 fell 0.098, with precision nearly doubling
(0.202 -> 0.383) while recall collapsed (0.212 -> 0.064) -- the signature of an
under-trained head, since relations are the minority task at 26.98% of the mix. Rebuilding
at the 1-GPU recipe recovered +0.098 of it.

Under `torchrun --nproc_per_node=N`, divide `gradient_accumulation_steps` by N to keep the
effective batch, or accept an off-curve model and re-baseline everything downstream. Both
`tools/lambda/trace_job.sh` and `tools/lambda/event_base_run.sh` now **auto-scale**
`batch_size` and `gradient_accumulation_steps` from the detected GPU VRAM and `NGPU` before
`train.py` starts (`batch_size=8, grad_accum=2` on 1×80 GB H100; `batch_size=4, grad_accum=4`
on 1×40 GB A100; `batch_size=4, grad_accum=1` per GPU on 4×80 GB H100), preserving
`effective batch = 16` (`16,586` steps/epoch) automatically.

The base configs train at `max_len=4096` with `sliding_window: true`; mmBERT's positional cap
is 8192. Local-global attention keeps memory near-linear in sequence length, but activations
and optimizer state still scale with it.

| Device | mmBERT-small (148 M) | mmBERT-base (314 M) |
|---|---|---|
| **A100/H100 80 GB** | `batch_size=16–24`, bf16 | `batch_size=8–12`, bf16 |
| **A100/4090 40–48 GB** | `batch_size=8–12`, bf16 | `batch_size=4` + accum 2, bf16 |
| **24 GB (3090/4090)** | `batch_size=4–6`, bf16 | `batch_size=2` + accum 4, bf16 |
| **Apple MPS** | `batch_size=1–2`, no AMP, dev only | `batch_size=1`, no AMP, dev only |
| **CPU** | smoke tests only | smoke tests only |

On MPS, mixed precision is disabled automatically (`GradScaler` is CUDA-only) and the trainer
logs the choice. MPS also hits a Metal assertion with relations in the batch on bf16 mmBERT —
use CPU for local debugging.

For **inference** the MPS verdict is workload-dependent, and both directions are measured:
a 2-label mmBERT classification runs **~28% faster** on MPS than CPU (188 vs 265 ms/row)
once warm, after a ~380 ms/row first round of Metal shader warm-up that one-shot callers
pay and batch jobs do not; a 139-type event decode is **3–4× slower** on MPS, because that
path is many tiny ops with CPU/GPU syncs. `mps-flash-attn` replaces SDPA automatically
whenever the device resolves to MPS. Measure the workload; neither device wins by default.

---

## 10. The span architecture

Still supported and still shipping models (`fastino/gliner2-base-v1` and the
`gliner2-*-v1-*` configs). Train it the same way, minus `architecture: boundary`:

```bash
uv run python tools/train/train.py --config tools/train/config/base/archive/mmbert-small.yaml
```

```python
from gliner2 import GLiNER2
model = GLiNER2.from_pretrained("./out/mmbert-small/best")
model.extract_entities("Marie Curie discovered radium in Paris.", ["scientist", "element", "city"])
```

`max_width` is a span-head field and must **not** appear in a boundary config. Everything in
§3 (data hygiene) and §7 (evaluation) applies to both architectures.

---

## 11. Tips

- **Smoke-test 50 records first** before a multi-day run: `--max-records 50`, `num_epochs=1`,
  `batch_size=2`, and confirm the loss falls.
- **Watch the loss curve.** Healthy from-scratch mmBERT-small starts ~500 (batch 1), drops
  below 100 in ~50 steps, drifts to 40–60 over an epoch. Collapsing to ~0 means labels
  are not reaching the loss head — stop and inspect. A LoRA run on a trained base does
  not start there; read the bar loss and `[losses] total_loss` as §4 describes them.
- **Resume** by pointing `model.pretrained` at `./out/<run>/checkpoint-epoch-<N>` (or
  `best`/`final`). The trainer starts a fresh optimizer and scheduler; that is intentional.
- **Run scripts from files, not heredocs.** `python - <<PY` breaks DataLoader workers under
  the spawn start method: workers re-import the main module by path and stdin has none.
- **W&B**: `report_to_wandb=True` + `wandb_project="..."` in `TrainingConfig`.

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: torch`/`transformers` | `local` extra not installed | `uv sync --extra local` |
| bf16 loss goes non-finite ~step 50, and training is ~11× slow | FA2 never hooked; transformers resolved outside the pinned range | `uv sync --extra local`, then check `m.encoder.config._attn_implementation` (§2) and set `GLINER2_STRICT_ATTN=1` |
| `KeyError: 'kernels-community/flash-attn2'` on the first extract, off CUDA | The checkpoint config stores `attn_implementation: flash_attention_2`; transformers accepts it there, normalizes it to the hub repo id, and only the forward discovers no kernel is registered | Fixed in `8af9c5f`: off CUDA both spellings degrade to sdpa at load. On an older checkout, pass a config with `attn_implementation: sdpa` |
| `config.max_width` error loading a checkpoint | Loaded a boundary checkpoint with `GLiNER2` | Use `AutoExtractor.from_pretrained` |
| `Repo id must be in the form ... 'out/.../best/config.json'` after a LoRA run | The adapter directory had no `config.json`, and `from_pretrained` treated the missing path as a Hub id. The sweep and the push both die there | Current checkouts write the extractor `config.json` beside the adapter and load a directory that has `adapter_config.json` and no `model.safetensors` |
| A treatment arm scores identically to its control | A `boundary_head` override was dropped | Confirm the value on `model.boundary_head.settings`, not just `model.config` |
| CUDA `Error 802: system not yet initialized`, but `nvidia-smi` is healthy | Host-side fault (no NVSwitch, `GPU Fabric GUID: N/A`) | Not fixable in-guest. Terminate and relaunch, ideally another region |
| Blind-test scores look too good | train/test share documents | `check_leakage.py --config <cfg>`; regenerate the corpora it names |
| Eval returns `{}` and checkpoint selection falls back to loss | Every record produced an empty schema | Trigger-only corpora need role-less event types kept; structures are not scored at all (§7) |
| `FileNotFoundError: '<stdin>'` + `BrokenPipeError` | Training launched from a heredoc with `num_workers>0` | Save to a `.py` file, or `num_workers=0` |
| `out of memory` | Batch too large | Halve `batch_size`, double `gradient_accumulation_steps` |
| `401`/`403` from `push_to_hub.py` | Missing or read-only HF token | Write-scope token via `huggingface-cli login` or `HF_TOKEN` |
