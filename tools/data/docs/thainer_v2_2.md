# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| thainer_v2_2 | train | 3,627 | 3,627 | 11,132 | 0 | 0 | 0 | 0 | 0 |
| thainer_v2_2 | val | 1,223 | 1,223 | 3,719 | 0 | 0 | 0 | 0 | 0 |
| thainer_v2_2 | test | 1,251 | 1,251 | 3,795 | 0 | 0 | 0 | 0 | 0 |

## thainer_v2_2

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 3,627 | 3,627 | 7 | 25 | 99 | 11,132 | 0 | 0 | 0 | 0 | 0 |
| val | 1,223 | 1,223 | 7 | 25 | 90 | 3,719 | 0 | 0 | 0 | 0 | 0 |
| test | 1,251 | 1,251 | 7 | 23 | 82 | 3,795 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| ORGANIZATION | 6,325 | 33.92% |
| LOCATION | 4,006 | 21.48% |
| PERSON | 3,204 | 17.18% |
| DATE | 1,937 | 10.39% |
| TIME | 962 | 5.16% |
| FACILITY | 640 | 3.43% |
| MONEY | 599 | 3.21% |
| LAW | 231 | 1.24% |

8 further labels cover the remaining 742 (3.98%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

None.


#### Event roles

None.


#### Classifications

None.


#### Structures

None.


### Label descriptions

What the Thai NER 2.2 tag list names each label. Wannaphong 2024, Zenodo 10.5281/zenodo.10795907. AGO is the age tag in that corpus. FACILITY is a tag there and has no separate sentence in the list.

| label | description |
| --- | --- |
| AGO | age |
| DATE | date |
| EMAIL | email |
| FACILITY | facility |
| LAW | legislation |
| LEN | length |
| LOCATION | location |
| MONEY | the amount |
| ORGANIZATION | company or organization |
| PERCENT | percent |
| PERSON | person name |
| PHONE | phone number |
| TEMPERATURE | temperature |
| TIME | time |
| URL | URL |
| ZIP | zip code |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| tha | 3,589 | 1,207 | 1,238 | 6,034 | 98.90% |
| und | 35 | 16 | 13 | 64 | 1.05% |
| eng | 3 | 0 | 0 | 3 | 0.05% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 1,251 |
| test_unique_inputs | 1,251 |
| train_records | 3,627 |
| train_unique_inputs | 3,627 |
| val_records | 1,223 |
| val_unique_inputs | 1,223 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0273 | 11,132 / 3,719 | ORGANIZATION 34%→33%, DATE 10%→11%, LOCATION 22%→21%, TIME 5%→6%, FACILITY 3%→4% |
| entities (per mention) | train / test | 0.0241 | 11,132 / 3,795 | FACILITY 3%→4%, PERSON 17%→17%, LOCATION 22%→22%, DATE 10%→10%, ORGANIZATION 34%→34% |
| entities (per mention) | val / test | 0.0375 | 3,719 / 3,795 | DATE 11%→10%, LOCATION 21%→22%, TIME 6%→5%, ORGANIZATION 33%→34%, LEN 1%→0% |

Thin support in val, entities (per mention): 3 label(s) under 10 gold. TEMPERATURE ×1, EMAIL ×4, ZIP ×5.
Thin support in test, entities (per mention): 3 label(s) under 10 gold. EMAIL ×1, TEMPERATURE ×2, ZIP ×6.

### Events

No event gold.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

No event arguments.

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

No trigger or argument surfaces.

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

No event instances.

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

No event lists more than one trigger, and no document has two events of one type, so there is no trigger pair.

**Argument coref.** The string rule is `expand_argument_coreferents`: an argument surface that sits in exactly one cluster gains that cluster's other mentions, and a surface that sits in two clusters is skipped. The span rule matches the argument's offsets to one cluster. It still counts a pronoun whose surface is shared by two clusters.

No event arguments.

### Entities

#### train

| label | count | share |
| --- | --- | --- |
| ORGANIZATION | 3,814 | 34.26% |
| LOCATION | 2,396 | 21.52% |
| PERSON | 1,934 | 17.37% |
| DATE | 1,151 | 10.34% |
| TIME | 562 | 5.05% |
| FACILITY | 358 | 3.22% |
| MONEY | 354 | 3.18% |
| LAW | 132 | 1.19% |

8 further labels cover the remaining 431 (3.87%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| ORGANIZATION | 1,229 | 33.05% |
| LOCATION | 771 | 20.73% |
| PERSON | 634 | 17.05% |
| DATE | 415 | 11.16% |
| TIME | 216 | 5.81% |
| FACILITY | 136 | 3.66% |
| MONEY | 112 | 3.01% |
| LAW | 55 | 1.48% |

8 further labels cover the remaining 151 (4.06%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| ORGANIZATION | 1,282 | 33.78% |
| LOCATION | 839 | 22.11% |
| PERSON | 636 | 16.76% |
| DATE | 371 | 9.78% |
| TIME | 184 | 4.85% |
| FACILITY | 146 | 3.85% |
| MONEY | 133 | 3.50% |
| LAW | 44 | 1.16% |

8 further labels cover the remaining 160 (4.22%). The table keeps the most common labels until they cover 95%, and at most 100.

### Relations

None.

### Classifications

None.

### Structures

None.

### Provenance

| head | who wrote the gold |
| --- | --- |
| entities | unknown |
| relations | unknown |
| events | unknown |
| classifications | unknown |
| structures | unknown |
