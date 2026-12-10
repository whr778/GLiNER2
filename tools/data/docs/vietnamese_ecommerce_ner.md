# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vietnamese_ecommerce_ner | train | 2,396 | 2,396 | 15,006 | 0 | 0 | 0 | 0 | 0 |
| vietnamese_ecommerce_ner | val | 298 | 298 | 1,888 | 0 | 0 | 0 | 0 | 0 |
| vietnamese_ecommerce_ner | test | 299 | 299 | 1,935 | 0 | 0 | 0 | 0 | 0 |

## vietnamese_ecommerce_ner

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,396 | 2,396 | 20 | 34 | 64 | 15,006 | 0 | 0 | 0 | 0 | 0 |
| val | 298 | 298 | 21 | 33 | 59 | 1,888 | 0 | 0 | 0 | 0 | 0 |
| test | 299 | 299 | 19 | 32 | 53 | 1,935 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PRODUCT_TYPE | 4,265 | 22.65% |
| ATTRIBUTE | 1,997 | 10.61% |
| BRAND | 1,771 | 9.41% |
| COMPAT | 1,569 | 8.33% |
| MODEL | 1,424 | 7.56% |
| EFFECT | 1,310 | 6.96% |
| STYLE | 1,223 | 6.50% |
| TARGET_GROUP | 818 | 4.34% |
| MATERIAL | 634 | 3.37% |
| SIZE | 581 | 3.09% |
| SPEC | 562 | 2.98% |
| OCCASION | 511 | 2.71% |
| QUANTITY | 350 | 1.86% |
| COMPONENT | 334 | 1.77% |
| CONNECTIVITY | 282 | 1.50% |
| VOLUME_WEIGHT | 274 | 1.46% |

8 further labels cover the remaining 924 (4.91%). The table keeps the most common labels until they cover 95%, and at most 100.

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

What the abbreviations in this dataset stand for.
ViEcomNER label schema.

| label | description |
| --- | --- |
| COMPAT | compatibility, which device or product it fits |
| SPEC | technical specification |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| vie | 2,235 | 280 | 277 | 2,792 | 93.28% |
| und | 150 | 16 | 21 | 187 | 6.25% |
| eng | 4 | 1 | 0 | 5 | 0.17% |
| fra | 1 | 0 | 1 | 2 | 0.07% |
| cat | 1 | 0 | 0 | 1 | 0.03% |
| ita | 1 | 0 | 0 | 1 | 0.03% |
| lat | 1 | 0 | 0 | 1 | 0.03% |
| deu | 1 | 0 | 0 | 1 | 0.03% |
| hrv | 1 | 0 | 0 | 1 | 0.03% |
| pms | 1 | 0 | 0 | 1 | 0.03% |
| est | 0 | 1 | 0 | 1 | 0.03% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 299 |
| test_unique_inputs | 299 |
| train_records | 2,396 |
| train_unique_inputs | 2,396 |
| val_records | 298 |
| val_unique_inputs | 298 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0443 | 15,006 / 1,888 | BRAND 10%→8%, STYLE 6%→7%, ATTRIBUTE 11%→12%, EFFECT 7%→6%, TARGET_GROUP 4%→5% |
| entities (per mention) | train / test | 0.0858 | 15,006 / 1,935 | ATTRIBUTE 11%→7%, TARGET_GROUP 4%→6%, COMPONENT 2%→3%, BRAND 10%→8%, STYLE 6%→7% |
| entities (per mention) | val / test | 0.0730 | 1,888 / 1,935 | ATTRIBUTE 12%→7%, COMPONENT 1%→3%, TARGET_GROUP 5%→6%, COMPAT 8%→9%, MODEL 8%→7% |

Thin support in val, entities (per mention): 3 label(s) under 10 gold. SKIN_TYPE ×1, CONCENTRATION ×1, BODY_PART ×7.
Thin support in test, entities (per mention): 3 label(s) under 10 gold. CONCENTRATION ×3, BODY_PART ×7, POWER ×7.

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
| PRODUCT_TYPE | 3,395 | 22.62% |
| ATTRIBUTE | 1,625 | 10.83% |
| BRAND | 1,452 | 9.68% |
| COMPAT | 1,241 | 8.27% |
| MODEL | 1,148 | 7.65% |
| EFFECT | 1,074 | 7.16% |
| STYLE | 937 | 6.24% |
| TARGET_GROUP | 610 | 4.07% |
| MATERIAL | 492 | 3.28% |
| SPEC | 449 | 2.99% |
| SIZE | 448 | 2.99% |
| OCCASION | 396 | 2.64% |
| QUANTITY | 283 | 1.89% |
| COMPONENT | 244 | 1.63% |
| CONNECTIVITY | 239 | 1.59% |
| VOLUME_WEIGHT | 217 | 1.45% |
| COLOR | 194 | 1.29% |

7 further labels cover the remaining 562 (3.75%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PRODUCT_TYPE | 429 | 22.72% |
| ATTRIBUTE | 227 | 12.02% |
| BRAND | 159 | 8.42% |
| COMPAT | 149 | 7.89% |
| MODEL | 149 | 7.89% |
| STYLE | 141 | 7.47% |
| EFFECT | 119 | 6.30% |
| TARGET_GROUP | 89 | 4.71% |
| MATERIAL | 64 | 3.39% |
| SIZE | 59 | 3.12% |
| OCCASION | 57 | 3.02% |
| SPEC | 48 | 2.54% |
| QUANTITY | 34 | 1.80% |
| COMPONENT | 27 | 1.43% |
| VOLUME_WEIGHT | 27 | 1.43% |
| COLOR | 21 | 1.11% |

8 further labels cover the remaining 89 (4.71%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PRODUCT_TYPE | 441 | 22.79% |
| COMPAT | 179 | 9.25% |
| BRAND | 160 | 8.27% |
| STYLE | 145 | 7.49% |
| ATTRIBUTE | 145 | 7.49% |
| MODEL | 127 | 6.56% |
| TARGET_GROUP | 119 | 6.15% |
| EFFECT | 117 | 6.05% |
| MATERIAL | 78 | 4.03% |
| SIZE | 74 | 3.82% |
| SPEC | 65 | 3.36% |
| COMPONENT | 63 | 3.26% |
| OCCASION | 58 | 3.00% |
| QUANTITY | 33 | 1.71% |
| VOLUME_WEIGHT | 30 | 1.55% |
| CONNECTIVITY | 23 | 1.19% |

7 further labels cover the remaining 78 (4.03%). The table keeps the most common labels until they cover 95%, and at most 100.

### Relations

None.

### Classifications

None.

### Structures

None.

### Provenance

| head | who wrote the gold |
| --- | --- |
| entities | human |
| relations | human |
| events | human |
| classifications | human |
| structures | human |
