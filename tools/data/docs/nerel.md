# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nerel | train | 746 | 746 | 44,737 | 31,166 | 0 | 0 | 0 | 0 |
| nerel | val | 94 | 94 | 5,583 | 4,001 | 0 | 0 | 0 | 0 |
| nerel | test | 93 | 93 | 5,810 | 4,067 | 0 | 0 | 0 | 0 |

## nerel

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 746 | 746 | 240 | 391 | 1991 | 44,737 | 31,166 | 0 | 0 | 0 | 0 |
| val | 94 | 94 | 240 | 396 | 609 | 5,583 | 4,001 | 0 | 0 | 0 | 0 |
| test | 93 | 93 | 253 | 407 | 1652 | 5,810 | 4,067 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 9,685 | 17.25% |
| PROFESSION | 8,730 | 15.55% |
| ORGANIZATION | 7,056 | 12.57% |
| EVENT | 6,102 | 10.87% |
| DATE | 4,921 | 8.77% |
| COUNTRY | 4,448 | 7.92% |
| CITY | 2,293 | 4.09% |
| NUMBER | 1,913 | 3.41% |
| AGE | 1,193 | 2.13% |
| ORDINAL | 1,020 | 1.82% |
| NATIONALITY | 756 | 1.35% |
| AWARD | 755 | 1.35% |
| FACILITY | 746 | 1.33% |
| STATE_OR_PROVINCE | 745 | 1.33% |
| LAW | 706 | 1.26% |
| WORK_OF_ART | 689 | 1.23% |
| CRIME | 591 | 1.05% |
| DISEASE | 560 | 1.00% |
| LOCATION | 530 | 0.94% |

10 further labels cover the remaining 2,691 (4.79%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

| label | count | share |
| --- | --- | --- |
| WORKPLACE | 4,696 | 11.97% |
| ALTERNATIVE_NAME | 4,555 | 11.61% |
| WORKS_AS | 4,464 | 11.38% |
| PARTICIPANT_IN | 4,267 | 10.88% |
| POINT_IN_TIME | 2,061 | 5.25% |
| TAKES_PLACE_IN | 2,030 | 5.17% |
| HEADQUARTERED_IN | 1,899 | 4.84% |
| ORIGINS_FROM | 1,770 | 4.51% |
| LOCATED_IN | 1,508 | 3.84% |
| AGENT | 1,393 | 3.55% |
| AGE_IS | 1,008 | 2.57% |
| HAS_CAUSE | 758 | 1.93% |
| PRODUCES | 756 | 1.93% |
| AWARDED_WITH | 574 | 1.46% |
| PART_OF | 518 | 1.32% |
| IDEOLOGY_OF | 434 | 1.11% |
| MEMBER_OF | 433 | 1.10% |
| SUBEVENT_OF | 426 | 1.09% |
| CONVICTED_OF | 409 | 1.04% |
| KNOWS | 394 | 1.00% |
| INANIMATE_INVOLVED | 388 | 0.99% |
| MEDICAL_CONDITION | 362 | 0.92% |
| SUBORDINATE_OF | 359 | 0.92% |
| PARENT_OF | 337 | 0.86% |
| PLACE_RESIDES_IN | 321 | 0.82% |
| FOUNDED_BY | 240 | 0.61% |
| OWNER_OF | 237 | 0.60% |
| ABBREVIATION | 236 | 0.60% |
| ORGANIZES | 209 | 0.53% |
| PENALIZED_AS | 194 | 0.49% |
| SPOUSE | 193 | 0.49% |

18 further labels cover the remaining 1,805 (4.60%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Events

None.


#### Event roles

None.


#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| rus | 746 | 94 | 93 | 933 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 93 |
| test_unique_inputs | 93 |
| train_records | 746 |
| train_unique_inputs | 746 |
| val_records | 94 |
| val_unique_inputs | 94 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0677 | 44,737 / 5,583 | EVENT 11%→13%, ORGANIZATION 13%→11%, COUNTRY 8%→6%, DISEASE 1%→2%, DATE 9%→9% |
| entities (per mention) | train / test | 0.0549 | 44,737 / 5,810 | ORGANIZATION 13%→12%, EVENT 11%→12%, PROFESSION 16%→15%, PERSON 17%→17%, STATE_OR_PROVINCE 1%→2% |
| entities (per mention) | val / test | 0.0614 | 5,583 / 5,810 | COUNTRY 6%→8%, AWARD 1%→2%, DISEASE 2%→1%, EVENT 13%→12%, PROFESSION 15%→15% |
| relations (per instance) | train / val | 0.0829 | 31,166 / 4,001 | WORKPLACE 12%→11%, HEADQUARTERED_IN 5%→4%, PRODUCES 2%→3%, ORIGINS_FROM 5%→4%, HAS_CAUSE 2%→3% |
| relations (per instance) | train / test | 0.0780 | 31,166 / 4,067 | WORKPLACE 12%→11%, ALTERNATIVE_NAME 12%→10%, WORKS_AS 11%→10%, LOCATED_IN 4%→5%, TAKES_PLACE_IN 5%→6% |
| relations (per instance) | val / test | 0.0964 | 4,001 / 4,067 | WORKS_AS 12%→10%, ORIGINS_FROM 4%→5%, HEADQUARTERED_IN 4%→5%, AWARDED_WITH 1%→2%, HAS_CAUSE 3%→2% |

Thin support in val, entities (per mention): 4 label(s) under 10 gold. FAMILY ×7, LANGUAGE ×7, PERCENT ×9, RELIGION ×9.
Thin support in val, relations (per instance): 7 label(s) under 10 gold. DATE_DEFUNCT_IN ×2, PRICE_OF ×3, EXPENDITURE ×6, END_TIME ×6, INCOME ×7, DATE_FOUNDED_IN ×7, START_TIME ×9.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. PERCENT ×7, LANGUAGE ×8.
Thin support in test, relations (per instance): 7 label(s) under 10 gold. DATE_DEFUNCT_IN ×2, PRICE_OF ×3, SIBLING ×4, RELATIVE ×5, INCOME ×5, END_TIME ×6, EXPENDITURE ×7.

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
| PERSON | 7,777 | 17.38% |
| PROFESSION | 7,018 | 15.69% |
| ORGANIZATION | 5,765 | 12.89% |
| EVENT | 4,713 | 10.53% |
| DATE | 3,872 | 8.66% |
| COUNTRY | 3,637 | 8.13% |
| CITY | 1,846 | 4.13% |
| NUMBER | 1,497 | 3.35% |
| AGE | 918 | 2.05% |
| ORDINAL | 811 | 1.81% |
| NATIONALITY | 631 | 1.41% |
| FACILITY | 598 | 1.34% |
| AWARD | 595 | 1.33% |
| LAW | 570 | 1.27% |
| STATE_OR_PROVINCE | 535 | 1.20% |
| CRIME | 492 | 1.10% |
| WORK_OF_ART | 492 | 1.10% |
| IDEOLOGY | 446 | 1.00% |
| PRODUCT | 409 | 0.91% |

10 further labels cover the remaining 2,115 (4.73%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 947 | 16.96% |
| PROFESSION | 863 | 15.46% |
| EVENT | 706 | 12.65% |
| ORGANIZATION | 616 | 11.03% |
| DATE | 526 | 9.42% |
| COUNTRY | 355 | 6.36% |
| CITY | 208 | 3.73% |
| NUMBER | 186 | 3.33% |
| AGE | 137 | 2.45% |
| DISEASE | 117 | 2.10% |
| WORK_OF_ART | 104 | 1.86% |
| ORDINAL | 102 | 1.83% |
| STATE_OR_PROVINCE | 98 | 1.76% |
| FACILITY | 84 | 1.50% |
| LAW | 75 | 1.34% |
| LOCATION | 64 | 1.15% |
| CRIME | 64 | 1.15% |
| NATIONALITY | 59 | 1.06% |

11 further labels cover the remaining 272 (4.87%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 961 | 16.54% |
| PROFESSION | 849 | 14.61% |
| EVENT | 683 | 11.76% |
| ORGANIZATION | 675 | 11.62% |
| DATE | 523 | 9.00% |
| COUNTRY | 456 | 7.85% |
| CITY | 239 | 4.11% |
| NUMBER | 230 | 3.96% |
| AGE | 138 | 2.38% |
| AWARD | 119 | 2.05% |
| STATE_OR_PROVINCE | 112 | 1.93% |
| ORDINAL | 107 | 1.84% |
| WORK_OF_ART | 93 | 1.60% |
| NATIONALITY | 66 | 1.14% |
| FACILITY | 64 | 1.10% |
| LOCATION | 61 | 1.05% |
| LAW | 61 | 1.05% |
| DISEASE | 57 | 0.98% |
| PRODUCT | 53 | 0.91% |

10 further labels cover the remaining 263 (4.53%). The table keeps the most common labels until they cover 95%, and at most 100.

### Relations

#### train

| label | count | share |
| --- | --- | --- |
| WORKPLACE | 3,835 | 12.31% |
| ALTERNATIVE_NAME | 3,688 | 11.83% |
| WORKS_AS | 3,576 | 11.47% |
| PARTICIPANT_IN | 3,377 | 10.84% |
| POINT_IN_TIME | 1,595 | 5.12% |
| TAKES_PLACE_IN | 1,591 | 5.10% |
| HEADQUARTERED_IN | 1,557 | 5.00% |
| ORIGINS_FROM | 1,416 | 4.54% |
| LOCATED_IN | 1,163 | 3.73% |
| AGENT | 1,108 | 3.56% |
| AGE_IS | 804 | 2.58% |
| HAS_CAUSE | 577 | 1.85% |
| PRODUCES | 553 | 1.77% |
| AWARDED_WITH | 465 | 1.49% |
| PART_OF | 394 | 1.26% |
| IDEOLOGY_OF | 375 | 1.20% |
| MEMBER_OF | 367 | 1.18% |
| CONVICTED_OF | 345 | 1.11% |
| SUBEVENT_OF | 317 | 1.02% |
| SUBORDINATE_OF | 310 | 0.99% |
| INANIMATE_INVOLVED | 310 | 0.99% |
| KNOWS | 307 | 0.99% |
| MEDICAL_CONDITION | 272 | 0.87% |
| PARENT_OF | 261 | 0.84% |
| PLACE_RESIDES_IN | 229 | 0.73% |
| OWNER_OF | 192 | 0.62% |
| ABBREVIATION | 192 | 0.62% |
| FOUNDED_BY | 175 | 0.56% |
| ORGANIZES | 165 | 0.53% |
| PENALIZED_AS | 152 | 0.49% |

19 further labels cover the remaining 1,498 (4.81%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| WORKS_AS | 475 | 11.87% |
| PARTICIPANT_IN | 460 | 11.50% |
| ALTERNATIVE_NAME | 444 | 11.10% |
| WORKPLACE | 423 | 10.57% |
| POINT_IN_TIME | 234 | 5.85% |
| TAKES_PLACE_IN | 203 | 5.07% |
| LOCATED_IN | 161 | 4.02% |
| AGENT | 161 | 4.02% |
| HEADQUARTERED_IN | 146 | 3.65% |
| ORIGINS_FROM | 142 | 3.55% |
| PRODUCES | 116 | 2.90% |
| HAS_CAUSE | 110 | 2.75% |
| AGE_IS | 104 | 2.60% |
| PART_OF | 60 | 1.50% |
| MEDICAL_CONDITION | 56 | 1.40% |
| PARENT_OF | 48 | 1.20% |
| SUBEVENT_OF | 47 | 1.17% |
| KNOWS | 45 | 1.12% |
| PLACE_RESIDES_IN | 38 | 0.95% |
| CONVICTED_OF | 36 | 0.90% |
| INANIMATE_INVOLVED | 35 | 0.87% |
| SPOUSE | 34 | 0.85% |
| PENALIZED_AS | 32 | 0.80% |
| AWARDED_WITH | 31 | 0.77% |
| MEMBER_OF | 29 | 0.72% |
| FOUNDED_BY | 27 | 0.67% |
| OWNER_OF | 24 | 0.60% |
| IDEOLOGY_OF | 24 | 0.60% |
| DATE_OF_DEATH | 22 | 0.55% |
| ABBREVIATION | 20 | 0.50% |
| SCHOOLS_ATTENDED | 19 | 0.47% |

18 further labels cover the remaining 195 (4.87%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| WORKPLACE | 438 | 10.77% |
| PARTICIPANT_IN | 430 | 10.57% |
| ALTERNATIVE_NAME | 423 | 10.40% |
| WORKS_AS | 413 | 10.15% |
| TAKES_PLACE_IN | 236 | 5.80% |
| POINT_IN_TIME | 232 | 5.70% |
| ORIGINS_FROM | 212 | 5.21% |
| HEADQUARTERED_IN | 196 | 4.82% |
| LOCATED_IN | 184 | 4.52% |
| AGENT | 124 | 3.05% |
| AGE_IS | 100 | 2.46% |
| PRODUCES | 87 | 2.14% |
| AWARDED_WITH | 78 | 1.92% |
| HAS_CAUSE | 71 | 1.75% |
| PART_OF | 64 | 1.57% |
| SUBEVENT_OF | 62 | 1.52% |
| PLACE_RESIDES_IN | 54 | 1.33% |
| INANIMATE_INVOLVED | 43 | 1.06% |
| KNOWS | 42 | 1.03% |
| FOUNDED_BY | 38 | 0.93% |
| MEMBER_OF | 37 | 0.91% |
| IDEOLOGY_OF | 35 | 0.86% |
| MEDICAL_CONDITION | 34 | 0.84% |
| SUBORDINATE_OF | 32 | 0.79% |
| ORGANIZES | 32 | 0.79% |
| DATE_OF_BIRTH | 30 | 0.74% |
| PARENT_OF | 28 | 0.69% |
| CONVICTED_OF | 28 | 0.69% |
| PLACE_OF_DEATH | 27 | 0.66% |
| ABBREVIATION | 24 | 0.59% |
| PLACE_OF_BIRTH | 24 | 0.59% |
| DATE_OF_DEATH | 22 | 0.54% |

17 further labels cover the remaining 187 (4.60%). The table keeps the most common labels until they cover 95%, and at most 100.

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
