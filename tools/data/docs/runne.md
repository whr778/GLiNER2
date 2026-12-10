# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| runne | train | 461 | 461 | 27,727 | 0 | 0 | 0 | 0 | 0 |
| runne | test | 93 | 93 | 5,838 | 0 | 0 | 0 | 0 | 0 |

## runne

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 461 | 461 | 236 | 380 | 1991 | 27,727 | 0 | 0 | 0 | 0 | 0 |
| test | 93 | 93 | 253 | 407 | 1652 | 5,838 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 5,480 | 16.33% |
| PROFESSION | 5,467 | 16.29% |
| ORGANIZATION | 4,738 | 14.12% |
| EVENT | 3,599 | 10.72% |
| COUNTRY | 2,977 | 8.87% |
| DATE | 2,807 | 8.36% |
| CITY | 1,341 | 4.00% |
| NUMBER | 1,256 | 3.74% |
| AGE | 692 | 2.06% |
| ORDINAL | 672 | 2.00% |
| NATIONALITY | 460 | 1.37% |
| LAW | 456 | 1.36% |
| STATE_OR_PROVINCE | 455 | 1.36% |
| AWARD | 454 | 1.35% |
| FACILITY | 434 | 1.29% |
| IDEOLOGY | 343 | 1.02% |
| LOCATION | 336 | 1.00% |

12 further labels cover the remaining 1,598 (4.76%). The table keeps the most common labels until they cover 95%, and at most 100.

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


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | test | records | share |
| --- | --- | --- | --- | --- |
| rus | 461 | 93 | 554 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 93 |
| test_unique_inputs | 93 |
| train_records | 461 |
| train_unique_inputs | 461 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / test | 0.0801 | 27,727 / 5,838 | ORGANIZATION 15%→12%, PROFESSION 17%→15%, WORK_OF_ART 0%→2%, EVENT 10%→12%, COUNTRY 9%→8% |

Thin support in test, entities (per mention): 2 label(s) under 10 gold. PERCENT ×7, LANGUAGE ×8.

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
| PROFESSION | 4,610 | 16.63% |
| PERSON | 4,519 | 16.30% |
| ORGANIZATION | 4,063 | 14.65% |
| EVENT | 2,903 | 10.47% |
| COUNTRY | 2,521 | 9.09% |
| DATE | 2,284 | 8.24% |
| CITY | 1,102 | 3.97% |
| NUMBER | 1,026 | 3.70% |
| ORDINAL | 565 | 2.04% |
| AGE | 554 | 2.00% |
| NATIONALITY | 394 | 1.42% |
| LAW | 393 | 1.42% |
| FACILITY | 371 | 1.34% |
| STATE_OR_PROVINCE | 343 | 1.24% |
| AWARD | 332 | 1.20% |
| IDEOLOGY | 300 | 1.08% |
| LOCATION | 274 | 0.99% |

12 further labels cover the remaining 1,173 (4.23%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 961 | 16.46% |
| PROFESSION | 857 | 14.68% |
| EVENT | 696 | 11.92% |
| ORGANIZATION | 675 | 11.56% |
| DATE | 523 | 8.96% |
| COUNTRY | 456 | 7.81% |
| CITY | 239 | 4.09% |
| NUMBER | 230 | 3.94% |
| AGE | 138 | 2.36% |
| AWARD | 122 | 2.09% |
| STATE_OR_PROVINCE | 112 | 1.92% |
| ORDINAL | 107 | 1.83% |
| WORK_OF_ART | 93 | 1.59% |
| NATIONALITY | 66 | 1.13% |
| FACILITY | 63 | 1.08% |
| LAW | 63 | 1.08% |
| LOCATION | 62 | 1.06% |
| DISEASE | 57 | 0.98% |
| PRODUCT | 53 | 0.91% |

10 further labels cover the remaining 265 (4.54%). The table keeps the most common labels until they cover 95%, and at most 100.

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
