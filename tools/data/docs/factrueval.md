# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| factrueval | train | 122 | 122 | 2,597 | 68 | 0 | 0 | 182 | 383 |
| factrueval | test | 132 | 132 | 4,962 | 382 | 0 | 0 | 346 | 766 |

## factrueval

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 122 | 122 | 202 | 387 | 1451 | 2,597 | 68 | 0 | 0 | 182 | 383 |
| test | 132 | 132 | 309 | 723 | 3197 | 4,962 | 382 | 0 | 0 | 346 | 766 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| Org | 2,781 | 36.79% |
| Person | 2,125 | 28.11% |
| LocOrg | 1,395 | 18.45% |
| Location | 1,246 | 16.48% |

2 further labels cover the remaining 12 (0.16%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

| label | count | share |
| --- | --- | --- |
| Deal | 189 | 42.00% |
| Ownership | 170 | 37.78% |
| Meeting | 80 | 17.78% |

1 further labels cover the remaining 11 (2.44%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Events

| label | count | share |
| --- | --- | --- |
| Occupation | 607 | 100.00% |

#### Event roles

| label | count | share |
| --- | --- | --- |
| Occupation / Who | 606 | 50.08% |
| Occupation / Where | 604 | 49.92% |

#### Classifications

None.


#### Structures

None.


### Label descriptions

What the abbreviations in this dataset stand for.
FactRuEval 2016.

| label | description |
| --- | --- |
| LocOrg | location mentioned as an organization |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | test | records | share |
| --- | --- | --- | --- | --- |
| rus | 122 | 132 | 254 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 132 |
| test_unique_inputs | 132 |
| train_records | 122 |
| train_unique_inputs | 122 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / test | 0.1077 | 2,597 / 4,962 | Org 30%→40%, Location 20%→14%, LocOrg 21%→17%, Person 29%→28%, Project 0%→0% |
| relations (per instance) | train / test | 0.2560 WARN | 68 / 382 | Ownership 24%→40%, isPartOf 15%→0%, Deal 51%→40%, Meeting 10%→19% |
| event types (per trigger mention) | train / test | 0.0000 | 198 / 409 | Occupation 100%→100% |
| event roles (per argument) | train / test | 0.0007 | 395 / 815 | Where 50%→50%, Who 50%→50% |

Unseen in train, present in test, entities (per mention): Facility ×2.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. Facility ×2, Project ×9.
Thin support in test, relations (per instance): 1 label(s) under 10 gold. isPartOf ×1.

### Events

**train.** 198 instances in 82 records, 0 triggerless. Trigger gold 182. Argument gold 383. Arguments per instance, mean 1.99. Trigger length in whitespace tokens, mean 1.49, single-token share 77.3%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Occupation | 198 | 100.00% |

**test.** 409 instances in 110 records, 0 triggerless. Trigger gold 346. Argument gold 766. Arguments per instance, mean 1.99. Trigger length in whitespace tokens, mean 1.46, single-token share 73.3%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Occupation | 409 | 100.00% |

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 7 | 395 | 1.77% | 0 | 7 | 0 | 0 | 388 | 0 |
| test | 4 | 815 | 0.49% | 0 | 4 | 0 | 0 | 811 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Who | 0 | 198 | 0.00% | 0 |
| Where | 7 | 197 | 3.55% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Who | 0 | 408 | 0.00% | 0 |
| Where | 4 | 407 | 0.98% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.27 | 19.70% | 1.77 | 32.91% | 0.00% | 395 | 0 | 198 | 0 |
| test | 1.39 | 24.94% | 1.81 | 30.06% | 0.00% | 815 | 0 | 409 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 198 | 0.00% | 270 | 20.00% | 20.00% | 2.96% | 2.96% | 32.93% |
| test | 409 | 0.00% | 1,054 | 18.60% | 18.60% | 2.18% | 2.09% | 50.00% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 270 |
| test | 0 | 0 | 1,054 |

**Argument coref.** The string rule is `expand_argument_coreferents`: an argument surface that sits in exactly one cluster gains that cluster's other mentions, and a surface that sits in two clusters is skipped. The span rule matches the argument's offsets to one cluster. It still counts a pronoun whose surface is shared by two clusters.

| split | mentions the string rule adds | arguments skipped, 2+ clusters | arguments in one multi-mention cluster | other mentions of that cluster | argument spans in 2+ clusters |
| --- | --- | --- | --- | --- | --- |
| train | 0 | 0 | 0 | 0 | 0 |
| test | 0 | 0 | 0 | 0 | 0 |

### Entities

#### train

| label | count | share |
| --- | --- | --- |
| Org | 775 | 29.84% |
| Person | 741 | 28.53% |
| LocOrg | 553 | 21.29% |
| Location | 527 | 20.29% |

1 further labels cover the remaining 1 (0.04%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| Org | 2,006 | 40.43% |
| Person | 1,384 | 27.89% |
| LocOrg | 842 | 16.97% |
| Location | 719 | 14.49% |

2 further labels cover the remaining 11 (0.22%). The table keeps the most common labels until they cover 95%, and at most 100.

### Relations

#### train

| label | count | share |
| --- | --- | --- |
| Deal | 35 | 51.47% |
| Ownership | 16 | 23.53% |
| isPartOf | 10 | 14.71% |
| Meeting | 7 | 10.29% |

#### test

| label | count | share |
| --- | --- | --- |
| Ownership | 154 | 40.31% |
| Deal | 154 | 40.31% |
| Meeting | 73 | 19.11% |

1 further labels cover the remaining 1 (0.26%). The table keeps the most common labels until they cover 95%, and at most 100.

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
