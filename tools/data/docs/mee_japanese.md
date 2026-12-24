# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_japanese | train | 1,177 | 1,177 | 15,323 | 0 | 0 | 0 | 1,620 | 2,597 |
| mee_japanese | val | 147 | 147 | 2,014 | 0 | 0 | 0 | 183 | 300 |
| mee_japanese | test | 147 | 147 | 1,827 | 0 | 0 | 0 | 199 | 344 |

## mee_japanese

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,177 | 1,177 | 157 | 294 | 455 | 15,323 | 0 | 0 | 0 | 1,620 | 2,597 |
| val | 147 | 147 | 173 | 313 | 422 | 2,014 | 0 | 0 | 0 | 183 | 300 |
| test | 147 | 147 | 153 | 287 | 449 | 1,827 | 0 | 0 | 0 | 199 | 344 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 8,148 | 42.52% |
| ORGANIZATION | 4,179 | 21.81% |
| GEO | 3,671 | 19.16% |
| FACILITY | 991 | 5.17% |
| TIME | 789 | 4.12% |
| LOCATION | 719 | 3.75% |

6 further labels cover the remaining 667 (3.48%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 530 | 25.94% |
| Personnel_End-Position | 366 | 17.91% |
| Personnel_Start-Position | 273 | 13.36% |
| Movement_Transport | 212 | 10.38% |
| Conflict_Attack | 180 | 8.81% |
| Life_Die | 131 | 6.41% |
| Business_START-ORG | 71 | 3.48% |
| Life_Marry | 49 | 2.40% |
| Transaction_Transfer-Ownership | 45 | 2.20% |
| Transaction_Transfer-Money | 45 | 2.20% |
| Contact_Phone-Write | 35 | 1.71% |
| Life_Injure | 29 | 1.42% |

5 further labels cover the remaining 77 (3.77%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 657 | 20.07% |
| Life_Be-Born / Place | 529 | 16.16% |
| Life_Be-Born / Time | 377 | 11.51% |
| Personnel_End-Position / Entity | 294 | 8.98% |
| Personnel_End-Position / Person | 212 | 6.48% |
| Personnel_Start-Position / Entity | 138 | 4.22% |
| Personnel_End-Position / Time | 125 | 3.82% |
| Personnel_Start-Position / Person | 114 | 3.48% |
| Personnel_Start-Position / Time | 88 | 2.69% |
| Personnel_Start-Position / Position | 68 | 2.08% |
| Business_START-ORG / Agent | 64 | 1.95% |
| Movement_Transport / Agent | 64 | 1.95% |
| Movement_Transport / Destination | 63 | 1.92% |
| Life_Die / Victim | 47 | 1.44% |
| Life_Marry / Person | 47 | 1.44% |
| Life_Die / Time | 35 | 1.07% |
| Business_START-ORG / Time | 34 | 1.04% |
| Movement_Transport / Origin | 30 | 0.92% |
| Life_Die / Agent | 28 | 0.86% |
| Business_START-ORG / Organization | 28 | 0.86% |
| Movement_Transport / Time | 27 | 0.82% |
| Life_Marry / Time | 17 | 0.52% |
| Contact_Meet / Entity | 17 | 0.52% |
| Personnel_Start-Position / Place | 16 | 0.49% |

44 further labels cover the remaining 155 (4.73%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| jpn | 1,177 | 147 | 147 | 1,471 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 147 |
| test_unique_inputs | 147 |
| train_records | 1,177 |
| train_unique_inputs | 1,177 |
| val_records | 147 |
| val_unique_inputs | 147 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0304 | 15,323 / 2,014 | LOCATION 3%→6%, ORGANIZATION 22%→20%, GEO 19%→18%, PERSON 43%→43%, TIME 4%→4% |
| entities (per mention) | train / test | 0.0380 | 15,323 / 1,827 | PERSON 43%→40%, LOCATION 3%→5%, FACILITY 5%→4%, ORGANIZATION 22%→23%, GEO 19%→20% |
| entities (per mention) | val / test | 0.0532 | 2,014 / 1,827 | PERSON 43%→40%, ORGANIZATION 20%→23%, GEO 18%→20%, FACILITY 5%→4%, LOCATION 6%→5% |
| event types (per trigger mention) | train / val | 0.0687 | 1,653 / 190 | Conflict_Attack 10%→7%, Life_Marry 2%→4%, Contact_Phone-Write 2%→3%, Transaction_Transfer-Money 2%→4%, Life_Injure 2%→1% |
| event types (per trigger mention) | train / test | 0.1354 | 1,653 / 200 | Conflict_Attack 10%→4%, Personnel_Start-Position 13%→18%, Movement_Transport 11%→7%, Life_Be-Born 26%→29%, Personnel_End-Position 18%→21% |
| event types (per trigger mention) | val / test | 0.1516 WARN | 190 / 200 | Personnel_Start-Position 13%→18%, Personnel_End-Position 17%→21%, Conflict_Attack 7%→4%, Movement_Transport 10%→7%, Life_Be-Born 26%→29% |
| event roles (per argument) | train / val | 0.0476 | 2,620 / 306 | Person 32%→30%, Entity 14%→15%, Position 2%→3%, Money 0%→1%, Time 22%→21% |
| event roles (per argument) | train / test | 0.0699 | 2,620 / 348 | Entity 14%→16%, Agent 5%→3%, Place 18%→20%, Destination 2%→0%, Person 32%→33% |
| event roles (per argument) | val / test | 0.0801 | 306 / 348 | Place 17%→20%, Person 30%→33%, Agent 5%→3%, Entity 15%→16%, Time 21%→23% |

Thin support in val, entities (per mention): 3 label(s) under 10 gold. NUMBER ×1, WEAPON ×2, MONEY ×3.
Thin support in val, event types (per trigger mention): 10 label(s) under 10 gold. Life_Divorce ×1, Conflict_Demonstrate ×1, Life_Injure ×1, Justice_Arrest-Jail ×2, Contact_Meet ×3, Transaction_Transfer-Ownership ×4, Business_START-ORG ×5, Contact_Phone-Write ×6, Transaction_Transfer-Money ×7, Life_Marry ×8.
Thin support in val, event roles (per argument): 9 label(s) under 10 gold. Attacker ×1, Target ×1, Instrument ×1, Origin ×2, Artifact ×2, Money ×3, Organization ×4, Destination ×5, Victim ×7.
Thin support in test, entities (per mention): 1 label(s) under 10 gold. WEAPON ×5.
Thin support in test, event types (per trigger mention): 10 label(s) under 10 gold. Life_Divorce ×2, Transaction_Transfer-Ownership ×2, Conflict_Demonstrate ×2, Justice_Arrest-Jail ×2, Life_Injure ×3, Transaction_Transfer-Money ×3, Contact_Phone-Write ×3, Life_Marry ×4, Business_START-ORG ×7, Conflict_Attack ×8.
Thin support in test, event roles (per argument): 6 label(s) under 10 gold. Destination ×1, Origin ×2, Organization ×3, Victim ×5, Position ×9, Agent ×9.

### Events

**train.** 1,653 instances in 1,005 records, 0 triggerless. Trigger gold 1,620. Argument gold 2,597. Arguments per instance, mean 1.58. Trigger length in whitespace tokens, mean 2.27, single-token share 6.7%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 422 | 25.53% |
| Personnel_End-Position | 291 | 17.60% |
| Personnel_Start-Position | 214 | 12.95% |
| Movement_Transport | 179 | 10.83% |
| Conflict_Attack | 158 | 9.56% |
| Life_Die | 104 | 6.29% |
| Business_START-ORG | 59 | 3.57% |
| Transaction_Transfer-Ownership | 39 | 2.36% |
| Life_Marry | 37 | 2.24% |
| Transaction_Transfer-Money | 35 | 2.12% |
| Contact_Phone-Write | 26 | 1.57% |
| Life_Injure | 25 | 1.51% |

5 further labels cover the remaining 64 (3.87%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 190 instances in 117 records, 0 triggerless. Trigger gold 183. Argument gold 300. Arguments per instance, mean 1.61. Trigger length in whitespace tokens, mean 2.45, single-token share 3.7%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 50 | 26.32% |
| Personnel_End-Position | 33 | 17.37% |
| Personnel_Start-Position | 24 | 12.63% |
| Movement_Transport | 19 | 10.00% |
| Conflict_Attack | 14 | 7.37% |
| Life_Die | 12 | 6.32% |
| Life_Marry | 8 | 4.21% |
| Transaction_Transfer-Money | 7 | 3.68% |
| Contact_Phone-Write | 6 | 3.16% |
| Business_START-ORG | 5 | 2.63% |
| Transaction_Transfer-Ownership | 4 | 2.11% |

5 further labels cover the remaining 8 (4.21%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 200 instances in 120 records, 0 triggerless. Trigger gold 199. Argument gold 344. Arguments per instance, mean 1.74. Trigger length in whitespace tokens, mean 2.31, single-token share 7.0%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 58 | 29.00% |
| Personnel_End-Position | 42 | 21.00% |
| Personnel_Start-Position | 35 | 17.50% |
| Life_Die | 15 | 7.50% |
| Movement_Transport | 14 | 7.00% |
| Conflict_Attack | 8 | 4.00% |
| Business_START-ORG | 7 | 3.50% |
| Life_Marry | 4 | 2.00% |
| Life_Injure | 3 | 1.50% |
| Transaction_Transfer-Money | 3 | 1.50% |
| Contact_Phone-Write | 3 | 1.50% |

4 further labels cover the remaining 8 (4.00%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 14 | 2,620 | 0.53% | 13 | 1 | 48 | 2 | 2,556 | 0 |
| val | 1 | 306 | 0.33% | 1 | 0 | 4 | 0 | 301 | 0 |
| test | 3 | 348 | 0.86% | 3 | 0 | 2 | 0 | 343 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 1 | 835 | 0.12% | 0 |
| Time | 0 | 577 | 0.00% | 0 |
| Place | 3 | 463 | 0.65% | 0 |
| Entity | 3 | 356 | 0.84% | 0 |
| Agent | 1 | 136 | 0.74% | 0 |
| Destination | 4 | 57 | 7.02% | 0 |
| Position | 2 | 57 | 3.51% | 0 |
| Victim | 0 | 42 | 0.00% | 0 |
| Origin | 0 | 26 | 0.00% | 0 |
| Organization | 0 | 21 | 0.00% | 0 |
| Artifact | 0 | 15 | 0.00% | 0 |
| Instrument | 0 | 7 | 0.00% | 0 |
| Giver | 0 | 6 | 0.00% | 0 |
| Money | 0 | 5 | 0.00% | 0 |
| Attacker | 0 | 3 | 0.00% | 0 |
| Recipient | 0 | 3 | 0.00% | 0 |
| Target | 0 | 3 | 0.00% | 0 |
| Vehicle | 0 | 3 | 0.00% | 0 |
| Beneficiary | 0 | 2 | 0.00% | 0 |
| Buyer | 0 | 2 | 0.00% | 0 |
| Crime | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 93 | 0.00% | 0 |
| Time | 0 | 65 | 0.00% | 0 |
| Place | 1 | 53 | 1.89% | 0 |
| Entity | 0 | 45 | 0.00% | 0 |
| Agent | 0 | 14 | 0.00% | 0 |
| Position | 0 | 10 | 0.00% | 0 |
| Victim | 0 | 7 | 0.00% | 0 |
| Destination | 0 | 5 | 0.00% | 0 |
| Organization | 0 | 4 | 0.00% | 0 |
| Money | 0 | 3 | 0.00% | 0 |
| Artifact | 0 | 2 | 0.00% | 0 |
| Origin | 0 | 2 | 0.00% | 0 |
| Attacker | 0 | 1 | 0.00% | 0 |
| Instrument | 0 | 1 | 0.00% | 0 |
| Target | 0 | 1 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 114 | 0.00% | 0 |
| Time | 0 | 79 | 0.00% | 0 |
| Place | 1 | 69 | 1.45% | 0 |
| Entity | 1 | 57 | 1.75% | 0 |
| Agent | 0 | 9 | 0.00% | 0 |
| Position | 1 | 9 | 11.11% | 0 |
| Victim | 0 | 5 | 0.00% | 0 |
| Organization | 0 | 3 | 0.00% | 0 |
| Origin | 0 | 2 | 0.00% | 0 |
| Destination | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.21 | 12.64% | 1.19 | 15.23% | 0.00% | 2,620 | 0 | 1,653 | 0 |
| val | 1.28 | 17.89% | 1.21 | 14.38% | 0.00% | 306 | 0 | 190 | 0 |
| test | 1.15 | 9.50% | 1.14 | 12.64% | 0.00% | 348 | 0 | 200 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,653 | 0.00% | 224 | 12.50% | 12.05% | 2.23% | 1.79% | 2.49% |
| val | 190 | 0.00% | 22 | 13.64% | 13.64% | 4.55% | 0.00% | 2.56% |
| test | 200 | 0.00% | 22 | 18.18% | 13.64% | 4.55% | 0.00% | 3.33% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 224 |
| val | 0 | 0 | 22 |
| test | 0 | 0 | 22 |

**Argument coref.** The string rule is `expand_argument_coreferents`: an argument surface that sits in exactly one cluster gains that cluster's other mentions, and a surface that sits in two clusters is skipped. The span rule matches the argument's offsets to one cluster. It still counts a pronoun whose surface is shared by two clusters.

| split | mentions the string rule adds | arguments skipped, 2+ clusters | arguments in one multi-mention cluster | other mentions of that cluster | argument spans in 2+ clusters |
| --- | --- | --- | --- | --- | --- |
| train | 0 | 0 | 0 | 0 | 0 |
| val | 0 | 0 | 0 | 0 | 0 |
| test | 0 | 0 | 0 | 0 | 0 |

### Entities

#### train

| label | count | share |
| --- | --- | --- |
| PERSON | 6,539 | 42.67% |
| ORGANIZATION | 3,356 | 21.90% |
| GEO | 2,936 | 19.16% |
| FACILITY | 811 | 5.29% |
| TIME | 633 | 4.13% |
| LOCATION | 517 | 3.37% |

6 further labels cover the remaining 531 (3.47%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 871 | 43.25% |
| ORGANIZATION | 408 | 20.26% |
| GEO | 371 | 18.42% |
| LOCATION | 115 | 5.71% |
| FACILITY | 107 | 5.31% |
| TIME | 77 | 3.82% |

5 further labels cover the remaining 65 (3.23%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 738 | 40.39% |
| ORGANIZATION | 415 | 22.71% |
| GEO | 364 | 19.92% |
| LOCATION | 87 | 4.76% |
| TIME | 79 | 4.32% |
| FACILITY | 73 | 4.00% |

3 further labels cover the remaining 71 (3.89%). The table keeps the most common labels until they cover 95%, and at most 100.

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
