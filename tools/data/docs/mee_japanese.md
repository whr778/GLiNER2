# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_japanese | train | 1,177 | 1,177 | 15,325 | 0 | 0 | 0 | 1,680 | 2,675 |
| mee_japanese | val | 147 | 147 | 2,014 | 0 | 0 | 0 | 199 | 325 |
| mee_japanese | test | 147 | 147 | 1,827 | 0 | 0 | 0 | 197 | 340 |

## mee_japanese

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,177 | 1,177 | 157 | 294 | 455 | 15,325 | 0 | 0 | 0 | 1,680 | 2,675 |
| val | 147 | 147 | 173 | 313 | 422 | 2,014 | 0 | 0 | 0 | 199 | 325 |
| test | 147 | 147 | 153 | 287 | 449 | 1,827 | 0 | 0 | 0 | 197 | 340 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 8,149 | 42.52% |
| ORGANIZATION | 4,180 | 21.81% |
| GEO | 3,671 | 19.15% |
| FACILITY | 991 | 5.17% |
| TIME | 789 | 4.12% |
| LOCATION | 719 | 3.75% |

6 further labels cover the remaining 667 (3.48%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 544 | 25.70% |
| Personnel_End-Position | 373 | 17.62% |
| Personnel_Start-Position | 283 | 13.37% |
| Movement_Transport | 219 | 10.34% |
| Conflict_Attack | 189 | 8.93% |
| Life_Die | 135 | 6.38% |
| Business_START-ORG | 76 | 3.59% |
| Life_Marry | 52 | 2.46% |
| Transaction_Transfer-Ownership | 47 | 2.22% |
| Transaction_Transfer-Money | 47 | 2.22% |
| Contact_Phone-Write | 38 | 1.79% |
| Life_Injure | 31 | 1.46% |

5 further labels cover the remaining 83 (3.92%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 677 | 19.95% |
| Life_Be-Born / Place | 544 | 16.03% |
| Life_Be-Born / Time | 389 | 11.46% |
| Personnel_End-Position / Entity | 307 | 9.05% |
| Personnel_End-Position / Person | 218 | 6.42% |
| Personnel_Start-Position / Entity | 142 | 4.18% |
| Personnel_End-Position / Time | 128 | 3.77% |
| Personnel_Start-Position / Person | 117 | 3.45% |
| Personnel_Start-Position / Time | 91 | 2.68% |
| Personnel_Start-Position / Position | 71 | 2.09% |
| Movement_Transport / Agent | 67 | 1.97% |
| Movement_Transport / Destination | 66 | 1.94% |
| Business_START-ORG / Agent | 64 | 1.89% |
| Life_Marry / Person | 51 | 1.50% |
| Life_Die / Victim | 49 | 1.44% |
| Life_Die / Time | 36 | 1.06% |
| Business_START-ORG / Time | 36 | 1.06% |
| Business_START-ORG / Organization | 30 | 0.88% |
| Movement_Transport / Origin | 30 | 0.88% |
| Life_Die / Agent | 28 | 0.82% |
| Movement_Transport / Time | 27 | 0.80% |
| Contact_Meet / Entity | 19 | 0.56% |
| Life_Die / Place | 18 | 0.53% |
| Life_Marry / Time | 18 | 0.53% |
| Personnel_Start-Position / Place | 17 | 0.50% |

44 further labels cover the remaining 154 (4.54%). The table keeps the most common labels until they cover 95%, and at most 100.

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
| entities (per mention) | train / val | 0.0304 | 15,325 / 2,014 | LOCATION 3%→6%, ORGANIZATION 22%→20%, GEO 19%→18%, PERSON 43%→43%, TIME 4%→4% |
| entities (per mention) | train / test | 0.0380 | 15,325 / 1,827 | PERSON 43%→40%, LOCATION 3%→5%, FACILITY 5%→4%, ORGANIZATION 22%→23%, GEO 19%→20% |
| entities (per mention) | val / test | 0.0532 | 2,014 / 1,827 | PERSON 43%→40%, ORGANIZATION 20%→23%, GEO 18%→20%, FACILITY 5%→4%, LOCATION 6%→5% |
| event types (per trigger mention) | train / val | 0.0807 | 1,713 / 206 | Conflict_Attack 10%→7%, Life_Marry 2%→5%, Transaction_Transfer-Money 2%→3%, Contact_Phone-Write 2%→3%, Movement_Transport 11%→10% |
| event types (per trigger mention) | train / test | 0.1384 | 1,713 / 198 | Conflict_Attack 10%→4%, Personnel_Start-Position 13%→18%, Life_Be-Born 25%→29%, Movement_Transport 11%→7%, Personnel_End-Position 17%→20% |
| event types (per trigger mention) | val / test | 0.1438 | 206 / 198 | Personnel_Start-Position 13%→18%, Personnel_End-Position 17%→20%, Life_Be-Born 26%→29%, Life_Marry 5%→2%, Conflict_Attack 7%→4% |
| event roles (per argument) | train / val | 0.0394 | 2,714 / 332 | Position 2%→4%, Place 18%→17%, Organization 1%→2%, Money 0%→1%, Agent 5%→5% |
| event roles (per argument) | train / test | 0.0709 | 2,714 / 348 | Entity 14%→16%, Agent 5%→3%, Place 18%→20%, Destination 2%→0%, Person 32%→33% |
| event roles (per argument) | val / test | 0.0823 | 332 / 348 | Place 17%→20%, Entity 14%→16%, Agent 5%→3%, Destination 2%→0%, Time 21%→23% |

Thin support in val, entities (per mention): 3 label(s) under 10 gold. NUMBER ×1, WEAPON ×2, MONEY ×3.
Thin support in val, event types (per trigger mention): 9 label(s) under 10 gold. Conflict_Demonstrate ×1, Life_Injure ×1, Life_Divorce ×2, Justice_Arrest-Jail ×2, Contact_Meet ×4, Transaction_Transfer-Ownership ×4, Contact_Phone-Write ×6, Business_START-ORG ×7, Transaction_Transfer-Money ×7.
Thin support in val, event roles (per argument): 9 label(s) under 10 gold. Attacker ×1, Target ×1, Instrument ×1, Origin ×2, Artifact ×2, Money ×3, Organization ×5, Destination ×6, Victim ×7.
Thin support in test, entities (per mention): 1 label(s) under 10 gold. WEAPON ×5.
Thin support in test, event types (per trigger mention): 10 label(s) under 10 gold. Life_Divorce ×2, Transaction_Transfer-Ownership ×2, Conflict_Demonstrate ×2, Justice_Arrest-Jail ×2, Life_Injure ×3, Transaction_Transfer-Money ×3, Contact_Phone-Write ×3, Life_Marry ×4, Business_START-ORG ×7, Conflict_Attack ×8.
Thin support in test, event roles (per argument): 6 label(s) under 10 gold. Destination ×1, Origin ×2, Organization ×3, Victim ×5, Position ×9, Agent ×9.

### Events

**train.** 1,739 instances in 1,041 records, 26 triggerless. Trigger gold 1,680. Argument gold 2,675. Arguments per instance, mean 1.56. Trigger length in whitespace tokens, mean 1.85, single-token share 40.8%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 432 | 25.22% |
| Personnel_End-Position | 299 | 17.45% |
| Personnel_Start-Position | 222 | 12.96% |
| Movement_Transport | 185 | 10.80% |
| Conflict_Attack | 167 | 9.75% |
| Life_Die | 106 | 6.19% |
| Business_START-ORG | 62 | 3.62% |
| Transaction_Transfer-Ownership | 41 | 2.39% |
| Life_Marry | 38 | 2.22% |
| Transaction_Transfer-Money | 37 | 2.16% |
| Contact_Phone-Write | 29 | 1.69% |
| Life_Injure | 27 | 1.58% |

5 further labels cover the remaining 68 (3.97%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 209 instances in 127 records, 3 triggerless. Trigger gold 199. Argument gold 325. Arguments per instance, mean 1.59. Trigger length in whitespace tokens, mean 1.89, single-token share 43.7%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 54 | 26.21% |
| Personnel_End-Position | 34 | 16.50% |
| Personnel_Start-Position | 26 | 12.62% |
| Movement_Transport | 20 | 9.71% |
| Life_Die | 14 | 6.80% |
| Conflict_Attack | 14 | 6.80% |
| Life_Marry | 10 | 4.85% |
| Business_START-ORG | 7 | 3.40% |
| Transaction_Transfer-Money | 7 | 3.40% |
| Contact_Phone-Write | 6 | 2.91% |
| Contact_Meet | 4 | 1.94% |

5 further labels cover the remaining 10 (4.85%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 204 instances in 123 records, 6 triggerless. Trigger gold 197. Argument gold 340. Arguments per instance, mean 1.71. Trigger length in whitespace tokens, mean 1.91, single-token share 38.9%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 58 | 29.29% |
| Personnel_End-Position | 40 | 20.20% |
| Personnel_Start-Position | 35 | 17.68% |
| Life_Die | 15 | 7.58% |
| Movement_Transport | 14 | 7.07% |
| Conflict_Attack | 8 | 4.04% |
| Business_START-ORG | 7 | 3.54% |
| Life_Marry | 4 | 2.02% |
| Life_Injure | 3 | 1.52% |
| Transaction_Transfer-Money | 3 | 1.52% |
| Contact_Phone-Write | 3 | 1.52% |

5 further labels cover the remaining 8 (4.04%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 5 | 2,714 | 0.18% | 5 | 0 | 25 | 51 | 2,633 | 0 |
| val | 1 | 332 | 0.30% | 1 | 0 | 2 | 5 | 324 | 0 |
| test | 1 | 348 | 0.29% | 1 | 0 | 2 | 3 | 342 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 1 | 856 | 0.12% | 0 |
| Time | 0 | 595 | 0.00% | 0 |
| Place | 1 | 483 | 0.21% | 0 |
| Entity | 2 | 375 | 0.53% | 0 |
| Agent | 1 | 138 | 0.72% | 0 |
| Destination | 0 | 59 | 0.00% | 0 |
| Position | 0 | 58 | 0.00% | 0 |
| Victim | 0 | 44 | 0.00% | 0 |
| Origin | 0 | 26 | 0.00% | 0 |
| Organization | 0 | 22 | 0.00% | 0 |
| Artifact | 0 | 15 | 0.00% | 0 |
| Giver | 0 | 10 | 0.00% | 0 |
| Instrument | 0 | 7 | 0.00% | 0 |
| Money | 0 | 6 | 0.00% | 0 |
| Recipient | 0 | 4 | 0.00% | 0 |
| Attacker | 0 | 3 | 0.00% | 0 |
| Buyer | 0 | 3 | 0.00% | 0 |
| Target | 0 | 3 | 0.00% | 0 |
| Vehicle | 0 | 3 | 0.00% | 0 |
| Beneficiary | 0 | 2 | 0.00% | 0 |
| Crime | 0 | 1 | 0.00% | 0 |
| Seller | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 105 | 0.00% | 0 |
| Time | 0 | 71 | 0.00% | 0 |
| Place | 1 | 55 | 1.82% | 0 |
| Entity | 0 | 46 | 0.00% | 0 |
| Agent | 0 | 15 | 0.00% | 0 |
| Position | 0 | 12 | 0.00% | 0 |
| Victim | 0 | 7 | 0.00% | 0 |
| Destination | 0 | 6 | 0.00% | 0 |
| Organization | 0 | 5 | 0.00% | 0 |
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
| Place | 0 | 69 | 0.00% | 0 |
| Entity | 0 | 57 | 0.00% | 0 |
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
| train | 1.64 | 23.87% | 1.19 | 15.25% | 0.09% | 2,714 | 0 | 1,713 | 0 |
| val | 1.80 | 30.24% | 1.21 | 14.46% | 0.19% | 332 | 0 | 206 | 0 |
| test | 1.51 | 19.19% | 1.14 | 12.64% | 0.00% | 348 | 0 | 198 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,739 | 0.00% | 233 | 12.02% | 11.59% | 2.15% | 1.72% | 2.40% |
| val | 209 | 0.00% | 23 | 17.39% | 17.39% | 8.70% | 4.35% | 3.15% |
| test | 204 | 0.00% | 22 | 18.18% | 13.64% | 4.55% | 0.00% | 3.25% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 228 |
| val | 0 | 0 | 23 |
| test | 0 | 0 | 21 |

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
| PERSON | 6,540 | 42.68% |
| ORGANIZATION | 3,357 | 21.91% |
| GEO | 2,936 | 19.16% |
| FACILITY | 811 | 5.29% |
| TIME | 633 | 4.13% |
| LOCATION | 517 | 3.37% |

6 further labels cover the remaining 531 (3.46%). The table keeps the most common labels until they cover 95%, and at most 100.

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
