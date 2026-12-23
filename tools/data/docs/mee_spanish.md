# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_spanish | train | 2,614 | 2,614 | 38,474 | 0 | 0 | 0 | 4,741 | 611 |
| mee_spanish | val | 327 | 327 | 4,634 | 0 | 0 | 0 | 581 | 97 |
| mee_spanish | test | 327 | 327 | 4,893 | 0 | 0 | 0 | 605 | 68 |

## mee_spanish

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2,614 | 2,614 | 87 | 150 | 316 | 38,474 | 0 | 0 | 0 | 4,741 | 611 |
| val | 327 | 327 | 90 | 154 | 248 | 4,634 | 0 | 0 | 0 | 581 | 97 |
| test | 327 | 327 | 86 | 147 | 304 | 4,893 | 0 | 0 | 0 | 605 | 68 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 21,266 | 44.30% |
| GEO | 11,971 | 24.94% |
| ORGANIZATION | 9,833 | 20.48% |
| FACILITY | 2,603 | 5.42% |

4 further labels cover the remaining 2,328 (4.85%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Personnel_End-Position | 1,049 | 17.30% |
| Personnel_Start-Position | 1,015 | 16.74% |
| Conflict_Attack | 900 | 14.84% |
| Movement_Transport | 869 | 14.33% |
| Life_Be-Born | 594 | 9.80% |
| Life_Die | 485 | 8.00% |
| Business_START-ORG | 223 | 3.68% |
| Life_Marry | 145 | 2.39% |
| Transaction_Transfer-Ownership | 140 | 2.31% |
| Life_Injure | 135 | 2.23% |
| Transaction_Transfer-Money | 123 | 2.03% |
| Contact_Meet | 123 | 2.03% |

4 further labels cover the remaining 263 (4.34%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Personnel_End-Position / Person | 107 | 13.34% |
| Conflict_Attack / Attacker | 103 | 12.84% |
| Personnel_Start-Position / Person | 92 | 11.47% |
| Movement_Transport / Agent | 76 | 9.48% |
| Life_Be-Born / Place | 70 | 8.73% |
| Life_Die / Agent | 61 | 7.61% |
| Personnel_Start-Position / Entity | 55 | 6.86% |
| Personnel_End-Position / Entity | 41 | 5.11% |
| Contact_Meet / Entity | 37 | 4.61% |
| Life_Marry / Person | 22 | 2.74% |
| Transaction_Transfer-Ownership / Buyer | 16 | 2.00% |
| Life_Be-Born / Person | 16 | 2.00% |
| Business_START-ORG / Agent | 15 | 1.87% |
| Movement_Transport / Origin | 12 | 1.50% |
| Conflict_Attack / Place | 11 | 1.37% |
| Movement_Transport / Destination | 10 | 1.25% |
| Conflict_Demonstrate / Entity | 6 | 0.75% |
| Life_Injure / Agent | 6 | 0.75% |
| Transaction_Transfer-Ownership / Artifact | 5 | 0.62% |
| Life_Die / Place | 5 | 0.62% |

12 further labels cover the remaining 36 (4.49%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| spa | 2,610 | 326 | 327 | 3,263 | 99.85% |
| und | 4 | 1 | 0 | 5 | 0.15% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 327 |
| test_unique_inputs | 327 |
| train_records | 2,614 |
| train_unique_inputs | 2,614 |
| val_records | 327 |
| val_unique_inputs | 327 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0345 | 38,474 / 4,634 | GEO 25%→23%, ORGANIZATION 20%→22%, PERSON 44%→46%, VEHICLE 1%→1%, LOCATION 3%→3% |
| entities (per mention) | train / test | 0.0232 | 38,474 / 4,893 | ORGANIZATION 20%→19%, LOCATION 3%→5%, GEO 25%→25%, PERSON 44%→45%, VEHICLE 1%→2% |
| entities (per mention) | val / test | 0.0433 | 4,634 / 4,893 | ORGANIZATION 22%→19%, GEO 23%→25%, LOCATION 3%→5%, VEHICLE 1%→2%, PERSON 46%→45% |
| event types (per trigger mention) | train / val | 0.0640 | 4,856 / 590 | Conflict_Attack 15%→16%, Personnel_End-Position 18%→16%, Movement_Transport 14%→13%, Life_Die 8%→9%, Personnel_Start-Position 17%→16% |
| event types (per trigger mention) | train / test | 0.0671 | 4,856 / 618 | Personnel_Start-Position 17%→15%, Movement_Transport 14%→16%, Justice_Arrest-Jail 1%→3%, Personnel_End-Position 18%→16%, Life_Marry 2%→3% |
| event types (per trigger mention) | val / test | 0.0798 | 590 / 618 | Movement_Transport 13%→16%, Life_Be-Born 11%→9%, Conflict_Attack 16%→15%, Justice_Arrest-Jail 1%→3%, Life_Die 9%→8% |
| event roles (per argument) | train / val | 0.1376 | 634 / 98 | Agent 21%→11%, Attacker 12%→19%, Entity 17%→20%, Beneficiary 0%→2%, Destination 2%→0% |
| event roles (per argument) | train / test | 0.1857 WARN | 634 / 70 | Person 31%→17%, Place 11%→21%, Agent 21%→29%, Destination 2%→0%, Giver 1%→0% |
| event roles (per argument) | val / test | 0.2837 WARN | 98 / 70 | Agent 11%→29%, Person 32%→17%, Place 11%→21%, Attacker 19%→11%, Entity 20%→17% |

Thin support in val, event types (per trigger mention): 4 label(s) under 10 gold. Life_Divorce ×3, Contact_Phone-Write ×4, Justice_Arrest-Jail ×7, Life_Injure ×8.
Thin support in val, event roles (per argument): 4 label(s) under 10 gold. Origin ×1, Artifact ×1, Beneficiary ×2, Buyer ×2.
Thin support in test, event types (per trigger mention): 3 label(s) under 10 gold. Life_Divorce ×4, Contact_Phone-Write ×7, Conflict_Demonstrate ×7.
Thin support in test, event roles (per argument): 4 label(s) under 10 gold. Artifact ×1, Buyer ×1, Origin ×1, Attacker ×8.

### Events

**train.** 4,856 instances in 2,417 records, 0 triggerless. Trigger gold 4,741. Argument gold 611. Arguments per instance, mean 0.13. Trigger length in whitespace tokens, mean 1.01, single-token share 99.4%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Personnel_End-Position | 854 | 17.59% |
| Personnel_Start-Position | 831 | 17.11% |
| Conflict_Attack | 711 | 14.64% |
| Movement_Transport | 694 | 14.29% |
| Life_Be-Born | 476 | 9.80% |
| Life_Die | 383 | 7.89% |
| Business_START-ORG | 179 | 3.69% |
| Life_Injure | 117 | 2.41% |
| Life_Marry | 108 | 2.22% |
| Transaction_Transfer-Ownership | 106 | 2.18% |
| Transaction_Transfer-Money | 100 | 2.06% |
| Contact_Meet | 93 | 1.92% |

4 further labels cover the remaining 204 (4.20%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 590 instances in 295 records, 0 triggerless. Trigger gold 581. Argument gold 97. Arguments per instance, mean 0.17. Trigger length in whitespace tokens, mean 1.00, single-token share 99.8%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Conflict_Attack | 97 | 16.44% |
| Personnel_End-Position | 95 | 16.10% |
| Personnel_Start-Position | 94 | 15.93% |
| Movement_Transport | 76 | 12.88% |
| Life_Be-Born | 63 | 10.68% |
| Life_Die | 54 | 9.15% |
| Business_START-ORG | 25 | 4.24% |
| Life_Marry | 16 | 2.71% |
| Transaction_Transfer-Ownership | 16 | 2.71% |
| Contact_Meet | 11 | 1.86% |
| Conflict_Demonstrate | 11 | 1.86% |
| Transaction_Transfer-Money | 10 | 1.69% |

4 further labels cover the remaining 22 (3.73%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 618 instances in 298 records, 0 triggerless. Trigger gold 605. Argument gold 68. Arguments per instance, mean 0.11. Trigger length in whitespace tokens, mean 1.00, single-token share 99.8%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Personnel_End-Position | 100 | 16.18% |
| Movement_Transport | 99 | 16.02% |
| Conflict_Attack | 92 | 14.89% |
| Personnel_Start-Position | 90 | 14.56% |
| Life_Be-Born | 55 | 8.90% |
| Life_Die | 48 | 7.77% |
| Life_Marry | 21 | 3.40% |
| Business_START-ORG | 19 | 3.07% |
| Contact_Meet | 19 | 3.07% |
| Transaction_Transfer-Ownership | 18 | 2.91% |
| Justice_Arrest-Jail | 16 | 2.59% |
| Transaction_Transfer-Money | 13 | 2.10% |

4 further labels cover the remaining 28 (4.53%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0 | 634 | 0.00% | 0 | 0 | 0 | 0 | 634 | 0 |
| val | 0 | 98 | 0.00% | 0 | 0 | 0 | 0 | 98 | 0 |
| test | 0 | 70 | 0.00% | 0 | 0 | 0 | 0 | 70 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 194 | 0.00% | 0 |
| Agent | 0 | 132 | 0.00% | 0 |
| Entity | 0 | 108 | 0.00% | 0 |
| Attacker | 0 | 76 | 0.00% | 0 |
| Place | 0 | 72 | 0.00% | 0 |
| Buyer | 0 | 13 | 0.00% | 0 |
| Destination | 0 | 10 | 0.00% | 0 |
| Origin | 0 | 10 | 0.00% | 0 |
| Artifact | 0 | 5 | 0.00% | 0 |
| Giver | 0 | 5 | 0.00% | 0 |
| Victim | 0 | 4 | 0.00% | 0 |
| Target | 0 | 3 | 0.00% | 0 |
| Beneficiary | 0 | 2 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 31 | 0.00% | 0 |
| Entity | 0 | 20 | 0.00% | 0 |
| Attacker | 0 | 19 | 0.00% | 0 |
| Agent | 0 | 11 | 0.00% | 0 |
| Place | 0 | 11 | 0.00% | 0 |
| Beneficiary | 0 | 2 | 0.00% | 0 |
| Buyer | 0 | 2 | 0.00% | 0 |
| Artifact | 0 | 1 | 0.00% | 0 |
| Origin | 0 | 1 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Agent | 0 | 20 | 0.00% | 0 |
| Place | 0 | 15 | 0.00% | 0 |
| Entity | 0 | 12 | 0.00% | 0 |
| Person | 0 | 12 | 0.00% | 0 |
| Attacker | 0 | 8 | 0.00% | 0 |
| Artifact | 0 | 1 | 0.00% | 0 |
| Buyer | 0 | 1 | 0.00% | 0 |
| Origin | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.19 | 14.37% | 1.49 | 29.81% | 1.77% | 634 | 0 | 4,856 | 0 |
| val | 1.18 | 13.08% | 1.21 | 14.29% | 1.31% | 98 | 0 | 590 | 0 |
| test | 1.16 | 11.55% | 1.44 | 30.00% | 1.74% | 70 | 0 | 618 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 4,856 | 0.00% | 1,163 | 2.15% | 2.15% | 1.81% | 1.12% | 0.41% |
| val | 590 | 0.00% | 124 | 0.81% | 0.81% | 0.81% | 0.81% | 0.34% |
| test | 618 | 0.00% | 154 | 0.65% | 0.65% | 0.65% | 0.00% | 0.34% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 1,163 |
| val | 0 | 0 | 124 |
| test | 0 | 0 | 154 |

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
| PERSON | 16,971 | 44.11% |
| GEO | 9,721 | 25.27% |
| ORGANIZATION | 7,873 | 20.46% |
| FACILITY | 2,084 | 5.42% |

4 further labels cover the remaining 1,825 (4.74%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 2,110 | 45.53% |
| GEO | 1,051 | 22.68% |
| ORGANIZATION | 1,035 | 22.33% |
| FACILITY | 247 | 5.33% |

3 further labels cover the remaining 191 (4.12%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 2,185 | 44.66% |
| GEO | 1,199 | 24.50% |
| ORGANIZATION | 925 | 18.90% |
| FACILITY | 272 | 5.56% |
| LOCATION | 221 | 4.52% |

2 further labels cover the remaining 91 (1.86%). The table keeps the most common labels until they cover 95%, and at most 100.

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
