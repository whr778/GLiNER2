# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_polish | train | 3,574 | 3,574 | 50,297 | 0 | 0 | 0 | 8,384 | 2,482 |
| mee_polish | val | 446 | 446 | 6,531 | 0 | 0 | 0 | 1,010 | 408 |
| mee_polish | test | 447 | 447 | 6,142 | 0 | 0 | 0 | 1,090 | 324 |

## mee_polish

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 3,574 | 3,574 | 70 | 123 | 279 | 50,297 | 0 | 0 | 0 | 8,384 | 2,482 |
| val | 446 | 446 | 71 | 129 | 262 | 6,531 | 0 | 0 | 0 | 1,010 | 408 |
| test | 447 | 447 | 69 | 117 | 249 | 6,142 | 0 | 0 | 0 | 1,090 | 324 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 24,564 | 39.01% |
| GEO | 20,129 | 31.97% |
| ORGANIZATION | 12,974 | 20.60% |
| FACILITY | 2,604 | 4.14% |

7 further labels cover the remaining 2,699 (4.29%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 2,327 | 21.40% |
| Life_Die | 1,879 | 17.28% |
| Conflict_Attack | 1,832 | 16.85% |
| Personnel_Start-Position | 1,728 | 15.89% |
| Movement_Transport | 1,280 | 11.77% |
| Transaction_Transfer-Ownership | 397 | 3.65% |
| Personnel_End-Position | 276 | 2.54% |
| Business_START-ORG | 269 | 2.47% |
| Life_Injure | 211 | 1.94% |
| Life_Marry | 166 | 1.53% |

6 further labels cover the remaining 510 (4.69%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 968 | 28.53% |
| Life_Die / Victim | 665 | 19.60% |
| Life_Be-Born / Place | 313 | 9.22% |
| Life_Be-Born / Time | 225 | 6.63% |
| Personnel_Start-Position / Person | 167 | 4.92% |
| Life_Die / Time | 127 | 3.74% |
| Life_Die / Place | 115 | 3.39% |
| Business_START-ORG / Organization | 72 | 2.12% |
| Personnel_Start-Position / Position | 46 | 1.36% |
| Business_START-ORG / Agent | 45 | 1.33% |
| Life_Injure / Victim | 45 | 1.33% |
| Conflict_Attack / Attacker | 43 | 1.27% |
| Personnel_Start-Position / Time | 42 | 1.24% |
| Personnel_Start-Position / Entity | 42 | 1.24% |
| Life_Marry / Person | 40 | 1.18% |
| Conflict_Attack / Target | 37 | 1.09% |
| Conflict_Attack / Place | 30 | 0.88% |
| Movement_Transport / Artifact | 30 | 0.88% |
| Justice_Arrest-Jail / Person | 30 | 0.88% |
| Business_START-ORG / Time | 24 | 0.71% |
| Life_Die / Agent | 22 | 0.65% |
| Personnel_End-Position / Person | 22 | 0.65% |
| Contact_Meet / Entity | 19 | 0.56% |
| Movement_Transport / Destination | 18 | 0.53% |
| Business_START-ORG / Place | 17 | 0.50% |
| Conflict_Attack / Time | 17 | 0.50% |
| Personnel_Start-Position / Place | 16 | 0.47% |

35 further labels cover the remaining 156 (4.60%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| pol | 3,572 | 445 | 447 | 4,464 | 99.93% |
| und | 2 | 1 | 0 | 3 | 0.07% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 447 |
| test_unique_inputs | 447 |
| train_records | 3,574 |
| train_unique_inputs | 3,574 |
| val_records | 446 |
| val_unique_inputs | 446 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0134 | 50,297 / 6,531 | PERSON 39%→38%, ORGANIZATION 21%→21%, VEHICLE 1%→1%, TIME 1%→1%, LOCATION 2%→2% |
| entities (per mention) | train / test | 0.0165 | 50,297 / 6,142 | ORGANIZATION 21%→20%, FACILITY 4%→5%, GEO 32%→31%, PERSON 39%→39%, LOCATION 2%→2% |
| entities (per mention) | val / test | 0.0255 | 6,531 / 6,142 | ORGANIZATION 21%→20%, PERSON 38%→39%, FACILITY 4%→5%, VEHICLE 1%→2%, GEO 32%→31% |
| event types (per trigger mention) | train / val | 0.0499 | 8,690 / 1,052 | Transaction_Transfer-Ownership 3%→6%, Movement_Transport 12%→10%, Life_Die 17%→16%, Life_Injure 2%→1%, Personnel_Start-Position 16%→17% |
| event types (per trigger mention) | train / test | 0.0484 | 8,690 / 1,133 | Life_Be-Born 22%→20%, Movement_Transport 12%→13%, Personnel_End-Position 3%→2%, Conflict_Demonstrate 1%→2%, Life_Marry 2%→1% |
| event types (per trigger mention) | val / test | 0.0818 | 1,052 / 1,133 | Movement_Transport 10%→13%, Life_Be-Born 22%→20%, Transaction_Transfer-Ownership 6%→4%, Life_Injure 1%→3%, Personnel_Start-Position 17%→15% |
| event roles (per argument) | train / val | 0.0838 | 2,609 / 435 | Victim 22%→17%, Time 13%→16%, Position 1%→3%, Person 37%→36%, Agent 2%→3% |
| event roles (per argument) | train / test | 0.1091 | 2,609 / 349 | Place 15%→19%, Person 37%→33%, Victim 22%→19%, Artifact 1%→3%, Time 13%→15% |
| event roles (per argument) | val / test | 0.1137 | 435 / 349 | Place 15%→19%, Victim 17%→19%, Person 36%→33%, Position 3%→1%, Destination 0%→2% |

Thin support in val, entities (per mention): 2 label(s) under 10 gold. MONEY ×1, WEAPON ×6.
Thin support in val, event types (per trigger mention): 4 label(s) under 10 gold. Contact_Phone-Write ×3, Life_Divorce ×4, Conflict_Demonstrate ×5, Transaction_Transfer-Money ×5.
Unseen in train, present in val, event roles (per argument): Seller ×2, Price ×2.
Thin support in val, event roles (per argument): 7 label(s) under 10 gold. Seller ×2, Buyer ×2, Price ×2, Target ×6, Artifact ×6, Attacker ×7, Entity ×7.
Thin support in test, entities (per mention): 1 label(s) under 10 gold. JOB ×3.
Thin support in test, event types (per trigger mention): 3 label(s) under 10 gold. Life_Divorce ×1, Contact_Phone-Write ×3, Life_Marry ×9.
Thin support in test, event roles (per argument): 9 label(s) under 10 gold. Instrument ×1, Origin ×2, Entity ×3, Position ×3, Target ×3, Organization ×4, Attacker ×4, Agent ×7, Destination ×7.

### Events

**train.** 8,690 instances in 3,230 records, 0 triggerless. Trigger gold 8,384. Argument gold 2,482. Arguments per instance, mean 0.30. Trigger length in whitespace tokens, mean 1.10, single-token share 90.6%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 1,873 | 21.55% |
| Life_Die | 1,515 | 17.43% |
| Conflict_Attack | 1,463 | 16.84% |
| Personnel_Start-Position | 1,377 | 15.85% |
| Movement_Transport | 1,021 | 11.75% |
| Transaction_Transfer-Ownership | 292 | 3.36% |
| Personnel_End-Position | 234 | 2.69% |
| Business_START-ORG | 215 | 2.47% |
| Life_Injure | 170 | 1.96% |
| Life_Marry | 138 | 1.59% |

6 further labels cover the remaining 392 (4.51%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 1,052 instances in 390 records, 0 triggerless. Trigger gold 1,010. Argument gold 408. Arguments per instance, mean 0.41. Trigger length in whitespace tokens, mean 1.09, single-token share 90.7%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 231 | 21.96% |
| Personnel_Start-Position | 176 | 16.73% |
| Conflict_Attack | 171 | 16.25% |
| Life_Die | 170 | 16.16% |
| Movement_Transport | 110 | 10.46% |
| Transaction_Transfer-Ownership | 61 | 5.80% |
| Business_START-ORG | 26 | 2.47% |
| Personnel_End-Position | 25 | 2.38% |
| Contact_Meet | 20 | 1.90% |
| Life_Marry | 19 | 1.81% |

6 further labels cover the remaining 43 (4.09%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 1,133 instances in 408 records, 0 triggerless. Trigger gold 1,090. Argument gold 324. Arguments per instance, mean 0.31. Trigger length in whitespace tokens, mean 1.09, single-token share 91.2%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 223 | 19.68% |
| Conflict_Attack | 198 | 17.48% |
| Life_Die | 194 | 17.12% |
| Personnel_Start-Position | 175 | 15.45% |
| Movement_Transport | 149 | 13.15% |
| Transaction_Transfer-Ownership | 44 | 3.88% |
| Life_Injure | 31 | 2.74% |
| Business_START-ORG | 28 | 2.47% |
| Contact_Meet | 19 | 1.68% |
| Conflict_Demonstrate | 18 | 1.59% |

6 further labels cover the remaining 54 (4.77%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0 | 2,609 | 0.00% | 0 | 0 | 0 | 0 | 2,609 | 0 |
| val | 0 | 435 | 0.00% | 0 | 0 | 0 | 0 | 435 | 0 |
| test | 0 | 349 | 0.00% | 0 | 0 | 0 | 0 | 349 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 965 | 0.00% | 0 |
| Victim | 0 | 569 | 0.00% | 0 |
| Place | 0 | 380 | 0.00% | 0 |
| Time | 0 | 352 | 0.00% | 0 |
| Agent | 0 | 63 | 0.00% | 0 |
| Entity | 0 | 63 | 0.00% | 0 |
| Organization | 0 | 56 | 0.00% | 0 |
| Position | 0 | 35 | 0.00% | 0 |
| Attacker | 0 | 32 | 0.00% | 0 |
| Artifact | 0 | 29 | 0.00% | 0 |
| Target | 0 | 28 | 0.00% | 0 |
| Destination | 0 | 11 | 0.00% | 0 |
| Buyer | 0 | 6 | 0.00% | 0 |
| Vehicle | 0 | 6 | 0.00% | 0 |
| Giver | 0 | 5 | 0.00% | 0 |
| Origin | 0 | 3 | 0.00% | 0 |
| Crime | 0 | 2 | 0.00% | 0 |
| Instrument | 0 | 2 | 0.00% | 0 |
| Money | 0 | 1 | 0.00% | 0 |
| Recipient | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 155 | 0.00% | 0 |
| Victim | 0 | 73 | 0.00% | 0 |
| Time | 0 | 69 | 0.00% | 0 |
| Place | 0 | 66 | 0.00% | 0 |
| Agent | 0 | 15 | 0.00% | 0 |
| Position | 0 | 13 | 0.00% | 0 |
| Organization | 0 | 12 | 0.00% | 0 |
| Attacker | 0 | 7 | 0.00% | 0 |
| Entity | 0 | 7 | 0.00% | 0 |
| Artifact | 0 | 6 | 0.00% | 0 |
| Target | 0 | 6 | 0.00% | 0 |
| Buyer | 0 | 2 | 0.00% | 0 |
| Price | 0 | 2 | 0.00% | 0 |
| Seller | 0 | 2 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 115 | 0.00% | 0 |
| Victim | 0 | 68 | 0.00% | 0 |
| Place | 0 | 67 | 0.00% | 0 |
| Time | 0 | 54 | 0.00% | 0 |
| Artifact | 0 | 11 | 0.00% | 0 |
| Agent | 0 | 7 | 0.00% | 0 |
| Destination | 0 | 7 | 0.00% | 0 |
| Attacker | 0 | 4 | 0.00% | 0 |
| Organization | 0 | 4 | 0.00% | 0 |
| Entity | 0 | 3 | 0.00% | 0 |
| Position | 0 | 3 | 0.00% | 0 |
| Target | 0 | 3 | 0.00% | 0 |
| Origin | 0 | 2 | 0.00% | 0 |
| Instrument | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.13 | 9.11% | 1.23 | 16.50% | 2.57% | 2,609 | 0 | 8,690 | 0 |
| val | 1.14 | 10.16% | 1.35 | 21.23% | 3.56% | 435 | 0 | 1,052 | 0 |
| test | 1.15 | 9.83% | 1.26 | 18.41% | 3.24% | 349 | 0 | 1,133 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 8,690 | 0.00% | 3,816 | 0.79% | 0.79% | 0.47% | 0.42% | 0.80% |
| val | 1,052 | 0.00% | 454 | 1.76% | 1.76% | 1.32% | 0.88% | 2.05% |
| test | 1,133 | 0.00% | 515 | 0.97% | 0.97% | 0.97% | 0.97% | 1.23% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 3,816 |
| val | 0 | 0 | 454 |
| test | 0 | 0 | 515 |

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
| PERSON | 19,636 | 39.04% |
| GEO | 16,116 | 32.04% |
| ORGANIZATION | 10,376 | 20.63% |
| FACILITY | 2,047 | 4.07% |

7 further labels cover the remaining 2,122 (4.22%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 2,506 | 38.37% |
| GEO | 2,087 | 31.96% |
| ORGANIZATION | 1,389 | 21.27% |
| FACILITY | 265 | 4.06% |

6 further labels cover the remaining 284 (4.35%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 2,422 | 39.43% |
| GEO | 1,926 | 31.36% |
| ORGANIZATION | 1,209 | 19.68% |
| FACILITY | 292 | 4.75% |

5 further labels cover the remaining 293 (4.77%). The table keeps the most common labels until they cover 95%, and at most 100.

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
