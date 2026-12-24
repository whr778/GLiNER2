# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_hindi | train | 1,195 | 1,195 | 14,975 | 0 | 0 | 0 | 1,362 | 1,666 |
| mee_hindi | val | 149 | 149 | 1,893 | 0 | 0 | 0 | 171 | 202 |
| mee_hindi | test | 150 | 150 | 1,925 | 0 | 0 | 0 | 167 | 208 |

## mee_hindi

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,195 | 1,195 | 77 | 129 | 341 | 14,975 | 0 | 0 | 0 | 1,362 | 1,666 |
| val | 149 | 149 | 79 | 138 | 240 | 1,893 | 0 | 0 | 0 | 171 | 202 |
| test | 150 | 150 | 78 | 141 | 271 | 1,925 | 0 | 0 | 0 | 167 | 208 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 9,408 | 50.06% |
| GEO | 4,989 | 26.55% |
| ORGANIZATION | 2,690 | 14.31% |
| FACILITY | 993 | 5.28% |

3 further labels cover the remaining 713 (3.79%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 377 | 20.96% |
| Movement_Transport | 276 | 15.34% |
| Conflict_Attack | 225 | 12.51% |
| Life_Die | 185 | 10.28% |
| Personnel_Start-Position | 179 | 9.95% |
| Business_START-ORG | 93 | 5.17% |
| Personnel_End-Position | 78 | 4.34% |
| Contact_Meet | 67 | 3.72% |
| Life_Marry | 66 | 3.67% |
| Conflict_Demonstrate | 59 | 3.28% |
| Transaction_Transfer-Ownership | 51 | 2.83% |
| Transaction_Transfer-Money | 39 | 2.17% |
| Contact_Phone-Write | 38 | 2.11% |

3 further labels cover the remaining 66 (3.67%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 501 | 23.76% |
| Life_Be-Born / Place | 262 | 12.42% |
| Movement_Transport / Destination | 143 | 6.78% |
| Conflict_Attack / Attacker | 117 | 5.55% |
| Personnel_Start-Position / Person | 115 | 5.45% |
| Life_Die / Agent | 108 | 5.12% |
| Life_Marry / Person | 77 | 3.65% |
| Conflict_Attack / Place | 70 | 3.32% |
| Personnel_End-Position / Person | 69 | 3.27% |
| Personnel_Start-Position / Entity | 67 | 3.18% |
| Life_Die / Victim | 62 | 2.94% |
| Movement_Transport / Agent | 57 | 2.70% |
| Conflict_Attack / Target | 54 | 2.56% |
| Business_START-ORG / Agent | 42 | 1.99% |
| Business_START-ORG / Organization | 36 | 1.71% |
| Personnel_Start-Position / Place | 31 | 1.47% |
| Business_START-ORG / Place | 31 | 1.47% |
| Personnel_End-Position / Place | 24 | 1.14% |
| Contact_Meet / Entity | 24 | 1.14% |
| Personnel_End-Position / Entity | 23 | 1.09% |
| Conflict_Demonstrate / Place | 17 | 0.81% |
| Life_Die / Place | 16 | 0.76% |
| Conflict_Demonstrate / Entity | 16 | 0.76% |
| Movement_Transport / Origin | 15 | 0.71% |
| Contact_Phone-Write / Entity | 12 | 0.57% |
| Transaction_Transfer-Ownership / Place | 11 | 0.52% |
| Transaction_Transfer-Ownership / Seller | 10 | 0.47% |

18 further labels cover the remaining 99 (4.69%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| hin | 1,189 | 149 | 149 | 1,487 | 99.53% |
| eng | 4 | 0 | 1 | 5 | 0.33% |
| mar | 1 | 0 | 0 | 1 | 0.07% |
| und | 1 | 0 | 0 | 1 | 0.07% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 150 |
| test_unique_inputs | 150 |
| train_records | 1,195 |
| train_unique_inputs | 1,195 |
| val_records | 149 |
| val_unique_inputs | 149 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0168 | 14,975 / 1,893 | LOCATION 3%→5%, ORGANIZATION 14%→13%, PERSON 51%→51%, VEHICLE 0%→1%, GEO 26%→26% |
| entities (per mention) | train / test | 0.0740 | 14,975 / 1,925 | PERSON 51%→44%, GEO 26%→29%, FACILITY 5%→7%, ORGANIZATION 14%→16%, LOCATION 3%→4% |
| entities (per mention) | val / test | 0.0830 | 1,893 / 1,925 | PERSON 51%→44%, ORGANIZATION 13%→16%, GEO 26%→29%, FACILITY 5%→7%, LOCATION 5%→4% |
| event types (per trigger mention) | train / val | 0.1742 WARN | 1,445 / 173 | Movement_Transport 14%→25%, Business_START-ORG 6%→2%, Life_Be-Born 20%→24%, Conflict_Demonstrate 3%→1%, Life_Die 10%→8% |
| event types (per trigger mention) | train / test | 0.1327 | 1,445 / 181 | Contact_Phone-Write 2%→6%, Life_Marry 4%→1%, Conflict_Attack 13%→10%, Contact_Meet 4%→1%, Personnel_Start-Position 10%→12% |
| event types (per trigger mention) | val / test | 0.2321 WARN | 173 / 181 | Movement_Transport 25%→16%, Contact_Phone-Write 0%→6%, Life_Marry 6%→1%, Life_Die 8%→12%, Personnel_Start-Position 8%→12% |
| event roles (per argument) | train / val | 0.0833 | 1,694 / 202 | Destination 6%→13%, Place 23%→21%, Agent 11%→9%, Person 37%→38%, Attacker 6%→5% |
| event roles (per argument) | train / test | 0.0700 | 1,694 / 213 | Agent 11%→7%, Place 23%→26%, Origin 0%→3%, Organization 2%→1%, Entity 7%→8% |
| event roles (per argument) | val / test | 0.1034 | 202 / 213 | Destination 13%→6%, Place 21%→26%, Agent 9%→7%, Origin 1%→3%, Entity 6%→8% |

Thin support in val, entities (per mention): 1 label(s) under 10 gold. WEAPON ×1.
Thin support in val, event types (per trigger mention): 9 label(s) under 10 gold. Conflict_Demonstrate ×1, Transaction_Transfer-Money ×1, Justice_Arrest-Jail ×2, Life_Divorce ×2, Transaction_Transfer-Ownership ×3, Life_Injure ×4, Business_START-ORG ×4, Personnel_End-Position ×6, Contact_Meet ×7.
Thin support in val, event roles (per argument): 4 label(s) under 10 gold. Origin ×2, Organization ×3, Victim ×5, Target ×5.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. WEAPON ×1, VEHICLE ×2.
Thin support in test, event types (per trigger mention): 8 label(s) under 10 gold. Life_Marry ×1, Contact_Meet ×2, Life_Injure ×4, Transaction_Transfer-Money ×4, Transaction_Transfer-Ownership ×5, Personnel_End-Position ×7, Conflict_Demonstrate ×8, Business_START-ORG ×9.
Thin support in test, event roles (per argument): 8 label(s) under 10 gold. Buyer ×1, Beneficiary ×1, Recipient ×1, Seller ×2, Organization ×2, Target ×5, Origin ×6, Victim ×6.

### Events

**train.** 1,445 instances in 955 records, 0 triggerless. Trigger gold 1,362. Argument gold 1,666. Arguments per instance, mean 1.17. Trigger length in whitespace tokens, mean 1.09, single-token share 95.6%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 296 | 20.48% |
| Movement_Transport | 204 | 14.12% |
| Conflict_Attack | 186 | 12.87% |
| Life_Die | 149 | 10.31% |
| Personnel_Start-Position | 143 | 9.90% |
| Business_START-ORG | 80 | 5.54% |
| Personnel_End-Position | 65 | 4.50% |
| Contact_Meet | 58 | 4.01% |
| Life_Marry | 55 | 3.81% |
| Conflict_Demonstrate | 50 | 3.46% |
| Transaction_Transfer-Ownership | 43 | 2.98% |
| Transaction_Transfer-Money | 34 | 2.35% |
| Contact_Phone-Write | 28 | 1.94% |

3 further labels cover the remaining 54 (3.74%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 173 instances in 117 records, 0 triggerless. Trigger gold 171. Argument gold 202. Arguments per instance, mean 1.17. Trigger length in whitespace tokens, mean 1.08, single-token share 94.2%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Movement_Transport | 43 | 24.86% |
| Life_Be-Born | 41 | 23.70% |
| Conflict_Attack | 21 | 12.14% |
| Life_Die | 14 | 8.09% |
| Personnel_Start-Position | 14 | 8.09% |
| Life_Marry | 10 | 5.78% |
| Contact_Meet | 7 | 4.05% |
| Personnel_End-Position | 6 | 3.47% |
| Life_Injure | 4 | 2.31% |
| Business_START-ORG | 4 | 2.31% |
| Transaction_Transfer-Ownership | 3 | 1.73% |

4 further labels cover the remaining 6 (3.47%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 181 instances in 123 records, 0 triggerless. Trigger gold 167. Argument gold 208. Arguments per instance, mean 1.18. Trigger length in whitespace tokens, mean 1.11, single-token share 92.8%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 40 | 22.10% |
| Movement_Transport | 29 | 16.02% |
| Life_Die | 22 | 12.15% |
| Personnel_Start-Position | 22 | 12.15% |
| Conflict_Attack | 18 | 9.94% |
| Contact_Phone-Write | 10 | 5.52% |
| Business_START-ORG | 9 | 4.97% |
| Conflict_Demonstrate | 8 | 4.42% |
| Personnel_End-Position | 7 | 3.87% |
| Transaction_Transfer-Ownership | 5 | 2.76% |
| Life_Injure | 4 | 2.21% |

3 further labels cover the remaining 7 (3.87%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1 | 1,694 | 0.06% | 0 | 1 | 1 | 1 | 1,691 | 0 |
| val | 0 | 202 | 0.00% | 0 | 0 | 1 | 1 | 200 | 0 |
| test | 0 | 213 | 0.00% | 0 | 0 | 0 | 0 | 213 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 620 | 0.00% | 0 |
| Place | 0 | 391 | 0.00% | 0 |
| Agent | 1 | 184 | 0.54% | 0 |
| Entity | 0 | 113 | 0.00% | 0 |
| Destination | 0 | 104 | 0.00% | 0 |
| Attacker | 0 | 96 | 0.00% | 0 |
| Victim | 0 | 54 | 0.00% | 0 |
| Target | 0 | 44 | 0.00% | 0 |
| Organization | 0 | 31 | 0.00% | 0 |
| Beneficiary | 0 | 12 | 0.00% | 0 |
| Recipient | 0 | 8 | 0.00% | 0 |
| Seller | 0 | 8 | 0.00% | 0 |
| Buyer | 0 | 7 | 0.00% | 0 |
| Origin | 0 | 7 | 0.00% | 0 |
| Vehicle | 0 | 6 | 0.00% | 0 |
| Giver | 0 | 5 | 0.00% | 0 |
| Instrument | 0 | 3 | 0.00% | 0 |
| Artifact | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 76 | 0.00% | 0 |
| Place | 0 | 43 | 0.00% | 0 |
| Destination | 0 | 26 | 0.00% | 0 |
| Agent | 0 | 19 | 0.00% | 0 |
| Entity | 0 | 13 | 0.00% | 0 |
| Attacker | 0 | 10 | 0.00% | 0 |
| Target | 0 | 5 | 0.00% | 0 |
| Victim | 0 | 5 | 0.00% | 0 |
| Organization | 0 | 3 | 0.00% | 0 |
| Origin | 0 | 2 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 79 | 0.00% | 0 |
| Place | 0 | 55 | 0.00% | 0 |
| Entity | 0 | 16 | 0.00% | 0 |
| Agent | 0 | 15 | 0.00% | 0 |
| Destination | 0 | 13 | 0.00% | 0 |
| Attacker | 0 | 11 | 0.00% | 0 |
| Origin | 0 | 6 | 0.00% | 0 |
| Victim | 0 | 6 | 0.00% | 0 |
| Target | 0 | 5 | 0.00% | 0 |
| Organization | 0 | 2 | 0.00% | 0 |
| Seller | 0 | 2 | 0.00% | 0 |
| Beneficiary | 0 | 1 | 0.00% | 0 |
| Buyer | 0 | 1 | 0.00% | 0 |
| Recipient | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.28 | 20.97% | 1.47 | 29.69% | 0.00% | 1,694 | 0 | 1,445 | 0 |
| val | 1.15 | 13.87% | 1.46 | 30.20% | 0.00% | 202 | 0 | 173 | 0 |
| test | 1.35 | 22.65% | 1.37 | 23.00% | 0.00% | 213 | 0 | 181 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,445 | 0.00% | 296 | 7.43% | 6.76% | 5.74% | 5.07% | 2.30% |
| val | 173 | 0.00% | 14 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| test | 181 | 0.00% | 39 | 5.13% | 5.13% | 5.13% | 5.13% | 1.63% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 296 |
| val | 0 | 0 | 14 |
| test | 0 | 0 | 39 |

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
| PERSON | 7,610 | 50.82% |
| GEO | 3,933 | 26.26% |
| ORGANIZATION | 2,130 | 14.22% |
| FACILITY | 757 | 5.06% |

3 further labels cover the remaining 545 (3.64%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 957 | 50.55% |
| GEO | 500 | 26.41% |
| ORGANIZATION | 245 | 12.94% |
| FACILITY | 94 | 4.97% |
| LOCATION | 86 | 4.54% |

2 further labels cover the remaining 11 (0.58%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 841 | 43.69% |
| GEO | 556 | 28.88% |
| ORGANIZATION | 315 | 16.36% |
| FACILITY | 142 | 7.38% |

3 further labels cover the remaining 71 (3.69%). The table keeps the most common labels until they cover 95%, and at most 100.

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
