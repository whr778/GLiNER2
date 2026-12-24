# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_portuguese | train | 1,196 | 1,196 | 20,286 | 0 | 0 | 0 | 1,516 | 8,691 |
| mee_portuguese | val | 150 | 150 | 2,532 | 0 | 0 | 0 | 181 | 1,001 |
| mee_portuguese | test | 148 | 148 | 2,556 | 0 | 0 | 0 | 187 | 1,015 |

## mee_portuguese

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,196 | 1,196 | 81 | 137 | 292 | 20,286 | 0 | 0 | 0 | 1,516 | 8,691 |
| val | 150 | 150 | 79 | 137 | 226 | 2,532 | 0 | 0 | 0 | 181 | 1,001 |
| test | 148 | 148 | 83 | 144 | 226 | 2,556 | 0 | 0 | 0 | 187 | 1,015 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 9,784 | 38.56% |
| GEO | 5,017 | 19.77% |
| ORGANIZATION | 3,851 | 15.18% |
| TIME | 2,687 | 10.59% |
| FACILITY | 1,020 | 4.02% |
| LOCATION | 845 | 3.33% |
| NUMBER | 792 | 3.12% |
| VEHICLE | 758 | 2.99% |

3 further labels cover the remaining 620 (2.44%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 766 | 39.73% |
| Movement_Transport | 194 | 10.06% |
| Business_START-ORG | 190 | 9.85% |
| Life_Be-Born | 189 | 9.80% |
| Conflict_Attack | 146 | 7.57% |
| Life_Die | 144 | 7.47% |
| Personnel_End-Position | 123 | 6.38% |
| Life_Marry | 59 | 3.06% |
| Life_Injure | 30 | 1.56% |

8 further labels cover the remaining 87 (4.51%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position / Person | 3,835 | 31.72% |
| Life_Be-Born / Person | 965 | 7.98% |
| Business_START-ORG / Organization | 659 | 5.45% |
| Personnel_End-Position / Person | 589 | 4.87% |
| Personnel_Start-Position / Entity | 567 | 4.69% |
| Life_Die / Victim | 467 | 3.86% |
| Movement_Transport / Agent | 397 | 3.28% |
| Life_Be-Born / Place | 390 | 3.23% |
| Business_START-ORG / Place | 383 | 3.17% |
| Movement_Transport / Vehicle | 353 | 2.92% |
| Personnel_Start-Position / Time | 328 | 2.71% |
| Personnel_Start-Position / Place | 323 | 2.67% |
| Life_Marry / Person | 321 | 2.66% |
| Business_START-ORG / Agent | 305 | 2.52% |
| Movement_Transport / Destination | 235 | 1.94% |
| Movement_Transport / Origin | 192 | 1.59% |
| Business_START-ORG / Time | 162 | 1.34% |
| Conflict_Attack / Attacker | 146 | 1.21% |
| Life_Be-Born / Time | 141 | 1.17% |
| Conflict_Attack / Place | 139 | 1.15% |
| Life_Die / Place | 96 | 0.79% |
| Personnel_End-Position / Time | 95 | 0.79% |
| Conflict_Attack / Target | 92 | 0.76% |
| Life_Die / Time | 91 | 0.75% |
| Personnel_End-Position / Entity | 88 | 0.73% |
| Movement_Transport / Time | 85 | 0.70% |
| Life_Injure / Victim | 73 | 0.60% |

40 further labels cover the remaining 573 (4.74%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| por | 1,195 | 150 | 148 | 1,493 | 99.93% |
| und | 1 | 0 | 0 | 1 | 0.07% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 148 |
| test_unique_inputs | 148 |
| train_records | 1,196 |
| train_unique_inputs | 1,196 |
| val_records | 150 |
| val_unique_inputs | 150 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0433 | 20,286 / 2,532 | FACILITY 4%→6%, GEO 20%→18%, LOCATION 3%→4%, ORGANIZATION 15%→14%, TIME 11%→10% |
| entities (per mention) | train / test | 0.0303 | 20,286 / 2,556 | LOCATION 3%→5%, GEO 20%→19%, PERSON 38%→39%, TIME 11%→10%, VEHICLE 3%→2% |
| entities (per mention) | val / test | 0.0320 | 2,532 / 2,556 | FACILITY 6%→4%, VEHICLE 3%→2%, ORGANIZATION 14%→15%, PERSON 38%→39%, NUMBER 3%→3% |
| event types (per trigger mention) | train / val | 0.0953 | 1,558 / 183 | Conflict_Attack 7%→11%, Life_Die 8%→5%, Life_Be-Born 9%→12%, Personnel_Start-Position 39%→37%, Life_Injure 2%→1% |
| event types (per trigger mention) | train / test | 0.1141 | 1,558 / 187 | Personnel_Start-Position 39%→45%, Life_Die 8%→4%, Business_START-ORG 10%→7%, Personnel_End-Position 6%→9%, Movement_Transport 10%→12% |
| event types (per trigger mention) | val / test | 0.1652 WARN | 183 / 187 | Personnel_Start-Position 37%→45%, Conflict_Attack 11%→6%, Business_START-ORG 11%→7%, Personnel_End-Position 5%→9%, Movement_Transport 9%→12% |
| event roles (per argument) | train / val | 0.0508 | 9,799 / 1,134 | Victim 5%→2%, Person 47%→49%, Attacker 1%→3%, Entity 6%→6%, Vehicle 3%→3% |
| event roles (per argument) | train / test | 0.0755 | 9,799 / 1,157 | Person 47%→52%, Victim 5%→2%, Vehicle 3%→2%, Organization 6%→4%, Agent 6%→7% |
| event roles (per argument) | val / test | 0.0543 | 1,134 / 1,157 | Person 49%→52%, Attacker 3%→0%, Vehicle 3%→2%, Agent 7%→7%, Organization 5%→4% |

Thin support in val, entities (per mention): 2 label(s) under 10 gold. WEAPON ×4, MONEY ×6.
Thin support in val, event types (per trigger mention): 6 label(s) under 10 gold. Transaction_Transfer-Money ×1, Life_Injure ×1, Conflict_Demonstrate ×2, Transaction_Transfer-Ownership ×3, Justice_Arrest-Jail ×3, Life_Marry ×6.
Thin support in val, event roles (per argument): 6 label(s) under 10 gold. Beneficiary ×3, Seller ×4, Buyer ×4, Artifact ×5, Position ×5, Target ×7.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. MONEY ×2, WEAPON ×8.
Thin support in test, event types (per trigger mention): 7 label(s) under 10 gold. Transaction_Transfer-Ownership ×1, Life_Divorce ×1, Justice_Arrest-Jail ×1, Contact_Meet ×3, Life_Injure ×3, Life_Marry ×5, Life_Die ×7.
Thin support in test, event roles (per argument): 5 label(s) under 10 gold. Seller ×1, Buyer ×2, Attacker ×4, Position ×7, Target ×7.

### Events

**train.** 1,558 instances in 886 records, 0 triggerless. Trigger gold 1,516. Argument gold 8,691. Arguments per instance, mean 6.29. Trigger length in whitespace tokens, mean 1.02, single-token share 98.7%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 614 | 39.41% |
| Business_START-ORG | 156 | 10.01% |
| Movement_Transport | 155 | 9.95% |
| Life_Be-Born | 148 | 9.50% |
| Life_Die | 127 | 8.15% |
| Conflict_Attack | 115 | 7.38% |
| Personnel_End-Position | 97 | 6.23% |
| Life_Marry | 48 | 3.08% |
| Life_Injure | 26 | 1.67% |

8 further labels cover the remaining 72 (4.62%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 183 instances in 116 records, 0 triggerless. Trigger gold 181. Argument gold 1,001. Arguments per instance, mean 6.20. Trigger length in whitespace tokens, mean 1.03, single-token share 98.4%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 68 | 37.16% |
| Life_Be-Born | 22 | 12.02% |
| Conflict_Attack | 20 | 10.93% |
| Business_START-ORG | 20 | 10.93% |
| Movement_Transport | 17 | 9.29% |
| Personnel_End-Position | 10 | 5.46% |
| Life_Die | 10 | 5.46% |
| Life_Marry | 6 | 3.28% |
| Transaction_Transfer-Ownership | 3 | 1.64% |

4 further labels cover the remaining 7 (3.83%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 187 instances in 104 records, 0 triggerless. Trigger gold 187. Argument gold 1,015. Arguments per instance, mean 6.19. Trigger length in whitespace tokens, mean 1.00, single-token share 100.0%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 84 | 44.92% |
| Movement_Transport | 22 | 11.76% |
| Life_Be-Born | 19 | 10.16% |
| Personnel_End-Position | 16 | 8.56% |
| Business_START-ORG | 14 | 7.49% |
| Conflict_Attack | 11 | 5.88% |
| Life_Die | 7 | 3.74% |
| Life_Marry | 5 | 2.67% |

5 further labels cover the remaining 9 (4.81%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 29 | 9,799 | 0.30% | 25 | 4 | 1 | 0 | 9,769 | 0 |
| val | 2 | 1,134 | 0.18% | 1 | 1 | 0 | 0 | 1,132 | 0 |
| test | 1 | 1,157 | 0.09% | 1 | 0 | 1 | 0 | 1,155 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 8 | 4,641 | 0.17% | 0 |
| Place | 1 | 1,127 | 0.09% | 0 |
| Time | 16 | 795 | 2.01% | 0 |
| Agent | 3 | 625 | 0.48% | 0 |
| Entity | 0 | 585 | 0.00% | 0 |
| Organization | 0 | 547 | 0.00% | 0 |
| Victim | 0 | 511 | 0.00% | 0 |
| Vehicle | 0 | 302 | 0.00% | 0 |
| Destination | 0 | 193 | 0.00% | 0 |
| Origin | 0 | 150 | 0.00% | 0 |
| Attacker | 0 | 112 | 0.00% | 0 |
| Target | 1 | 79 | 1.27% | 0 |
| Buyer | 0 | 30 | 0.00% | 0 |
| Seller | 0 | 29 | 0.00% | 0 |
| Artifact | 0 | 26 | 0.00% | 0 |
| Position | 0 | 20 | 0.00% | 0 |
| Instrument | 0 | 19 | 0.00% | 0 |
| Beneficiary | 0 | 7 | 0.00% | 0 |
| Price | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 1 | 556 | 0.18% | 0 |
| Place | 0 | 130 | 0.00% | 0 |
| Time | 1 | 93 | 1.08% | 0 |
| Agent | 0 | 75 | 0.00% | 0 |
| Entity | 0 | 73 | 0.00% | 0 |
| Organization | 0 | 60 | 0.00% | 0 |
| Attacker | 0 | 30 | 0.00% | 0 |
| Vehicle | 0 | 30 | 0.00% | 0 |
| Origin | 0 | 22 | 0.00% | 0 |
| Victim | 0 | 19 | 0.00% | 0 |
| Destination | 0 | 18 | 0.00% | 0 |
| Target | 0 | 7 | 0.00% | 0 |
| Artifact | 0 | 5 | 0.00% | 0 |
| Position | 0 | 5 | 0.00% | 0 |
| Buyer | 0 | 4 | 0.00% | 0 |
| Seller | 0 | 4 | 0.00% | 0 |
| Beneficiary | 0 | 3 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 604 | 0.00% | 0 |
| Place | 0 | 138 | 0.00% | 0 |
| Time | 1 | 96 | 1.04% | 0 |
| Agent | 0 | 86 | 0.00% | 0 |
| Entity | 0 | 73 | 0.00% | 0 |
| Organization | 0 | 52 | 0.00% | 0 |
| Destination | 0 | 24 | 0.00% | 0 |
| Victim | 0 | 22 | 0.00% | 0 |
| Vehicle | 0 | 21 | 0.00% | 0 |
| Origin | 0 | 20 | 0.00% | 0 |
| Position | 0 | 7 | 0.00% | 0 |
| Target | 0 | 7 | 0.00% | 0 |
| Attacker | 0 | 4 | 0.00% | 0 |
| Buyer | 0 | 2 | 0.00% | 0 |
| Seller | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.28 | 16.56% | 1.45 | 29.93% | 0.00% | 9,799 | 0 | 1,558 | 0 |
| val | 1.18 | 15.85% | 1.43 | 32.19% | 0.00% | 1,134 | 0 | 183 | 0 |
| test | 1.12 | 10.70% | 1.53 | 36.21% | 0.00% | 1,157 | 0 | 187 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,558 | 0.00% | 491 | 73.12% | 72.91% | 19.55% | 3.26% | 18.17% |
| val | 183 | 0.00% | 53 | 92.45% | 92.45% | 13.21% | 1.89% | 14.66% |
| test | 187 | 0.00% | 44 | 90.91% | 90.91% | 36.36% | 2.27% | 20.19% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 491 |
| val | 0 | 0 | 53 |
| test | 0 | 0 | 44 |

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
| PERSON | 7,806 | 38.48% |
| GEO | 4,073 | 20.08% |
| ORGANIZATION | 3,106 | 15.31% |
| TIME | 2,186 | 10.78% |
| FACILITY | 771 | 3.80% |
| NUMBER | 632 | 3.12% |
| LOCATION | 616 | 3.04% |
| VEHICLE | 613 | 3.02% |

3 further labels cover the remaining 483 (2.38%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 973 | 38.43% |
| GEO | 468 | 18.48% |
| ORGANIZATION | 358 | 14.14% |
| TIME | 244 | 9.64% |
| FACILITY | 147 | 5.81% |
| LOCATION | 113 | 4.46% |
| VEHICLE | 85 | 3.36% |
| NUMBER | 73 | 2.88% |

3 further labels cover the remaining 71 (2.80%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 1,005 | 39.32% |
| GEO | 476 | 18.62% |
| ORGANIZATION | 387 | 15.14% |
| TIME | 257 | 10.05% |
| LOCATION | 116 | 4.54% |
| FACILITY | 102 | 3.99% |
| NUMBER | 87 | 3.40% |

4 further labels cover the remaining 126 (4.93%). The table keeps the most common labels until they cover 95%, and at most 100.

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
