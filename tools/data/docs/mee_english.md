# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_english | train | 10,394 | 10,394 | 152,407 | 0 | 0 | 0 | 13,365 | 9,301 |
| mee_english | val | 1,300 | 1,300 | 18,987 | 0 | 0 | 0 | 1,674 | 1,178 |
| mee_english | test | 1,300 | 1,300 | 19,125 | 0 | 0 | 0 | 1,720 | 1,124 |

## mee_english

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 10,394 | 10,394 | 77 | 130 | 345 | 152,407 | 0 | 0 | 0 | 13,365 | 9,301 |
| val | 1,300 | 1,300 | 76 | 128 | 244 | 18,987 | 0 | 0 | 0 | 1,674 | 1,178 |
| test | 1,300 | 1,300 | 75 | 128 | 215 | 19,125 | 0 | 0 | 0 | 1,720 | 1,124 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 77,179 | 40.51% |
| GEO | 43,606 | 22.89% |
| ORGANIZATION | 37,632 | 19.75% |
| FACILITY | 15,158 | 7.96% |
| LOCATION | 9,653 | 5.07% |

6 further labels cover the remaining 7,291 (3.83%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 3,899 | 22.19% |
| Movement_Transport | 2,783 | 15.84% |
| Conflict_Attack | 2,750 | 15.65% |
| Life_Die | 1,594 | 9.07% |
| Personnel_Start-Position | 1,522 | 8.66% |
| Personnel_End-Position | 1,124 | 6.40% |
| Transaction_Transfer-Ownership | 862 | 4.91% |
| Life_Injure | 528 | 3.01% |
| Transaction_Transfer-Money | 517 | 2.94% |
| Life_Marry | 494 | 2.81% |
| Contact_Meet | 395 | 2.25% |
| Business_START-ORG | 363 | 2.07% |

5 further labels cover the remaining 737 (4.20%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 3,562 | 26.37% |
| Movement_Transport / Artifact | 911 | 6.74% |
| Personnel_Start-Position / Person | 734 | 5.43% |
| Life_Be-Born / Place | 679 | 5.03% |
| Life_Die / Victim | 646 | 4.78% |
| Life_Be-Born / Time | 575 | 4.26% |
| Movement_Transport / Destination | 499 | 3.69% |
| Conflict_Attack / Attacker | 441 | 3.26% |
| Personnel_End-Position / Person | 400 | 2.96% |
| Life_Marry / Person | 347 | 2.57% |
| Conflict_Attack / Place | 330 | 2.44% |
| Conflict_Attack / Target | 291 | 2.15% |
| Transaction_Transfer-Ownership / Artifact | 244 | 1.81% |
| Contact_Meet / Entity | 243 | 1.80% |
| Personnel_Start-Position / Entity | 231 | 1.71% |
| Movement_Transport / Agent | 191 | 1.41% |
| Transaction_Transfer-Ownership / Buyer | 160 | 1.18% |
| Life_Die / Agent | 145 | 1.07% |
| Business_START-ORG / Organization | 135 | 1.00% |
| Life_Die / Place | 128 | 0.95% |
| Movement_Transport / Time | 127 | 0.94% |
| Life_Die / Time | 125 | 0.93% |
| Contact_Phone-Write / Entity | 121 | 0.90% |
| Movement_Transport / Origin | 116 | 0.86% |
| Transaction_Transfer-Money / Giver | 111 | 0.82% |
| Life_Injure / Victim | 110 | 0.81% |
| Conflict_Attack / Time | 101 | 0.75% |
| Personnel_Start-Position / Time | 98 | 0.73% |
| Personnel_Start-Position / Position | 94 | 0.70% |
| Conflict_Attack / Instrument | 94 | 0.70% |
| Personnel_End-Position / Entity | 90 | 0.67% |
| Transaction_Transfer-Money / Recipient | 89 | 0.66% |
| Justice_Arrest-Jail / Person | 89 | 0.66% |
| Business_START-ORG / Agent | 79 | 0.58% |
| Movement_Transport / Vehicle | 77 | 0.57% |
| Business_START-ORG / Place | 69 | 0.51% |
| Personnel_End-Position / Position | 68 | 0.50% |
| Personnel_Start-Position / Place | 66 | 0.49% |
| Conflict_Demonstrate / Entity | 61 | 0.45% |
| Transaction_Transfer-Ownership / Seller | 59 | 0.44% |
| Life_Divorce / Person | 58 | 0.43% |
| Personnel_End-Position / Time | 57 | 0.42% |

28 further labels cover the remaining 656 (4.86%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| eng | 10,367 | 1,297 | 1,298 | 12,962 | 99.75% |
| und | 25 | 2 | 2 | 29 | 0.22% |
| fra | 1 | 0 | 0 | 1 | 0.01% |
| gla | 1 | 0 | 0 | 1 | 0.01% |
| pan | 0 | 1 | 0 | 1 | 0.01% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 1,300 |
| test_unique_inputs | 1,300 |
| train_records | 10,394 |
| train_unique_inputs | 10,394 |
| val_records | 1,300 |
| val_unique_inputs | 1,300 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0160 | 152,407 / 18,987 | PERSON 40%→42%, ORGANIZATION 20%→19%, VEHICLE 2%→3%, FACILITY 8%→8%, LOCATION 5%→5% |
| entities (per mention) | train / test | 0.0138 | 152,407 / 19,125 | GEO 23%→24%, ORGANIZATION 20%→19%, PERSON 40%→40%, VEHICLE 2%→2%, FACILITY 8%→8% |
| entities (per mention) | val / test | 0.0200 | 18,987 / 19,125 | PERSON 42%→40%, GEO 23%→24%, LOCATION 5%→5%, VEHICLE 3%→2%, FACILITY 8%→8% |
| event types (per trigger mention) | train / val | 0.0308 | 14,000 / 1,749 | Personnel_Start-Position 9%→10%, Personnel_End-Position 7%→6%, Life_Marry 3%→3%, Contact_Phone-Write 2%→1%, Business_START-ORG 2%→3% |
| event types (per trigger mention) | train / test | 0.0278 | 14,000 / 1,819 | Life_Be-Born 22%→21%, Conflict_Attack 16%→16%, Personnel_Start-Position 9%→8%, Life_Die 9%→10%, Life_Marry 3%→3% |
| event types (per trigger mention) | val / test | 0.0402 | 1,749 / 1,819 | Personnel_Start-Position 10%→8%, Conflict_Attack 15%→16%, Life_Be-Born 22%→21%, Transaction_Transfer-Ownership 4%→5%, Life_Die 9%→10% |
| event roles (per argument) | train / val | 0.0646 | 10,781 / 1,397 | Artifact 9%→10%, Attacker 4%→2%, Victim 5%→7%, Place 11%→12%, Time 10%→9% |
| event roles (per argument) | train / test | 0.0779 | 10,781 / 1,329 | Victim 5%→9%, Artifact 9%→6%, Attacker 4%→2%, Destination 4%→5%, Instrument 1%→0% |
| event roles (per argument) | val / test | 0.0876 | 1,397 / 1,329 | Artifact 10%→6%, Victim 7%→9%, Place 12%→11%, Time 9%→10%, Agent 3%→4% |

Thin support in val, entities (per mention): 2 label(s) under 10 gold. CRIME ×1, MONEY ×6.
Thin support in val, event types (per trigger mention): 1 label(s) under 10 gold. Life_Divorce ×5.
Thin support in val, event roles (per argument): 6 label(s) under 10 gold. Crime ×1, Instrument ×4, Recipient ×5, Organization ×5, Money ×6, Beneficiary ×9.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. CRIME ×1, MONEY ×4.
Thin support in test, event types (per trigger mention): 1 label(s) under 10 gold. Life_Divorce ×4.
Thin support in test, event roles (per argument): 7 label(s) under 10 gold. Instrument ×1, Crime ×1, Vehicle ×4, Money ×4, Recipient ×4, Seller ×5, Giver ×7.

### Events

**train.** 14,000 instances in 8,968 records, 0 triggerless. Trigger gold 13,365. Argument gold 9,301. Arguments per instance, mean 0.77. Trigger length in whitespace tokens, mean 1.01, single-token share 99.3%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 3,120 | 22.29% |
| Movement_Transport | 2,217 | 15.84% |
| Conflict_Attack | 2,188 | 15.63% |
| Life_Die | 1,260 | 9.00% |
| Personnel_Start-Position | 1,205 | 8.61% |
| Personnel_End-Position | 915 | 6.54% |
| Transaction_Transfer-Ownership | 691 | 4.94% |
| Transaction_Transfer-Money | 421 | 3.01% |
| Life_Injure | 412 | 2.94% |
| Life_Marry | 377 | 2.69% |
| Contact_Meet | 316 | 2.26% |
| Business_START-ORG | 282 | 2.01% |

5 further labels cover the remaining 596 (4.26%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 1,749 instances in 1,129 records, 0 triggerless. Trigger gold 1,674. Argument gold 1,178. Arguments per instance, mean 0.80. Trigger length in whitespace tokens, mean 1.01, single-token share 99.3%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 388 | 22.18% |
| Movement_Transport | 276 | 15.78% |
| Conflict_Attack | 265 | 15.15% |
| Personnel_Start-Position | 173 | 9.89% |
| Life_Die | 159 | 9.09% |
| Personnel_End-Position | 98 | 5.60% |
| Transaction_Transfer-Ownership | 78 | 4.46% |
| Life_Marry | 57 | 3.26% |
| Life_Injure | 56 | 3.20% |
| Transaction_Transfer-Money | 46 | 2.63% |
| Business_START-ORG | 44 | 2.52% |
| Contact_Meet | 43 | 2.46% |

4 further labels cover the remaining 66 (3.77%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 1,819 instances in 1,127 records, 0 triggerless. Trigger gold 1,720. Argument gold 1,124. Arguments per instance, mean 0.73. Trigger length in whitespace tokens, mean 1.00, single-token share 99.6%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 391 | 21.50% |
| Conflict_Attack | 297 | 16.33% |
| Movement_Transport | 290 | 15.94% |
| Life_Die | 175 | 9.62% |
| Personnel_Start-Position | 144 | 7.92% |
| Personnel_End-Position | 111 | 6.10% |
| Transaction_Transfer-Ownership | 93 | 5.11% |
| Life_Injure | 60 | 3.30% |
| Life_Marry | 60 | 3.30% |
| Transaction_Transfer-Money | 50 | 2.75% |
| Business_START-ORG | 37 | 2.03% |
| Contact_Meet | 36 | 1.98% |

4 further labels cover the remaining 75 (4.12%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2 | 10,781 | 0.02% | 2 | 0 | 3 | 1 | 10,775 | 0 |
| val | 0 | 1,397 | 0.00% | 0 | 0 | 0 | 0 | 1,397 | 0 |
| test | 1 | 1,329 | 0.08% | 1 | 0 | 0 | 0 | 1,328 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 4,147 | 0.00% | 0 |
| Place | 0 | 1,200 | 0.00% | 0 |
| Time | 0 | 1,025 | 0.00% | 0 |
| Artifact | 2 | 923 | 0.22% | 0 |
| Entity | 0 | 592 | 0.00% | 0 |
| Victim | 0 | 551 | 0.00% | 0 |
| Attacker | 0 | 391 | 0.00% | 0 |
| Destination | 0 | 383 | 0.00% | 0 |
| Agent | 0 | 373 | 0.00% | 0 |
| Target | 0 | 243 | 0.00% | 0 |
| Position | 0 | 128 | 0.00% | 0 |
| Buyer | 0 | 127 | 0.00% | 0 |
| Instrument | 0 | 113 | 0.00% | 0 |
| Organization | 0 | 113 | 0.00% | 0 |
| Giver | 0 | 92 | 0.00% | 0 |
| Origin | 0 | 90 | 0.00% | 0 |
| Recipient | 0 | 80 | 0.00% | 0 |
| Vehicle | 0 | 61 | 0.00% | 0 |
| Seller | 0 | 54 | 0.00% | 0 |
| Beneficiary | 0 | 48 | 0.00% | 0 |
| Money | 0 | 20 | 0.00% | 0 |
| Crime | 0 | 18 | 0.00% | 0 |
| Price | 0 | 9 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 534 | 0.00% | 0 |
| Place | 0 | 174 | 0.00% | 0 |
| Artifact | 0 | 146 | 0.00% | 0 |
| Time | 0 | 121 | 0.00% | 0 |
| Victim | 0 | 91 | 0.00% | 0 |
| Entity | 0 | 83 | 0.00% | 0 |
| Destination | 0 | 53 | 0.00% | 0 |
| Agent | 0 | 41 | 0.00% | 0 |
| Target | 0 | 30 | 0.00% | 0 |
| Attacker | 0 | 25 | 0.00% | 0 |
| Position | 0 | 20 | 0.00% | 0 |
| Origin | 0 | 14 | 0.00% | 0 |
| Giver | 0 | 12 | 0.00% | 0 |
| Vehicle | 0 | 12 | 0.00% | 0 |
| Buyer | 0 | 11 | 0.00% | 0 |
| Beneficiary | 0 | 9 | 0.00% | 0 |
| Money | 0 | 6 | 0.00% | 0 |
| Organization | 0 | 5 | 0.00% | 0 |
| Recipient | 0 | 5 | 0.00% | 0 |
| Instrument | 0 | 4 | 0.00% | 0 |
| Crime | 0 | 1 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 509 | 0.00% | 0 |
| Place | 0 | 144 | 0.00% | 0 |
| Time | 0 | 136 | 0.00% | 0 |
| Victim | 1 | 114 | 0.88% | 0 |
| Artifact | 0 | 86 | 0.00% | 0 |
| Entity | 0 | 71 | 0.00% | 0 |
| Destination | 0 | 63 | 0.00% | 0 |
| Agent | 0 | 54 | 0.00% | 0 |
| Attacker | 0 | 25 | 0.00% | 0 |
| Buyer | 0 | 22 | 0.00% | 0 |
| Beneficiary | 0 | 18 | 0.00% | 0 |
| Target | 0 | 18 | 0.00% | 0 |
| Organization | 0 | 17 | 0.00% | 0 |
| Position | 0 | 14 | 0.00% | 0 |
| Origin | 0 | 12 | 0.00% | 0 |
| Giver | 0 | 7 | 0.00% | 0 |
| Seller | 0 | 5 | 0.00% | 0 |
| Money | 0 | 4 | 0.00% | 0 |
| Recipient | 0 | 4 | 0.00% | 0 |
| Vehicle | 0 | 4 | 0.00% | 0 |
| Crime | 0 | 1 | 0.00% | 0 |
| Instrument | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.18 | 13.24% | 1.65 | 37.96% | 0.00% | 10,781 | 0 | 14,000 | 0 |
| val | 1.17 | 11.72% | 1.68 | 39.44% | 0.00% | 1,397 | 0 | 1,749 | 0 |
| test | 1.24 | 14.90% | 1.67 | 37.77% | 0.00% | 1,329 | 0 | 1,819 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 14,000 | 0.00% | 3,099 | 8.58% | 8.33% | 3.78% | 1.97% | 1.68% |
| val | 1,749 | 0.00% | 377 | 5.57% | 5.31% | 3.18% | 1.86% | 1.33% |
| test | 1,819 | 0.00% | 528 | 9.28% | 8.90% | 5.49% | 2.46% | 2.48% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 3,099 |
| val | 0 | 0 | 377 |
| test | 0 | 0 | 528 |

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
| PERSON | 61,651 | 40.45% |
| GEO | 34,712 | 22.78% |
| ORGANIZATION | 30,324 | 19.90% |
| FACILITY | 12,197 | 8.00% |
| LOCATION | 7,757 | 5.09% |

6 further labels cover the remaining 5,766 (3.78%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 7,901 | 41.61% |
| GEO | 4,326 | 22.78% |
| ORGANIZATION | 3,629 | 19.11% |
| FACILITY | 1,456 | 7.67% |
| LOCATION | 914 | 4.81% |

6 further labels cover the remaining 761 (4.01%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 7,627 | 39.88% |
| GEO | 4,568 | 23.88% |
| ORGANIZATION | 3,679 | 19.24% |
| FACILITY | 1,505 | 7.87% |
| LOCATION | 982 | 5.13% |

6 further labels cover the remaining 764 (3.99%). The table keeps the most common labels until they cover 95%, and at most 100.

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
