# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_english | train | 10,394 | 10,394 | 152,448 | 0 | 0 | 0 | 13,422 | 9,314 |
| mee_english | val | 1,300 | 1,300 | 18,988 | 0 | 0 | 0 | 1,685 | 1,185 |
| mee_english | test | 1,300 | 1,300 | 19,135 | 0 | 0 | 0 | 1,729 | 1,128 |

## mee_english

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 10,394 | 10,394 | 77 | 130 | 345 | 152,448 | 0 | 0 | 0 | 13,422 | 9,314 |
| val | 1,300 | 1,300 | 76 | 128 | 244 | 18,988 | 0 | 0 | 0 | 1,685 | 1,185 |
| test | 1,300 | 1,300 | 75 | 128 | 215 | 19,135 | 0 | 0 | 0 | 1,729 | 1,128 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 77,185 | 40.50% |
| GEO | 43,623 | 22.89% |
| ORGANIZATION | 37,640 | 19.75% |
| FACILITY | 15,161 | 7.96% |
| LOCATION | 9,658 | 5.07% |

6 further labels cover the remaining 7,304 (3.83%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 3,902 | 22.12% |
| Movement_Transport | 2,798 | 15.86% |
| Conflict_Attack | 2,769 | 15.70% |
| Life_Die | 1,604 | 9.09% |
| Personnel_Start-Position | 1,526 | 8.65% |
| Personnel_End-Position | 1,126 | 6.38% |
| Transaction_Transfer-Ownership | 871 | 4.94% |
| Life_Injure | 529 | 3.00% |
| Transaction_Transfer-Money | 518 | 2.94% |
| Life_Marry | 495 | 2.81% |
| Contact_Meet | 398 | 2.26% |
| Business_START-ORG | 363 | 2.06% |

5 further labels cover the remaining 743 (4.21%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 3,562 | 26.32% |
| Movement_Transport / Artifact | 911 | 6.73% |
| Personnel_Start-Position / Person | 734 | 5.42% |
| Life_Be-Born / Place | 679 | 5.02% |
| Life_Die / Victim | 648 | 4.79% |
| Life_Be-Born / Time | 575 | 4.25% |
| Movement_Transport / Destination | 502 | 3.71% |
| Conflict_Attack / Attacker | 441 | 3.26% |
| Personnel_End-Position / Person | 400 | 2.96% |
| Life_Marry / Person | 347 | 2.56% |
| Conflict_Attack / Place | 330 | 2.44% |
| Conflict_Attack / Target | 292 | 2.16% |
| Transaction_Transfer-Ownership / Artifact | 249 | 1.84% |
| Contact_Meet / Entity | 243 | 1.80% |
| Personnel_Start-Position / Entity | 231 | 1.71% |
| Movement_Transport / Agent | 191 | 1.41% |
| Transaction_Transfer-Ownership / Buyer | 167 | 1.23% |
| Life_Die / Agent | 145 | 1.07% |
| Business_START-ORG / Organization | 135 | 1.00% |
| Life_Die / Place | 128 | 0.95% |
| Movement_Transport / Time | 127 | 0.94% |
| Life_Die / Time | 126 | 0.93% |
| Contact_Phone-Write / Entity | 121 | 0.89% |
| Movement_Transport / Origin | 117 | 0.86% |
| Transaction_Transfer-Money / Giver | 111 | 0.82% |
| Life_Injure / Victim | 110 | 0.81% |
| Conflict_Attack / Time | 101 | 0.75% |
| Personnel_Start-Position / Time | 98 | 0.72% |
| Personnel_Start-Position / Position | 94 | 0.69% |
| Conflict_Attack / Instrument | 94 | 0.69% |
| Personnel_End-Position / Entity | 90 | 0.67% |
| Transaction_Transfer-Money / Recipient | 89 | 0.66% |
| Justice_Arrest-Jail / Person | 89 | 0.66% |
| Movement_Transport / Vehicle | 80 | 0.59% |
| Business_START-ORG / Agent | 79 | 0.58% |
| Business_START-ORG / Place | 69 | 0.51% |
| Personnel_End-Position / Position | 68 | 0.50% |
| Personnel_Start-Position / Place | 66 | 0.49% |
| Conflict_Demonstrate / Entity | 62 | 0.46% |
| Transaction_Transfer-Ownership / Seller | 60 | 0.44% |
| Life_Divorce / Person | 58 | 0.43% |
| Personnel_End-Position / Time | 57 | 0.42% |

28 further labels cover the remaining 657 (4.85%). The table keeps the most common labels until they cover 95%, and at most 100.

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
| entities (per mention) | train / val | 0.0160 | 152,448 / 18,988 | PERSON 40%→42%, ORGANIZATION 20%→19%, VEHICLE 2%→3%, FACILITY 8%→8%, LOCATION 5%→5% |
| entities (per mention) | train / test | 0.0140 | 152,448 / 19,135 | GEO 23%→24%, ORGANIZATION 20%→19%, PERSON 40%→40%, VEHICLE 2%→2%, FACILITY 8%→8% |
| entities (per mention) | val / test | 0.0200 | 18,988 / 19,135 | PERSON 42%→40%, GEO 23%→24%, LOCATION 5%→5%, VEHICLE 3%→2%, WEAPON 1%→1% |
| event types (per trigger mention) | train / val | 0.0304 | 14,055 / 1,759 | Personnel_Start-Position 9%→10%, Personnel_End-Position 7%→6%, Life_Marry 3%→3%, Business_START-ORG 2%→3%, Transaction_Transfer-Ownership 5%→4% |
| event types (per trigger mention) | train / test | 0.0280 | 14,055 / 1,828 | Life_Be-Born 22%→21%, Life_Die 9%→10%, Conflict_Attack 16%→16%, Personnel_Start-Position 9%→8%, Life_Marry 3%→3% |
| event types (per trigger mention) | val / test | 0.0386 | 1,759 / 1,828 | Personnel_Start-Position 10%→8%, Conflict_Attack 15%→16%, Life_Be-Born 22%→21%, Transaction_Transfer-Ownership 4%→5%, Life_Die 9%→10% |
| event roles (per argument) | train / val | 0.0673 | 10,796 / 1,404 | Attacker 4%→2%, Artifact 9%→10%, Victim 5%→6%, Place 11%→12%, Time 9%→9% |
| event roles (per argument) | train / test | 0.0788 | 10,796 / 1,333 | Victim 5%→9%, Artifact 9%→6%, Attacker 4%→2%, Destination 4%→5%, Instrument 1%→0% |
| event roles (per argument) | val / test | 0.0887 | 1,404 / 1,333 | Artifact 10%→6%, Victim 6%→9%, Time 9%→10%, Place 12%→11%, Agent 3%→4% |

Thin support in val, entities (per mention): 2 label(s) under 10 gold. CRIME ×1, MONEY ×6.
Thin support in val, event types (per trigger mention): 1 label(s) under 10 gold. Life_Divorce ×5.
Thin support in val, event roles (per argument): 6 label(s) under 10 gold. Crime ×1, Instrument ×4, Recipient ×5, Organization ×5, Money ×6, Beneficiary ×9.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. CRIME ×1, MONEY ×4.
Thin support in test, event types (per trigger mention): 1 label(s) under 10 gold. Life_Divorce ×4.
Thin support in test, event roles (per argument): 7 label(s) under 10 gold. Instrument ×1, Crime ×1, Vehicle ×4, Money ×4, Recipient ×4, Seller ×5, Giver ×7.

### Events

**train.** 14,055 instances in 9,002 records, 0 triggerless. Trigger gold 13,422. Argument gold 9,314. Arguments per instance, mean 0.77. Trigger length in whitespace tokens, mean 1.01, single-token share 99.0%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 3,123 | 22.22% |
| Movement_Transport | 2,230 | 15.87% |
| Conflict_Attack | 2,202 | 15.67% |
| Life_Die | 1,265 | 9.00% |
| Personnel_Start-Position | 1,207 | 8.59% |
| Personnel_End-Position | 917 | 6.52% |
| Transaction_Transfer-Ownership | 699 | 4.97% |
| Transaction_Transfer-Money | 422 | 3.00% |
| Life_Injure | 412 | 2.93% |
| Life_Marry | 378 | 2.69% |
| Contact_Meet | 319 | 2.27% |
| Business_START-ORG | 282 | 2.01% |

5 further labels cover the remaining 599 (4.26%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 1,759 instances in 1,135 records, 0 triggerless. Trigger gold 1,685. Argument gold 1,185. Arguments per instance, mean 0.80. Trigger length in whitespace tokens, mean 1.01, single-token share 98.7%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 388 | 22.06% |
| Movement_Transport | 278 | 15.80% |
| Conflict_Attack | 268 | 15.24% |
| Personnel_Start-Position | 173 | 9.84% |
| Life_Die | 161 | 9.15% |
| Personnel_End-Position | 98 | 5.57% |
| Transaction_Transfer-Ownership | 79 | 4.49% |
| Life_Marry | 57 | 3.24% |
| Life_Injure | 56 | 3.18% |
| Transaction_Transfer-Money | 46 | 2.62% |
| Business_START-ORG | 44 | 2.50% |
| Contact_Meet | 43 | 2.44% |

4 further labels cover the remaining 68 (3.87%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 1,828 instances in 1,135 records, 0 triggerless. Trigger gold 1,729. Argument gold 1,128. Arguments per instance, mean 0.73. Trigger length in whitespace tokens, mean 1.01, single-token share 99.2%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Life_Be-Born | 391 | 21.39% |
| Conflict_Attack | 299 | 16.36% |
| Movement_Transport | 290 | 15.86% |
| Life_Die | 178 | 9.74% |
| Personnel_Start-Position | 146 | 7.99% |
| Personnel_End-Position | 111 | 6.07% |
| Transaction_Transfer-Ownership | 93 | 5.09% |
| Life_Injure | 61 | 3.34% |
| Life_Marry | 60 | 3.28% |
| Transaction_Transfer-Money | 50 | 2.74% |
| Business_START-ORG | 37 | 2.02% |
| Contact_Meet | 36 | 1.97% |

4 further labels cover the remaining 76 (4.16%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2 | 10,796 | 0.02% | 2 | 0 | 4 | 2 | 10,788 | 0 |
| val | 0 | 1,404 | 0.00% | 0 | 0 | 0 | 0 | 1,404 | 0 |
| test | 1 | 1,333 | 0.08% | 1 | 0 | 0 | 1 | 1,331 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 4,147 | 0.00% | 0 |
| Place | 0 | 1,201 | 0.00% | 0 |
| Time | 0 | 1,025 | 0.00% | 0 |
| Artifact | 2 | 928 | 0.22% | 0 |
| Entity | 0 | 593 | 0.00% | 0 |
| Victim | 0 | 551 | 0.00% | 0 |
| Attacker | 0 | 391 | 0.00% | 0 |
| Destination | 0 | 383 | 0.00% | 0 |
| Agent | 0 | 373 | 0.00% | 0 |
| Target | 0 | 243 | 0.00% | 0 |
| Buyer | 0 | 134 | 0.00% | 0 |
| Position | 0 | 128 | 0.00% | 0 |
| Instrument | 0 | 113 | 0.00% | 0 |
| Organization | 0 | 113 | 0.00% | 0 |
| Giver | 0 | 92 | 0.00% | 0 |
| Origin | 0 | 90 | 0.00% | 0 |
| Recipient | 0 | 80 | 0.00% | 0 |
| Vehicle | 0 | 61 | 0.00% | 0 |
| Seller | 0 | 55 | 0.00% | 0 |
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
| Destination | 0 | 56 | 0.00% | 0 |
| Agent | 0 | 41 | 0.00% | 0 |
| Target | 0 | 30 | 0.00% | 0 |
| Attacker | 0 | 25 | 0.00% | 0 |
| Position | 0 | 20 | 0.00% | 0 |
| Origin | 0 | 15 | 0.00% | 0 |
| Vehicle | 0 | 15 | 0.00% | 0 |
| Giver | 0 | 12 | 0.00% | 0 |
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
| Time | 0 | 137 | 0.00% | 0 |
| Victim | 1 | 116 | 0.86% | 0 |
| Artifact | 0 | 86 | 0.00% | 0 |
| Entity | 0 | 71 | 0.00% | 0 |
| Destination | 0 | 63 | 0.00% | 0 |
| Agent | 0 | 54 | 0.00% | 0 |
| Attacker | 0 | 25 | 0.00% | 0 |
| Buyer | 0 | 22 | 0.00% | 0 |
| Target | 0 | 19 | 0.00% | 0 |
| Beneficiary | 0 | 18 | 0.00% | 0 |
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
| train | 1.18 | 13.21% | 1.65 | 37.98% | 1.26% | 10,796 | 0 | 14,055 | 0 |
| val | 1.18 | 11.82% | 1.68 | 39.32% | 1.30% | 1,404 | 0 | 1,759 | 0 |
| test | 1.23 | 14.73% | 1.67 | 37.76% | 1.17% | 1,333 | 0 | 1,828 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 14,055 | 0.00% | 3,119 | 8.53% | 8.27% | 3.75% | 1.96% | 1.68% |
| val | 1,759 | 0.00% | 380 | 5.53% | 5.26% | 3.16% | 1.84% | 1.32% |
| test | 1,828 | 0.00% | 528 | 9.28% | 8.90% | 5.49% | 2.46% | 2.47% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 3,119 |
| val | 0 | 0 | 380 |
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
| PERSON | 61,657 | 40.44% |
| GEO | 34,727 | 22.78% |
| ORGANIZATION | 30,331 | 19.90% |
| FACILITY | 12,199 | 8.00% |
| LOCATION | 7,759 | 5.09% |

6 further labels cover the remaining 5,775 (3.79%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 7,901 | 41.61% |
| GEO | 4,326 | 22.78% |
| ORGANIZATION | 3,629 | 19.11% |
| FACILITY | 1,457 | 7.67% |
| LOCATION | 914 | 4.81% |

6 further labels cover the remaining 761 (4.01%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 7,627 | 39.86% |
| GEO | 4,570 | 23.88% |
| ORGANIZATION | 3,680 | 19.23% |
| FACILITY | 1,505 | 7.87% |
| LOCATION | 985 | 5.15% |

6 further labels cover the remaining 768 (4.01%). The table keeps the most common labels until they cover 95%, and at most 100.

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
