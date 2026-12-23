# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_korean | train | 1,186 | 1,186 | 9,915 | 0 | 0 | 0 | 899 | 1,374 |
| mee_korean | val | 148 | 148 | 1,295 | 0 | 0 | 0 | 115 | 178 |
| mee_korean | test | 150 | 150 | 1,296 | 0 | 0 | 0 | 108 | 168 |

## mee_korean

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1,186 | 1,186 | 144 | 255 | 540 | 9,915 | 0 | 0 | 0 | 899 | 1,374 |
| val | 148 | 148 | 153 | 270 | 438 | 1,295 | 0 | 0 | 0 | 115 | 178 |
| test | 150 | 150 | 144 | 275 | 501 | 1,296 | 0 | 0 | 0 | 108 | 168 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 5,769 | 46.13% |
| GEO | 2,759 | 22.06% |
| ORGANIZATION | 2,735 | 21.87% |
| FACILITY | 417 | 3.33% |
| TIME | 378 | 3.02% |

4 further labels cover the remaining 448 (3.58%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 224 | 19.91% |
| Conflict_Attack | 160 | 14.22% |
| Life_Be-Born | 138 | 12.27% |
| Movement_Transport | 135 | 12.00% |
| Life_Die | 134 | 11.91% |
| Personnel_End-Position | 90 | 8.00% |
| Life_Marry | 47 | 4.18% |
| Transaction_Transfer-Ownership | 32 | 2.84% |
| Conflict_Demonstrate | 32 | 2.84% |
| Life_Injure | 30 | 2.67% |
| Transaction_Transfer-Money | 27 | 2.40% |
| Contact_Meet | 25 | 2.22% |

5 further labels cover the remaining 51 (4.53%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position / Person | 140 | 8.04% |
| Personnel_Start-Position / Entity | 136 | 7.81% |
| Personnel_Start-Position / Time | 115 | 6.60% |
| Life_Be-Born / Person | 111 | 6.37% |
| Conflict_Attack / Place | 94 | 5.40% |
| Life_Die / Victim | 88 | 5.05% |
| Life_Be-Born / Place | 85 | 4.88% |
| Conflict_Attack / Attacker | 68 | 3.90% |
| Movement_Transport / Agent | 61 | 3.50% |
| Personnel_Start-Position / Place | 54 | 3.10% |
| Personnel_End-Position / Person | 54 | 3.10% |
| Life_Be-Born / Time | 45 | 2.58% |
| Movement_Transport / Destination | 45 | 2.58% |
| Life_Die / Time | 44 | 2.53% |
| Personnel_End-Position / Time | 43 | 2.47% |
| Life_Die / Place | 42 | 2.41% |
| Personnel_End-Position / Entity | 36 | 2.07% |
| Life_Marry / Person | 34 | 1.95% |
| Life_Die / Agent | 33 | 1.89% |
| Conflict_Attack / Time | 33 | 1.89% |
| Personnel_End-Position / Place | 30 | 1.72% |
| Movement_Transport / Time | 28 | 1.61% |
| Movement_Transport / Origin | 25 | 1.44% |
| Contact_Meet / Entity | 24 | 1.38% |
| Conflict_Demonstrate / Place | 20 | 1.15% |
| Business_START-ORG / Time | 17 | 0.98% |
| Conflict_Demonstrate / Entity | 16 | 0.92% |
| Transaction_Transfer-Ownership / Buyer | 15 | 0.86% |
| Life_Injure / Victim | 14 | 0.80% |
| Business_START-ORG / Organization | 14 | 0.80% |
| Conflict_Attack / Target | 13 | 0.75% |
| Business_START-ORG / Place | 13 | 0.75% |
| Contact_Meet / Place | 10 | 0.57% |
| Life_Marry / Place | 9 | 0.52% |
| Life_Injure / Agent | 9 | 0.52% |
| Life_Marry / Time | 9 | 0.52% |
| Life_Injure / Place | 8 | 0.46% |
| Transaction_Transfer-Ownership / Time | 8 | 0.46% |
| Transaction_Transfer-Ownership / Beneficiary | 7 | 0.40% |
| Business_START-ORG / Agent | 7 | 0.40% |

25 further labels cover the remaining 85 (4.88%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| kor | 1,186 | 148 | 150 | 1,484 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 150 |
| test_unique_inputs | 150 |
| train_records | 1,186 |
| train_unique_inputs | 1,186 |
| val_records | 148 |
| val_unique_inputs | 148 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0483 | 9,915 / 1,295 | PERSON 46%→43%, ORGANIZATION 22%→24%, GEO 22%→21%, FACILITY 3%→4%, LOCATION 2%→3% |
| entities (per mention) | train / test | 0.0328 | 9,915 / 1,296 | PERSON 46%→49%, ORGANIZATION 22%→20%, GEO 22%→21%, VEHICLE 1%→1%, TIME 3%→3% |
| entities (per mention) | val / test | 0.0666 | 1,295 / 1,296 | PERSON 43%→49%, ORGANIZATION 24%→20%, FACILITY 4%→3%, LOCATION 3%→2%, TIME 3%→3% |
| event types (per trigger mention) | train / val | 0.1538 WARN | 902 / 115 | Personnel_End-Position 7%→16%, Life_Be-Born 12%→9%, Life_Die 11%→15%, Movement_Transport 12%→9%, Conflict_Attack 15%→17% |
| event types (per trigger mention) | train / test | 0.1328 | 902 / 108 | Conflict_Attack 15%→8%, Movement_Transport 12%→16%, Business_START-ORG 2%→0%, Life_Be-Born 12%→15%, Conflict_Demonstrate 3%→5% |
| event types (per trigger mention) | val / test | 0.2316 WARN | 115 / 108 | Conflict_Attack 17%→8%, Personnel_End-Position 16%→7%, Movement_Transport 9%→16%, Life_Be-Born 9%→15%, Transaction_Transfer-Ownership 1%→5% |
| event roles (per argument) | train / val | 0.0978 | 1,394 / 180 | Agent 6%→9%, Entity 13%→10%, Time 21%→23%, Person 20%→18%, Victim 6%→7% |
| event roles (per argument) | train / test | 0.0832 | 1,394 / 168 | Agent 6%→10%, Attacker 4%→2%, Destination 3%→1%, Seller 0%→2%, Place 21%→23% |
| event roles (per argument) | val / test | 0.0853 | 180 / 168 | Entity 10%→13%, Attacker 4%→2%, Person 18%→20%, Seller 0%→2%, Target 2%→0% |

Thin support in val, entities (per mention): 1 label(s) under 10 gold. WEAPON ×1.
Thin support in val, event types (per trigger mention): 8 label(s) under 10 gold. Transaction_Transfer-Ownership ×1, Life_Attack ×1, Business_START-ORG ×2, Contact_Meet ×2, Transaction_Transfer-Money ×3, Conflict_Demonstrate ×3, Life_Marry ×3, Life_Injure ×3.
Thin support in val, event roles (per argument): 7 label(s) under 10 gold. Origin ×1, Instrument ×1, Buyer ×1, Giver ×2, Destination ×3, Target ×3, Attacker ×7.
Thin support in test, entities (per mention): 2 label(s) under 10 gold. MONEY ×1, WEAPON ×2.
Thin support in test, event types (per trigger mention): 11 label(s) under 10 gold. Transaction_Transfer-Money ×1, Contact_Phone-Write ×1, Life_Attack ×1, Justice_Arrest-Jail ×1, Contact_Meet ×2, Life_Injure ×3, Transaction_Transfer-Ownership ×5, Life_Marry ×5, Conflict_Demonstrate ×5, Personnel_End-Position ×8, Conflict_Attack ×9.
Thin support in test, event roles (per argument): 5 label(s) under 10 gold. Destination ×2, Origin ×2, Buyer ×2, Attacker ×3, Seller ×3.

### Events

**train.** 902 instances in 822 records, 0 triggerless. Trigger gold 899. Argument gold 1,374. Arguments per instance, mean 1.55. Trigger length in whitespace tokens, mean 3.84, single-token share 1.3%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 182 | 20.18% |
| Conflict_Attack | 131 | 14.52% |
| Life_Be-Born | 112 | 12.42% |
| Movement_Transport | 108 | 11.97% |
| Life_Die | 103 | 11.42% |
| Personnel_End-Position | 64 | 7.10% |
| Life_Marry | 39 | 4.32% |
| Transaction_Transfer-Ownership | 26 | 2.88% |
| Life_Injure | 24 | 2.66% |
| Conflict_Demonstrate | 24 | 2.66% |
| Transaction_Transfer-Money | 23 | 2.55% |
| Business_START-ORG | 22 | 2.44% |

5 further labels cover the remaining 44 (4.88%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 115 instances in 108 records, 0 triggerless. Trigger gold 115. Argument gold 178. Arguments per instance, mean 1.57. Trigger length in whitespace tokens, mean 3.49, single-token share 2.6%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 22 | 19.13% |
| Conflict_Attack | 20 | 17.39% |
| Personnel_End-Position | 18 | 15.65% |
| Life_Die | 17 | 14.78% |
| Movement_Transport | 10 | 8.70% |
| Life_Be-Born | 10 | 8.70% |
| Transaction_Transfer-Money | 3 | 2.61% |
| Conflict_Demonstrate | 3 | 2.61% |
| Life_Marry | 3 | 2.61% |
| Life_Injure | 3 | 2.61% |
| Business_START-ORG | 2 | 1.74% |

3 further labels cover the remaining 4 (3.48%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 108 instances in 97 records, 0 triggerless. Trigger gold 108. Argument gold 168. Arguments per instance, mean 1.56. Trigger length in whitespace tokens, mean 3.40, single-token share 5.6%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Personnel_Start-Position | 20 | 18.52% |
| Movement_Transport | 17 | 15.74% |
| Life_Be-Born | 16 | 14.81% |
| Life_Die | 14 | 12.96% |
| Conflict_Attack | 9 | 8.33% |
| Personnel_End-Position | 8 | 7.41% |
| Transaction_Transfer-Ownership | 5 | 4.63% |
| Life_Marry | 5 | 4.63% |
| Conflict_Demonstrate | 5 | 4.63% |
| Life_Injure | 3 | 2.78% |
| Contact_Meet | 2 | 1.85% |

4 further labels cover the remaining 4 (3.70%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0 | 1,394 | 0.00% | 0 | 0 | 0 | 1 | 1,393 | 0 |
| val | 0 | 180 | 0.00% | 0 | 0 | 0 | 0 | 180 | 0 |
| test | 0 | 168 | 0.00% | 0 | 0 | 0 | 0 | 168 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Place | 0 | 298 | 0.00% | 0 |
| Time | 0 | 287 | 0.00% | 0 |
| Person | 0 | 280 | 0.00% | 0 |
| Entity | 0 | 178 | 0.00% | 0 |
| Agent | 0 | 81 | 0.00% | 0 |
| Victim | 0 | 81 | 0.00% | 0 |
| Attacker | 0 | 58 | 0.00% | 0 |
| Destination | 0 | 40 | 0.00% | 0 |
| Origin | 0 | 22 | 0.00% | 0 |
| Organization | 0 | 14 | 0.00% | 0 |
| Buyer | 0 | 12 | 0.00% | 0 |
| Instrument | 0 | 12 | 0.00% | 0 |
| Target | 0 | 10 | 0.00% | 0 |
| Beneficiary | 0 | 7 | 0.00% | 0 |
| Giver | 0 | 5 | 0.00% | 0 |
| Money | 0 | 3 | 0.00% | 0 |
| Seller | 0 | 3 | 0.00% | 0 |
| Artifact | 0 | 1 | 0.00% | 0 |
| Price | 0 | 1 | 0.00% | 0 |
| Recipient | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Time | 0 | 41 | 0.00% | 0 |
| Place | 0 | 40 | 0.00% | 0 |
| Person | 0 | 33 | 0.00% | 0 |
| Entity | 0 | 18 | 0.00% | 0 |
| Agent | 0 | 17 | 0.00% | 0 |
| Victim | 0 | 13 | 0.00% | 0 |
| Attacker | 0 | 7 | 0.00% | 0 |
| Destination | 0 | 3 | 0.00% | 0 |
| Target | 0 | 3 | 0.00% | 0 |
| Giver | 0 | 2 | 0.00% | 0 |
| Buyer | 0 | 1 | 0.00% | 0 |
| Instrument | 0 | 1 | 0.00% | 0 |
| Origin | 0 | 1 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Place | 0 | 38 | 0.00% | 0 |
| Time | 0 | 36 | 0.00% | 0 |
| Person | 0 | 34 | 0.00% | 0 |
| Entity | 0 | 22 | 0.00% | 0 |
| Agent | 0 | 16 | 0.00% | 0 |
| Victim | 0 | 10 | 0.00% | 0 |
| Attacker | 0 | 3 | 0.00% | 0 |
| Seller | 0 | 3 | 0.00% | 0 |
| Buyer | 0 | 2 | 0.00% | 0 |
| Destination | 0 | 2 | 0.00% | 0 |
| Origin | 0 | 2 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.12 | 6.99% | 1.36 | 23.19% | 0.09% | 1,394 | 0 | 902 | 0 |
| val | 1.15 | 8.70% | 1.32 | 22.35% | 0.34% | 180 | 0 | 115 | 0 |
| test | 1.09 | 6.54% | 1.28 | 21.43% | 0.36% | 168 | 0 | 108 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 902 | 0.00% | 44 | 4.55% | 4.55% | 4.55% | 4.55% | 0.24% |
| val | 115 | 0.00% | 0 | n/a | n/a | n/a | n/a | 0.00% |
| test | 108 | 0.00% | 4 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 44 |
| val | 0 | 0 | 0 |
| test | 0 | 0 | 4 |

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
| PERSON | 4,571 | 46.10% |
| GEO | 2,212 | 22.31% |
| ORGANIZATION | 2,156 | 21.74% |
| FACILITY | 316 | 3.19% |
| TIME | 299 | 3.02% |

4 further labels cover the remaining 361 (3.64%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 560 | 43.24% |
| ORGANIZATION | 315 | 24.32% |
| GEO | 270 | 20.85% |
| FACILITY | 58 | 4.48% |
| TIME | 43 | 3.32% |

3 further labels cover the remaining 49 (3.78%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 638 | 49.23% |
| GEO | 277 | 21.37% |
| ORGANIZATION | 264 | 20.37% |
| FACILITY | 43 | 3.32% |
| TIME | 36 | 2.78% |

4 further labels cover the remaining 38 (2.93%). The table keeps the most common labels until they cover 95%, and at most 100.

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
