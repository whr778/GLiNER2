# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mee_turkish | train | 3,581 | 3,581 | 30,508 | 0 | 0 | 0 | 6,443 | 1,025 |
| mee_turkish | val | 448 | 448 | 4,154 | 0 | 0 | 0 | 830 | 174 |
| mee_turkish | test | 448 | 448 | 3,797 | 0 | 0 | 0 | 782 | 141 |

## mee_turkish

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 3,581 | 3,581 | 57 | 97 | 264 | 30,508 | 0 | 0 | 0 | 6,443 | 1,025 |
| val | 448 | 448 | 63 | 105 | 313 | 4,154 | 0 | 0 | 0 | 830 | 174 |
| test | 448 | 448 | 56 | 101 | 191 | 3,797 | 0 | 0 | 0 | 782 | 141 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERSON | 17,248 | 44.85% |
| GEO | 9,630 | 25.04% |
| ORGANIZATION | 7,188 | 18.69% |
| FACILITY | 1,989 | 5.17% |
| LOCATION | 1,257 | 3.27% |

2 further labels cover the remaining 1,147 (2.98%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Conflict_Attack | 1,870 | 22.30% |
| Movement_Transport | 1,321 | 15.75% |
| Personnel_Start-Position | 1,270 | 15.15% |
| Life_Die | 970 | 11.57% |
| Life_Be-Born | 592 | 7.06% |
| Personnel_End-Position | 434 | 5.18% |
| Life_Injure | 330 | 3.94% |
| Life_Marry | 284 | 3.39% |
| Transaction_Transfer-Ownership | 283 | 3.38% |
| Business_START-ORG | 264 | 3.15% |
| Contact_Meet | 172 | 2.05% |
| Contact_Phone-Write | 170 | 2.03% |
| Justice_Arrest-Jail | 169 | 2.02% |

3 further labels cover the remaining 256 (3.05%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Life_Be-Born / Person | 142 | 10.03% |
| Personnel_Start-Position / Person | 132 | 9.32% |
| Personnel_End-Position / Person | 103 | 7.27% |
| Conflict_Attack / Attacker | 102 | 7.20% |
| Movement_Transport / Destination | 89 | 6.29% |
| Movement_Transport / Agent | 85 | 6.00% |
| Life_Die / Victim | 75 | 5.30% |
| Personnel_Start-Position / Entity | 75 | 5.30% |
| Life_Marry / Person | 62 | 4.38% |
| Personnel_End-Position / Entity | 50 | 3.53% |
| Movement_Transport / Origin | 48 | 3.39% |
| Life_Be-Born / Place | 47 | 3.32% |
| Conflict_Attack / Place | 45 | 3.18% |
| Movement_Transport / Artifact | 42 | 2.97% |
| Conflict_Attack / Target | 41 | 2.90% |
| Business_START-ORG / Agent | 32 | 2.26% |
| Contact_Meet / Entity | 32 | 2.26% |
| Life_Die / Agent | 28 | 1.98% |
| Business_START-ORG / Organization | 18 | 1.27% |
| Contact_Phone-Write / Entity | 15 | 1.06% |
| Conflict_Attack / Instrument | 15 | 1.06% |
| Life_Die / Place | 14 | 0.99% |
| Transaction_Transfer-Ownership / Artifact | 12 | 0.85% |
| Personnel_Start-Position / Place | 11 | 0.78% |
| Transaction_Transfer-Ownership / Buyer | 10 | 0.71% |
| Justice_Arrest-Jail / Person | 10 | 0.71% |
| Conflict_Demonstrate / Entity | 9 | 0.64% |
| Transaction_Transfer-Ownership / Place | 7 | 0.49% |

18 further labels cover the remaining 65 (4.59%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| tur | 3,568 | 446 | 446 | 4,460 | 99.62% |
| und | 9 | 1 | 1 | 11 | 0.25% |
| eng | 4 | 1 | 1 | 6 | 0.13% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 448 |
| test_unique_inputs | 448 |
| train_records | 3,581 |
| train_unique_inputs | 3,581 |
| val_records | 448 |
| val_unique_inputs | 448 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0330 | 30,508 / 4,154 | GEO 25%→24%, ORGANIZATION 18%→20%, PERSON 45%→46%, VEHICLE 2%→1%, FACILITY 5%→5% |
| entities (per mention) | train / test | 0.0354 | 30,508 / 3,797 | ORGANIZATION 18%→21%, GEO 25%→23%, PERSON 45%→45%, VEHICLE 2%→1%, WEAPON 1%→1% |
| entities (per mention) | val / test | 0.0189 | 4,154 / 3,797 | FACILITY 5%→6%, ORGANIZATION 20%→21%, WEAPON 1%→1%, PERSON 46%→45%, GEO 24%→23% |
| event types (per trigger mention) | train / val | 0.0801 | 6,723 / 861 | Conflict_Attack 23%→19%, Personnel_Start-Position 15%→18%, Life_Die 11%→13%, Life_Injure 4%→3%, Life_Marry 4%→3% |
| event types (per trigger mention) | train / test | 0.0873 | 6,723 / 801 | Conflict_Attack 23%→20%, Personnel_Start-Position 15%→17%, Contact_Phone-Write 2%→4%, Personnel_End-Position 5%→4%, Life_Injure 4%→3% |
| event types (per trigger mention) | val / test | 0.0456 | 861 / 801 | Contact_Phone-Write 1%→4%, Personnel_End-Position 6%→4%, Life_Die 13%→12%, Movement_Transport 16%→15%, Conflict_Demonstrate 2%→2% |
| event roles (per argument) | train / val | 0.1714 WARN | 1,080 / 181 | Origin 2%→8%, Destination 6%→11%, Place 11%→7%, Attacker 8%→4%, Agent 12%→8% |
| event roles (per argument) | train / test | 0.1527 WARN | 1,080 / 155 | Person 32%→39%, Agent 12%→7%, Entity 13%→11%, Victim 6%→4%, Origin 2%→5% |
| event roles (per argument) | val / test | 0.2004 WARN | 181 / 155 | Person 29%→39%, Destination 11%→5%, Attacker 4%→8%, Origin 8%→5%, Place 7%→10% |

Thin support in val, event types (per trigger mention): 2 label(s) under 10 gold. Life_Divorce ×1, Transaction_Transfer-Money ×8.
Thin support in val, event roles (per argument): 8 label(s) under 10 gold. Buyer ×2, Giver ×2, Recipient ×2, Organization ×3, Instrument ×3, Target ×5, Attacker ×7, Victim ×9.
Thin support in test, event types (per trigger mention): 2 label(s) under 10 gold. Life_Divorce ×3, Transaction_Transfer-Money ×8.
Thin support in test, event roles (per argument): 9 label(s) under 10 gold. Vehicle ×1, Target ×2, Beneficiary ×2, Organization ×3, Buyer ×3, Victim ×6, Origin ×7, Artifact ×7, Destination ×8.

### Events

**train.** 6,723 instances in 3,298 records, 0 triggerless. Trigger gold 6,443. Argument gold 1,025. Arguments per instance, mean 0.16. Trigger length in whitespace tokens, mean 1.14, single-token share 86.7%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Conflict_Attack | 1,545 | 22.98% |
| Movement_Transport | 1,063 | 15.81% |
| Personnel_Start-Position | 975 | 14.50% |
| Life_Die | 765 | 11.38% |
| Life_Be-Born | 488 | 7.26% |
| Personnel_End-Position | 354 | 5.27% |
| Life_Injure | 282 | 4.19% |
| Life_Marry | 239 | 3.55% |
| Transaction_Transfer-Ownership | 217 | 3.23% |
| Business_START-ORG | 207 | 3.08% |
| Contact_Meet | 132 | 1.96% |
| Contact_Phone-Write | 128 | 1.90% |

4 further labels cover the remaining 328 (4.88%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 861 instances in 408 records, 0 triggerless. Trigger gold 830. Argument gold 174. Arguments per instance, mean 0.21. Trigger length in whitespace tokens, mean 1.17, single-token share 84.6%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Conflict_Attack | 166 | 19.28% |
| Personnel_Start-Position | 155 | 18.00% |
| Movement_Transport | 137 | 15.91% |
| Life_Die | 110 | 12.78% |
| Life_Be-Born | 54 | 6.27% |
| Personnel_End-Position | 50 | 5.81% |
| Transaction_Transfer-Ownership | 35 | 4.07% |
| Business_START-ORG | 29 | 3.37% |
| Life_Injure | 25 | 2.90% |
| Justice_Arrest-Jail | 22 | 2.56% |
| Life_Marry | 22 | 2.56% |
| Contact_Meet | 20 | 2.32% |

4 further labels cover the remaining 36 (4.18%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 801 instances in 421 records, 0 triggerless. Trigger gold 782. Argument gold 141. Arguments per instance, mean 0.19. Trigger length in whitespace tokens, mean 1.14, single-token share 86.6%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Conflict_Attack | 159 | 19.85% |
| Personnel_Start-Position | 140 | 17.48% |
| Movement_Transport | 121 | 15.11% |
| Life_Die | 95 | 11.86% |
| Life_Be-Born | 50 | 6.24% |
| Transaction_Transfer-Ownership | 31 | 3.87% |
| Personnel_End-Position | 30 | 3.75% |
| Contact_Phone-Write | 30 | 3.75% |
| Business_START-ORG | 28 | 3.50% |
| Life_Injure | 23 | 2.87% |
| Life_Marry | 23 | 2.87% |
| Justice_Arrest-Jail | 21 | 2.62% |
| Contact_Meet | 20 | 2.50% |

3 further labels cover the remaining 30 (3.75%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 2 | 1,080 | 0.19% | 1 | 1 | 0 | 1 | 1,077 | 0 |
| val | 1 | 181 | 0.55% | 0 | 1 | 0 | 0 | 180 | 0 |
| test | 0 | 155 | 0.00% | 0 | 0 | 0 | 1 | 154 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 341 | 0.00% | 0 |
| Entity | 0 | 142 | 0.00% | 0 |
| Agent | 0 | 128 | 0.00% | 0 |
| Place | 0 | 120 | 0.00% | 0 |
| Attacker | 0 | 82 | 0.00% | 0 |
| Victim | 0 | 65 | 0.00% | 0 |
| Destination | 1 | 61 | 1.64% | 0 |
| Artifact | 0 | 36 | 0.00% | 0 |
| Target | 0 | 34 | 0.00% | 0 |
| Origin | 0 | 26 | 0.00% | 0 |
| Instrument | 1 | 15 | 6.67% | 0 |
| Organization | 0 | 12 | 0.00% | 0 |
| Buyer | 0 | 5 | 0.00% | 0 |
| Seller | 0 | 5 | 0.00% | 0 |
| Giver | 0 | 3 | 0.00% | 0 |
| Recipient | 0 | 3 | 0.00% | 0 |
| Beneficiary | 0 | 1 | 0.00% | 0 |
| Vehicle | 0 | 1 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 52 | 0.00% | 0 |
| Entity | 0 | 22 | 0.00% | 0 |
| Destination | 0 | 20 | 0.00% | 0 |
| Agent | 0 | 15 | 0.00% | 0 |
| Origin | 0 | 15 | 0.00% | 0 |
| Place | 0 | 13 | 0.00% | 0 |
| Artifact | 0 | 11 | 0.00% | 0 |
| Victim | 1 | 9 | 11.11% | 0 |
| Attacker | 0 | 7 | 0.00% | 0 |
| Target | 0 | 5 | 0.00% | 0 |
| Instrument | 0 | 3 | 0.00% | 0 |
| Organization | 0 | 3 | 0.00% | 0 |
| Buyer | 0 | 2 | 0.00% | 0 |
| Giver | 0 | 2 | 0.00% | 0 |
| Recipient | 0 | 2 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 60 | 0.00% | 0 |
| Entity | 0 | 17 | 0.00% | 0 |
| Place | 0 | 15 | 0.00% | 0 |
| Attacker | 0 | 13 | 0.00% | 0 |
| Agent | 0 | 11 | 0.00% | 0 |
| Destination | 0 | 8 | 0.00% | 0 |
| Artifact | 0 | 7 | 0.00% | 0 |
| Origin | 0 | 7 | 0.00% | 0 |
| Victim | 0 | 6 | 0.00% | 0 |
| Buyer | 0 | 3 | 0.00% | 0 |
| Organization | 0 | 3 | 0.00% | 0 |
| Beneficiary | 0 | 2 | 0.00% | 0 |
| Target | 0 | 2 | 0.00% | 0 |
| Vehicle | 0 | 1 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.16 | 11.24% | 1.31 | 20.46% | 3.38% | 1,080 | 0 | 6,723 | 0 |
| val | 1.14 | 9.72% | 1.28 | 20.44% | 2.69% | 181 | 0 | 861 | 0 |
| test | 1.09 | 8.29% | 1.41 | 23.87% | 5.54% | 155 | 0 | 801 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 6,723 | 0.00% | 3,364 | 1.43% | 1.43% | 0.83% | 0.54% | 1.24% |
| val | 861 | 0.00% | 388 | 1.80% | 1.80% | 0.52% | 0.00% | 1.72% |
| test | 801 | 0.00% | 292 | 3.42% | 3.42% | 1.71% | 1.37% | 1.90% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 3,364 |
| val | 0 | 0 | 388 |
| test | 0 | 0 | 292 |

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
| PERSON | 13,611 | 44.61% |
| GEO | 7,766 | 25.46% |
| ORGANIZATION | 5,575 | 18.27% |
| FACILITY | 1,582 | 5.19% |
| LOCATION | 1,010 | 3.31% |

2 further labels cover the remaining 964 (3.16%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PERSON | 1,915 | 46.10% |
| GEO | 980 | 23.59% |
| ORGANIZATION | 827 | 19.91% |
| FACILITY | 196 | 4.72% |
| LOCATION | 124 | 2.99% |

2 further labels cover the remaining 112 (2.70%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERSON | 1,722 | 45.35% |
| GEO | 884 | 23.28% |
| ORGANIZATION | 786 | 20.70% |
| FACILITY | 211 | 5.56% |
| LOCATION | 123 | 3.24% |

2 further labels cover the remaining 71 (1.87%). The table keeps the most common labels until they cover 95%, and at most 100.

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
