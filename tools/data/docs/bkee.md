# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bkee | train | 3,395 | 3,395 | 7,046 | 0 | 0 | 0 | 4,321 | 7,795 |
| bkee | val | 1,307 | 1,307 | 2,716 | 0 | 0 | 0 | 1,632 | 2,973 |
| bkee | test | 1,213 | 1,213 | 2,630 | 0 | 0 | 0 | 1,485 | 2,841 |

## bkee

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 3,395 | 3,395 | 28 | 53 | 161 | 7,046 | 0 | 0 | 0 | 4,321 | 7,795 |
| val | 1,307 | 1,307 | 29 | 55 | 136 | 2,716 | 0 | 0 | 0 | 1,632 | 2,973 |
| test | 1,213 | 1,213 | 27 | 52 | 144 | 2,630 | 0 | 0 | 0 | 1,485 | 2,841 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PER | 5,665 | 45.71% |
| ORG | 1,619 | 13.06% |
| TIME | 1,513 | 12.21% |
| GPE | 1,026 | 8.28% |
| LOC | 455 | 3.67% |
| JOB | 384 | 3.10% |
| FAC | 361 | 2.91% |
| MONEY | 337 | 2.72% |
| CRIME | 308 | 2.49% |
| VEH | 288 | 2.32% |

2 further labels cover the remaining 436 (3.52%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

| label | count | share |
| --- | --- | --- |
| Transport | 994 | 13.12% |
| Attack | 963 | 12.71% |
| Die | 613 | 8.09% |
| Transfer-ownership | 447 | 5.90% |
| Transfer-money | 422 | 5.57% |
| Arrest-jail | 383 | 5.05% |
| End-position | 349 | 4.61% |
| Declare-bankruptcy | 327 | 4.32% |
| Marry | 245 | 3.23% |
| Meet | 243 | 3.21% |
| Divorce | 233 | 3.07% |
| Sentence | 192 | 2.53% |
| Pardon | 184 | 2.43% |
| Release-parole | 180 | 2.38% |
| Elect | 173 | 2.28% |
| Trial-hearing | 151 | 1.99% |
| Demonstrate | 150 | 1.98% |
| Injure | 146 | 1.93% |
| Phone-write | 143 | 1.89% |
| Start-org | 141 | 1.86% |
| Be-born | 119 | 1.57% |
| Execute | 95 | 1.25% |
| Extradite | 86 | 1.13% |
| End-org | 78 | 1.03% |
| Start-position | 77 | 1.02% |
| Appeal | 68 | 0.90% |

7 further labels cover the remaining 376 (4.96%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Attack / Target | 620 | 4.54% |
| Attack / Attacker | 604 | 4.42% |
| Transport / Destination | 590 | 4.32% |
| Transport / Artifact | 559 | 4.09% |
| Die / Victim | 535 | 3.91% |
| Transport / Agent | 491 | 3.59% |
| Arrest-jail / Person | 368 | 2.69% |
| Meet / Entity | 331 | 2.42% |
| End-position / Person | 322 | 2.36% |
| Marry / Person | 294 | 2.15% |
| Divorce / Person | 258 | 1.89% |
| Attack / Place | 243 | 1.78% |
| Transfer-money / Money | 238 | 1.74% |
| Attack / Instrument | 237 | 1.73% |
| Transport / Time | 237 | 1.73% |
| Declare-bankruptcy / Org | 236 | 1.73% |
| Phone-write / Entity | 231 | 1.69% |
| Transfer-money / Giver | 230 | 1.68% |
| Transfer-ownership / Seller | 204 | 1.49% |
| Die / Agent | 190 | 1.39% |
| Transfer-ownership / Buyer | 180 | 1.32% |
| Sentence / Sentence | 179 | 1.31% |
| Arrest-jail / Agent | 178 | 1.30% |
| Transfer-money / Recipient | 177 | 1.29% |
| End-position / Position | 176 | 1.29% |
| Sentence / Defendant | 169 | 1.24% |
| Transport / Vehicle | 156 | 1.14% |
| Transport / Origin | 141 | 1.03% |
| Release-parole / Person | 140 | 1.02% |
| Elect / Person | 139 | 1.02% |
| Injure / Victim | 132 | 0.97% |
| Arrest-jail / Time | 130 | 0.95% |
| Elect / Position | 127 | 0.93% |
| Start-org / Org | 125 | 0.91% |
| Attack / Time | 121 | 0.89% |
| Die / Place | 118 | 0.86% |
| Be-born / Person | 118 | 0.86% |
| Transfer-ownership / Artifact | 115 | 0.84% |
| Pardon / Defendant | 115 | 0.84% |
| Demonstrate / Entity | 109 | 0.80% |
| End-position / Entity | 106 | 0.78% |
| Trial-hearing / Defendant | 104 | 0.76% |
| Sentence / Adjudicator | 101 | 0.74% |
| Sentence / Crime | 98 | 0.72% |
| Demonstrate / Place | 95 | 0.70% |
| Meet / Time | 91 | 0.67% |
| Be-born / Time | 90 | 0.66% |
| Start-org / Agent | 80 | 0.59% |
| Arrest-jail / Crime | 77 | 0.56% |
| Pardon / Adjudicator | 75 | 0.55% |
| Release-parole / Entity | 74 | 0.54% |
| Start-position / Person | 72 | 0.53% |
| End-org / Org | 72 | 0.53% |
| Arrest-jail / Place | 70 | 0.51% |
| Transfer-ownership / Price | 69 | 0.50% |
| Die / Time | 69 | 0.50% |
| Execute / Person | 68 | 0.50% |
| Marry / Time | 68 | 0.50% |
| Transfer-ownership / Time | 64 | 0.47% |
| End-position / Time | 64 | 0.47% |
| Sentence / Time | 62 | 0.45% |
| Trial-hearing / Adjudicator | 58 | 0.42% |
| Transfer-money / Time | 57 | 0.42% |
| Start-org / Time | 57 | 0.42% |
| Appeal / Defendant | 57 | 0.42% |
| Demonstrate / Time | 56 | 0.41% |
| Nominate / Person | 54 | 0.40% |
| Extradite / Person | 54 | 0.40% |
| Trial-hearing / Time | 52 | 0.38% |
| Convict / Defendant | 52 | 0.38% |
| Elect / Time | 51 | 0.37% |
| Divorce / Time | 50 | 0.37% |
| Charge-indict / Defendant | 48 | 0.35% |
| Merge-org / Org | 48 | 0.35% |
| Start-position / Position | 47 | 0.34% |
| Sue / Plaintiff | 46 | 0.34% |
| Elect / Entity | 45 | 0.33% |
| Trial-hearing / Crime | 43 | 0.31% |
| Fine / Entity | 42 | 0.31% |
| Nominate / Position | 39 | 0.29% |
| Arquit / Defendant | 38 | 0.28% |
| Declare-bankruptcy / Time | 37 | 0.27% |
| Meet / Place | 36 | 0.26% |
| Sue / Defendant | 35 | 0.26% |
| Be-born / Place | 35 | 0.26% |
| Transfer-ownership / Place | 34 | 0.25% |
| Transfer-ownership / Beneficiary | 34 | 0.25% |
| Fine / Money | 34 | 0.25% |
| Convict / Crime | 33 | 0.24% |
| Transfer-money / Beneficiary | 32 | 0.23% |
| Start-position / Time | 32 | 0.23% |
| Release-parole / Time | 31 | 0.23% |
| Injure / Agent | 28 | 0.20% |
| Charge-indict / Crime | 28 | 0.20% |
| Nominate / Agent | 27 | 0.20% |
| Charge-indict / Prosecutor | 26 | 0.19% |

57 further labels cover the remaining 660 (4.83%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

None.


#### Structures

None.


### Label descriptions

What the abbreviations in this dataset stand for.
ACE 2005 entity guidelines, which BKEE's annotation follows. SEN is the ACE sentence value.

| label | description |
| --- | --- |
| FAC | facility: a building or other permanent structure |
| GPE | geo-political entity: a country, city, or other region defined by a political group |
| LOC | geographical place, such as a river, mountain, or area |
| ORG | organization |
| PER | person |
| SEN | sentence: a penalty or prison term |
| VEH | vehicle |
| WEA | weapon |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| vie | 3,392 | 1,305 | 1,213 | 5,910 | 99.92% |
| und | 3 | 2 | 0 | 5 | 0.08% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 1,213 |
| test_unique_inputs | 1,213 |
| train_records | 3,395 |
| train_unique_inputs | 3,395 |
| val_records | 1,307 |
| val_unique_inputs | 1,307 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0308 | 7,046 / 2,716 | TIME 12%→13%, FAC 3%→3%, VEH 2%→3%, JOB 3%→2%, CRIME 2%→3% |
| entities (per mention) | train / test | 0.0403 | 7,046 / 2,630 | PER 45%→47%, ORG 13%→12%, FAC 3%→2%, GPE 9%→8%, LOC 4%→4% |
| entities (per mention) | val / test | 0.0411 | 2,716 / 2,630 | PER 45%→47%, JOB 2%→4%, CRIME 3%→2%, TIME 13%→12%, ORG 13%→12% |
| event types (per trigger mention) | train / val | 0.0995 | 4,410 / 1,660 | Attack 13%→10%, Transport 14%→12%, Arrest-jail 5%→7%, Release-parole 2%→3%, Divorce 3%→4% |
| event types (per trigger mention) | train / test | 0.1185 | 4,410 / 1,508 | End-position 4%→7%, Marry 3%→5%, Declare-bankruptcy 5%→3%, Die 8%→9%, Divorce 3%→4% |
| event types (per trigger mention) | val / test | 0.1644 WARN | 1,660 / 1,508 | End-position 3%→7%, Attack 10%→14%, Arrest-jail 7%→4%, Die 7%→9%, Release-parole 3%→1% |
| event roles (per argument) | train / val | 0.0671 | 7,831 / 2,983 | Entity 6%→9%, Time 11%→13%, Target 5%→4%, Destination 5%→4%, Attacker 5%→4% |
| event roles (per argument) | train / test | 0.0545 | 7,831 / 2,854 | Org 4%→2%, Person 13%→15%, Entity 6%→7%, Victim 5%→6%, Defendant 5%→4% |
| event roles (per argument) | val / test | 0.0673 | 2,983 / 2,854 | Org 4%→2%, Entity 9%→7%, Position 2%→3%, Person 14%→15%, Artifact 4%→5% |

Thin support in val, event types (per trigger mention): 5 label(s) under 10 gold. Merge-org ×4, Charge-indict ×6, Arquit ×8, Fine ×8, Convict ×8.
Thin support in val, event roles (per argument): 2 label(s) under 10 gold. Prosecutor ×6, Plaintiff ×9.
Thin support in test, event types (per trigger mention): 6 label(s) under 10 gold. Merge-org ×1, End-org ×6, Convict ×7, Arquit ×8, Sue ×9, Execute ×9.
Thin support in test, event roles (per argument): 2 label(s) under 10 gold. Plaintiff ×5, Prosecutor ×8.

### Events

**train.** 4,410 instances in 3,395 records, 0 triggerless. Trigger gold 4,321. Argument gold 7,795. Arguments per instance, mean 1.78. Trigger length in whitespace tokens, mean 1.76, single-token share 33.1%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Transport | 596 | 13.51% |
| Attack | 584 | 13.24% |
| Die | 351 | 7.96% |
| Transfer-ownership | 260 | 5.90% |
| Transfer-money | 259 | 5.87% |
| Arrest-jail | 218 | 4.94% |
| Declare-bankruptcy | 201 | 4.56% |
| End-position | 190 | 4.31% |
| Meet | 142 | 3.22% |
| Marry | 125 | 2.83% |
| Divorce | 112 | 2.54% |
| Elect | 109 | 2.47% |
| Sentence | 104 | 2.36% |
| Pardon | 101 | 2.29% |
| Release-parole | 100 | 2.27% |
| Trial-hearing | 94 | 2.13% |
| Demonstrate | 83 | 1.88% |
| Be-born | 74 | 1.68% |
| Start-org | 72 | 1.63% |
| Phone-write | 71 | 1.61% |
| Injure | 70 | 1.59% |
| Execute | 61 | 1.38% |
| Extradite | 60 | 1.36% |
| End-org | 51 | 1.16% |
| Charge-indict | 46 | 1.04% |
| Sue | 44 | 1.00% |
| Start-position | 43 | 0.98% |

6 further labels cover the remaining 189 (4.29%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 1,660 instances in 1,307 records, 0 triggerless. Trigger gold 1,632. Argument gold 2,973. Arguments per instance, mean 1.80. Trigger length in whitespace tokens, mean 1.75, single-token share 32.3%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Transport | 194 | 11.69% |
| Attack | 174 | 10.48% |
| Die | 121 | 7.29% |
| Arrest-jail | 110 | 6.63% |
| Transfer-ownership | 106 | 6.39% |
| Transfer-money | 91 | 5.48% |
| Declare-bankruptcy | 80 | 4.82% |
| Meet | 65 | 3.92% |
| Divorce | 62 | 3.73% |
| Release-parole | 58 | 3.49% |
| End-position | 53 | 3.19% |
| Sentence | 50 | 3.01% |
| Marry | 49 | 2.95% |
| Start-org | 46 | 2.77% |
| Pardon | 45 | 2.71% |
| Demonstrate | 40 | 2.41% |
| Injure | 40 | 2.41% |
| Elect | 37 | 2.23% |
| Trial-hearing | 36 | 2.17% |
| Phone-write | 32 | 1.93% |
| Execute | 25 | 1.51% |
| End-org | 21 | 1.27% |
| Appeal | 16 | 0.96% |
| Start-position | 16 | 0.96% |
| Be-born | 16 | 0.96% |

8 further labels cover the remaining 77 (4.64%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 1,508 instances in 1,213 records, 0 triggerless. Trigger gold 1,485. Argument gold 2,841. Arguments per instance, mean 1.89. Trigger length in whitespace tokens, mean 1.74, single-token share 33.9%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Attack | 205 | 13.59% |
| Transport | 204 | 13.53% |
| Die | 141 | 9.35% |
| End-position | 106 | 7.03% |
| Transfer-ownership | 81 | 5.37% |
| Transfer-money | 72 | 4.77% |
| Marry | 71 | 4.71% |
| Divorce | 59 | 3.91% |
| Arrest-jail | 55 | 3.65% |
| Declare-bankruptcy | 46 | 3.05% |
| Phone-write | 40 | 2.65% |
| Pardon | 38 | 2.52% |
| Sentence | 38 | 2.52% |
| Meet | 36 | 2.39% |
| Injure | 36 | 2.39% |
| Be-born | 29 | 1.92% |
| Demonstrate | 27 | 1.79% |
| Elect | 27 | 1.79% |
| Start-org | 23 | 1.53% |
| Release-parole | 22 | 1.46% |
| Fine | 22 | 1.46% |
| Trial-hearing | 21 | 1.39% |
| Start-position | 18 | 1.19% |
| Nominate | 18 | 1.19% |

9 further labels cover the remaining 73 (4.84%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 4 | 7,831 | 0.05% | 1 | 3 | 2 | 0 | 7,825 | 0 |
| val | 0 | 2,983 | 0.00% | 0 | 0 | 0 | 0 | 2,983 | 0 |
| test | 0 | 2,854 | 0.00% | 0 | 0 | 0 | 0 | 2,854 | 0 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

**train by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 1,050 | 0.00% | 0 |
| Time | 0 | 892 | 0.00% | 0 |
| Agent | 0 | 584 | 0.00% | 0 |
| Entity | 0 | 485 | 0.00% | 0 |
| Place | 0 | 478 | 0.00% | 0 |
| Artifact | 0 | 398 | 0.00% | 0 |
| Defendant | 0 | 382 | 0.00% | 0 |
| Target | 0 | 382 | 0.00% | 0 |
| Destination | 0 | 365 | 0.00% | 0 |
| Victim | 0 | 364 | 0.00% | 0 |
| Attacker | 0 | 361 | 0.00% | 0 |
| Org | 0 | 305 | 0.00% | 0 |
| Position | 0 | 223 | 0.00% | 0 |
| Adjudicator | 0 | 186 | 0.00% | 0 |
| Crime | 0 | 186 | 0.00% | 0 |
| Money | 0 | 158 | 0.00% | 0 |
| Instrument | 3 | 145 | 2.07% | 0 |
| Giver | 0 | 143 | 0.00% | 0 |
| Seller | 0 | 123 | 0.00% | 0 |
| Buyer | 0 | 113 | 0.00% | 0 |
| Recipient | 0 | 103 | 0.00% | 0 |
| Origin | 0 | 91 | 0.00% | 0 |
| Sentence | 1 | 91 | 1.10% | 0 |
| Vehicle | 0 | 91 | 0.00% | 0 |
| Price | 0 | 41 | 0.00% | 0 |
| Beneficiary | 0 | 38 | 0.00% | 0 |
| Plaintiff | 0 | 32 | 0.00% | 0 |
| Prosecutor | 0 | 21 | 0.00% | 0 |

**val by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 411 | 0.00% | 0 |
| Time | 0 | 377 | 0.00% | 0 |
| Entity | 0 | 261 | 0.00% | 0 |
| Agent | 0 | 240 | 0.00% | 0 |
| Place | 0 | 197 | 0.00% | 0 |
| Victim | 0 | 144 | 0.00% | 0 |
| Artifact | 0 | 128 | 0.00% | 0 |
| Defendant | 0 | 121 | 0.00% | 0 |
| Attacker | 0 | 113 | 0.00% | 0 |
| Destination | 0 | 113 | 0.00% | 0 |
| Target | 0 | 113 | 0.00% | 0 |
| Org | 0 | 109 | 0.00% | 0 |
| Crime | 0 | 86 | 0.00% | 0 |
| Adjudicator | 0 | 73 | 0.00% | 0 |
| Position | 0 | 67 | 0.00% | 0 |
| Instrument | 0 | 60 | 0.00% | 0 |
| Money | 0 | 56 | 0.00% | 0 |
| Sentence | 0 | 45 | 0.00% | 0 |
| Giver | 0 | 42 | 0.00% | 0 |
| Recipient | 0 | 41 | 0.00% | 0 |
| Seller | 0 | 39 | 0.00% | 0 |
| Buyer | 0 | 38 | 0.00% | 0 |
| Vehicle | 0 | 37 | 0.00% | 0 |
| Origin | 0 | 27 | 0.00% | 0 |
| Price | 0 | 17 | 0.00% | 0 |
| Beneficiary | 0 | 13 | 0.00% | 0 |
| Plaintiff | 0 | 9 | 0.00% | 0 |
| Prosecutor | 0 | 6 | 0.00% | 0 |

**test by role.**

| role | inside | placed | inside share | unmeasured |
| --- | --- | --- | --- | --- |
| Person | 0 | 426 | 0.00% | 0 |
| Time | 0 | 338 | 0.00% | 0 |
| Entity | 0 | 213 | 0.00% | 0 |
| Agent | 0 | 211 | 0.00% | 0 |
| Place | 0 | 167 | 0.00% | 0 |
| Victim | 0 | 159 | 0.00% | 0 |
| Artifact | 0 | 148 | 0.00% | 0 |
| Attacker | 0 | 130 | 0.00% | 0 |
| Destination | 0 | 125 | 0.00% | 0 |
| Target | 0 | 125 | 0.00% | 0 |
| Defendant | 0 | 115 | 0.00% | 0 |
| Position | 0 | 99 | 0.00% | 0 |
| Adjudicator | 0 | 70 | 0.00% | 0 |
| Org | 0 | 67 | 0.00% | 0 |
| Crime | 0 | 61 | 0.00% | 0 |
| Money | 0 | 59 | 0.00% | 0 |
| Instrument | 0 | 54 | 0.00% | 0 |
| Giver | 0 | 45 | 0.00% | 0 |
| Sentence | 0 | 43 | 0.00% | 0 |
| Seller | 0 | 42 | 0.00% | 0 |
| Recipient | 0 | 33 | 0.00% | 0 |
| Buyer | 0 | 29 | 0.00% | 0 |
| Origin | 0 | 28 | 0.00% | 0 |
| Vehicle | 0 | 28 | 0.00% | 0 |
| Beneficiary | 0 | 15 | 0.00% | 0 |
| Price | 0 | 11 | 0.00% | 0 |
| Prosecutor | 0 | 8 | 0.00% | 0 |
| Plaintiff | 0 | 5 | 0.00% | 0 |

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.07 | 5.83% | 1.04 | 3.74% | 0.00% | 7,831 | 0 | 4,410 | 0 |
| val | 1.06 | 5.18% | 1.05 | 4.19% | 0.00% | 2,983 | 0 | 1,660 | 0 |
| test | 1.05 | 4.05% | 1.05 | 4.17% | 0.00% | 2,854 | 0 | 1,508 | 0 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 4,410 | 0.00% | 330 | 47.88% | 41.82% | 30.30% | 18.18% | 3.83% |
| val | 1,660 | 0.00% | 95 | 46.32% | 42.11% | 33.68% | 22.11% | 3.06% |
| test | 1,508 | 0.00% | 78 | 53.85% | 44.87% | 28.21% | 17.95% | 2.89% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 0 | 0 | 330 |
| val | 0 | 0 | 95 |
| test | 0 | 0 | 78 |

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
| PER | 3,198 | 45.39% |
| ORG | 948 | 13.45% |
| TIME | 842 | 11.95% |
| GPE | 607 | 8.61% |
| LOC | 251 | 3.56% |
| FAC | 237 | 3.36% |
| JOB | 220 | 3.12% |
| MONEY | 196 | 2.78% |
| CRIME | 171 | 2.43% |
| VEH | 147 | 2.09% |

2 further labels cover the remaining 229 (3.25%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| PER | 1,226 | 45.14% |
| TIME | 352 | 12.96% |
| ORG | 351 | 12.92% |
| GPE | 221 | 8.14% |
| LOC | 94 | 3.46% |
| CRIME | 81 | 2.98% |
| VEH | 76 | 2.80% |
| MONEY | 71 | 2.61% |
| FAC | 68 | 2.50% |
| JOB | 66 | 2.43% |

2 further labels cover the remaining 110 (4.05%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PER | 1,241 | 47.19% |
| ORG | 320 | 12.17% |
| TIME | 319 | 12.13% |
| GPE | 198 | 7.53% |
| LOC | 110 | 4.18% |
| JOB | 98 | 3.73% |
| MONEY | 70 | 2.66% |
| VEH | 65 | 2.47% |
| FAC | 56 | 2.13% |
| CRIME | 56 | 2.13% |

2 further labels cover the remaining 97 (3.69%). The table keeps the most common labels until they cover 95%, and at most 100.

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
