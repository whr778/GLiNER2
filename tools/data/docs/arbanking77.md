# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| arbanking77 | train | 21,559 | 21,559 | 0 | 0 | 21,559 | 0 | 0 | 0 |
| arbanking77 | val | 2,464 | 2,464 | 0 | 0 | 2,464 | 0 | 0 | 0 |
| arbanking77 | test | 7,381 | 7,381 | 0 | 0 | 7,381 | 0 | 0 | 0 |

## arbanking77

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 21,559 | 21,559 | 8 | 17 | 74 | 0 | 0 | 21,559 | 0 | 0 | 0 |
| val | 2,464 | 2,464 | 8 | 18 | 65 | 0 | 0 | 2,464 | 0 | 0 | 0 |
| test | 7,381 | 7,381 | 8 | 15 | 64 | 0 | 0 | 7,381 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

None.


#### Relations

None.


#### Events

None.


#### Event roles

None.


#### Classifications

| label | count | share |
| --- | --- | --- |
| banking intent / transaction charged twice | 632 | 2.01% |
| banking intent / transfer not received by recipient | 599 | 1.91% |
| banking intent / card payment wrong exchange rate | 583 | 1.86% |
| banking intent / beneficiary not allowed | 573 | 1.82% |
| banking intent / wrong amount of cash received | 564 | 1.80% |
| banking intent / reverted card payment? | 559 | 1.78% |
| banking intent / order physical card | 555 | 1.77% |
| banking intent / card arrival | 542 | 1.73% |
| banking intent / card linking | 542 | 1.73% |
| banking intent / transfer timing | 542 | 1.73% |
| banking intent / balance not updated after bank transfer | 538 | 1.71% |
| banking intent / pending top up | 536 | 1.71% |
| banking intent / transfer fee charged | 535 | 1.70% |
| banking intent / card payment fee charged | 511 | 1.63% |
| banking intent / direct debit payment not recognised | 490 | 1.56% |
| banking intent / declined cash withdrawal | 489 | 1.56% |
| banking intent / pending cash withdrawal | 487 | 1.55% |
| banking intent / Refund not showing up | 477 | 1.52% |
| banking intent / visa or mastercard | 476 | 1.52% |
| banking intent / cash withdrawal charge | 468 | 1.49% |
| banking intent / extra charge on statement | 466 | 1.48% |
| banking intent / wrong exchange rate for cash withdrawal | 456 | 1.45% |
| banking intent / balance not updated after cheque or cash deposit | 455 | 1.45% |
| banking intent / pending card payment | 447 | 1.42% |
| banking intent / passcode forgotten | 439 | 1.40% |
| banking intent / declined card payment | 436 | 1.39% |
| banking intent / automatic top up | 435 | 1.39% |
| banking intent / request refund | 422 | 1.34% |
| banking intent / top up failed | 422 | 1.34% |
| banking intent / cancel transfer | 421 | 1.34% |
| banking intent / compromised card | 421 | 1.34% |
| banking intent / failed transfer | 421 | 1.34% |
| banking intent / card payment not recognised | 418 | 1.33% |
| banking intent / disposable card limits | 417 | 1.33% |
| banking intent / cash withdrawal not recognised | 417 | 1.33% |
| banking intent / transfer into account | 415 | 1.32% |
| banking intent / activate my card | 415 | 1.32% |
| banking intent / lost or stolen phone | 409 | 1.30% |
| banking intent / pending transfer | 406 | 1.29% |
| banking intent / top up by cash or cheque | 406 | 1.29% |
| banking intent / getting spare card | 403 | 1.28% |
| banking intent / get physical card | 396 | 1.26% |
| banking intent / pin blocked | 393 | 1.25% |
| banking intent / terminate account | 393 | 1.25% |
| banking intent / declined transfer | 391 | 1.25% |
| banking intent / top up reverted | 380 | 1.21% |
| banking intent / age limit | 374 | 1.19% |
| banking intent / fiat currency support | 373 | 1.19% |
| banking intent / exchange via app | 372 | 1.18% |
| banking intent / card delivery estimate | 364 | 1.16% |
| banking intent / supported cards and currencies | 357 | 1.14% |
| banking intent / exchange charge | 355 | 1.13% |
| banking intent / card about to expire | 352 | 1.12% |
| banking intent / change pin | 351 | 1.12% |
| banking intent / apple pay or google pay | 347 | 1.10% |
| banking intent / why verify identity | 345 | 1.10% |
| banking intent / edit personal details | 339 | 1.08% |
| banking intent / country support | 339 | 1.08% |
| banking intent / verify top up | 338 | 1.08% |
| banking intent / exchange rate | 337 | 1.07% |
| banking intent / top up by bank transfer charge | 336 | 1.07% |
| banking intent / topping up by card | 327 | 1.04% |
| banking intent / verify source of funds | 326 | 1.04% |
| banking intent / card not working | 325 | 1.03% |
| banking intent / card swallowed | 318 | 1.01% |
| banking intent / top up by card charge | 317 | 1.01% |
| banking intent / receiving money | 310 | 0.99% |
| banking intent / verify my identity | 307 | 0.98% |
| banking intent / top up limits | 303 | 0.96% |
| banking intent / get disposable virtual card | 292 | 0.93% |
| banking intent / unable to verify identity | 287 | 0.91% |

6 further labels cover the remaining 1,415 (4.51%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Structures

None.


### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| ara | 21,396 | 2,446 | 7,304 | 31,146 | 99.18% |
| und | 149 | 17 | 70 | 236 | 0.75% |
| fas | 6 | 0 | 5 | 11 | 0.04% |
| arz | 7 | 1 | 2 | 10 | 0.03% |
| pus | 1 | 0 | 0 | 1 | 0.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 7,381 |
| test_unique_inputs | 7,381 |
| train_records | 21,559 |
| train_unique_inputs | 21,559 |
| val_records | 2,464 |
| val_unique_inputs | 2,464 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| classifications (true_label) | train / val | 0.0064 | 21,559 / 2,464 | banking intent: virtual card not working 0%→0%, banking intent: reverted card payment? 2%→2%, banking intent: card arrival 2%→2%, banking intent: unable to verify identity 1%→1%, banking intent: balance not updated after bank transfer 2%→2% |
| classifications (true_label) | train / test | 0.1373 | 21,559 / 7,381 | banking intent: contactless not working 0%→2%, banking intent: virtual card not working 0%→1%, banking intent: transaction charged twice 2%→1%, banking intent: card swallowed 1%→2%, banking intent: receiving money 1%→2% |
| classifications (true_label) | val / test | 0.1345 | 2,464 / 7,381 | banking intent: contactless not working 0%→2%, banking intent: card swallowed 1%→2%, banking intent: transaction charged twice 2%→1%, banking intent: receiving money 1%→2%, banking intent: virtual card not working 0%→1% |

Thin support in val, classifications (true_label): 1 label(s) under 10 gold. banking intent: contactless not working ×8.

### Events

No event gold.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

No event arguments.

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

No trigger or argument surfaces.

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

No event instances.

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

No `coref_clusters`.

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

No event lists more than one trigger, and no document has two events of one type, so there is no trigger pair.

**Argument coref.** The string rule is `expand_argument_coreferents`: an argument surface that sits in exactly one cluster gains that cluster's other mentions, and a surface that sits in two clusters is skipped. The span rule matches the argument's offsets to one cluster. It still counts a pronoun whose surface is shared by two clusters.

No event arguments.

### Entities

None.

### Relations

None.

### Classifications

**train, banking intent.** Majority class 2.2% of 21,559 answers. The marginal is `true_label`, not the menu.

#### train banking intent

| label | count | share |
| --- | --- | --- |
| transaction charged twice | 475 | 2.20% |
| transfer not received by recipient | 450 | 2.09% |
| card payment wrong exchange rate | 437 | 2.03% |
| beneficiary not allowed | 426 | 1.98% |
| wrong amount of cash received | 422 | 1.96% |
| reverted card payment? | 413 | 1.92% |
| transfer fee charged | 405 | 1.88% |
| card arrival | 404 | 1.87% |
| balance not updated after bank transfer | 403 | 1.87% |
| order physical card | 386 | 1.79% |
| pending top up | 380 | 1.76% |
| transfer timing | 380 | 1.76% |
| card linking | 370 | 1.72% |
| card payment fee charged | 368 | 1.71% |
| declined cash withdrawal | 359 | 1.67% |
| direct debit payment not recognised | 358 | 1.66% |
| Refund not showing up | 356 | 1.65% |
| extra charge on statement | 347 | 1.61% |
| visa or mastercard | 347 | 1.61% |
| cash withdrawal charge | 346 | 1.60% |
| balance not updated after cheque or cash deposit | 336 | 1.56% |
| wrong exchange rate for cash withdrawal | 336 | 1.56% |
| pending cash withdrawal | 315 | 1.46% |
| declined card payment | 310 | 1.44% |
| request refund | 307 | 1.42% |
| cancel transfer | 306 | 1.42% |
| card payment not recognised | 304 | 1.41% |
| cash withdrawal not recognised | 301 | 1.40% |
| activate my card | 298 | 1.38% |
| pending card payment | 293 | 1.36% |
| lost or stolen phone | 293 | 1.36% |
| automatic top up | 292 | 1.35% |
| pending transfer | 292 | 1.35% |
| top up failed | 292 | 1.35% |
| passcode forgotten | 291 | 1.35% |
| failed transfer | 291 | 1.35% |
| getting spare card | 289 | 1.34% |
| pin blocked | 280 | 1.30% |
| compromised card | 272 | 1.26% |
| transfer into account | 270 | 1.25% |
| top up reverted | 267 | 1.24% |
| disposable card limits | 260 | 1.21% |
| fiat currency support | 257 | 1.19% |
| age limit | 255 | 1.18% |
| card delivery estimate | 250 | 1.16% |
| get physical card | 249 | 1.15% |
| top up by cash or cheque | 246 | 1.14% |
| supported cards and currencies | 245 | 1.14% |
| declined transfer | 243 | 1.13% |
| exchange charge | 242 | 1.12% |
| card about to expire | 242 | 1.12% |
| why verify identity | 237 | 1.10% |
| apple pay or google pay | 236 | 1.09% |
| exchange via app | 235 | 1.09% |
| terminate account | 234 | 1.09% |
| country support | 233 | 1.08% |
| exchange rate | 230 | 1.07% |
| verify top up | 228 | 1.06% |
| edit personal details | 226 | 1.05% |
| change pin | 222 | 1.03% |
| card not working | 217 | 1.01% |
| top up by bank transfer charge | 217 | 1.01% |
| top up by card charge | 210 | 0.97% |
| topping up by card | 204 | 0.95% |
| verify source of funds | 204 | 0.95% |
| verify my identity | 203 | 0.94% |
| top up limits | 189 | 0.88% |
| unable to verify identity | 183 | 0.85% |
| card swallowed | 178 | 0.83% |
| getting virtual card | 177 | 0.82% |

7 further labels cover the remaining 940 (4.36%). The table keeps the most common labels until they cover 95%, and at most 100.

**val, banking intent.** Majority class 2.2% of 2,464 answers. The marginal is `true_label`, not the menu.

#### val banking intent

| label | count | share |
| --- | --- | --- |
| transaction charged twice | 54 | 2.19% |
| transfer not received by recipient | 51 | 2.07% |
| card payment wrong exchange rate | 50 | 2.03% |
| beneficiary not allowed | 49 | 1.99% |
| wrong amount of cash received | 48 | 1.95% |
| reverted card payment? | 46 | 1.87% |
| transfer fee charged | 46 | 1.87% |
| card arrival | 45 | 1.83% |
| balance not updated after bank transfer | 45 | 1.83% |
| order physical card | 44 | 1.79% |
| pending top up | 43 | 1.75% |
| transfer timing | 43 | 1.75% |
| card linking | 42 | 1.70% |
| card payment fee charged | 41 | 1.66% |
| direct debit payment not recognised | 41 | 1.66% |
| declined cash withdrawal | 41 | 1.66% |
| visa or mastercard | 40 | 1.62% |
| Refund not showing up | 40 | 1.62% |
| extra charge on statement | 39 | 1.58% |
| balance not updated after cheque or cash deposit | 39 | 1.58% |
| cash withdrawal charge | 39 | 1.58% |
| wrong exchange rate for cash withdrawal | 38 | 1.54% |
| pending cash withdrawal | 36 | 1.46% |
| declined card payment | 36 | 1.46% |
| cancel transfer | 35 | 1.42% |
| request refund | 35 | 1.42% |
| cash withdrawal not recognised | 35 | 1.42% |
| card payment not recognised | 34 | 1.38% |
| lost or stolen phone | 34 | 1.38% |
| top up failed | 34 | 1.38% |
| activate my card | 34 | 1.38% |
| automatic top up | 33 | 1.34% |
| passcode forgotten | 33 | 1.34% |
| pending card payment | 33 | 1.34% |
| pending transfer | 33 | 1.34% |
| failed transfer | 33 | 1.34% |
| getting spare card | 33 | 1.34% |
| pin blocked | 32 | 1.30% |
| compromised card | 31 | 1.26% |
| transfer into account | 31 | 1.26% |
| top up reverted | 30 | 1.22% |
| fiat currency support | 29 | 1.18% |
| card delivery estimate | 29 | 1.18% |
| age limit | 29 | 1.18% |
| get physical card | 29 | 1.18% |
| disposable card limits | 29 | 1.18% |
| supported cards and currencies | 28 | 1.14% |
| declined transfer | 28 | 1.14% |
| top up by cash or cheque | 28 | 1.14% |
| exchange charge | 28 | 1.14% |
| card about to expire | 28 | 1.14% |
| exchange via app | 27 | 1.10% |
| why verify identity | 27 | 1.10% |
| terminate account | 27 | 1.10% |
| apple pay or google pay | 27 | 1.10% |
| exchange rate | 26 | 1.06% |
| edit personal details | 26 | 1.06% |
| change pin | 26 | 1.06% |
| verify top up | 26 | 1.06% |
| country support | 26 | 1.06% |
| card not working | 25 | 1.01% |
| top up by bank transfer charge | 25 | 1.01% |
| topping up by card | 24 | 0.97% |
| verify source of funds | 24 | 0.97% |
| top up by card charge | 24 | 0.97% |
| verify my identity | 23 | 0.93% |
| top up limits | 22 | 0.89% |
| unable to verify identity | 22 | 0.89% |
| get disposable virtual card | 21 | 0.85% |
| getting virtual card | 20 | 0.81% |

7 further labels cover the remaining 112 (4.55%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, banking intent.** Majority class 1.8% of 7,381 answers. The marginal is `true_label`, not the menu.

#### test banking intent

| label | count | share |
| --- | --- | --- |
| pending cash withdrawal | 136 | 1.84% |
| terminate account | 132 | 1.79% |
| top up by cash or cheque | 132 | 1.79% |
| card linking | 130 | 1.76% |
| disposable card limits | 128 | 1.73% |
| order physical card | 125 | 1.69% |
| pending card payment | 121 | 1.64% |
| contactless not working | 120 | 1.63% |
| declined transfer | 120 | 1.63% |
| card swallowed | 120 | 1.63% |
| transfer timing | 119 | 1.61% |
| get physical card | 118 | 1.60% |
| compromised card | 118 | 1.60% |
| receiving money | 117 | 1.59% |
| passcode forgotten | 115 | 1.56% |
| transfer into account | 114 | 1.54% |
| pending top up | 113 | 1.53% |
| automatic top up | 110 | 1.49% |
| exchange via app | 110 | 1.49% |
| transaction charged twice | 103 | 1.40% |
| change pin | 103 | 1.40% |
| card payment fee charged | 102 | 1.38% |
| reverted card payment? | 100 | 1.35% |
| topping up by card | 99 | 1.34% |
| transfer not received by recipient | 98 | 1.33% |
| verify source of funds | 98 | 1.33% |
| beneficiary not allowed | 98 | 1.33% |
| failed transfer | 97 | 1.31% |
| card payment wrong exchange rate | 96 | 1.30% |
| top up failed | 96 | 1.30% |
| top up by bank transfer charge | 94 | 1.27% |
| wrong amount of cash received | 94 | 1.27% |
| get disposable virtual card | 94 | 1.27% |
| card arrival | 93 | 1.26% |
| lost or stolen card | 93 | 1.26% |
| top up limits | 92 | 1.25% |
| direct debit payment not recognised | 91 | 1.23% |
| virtual card not working | 91 | 1.23% |
| age limit | 90 | 1.22% |
| declined card payment | 90 | 1.22% |
| balance not updated after bank transfer | 90 | 1.22% |
| visa or mastercard | 89 | 1.21% |
| declined cash withdrawal | 89 | 1.21% |
| fiat currency support | 87 | 1.18% |
| edit personal details | 87 | 1.18% |
| getting virtual card | 86 | 1.17% |
| atm support | 86 | 1.17% |
| card delivery estimate | 85 | 1.15% |
| exchange charge | 85 | 1.15% |
| supported cards and currencies | 84 | 1.14% |
| transfer fee charged | 84 | 1.14% |
| verify top up | 84 | 1.14% |
| apple pay or google pay | 84 | 1.14% |
| card not working | 83 | 1.12% |
| top up reverted | 83 | 1.12% |
| top up by card charge | 83 | 1.12% |
| activate my card | 83 | 1.12% |
| cash withdrawal charge | 83 | 1.12% |
| unable to verify identity | 82 | 1.11% |
| lost or stolen phone | 82 | 1.11% |
| wrong exchange rate for cash withdrawal | 82 | 1.11% |
| card about to expire | 82 | 1.11% |
| exchange rate | 81 | 1.10% |
| pin blocked | 81 | 1.10% |
| why verify identity | 81 | 1.10% |
| Refund not showing up | 81 | 1.10% |
| pending transfer | 81 | 1.10% |
| getting spare card | 81 | 1.10% |
| cash withdrawal not recognised | 81 | 1.10% |
| verify my identity | 81 | 1.10% |
| extra charge on statement | 80 | 1.08% |
| cancel transfer | 80 | 1.08% |
| card acceptance | 80 | 1.08% |

4 further labels cover the remaining 320 (4.34%). The table keeps the most common labels until they cover 95%, and at most 100.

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
