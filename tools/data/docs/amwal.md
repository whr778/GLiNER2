# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| amwal | train | 19,896 | 19,896 | 611,198 | 0 | 0 | 0 | 0 | 0 |
| amwal | test | 6,202 | 6,202 | 395,792 | 0 | 0 | 0 | 0 | 0 |

## amwal

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 19,896 | 19,896 | 244 | 595 | 5691 | 611,198 | 0 | 0 | 0 | 0 | 0 |
| test | 6,202 | 6,202 | 636 | 1206 | 2855 | 395,792 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| TIME | 222,090 | 22.05% |
| AMWAL_Events | 176,796 | 17.56% |
| PRODUCT_OR_SERVICE | 105,817 | 10.51% |
| COUNTRY | 89,473 | 8.89% |
| CURRENCY | 71,130 | 7.06% |
| NATIONALITY | 69,464 | 6.90% |
| QUNATITY_OR_UNIT | 55,571 | 5.52% |
| CORP | 49,880 | 4.95% |
| GOVERNMENT_ENTITY | 22,507 | 2.24% |
| FINANCIAL_INSTRUMENT | 21,102 | 2.10% |
| AMWAL_GPE | 19,799 | 1.97% |
| BANK | 17,865 | 1.77% |
| ROLE | 17,291 | 1.72% |
| Metrics | 14,651 | 1.45% |
| OFFICIAL | 12,991 | 1.29% |

6 further labels cover the remaining 40,563 (4.03%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

None.


#### Events

None.


#### Event roles

None.


#### Classifications

None.


#### Structures

None.


### Label descriptions

What the abbreviations in this dataset stand for.
CoNLL-style names for these tags.

| label | description |
| --- | --- |
| ORG | organization |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | test | records | share |
| --- | --- | --- | --- | --- |
| ara | 19,894 | 6,200 | 26,094 | 99.98% |
| und | 2 | 2 | 4 | 0.02% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 6,202 |
| test_unique_inputs | 6,202 |
| train_records | 19,896 |
| train_unique_inputs | 19,896 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / test | 0.0705 | 611,198 / 395,792 | AMWAL_Events 16%→19%, TIME 23%→21%, FINANCIAL_INSTRUMENT 2%→3%, AMWAL_GPE 2%→1%, NATIONALITY 7%→6% |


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

#### train

| label | count | share |
| --- | --- | --- |
| TIME | 140,896 | 23.05% |
| AMWAL_Events | 100,388 | 16.42% |
| PRODUCT_OR_SERVICE | 62,727 | 10.26% |
| COUNTRY | 53,669 | 8.78% |
| NATIONALITY | 44,240 | 7.24% |
| CURRENCY | 41,822 | 6.84% |
| QUNATITY_OR_UNIT | 31,675 | 5.18% |
| CORP | 31,330 | 5.13% |
| GOVERNMENT_ENTITY | 15,217 | 2.49% |
| AMWAL_GPE | 14,337 | 2.35% |
| ROLE | 10,958 | 1.79% |
| FINANCIAL_INSTRUMENT | 10,459 | 1.71% |
| BANK | 10,414 | 1.70% |
| OFFICIAL | 9,812 | 1.61% |
| PERSON | 8,066 | 1.32% |

6 further labels cover the remaining 25,188 (4.12%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| TIME | 81,194 | 20.51% |
| AMWAL_Events | 76,408 | 19.31% |
| PRODUCT_OR_SERVICE | 43,090 | 10.89% |
| COUNTRY | 35,804 | 9.05% |
| CURRENCY | 29,308 | 7.40% |
| NATIONALITY | 25,224 | 6.37% |
| QUNATITY_OR_UNIT | 23,896 | 6.04% |
| CORP | 18,550 | 4.69% |
| FINANCIAL_INSTRUMENT | 10,643 | 2.69% |
| BANK | 7,451 | 1.88% |
| GOVERNMENT_ENTITY | 7,290 | 1.84% |
| Metrics | 6,624 | 1.67% |
| ROLE | 6,333 | 1.60% |
| AMWAL_GPE | 5,462 | 1.38% |

7 further labels cover the remaining 18,515 (4.68%). The table keeps the most common labels until they cover 95%, and at most 100.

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
