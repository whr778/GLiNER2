# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wojood_gaza | val | 241 | 241 | 1,265 | 0 | 0 | 0 | 0 | 0 |
| wojood_gaza | test | 552 | 552 | 6,125 | 0 | 0 | 0 | 0 | 0 |

## wojood_gaza

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| val | 241 | 241 | 34 | 79 | 215 | 1,265 | 0 | 0 | 0 | 0 | 0 |
| test | 552 | 552 | 82 | 162 | 318 | 6,125 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| ORG | 1,474 | 19.95% |
| GPE | 1,295 | 17.52% |
| DATE | 788 | 10.66% |
| NORP | 650 | 8.80% |
| CARDINAL | 593 | 8.02% |
| PERCENT | 446 | 6.04% |
| ORDINAL | 367 | 4.97% |
| PERS | 361 | 4.88% |
| EVENT | 283 | 3.83% |
| OCC | 282 | 3.82% |
| MONEY | 198 | 2.68% |
| CURR | 166 | 2.25% |
| LOC | 162 | 2.19% |

8 further labels cover the remaining 325 (4.40%). The table keeps the most common labels until they cover 95%, and at most 100.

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
ACE 2005 names the entity types. AIDA names MHI, SID, COM, and CRM when this dataset uses them.

| label | description |
| --- | --- |
| FAC | facility: a building or other permanent structure |
| GPE | geo-political entity: a country, city, or other region defined by a political group |
| LOC | geographical place, such as a river, mountain, or area |
| ORG | organization |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | val | test | records | share |
| --- | --- | --- | --- | --- |
| ara | 240 | 549 | 789 | 99.50% |
| pus | 0 | 2 | 2 | 0.25% |
| und | 1 | 0 | 1 | 0.13% |
| ile | 0 | 1 | 1 | 0.13% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 552 |
| test_unique_inputs | 552 |
| val_records | 241 |
| val_unique_inputs | 241 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | val / test | 0.0724 | 1,265 / 6,125 | GPE 15%→18%, ORG 22%→19%, OCC 5%→4%, NORP 7%→9%, PERS 5%→5% |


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

#### val

| label | count | share |
| --- | --- | --- |
| ORG | 281 | 22.21% |
| GPE | 188 | 14.86% |
| DATE | 138 | 10.91% |
| CARDINAL | 95 | 7.51% |
| NORP | 94 | 7.43% |
| PERCENT | 73 | 5.77% |
| ORDINAL | 70 | 5.53% |
| PERS | 69 | 5.45% |
| OCC | 66 | 5.22% |
| EVENT | 45 | 3.56% |
| MONEY | 34 | 2.69% |
| LOC | 30 | 2.37% |
| CURR | 24 | 1.90% |

8 further labels cover the remaining 58 (4.58%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| ORG | 1,193 | 19.48% |
| GPE | 1,107 | 18.07% |
| DATE | 650 | 10.61% |
| NORP | 556 | 9.08% |
| CARDINAL | 498 | 8.13% |
| PERCENT | 373 | 6.09% |
| ORDINAL | 297 | 4.85% |
| PERS | 292 | 4.77% |
| EVENT | 238 | 3.89% |
| OCC | 216 | 3.53% |
| MONEY | 164 | 2.68% |
| CURR | 142 | 2.32% |
| LOC | 132 | 2.16% |

7 further labels cover the remaining 267 (4.36%). The table keeps the most common labels until they cover 95%, and at most 100.

### Relations

None.

### Classifications

None.

### Structures

None.

### Provenance

| head | who wrote the gold |
| --- | --- |
| entities | unknown |
| relations | unknown |
| events | unknown |
| classifications | unknown |
| structures | unknown |
