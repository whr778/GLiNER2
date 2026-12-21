# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wojood | train | 17,868 | 17,868 | 62,223 | 0 | 0 | 0 | 0 | 0 |
| wojood | val | 2,595 | 2,595 | 8,986 | 0 | 0 | 0 | 0 | 0 |
| wojood | test | 5,219 | 5,219 | 18,155 | 0 | 0 | 0 | 0 | 0 |

## wojood

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 17,868 | 17,868 | 15 | 36 | 270 | 62,223 | 0 | 0 | 0 | 0 | 0 |
| val | 2,595 | 2,595 | 15 | 37 | 242 | 8,986 | 0 | 0 | 0 | 0 | 0 |
| test | 5,219 | 5,219 | 15 | 36 | 412 | 18,155 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| GPE | 21,421 | 23.97% |
| ORG | 19,534 | 21.86% |
| DATE | 16,170 | 18.09% |
| PERS | 7,211 | 8.07% |
| NORP | 5,564 | 6.23% |
| OCC | 5,428 | 6.07% |
| ORDINAL | 4,868 | 5.45% |
| EVENT | 2,769 | 3.10% |
| CARDINAL | 1,818 | 2.03% |
| FAC | 1,213 | 1.36% |

11 further labels cover the remaining 3,368 (3.77%). The table keeps the most common labels until they cover 95%, and at most 100.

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

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| ara | 17,662 | 2,571 | 5,159 | 25,392 | 98.87% |
| und | 140 | 20 | 37 | 197 | 0.77% |
| eng | 47 | 3 | 18 | 68 | 0.26% |
| arz | 10 | 0 | 3 | 13 | 0.05% |
| dan | 4 | 0 | 0 | 4 | 0.02% |
| fas | 1 | 1 | 1 | 3 | 0.01% |
| pus | 1 | 0 | 1 | 2 | 0.01% |
| sco | 1 | 0 | 0 | 1 | 0.00% |
| rus | 1 | 0 | 0 | 1 | 0.00% |
| deu | 1 | 0 | 0 | 1 | 0.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 5,219 |
| test_unique_inputs | 5,219 |
| train_records | 17,868 |
| train_unique_inputs | 17,868 |
| val_records | 2,595 |
| val_unique_inputs | 2,595 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0177 | 62,223 / 8,986 | ORDINAL 5%→6%, DATE 18%→19%, PERS 8%→7%, NORP 6%→6%, WEBSITE 1%→1% |
| entities (per mention) | train / test | 0.0170 | 62,223 / 18,155 | ORDINAL 5%→6%, PERS 8%→9%, DATE 18%→18%, ORG 22%→22%, NORP 6%→6% |
| entities (per mention) | val / test | 0.0185 | 8,986 / 18,155 | DATE 19%→18%, PERS 7%→9%, OCC 6%→6%, WEBSITE 1%→1%, LOC 1%→1% |

Thin support in val, entities (per mention): 3 label(s) under 10 gold. QUANTITY ×3, UNIT ×4, PRODUCT ×8.
Thin support in test, entities (per mention): 1 label(s) under 10 gold. QUANTITY ×9.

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
| GPE | 14,933 | 24.00% |
| ORG | 13,658 | 21.95% |
| DATE | 11,285 | 18.14% |
| PERS | 4,979 | 8.00% |
| NORP | 3,924 | 6.31% |
| OCC | 3,777 | 6.07% |
| ORDINAL | 3,263 | 5.24% |
| EVENT | 1,910 | 3.07% |
| CARDINAL | 1,308 | 2.10% |
| FAC | 843 | 1.35% |

11 further labels cover the remaining 2,343 (3.77%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| GPE | 2,150 | 23.93% |
| ORG | 1,953 | 21.73% |
| DATE | 1,685 | 18.75% |
| PERS | 673 | 7.49% |
| NORP | 545 | 6.06% |
| ORDINAL | 533 | 5.93% |
| OCC | 529 | 5.89% |
| EVENT | 292 | 3.25% |
| CARDINAL | 169 | 1.88% |
| FAC | 124 | 1.38% |

11 further labels cover the remaining 333 (3.71%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| GPE | 4,338 | 23.89% |
| ORG | 3,923 | 21.61% |
| DATE | 3,200 | 17.63% |
| PERS | 1,559 | 8.59% |
| OCC | 1,122 | 6.18% |
| NORP | 1,095 | 6.03% |
| ORDINAL | 1,072 | 5.90% |
| EVENT | 567 | 3.12% |
| CARDINAL | 341 | 1.88% |
| FAC | 246 | 1.35% |

11 further labels cover the remaining 692 (3.81%). The table keeps the most common labels until they cover 95%, and at most 100.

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
