# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| wojood_fine | train | 16,031 | 16,031 | 96,528 | 0 | 0 | 0 | 0 | 0 |
| wojood_fine | val | 2,325 | 2,325 | 13,922 | 0 | 0 | 0 | 0 | 0 |
| wojood_fine | test | 4,654 | 4,654 | 28,112 | 0 | 0 | 0 | 0 | 0 |

## wojood_fine

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 16,031 | 16,031 | 16 | 42 | 1238 | 96,528 | 0 | 0 | 0 | 0 | 0 |
| val | 2,325 | 2,325 | 16 | 44 | 449 | 13,922 | 0 | 0 | 0 | 0 | 0 |
| test | 4,654 | 4,654 | 16 | 41 | 631 | 28,112 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| GPE | 22,969 | 16.58% |
| ORG | 18,662 | 13.47% |
| DATE | 16,170 | 11.67% |
| TOWN | 11,960 | 8.63% |
| GOV | 8,311 | 6.00% |
| COUNTRY | 8,174 | 5.90% |
| PERS | 7,281 | 5.25% |
| NONGOV | 5,801 | 4.19% |
| NORP | 5,571 | 4.02% |
| OCC | 5,427 | 3.92% |
| ORDINAL | 5,029 | 3.63% |
| MED | 4,106 | 2.96% |
| EVENT | 2,774 | 2.00% |
| STATE-OR-PROVINCE | 1,889 | 1.36% |
| CARDINAL | 1,839 | 1.33% |
| GPE_ORG | 1,526 | 1.10% |
| LOC | 1,436 | 1.04% |
| EDU | 1,159 | 0.84% |
| FAC | 1,100 | 0.79% |
| BUILDING-OR-GROUNDS | 1,005 | 0.73% |

33 further labels cover the remaining 6,373 (4.60%). The table keeps the most common labels until they cover 95%, and at most 100.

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
| COM | commodity |
| FAC | facility: a building or other permanent structure |
| GPE | geo-political entity: a country, city, or other region defined by a political group |
| LOC | geographical place, such as a river, mountain, or area |
| ORG | organization |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| ara | 15,842 | 2,293 | 4,585 | 22,720 | 98.74% |
| und | 109 | 23 | 40 | 172 | 0.75% |
| eng | 49 | 7 | 20 | 76 | 0.33% |
| pus | 18 | 2 | 5 | 25 | 0.11% |
| arz | 5 | 0 | 0 | 5 | 0.02% |
| ile | 3 | 0 | 1 | 4 | 0.02% |
| fas | 2 | 0 | 0 | 2 | 0.01% |
| ina | 1 | 0 | 0 | 1 | 0.00% |
| nds | 1 | 0 | 0 | 1 | 0.00% |
| dan | 1 | 0 | 0 | 1 | 0.00% |
| fin | 0 | 0 | 1 | 1 | 0.00% |
| ron | 0 | 0 | 1 | 1 | 0.00% |
| hun | 0 | 0 | 1 | 1 | 0.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 4,654 |
| test_unique_inputs | 4,654 |
| train_records | 16,031 |
| train_unique_inputs | 16,031 |
| val_records | 2,325 |
| val_unique_inputs | 2,325 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0185 | 96,528 / 13,922 | DATE 12%→12%, ORDINAL 4%→4%, PERS 5%→5%, GOV 6%→6%, WEBSITE 1%→1% |
| entities (per mention) | train / test | 0.0167 | 96,528 / 28,112 | PERS 5%→6%, DATE 12%→11%, ORDINAL 4%→4%, ORG 14%→13%, NORP 4%→4% |
| entities (per mention) | val / test | 0.0208 | 13,922 / 28,112 | PERS 5%→6%, DATE 12%→11%, STATE-OR-PROVINCE 1%→1%, COUNTRY 6%→6%, OCC 4%→4% |

Thin support in val, entities (per mention): 11 label(s) under 10 gold. ENT ×1, Cluster ×1, SPORT ×2, SPO ×2, QUANTITY ×3, UNIT ×4, BOUNDARY ×4, NEIGHBORHOOD ×5, PATH ×6, ORG_FAC ×7, PRODUCT ×9.
Thin support in test, entities (per mention): 8 label(s) under 10 gold. SPORT ×1, ENT ×1, AIRPORT ×1, CELESTIAL ×2, Cluster ×2, BOUNDARY ×3, SPO ×8, QUANTITY ×9.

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
| GPE | 15,996 | 16.57% |
| ORG | 13,069 | 13.54% |
| DATE | 11,282 | 11.69% |
| TOWN | 8,317 | 8.62% |
| GOV | 5,755 | 5.96% |
| COUNTRY | 5,716 | 5.92% |
| PERS | 5,027 | 5.21% |
| NONGOV | 4,066 | 4.21% |
| NORP | 3,929 | 4.07% |
| OCC | 3,775 | 3.91% |
| ORDINAL | 3,410 | 3.53% |
| MED | 2,882 | 2.99% |
| EVENT | 1,914 | 1.98% |
| CARDINAL | 1,325 | 1.37% |
| STATE-OR-PROVINCE | 1,289 | 1.34% |
| GPE_ORG | 1,034 | 1.07% |
| LOC | 976 | 1.01% |
| EDU | 818 | 0.85% |
| FAC | 757 | 0.78% |
| BUILDING-OR-GROUNDS | 697 | 0.72% |

33 further labels cover the remaining 4,494 (4.66%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| GPE | 2,302 | 16.53% |
| ORG | 1,859 | 13.35% |
| DATE | 1,686 | 12.11% |
| TOWN | 1,214 | 8.72% |
| GOV | 860 | 6.18% |
| COUNTRY | 833 | 5.98% |
| PERS | 678 | 4.87% |
| NONGOV | 573 | 4.12% |
| NORP | 550 | 3.95% |
| ORDINAL | 546 | 3.92% |
| OCC | 530 | 3.81% |
| MED | 418 | 3.00% |
| EVENT | 292 | 2.10% |
| STATE-OR-PROVINCE | 179 | 1.29% |
| CARDINAL | 172 | 1.24% |
| GPE_ORG | 167 | 1.20% |
| LOC | 141 | 1.01% |
| FAC | 116 | 0.83% |
| EDU | 109 | 0.78% |
| BUILDING-OR-GROUNDS | 104 | 0.75% |

29 further labels cover the remaining 593 (4.26%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| GPE | 4,671 | 16.62% |
| ORG | 3,734 | 13.28% |
| DATE | 3,202 | 11.39% |
| TOWN | 2,429 | 8.64% |
| GOV | 1,696 | 6.03% |
| COUNTRY | 1,625 | 5.78% |
| PERS | 1,576 | 5.61% |
| NONGOV | 1,162 | 4.13% |
| OCC | 1,122 | 3.99% |
| NORP | 1,092 | 3.88% |
| ORDINAL | 1,073 | 3.82% |
| MED | 806 | 2.87% |
| EVENT | 568 | 2.02% |
| STATE-OR-PROVINCE | 421 | 1.50% |
| CARDINAL | 342 | 1.22% |
| GPE_ORG | 325 | 1.16% |
| LOC | 319 | 1.13% |
| EDU | 232 | 0.83% |
| FAC | 227 | 0.81% |
| BUILDING-OR-GROUNDS | 204 | 0.73% |

31 further labels cover the remaining 1,286 (4.57%). The table keeps the most common labels until they cover 95%, and at most 100.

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
