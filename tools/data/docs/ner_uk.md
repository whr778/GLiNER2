# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ner_uk | train | 389 | 389 | 15,054 | 0 | 0 | 0 | 0 | 0 |
| ner_uk | test | 169 | 169 | 6,929 | 0 | 0 | 0 | 0 | 0 |

## ner_uk

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 389 | 389 | 345 | 1212 | 2665 | 15,054 | 0 | 0 | 0 | 0 | 0 |
| test | 169 | 169 | 341 | 1358 | 2851 | 6,929 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PERS | 6,230 | 28.34% |
| ORG | 5,213 | 23.71% |
| LOC | 2,997 | 13.63% |
| DATE | 2,046 | 9.31% |
| JOB | 1,982 | 9.02% |
| MON | 943 | 4.29% |
| ART | 635 | 2.89% |
| PERIOD | 596 | 2.71% |
| MISC | 514 | 2.34% |

4 further labels cover the remaining 827 (3.76%). The table keeps the most common labels until they cover 95%, and at most 100.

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
NER-UK annotation rules.

| label | description |
| --- | --- |
| ART | artifact: a book, song, device, vehicle, or other made thing |
| DOC | unique document, such as a contract, order, or bill |
| LOC | location: a country, settlement, region, water, or named building |
| MISC | named entity of none of the other types |
| MON | sum of money, including the currency |
| ORG | organization: a company, agency, institution, party, band, or named project |
| PCT | percentage |
| PERS | person: a human, a character, or a named animal |
| QUANT | number with a unit of measure |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | test | records | share |
| --- | --- | --- | --- | --- |
| ukr | 389 | 169 | 558 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 169 |
| test_unique_inputs | 169 |
| train_records | 389 |
| train_unique_inputs | 389 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / test | 0.0688 | 15,054 / 6,929 | PERS 27%→32%, LOC 14%→12%, ORG 24%→22%, DATE 10%→9%, ART 3%→3% |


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
| PERS | 4,046 | 26.88% |
| ORG | 3,665 | 24.35% |
| LOC | 2,176 | 14.45% |
| DATE | 1,447 | 9.61% |
| JOB | 1,323 | 8.79% |
| MON | 618 | 4.11% |
| PERIOD | 411 | 2.73% |
| ART | 398 | 2.64% |
| MISC | 372 | 2.47% |

4 further labels cover the remaining 598 (3.97%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| PERS | 2,184 | 31.52% |
| ORG | 1,548 | 22.34% |
| LOC | 821 | 11.85% |
| JOB | 659 | 9.51% |
| DATE | 599 | 8.64% |
| MON | 325 | 4.69% |
| ART | 237 | 3.42% |
| PERIOD | 185 | 2.67% |
| MISC | 142 | 2.05% |

4 further labels cover the remaining 229 (3.30%). The table keeps the most common labels until they cover 95%, and at most 100.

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
