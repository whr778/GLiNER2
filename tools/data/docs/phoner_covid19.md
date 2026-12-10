# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phoner_covid19 | train | 4,582 | 4,582 | 15,719 | 0 | 0 | 0 | 0 | 0 |
| phoner_covid19 | val | 1,900 | 1,900 | 7,464 | 0 | 0 | 0 | 0 | 0 |
| phoner_covid19 | test | 2,885 | 2,885 | 11,733 | 0 | 0 | 0 | 0 | 0 |

## phoner_covid19

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 4,582 | 4,582 | 32 | 56 | 186 | 15,719 | 0 | 0 | 0 | 0 | 0 |
| val | 1,900 | 1,900 | 33 | 60 | 200 | 7,464 | 0 | 0 | 0 | 0 | 0 |
| test | 2,885 | 2,885 | 33 | 60 | 186 | 11,733 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| LOCATION | 12,544 | 35.93% |
| PATIENT_ID | 6,511 | 18.65% |
| DATE | 5,296 | 15.17% |
| SYMPTOM_AND_DISEASE | 3,335 | 9.55% |
| ORGANIZATION | 2,455 | 7.03% |
| AGE | 1,624 | 4.65% |
| GENDER | 1,280 | 3.67% |
| NAME | 855 | 2.45% |

2 further labels cover the remaining 1,016 (2.91%). The table keeps the most common labels until they cover 95%, and at most 100.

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
PhoNER_COVID19 annotation guidelines.

| label | description |
| --- | --- |
| PATIENT_ID | identifier of a COVID-19 patient in Vietnam |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| vie | 4,582 | 1,900 | 2,885 | 9,367 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 2,885 |
| test_unique_inputs | 2,885 |
| train_records | 4,582 |
| train_unique_inputs | 4,582 |
| val_records | 1,900 |
| val_unique_inputs | 1,900 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0522 | 15,719 / 7,464 | PATIENT_ID 21%→17%, LOCATION 34%→37%, DATE 16%→15%, SYMPTOM_AND_DISEASE 9%→10%, AGE 4%→5% |
| entities (per mention) | train / test | 0.0622 | 15,719 / 11,733 | LOCATION 34%→38%, PATIENT_ID 21%→17%, DATE 16%→14%, ORGANIZATION 7%→7%, AGE 4%→5% |
| entities (per mention) | val / test | 0.0228 | 7,464 / 11,733 | LOCATION 37%→38%, ORGANIZATION 7%→7%, DATE 15%→14%, SYMPTOM_AND_DISEASE 10%→10%, TRANSPORTATION 1%→2% |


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
| LOCATION | 5,372 | 34.18% |
| PATIENT_ID | 3,232 | 20.56% |
| DATE | 2,544 | 16.18% |
| SYMPTOM_AND_DISEASE | 1,434 | 9.12% |
| ORGANIZATION | 1,135 | 7.22% |
| AGE | 681 | 4.33% |
| GENDER | 541 | 3.44% |

3 further labels cover the remaining 780 (4.96%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| LOCATION | 2,732 | 36.60% |
| PATIENT_ID | 1,274 | 17.07% |
| DATE | 1,099 | 14.72% |
| SYMPTOM_AND_DISEASE | 765 | 10.25% |
| ORGANIZATION | 549 | 7.36% |
| AGE | 361 | 4.84% |
| GENDER | 277 | 3.71% |
| NAME | 188 | 2.52% |

2 further labels cover the remaining 219 (2.93%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| LOCATION | 4,440 | 37.84% |
| PATIENT_ID | 2,005 | 17.09% |
| DATE | 1,653 | 14.09% |
| SYMPTOM_AND_DISEASE | 1,136 | 9.68% |
| ORGANIZATION | 771 | 6.57% |
| AGE | 582 | 4.96% |
| GENDER | 462 | 3.94% |
| NAME | 318 | 2.71% |

2 further labels cover the remaining 366 (3.12%). The table keeps the most common labels until they cover 95%, and at most 100.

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
