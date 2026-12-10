# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| collection3 | train | 7,308 | 7,308 | 17,882 | 0 | 0 | 0 | 0 | 0 |
| collection3 | val | 1,637 | 1,637 | 4,091 | 0 | 0 | 0 | 0 | 0 |
| collection3 | test | 1,562 | 1,562 | 3,981 | 0 | 0 | 0 | 0 | 0 |

## collection3

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 7,308 | 7,308 | 20 | 36 | 256 | 17,882 | 0 | 0 | 0 | 0 | 0 |
| val | 1,637 | 1,637 | 20 | 38 | 118 | 4,091 | 0 | 0 | 0 | 0 | 0 |
| test | 1,562 | 1,562 | 21 | 37 | 122 | 3,981 | 0 | 0 | 0 | 0 | 0 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| PER | 10,450 | 40.26% |
| ORG | 8,371 | 32.25% |
| LOC | 7,133 | 27.48% |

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
CoNLL-style entity types.

| label | description |
| --- | --- |
| LOC | location |
| ORG | organization |
| PER | person |

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| rus | 7,294 | 1,629 | 1,558 | 10,481 | 99.75% |
| und | 14 | 7 | 4 | 25 | 0.24% |
| ukr | 0 | 1 | 0 | 1 | 0.01% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 1,562 |
| test_unique_inputs | 1,562 |
| train_records | 7,308 |
| train_unique_inputs | 7,308 |
| val_records | 1,637 |
| val_unique_inputs | 1,637 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0160 | 17,882 / 4,091 | LOC 27%→28%, ORG 33%→32%, PER 41%→40% |
| entities (per mention) | train / test | 0.0264 | 17,882 / 3,981 | LOC 27%→29%, PER 41%→39%, ORG 33%→31% |
| entities (per mention) | val / test | 0.0104 | 4,091 / 3,981 | LOC 28%→29%, PER 40%→39%, ORG 32%→31% |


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
| PER | 7,258 | 40.59% |
| ORG | 5,827 | 32.59% |
| LOC | 4,797 | 26.83% |

#### val

| label | count | share |
| --- | --- | --- |
| PER | 1,631 | 39.87% |
| ORG | 1,297 | 31.70% |
| LOC | 1,163 | 28.43% |

#### test

| label | count | share |
| --- | --- | --- |
| PER | 1,561 | 39.21% |
| ORG | 1,247 | 31.32% |
| LOC | 1,173 | 29.46% |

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
