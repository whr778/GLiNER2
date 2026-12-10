# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pile_ner_standard_labels | train | 37,991 | 37,991 | 109,175 | 0 | 0 | 0 | 0 | 0 |
| pile_ner_standard_labels | val | 4,739 | 4,739 | 13,651 | 0 | 0 | 0 | 0 | 0 |
| pile_ner_standard_labels | test | 4,715 | 4,715 | 13,498 | 0 | 0 | 0 | 0 | 0 |

## pile_ner_standard_labels

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 37,991 | 37,991 | 234 | 264 | 3378 | 109,175 | 0 | 0 | 0 | 0 | 0 |
| val | 4,739 | 4,739 | 234 | 263 | 636 | 13,651 | 0 | 0 | 0 | 0 | 0 |
| test | 4,715 | 4,715 | 236 | 265 | 1525 | 13,498 | 0 | 0 | 0 | 0 | 0 |
### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| eng | 35,160 | 4,420 | 4,371 | 43,951 | 92.64% |
| und | 2,200 | 249 | 259 | 2,708 | 5.71% |
| spa | 88 | 11 | 11 | 110 | 0.23% |
| por | 85 | 11 | 11 | 107 | 0.23% |
| rus | 63 | 7 | 9 | 79 | 0.17% |
| jpn | 55 | 7 | 10 | 72 | 0.15% |
| deu | 55 | 4 | 9 | 68 | 0.14% |
| fra | 45 | 10 | 6 | 61 | 0.13% |
| ita | 32 | 2 | 4 | 38 | 0.08% |
| nld | 28 | 3 | 2 | 33 | 0.07% |
| fin | 15 | 1 | 5 | 21 | 0.04% |
| zho | 19 | 0 | 1 | 20 | 0.04% |
| ron | 16 | 1 | 2 | 19 | 0.04% |
| swe | 14 | 1 | 2 | 17 | 0.04% |
| dan | 13 | 1 | 3 | 17 | 0.04% |
| nor | 12 | 3 | 1 | 16 | 0.03% |
| pol | 13 | 1 | 2 | 16 | 0.03% |
| hrv | 8 | 0 | 0 | 8 | 0.02% |
| ind | 6 | 1 | 1 | 8 | 0.02% |
| tur | 7 | 1 | 0 | 8 | 0.02% |
| hun | 5 | 1 | 0 | 6 | 0.01% |
| srp | 4 | 0 | 2 | 6 | 0.01% |
| kor | 6 | 0 | 0 | 6 | 0.01% |
| ces | 4 | 1 | 0 | 5 | 0.01% |
| ell | 5 | 0 | 0 | 5 | 0.01% |
| ukr | 4 | 1 | 0 | 5 | 0.01% |
| vie | 3 | 0 | 1 | 4 | 0.01% |
| est | 3 | 0 | 1 | 4 | 0.01% |
| heb | 1 | 1 | 1 | 3 | 0.01% |
| ara | 2 | 1 | 0 | 3 | 0.01% |
| slv | 3 | 0 | 0 | 3 | 0.01% |
| lit | 3 | 0 | 0 | 3 | 0.01% |
| cym | 2 | 0 | 0 | 2 | 0.00% |
| slk | 2 | 0 | 0 | 2 | 0.00% |
| ceb | 2 | 0 | 0 | 2 | 0.00% |
| tha | 2 | 0 | 0 | 2 | 0.00% |
| ben | 1 | 0 | 0 | 1 | 0.00% |
| fas | 1 | 0 | 0 | 1 | 0.00% |
| hye | 1 | 0 | 0 | 1 | 0.00% |
| lmo | 1 | 0 | 0 | 1 | 0.00% |
| eus | 1 | 0 | 0 | 1 | 0.00% |
| pan | 1 | 0 | 0 | 1 | 0.00% |
| cat | 0 | 0 | 1 | 1 | 0.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 4,715 |
| test_unique_inputs | 4,715 |
| train_records | 37,991 |
| train_unique_inputs | 37,991 |
| val_records | 4,739 |
| val_unique_inputs | 4,739 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.0300 | 109,175 / 13,651 | Person 39%→38%, Drug 1%→1%, Product 2%→3%, Chemical_Compound 1%→1%, Sports_Team 1%→1% |
| entities (per mention) | train / test | 0.0263 | 109,175 / 13,498 | Medical_Procedure 2%→2%, Organization 18%→17%, Educational_Institution 1%→1%, Event 1%→1%, Chemical_Compound 1%→1% |
| entities (per mention) | val / test | 0.0382 | 13,651 / 13,498 | Person 38%→39%, Medical_Procedure 2%→2%, Product 3%→2%, Drug 1%→1%, Species 1%→1% |

Unseen in train, present in val, entities (per mention): Percent ×1.
Thin support in val, entities (per mention): 5 label(s) under 10 gold. Url ×1, Percent ×1, Security_Vulnerability ×2, Software_Extension ×3, Software_Code ×4.
Thin support in test, entities (per mention): 4 label(s) under 10 gold. Security_Vulnerability ×2, File_Name ×2, Software_Extension ×4, Body_Part ×7.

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
| Person | 42,395 | 38.83% |
| Organization | 19,297 | 17.68% |
| Country | 4,410 | 4.04% |
| City | 3,578 | 3.28% |
| Software | 3,451 | 3.16% |
| Product | 2,671 | 2.45% |
| Protein | 2,501 | 2.29% |
| Medical_Procedure | 2,016 | 1.85% |
| Organism | 1,849 | 1.69% |
| Programming_Language | 1,709 | 1.57% |
| Software_Library | 1,540 | 1.41% |
| Drug | 1,419 | 1.30% |
| Sports_Team | 1,181 | 1.08% |
| Disease | 1,134 | 1.04% |
| Chemical_Compound | 1,075 | 0.98% |
| Species | 1,065 | 0.98% |
| Government_Agency | 1,002 | 0.92% |
| Facility | 990 | 0.91% |
| Educational_Institution | 981 | 0.90% |
| Vehicle | 899 | 0.82% |
| Film | 896 | 0.82% |
| Event | 855 | 0.78% |
| Political_Party | 837 | 0.77% |
| Geopolitical_Entity | 797 | 0.73% |
| Location | 780 | 0.71% |
| Award | 723 | 0.66% |
| Book | 723 | 0.66% |
| Law | 666 | 0.61% |
| Operating_System | 652 | 0.60% |
| Framework | 622 | 0.57% |
| Language | 570 | 0.52% |
| Software_Version | 553 | 0.51% |
| Song | 508 | 0.47% |
| Publication | 481 | 0.44% |
| Gene | 439 | 0.40% |
| Symptom | 377 | 0.35% |
| Disorder | 364 | 0.33% |
| Protocol | 360 | 0.33% |
| Building | 328 | 0.30% |
| Database | 320 | 0.29% |
| Cell | 308 | 0.28% |
| Tissue | 299 | 0.27% |
| Work_Of_Art | 288 | 0.26% |
| Weapon | 247 | 0.23% |
| Chemical | 214 | 0.20% |
| Cell_Type | 201 | 0.18% |
| Algorithm | 185 | 0.17% |
| Chemical_Element | 167 | 0.15% |
| Body_Part | 127 | 0.12% |
| Software_Code | 83 | 0.08% |
| Software_Extension | 23 | 0.02% |
| Security_Vulnerability | 11 | 0.01% |
| File_Name | 3 | 0.00% |
| Date | 2 | 0.00% |
| Url | 2 | 0.00% |
| Money | 1 | 0.00% |

#### val

| label | count | share |
| --- | --- | --- |
| Person | 5,186 | 37.99% |
| Organization | 2,382 | 17.45% |
| Country | 536 | 3.93% |
| City | 474 | 3.47% |
| Software | 434 | 3.18% |
| Product | 380 | 2.78% |
| Protein | 297 | 2.18% |
| Organism | 242 | 1.77% |
| Medical_Procedure | 239 | 1.75% |
| Programming_Language | 197 | 1.44% |
| Sports_Team | 189 | 1.38% |
| Chemical_Compound | 178 | 1.30% |
| Software_Library | 169 | 1.24% |
| Species | 167 | 1.22% |
| Disease | 160 | 1.17% |
| Political_Party | 140 | 1.03% |
| Educational_Institution | 136 | 1.00% |
| Drug | 130 | 0.95% |
| Event | 126 | 0.92% |
| Facility | 122 | 0.89% |
| Film | 118 | 0.86% |
| Government_Agency | 114 | 0.84% |
| Vehicle | 105 | 0.77% |
| Operating_System | 105 | 0.77% |
| Award | 95 | 0.70% |
| Geopolitical_Entity | 87 | 0.64% |
| Location | 86 | 0.63% |
| Book | 83 | 0.61% |
| Framework | 80 | 0.59% |
| Software_Version | 75 | 0.55% |
| Publication | 72 | 0.53% |
| Gene | 61 | 0.45% |
| Song | 60 | 0.44% |
| Language | 59 | 0.43% |
| Law | 59 | 0.43% |
| Symptom | 51 | 0.37% |
| Cell_Type | 51 | 0.37% |
| Database | 48 | 0.35% |
| Building | 46 | 0.34% |
| Disorder | 45 | 0.33% |
| Cell | 43 | 0.31% |
| Protocol | 39 | 0.29% |
| Tissue | 36 | 0.26% |
| Weapon | 35 | 0.26% |
| Chemical_Element | 26 | 0.19% |
| Chemical | 22 | 0.16% |
| Work_Of_Art | 22 | 0.16% |
| Algorithm | 17 | 0.12% |
| Body_Part | 16 | 0.12% |
| Software_Code | 4 | 0.03% |
| Software_Extension | 3 | 0.02% |
| Security_Vulnerability | 2 | 0.01% |
| Url | 1 | 0.01% |
| Percent | 1 | 0.01% |

#### test

| label | count | share |
| --- | --- | --- |
| Person | 5,228 | 38.73% |
| Organization | 2,343 | 17.36% |
| Country | 545 | 4.04% |
| City | 430 | 3.19% |
| Software | 416 | 3.08% |
| Medical_Procedure | 333 | 2.47% |
| Protein | 319 | 2.36% |
| Product | 307 | 2.27% |
| Organism | 222 | 1.64% |
| Programming_Language | 205 | 1.52% |
| Drug | 194 | 1.44% |
| Software_Library | 185 | 1.37% |
| Disease | 165 | 1.22% |
| Chemical_Compound | 160 | 1.19% |
| Sports_Team | 142 | 1.05% |
| Film | 137 | 1.01% |
| Government_Agency | 134 | 0.99% |
| Vehicle | 128 | 0.95% |
| Geopolitical_Entity | 109 | 0.81% |
| Political_Party | 109 | 0.81% |
| Species | 105 | 0.78% |
| Location | 102 | 0.76% |
| Book | 102 | 0.76% |
| Facility | 100 | 0.74% |
| Operating_System | 97 | 0.72% |
| Award | 96 | 0.71% |
| Educational_Institution | 83 | 0.61% |
| Software_Version | 76 | 0.56% |
| Publication | 74 | 0.55% |
| Event | 74 | 0.55% |
| Law | 70 | 0.52% |
| Framework | 62 | 0.46% |
| Gene | 57 | 0.42% |
| Song | 56 | 0.41% |
| Symptom | 50 | 0.37% |
| Protocol | 48 | 0.36% |
| Cell | 47 | 0.35% |
| Building | 46 | 0.34% |
| Language | 45 | 0.33% |
| Cell_Type | 45 | 0.33% |
| Disorder | 38 | 0.28% |
| Tissue | 38 | 0.28% |
| Database | 37 | 0.27% |
| Weapon | 35 | 0.26% |
| Work_Of_Art | 24 | 0.18% |
| Chemical_Element | 17 | 0.13% |
| Algorithm | 17 | 0.13% |
| Software_Code | 16 | 0.12% |
| Chemical | 15 | 0.11% |
| Body_Part | 7 | 0.05% |
| Software_Extension | 4 | 0.03% |
| Security_Vulnerability | 2 | 0.01% |
| File_Name | 2 | 0.01% |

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
