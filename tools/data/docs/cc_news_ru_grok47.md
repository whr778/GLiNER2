# Dataset census

Gold the training and scoring path sees. Label counts are after the label map when one was applied.

Checkpoint measures stay in their own commands. Surface alignment needs the model tokenizer. Gradient share, the junction, and familiarity need a checkpoint. They describe a model, not this gold.

| dataset | split | records | unique inputs | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cc_news_ru_grok47 | train | 799 | 799 | 24,064 | 5,016 | 9,563 | 2,675 | 4,561 | 10,235 |
| cc_news_ru_grok47 | val | 100 | 100 | 3,014 | 632 | 1,200 | 337 | 582 | 1,280 |
| cc_news_ru_grok47 | test | 101 | 101 | 3,110 | 610 | 1,212 | 340 | 605 | 1,313 |

## cc_news_ru_grok47

### Splits

Lengths are whitespace tokens (`WhitespaceTokenSplitter`), the same count as the text report. They are not encoder subwords.

| split | records | unique inputs | tokens median | tokens p90 | tokens max | entities | relations | classifications | structures | event triggers | event arguments |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 799 | 799 | 200 | 560 | 1450 | 24,064 | 5,016 | 9,563 | 2,675 | 4,561 | 10,235 |
| val | 100 | 100 | 194 | 454 | 1159 | 3,014 | 632 | 1,200 | 337 | 582 | 1,280 |
| test | 101 | 101 | 195 | 522 | 882 | 3,110 | 610 | 1,212 | 340 | 605 | 1,313 |
### Labels

Every split summed. The per-split tables below keep the same counts split by split.

#### NER

| label | count | share |
| --- | --- | --- |
| organization | 4,237 | 14.04% |
| person | 4,157 | 13.77% |
| location | 3,332 | 11.04% |
| geopolitical entity | 2,690 | 8.91% |
| date | 2,577 | 8.54% |
| cardinal | 2,501 | 8.28% |
| job title | 2,195 | 7.27% |
| facility | 1,204 | 3.99% |
| occupation | 1,186 | 3.93% |
| media outlet | 1,050 | 3.48% |
| time | 747 | 2.47% |
| money | 554 | 1.84% |
| company | 541 | 1.79% |
| product | 197 | 0.65% |
| age | 179 | 0.59% |
| geopolitical_entity | 176 | 0.58% |
| job_title | 166 | 0.55% |
| competition | 151 | 0.50% |
| event | 141 | 0.47% |
| group | 127 | 0.42% |
| media_outlet | 85 | 0.28% |
| vehicle | 84 | 0.28% |
| measurement | 82 | 0.27% |
| weapon | 78 | 0.26% |
| law | 77 | 0.26% |
| film | 64 | 0.21% |
| nationality | 63 | 0.21% |
| ordinal | 57 | 0.19% |

218 further labels cover the remaining 1,490 (4.94%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Relations

| label | count | share |
| --- | --- | --- |
| located_in | 1,209 | 19.32% |
| affiliated_with | 714 | 11.41% |
| leader_of | 638 | 10.19% |
| works_for | 625 | 9.99% |
| member_of | 491 | 7.85% |
| part_of | 490 | 7.83% |
| operates_in | 247 | 3.95% |
| participated_in | 210 | 3.36% |
| has_title | 182 | 2.91% |
| holds_position | 140 | 2.24% |
| holds_title | 76 | 1.21% |
| based_in | 71 | 1.13% |
| colleague_of | 60 | 0.96% |
| has_occupation | 54 | 0.86% |
| nominated_for | 37 | 0.59% |
| reported_by | 35 | 0.56% |
| represents | 23 | 0.37% |
| directed_by | 18 | 0.29% |
| born_in | 18 | 0.29% |
| spouse_of | 18 | 0.29% |
| employer_of | 18 | 0.29% |
| winner_of | 18 | 0.29% |
| qualified_for | 16 | 0.26% |
| parent_of | 15 | 0.24% |
| same_as | 15 | 0.24% |
| has_nationality | 15 | 0.24% |
| owned_by | 15 | 0.24% |
| named_after | 13 | 0.21% |
| alias_of | 11 | 0.18% |
| quoted_by | 11 | 0.18% |
| created_by | 11 | 0.18% |
| abbreviation_of | 11 | 0.18% |
| author_of | 10 | 0.16% |
| featured_in | 10 | 0.16% |
| citizen_of | 9 | 0.14% |
| ranked_at | 9 | 0.14% |
| child_of | 8 | 0.13% |
| organized_by | 8 | 0.13% |
| developed_by | 8 | 0.13% |
| plays_against | 8 | 0.13% |
| cites | 7 | 0.11% |
| communicated_with | 7 | 0.11% |
| published_by | 7 | 0.11% |
| published_on | 7 | 0.11% |
| family_of | 7 | 0.11% |
| nationality_of | 7 | 0.11% |
| holds_office | 6 | 0.10% |
| resident_of | 6 | 0.10% |
| reports_on | 6 | 0.10% |
| works_as | 6 | 0.10% |
| held_position | 6 | 0.10% |
| uses_data_from | 6 | 0.10% |
| portrayed_by | 6 | 0.10% |
| co_owner_of | 6 | 0.10% |
| received_offer_from | 6 | 0.10% |
| from_country | 5 | 0.08% |
| also_known_as | 5 | 0.08% |
| partner_of | 5 | 0.08% |
| owns | 5 | 0.08% |
| organizer_of | 5 | 0.08% |
| coached_by | 5 | 0.08% |
| has_job_title | 5 | 0.08% |
| associated_with | 5 | 0.08% |
| has_age | 5 | 0.08% |
| competitor_of | 5 | 0.08% |
| departed_from | 5 | 0.08% |
| known_as | 5 | 0.08% |
| leases_from | 5 | 0.08% |
| origin_country | 5 | 0.08% |
| operates | 4 | 0.06% |
| interviewed_by | 4 | 0.06% |
| spoke_to | 4 | 0.06% |
| banned_in | 4 | 0.06% |
| portrays | 4 | 0.06% |
| awarded | 4 | 0.06% |
| appeared_on | 4 | 0.06% |
| visited | 4 | 0.06% |
| owner_of | 4 | 0.06% |
| lives_in | 4 | 0.06% |
| appointed_by | 4 | 0.06% |
| interested_in | 4 | 0.06% |
| created_costumes_for | 4 | 0.06% |
| has_minimum_wage | 4 | 0.06% |
| manufactured_by | 4 | 0.06% |
| addressed_to | 4 | 0.06% |
| director_of | 4 | 0.06% |
| contains | 4 | 0.06% |
| founded_by | 4 | 0.06% |
| supported_by | 3 | 0.05% |
| founder_of | 3 | 0.05% |
| compiled_by | 3 | 0.05% |
| produced_by | 3 | 0.05% |
| authored_by | 3 | 0.05% |
| friend_of | 3 | 0.05% |
| born_on | 3 | 0.05% |
| transferred_to | 3 | 0.05% |
| composed_of | 3 | 0.05% |
| headquartered_in | 3 | 0.05% |
| published_in | 3 | 0.05% |
| broadcast_by | 3 | 0.05% |

280 further labels cover the remaining 385 (6.15%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Events

| label | count | share |
| --- | --- | --- |
| Contact.Communicate | 1,495 | 25.44% |
| Conflict.Attack | 310 | 5.28% |
| Sport.Compete | 260 | 4.42% |
| Contact.Meet | 259 | 4.41% |
| Life.Die | 184 | 3.13% |
| Disaster.Accident | 159 | 2.71% |
| Justice.Arrest | 131 | 2.23% |
| Personnel.EndPosition | 117 | 1.99% |
| Personnel.StartPosition | 115 | 1.96% |
| Life.Injure | 107 | 1.82% |
| Justice.Investigate | 97 | 1.65% |
| Justice.Charge | 80 | 1.36% |
| Justice.TrialHearing | 64 | 1.09% |
| Business.LaunchProduct | 63 | 1.07% |
| Movement.Transport | 63 | 1.07% |
| Disaster.NaturalDisaster | 57 | 0.97% |
| Justice.Sentence | 41 | 0.70% |
| Justice.Sue | 29 | 0.49% |
| Sport.Score | 27 | 0.46% |
| Movement.Travel | 26 | 0.44% |
| Conflict.Demonstrate | 26 | 0.44% |
| Business.PriceIncrease | 19 | 0.32% |
| Justice.Fine | 18 | 0.31% |
| Weather.Forecast | 18 | 0.31% |
| Movement.Arrive | 18 | 0.31% |
| Crime.Theft | 18 | 0.31% |
| Contact.Negotiate | 17 | 0.29% |
| Life.BeBorn | 16 | 0.27% |
| Business.Agreement | 15 | 0.26% |
| Justice.Convict | 15 | 0.26% |
| Justice.Seize | 15 | 0.26% |
| Military.Training | 14 | 0.24% |
| Military.Exercise | 13 | 0.22% |
| Justice.Appeal | 13 | 0.22% |
| Personnel.Award | 12 | 0.20% |
| Movement.Depart | 11 | 0.19% |
| Business.PriceChange | 11 | 0.19% |
| Sport.Win | 11 | 0.19% |
| Justice.Release | 10 | 0.17% |
| Media.Publish | 10 | 0.17% |
| Life.Rescue | 10 | 0.17% |
| Government.Approve | 9 | 0.15% |
| Medical.Procedure | 9 | 0.15% |
| Justice.Pardon | 9 | 0.15% |
| Government.Propose | 9 | 0.15% |
| Contest.Award | 9 | 0.15% |
| Personnel.Recruit | 8 | 0.14% |
| Contact.Publish | 8 | 0.14% |
| Conflict.Threaten | 8 | 0.14% |
| Conflict.Blockade | 8 | 0.14% |
| Cultural.Festival | 8 | 0.14% |
| Education.Examination | 8 | 0.14% |
| Transaction.Transfer | 7 | 0.12% |
| Personnel.Nominate | 7 | 0.12% |
| Justice.Detain | 7 | 0.12% |
| Arts.Performance | 7 | 0.12% |
| Government.Legislate | 7 | 0.12% |
| Personnel.Elect | 7 | 0.12% |
| Award.Win | 7 | 0.12% |
| Transaction.TransferMoney | 7 | 0.12% |
| Agriculture.Harvest | 7 | 0.12% |
| Business.Found | 7 | 0.12% |
| Business.SignContract | 6 | 0.10% |
| Transaction.Payment | 6 | 0.10% |
| Social.Festival | 6 | 0.10% |
| Transaction.Sale | 6 | 0.10% |
| Crime.Robbery | 6 | 0.10% |
| Agreement.Sign | 6 | 0.10% |
| Contact.Request | 6 | 0.10% |
| Emergency.Rescue | 6 | 0.10% |
| Medical.Hospitalize | 6 | 0.10% |
| Transaction.Purchase | 6 | 0.10% |
| Political.Interference | 6 | 0.10% |
| Justice.Search | 6 | 0.10% |
| Health.Outbreak | 6 | 0.10% |
| Education.Training | 5 | 0.09% |
| Crime.Fraud | 5 | 0.09% |
| Government.Enact | 5 | 0.09% |
| Media.Broadcast | 5 | 0.09% |
| Contact.Demand | 5 | 0.09% |
| Disaster.Fire | 5 | 0.09% |
| Sport.Train | 5 | 0.09% |
| Movement.Visit | 5 | 0.09% |
| Sport.Draw | 5 | 0.09% |
| Government.Vote | 5 | 0.09% |
| Performance.Concert | 5 | 0.09% |
| Business.Transaction | 5 | 0.09% |
| Policy.Propose | 5 | 0.09% |
| Competition.Win | 5 | 0.09% |
| Culture.Exhibition | 5 | 0.09% |
| Justice.Legislate | 5 | 0.09% |
| Government.Plan | 5 | 0.09% |
| Business.Manufacture | 5 | 0.09% |
| Organization.Establish | 5 | 0.09% |
| Personnel.Transfer | 5 | 0.09% |
| Military.Deploy | 5 | 0.09% |
| Infrastructure.Repair | 5 | 0.09% |
| Document.Publish | 5 | 0.09% |
| Assessment.Rate | 5 | 0.09% |
| Business.MarketMove | 5 | 0.09% |

971 further labels cover the remaining 1,516 (25.80%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Event roles

| label | count | share |
| --- | --- | --- |
| Contact.Communicate / Agent | 1,264 | 9.83% |
| Contact.Communicate / Place | 234 | 1.82% |
| Conflict.Attack / Place | 234 | 1.82% |
| Contact.Meet / Agent | 223 | 1.73% |
| Contact.Communicate / Time | 211 | 1.64% |
| Contact.Communicate / Recipient | 197 | 1.53% |
| Life.Die / Victim | 170 | 1.32% |
| Conflict.Attack / Agent | 168 | 1.31% |
| Contact.Meet / Place | 154 | 1.20% |
| Sport.Compete / Agent | 146 | 1.14% |
| Contact.Communicate / Topic | 134 | 1.04% |
| Disaster.Accident / Place | 115 | 0.89% |
| Contact.Meet / Time | 112 | 0.87% |
| Sport.Compete / Time | 106 | 0.82% |
| Sport.Compete / Place | 101 | 0.79% |
| Conflict.Attack / Victim | 99 | 0.77% |
| Life.Die / Place | 98 | 0.76% |
| Conflict.Attack / Time | 97 | 0.75% |
| Personnel.StartPosition / Person | 96 | 0.75% |
| Contact.Meet / Participant | 95 | 0.74% |
| Life.Injure / Victim | 94 | 0.73% |
| Personnel.EndPosition / Person | 92 | 0.72% |
| Contact.Communicate / Target | 70 | 0.54% |
| Sport.Compete / Competition | 70 | 0.54% |
| Justice.Investigate / Agent | 67 | 0.52% |
| Justice.Arrest / Place | 64 | 0.50% |
| Personnel.StartPosition / Position | 64 | 0.50% |
| Justice.Charge / Defendant | 63 | 0.49% |
| Life.Die / Time | 57 | 0.44% |
| Disaster.Accident / Victim | 56 | 0.44% |
| Sport.Compete / Opponent | 55 | 0.43% |
| Contact.Communicate / Speaker | 52 | 0.40% |
| Justice.Arrest / Agent | 51 | 0.40% |
| Disaster.Accident / Time | 50 | 0.39% |
| Disaster.NaturalDisaster / Place | 50 | 0.39% |
| Personnel.StartPosition / Time | 49 | 0.38% |
| Conflict.Attack / Instrument | 48 | 0.37% |
| Business.LaunchProduct / Product | 43 | 0.33% |
| Life.Injure / Place | 43 | 0.33% |
| Sport.Compete / Participant | 42 | 0.33% |
| Justice.Arrest / Time | 42 | 0.33% |
| Personnel.StartPosition / Organization | 42 | 0.33% |
| Conflict.Attack / Target | 41 | 0.32% |
| Sport.Compete / Score | 40 | 0.31% |
| Personnel.EndPosition / Agent | 40 | 0.31% |
| Contact.Communicate / Medium | 36 | 0.28% |
| Business.LaunchProduct / Time | 36 | 0.28% |
| Personnel.EndPosition / Position | 36 | 0.28% |
| Justice.Arrest / Victim | 34 | 0.26% |
| Movement.Transport / Agent | 33 | 0.26% |
| Personnel.EndPosition / Organization | 33 | 0.26% |
| Sport.Score / Agent | 32 | 0.25% |
| Personnel.EndPosition / Time | 32 | 0.25% |
| Business.LaunchProduct / Agent | 31 | 0.24% |
| Disaster.Accident / Vehicle | 31 | 0.24% |
| Justice.TrialHearing / Defendant | 31 | 0.24% |
| Justice.Sentence / Defendant | 31 | 0.24% |
| Business.LaunchProduct / Place | 30 | 0.23% |
| Justice.TrialHearing / Agent | 30 | 0.23% |
| Movement.Transport / Place | 30 | 0.23% |
| Disaster.NaturalDisaster / Time | 29 | 0.23% |
| Justice.Arrest / Person | 29 | 0.23% |
| Contact.Communicate / Theme | 28 | 0.22% |
| Movement.Transport / Destination | 28 | 0.22% |
| Sport.Compete / Result | 27 | 0.21% |
| Justice.Investigate / Place | 26 | 0.20% |
| Justice.Arrest / Detainee | 26 | 0.20% |
| Personnel.StartPosition / Agent | 26 | 0.20% |
| Contact.Communicate / Instrument | 26 | 0.20% |
| Contact.Communicate / Audience | 24 | 0.19% |
| Disaster.Accident / Agent | 24 | 0.19% |
| Movement.Transport / Time | 24 | 0.19% |
| Personnel.StartPosition / Place | 24 | 0.19% |
| Life.Die / Agent | 24 | 0.19% |
| Justice.TrialHearing / Time | 23 | 0.18% |
| Sport.Compete / Athlete | 23 | 0.18% |
| Contact.Communicate / Participant | 22 | 0.17% |
| Sport.Compete / Winner | 22 | 0.17% |
| Disaster.Accident / Instrument | 22 | 0.17% |
| Justice.TrialHearing / Place | 22 | 0.17% |
| Justice.Arrest / Defendant | 22 | 0.17% |
| Justice.Sentence / Sentence | 21 | 0.16% |
| Movement.Travel / Agent | 21 | 0.16% |
| Justice.Charge / Crime | 20 | 0.16% |
| Justice.Sentence / Agent | 19 | 0.15% |
| Justice.Charge / Agent | 18 | 0.14% |
| Justice.Charge / Charge | 18 | 0.14% |
| Movement.Travel / Place | 18 | 0.14% |
| Sport.Score / Time | 18 | 0.14% |
| Movement.Arrive / Agent | 18 | 0.14% |
| Crime.Theft / Place | 18 | 0.14% |
| Life.Injure / Time | 17 | 0.13% |
| Contact.Meet / Topic | 17 | 0.13% |
| Conflict.Demonstrate / Place | 17 | 0.13% |
| Justice.Sue / Agent | 17 | 0.13% |
| Life.BeBorn / Person | 17 | 0.13% |
| Sport.Compete / Rank | 17 | 0.13% |
| Contact.Meet / Entity | 16 | 0.12% |
| Personnel.EndPosition / Place | 16 | 0.12% |
| Justice.Sue / Defendant | 15 | 0.12% |

3720 further labels cover the remaining 6,072 (47.23%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Classifications

| label | count | share |
| --- | --- | --- |
| audience / general public | 998 | 8.33% |
| document_genre / news report | 948 | 7.92% |
| formality / formal | 937 | 7.82% |
| language_register / plain | 933 | 7.79% |
| actionability / informational | 932 | 7.78% |
| certainty / asserted | 908 | 7.58% |
| urgency / routine | 892 | 7.45% |
| subjectivity / objective | 855 | 7.14% |
| temporal_orientation / past | 458 | 3.82% |
| risk_level / none | 429 | 3.58% |
| sentiment / negative | 422 | 3.52% |
| sentiment / neutral | 380 | 3.17% |
| temporal_orientation / present | 368 | 3.07% |
| risk_level / low | 348 | 2.91% |
| topic / politics | 285 | 2.38% |
| risk_level / moderate | 196 | 1.64% |
| sentiment / positive | 196 | 1.64% |
| temporal_orientation / future | 169 | 1.41% |
| topic / sports | 148 | 1.24% |
| subjectivity / subjective | 143 | 1.19% |
| topic / legal | 123 | 1.03% |
| urgency / elevated | 97 | 0.81% |
| certainty / hedged | 89 | 0.74% |
| topic / defense | 73 | 0.61% |
| topic / entertainment | 64 | 0.53% |

25 further labels cover the remaining 584 (4.88%). The table keeps the most common labels until they cover 95%, and at most 100.

#### Structures

| label | count | share |
| --- | --- | --- |
| person_profile / name | 1,152 | 9.55% |
| person_profile / title | 532 | 4.41% |
| person_profile / organization | 249 | 2.06% |
| incident_report / place | 222 | 1.84% |
| person_profile / job_title | 205 | 1.70% |
| person_profile / role | 189 | 1.57% |
| event_listing / name | 140 | 1.16% |
| event_listing / place | 140 | 1.16% |
| incident_report / time | 136 | 1.13% |
| person_profile / occupation | 111 | 0.92% |
| event_listing / date | 96 | 0.80% |
| event_listing / time | 87 | 0.72% |
| person_profile / affiliation | 86 | 0.71% |
| incident_report / location | 85 | 0.70% |
| incident_report / date | 84 | 0.70% |
| person_profile / age | 74 | 0.61% |
| incident_report / victim | 72 | 0.60% |
| person_profile / position | 64 | 0.53% |
| legal_case / defendant | 63 | 0.52% |
| company_profile / name | 52 | 0.43% |
| legal_case / court | 48 | 0.40% |
| incident_report / outcome | 43 | 0.36% |
| person_profile / country | 42 | 0.35% |
| event_listing / event | 41 | 0.34% |
| event_listing / venue | 40 | 0.33% |
| person_profile / origin | 38 | 0.32% |
| legal_case / charge | 37 | 0.31% |
| incident_report / action | 35 | 0.29% |
| person_profile / employer | 35 | 0.29% |
| incident_report / victims | 31 | 0.26% |
| match_result / score | 31 | 0.26% |
| competition_result / athlete | 31 | 0.26% |
| incident_report / cause | 30 | 0.25% |
| incident_report / facility | 29 | 0.24% |
| event_listing / participants | 28 | 0.23% |
| incident_report / target | 26 | 0.22% |
| person_profile / status | 26 | 0.22% |
| incident_report / actor | 25 | 0.21% |
| incident_report / source | 25 | 0.21% |
| incident_report / suspect | 24 | 0.20% |
| person_profile / location | 23 | 0.19% |
| incident_report / incident | 22 | 0.18% |
| incident_report / fatalities | 22 | 0.18% |
| incident_report / status | 22 | 0.18% |
| person_profile / description | 22 | 0.18% |
| legal_case / statute | 22 | 0.18% |
| incident_report / agent | 22 | 0.18% |
| person_profile / nationality | 21 | 0.17% |
| incident_report / person | 20 | 0.17% |
| person_profile / club | 20 | 0.17% |
| person_profile / place | 20 | 0.17% |
| ranking_entry / rank | 20 | 0.17% |
| ranking_entry / player | 20 | 0.17% |
| ranking_entry / team | 20 | 0.17% |
| ranking_entry / league | 20 | 0.17% |
| ranking_entry / position | 20 | 0.17% |
| incident_report / vehicle | 19 | 0.16% |
| incident_report / event | 19 | 0.16% |
| product / name | 19 | 0.16% |
| event_listing / location | 18 | 0.15% |
| incident_report / subject | 18 | 0.15% |
| person_profile / region | 18 | 0.15% |
| person_profile / residence | 18 | 0.15% |
| match_result / winner | 18 | 0.15% |
| incident_report / perpetrator | 18 | 0.15% |
| event_listing / participant | 17 | 0.14% |
| event_listing / organizer | 17 | 0.14% |
| event_listing / address | 17 | 0.14% |
| incident_report / injured | 17 | 0.14% |
| legal_case / plaintiff | 17 | 0.14% |
| incident_report / damage | 16 | 0.13% |
| legal_case / place | 16 | 0.13% |
| legal_case / amount | 15 | 0.12% |
| incident_report / destination | 15 | 0.12% |
| match_result / loser | 15 | 0.12% |
| transaction / amount | 14 | 0.12% |
| event_listing / title | 13 | 0.11% |
| incident_report / region | 13 | 0.11% |
| incident_report / condition | 13 | 0.11% |
| legal_case / sentence | 13 | 0.11% |
| match_result / competition | 13 | 0.11% |
| organization_profile / name | 13 | 0.11% |
| ranking_result / country | 13 | 0.11% |
| event_listing / actor | 12 | 0.10% |
| event_listing / dates | 12 | 0.10% |
| legal_case / status | 12 | 0.10% |
| match_result / round | 12 | 0.10% |
| statement / speaker | 12 | 0.10% |
| person_profile / team | 12 | 0.10% |
| legal_case / outcome | 12 | 0.10% |
| ranking_result / rank | 12 | 0.10% |
| event_listing / competition | 11 | 0.09% |
| incident_report / injury | 11 | 0.09% |
| incident_report / district | 11 | 0.09% |
| person_profile / party | 11 | 0.09% |
| legal_case / charges | 11 | 0.09% |
| legal_case / authority | 11 | 0.09% |
| person_profile / birth_year | 11 | 0.09% |
| weather_forecast / wind | 11 | 0.09% |
| award_winner / category | 11 | 0.09% |

4304 further labels cover the remaining 6,596 (54.68%). The table keeps the most common labels until they cover 95%, and at most 100.

### Language

One language per record, from `train._detect_lang` (lumi, ISO 639-2), the same code `eval_by_language` uses. `und` is undetermined. The count is records.

| language | train | val | test | records | share |
| --- | --- | --- | --- | --- | --- |
| rus | 799 | 100 | 101 | 1,000 | 100.00% |

### Cross-split uniqueness

The key is the sha1 of the stripped input text. `records` above `unique inputs` means the same text is repeated inside that split.

| check | count |
| --- | --- |
| test_records | 101 |
| test_unique_inputs | 101 |
| train_records | 799 |
| train_unique_inputs | 799 |
| val_records | 100 |
| val_unique_inputs | 100 |
| train&val | 0 |
| train&test | 0 |
| val&test | 0 |

### Label shift (TVD)

TVD is total variation distance, `0.5 * sum |p - q|` over one category's label marginal. 0 means the two splits match. 1 means they share no label. The data-health gates are TVD 0.15 (WARN) and 0.3 (STRONG). Support is the count each marginal is normalised over. A TVD on a small support is not comparable to one on a large support.

| category | splits | TVD | support | largest movers |
| --- | --- | --- | --- | --- |
| entities (per mention) | train / val | 0.1170 | 24,064 / 3,014 | geopolitical entity 9%→11%, date 9%→7%, person 14%→12%, location 11%→12%, cardinal 8%→9% |
| entities (per mention) | train / test | 0.0906 | 24,064 / 3,110 | location 11%→13%, organization 14%→15%, person 14%→13%, cardinal 8%→8%, geopolitical entity 9%→8% |
| entities (per mention) | val / test | 0.1131 | 3,014 / 3,110 | geopolitical entity 11%→8%, date 7%→9%, cardinal 9%→8%, money 1%→2%, time 3%→2% |
| relations (per instance) | train / val | 0.1942 WARN | 5,016 / 632 | located_in 19%→22%, member_of 8%→5%, ranked_at 0%→1%, owned_by 0%→1%, colleague_of 1%→2% |
| relations (per instance) | train / test | 0.1740 WARN | 5,016 / 610 | located_in 19%→22%, affiliated_with 12%→10%, has_title 3%→4%, part_of 8%→9%, created_by 0%→1% |
| relations (per instance) | val / test | 0.1823 WARN | 632 / 610 | member_of 5%→8%, has_title 3%→4%, affiliated_with 12%→10%, participated_in 4%→3%, works_for 9%→11% |
| event types (per trigger mention) | train / val | 0.3452 STRONG | 4,667 / 594 | Life.Die 3%→5%, Contest.Award 0%→1%, Justice.Charge 1%→2%, Justice.Arrest 2%→2%, Personnel.EndPosition 2%→1% |
| event types (per trigger mention) | train / test | 0.3907 STRONG | 4,667 / 615 | Contact.Communicate 25%→29%, Contact.Meet 5%→3%, Life.Injure 2%→3%, Justice.TrialHearing 1%→0%, Disaster.Accident 3%→4% |
| event types (per trigger mention) | val / test | 0.4030 STRONG | 594 / 615 | Contact.Communicate 25%→29%, Life.Die 5%→3%, Contact.Meet 4%→3%, Conflict.Attack 6%→5%, Contest.Award 1%→0% |
| event roles (per argument) | train / val | 0.1077 | 10,260 / 1,283 | Place 17%→18%, Victim 4%→5%, Time 14%→13%, Agent 26%→26%, Winner 0%→1% |
| event roles (per argument) | train / test | 0.1090 | 10,260 / 1,313 | Target 3%→1%, Time 14%→15%, Participant 2%→1%, Theme 3%→2%, Place 17%→18% |
| event roles (per argument) | val / test | 0.1372 | 1,283 / 1,313 | Time 13%→15%, Victim 5%→4%, Agent 26%→27%, Target 2%→1%, Item 1%→0% |
| classifications (true_label) | train / val | 0.0354 | 9,563 / 1,200 | risk_level: low 3%→2%, sentiment: negative 4%→4%, temporal_orientation: past 4%→4%, temporal_orientation: future 1%→1%, urgency: routine 7%→7% |
| classifications (true_label) | train / test | 0.0367 | 9,563 / 1,212 | sentiment: neutral 3%→4%, risk_level: none 4%→4%, certainty: hedged 1%→0%, actionability: informational 8%→8%, certainty: asserted 8%→8% |
| classifications (true_label) | val / test | 0.0431 | 1,200 / 1,212 | sentiment: neutral 3%→4%, sentiment: negative 4%→3%, temporal_orientation: future 1%→1%, topic: finance 0%→0%, topic: travel 0%→0% |

Unseen in train, present in val, entities (per mention): team ×7, prize ×6, indicator ×6, animal breed ×6, military force ×5, weather ×3, feature ×3, symptom ×3, kinship ×3, award category ×2, report ×2, family ×2, conference ×1, odds ×1, publication ×1, promo_code ×1, social media handle ×1.
Thin support in val, entities (per mention): 57 label(s) under 10 gold. ordinal ×1, conference ×1, odds ×1, percentage ×1, publication ×1, legal_provision ×1, area ×1, holiday ×1, promo_code ×1, media ×1, phone_number ×1, agreement ×1, social media handle ×1, score ×1, job_title ×2, media_outlet ×2, geopolitical_entity ×2, cryptocurrency ×2, nationality ×2, award category ×2, legal provision ×2, military unit ×2, report ×2, family ×2, substance ×2, material ×2, sports event ×2, duration ×3, military_unit ×3, festival ×3, technology ×3, pathogen ×3, weather ×3, law ×3, operation ×3, feature ×3, symptom ×3, condition ×3, kinship ×3, phone ×4, project ×4, award ×4, program ×4, measurement ×4, equipment ×4, aircraft ×5, disease ×5, military force ×5, drug ×5, prize ×6, website ×6, indicator ×6, quantity ×6, animal breed ×6, team ×7, animal ×7, event ×9.
Unseen in train, present in val, relations (per instance): ranked_at ×9, lived_in ×3, nominated_in ×2, neighbor_of ×2, competes_against ×2, seized_by ×2, arrived_at ×1, died_of ×1, cited_by ×1, commissioned_by ×1, prepared_by ×1, assisted ×1, contacted ×1, manufacturer_of ×1, runs ×1, originated_from ×1, captain_of ×1, played_against ×1, uncle_of ×1, searches_for ×1, has_condition ×1.
Thin support in val, relations (per instance): 55 label(s) under 10 gold. arrived_at ×1, departed_from ×1, born_in ×1, has_nationality ×1, died_of ×1, cited_by ×1, met_with ×1, has_occupation ×1, commissioned_by ×1, prepared_by ×1, timed_to ×1, assisted ×1, contacted ×1, communicated_with ×1, cooperates_with ×1, adopted_by ×1, manufacturer_of ×1, based_on ×1, runs ×1, abbreviation_of ×1, has_job_title ×1, developed_by ×1, detained_in ×1, charged_under ×1, quoted_by ×1, originated_from ×1, captain_of ×1, broadcast_on ×1, predecessor_of ×1, played_against ×1, appeared_on ×1, uncle_of ×1, searches_for ×1, has_condition ×1, created_by ×1, operates ×2, citizen_of ×2, reported_to ×2, nominated_for ×2, nominated_in ×2, works_as ×2, neighbor_of ×2, parent_of ×2, competes_against ×2, seized_by ×2, same_as ×3, reported_by ×3, alias_of ×3, represents ×3, lived_in ×3, employer_of ×4, named_after ×6, owned_by ×8, based_in ×8, ranked_at ×9.
Unseen in train, present in val, event types (per trigger mention): Ranking.Result ×4, Residence.Live ×4, Trip.Postpone ×3, Business.Rebrand ×3, Award.Nomination ×3, Organization.Transform ×2, Sport.Miss ×2, Business.CompleteConstruction ×2, Movement.Relocation ×2, Business.Growth ×2, Business.Decline ×2, Health.PathogenDetected ×2, Business.DiscountCampaign ×2, Transaction.Loss ×2, Business.RateIncrease ×2, Justice.IllegalAcquisition ×2, Science.SetRecord ×2, Inspection.Audit ×1, Violation.Discover ×1, Regulatory.Order ×1, Movement.Cancel ×1, Policy.Change ×1, Military.Intervention ×1, Political.Resolution ×1, Justice.OrderExamination ×1, Education.PlanCourse ×1, Business.ObtainLicense ×1, Intelligence.Surveillance ×1, Life.Recover ×1, Competition.Vote ×1, Ceremony.Tribute ×1, Transaction.Order ×1, Transaction.Receive ×1, Cultural.ProposeMemorial ×1, Cultural.PlanOpening ×1, Government.Directive ×1, Life.Repress ×1, Cultural.Install ×1, Health.Confirm ×1, Health.Prepare ×1, Health.Deploy ×1, Life.Infect ×1, Regulatory.Violate ×1, Justice.Halt ×1, Movement.Retrieve ×1, Military.PrepareOffensive ×1, Military.Alert ×1, Justice.Stop ×1, Transaction.ProvideFunding ×1, Business.Crisis ×1, Document.Prepare ×1, Ranking.Rise ×1, Document.Create ×1, Document.Cancel ×1, Transaction.Aid ×1, Contact.Offer ×1, Cultural.Performance ×1, Cultural.Schedule ×1, Contest.Participate ×1, Business.RateDecrease ×1, Contact.Cooperate ×1, Life.Mourn ×1, Justice.IllegalPossession ×1, Justice.FileCase ×1, Product.Develop ×1, Transport.MedicalEvacuation ×1, State.Absence ×1, Sport.Discipline ×1, Sport.Elimination ×1, Incident.Disappearance ×1, Movement.Descend ×1, Project.Construction ×1, Policy.Suspend ×1.
Thin support in val, event types (per trigger mention): 155 label(s) under 10 gold. Inspection.Audit ×1, Violation.Discover ×1, Regulatory.Order ×1, Government.Decree ×1, Movement.Cancel ×1, Government.Order ×1, Facility.Construct ×1, Organization.Open ×1, Government.Plan ×1, Policy.Change ×1, Government.Propose ×1, Military.Intervention ×1, Military.Deploy ×1, Political.Election ×1, Political.Resolution ×1, Business.Export ×1, Movement.Visit ×1, Government.Sign ×1, Business.PriceChange ×1, Justice.Wanted ×1, Justice.Search ×1, Justice.Transfer ×1, Justice.OrderExamination ×1, Justice.Detain ×1, Education.PlanCourse ×1, Business.Found ×1, Business.ObtainLicense ×1, Personnel.Nominate ×1, Intelligence.Surveillance ×1, Life.Recover ×1, Competition.Vote ×1, Ceremony.Tribute ×1, Transaction.Order ×1, Movement.Travel ×1, Transaction.Receive ×1, Crime.IllegalSale ×1, Justice.FileClaim ×1, Cultural.ProposeMemorial ×1, Cultural.PlanOpening ×1, Government.Directive ×1, Life.Repress ×1, Cultural.Install ×1, Health.Confirm ×1, Government.Prohibit ×1, Health.Prepare ×1, Health.Deploy ×1, Life.Infect ×1, Regulatory.Violate ×1, Justice.Halt ×1, Movement.Retrieve ×1, Health.Illness ×1, Movement.Arrive ×1, Conflict.Theft ×1, Conflict.Accuse ×1, Military.PrepareOffensive ×1, Military.Alert ×1, Justice.Stop ×1, Conflict.Protest ×1, Contact.Demand ×1, Transaction.ProvideFunding ×1, Business.Crisis ×1, Document.Publish ×1, Document.Prepare ×1, Ranking.Rise ×1, Document.Create ×1, Document.Cancel ×1, Life.Illness ×1, Medical.Surgery ×1, Transaction.Aid ×1, Justice.FileComplaint ×1, Business.Advertise ×1, Contact.Offer ×1, Cultural.Performance ×1, Cultural.Schedule ×1, Contest.Participate ×1, Business.RateDecrease ×1, Contact.Cooperate ×1, Personnel.Award ×1, Life.Mourn ×1, Conflict.Discover ×1, Contact.Invite ×1, Justice.IllegalPossession ×1, LawEnforcement.Operation ×1, Social.Participate ×1, Justice.FileCase ×1, Contact.Visit ×1, Conflict.Demonstrate ×1, Personnel.Elect ×1, Product.Develop ×1, Transport.MedicalEvacuation ×1, State.Absence ×1, Sport.Discipline ×1, Sport.Elimination ×1, Incident.Disappearance ×1, Movement.Descend ×1, Science.Experiment ×1, Project.Construction ×1, Contact.Statement ×1, Policy.Propose ×1, Policy.Suspend ×1, Justice.Fine ×2, Organization.Transform ×2, Government.Approve ×2, Cultural.Festival ×2, Arts.Performance ×2, Sport.Draw ×2, Sport.Win ×2, Contact.Negotiate ×2, Sport.Miss ×2, Business.CompleteConstruction ×2, Justice.Sanction ×2, Competition.Contest ×2, Movement.Relocation ×2, Business.Growth ×2, Business.Decline ×2, Health.PathogenDetected ×2, Health.Outbreak ×2, Business.Transaction ×2, Justice.Appeal ×2, Justice.Convict ×2, Justice.Pardon ×2, Weather.Forecast ×2, Business.DiscountCampaign ×2, Transaction.Loss ×2, Business.RateIncrease ×2, Conflict.Defuse ×2, Justice.IllegalAcquisition ×2, Justice.Seizure ×2, Crime.Robbery ×2, Science.SetRecord ×2, Trip.Postpone ×3, Justice.Sentence ×3, Business.Rebrand ×3, Agriculture.Harvest ×3, Sport.Train ×3, Movement.Depart ×3, Award.Nomination ×3, Business.Agreement ×3, Military.Exercise ×3, Sport.Score ×3, Contact.Appeal ×3, Environment.Cleanup ×3, Military.Training ×3, Disaster.NaturalDisaster ×4, Justice.Seize ×4, Ranking.Result ×4, Personnel.Recruit ×4, Residence.Live ×4, Justice.Sue ×5, Justice.TrialHearing ×5, Contest.Award ×7, Business.LaunchProduct ×8, Movement.Transport ×8, Personnel.EndPosition ×8, Justice.Arrest ×9.
Unseen in train, present in val, event roles (per argument): Pathogen ×3, Org ×2, Mode ×2, NewTime ×1, Extent ×1, Original ×1, TriggerCause ×1, Ordinal ×1, Procedure ×1, Counterpart ×1, Sanction ×1, Contact ×1, Commissioner ×1, Code ×1, Compensation ×1, Invitee ×1.
Thin support in val, event roles (per argument): 86 label(s) under 10 gold. SpeakerTitle ×1, Media ×1, SpeakerRole ×1, Passenger ×1, NewTime ×1, Extent ×1, Subject ×1, Original ×1, Prize ×1, Injury ×1, Court ×1, TriggerCause ×1, Law ×1, Statute ×1, Prosecutor ×1, Ordinal ×1, Procedure ×1, Parent ×1, Counterpart ×1, Sanction ×1, Honoree ×1, StartTime ×1, Contact ×1, Thing ×1, Disease ×1, Object ×1, Equipment ×1, Experiencer ×1, Commissioner ×1, Offer ×1, Threshold ×1, Code ×1, Program ×1, Compensation ×1, Candidate ×1, Asset ×1, Price ×1, Partner ×1, Invitee ×1, Measure ×1, Charge ×1, Project ×1, Audience ×2, Entity ×2, Affected ×2, Reason ×2, Loser ×2, Beneficiary ×2, Group ×2, Org ×2, Plaintiff ×2, Suspect ×2, Reporter ×2, Award ×2, Category ×2, EndTime ×2, Activity ×2, Age ×2, Mode ×2, Origin ×3, Purpose ×3, Phenomenon ×3, Event ×3, Crime ×3, Name ×3, Magnitude ×3, Pathogen ×3, Performer ×3, Trainee ×3, Medium ×4, Sentence ×4, Owner ×4, Nominee ×4, Rank ×4, Quantity ×5, Patient ×5, Speaker ×6, Destination ×6, Facility ×6, Score ×6, Detainee ×6, Duration ×7, Competition ×7, Product ×9, Vehicle ×9, Result ×9.
Thin support in val, classifications (true_label): 21 label(s) under 10 gold. actionability: requires action ×1, document_genre: opinion ×1, document_genre: review ×1, topic: agriculture ×1, topic: finance ×1, topic: science ×1, document_genre: advertisement ×2, topic: travel ×2, topic: education ×2, topic: environment ×2, topic: technology ×2, urgency: urgent ×2, risk_level: high ×4, topic: world ×4, topic: entertainment ×4, actionability: advisory ×5, certainty: hedged ×6, topic: business ×6, formality: informal ×7, language_register: colloquial ×7, topic: health ×7.
Unseen in train, present in test, entities (per mention): ordnance ×5, phenomenon ×4, court ×3, demographic ×3, art_movement ×3, weather ×2, designation ×2, political party ×1.
Thin support in test, entities (per mention): 46 label(s) under 10 gold. program ×1, animal ×1, operation ×1, political party ×1, medical condition ×1, measurement ×1, agreement ×1, condition ×1, demonym ×2, weather ×2, designation ×2, service ×2, medication ×2, index ×2, age rating ×2, project ×2, group ×2, legal instrument ×2, currency ×2, ordinal ×3, area ×3, legislation ×3, legal reference ×3, commodity ×3, court ×3, category ×3, duration ×3, demographic ×3, art_movement ×3, technology ×4, phone ×4, phenomenon ×4, vessel ×4, event name ×4, law ×5, temperature ×5, ordnance ×5, disease ×5, route ×6, injury ×6, media_outlet ×7, job_title ×7, artwork ×7, nationality ×8, age ×9, percent ×9.
Unseen in train, present in test, relations (per instance): portrays ×4, signed ×2, traded_on ×2, guest_at ×2, investor_of ×1, must_approve ×1, funds ×1, competed_in ×1, suspended_by ×1, built_for ×1, designated_as ×1, designated_by ×1, located_near ×1, crashed_near ×1, composed_music_for ×1, driver_of ×1, passenger_of ×1, initiated_by ×1, operator_of ×1, must_repay ×1, arranged_by ×1, graduated_from ×1, depicts ×1, provided_by ×1, reports_data ×1.
Thin support in test, relations (per instance): 63 label(s) under 10 gold. operates ×1, investor_of ×1, supported_by ×1, interviewed_by ×1, spoke_to ×1, must_approve ×1, funds ×1, competed_in ×1, from_country ×1, suspended_by ×1, child_of ×1, cites ×1, nominated_for ×1, built_for ×1, designated_as ×1, designated_by ×1, banned_in ×1, founder_of ×1, holds_office ×1, also_known_as ×1, located_near ×1, crashed_near ×1, communicated_with ×1, compiled_by ×1, directed_by ×1, composed_music_for ×1, driver_of ×1, passenger_of ×1, resident_of ×1, initiated_by ×1, operator_of ×1, must_repay ×1, authored_by ×1, arranged_by ×1, investigated_by ×1, friend_of ×1, born_in ×1, born_on ×1, graduated_from ×1, organized_by ×1, depicts ×1, exhibited_at ×1, provided_by ×1, photographed_by ×1, abbreviation_of ×1, reports_data ×1, transferred_to ×1, signed ×2, quoted_by ×2, traded_on ×2, produced_by ×2, guest_at ×2, awarded ×2, spouse_of ×2, alias_of ×3, reported_by ×3, portrays ×4, has_occupation ×5, represents ×5, based_in ×6, created_by ×6, holds_title ×7, colleague_of ×9.
Unseen in train, present in test, event types (per trigger mention): Environment.TreePlanting ×4, Government.PassLaw ×3, Disease.Outbreak ×3, Production.Filming ×2, Military.Liberate ×2, Government.PolicyChange ×2, Contact.Protest ×2, Government.AllocateFunds ×2, Contact.Notify ×2, Training.Demonstration ×2, Military.EnterService ×2, Business.ReportEarnings ×2, Government.Oversight ×2, Crime.MoneyLaundering ×2, Investigation.Analyze ×2, Transportation.Disruption ×2, Crime.Conceal ×2, Government.ExpandTerritory ×2, Government.SupportProposal ×2, Naming.Assign ×2, Military.MissileLaunch ×2, Justice.Inspect ×2, Disaster.Pollution ×2, Exhibition.Display ×2, Business.Transfer ×2, Military.Launch ×1, Science.Develop ×1, Infrastructure.Build ×1, Business.Construct ×1, Transaction.Deliver ×1, Military.Control ×1, Conflict.Withdraw ×1, Military.Advance ×1, Justice.Authorize ×1, Social.Celebration ×1, Organization.SuspendMembership ×1, Business.AllocateBudget ×1, Business.RevenueChange ×1, Government.Proclaim ×1, Military.Develop ×1, Government.PlanConstruction ×1, Government.ProposeBudget ×1, Security.Inspection ×1, Medical.Transfer ×1, Business.ApproveDeal ×1, Business.SuspendOperations ×1, Justice.CourtOrder ×1, Justice.Summon ×1, Crime.Bribe ×1, Government.Review ×1, Election.Hold ×1, Business.FundingChange ×1, Weather.Precipitation ×1, Weather.Cyclone ×1, Weather.Cooling ×1, Government.EnactLaw ×1, Manufacture.KeelLaying ×1, Personnel.Certification ×1, Sport.SendOff ×1, Business.Expand ×1, Transaction.IllicitTransfer ×1, Public.Appearance ×1, Transaction.Give ×1, Economic.Devaluation ×1, Business.Close ×1, Arts.Create ×1, Finding.Discover ×1, Movement.Deploy ×1, Security.Cordon ×1, Assessment.Identify ×1, Assessment.Conclude ×1, Policy.ProposeSanction ×1, Environment.Reclamation ×1, Publication.Publish ×1, Administrative.Submit ×1, Ceremony.Install ×1, Education.OrganizeCamp ×1, Justice.Interrogate ×1, Arts.Compose ×1, Organization.Split ×1, Government.Withdraw ×1, Government.SignAgreement ×1, Justice.ReferCase ×1, Ceremony.Opening ×1, Artifact.Assemble ×1, Exhibition.Schedule ×1, Science.Crystallization ×1, Business.ImportDecline ×1, Economic.Crisis ×1, Money.Devaluation ×1, Business.Discount ×1, Business.ChangeSalesPractice ×1, Sport.Transfer ×1, Policy.ExtendSanctions ×1, Conflict.Intervention ×1.
Thin support in test, event types (per trigger mention): 176 label(s) under 10 gold. Military.Test ×1, Military.Launch ×1, Science.Develop ×1, Government.Approve ×1, Infrastructure.Build ×1, Justice.TrialHearing ×1, Business.SignAgreement ×1, Business.Construct ×1, Transaction.Deliver ×1, Business.Plan ×1, Military.Control ×1, Conflict.Withdraw ×1, Military.Advance ×1, Conflict.Capture ×1, Justice.Authorize ×1, Justice.Fine ×1, Social.Celebration ×1, Organization.SuspendMembership ×1, Business.AllocateBudget ×1, Personnel.Recruit ×1, Business.RevenueChange ×1, Government.SignDecree ×1, Government.Proclaim ×1, Military.Develop ×1, Government.PlanConstruction ×1, Government.ProposeBudget ×1, Movement.Travel ×1, Security.Inspection ×1, Sport.Substitution ×1, Medical.Transfer ×1, Government.DeclareEmergency ×1, Weather.Forecast ×1, Business.ApproveDeal ×1, Business.Bankruptcy ×1, Business.SuspendOperations ×1, Justice.CourtOrder ×1, Justice.Summon ×1, Crime.Bribe ×1, Justice.Detain ×1, Government.IntroduceBill ×1, Government.Review ×1, Election.Hold ×1, Business.FundingChange ×1, Weather.TemperatureRise ×1, Weather.Precipitation ×1, Weather.Cyclone ×1, Weather.Cooling ×1, Government.EnactLaw ×1, Manufacture.KeelLaying ×1, Contact.Publish ×1, Education.Training ×1, Movement.Arrive ×1, Ceremony.Open ×1, Personnel.Certification ×1, Sport.SendOff ×1, Business.StartService ×1, Business.Operate ×1, Business.Expand ×1, Transaction.IllicitTransfer ×1, Crime.Extortion ×1, Business.PriceDecrease ×1, Public.Appearance ×1, Arts.Entertain ×1, Competition.Contest ×1, Transaction.Give ×1, Business.Start ×1, Economic.Decline ×1, Economic.Devaluation ×1, Business.Close ×1, Arts.Create ×1, Conflict.War ×1, Finding.Discover ×1, Movement.Deploy ×1, Security.Cordon ×1, Assessment.Identify ×1, Assessment.Conclude ×1, Military.Neutralize ×1, Policy.ProposeSanction ×1, Transaction.Sell ×1, Environment.Reclamation ×1, Government.SignLaw ×1, Publication.Publish ×1, Government.ApproveLaw ×1, Administrative.Submit ×1, Project.Start ×1, Ceremony.Install ×1, Education.OrganizeCamp ×1, Contact.Negotiate ×1, Justice.Interrogate ×1, Arts.Compose ×1, Arts.Perform ×1, Business.Contract ×1, Transaction.Payment ×1, Contact.Visit ×1, Facility.Open ×1, Justice.Release ×1, Organization.Split ×1, Government.Prohibit ×1, Government.Withdraw ×1, Government.SignAgreement ×1, Justice.ReferCase ×1, Justice.FileCharges ×1, Ceremony.Opening ×1, Business.Agreement ×1, Artifact.Assemble ×1, Life.BeBorn ×1, Exhibition.Schedule ×1, Government.Legislate ×1, Government.Regulate ×1, Science.Experiment ×1, Science.Crystallization ×1, Business.ImportDecline ×1, Economic.Crisis ×1, Money.Devaluation ×1, Business.Discount ×1, Business.ChangeSalesPractice ×1, Contact.Advise ×1, Transaction.Allocate ×1, Sport.Transfer ×1, Policy.ExtendSanctions ×1, Conflict.Annexation ×1, Conflict.Intervention ×1, Contact.Interview ×1, Production.Filming ×2, Life.Hospitalize ×2, Transaction.Transfer ×2, Transaction.Spend ×2, Military.Liberate ×2, Movement.Transport ×2, Government.PolicyChange ×2, Contact.Protest ×2, Government.AllocateFunds ×2, Personnel.Nominate ×2, Contact.Notify ×2, Conflict.Invasion ×2, Training.Demonstration ×2, Disaster.Response ×2, Military.EnterService ×2, Business.ReportEarnings ×2, Government.Oversight ×2, Crime.MoneyLaundering ×2, Arts.Performance ×2, Investigation.Analyze ×2, Transportation.Disruption ×2, Crime.Conceal ×2, Government.ExpandTerritory ×2, Government.SupportProposal ×2, Naming.Assign ×2, Military.MissileLaunch ×2, Organization.Found ×2, Justice.Sue ×2, Justice.Inspect ×2, Disaster.Pollution ×2, Justice.Pardon ×2, Artifact.Install ×2, Personnel.Award ×2, Life.Marry ×2, Exhibition.Display ×2, Personnel.Elect ×2, Business.Transfer ×2, Business.SignContract ×3, Transport.Closure ×3, Military.Training ×3, Sport.Score ×3, Disaster.NaturalDisaster ×3, Government.PassLaw ×3, Business.PriceIncrease ×3, Disease.Outbreak ×3, Medical.Procedure ×3, Business.LaunchProduct ×4, Military.Exercise ×4, Conflict.Demonstrate ×4, Environment.TreePlanting ×4, Justice.Sentence ×8, Justice.Investigate ×9, Personnel.StartPosition ×9.
Unseen in train, present in test, event roles (per argument): Commodity ×3, Change ×3, Match ×1, Approver ×1, Payee ×1, Body ×1, From ×1, To ×1, Gift ×1, Territory ×1, Namesake ×1, Detector ×1.
Thin support in test, event roles (per argument): 89 label(s) under 10 gold. SpeakerTitle ×1, Message ×1, Loser ×1, Distance ×1, Match ×1, Weapon ×1, Measure ×1, RelatedPerson ×1, Penalty ×1, Fine ×1, Purpose ×1, Approver ×1, Assister ×1, Buyer ×1, Asset ×1, Payer ×1, Payee ×1, Body ×1, From ×1, To ×1, Condition ×1, Service ×1, Gift ×1, Finding ×1, Disease ×1, Document ×1, Territory ×1, Namesake ×1, Project ×1, Detector ×1, Organizer ×1, Plaintiff ×1, Announcer ×1, Stage ×1, Temperature ×1, Media ×1, Medium ×2, Entity ×2, Score ×2, Name ×2, Statute ×2, Sentence ×2, Adversary ×2, Employee ×2, Threat ×2, Role ×2, Activity ×2, Measurement ×2, Player ×2, Performer ×2, Proposal ×2, Item ×2, Agreement ×2, Artifact ×2, Award ×2, Speaker ×3, Addressee ×3, Competitor ×3, Injury ×3, Crime ×3, Team ×3, Origin ×3, Commodity ×3, Change ×3, Price ×3, Magnitude ×3, Event ×3, Source ×4, Occasion ×4, Winner ×4, Facility ×4, Reason ×4, Phenomenon ×4, Object ×4, Beneficiary ×5, Charge ×5, Product ×6, Duration ×6, Destination ×6, Opponent ×7, Vehicle ×7, Quantity ×7, Law ×7, Audience ×8, Patient ×8, Suspect ×8, Detainee ×8, Position ×8, Cause ×9.
Unseen in train, present in test, classifications (true_label): certainty: speculative ×1.
Thin support in test, classifications (true_label): 22 label(s) under 10 gold. certainty: speculative ×1, document_genre: advertisement ×1, risk_level: high ×1, topic: technology ×1, topic: education ×1, topic: agriculture ×1, topic: science ×1, document_genre: opinion ×2, document_genre: review ×2, language_register: technical ×2, topic: energy ×2, topic: world ×2, actionability: advisory ×3, topic: business ×3, formality: informal ×4, language_register: colloquial ×4, certainty: hedged ×5, topic: health ×5, topic: finance ×5, topic: environment ×5, topic: travel ×6, topic: entertainment ×6.

### Events

**train.** 3,851 instances in 794 records, 0 triggerless. Trigger gold 4,561. Argument gold 10,235. Arguments per instance, mean 2.66. Trigger length in whitespace tokens, mean 1.17, single-token share 86.8%.

#### train event types

| label | count | share |
| --- | --- | --- |
| Contact.Communicate | 1,168 | 25.03% |
| Conflict.Attack | 247 | 5.29% |
| Contact.Meet | 217 | 4.65% |
| Sport.Compete | 207 | 4.44% |
| Life.Die | 135 | 2.89% |
| Disaster.Accident | 120 | 2.57% |
| Justice.Arrest | 107 | 2.29% |
| Personnel.EndPosition | 96 | 2.06% |
| Personnel.StartPosition | 95 | 2.04% |
| Justice.Investigate | 78 | 1.67% |
| Life.Injure | 78 | 1.67% |
| Justice.TrialHearing | 58 | 1.24% |
| Justice.Charge | 57 | 1.22% |
| Movement.Transport | 53 | 1.14% |
| Business.LaunchProduct | 51 | 1.09% |
| Disaster.NaturalDisaster | 50 | 1.07% |
| Justice.Sentence | 30 | 0.64% |
| Movement.Travel | 24 | 0.51% |
| Justice.Sue | 22 | 0.47% |
| Sport.Score | 21 | 0.45% |
| Conflict.Demonstrate | 21 | 0.45% |
| Crime.Theft | 18 | 0.39% |
| Business.PriceIncrease | 16 | 0.34% |
| Movement.Arrive | 16 | 0.34% |
| Justice.Fine | 15 | 0.32% |
| Life.BeBorn | 15 | 0.32% |
| Weather.Forecast | 15 | 0.32% |
| Contact.Negotiate | 14 | 0.30% |
| Justice.Convict | 13 | 0.28% |
| Business.Agreement | 11 | 0.24% |
| Justice.Appeal | 11 | 0.24% |
| Justice.Seize | 11 | 0.24% |
| Media.Publish | 10 | 0.21% |
| Business.PriceChange | 10 | 0.21% |
| Life.Rescue | 10 | 0.21% |
| Justice.Release | 9 | 0.19% |
| Personnel.Award | 9 | 0.19% |
| Sport.Win | 9 | 0.19% |
| Movement.Depart | 8 | 0.17% |
| Government.Propose | 8 | 0.17% |
| Conflict.Threaten | 8 | 0.17% |
| Conflict.Blockade | 8 | 0.17% |
| Education.Examination | 8 | 0.17% |
| Military.Training | 8 | 0.17% |
| Contact.Publish | 7 | 0.15% |
| Award.Win | 7 | 0.15% |
| Transaction.TransferMoney | 7 | 0.15% |
| Medical.Procedure | 6 | 0.13% |
| Social.Festival | 6 | 0.13% |
| Government.Legislate | 6 | 0.13% |
| Government.Approve | 6 | 0.13% |
| Transaction.Sale | 6 | 0.13% |
| Agreement.Sign | 6 | 0.13% |
| Cultural.Festival | 6 | 0.13% |
| Contact.Request | 6 | 0.13% |
| Emergency.Rescue | 6 | 0.13% |
| Medical.Hospitalize | 6 | 0.13% |
| Transaction.Purchase | 6 | 0.13% |
| Military.Exercise | 6 | 0.13% |
| Political.Interference | 6 | 0.13% |
| Business.Found | 6 | 0.13% |
| Justice.Detain | 5 | 0.11% |
| Crime.Fraud | 5 | 0.11% |
| Government.Enact | 5 | 0.11% |
| Media.Broadcast | 5 | 0.11% |
| Disaster.Fire | 5 | 0.11% |
| Transaction.Transfer | 5 | 0.11% |
| Government.Vote | 5 | 0.11% |
| Performance.Concert | 5 | 0.11% |
| Competition.Win | 5 | 0.11% |
| Culture.Exhibition | 5 | 0.11% |
| Justice.Pardon | 5 | 0.11% |
| Justice.Legislate | 5 | 0.11% |
| Business.Manufacture | 5 | 0.11% |
| Organization.Establish | 5 | 0.11% |
| Justice.Search | 5 | 0.11% |
| Personnel.Transfer | 5 | 0.11% |
| Transaction.Payment | 5 | 0.11% |
| Infrastructure.Repair | 5 | 0.11% |
| Assessment.Rate | 5 | 0.11% |
| Business.MarketMove | 5 | 0.11% |
| Regulation.Prohibit | 5 | 0.11% |
| Infrastructure.Renovation | 5 | 0.11% |
| Contact.Demand | 4 | 0.09% |
| Emergency.Response | 4 | 0.09% |
| Business.Invest | 4 | 0.09% |
| Contact.Broadcast | 4 | 0.09% |
| Movement.Visit | 4 | 0.09% |
| Education.Training | 4 | 0.09% |
| Crime.Robbery | 4 | 0.09% |
| Conflict.Deploy | 4 | 0.09% |
| Personnel.Elect | 4 | 0.09% |
| Personnel.Nominate | 4 | 0.09% |
| Business.Divestment | 4 | 0.09% |
| Infrastructure.Open | 4 | 0.09% |
| Policy.Propose | 4 | 0.09% |
| Culture.Performance | 4 | 0.09% |
| Sport.Training | 4 | 0.09% |
| Business.Open | 4 | 0.09% |
| Contact.Deny | 4 | 0.09% |

803 further labels cover the remaining 1,189 (25.48%). The table keeps the most common labels until they cover 95%, and at most 100.

**val.** 491 instances in 100 records, 0 triggerless. Trigger gold 582. Argument gold 1,280. Arguments per instance, mean 2.61. Trigger length in whitespace tokens, mean 1.13, single-token share 89.7%.

#### val event types

| label | count | share |
| --- | --- | --- |
| Contact.Communicate | 148 | 24.92% |
| Conflict.Attack | 35 | 5.89% |
| Life.Die | 29 | 4.88% |
| Sport.Compete | 26 | 4.38% |
| Contact.Meet | 25 | 4.21% |
| Disaster.Accident | 17 | 2.86% |
| Life.Injure | 12 | 2.02% |
| Justice.Charge | 12 | 2.02% |
| Personnel.StartPosition | 11 | 1.85% |
| Justice.Investigate | 10 | 1.68% |
| Justice.Arrest | 9 | 1.52% |
| Business.LaunchProduct | 8 | 1.35% |
| Movement.Transport | 8 | 1.35% |
| Personnel.EndPosition | 8 | 1.35% |
| Contest.Award | 7 | 1.18% |
| Justice.Sue | 5 | 0.84% |
| Justice.TrialHearing | 5 | 0.84% |
| Disaster.NaturalDisaster | 4 | 0.67% |
| Justice.Seize | 4 | 0.67% |
| Ranking.Result | 4 | 0.67% |
| Personnel.Recruit | 4 | 0.67% |
| Residence.Live | 4 | 0.67% |
| Trip.Postpone | 3 | 0.51% |
| Justice.Sentence | 3 | 0.51% |
| Business.Rebrand | 3 | 0.51% |
| Agriculture.Harvest | 3 | 0.51% |
| Sport.Train | 3 | 0.51% |
| Movement.Depart | 3 | 0.51% |
| Award.Nomination | 3 | 0.51% |
| Business.Agreement | 3 | 0.51% |
| Military.Exercise | 3 | 0.51% |
| Sport.Score | 3 | 0.51% |
| Contact.Appeal | 3 | 0.51% |
| Environment.Cleanup | 3 | 0.51% |
| Military.Training | 3 | 0.51% |
| Justice.Fine | 2 | 0.34% |
| Organization.Transform | 2 | 0.34% |
| Government.Approve | 2 | 0.34% |
| Cultural.Festival | 2 | 0.34% |
| Arts.Performance | 2 | 0.34% |
| Sport.Draw | 2 | 0.34% |
| Sport.Win | 2 | 0.34% |
| Contact.Negotiate | 2 | 0.34% |
| Sport.Miss | 2 | 0.34% |
| Business.CompleteConstruction | 2 | 0.34% |
| Justice.Sanction | 2 | 0.34% |
| Competition.Contest | 2 | 0.34% |
| Movement.Relocation | 2 | 0.34% |
| Business.Growth | 2 | 0.34% |
| Business.Decline | 2 | 0.34% |
| Health.PathogenDetected | 2 | 0.34% |
| Health.Outbreak | 2 | 0.34% |
| Business.Transaction | 2 | 0.34% |
| Justice.Appeal | 2 | 0.34% |
| Justice.Convict | 2 | 0.34% |
| Justice.Pardon | 2 | 0.34% |
| Weather.Forecast | 2 | 0.34% |
| Business.DiscountCampaign | 2 | 0.34% |
| Transaction.Loss | 2 | 0.34% |
| Business.RateIncrease | 2 | 0.34% |
| Conflict.Defuse | 2 | 0.34% |
| Justice.IllegalAcquisition | 2 | 0.34% |
| Justice.Seizure | 2 | 0.34% |
| Crime.Robbery | 2 | 0.34% |
| Science.SetRecord | 2 | 0.34% |
| Inspection.Audit | 1 | 0.17% |
| Violation.Discover | 1 | 0.17% |
| Regulatory.Order | 1 | 0.17% |
| Government.Decree | 1 | 0.17% |
| Movement.Cancel | 1 | 0.17% |
| Government.Order | 1 | 0.17% |
| Facility.Construct | 1 | 0.17% |
| Organization.Open | 1 | 0.17% |
| Government.Plan | 1 | 0.17% |
| Policy.Change | 1 | 0.17% |
| Government.Propose | 1 | 0.17% |
| Military.Intervention | 1 | 0.17% |
| Military.Deploy | 1 | 0.17% |
| Political.Election | 1 | 0.17% |
| Political.Resolution | 1 | 0.17% |
| Business.Export | 1 | 0.17% |
| Movement.Visit | 1 | 0.17% |
| Government.Sign | 1 | 0.17% |
| Business.PriceChange | 1 | 0.17% |
| Justice.Wanted | 1 | 0.17% |
| Justice.Search | 1 | 0.17% |
| Justice.Transfer | 1 | 0.17% |
| Justice.OrderExamination | 1 | 0.17% |
| Justice.Detain | 1 | 0.17% |
| Education.PlanCourse | 1 | 0.17% |
| Business.Found | 1 | 0.17% |
| Business.ObtainLicense | 1 | 0.17% |
| Personnel.Nominate | 1 | 0.17% |
| Intelligence.Surveillance | 1 | 0.17% |
| Life.Recover | 1 | 0.17% |
| Competition.Vote | 1 | 0.17% |
| Ceremony.Tribute | 1 | 0.17% |
| Transaction.Order | 1 | 0.17% |
| Movement.Travel | 1 | 0.17% |
| Transaction.Receive | 1 | 0.17% |

65 further labels cover the remaining 65 (10.94%). The table keeps the most common labels until they cover 95%, and at most 100.

**test.** 485 instances in 101 records, 0 triggerless. Trigger gold 605. Argument gold 1,313. Arguments per instance, mean 2.71. Trigger length in whitespace tokens, mean 1.15, single-token share 88.5%.

#### test event types

| label | count | share |
| --- | --- | --- |
| Contact.Communicate | 179 | 29.11% |
| Conflict.Attack | 28 | 4.55% |
| Sport.Compete | 27 | 4.39% |
| Disaster.Accident | 22 | 3.58% |
| Life.Die | 20 | 3.25% |
| Life.Injure | 17 | 2.76% |
| Contact.Meet | 17 | 2.76% |
| Justice.Arrest | 15 | 2.44% |
| Personnel.EndPosition | 13 | 2.11% |
| Justice.Charge | 11 | 1.79% |
| Justice.Investigate | 9 | 1.46% |
| Personnel.StartPosition | 9 | 1.46% |
| Justice.Sentence | 8 | 1.30% |
| Business.LaunchProduct | 4 | 0.65% |
| Military.Exercise | 4 | 0.65% |
| Conflict.Demonstrate | 4 | 0.65% |
| Environment.TreePlanting | 4 | 0.65% |
| Business.SignContract | 3 | 0.49% |
| Transport.Closure | 3 | 0.49% |
| Military.Training | 3 | 0.49% |
| Sport.Score | 3 | 0.49% |
| Disaster.NaturalDisaster | 3 | 0.49% |
| Government.PassLaw | 3 | 0.49% |
| Business.PriceIncrease | 3 | 0.49% |
| Disease.Outbreak | 3 | 0.49% |
| Medical.Procedure | 3 | 0.49% |
| Production.Filming | 2 | 0.33% |
| Life.Hospitalize | 2 | 0.33% |
| Transaction.Transfer | 2 | 0.33% |
| Transaction.Spend | 2 | 0.33% |
| Military.Liberate | 2 | 0.33% |
| Movement.Transport | 2 | 0.33% |
| Government.PolicyChange | 2 | 0.33% |
| Contact.Protest | 2 | 0.33% |
| Government.AllocateFunds | 2 | 0.33% |
| Personnel.Nominate | 2 | 0.33% |
| Contact.Notify | 2 | 0.33% |
| Conflict.Invasion | 2 | 0.33% |
| Training.Demonstration | 2 | 0.33% |
| Disaster.Response | 2 | 0.33% |
| Military.EnterService | 2 | 0.33% |
| Business.ReportEarnings | 2 | 0.33% |
| Government.Oversight | 2 | 0.33% |
| Crime.MoneyLaundering | 2 | 0.33% |
| Arts.Performance | 2 | 0.33% |
| Investigation.Analyze | 2 | 0.33% |
| Transportation.Disruption | 2 | 0.33% |
| Crime.Conceal | 2 | 0.33% |
| Government.ExpandTerritory | 2 | 0.33% |
| Government.SupportProposal | 2 | 0.33% |
| Naming.Assign | 2 | 0.33% |
| Military.MissileLaunch | 2 | 0.33% |
| Organization.Found | 2 | 0.33% |
| Justice.Sue | 2 | 0.33% |
| Justice.Inspect | 2 | 0.33% |
| Disaster.Pollution | 2 | 0.33% |
| Justice.Pardon | 2 | 0.33% |
| Artifact.Install | 2 | 0.33% |
| Personnel.Award | 2 | 0.33% |
| Life.Marry | 2 | 0.33% |
| Exhibition.Display | 2 | 0.33% |
| Personnel.Elect | 2 | 0.33% |
| Business.Transfer | 2 | 0.33% |
| Military.Test | 1 | 0.16% |
| Military.Launch | 1 | 0.16% |
| Science.Develop | 1 | 0.16% |
| Government.Approve | 1 | 0.16% |
| Infrastructure.Build | 1 | 0.16% |
| Justice.TrialHearing | 1 | 0.16% |
| Business.SignAgreement | 1 | 0.16% |
| Business.Construct | 1 | 0.16% |
| Transaction.Deliver | 1 | 0.16% |
| Business.Plan | 1 | 0.16% |
| Military.Control | 1 | 0.16% |
| Conflict.Withdraw | 1 | 0.16% |
| Military.Advance | 1 | 0.16% |
| Conflict.Capture | 1 | 0.16% |
| Justice.Authorize | 1 | 0.16% |
| Justice.Fine | 1 | 0.16% |
| Social.Celebration | 1 | 0.16% |
| Organization.SuspendMembership | 1 | 0.16% |
| Business.AllocateBudget | 1 | 0.16% |
| Personnel.Recruit | 1 | 0.16% |
| Business.RevenueChange | 1 | 0.16% |
| Government.SignDecree | 1 | 0.16% |
| Government.Proclaim | 1 | 0.16% |
| Military.Develop | 1 | 0.16% |
| Government.PlanConstruction | 1 | 0.16% |
| Government.ProposeBudget | 1 | 0.16% |
| Movement.Travel | 1 | 0.16% |
| Security.Inspection | 1 | 0.16% |
| Sport.Substitution | 1 | 0.16% |
| Medical.Transfer | 1 | 0.16% |
| Government.DeclareEmergency | 1 | 0.16% |
| Weather.Forecast | 1 | 0.16% |
| Business.ApproveDeal | 1 | 0.16% |
| Business.Bankruptcy | 1 | 0.16% |
| Business.SuspendOperations | 1 | 0.16% |
| Justice.CourtOrder | 1 | 0.16% |
| Justice.Summon | 1 | 0.16% |

86 further labels cover the remaining 86 (13.98%). The table keeps the most common labels until they cover 95%, and at most 100.

### Argument inside a trigger

An argument is inside when it and a trigger of the same event both carry character offsets and the argument span is contained in the trigger span, edges included. An equal span counts as inside. A partial overlap, and a trigger contained in a longer argument, count as outside. String gold has no span, so it is unmeasured and stays out of the inside share. This is a span count, not an F1.

| split | inside | placed | inside share | equal | nested inside | trigger inside argument | partial overlap | disjoint | unmeasured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0 | 0 | n/a | 0 | 0 | 0 | 0 | 0 | 10,260 |
| val | 0 | 0 | n/a | 0 | 0 | 0 | 0 | 0 | 1,283 |
| test | 0 | 0 | n/a | 0 | 0 | 0 | 0 | 0 | 1,313 |

Equal and nested inside sum to inside. Trigger-inside-argument, partial overlap, and disjoint sum to outside.

### String occurrence

How many places a gold surface lands when placement is a lowercased whitespace-token run, which is what string gold does (`latent_all`). Mean 1.00 and a `share > 1` of 0% means every placed surface is unambiguous. Unplaced is the share of surfaces that land nowhere. Offset gold is placed at its span, so a repeat here is a repeated string, not an extra training target. Counted over every record.

| split | trigger mean occ | trigger share > 1 | argument mean occ | argument share > 1 | unplaced share | offset arguments | string arguments | offset triggers | string triggers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1.18 | 12.79% | 1.44 | 22.64% | 0.04% | 0 | 10,260 | 0 | 4,667 |
| val | 1.13 | 10.94% | 1.41 | 20.83% | 0.05% | 0 | 1,283 | 0 | 594 |
| test | 1.17 | 12.20% | 1.37 | 19.05% | 0.05% | 0 | 1,313 | 0 | 615 |

### Event identity

The multi-trigger share is events whose trigger list has more than one surface. A same-type pair that shares an argument text is an upper bound on one real event split into two records: two real events can share a participant. Nested means one argument set contains the other. Identical means the sets are equal.

| split | events | share > 1 trigger | same-type pairs | share an argument | share role + argument | nested | identical | docs with a shared argument |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 3,851 | 15.27% | 1,545 | 15.34% | 14.30% | 1.49% | 0.45% | 16.88% |
| val | 491 | 14.26% | 219 | 9.13% | 8.22% | 2.74% | 0.46% | 13.00% |
| test | 485 | 18.97% | 171 | 9.36% | 9.36% | 1.75% | 0.58% | 14.85% |

### Coreference

**Mention clusters.** `coref_clusters` on the record: a list of mentions `{text, start, end}`. A pair is two mentions in the same cluster. A pronoun is a mention whose text is in the inference pronoun list.

| split | docs | clusters | mentions | multi-mention | singletons | mention pairs | pronoun mentions | pronoun share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 799 | 18,829 | 30,218 | 4,796 | 14,033 | 37,605 | 1 | 0.00% |
| val | 100 | 2,266 | 3,695 | 594 | 1,672 | 4,788 | 0 | 0.00% |
| test | 101 | 2,364 | 3,699 | 584 | 1,780 | 3,524 | 0 | 0.00% |

**Trigger coref.** A positive pair is two triggers listed on the same event. That is what TriggerLink trains as the same event. A same-type pair drawn from two events is a gold hard negative: different events. False triggers that are not in the gold are not in this count.

| split | events with > 1 trigger | positive pairs | same-type pairs across events |
| --- | --- | --- | --- |
| train | 588 | 1,111 | 1,793 |
| val | 70 | 162 | 232 |
| test | 92 | 186 | 220 |

**Argument coref.** The string rule is `expand_argument_coreferents`: an argument surface that sits in exactly one cluster gains that cluster's other mentions, and a surface that sits in two clusters is skipped. The span rule matches the argument's offsets to one cluster. It still counts a pronoun whose surface is shared by two clusters.

| split | mentions the string rule adds | arguments skipped, 2+ clusters | arguments in one multi-mention cluster | other mentions of that cluster | argument spans in 2+ clusters |
| --- | --- | --- | --- | --- | --- |
| train | 15,105 | 152 | 0 | 0 | 0 |
| val | 1,816 | 11 | 0 | 0 | 0 |
| test | 1,604 | 13 | 0 | 0 | 0 |

### Entities

#### train

| label | count | share |
| --- | --- | --- |
| person | 3,372 | 14.01% |
| organization | 3,344 | 13.90% |
| location | 2,578 | 10.71% |
| geopolitical entity | 2,105 | 8.75% |
| date | 2,095 | 8.71% |
| cardinal | 1,983 | 8.24% |
| job title | 1,721 | 7.15% |
| facility | 968 | 4.02% |
| occupation | 939 | 3.90% |
| media outlet | 846 | 3.52% |
| time | 586 | 2.44% |
| money | 455 | 1.89% |
| company | 419 | 1.74% |
| product | 171 | 0.71% |
| geopolitical_entity | 163 | 0.68% |
| job_title | 157 | 0.65% |
| age | 151 | 0.63% |
| competition | 125 | 0.52% |
| group | 115 | 0.48% |
| event | 109 | 0.45% |
| measurement | 77 | 0.32% |
| media_outlet | 76 | 0.32% |
| law | 69 | 0.29% |
| film | 64 | 0.27% |
| ordinal | 53 | 0.22% |
| nationality | 53 | 0.22% |
| vehicle | 52 | 0.22% |
| award | 45 | 0.19% |

194 further labels cover the remaining 1,173 (4.87%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| organization | 436 | 14.47% |
| person | 374 | 12.41% |
| location | 364 | 12.08% |
| geopolitical entity | 332 | 11.02% |
| cardinal | 284 | 9.42% |
| job title | 235 | 7.80% |
| date | 196 | 6.50% |
| facility | 121 | 4.01% |
| occupation | 119 | 3.95% |
| media outlet | 93 | 3.09% |
| time | 92 | 3.05% |
| company | 57 | 1.89% |
| money | 32 | 1.06% |
| weapon | 26 | 0.86% |
| age | 19 | 0.63% |
| vehicle | 16 | 0.53% |
| competition | 13 | 0.43% |
| product | 12 | 0.40% |
| group | 10 | 0.33% |
| document | 10 | 0.33% |
| event | 9 | 0.30% |
| team | 7 | 0.23% |
| animal | 7 | 0.23% |

54 further labels cover the remaining 150 (4.98%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| organization | 457 | 14.69% |
| person | 411 | 13.22% |
| location | 390 | 12.54% |
| date | 286 | 9.20% |
| geopolitical entity | 253 | 8.14% |
| job title | 239 | 7.68% |
| cardinal | 234 | 7.52% |
| occupation | 128 | 4.12% |
| facility | 115 | 3.70% |
| media outlet | 111 | 3.57% |
| time | 69 | 2.22% |
| money | 67 | 2.15% |
| company | 65 | 2.09% |
| event | 23 | 0.74% |
| vehicle | 16 | 0.51% |
| product | 14 | 0.45% |
| weapon | 14 | 0.45% |
| work | 14 | 0.45% |
| competition | 13 | 0.42% |
| sport | 11 | 0.35% |
| geopolitical_entity | 11 | 0.35% |
| document | 10 | 0.32% |
| age | 9 | 0.29% |

45 further labels cover the remaining 150 (4.82%). The table keeps the most common labels until they cover 95%, and at most 100.

### Relations

#### train

| label | count | share |
| --- | --- | --- |
| located_in | 936 | 18.66% |
| affiliated_with | 578 | 11.52% |
| leader_of | 513 | 10.23% |
| works_for | 502 | 10.01% |
| member_of | 412 | 8.21% |
| part_of | 383 | 7.64% |
| operates_in | 193 | 3.85% |
| participated_in | 166 | 3.31% |
| has_title | 141 | 2.81% |
| holds_position | 118 | 2.35% |
| based_in | 57 | 1.14% |
| holds_title | 57 | 1.14% |
| has_occupation | 48 | 0.96% |
| colleague_of | 39 | 0.78% |
| nominated_for | 34 | 0.68% |
| reported_by | 29 | 0.58% |
| winner_of | 18 | 0.36% |
| directed_by | 17 | 0.34% |
| born_in | 16 | 0.32% |
| spouse_of | 16 | 0.32% |
| qualified_for | 16 | 0.32% |
| represents | 15 | 0.30% |
| employer_of | 14 | 0.28% |
| has_nationality | 14 | 0.28% |
| parent_of | 13 | 0.26% |
| same_as | 12 | 0.24% |
| author_of | 10 | 0.20% |
| featured_in | 10 | 0.20% |
| abbreviation_of | 9 | 0.18% |
| quoted_by | 8 | 0.16% |
| plays_against | 8 | 0.16% |
| citizen_of | 7 | 0.14% |
| published_by | 7 | 0.14% |
| published_on | 7 | 0.14% |
| family_of | 7 | 0.14% |
| developed_by | 7 | 0.14% |
| owned_by | 7 | 0.14% |
| named_after | 7 | 0.14% |
| child_of | 7 | 0.14% |
| nationality_of | 7 | 0.14% |
| organized_by | 7 | 0.14% |
| reports_on | 6 | 0.12% |
| cites | 6 | 0.12% |
| held_position | 6 | 0.12% |
| uses_data_from | 6 | 0.12% |
| portrayed_by | 6 | 0.12% |
| co_owner_of | 6 | 0.12% |
| received_offer_from | 6 | 0.12% |
| partner_of | 5 | 0.10% |
| owns | 5 | 0.10% |
| communicated_with | 5 | 0.10% |
| organizer_of | 5 | 0.10% |
| coached_by | 5 | 0.10% |
| resident_of | 5 | 0.10% |
| associated_with | 5 | 0.10% |
| has_age | 5 | 0.10% |
| competitor_of | 5 | 0.10% |
| known_as | 5 | 0.10% |
| alias_of | 5 | 0.10% |
| holds_office | 5 | 0.10% |
| leases_from | 5 | 0.10% |
| origin_country | 5 | 0.10% |
| visited | 4 | 0.08% |
| has_job_title | 4 | 0.08% |
| created_by | 4 | 0.08% |
| owner_of | 4 | 0.08% |
| from_country | 4 | 0.08% |
| lives_in | 4 | 0.08% |
| departed_from | 4 | 0.08% |
| works_as | 4 | 0.08% |
| also_known_as | 4 | 0.08% |
| appointed_by | 4 | 0.08% |
| interested_in | 4 | 0.08% |
| created_costumes_for | 4 | 0.08% |
| has_minimum_wage | 4 | 0.08% |
| manufactured_by | 4 | 0.08% |
| addressed_to | 4 | 0.08% |
| director_of | 4 | 0.08% |
| contains | 4 | 0.08% |
| founded_by | 4 | 0.08% |
| composed_of | 3 | 0.06% |
| headquartered_in | 3 | 0.06% |
| appeared_on | 3 | 0.06% |
| published_in | 3 | 0.06% |
| interviewed_by | 3 | 0.06% |
| broadcast_by | 3 | 0.06% |
| spoke_to | 3 | 0.06% |
| occupation_of | 3 | 0.06% |
| traveled_to | 3 | 0.06% |
| former_leader_of | 3 | 0.06% |
| selected_for | 3 | 0.06% |
| educated_at | 3 | 0.06% |
| outranked_by | 3 | 0.06% |
| played_in | 3 | 0.06% |
| won_award | 3 | 0.06% |
| originates_from | 3 | 0.06% |
| dedicated_to | 3 | 0.06% |
| banned_in | 3 | 0.06% |
| communicated_to | 3 | 0.06% |
| formerly_co_owner_of | 3 | 0.06% |

234 further labels cover the remaining 300 (5.98%). The table keeps the most common labels until they cover 95%, and at most 100.

#### val

| label | count | share |
| --- | --- | --- |
| located_in | 139 | 21.99% |
| affiliated_with | 74 | 11.71% |
| leader_of | 61 | 9.65% |
| works_for | 58 | 9.18% |
| part_of | 53 | 8.39% |
| member_of | 33 | 5.22% |
| operates_in | 30 | 4.75% |
| participated_in | 27 | 4.27% |
| has_title | 16 | 2.53% |
| holds_position | 12 | 1.90% |
| colleague_of | 12 | 1.90% |
| holds_title | 12 | 1.90% |
| ranked_at | 9 | 1.42% |
| owned_by | 8 | 1.27% |
| based_in | 8 | 1.27% |
| named_after | 6 | 0.95% |
| employer_of | 4 | 0.63% |
| same_as | 3 | 0.47% |
| reported_by | 3 | 0.47% |
| alias_of | 3 | 0.47% |
| represents | 3 | 0.47% |
| lived_in | 3 | 0.47% |
| operates | 2 | 0.32% |
| citizen_of | 2 | 0.32% |
| reported_to | 2 | 0.32% |
| nominated_for | 2 | 0.32% |
| nominated_in | 2 | 0.32% |
| works_as | 2 | 0.32% |
| neighbor_of | 2 | 0.32% |
| parent_of | 2 | 0.32% |
| competes_against | 2 | 0.32% |
| seized_by | 2 | 0.32% |
| arrived_at | 1 | 0.16% |
| departed_from | 1 | 0.16% |
| born_in | 1 | 0.16% |
| has_nationality | 1 | 0.16% |

31 further labels cover the remaining 31 (4.91%). The table keeps the most common labels until they cover 95%, and at most 100.

#### test

| label | count | share |
| --- | --- | --- |
| located_in | 134 | 21.97% |
| works_for | 65 | 10.66% |
| leader_of | 64 | 10.49% |
| affiliated_with | 62 | 10.16% |
| part_of | 54 | 8.85% |
| member_of | 46 | 7.54% |
| has_title | 25 | 4.10% |
| operates_in | 24 | 3.93% |
| participated_in | 17 | 2.79% |
| holds_position | 10 | 1.64% |
| colleague_of | 9 | 1.48% |
| holds_title | 7 | 1.15% |
| based_in | 6 | 0.98% |
| created_by | 6 | 0.98% |
| has_occupation | 5 | 0.82% |
| represents | 5 | 0.82% |
| portrays | 4 | 0.66% |
| alias_of | 3 | 0.49% |
| reported_by | 3 | 0.49% |
| signed | 2 | 0.33% |
| quoted_by | 2 | 0.33% |
| traded_on | 2 | 0.33% |
| produced_by | 2 | 0.33% |
| guest_at | 2 | 0.33% |
| awarded | 2 | 0.33% |
| spouse_of | 2 | 0.33% |
| operates | 1 | 0.16% |
| investor_of | 1 | 0.16% |
| supported_by | 1 | 0.16% |
| interviewed_by | 1 | 0.16% |
| spoke_to | 1 | 0.16% |
| must_approve | 1 | 0.16% |
| funds | 1 | 0.16% |
| competed_in | 1 | 0.16% |
| from_country | 1 | 0.16% |
| suspended_by | 1 | 0.16% |
| child_of | 1 | 0.16% |
| cites | 1 | 0.16% |
| nominated_for | 1 | 0.16% |
| built_for | 1 | 0.16% |
| designated_as | 1 | 0.16% |
| designated_by | 1 | 0.16% |
| banned_in | 1 | 0.16% |

30 further labels cover the remaining 30 (4.92%). The table keeps the most common labels until they cover 95%, and at most 100.

### Classifications

**train, actionability.** Majority class 92.8% of 797 answers. The marginal is `true_label`, not the menu.

#### train actionability

| label | count | share |
| --- | --- | --- |
| informational | 740 | 92.85% |
| advisory | 52 | 6.52% |

1 further labels cover the remaining 5 (0.63%). The table keeps the most common labels until they cover 95%, and at most 100.

**train, audience.** Majority class 100.0% of 797 answers. The marginal is `true_label`, not the menu.

#### train audience

| label | count | share |
| --- | --- | --- |
| general public | 797 | 100.00% |

**train, certainty.** Majority class 90.2% of 797 answers. The marginal is `true_label`, not the menu.

#### train certainty

| label | count | share |
| --- | --- | --- |
| asserted | 719 | 90.21% |
| hedged | 78 | 9.79% |

**train, document_genre.** Majority class 94.9% of 797 answers. The marginal is `true_label`, not the menu.

#### train document_genre

| label | count | share |
| --- | --- | --- |
| news report | 756 | 94.86% |
| opinion | 26 | 3.26% |

3 further labels cover the remaining 15 (1.88%). The table keeps the most common labels until they cover 95%, and at most 100.

**train, formality.** Majority class 93.7% of 797 answers. The marginal is `true_label`, not the menu.

#### train formality

| label | count | share |
| --- | --- | --- |
| formal | 747 | 93.73% |
| informal | 50 | 6.27% |

**train, language_register.** Majority class 93.5% of 797 answers. The marginal is `true_label`, not the menu.

#### train language_register

| label | count | share |
| --- | --- | --- |
| plain | 745 | 93.48% |
| colloquial | 44 | 5.52% |

2 further labels cover the remaining 8 (1.00%). The table keeps the most common labels until they cover 95%, and at most 100.

**train, risk_level.** Majority class 42.3% of 796 answers. The marginal is `true_label`, not the menu.

#### train risk_level

| label | count | share |
| --- | --- | --- |
| none | 337 | 42.34% |
| low | 285 | 35.80% |
| moderate | 155 | 19.47% |

1 further labels cover the remaining 19 (2.39%). The table keeps the most common labels until they cover 95%, and at most 100.

**train, sentiment.** Majority class 42.2% of 797 answers. The marginal is `true_label`, not the menu.

#### train sentiment

| label | count | share |
| --- | --- | --- |
| negative | 336 | 42.16% |
| neutral | 301 | 37.77% |
| positive | 160 | 20.08% |

**train, subjectivity.** Majority class 85.4% of 797 answers. The marginal is `true_label`, not the menu.

#### train subjectivity

| label | count | share |
| --- | --- | --- |
| objective | 681 | 85.45% |
| subjective | 116 | 14.55% |

**train, temporal_orientation.** Majority class 45.2% of 797 answers. The marginal is `true_label`, not the menu.

#### train temporal_orientation

| label | count | share |
| --- | --- | --- |
| past | 360 | 45.17% |
| present | 296 | 37.14% |
| future | 138 | 17.31% |

1 further labels cover the remaining 3 (0.38%). The table keeps the most common labels until they cover 95%, and at most 100.

**train, topic.** Majority class 28.9% of 797 answers. The marginal is `true_label`, not the menu.

#### train topic

| label | count | share |
| --- | --- | --- |
| politics | 230 | 28.86% |
| sports | 117 | 14.68% |
| legal | 98 | 12.30% |
| entertainment | 54 | 6.78% |
| defense | 53 | 6.65% |
| health | 38 | 4.77% |
| business | 34 | 4.27% |
| travel | 30 | 3.76% |
| environment | 28 | 3.51% |
| finance | 28 | 3.51% |
| energy | 22 | 2.76% |
| education | 20 | 2.51% |
| world | 18 | 2.26% |

3 further labels cover the remaining 27 (3.39%). The table keeps the most common labels until they cover 95%, and at most 100.

**train, urgency.** Majority class 90.0% of 797 answers. The marginal is `true_label`, not the menu.

#### train urgency

| label | count | share |
| --- | --- | --- |
| routine | 717 | 89.96% |
| elevated | 73 | 9.16% |

1 further labels cover the remaining 7 (0.88%). The table keeps the most common labels until they cover 95%, and at most 100.

**val, actionability.** Majority class 94.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val actionability

| label | count | share |
| --- | --- | --- |
| informational | 94 | 94.00% |
| advisory | 5 | 5.00% |

1 further labels cover the remaining 1 (1.00%). The table keeps the most common labels until they cover 95%, and at most 100.

**val, audience.** Majority class 100.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val audience

| label | count | share |
| --- | --- | --- |
| general public | 100 | 100.00% |

**val, certainty.** Majority class 94.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val certainty

| label | count | share |
| --- | --- | --- |
| asserted | 94 | 94.00% |
| hedged | 6 | 6.00% |

**val, document_genre.** Majority class 96.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val document_genre

| label | count | share |
| --- | --- | --- |
| news report | 96 | 96.00% |

3 further labels cover the remaining 4 (4.00%). The table keeps the most common labels until they cover 95%, and at most 100.

**val, formality.** Majority class 93.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val formality

| label | count | share |
| --- | --- | --- |
| formal | 93 | 93.00% |
| informal | 7 | 7.00% |

**val, language_register.** Majority class 93.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val language_register

| label | count | share |
| --- | --- | --- |
| plain | 93 | 93.00% |
| colloquial | 7 | 7.00% |

**val, risk_level.** Majority class 44.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val risk_level

| label | count | share |
| --- | --- | --- |
| none | 44 | 44.00% |
| low | 30 | 30.00% |
| moderate | 22 | 22.00% |

1 further labels cover the remaining 4 (4.00%). The table keeps the most common labels until they cover 95%, and at most 100.

**val, sentiment.** Majority class 47.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val sentiment

| label | count | share |
| --- | --- | --- |
| negative | 47 | 47.00% |
| neutral | 34 | 34.00% |
| positive | 19 | 19.00% |

**val, subjectivity.** Majority class 86.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val subjectivity

| label | count | share |
| --- | --- | --- |
| objective | 86 | 86.00% |
| subjective | 14 | 14.00% |

**val, temporal_orientation.** Majority class 50.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val temporal_orientation

| label | count | share |
| --- | --- | --- |
| past | 50 | 50.00% |
| present | 37 | 37.00% |
| future | 13 | 13.00% |

**val, topic.** Majority class 29.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val topic

| label | count | share |
| --- | --- | --- |
| politics | 29 | 29.00% |
| sports | 16 | 16.00% |
| legal | 13 | 13.00% |
| defense | 10 | 10.00% |
| health | 7 | 7.00% |
| business | 6 | 6.00% |
| world | 4 | 4.00% |
| entertainment | 4 | 4.00% |
| travel | 2 | 2.00% |
| education | 2 | 2.00% |
| environment | 2 | 2.00% |

4 further labels cover the remaining 5 (5.00%). The table keeps the most common labels until they cover 95%, and at most 100.

**val, urgency.** Majority class 86.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val urgency

| label | count | share |
| --- | --- | --- |
| routine | 86 | 86.00% |
| elevated | 12 | 12.00% |

1 further labels cover the remaining 2 (2.00%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, actionability.** Majority class 97.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test actionability

| label | count | share |
| --- | --- | --- |
| informational | 98 | 97.03% |

1 further labels cover the remaining 3 (2.97%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, audience.** Majority class 100.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test audience

| label | count | share |
| --- | --- | --- |
| general public | 101 | 100.00% |

**test, certainty.** Majority class 94.1% of 101 answers. The marginal is `true_label`, not the menu.

#### test certainty

| label | count | share |
| --- | --- | --- |
| asserted | 95 | 94.06% |
| hedged | 5 | 4.95% |

1 further labels cover the remaining 1 (0.99%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, document_genre.** Majority class 95.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test document_genre

| label | count | share |
| --- | --- | --- |
| news report | 96 | 95.05% |

3 further labels cover the remaining 5 (4.95%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, formality.** Majority class 96.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test formality

| label | count | share |
| --- | --- | --- |
| formal | 97 | 96.04% |

1 further labels cover the remaining 4 (3.96%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, language_register.** Majority class 94.1% of 101 answers. The marginal is `true_label`, not the menu.

#### test language_register

| label | count | share |
| --- | --- | --- |
| plain | 95 | 94.06% |
| colloquial | 4 | 3.96% |

1 further labels cover the remaining 2 (1.98%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, risk_level.** Majority class 47.5% of 101 answers. The marginal is `true_label`, not the menu.

#### test risk_level

| label | count | share |
| --- | --- | --- |
| none | 48 | 47.52% |
| low | 33 | 32.67% |
| moderate | 19 | 18.81% |

1 further labels cover the remaining 1 (0.99%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, sentiment.** Majority class 44.6% of 101 answers. The marginal is `true_label`, not the menu.

#### test sentiment

| label | count | share |
| --- | --- | --- |
| neutral | 45 | 44.55% |
| negative | 39 | 38.61% |
| positive | 17 | 16.83% |

**test, subjectivity.** Majority class 87.1% of 101 answers. The marginal is `true_label`, not the menu.

#### test subjectivity

| label | count | share |
| --- | --- | --- |
| objective | 88 | 87.13% |
| subjective | 13 | 12.87% |

**test, temporal_orientation.** Majority class 47.5% of 101 answers. The marginal is `true_label`, not the menu.

#### test temporal_orientation

| label | count | share |
| --- | --- | --- |
| past | 48 | 47.52% |
| present | 35 | 34.65% |
| future | 18 | 17.82% |

**test, topic.** Majority class 25.7% of 101 answers. The marginal is `true_label`, not the menu.

#### test topic

| label | count | share |
| --- | --- | --- |
| politics | 26 | 25.74% |
| sports | 15 | 14.85% |
| legal | 12 | 11.88% |
| defense | 10 | 9.90% |
| travel | 6 | 5.94% |
| entertainment | 6 | 5.94% |
| health | 5 | 4.95% |
| finance | 5 | 4.95% |
| environment | 5 | 4.95% |
| business | 3 | 2.97% |
| energy | 2 | 1.98% |
| world | 2 | 1.98% |

4 further labels cover the remaining 4 (3.96%). The table keeps the most common labels until they cover 95%, and at most 100.

**test, urgency.** Majority class 88.1% of 101 answers. The marginal is `true_label`, not the menu.

#### test urgency

| label | count | share |
| --- | --- | --- |
| routine | 89 | 88.12% |
| elevated | 12 | 11.88% |

### Structures

**train.**

| record type | field | count | coverage of records |
| --- | --- | --- | --- |
| person_profile | name | 902 | 97.62% |
| person_profile | title | 419 | 45.35% |
| person_profile | organization | 204 | 22.08% |
| person_profile | job_title | 165 | 17.86% |
| person_profile | role | 151 | 16.34% |
| person_profile | occupation | 93 | 10.06% |
| person_profile | affiliation | 66 | 7.14% |
| person_profile | age | 65 | 7.03% |
| person_profile | position | 46 | 4.98% |
| person_profile | country | 37 | 4.00% |
| person_profile | origin | 30 | 3.25% |
| person_profile | employer | 23 | 2.49% |
| person_profile | status | 22 | 2.38% |
| person_profile | description | 19 | 2.06% |
| person_profile | nationality | 18 | 1.95% |
| person_profile | residence | 17 | 1.84% |
| person_profile | club | 17 | 1.84% |
| person_profile | location | 16 | 1.73% |
| person_profile | place | 14 | 1.52% |
| person_profile | birth_year | 11 | 1.19% |
| person_profile | region | 10 | 1.08% |
| person_profile | team | 9 | 0.97% |
| person_profile | party | 9 | 0.97% |
| person_profile | birth_place | 8 | 0.87% |
| person_profile | outlet | 8 | 0.87% |
| person_profile | rank | 8 | 0.87% |
| person_profile | spouse | 7 | 0.76% |
| person_profile | descriptor | 7 | 0.76% |
| person_profile | relation | 7 | 0.76% |
| person_profile | achievement | 6 | 0.65% |
| person_profile | alias | 6 | 0.65% |
| person_profile | citizenship | 5 | 0.54% |
| person_profile | workplace | 5 | 0.54% |
| person_profile | body | 5 | 0.54% |
| person_profile | honor | 5 | 0.54% |
| person_profile | birth_date | 5 | 0.54% |
| person_profile | birth | 4 | 0.43% |
| person_profile | unit | 4 | 0.43% |
| person_profile | former_title | 4 | 0.43% |
| person_profile | former_role | 4 | 0.43% |
| person_profile | condition | 4 | 0.43% |
| person_profile | previous_position | 4 | 0.43% |
| person_profile | tenure | 3 | 0.32% |
| person_profile | award | 3 | 0.32% |
| person_profile | district | 3 | 0.32% |
| person_profile | outcome | 3 | 0.32% |
| person_profile | education | 3 | 0.32% |
| person_profile | period | 3 | 0.32% |
| person_profile | principal | 3 | 0.32% |
| person_profile | venue | 3 | 0.32% |
| person_profile | birthplace | 2 | 0.22% |
| person_profile | years | 2 | 0.22% |
| person_profile | former_club | 2 | 0.22% |
| person_profile | membership | 2 | 0.22% |
| person_profile | alternate_name | 2 | 0.22% |
| person_profile | result | 2 | 0.22% |
| person_profile | tenure_start | 2 | 0.22% |
| person_profile | office | 2 | 0.22% |
| person_profile | diagnosis | 2 | 0.22% |
| person_profile | full_name | 2 | 0.22% |
| person_profile | age_at_death | 2 | 0.22% |
| person_profile | current_post | 2 | 0.22% |
| person_profile | related_person | 2 | 0.22% |
| person_profile | national_team | 2 | 0.22% |
| person_profile | tanks_destroyed | 2 | 0.22% |
| person_profile | weight_class | 2 | 0.22% |
| person_profile | appearance | 2 | 0.22% |
| person_profile | clothing | 2 | 0.22% |
| person_profile | prior_role | 2 | 0.22% |
| person_profile | year | 2 | 0.22% |
| person_profile | also_known_as | 2 | 0.22% |
| person_profile | kinship | 2 | 0.22% |
| person_profile | mother | 2 | 0.22% |
| person_profile | child | 2 | 0.22% |
| person_profile | death_place | 2 | 0.22% |
| person_profile | trust_rating | 2 | 0.22% |
| person_profile | former_office | 2 | 0.22% |
| person_profile | nickname | 2 | 0.22% |
| person_profile | prior_club | 2 | 0.22% |
| person_profile | death_date | 2 | 0.22% |
| person_profile | start | 2 | 0.22% |
| person_profile | detention_place | 1 | 0.11% |
| person_profile | group | 1 | 0.11% |
| person_profile | election_date | 1 | 0.11% |
| person_profile | known_for | 1 | 0.11% |
| person_profile | previous_title | 1 | 0.11% |
| person_profile | license | 1 | 0.11% |
| person_profile | discipline | 1 | 0.11% |
| person_profile | agent | 1 | 0.11% |
| person_profile | current_club | 1 | 0.11% |
| person_profile | former_employer | 1 | 0.11% |
| person_profile | previous_employer | 1 | 0.11% |
| person_profile | occupation_2 | 1 | 0.11% |
| person_profile | former_post | 1 | 0.11% |
| person_profile | known_as | 1 | 0.11% |
| person_profile | ancestry | 1 | 0.11% |
| person_profile | past_role | 1 | 0.11% |
| person_profile | origin_city | 1 | 0.11% |
| person_profile | record | 1 | 0.11% |
| person_profile | grade | 1 | 0.11% |
| person_profile | 112 further fields |  |  |
| person_profile | record_metadata | none |  |
| 510 further record types |  |  |  |

**val.**

| record type | field | count | coverage of records |
| --- | --- | --- | --- |
| person_profile | name | 124 | 99.20% |
| person_profile | title | 57 | 45.60% |
| person_profile | role | 21 | 16.80% |
| person_profile | organization | 15 | 12.00% |
| person_profile | job_title | 13 | 10.40% |
| person_profile | employer | 12 | 9.60% |
| person_profile | affiliation | 10 | 8.00% |
| person_profile | position | 10 | 8.00% |
| person_profile | origin | 6 | 4.80% |
| person_profile | place | 6 | 4.80% |
| person_profile | occupation | 5 | 4.00% |
| person_profile | nomination | 5 | 4.00% |
| person_profile | age | 4 | 3.20% |
| person_profile | former_club | 4 | 3.20% |
| person_profile | score | 3 | 2.40% |
| person_profile | roles | 3 | 2.40% |
| person_profile | region | 3 | 2.40% |
| person_profile | team | 3 | 2.40% |
| person_profile | location | 2 | 1.60% |
| person_profile | citizenship | 2 | 1.60% |
| person_profile | nationality | 2 | 1.60% |
| person_profile | death_date | 2 | 1.60% |
| person_profile | prior_position | 2 | 1.60% |
| person_profile | club | 2 | 1.60% |
| person_profile | country | 2 | 1.60% |
| person_profile | status | 2 | 1.60% |
| person_profile | direction | 1 | 0.80% |
| person_profile | age_group | 1 | 0.80% |
| person_profile | oath_date | 1 | 0.80% |
| person_profile | oath_place | 1 | 0.80% |
| person_profile | term_end | 1 | 0.80% |
| person_profile | descriptor | 1 | 0.80% |
| person_profile | branch | 1 | 0.80% |
| person_profile | posting | 1 | 0.80% |
| person_profile | cause_of_death | 1 | 0.80% |
| person_profile | target_club | 1 | 0.80% |
| person_profile | city | 1 | 0.80% |
| person_profile | party | 1 | 0.80% |
| person_profile | start | 1 | 0.80% |
| person_profile | prior_start | 1 | 0.80% |
| person_profile | platform | 1 | 0.80% |
| person_profile | followers | 1 | 0.80% |
| person_profile | restriction | 1 | 0.80% |
| person_profile | compensation | 1 | 0.80% |
| person_profile | government_role | 1 | 0.80% |
| person_profile | action | 1 | 0.80% |
| person_profile | prior_role | 1 | 0.80% |
| person_profile | tenure | 1 | 0.80% |
| person_profile | condition | 1 | 0.80% |
| person_profile | activity_place | 1 | 0.80% |
| person_profile | result | 1 | 0.80% |
| person_profile | years | 1 | 0.80% |
| person_profile | new_club | 1 | 0.80% |
| person_profile | former_role | 1 | 0.80% |
| person_profile | award | 1 | 0.80% |
| person_profile | competition | 1 | 0.80% |
| person_profile | stats | 1 | 0.80% |
| person_profile | alias | 1 | 0.80% |
| person_profile | pets | 1 | 0.80% |
| person_profile | kinship | 1 | 0.80% |
| person_profile | spoke_to | 1 | 0.80% |
| person_profile | description | 1 | 0.80% |
| person_profile | medium | 1 | 0.80% |
| person_profile | record_metadata | none |  |
| incident_report | place | 22 | 44.00% |
| incident_report | time | 17 | 34.00% |
| incident_report | location | 15 | 30.00% |
| incident_report | victim | 12 | 24.00% |
| incident_report | date | 10 | 20.00% |
| incident_report | facility | 7 | 14.00% |
| incident_report | incident | 6 | 12.00% |
| incident_report | fatalities | 5 | 10.00% |
| incident_report | outcome | 5 | 10.00% |
| incident_report | activity | 5 | 10.00% |
| incident_report | status | 4 | 8.00% |
| incident_report | region | 3 | 6.00% |
| incident_report | vehicle | 3 | 6.00% |
| incident_report | suspect | 3 | 6.00% |
| incident_report | action | 3 | 6.00% |
| incident_report | subject | 3 | 6.00% |
| incident_report | site | 3 | 6.00% |
| incident_report | cause | 3 | 6.00% |
| incident_report | person | 3 | 6.00% |
| incident_report | agent | 3 | 6.00% |
| incident_report | target | 3 | 6.00% |
| incident_report | other_vehicle | 2 | 4.00% |
| incident_report | vehicles | 2 | 4.00% |
| incident_report | agency | 2 | 4.00% |
| incident_report | event | 2 | 4.00% |
| incident_report | period | 2 | 4.00% |
| incident_report | victims | 2 | 4.00% |
| incident_report | source | 2 | 4.00% |
| incident_report | affected | 2 | 4.00% |
| incident_report | cases | 2 | 4.00% |
| incident_report | street | 2 | 4.00% |
| incident_report | duration | 2 | 4.00% |
| incident_report | perpetrator | 2 | 4.00% |
| incident_report | device | 2 | 4.00% |
| incident_report | yield | 2 | 4.00% |
| incident_report | age | 2 | 4.00% |
| incident_report | 65 further fields |  |  |
| incident_report | record_metadata | none |  |
| 75 further record types |  |  |  |

**test.**

| record type | field | count | coverage of records |
| --- | --- | --- | --- |
| person_profile | name | 126 | 97.67% |
| person_profile | title | 56 | 43.41% |
| person_profile | organization | 30 | 23.26% |
| person_profile | job_title | 27 | 20.93% |
| person_profile | role | 17 | 13.18% |
| person_profile | occupation | 13 | 10.08% |
| person_profile | affiliation | 10 | 7.75% |
| person_profile | position | 8 | 6.20% |
| person_profile | region | 5 | 3.88% |
| person_profile | location | 5 | 3.88% |
| person_profile | age | 5 | 3.88% |
| person_profile | birth | 3 | 2.33% |
| person_profile | country | 3 | 2.33% |
| person_profile | status | 2 | 1.55% |
| person_profile | description | 2 | 1.55% |
| person_profile | injury | 2 | 1.55% |
| person_profile | death_date | 2 | 1.55% |
| person_profile | origin | 2 | 1.55% |
| person_profile | alternate_name | 1 | 0.78% |
| person_profile | venture | 1 | 0.78% |
| person_profile | former_title | 1 | 0.78% |
| person_profile | body | 1 | 0.78% |
| person_profile | statement_place | 1 | 0.78% |
| person_profile | alias_title | 1 | 0.78% |
| person_profile | club | 1 | 0.78% |
| person_profile | relation | 1 | 0.78% |
| person_profile | coach | 1 | 0.78% |
| person_profile | former_employer | 1 | 0.78% |
| person_profile | start_date | 1 | 0.78% |
| person_profile | party | 1 | 0.78% |
| person_profile | credential | 1 | 0.78% |
| person_profile | contribution | 1 | 0.78% |
| person_profile | vehicle | 1 | 0.78% |
| person_profile | spoke_to | 1 | 0.78% |
| person_profile | appointed | 1 | 0.78% |
| person_profile | death_place | 1 | 0.78% |
| person_profile | cause_of_death | 1 | 0.78% |
| person_profile | residence | 1 | 0.78% |
| person_profile | duration | 1 | 0.78% |
| person_profile | nationality | 1 | 0.78% |
| person_profile | rank | 1 | 0.78% |
| person_profile | membership | 1 | 0.78% |
| person_profile | relation_note | 1 | 0.78% |
| person_profile | condition | 1 | 0.78% |
| person_profile | birth_date | 1 | 0.78% |
| person_profile | birth_place | 1 | 0.78% |
| person_profile | death_time | 1 | 0.78% |
| person_profile | honor | 1 | 0.78% |
| person_profile | start | 1 | 0.78% |
| person_profile | matches | 1 | 0.78% |
| person_profile | goals | 1 | 0.78% |
| person_profile | laboratory | 1 | 0.78% |
| person_profile | record_metadata | none |  |
| incident_report | place | 28 | 68.29% |
| incident_report | time | 19 | 46.34% |
| incident_report | action | 11 | 26.83% |
| incident_report | victim | 9 | 21.95% |
| incident_report | actor | 9 | 21.95% |
| incident_report | location | 7 | 17.07% |
| incident_report | vehicle | 4 | 9.76% |
| incident_report | date | 4 | 9.76% |
| incident_report | event | 4 | 9.76% |
| incident_report | cause | 4 | 9.76% |
| incident_report | injured | 3 | 7.32% |
| incident_report | region | 3 | 7.32% |
| incident_report | injury | 2 | 4.88% |
| incident_report | outcome | 2 | 4.88% |
| incident_report | victims | 2 | 4.88% |
| incident_report | adversary | 2 | 4.88% |
| incident_report | weapon | 2 | 4.88% |
| incident_report | count | 1 | 2.44% |
| incident_report | incident | 1 | 2.44% |
| incident_report | address | 1 | 2.44% |
| incident_report | problem | 1 | 2.44% |
| incident_report | duration | 1 | 2.44% |
| incident_report | affected_part | 1 | 2.44% |
| incident_report | landmark | 1 | 2.44% |
| incident_report | damage | 1 | 2.44% |
| incident_report | detained | 1 | 2.44% |
| incident_report | instrument | 1 | 2.44% |
| incident_report | mortar_count | 1 | 2.44% |
| incident_report | tank_shell_count | 1 | 2.44% |
| incident_report | shelling_count | 1 | 2.44% |
| incident_report | heavy_weapon_cases | 1 | 2.44% |
| incident_report | company | 1 | 2.44% |
| incident_report | hospital_status | 1 | 2.44% |
| incident_report | condition | 1 | 2.44% |
| incident_report | country | 1 | 2.44% |
| incident_report | fatalities | 1 | 2.44% |
| incident_report | suspected_cause | 1 | 2.44% |
| incident_report | start_date | 1 | 2.44% |
| incident_report | status | 1 | 2.44% |
| incident_report | extinguished_count | 1 | 2.44% |
| incident_report | active_count | 1 | 2.44% |
| incident_report | active_area | 1 | 2.44% |
| incident_report | extinguished_area | 1 | 2.44% |
| incident_report | person | 1 | 2.44% |
| incident_report | description | 1 | 2.44% |
| incident_report | vessel | 1 | 2.44% |
| incident_report | origin | 1 | 2.44% |
| incident_report | 40 further fields |  |  |
| incident_report | record_metadata | none |  |
| 82 further record types |  |  |  |

### Provenance

| head | who wrote the gold |
| --- | --- |
| entities | llm_real |
| relations | llm_real |
| events | llm_real |
| classifications | llm_real |
| structures | llm_real |
