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
| Military.Demonstration | 4 | 0.09% |
| Business.Construction | 4 | 0.09% |
| Ceremony.Award | 4 | 0.09% |
| Research.Survey | 4 | 0.09% |
| Government.Plan | 4 | 0.09% |
| Agriculture.Harvest | 4 | 0.09% |
| Conflict.Annex | 4 | 0.09% |
| Crime.Bribery | 4 | 0.09% |
| Military.Deploy | 4 | 0.09% |
| Infrastructure.Install | 4 | 0.09% |
| Economic.Growth | 4 | 0.09% |
| Finance.Forecast | 4 | 0.09% |
| Document.Publish | 4 | 0.09% |
| Sport.Withdraw | 4 | 0.09% |
| Sport.Qualify | 4 | 0.09% |
| Sport.Ranking | 4 | 0.09% |
| Business.Supply | 4 | 0.09% |
| Business.Sell | 4 | 0.09% |
| Health.Outbreak | 4 | 0.09% |
| Business.OwnershipChange | 4 | 0.09% |
| Crime.Abduction | 4 | 0.09% |
| Economy.PriceIncrease | 4 | 0.09% |
| Survey.Poll | 4 | 0.09% |
| Infrastructure.Outage | 4 | 0.09% |
| Government.ProposeLegislation | 4 | 0.09% |
| Justice.Extradite | 3 | 0.06% |
| Personnel.Deploy | 3 | 0.06% |
| Conflict.Accuse | 3 | 0.06% |
| Political.Referendum | 3 | 0.06% |
| Movement.Flee | 3 | 0.06% |
| Justice.RestrictMovement | 3 | 0.06% |
| Phenomenon.SolarEclipse | 3 | 0.06% |
| Medical.Examination | 3 | 0.06% |
| Business.Sales | 3 | 0.06% |
| Award.Confer | 3 | 0.06% |
| Military.Test | 3 | 0.06% |
| Sport.Draw | 3 | 0.06% |
| Justice.InitiateCase | 3 | 0.06% |
| Justice.Transfer | 3 | 0.06% |
| Project.Complete | 3 | 0.06% |
| Business.Transaction | 3 | 0.06% |
| Justice.Confiscate | 3 | 0.06% |
| Life.SuicideAttempt | 3 | 0.06% |
| Business.RejectOffer | 3 | 0.06% |
| Content.Remove | 3 | 0.06% |
| Transport.Congestion | 3 | 0.06% |
| Movement.RoadClosure | 3 | 0.06% |
| Transport.EmergencyLanding | 3 | 0.06% |
| Life.Illness | 3 | 0.06% |
| Business.SignContract | 3 | 0.06% |
| Business.TradeDecline | 3 | 0.06% |
| Weather.TemperatureRise | 3 | 0.06% |
| Contact.Announce | 3 | 0.06% |
| Education.Graduate | 3 | 0.06% |
| Culture.Festival | 3 | 0.06% |
| Agriculture.PestOutbreak | 3 | 0.06% |
| Transportation.Restrict | 3 | 0.06% |
| Business.Exhibition | 3 | 0.06% |
| Government.Order | 3 | 0.06% |
| Personnel.Recruit | 3 | 0.06% |
| Government.Recognize | 3 | 0.06% |
| Project.PlanCompletion | 3 | 0.06% |
| Conflict.Protest | 3 | 0.06% |
| Artifact.Recover | 3 | 0.06% |
| Government.ServiceDelivery | 3 | 0.06% |
| Weather.Wind | 3 | 0.06% |
| Conflict.Coup | 3 | 0.06% |
| Government.ReduceFunding | 3 | 0.06% |
| Business.Demand | 3 | 0.06% |
| Health.Illness | 3 | 0.06% |
| Justice.FileCharge | 3 | 0.06% |
| PublicEvent.Concert | 3 | 0.06% |
| Crime.Burglary | 3 | 0.06% |
| Arts.Perform | 3 | 0.06% |
| Conflict.Annexation | 3 | 0.06% |
| Business.Suspend | 3 | 0.06% |
| Finance.Payment | 3 | 0.06% |
| Ceremony.Commemoration | 3 | 0.06% |
| Activity.Planting | 3 | 0.06% |
| Facility.Open | 3 | 0.06% |
| Business.Shutdown | 3 | 0.06% |
| Ceremony.Consecration | 3 | 0.06% |
| Personnel.ContractOffer | 3 | 0.06% |
| Infrastructure.Construction | 3 | 0.06% |
| Justice.Ruling | 3 | 0.06% |
| Entertainment.Perform | 3 | 0.06% |
| Business.Award | 3 | 0.06% |
| Sport.Rank | 3 | 0.06% |
| Award.Ceremony | 3 | 0.06% |
| Arts.Performance | 3 | 0.06% |
| Government.IndexBenefit | 3 | 0.06% |
| Crime.Embezzlement | 3 | 0.06% |
| Aid.Deliver | 3 | 0.06% |
| Finance.AccountBlock | 3 | 0.06% |
| Cyber.Exploit | 3 | 0.06% |
| Science.Research | 2 | 0.04% |
| Government.Decision | 2 | 0.04% |
| Medical.Diagnosis | 2 | 0.04% |
| Business.Start | 2 | 0.04% |
| Business.PriceAdjustment | 2 | 0.04% |
| Disaster.EcologicalDamage | 2 | 0.04% |
| Disaster.Spread | 2 | 0.04% |
| Inspection.Discover | 2 | 0.04% |
| Inspection.Conduct | 2 | 0.04% |
| Justice.File | 2 | 0.04% |
| Business.Repair | 2 | 0.04% |
| Justice.Sanction | 2 | 0.04% |
| Business.RateChange | 2 | 0.04% |
| Science.Discover | 2 | 0.04% |
| Election.Win | 2 | 0.04% |
| Conflict.Interfere | 2 | 0.04% |
| Justice.Wanted | 2 | 0.04% |
| Business.Deal | 2 | 0.04% |
| Government.DeclareEmergency | 2 | 0.04% |
| Protest.Rally | 2 | 0.04% |
| Contact.Invite | 2 | 0.04% |
| Sport.Train | 2 | 0.04% |
| Justice.Indict | 2 | 0.04% |
| Ceremony.Commemorate | 2 | 0.04% |
| Business.Plan | 2 | 0.04% |
| Business.Repay | 2 | 0.04% |
| Movement.Relocate | 2 | 0.04% |
| Contact.Interview | 2 | 0.04% |
| Ceremony.Exhibit | 2 | 0.04% |
| Business.FinancialDistress | 2 | 0.04% |
| Achievement.SetRecord | 2 | 0.04% |
| Arts.Screening | 2 | 0.04% |
| Justice.Restrict | 2 | 0.04% |
| Business.Announce | 2 | 0.04% |
| Movement.Evacuate | 2 | 0.04% |
| Transaction.Spend | 2 | 0.04% |
| Infrastructure.Construct | 2 | 0.04% |
| Transaction.Allocate | 2 | 0.04% |
| Regulation.Ban | 2 | 0.04% |
| Ceremony.Ritual | 2 | 0.04% |
| Contact.Report | 2 | 0.04% |
| Business.Loss | 2 | 0.04% |
| Cultural.Celebrate | 2 | 0.04% |
| Education.Workshop | 2 | 0.04% |
| Medical.Resuscitate | 2 | 0.04% |
| Government.Decide | 2 | 0.04% |
| Competition.Award | 2 | 0.04% |
| Culture.Workshop | 2 | 0.04% |
| Transaction.Restrict | 2 | 0.04% |
| Business.Offer | 2 | 0.04% |
| Contact.Advise | 2 | 0.04% |
| Business.TerminateContract | 2 | 0.04% |
| Contact.Agree | 2 | 0.04% |
| Sport.ScheduleChange | 2 | 0.04% |
| Government.Prohibit | 2 | 0.04% |
| Transaction.Exchange | 2 | 0.04% |
| Medical.Transport | 2 | 0.04% |
| Science.Experiment | 2 | 0.04% |
| Sport.Camp | 2 | 0.04% |
| Environment.Deforestation | 2 | 0.04% |
| Business.Tender | 2 | 0.04% |
| Environment.Planting | 2 | 0.04% |
| Government.Regulate | 2 | 0.04% |
| Conflict.Dispute | 2 | 0.04% |
| Research.Conduct | 2 | 0.04% |
| Agriculture.Treatment | 2 | 0.04% |
| Business.Commission | 2 | 0.04% |
| Organization.Found | 2 | 0.04% |
| Education.Train | 2 | 0.04% |
| Government.Inspection | 2 | 0.04% |
| Business.ConsumptionDecline | 2 | 0.04% |
| Business.MarketStudy | 2 | 0.04% |
| Project.Delay | 2 | 0.04% |
| Political.RenounceImmunity | 2 | 0.04% |
| Military.Operation | 2 | 0.04% |
| Conflict.Retreat | 2 | 0.04% |
| LawEnforcement.Inspection | 2 | 0.04% |
| Justice.Ban | 2 | 0.04% |
| Movement.Withdraw | 2 | 0.04% |
| Contact.Visit | 2 | 0.04% |
| Transaction.Gift | 2 | 0.04% |
| Ceremony.Decorate | 2 | 0.04% |
| Conflict.HostageTaking | 2 | 0.04% |
| Conflict.Release | 2 | 0.04% |
| Conflict.ArmedConflict | 2 | 0.04% |
| Conflict.Capture | 2 | 0.04% |
| Regulation.Postpone | 2 | 0.04% |
| Government.IntroduceBill | 2 | 0.04% |
| Regulation.Restrict | 2 | 0.04% |
| Organization.Approve | 2 | 0.04% |
| Economic.CurrencyDepreciation | 2 | 0.04% |
| Transfer.Smuggle | 2 | 0.04% |
| Justice.EndInvestigation | 2 | 0.04% |
| Holiday.Celebrate | 2 | 0.04% |
| Government.Decree | 2 | 0.04% |
| Transaction.Contract | 2 | 0.04% |
| Health.Quarantine | 2 | 0.04% |
| Product.Defect | 2 | 0.04% |
| Product.Hazard | 2 | 0.04% |
| Justice.Enforce | 2 | 0.04% |
| PublicEvent.Performance | 2 | 0.04% |
| Artifact.Install | 2 | 0.04% |
| Artifact.Appear | 2 | 0.04% |
| Ceremony.Funeral | 2 | 0.04% |
| Justice.Review | 2 | 0.04% |
| Justice.Acquit | 2 | 0.04% |
| Personnel.Election | 2 | 0.04% |
| Business.Auction | 2 | 0.04% |
| Infrastructure.Illuminate | 2 | 0.04% |
| Transaction.TransferOwnership | 2 | 0.04% |
| Government.DraftLegislation | 2 | 0.04% |
| Transport.ExtendOperation | 2 | 0.04% |
| Policy.Announce | 2 | 0.04% |
| Ranking.Place | 2 | 0.04% |
| Project.Construct | 2 | 0.04% |
| Contact.Statement | 2 | 0.04% |
| Finance.Repayment | 2 | 0.04% |
| Business.ContractBreach | 2 | 0.04% |
| Sport.Eliminate | 2 | 0.04% |
| Medical.DenyAdmission | 2 | 0.04% |
| Contest.Award | 2 | 0.04% |
| Justice.ThreatenLawsuit | 2 | 0.04% |
| Conflict.Escape | 2 | 0.04% |
| Justice.Intervene | 2 | 0.04% |
| Business.Register | 2 | 0.04% |
| Transaction.Supply | 2 | 0.04% |
| Creation.FilmShoot | 2 | 0.04% |
| Government.Ratify | 2 | 0.04% |
| Life.Marry | 2 | 0.04% |
| Business.CapitalReduction | 2 | 0.04% |
| Military.Discover | 2 | 0.04% |
| Education.Graduation | 2 | 0.04% |
| Business.ShowInterest | 2 | 0.04% |
| Sport.Award | 2 | 0.04% |
| Infrastructure.Closure | 2 | 0.04% |
| Life.Vacation | 2 | 0.04% |
| Contact.Tour | 2 | 0.04% |
| Justice.FileComplaint | 2 | 0.04% |
| Crime.Vandalism | 2 | 0.04% |
| Justice.Surrender | 2 | 0.04% |
| Military.Destroy | 2 | 0.04% |
| Regulation.Install | 2 | 0.04% |
| Military.PlanStrike | 2 | 0.04% |
| Government.Referendum | 2 | 0.04% |
| Business.Acquisition | 2 | 0.04% |
| Policy.Introduce | 2 | 0.04% |
| Transport.Flight | 2 | 0.04% |
| Government.AdoptBudget | 2 | 0.04% |
| Economy.DemandChange | 2 | 0.04% |
| Economy.PriceChange | 2 | 0.04% |
| Arts.Competition | 2 | 0.04% |
| Incident.Eviction | 2 | 0.04% |
| Transport.OpenNavigation | 2 | 0.04% |
| Transport.Restriction | 2 | 0.04% |
| Ceremony.Commencement | 2 | 0.04% |
| Conflict.Ceasefire | 2 | 0.04% |
| Conflict.CeasefireViolation | 2 | 0.04% |
| Conflict.Deescalation | 2 | 0.04% |
| Infrastructure.ScheduledOutage | 2 | 0.04% |
| Production.Finish | 2 | 0.04% |
| Conflict.Damage | 2 | 0.04% |
| Competition.Compete | 2 | 0.04% |
| Media.Photoshoot | 2 | 0.04% |
| Conflict.Defuse | 2 | 0.04% |
| Regulation.Repeal | 2 | 0.04% |
| Crime.Embezzle | 2 | 0.04% |
| Cyber.VulnerabilityDiscovered | 2 | 0.04% |
| Transport.RouteChange | 2 | 0.04% |
| Finance.RateIncrease | 2 | 0.04% |
| Finance.CurrencyMove | 2 | 0.04% |
| Finance.Auction | 2 | 0.04% |
| Medical.Admit | 1 | 0.02% |
| Political.Demand | 1 | 0.02% |
| Document.Remove | 1 | 0.02% |
| Science.Manufacture | 1 | 0.02% |
| Science.Test | 1 | 0.02% |
| Politics.SeverTies | 1 | 0.02% |
| Government.Mandate | 1 | 0.02% |
| Business.Purchase | 1 | 0.02% |
| Government.Extend | 1 | 0.02% |
| Disaster.Introduction | 1 | 0.02% |
| Commerce.Sell | 1 | 0.02% |
| Security.Prepare | 1 | 0.02% |
| Security.Inspect | 1 | 0.02% |
| Security.Operation | 1 | 0.02% |
| Media.Accredit | 1 | 0.02% |
| Inspection.Confirm | 1 | 0.02% |
| Political.WithdrawLegislation | 1 | 0.02% |
| Political.Defeat | 1 | 0.02% |
| Government.TransferAuthority | 1 | 0.02% |
| Business.SetPrice | 1 | 0.02% |
| Government.Implement | 1 | 0.02% |
| Transaction.Pay | 1 | 0.02% |
| Personal.Reaction | 1 | 0.02% |
| Justice.FileLawsuit | 1 | 0.02% |
| Research.Model | 1 | 0.02% |
| Research.Map | 1 | 0.02% |
| Science.Publish | 1 | 0.02% |
| Personnel.SignDocument | 1 | 0.02% |
| Transaction.Apply | 1 | 0.02% |
| Political.Win | 1 | 0.02% |
| Business.LaunchService | 1 | 0.02% |
| Business.StartService | 1 | 0.02% |
| Justice.FreezeAssets | 1 | 0.02% |
| Contest.Start | 1 | 0.02% |
| Contest.ReceiveSubmissions | 1 | 0.02% |
| Contest.Evaluate | 1 | 0.02% |
| Science.Search | 1 | 0.02% |
| Sport.TeamSelection | 1 | 0.02% |
| Business.PriceDecline | 1 | 0.02% |
| Policy.TaxExemption | 1 | 0.02% |
| Construction.Build | 1 | 0.02% |
| Sport.Host | 1 | 0.02% |
| Construction.CatchUp | 1 | 0.02% |
| Business.Negotiate | 1 | 0.02% |
| Sport.Broadcast | 1 | 0.02% |
| Business.Bankruptcy | 1 | 0.02% |
| Disaster.Damage | 1 | 0.02% |
| Disaster.Threat | 1 | 0.02% |
| Government.Procurement | 1 | 0.02% |
| Exhibition.Organize | 1 | 0.02% |
| Festival.Hold | 1 | 0.02% |
| Life.Born | 1 | 0.02% |
| Event.Cancel | 1 | 0.02% |
| Ceremony.LayFlowers | 1 | 0.02% |
| Ceremony.LayWreath | 1 | 0.02% |
| Movement.Gather | 1 | 0.02% |
| Movement.Escort | 1 | 0.02% |
| Business.DeclineInvestment | 1 | 0.02% |
| Contact.Persuade | 1 | 0.02% |
| Justice.Seizure | 1 | 0.02% |
| Movement.IllegalCrossing | 1 | 0.02% |
| Justice.Deport | 1 | 0.02% |
| Business.ApproveAgreement | 1 | 0.02% |
| Business.Borrow | 1 | 0.02% |
| Business.InsolvencyRisk | 1 | 0.02% |
| Politics.Election | 1 | 0.02% |
| Sport.SeasonStart | 1 | 0.02% |
| Science.Discovery | 1 | 0.02% |
| Science.Observation | 1 | 0.02% |
| Government.Deliberate | 1 | 0.02% |
| Sport.Celebrate | 1 | 0.02% |
| Business.CompleteAssessment | 1 | 0.02% |
| Food.Prepare | 1 | 0.02% |
| Government.FailToDecide | 1 | 0.02% |
| Government.Refer | 1 | 0.02% |
| Government.Nominate | 1 | 0.02% |
| Policy.Plan | 1 | 0.02% |
| Contact.Appeal | 1 | 0.02% |
| Business.EndProduction | 1 | 0.02% |
| Legal.GrantAuthority | 1 | 0.02% |
| Legal.AmendLaw | 1 | 0.02% |
| Legal.Violate | 1 | 0.02% |
| Justice.Censor | 1 | 0.02% |
| Business.ChargeFee | 1 | 0.02% |
| Government.Assign | 1 | 0.02% |
| Mission.Join | 1 | 0.02% |
| Transaction.Fundraise | 1 | 0.02% |
| Medical.Treatment | 1 | 0.02% |
| Movement.Return | 1 | 0.02% |
| Infrastructure.Reconstruct | 1 | 0.02% |
| Project.Progress | 1 | 0.02% |
| Rescue.Aid | 1 | 0.02% |
| Cultural.Naming | 1 | 0.02% |
| Cultural.Excursion | 1 | 0.02% |
| Emergency.Alarm | 1 | 0.02% |
| Crime.WeaponPossession | 1 | 0.02% |
| Policy.Transition | 1 | 0.02% |
| Competition.Evaluate | 1 | 0.02% |
| Business.Promotion | 1 | 0.02% |
| Personnel.Appoint | 1 | 0.02% |
| Business.Advertise | 1 | 0.02% |
| Disaster.EnvironmentalDegradation | 1 | 0.02% |
| Disaster.InfrastructureStoppage | 1 | 0.02% |
| Agriculture.YieldDecline | 1 | 0.02% |
| Agriculture.CropSwitch | 1 | 0.02% |
| Sport.Conclude | 1 | 0.02% |
| Contact.Locate | 1 | 0.02% |
| Life.Medical | 1 | 0.02% |
| Assessment.Evaluate | 1 | 0.02% |
| Competition.Participate | 1 | 0.02% |
| Business.Closure | 1 | 0.02% |
| Business.End | 1 | 0.02% |
| Infrastructure.Commission | 1 | 0.02% |
| Government.RevokeLicense | 1 | 0.02% |
| Government.Recommend | 1 | 0.02% |
| Government.EstablishProcedure | 1 | 0.02% |
| Contact.Funeral | 1 | 0.02% |
| Ceremony.Burial | 1 | 0.02% |
| Transaction.Offer | 1 | 0.02% |
| Content.Publish | 1 | 0.02% |
| Governance.TransferAuthority | 1 | 0.02% |
| Legal.EnterIntoForce | 1 | 0.02% |
| Life.Reside | 1 | 0.02% |
| Assessment.CompileRanking | 1 | 0.02% |
| Infrastructure.Create | 1 | 0.02% |
| Assessment.Survey | 1 | 0.02% |
| Medical.Discharge | 1 | 0.02% |
| Medical.Hospitalization | 1 | 0.02% |
| Medical.Diagnose | 1 | 0.02% |
| Government.Sign | 1 | 0.02% |
| Transport.Depart | 1 | 0.02% |
| Business.OfferService | 1 | 0.02% |
| Health.Diagnosis | 1 | 0.02% |
| Education.Registration | 1 | 0.02% |
| Government.DeclareMourning | 1 | 0.02% |
| Life.Hospitalize | 1 | 0.02% |
| Cultural.Game | 1 | 0.02% |
| Cultural.Ritual | 1 | 0.02% |
| Cultural.Search | 1 | 0.02% |
| Military.Order | 1 | 0.02% |
| Life.Separate | 1 | 0.02% |
| Military.Procurement | 1 | 0.02% |
| Project.Present | 1 | 0.02% |
| Project.Schedule | 1 | 0.02% |
| Business.Restriction | 1 | 0.02% |
| Organization.Sponsor | 1 | 0.02% |
| Cultural.Screening | 1 | 0.02% |
| Cultural.Premiere | 1 | 0.02% |
| Policy.Regulation | 1 | 0.02% |
| Business.Export | 1 | 0.02% |
| Business.Production | 1 | 0.02% |
| Justice.NoComment | 1 | 0.02% |
| Politics.ElectionVictory | 1 | 0.02% |
| Movement.Disperse | 1 | 0.02% |
| Justice.Testify | 1 | 0.02% |
| Benefit.Receive | 1 | 0.02% |
| Benefit.Expire | 1 | 0.02% |
| Policy.Launch | 1 | 0.02% |
| Economy.Grow | 1 | 0.02% |
| Weather.PrecipitationEnd | 1 | 0.02% |
| Weather.TemperatureDrop | 1 | 0.02% |
| Research.PresentFindings | 1 | 0.02% |
| Government.LaunchService | 1 | 0.02% |
| Justice.AssetRecovery | 1 | 0.02% |
| Award.Receive | 1 | 0.02% |
| Competition.Judge | 1 | 0.02% |
| Business.Receive | 1 | 0.02% |
| Equipment.Failure | 1 | 0.02% |
| Equipment.Repair | 1 | 0.02% |
| Agriculture.CropDamage | 1 | 0.02% |
| Justice.Investigation | 1 | 0.02% |
| Contact.Consult | 1 | 0.02% |
| Health.Discontinue | 1 | 0.02% |
| Conflict.Disarm | 1 | 0.02% |
| Government.Hearing | 1 | 0.02% |
| Business.CompleteWork | 1 | 0.02% |
| Business.CompleteDocumentation | 1 | 0.02% |
| Business.StartConstruction | 1 | 0.02% |
| Ranking.Decline | 1 | 0.02% |
| Policy.Tax | 1 | 0.02% |
| Policy.Sanction | 1 | 0.02% |
| Award.Misannounce | 1 | 0.02% |
| Award.Error | 1 | 0.02% |
| Protest.Boycott | 1 | 0.02% |
| Ceremony.Celebrate | 1 | 0.02% |
| Education.Internship | 1 | 0.02% |
| Education.Recommend | 1 | 0.02% |
| Transport.PrepareSeason | 1 | 0.02% |
| Business.StartProject | 1 | 0.02% |
| Life.Transport | 1 | 0.02% |
| Cultural.Holiday | 1 | 0.02% |
| Business.RaiseWage | 1 | 0.02% |
| Government.PolicyAnnouncement | 1 | 0.02% |
| Civic.Petition | 1 | 0.02% |
| Military.Patrol | 1 | 0.02% |
| Military.Escort | 1 | 0.02% |
| Personnel.Training | 1 | 0.02% |
| Document.Issue | 1 | 0.02% |
| Business.Contract | 1 | 0.02% |
| Government.Funding | 1 | 0.02% |
| Crime.IllegalAct | 1 | 0.02% |
| Justice.ChargeIndict | 1 | 0.02% |
| Science.AnnounceFinding | 1 | 0.02% |
| Science.Establish | 1 | 0.02% |
| Policy.Enact | 1 | 0.02% |
| Policy.Block | 1 | 0.02% |
| Business.StartOrganization | 1 | 0.02% |
| Disaster.Response | 1 | 0.02% |
| Government.Inaugurate | 1 | 0.02% |
| Conflict.Disperse | 1 | 0.02% |
| Business.PriceDecrease | 1 | 0.02% |
| Transaction.CollectFee | 1 | 0.02% |
| Content.Takedown | 1 | 0.02% |
| Justice.Request | 1 | 0.02% |
| Inspection.Detect | 1 | 0.02% |
| Artifact.Discover | 1 | 0.02% |
| Artifact.Inspect | 1 | 0.02% |
| Artifact.Transfer | 1 | 0.02% |
| Crime.Recruitment | 1 | 0.02% |
| Culture.ExhibitionClose | 1 | 0.02% |
| Contact.SignAgreement | 1 | 0.02% |
| Government.IssueDecree | 1 | 0.02% |
| Project.BeginConstruction | 1 | 0.02% |
| Government.SignDecree | 1 | 0.02% |
| Government.AssignDuty | 1 | 0.02% |
| Crime.Hooliganism | 1 | 0.02% |
| Discovery.Find | 1 | 0.02% |
| Planning.Demolition | 1 | 0.02% |
| Education.Course | 1 | 0.02% |
| Media.FormatChange | 1 | 0.02% |
| Media.Premiere | 1 | 0.02% |
| Conflict.MilitaryOperation | 1 | 0.02% |
| Business.SupplyChange | 1 | 0.02% |
| Conflict.Defeat | 1 | 0.02% |
| Movement.Escape | 1 | 0.02% |
| Intent.Plan | 1 | 0.02% |
| Political.Election | 1 | 0.02% |
| Regulation.EaseRestriction | 1 | 0.02% |
| Finance.Depreciation | 1 | 0.02% |
| Sport.WinMedal | 1 | 0.02% |
| Business.DiscoverResource | 1 | 0.02% |
| Disaster.Prepare | 1 | 0.02% |
| Conflict.Join | 1 | 0.02% |
| Conflict.War | 1 | 0.02% |
| Contact.Travel | 1 | 0.02% |
| Incident.Missing | 1 | 0.02% |
| Emergency.Search | 1 | 0.02% |
| Transport.Deliver | 1 | 0.02% |
| Utility.Outage | 1 | 0.02% |
| Government.Appoint | 1 | 0.02% |
| Business.Acquire | 1 | 0.02% |
| Government.Declare | 1 | 0.02% |
| Government.Ban | 1 | 0.02% |
| Justice.Intercept | 1 | 0.02% |
| Justice.FileEvidence | 1 | 0.02% |
| Conflict.FormOrganization | 1 | 0.02% |
| Conflict.Revolution | 1 | 0.02% |
| Policy.ImposeSanctions | 1 | 0.02% |
| Emergency.Evacuation | 1 | 0.02% |
| Emergency.Firefighting | 1 | 0.02% |
| Government.Policy | 1 | 0.02% |
| Contact.ExpressGratitude | 1 | 0.02% |
| Finance.RateCut | 1 | 0.02% |
| Economic.Slowdown | 1 | 0.02% |
| Business.ManufacturingError | 1 | 0.02% |
| Business.Service | 1 | 0.02% |
| Business.Recall | 1 | 0.02% |
| Government.DraftLaw | 1 | 0.02% |
| Government.ProposeBan | 1 | 0.02% |
| Government.ProposeAmendment | 1 | 0.02% |
| Government.ImposeObligation | 1 | 0.02% |
| Environment.Inventory | 1 | 0.02% |
| Environment.Cleanup | 1 | 0.02% |
| Competition.Prepare | 1 | 0.02% |
| Ranking.Recognize | 1 | 0.02% |
| Competition.Hold | 1 | 0.02% |
| Competition.Final | 1 | 0.02% |
| Competition.Register | 1 | 0.02% |
| PublicEvent.Exhibition | 1 | 0.02% |
| Military.Parade | 1 | 0.02% |
| PublicEvent.March | 1 | 0.02% |
| PublicEvent.Distribution | 1 | 0.02% |
| Military.Salute | 1 | 0.02% |
| Conflict.Recruit | 1 | 0.02% |
| Contact.Propose | 1 | 0.02% |
| Justice.AdmitGuilt | 1 | 0.02% |
| Justice.Enact | 1 | 0.02% |
| Conference.Open | 1 | 0.02% |
| Government.Establish | 1 | 0.02% |
| Personnel.RejectOffer | 1 | 0.02% |
| Government.SignLaw | 1 | 0.02% |
| Business.PlanPrivatization | 1 | 0.02% |
| Business.Nationalize | 1 | 0.02% |
| Justice.Compel | 1 | 0.02% |
| Sport.SetRecord | 1 | 0.02% |
| Conflict.SetCondition | 1 | 0.02% |
| Conflict.Control | 1 | 0.02% |
| Business.Merge | 1 | 0.02% |
| Economic.Decline | 1 | 0.02% |
| Arts.StageProduction | 1 | 0.02% |
| Business.AnnounceRateCut | 1 | 0.02% |
| Justice.None | 1 | 0.02% |
| Justice.FileCharges | 1 | 0.02% |
| Personnel.Lead | 1 | 0.02% |
| Contest.Advance | 1 | 0.02% |
| Contest.Compete | 1 | 0.02% |
| Sport.Card | 1 | 0.02% |
| Sport.Substitution | 1 | 0.02% |
| Product.Counterfeit | 1 | 0.02% |
| Contact.Agreement | 1 | 0.02% |
| Contact.Sign | 1 | 0.02% |
| Regulation.Modify | 1 | 0.02% |
| Investigation.Observe | 1 | 0.02% |
| Crime.Extortion | 1 | 0.02% |
| Ranking.Designate | 1 | 0.02% |
| Ranking.Lead | 1 | 0.02% |
| Report.Publish | 1 | 0.02% |
| Conflict.Invasion | 1 | 0.02% |
| Economic.Sanction | 1 | 0.02% |
| Transaction.Nonpayment | 1 | 0.02% |
| Justice.AppealDecision | 1 | 0.02% |
| Education.Study | 1 | 0.02% |
| Sport.Achieve | 1 | 0.02% |
| LawEnforcement.Discovery | 1 | 0.02% |
| Weather.Disrupt | 1 | 0.02% |
| Arts.Entertain | 1 | 0.02% |
| Conflict.Liberate | 1 | 0.02% |
| Military.Join | 1 | 0.02% |
| Transaction.Bribe | 1 | 0.02% |
| Political.RestoreVotingRights | 1 | 0.02% |
| Justice.ImplementReform | 1 | 0.02% |
| Justice.EnactLaw | 1 | 0.02% |
| Health.InfectionRisk | 1 | 0.02% |
| Health.Prevention | 1 | 0.02% |
| Competition.Cancel | 1 | 0.02% |
| Conflict.Boycott | 1 | 0.02% |
| Business.Publish | 1 | 0.02% |
| Crime.Incitement | 1 | 0.02% |
| Justice.FileClaim | 1 | 0.02% |
| Medical.ConditionWorsen | 1 | 0.02% |
| Medical.EmergencyCall | 1 | 0.02% |
| Medical.Surgery | 1 | 0.02% |
| Contest.Hold | 1 | 0.02% |
| Contest.Vote | 1 | 0.02% |
| Government.ExtendSanctions | 1 | 0.02% |
| Transaction.Sell | 1 | 0.02% |
| Conflict.ClaimResponsibility | 1 | 0.02% |
| Business.Halt | 1 | 0.02% |
| Contact.CancelParticipation | 1 | 0.02% |
| Agreement.Implement | 1 | 0.02% |
| Legislation.Sign | 1 | 0.02% |
| Creation.Publish | 1 | 0.02% |
| Transaction.PriceChange | 1 | 0.02% |
| Justice.Interrogation | 1 | 0.02% |
| Policy.DevelopRegulation | 1 | 0.02% |
| Sport.Collision | 1 | 0.02% |
| Contest.Conclude | 1 | 0.02% |
| Contest.AnnounceResults | 1 | 0.02% |
| Intelligence.Recruit | 1 | 0.02% |
| Business.Interest | 1 | 0.02% |
| Information.Removal | 1 | 0.02% |
| Government.LegislativeSetback | 1 | 0.02% |
| Government.SignOrder | 1 | 0.02% |
| Sport.EndTournament | 1 | 0.02% |
| Education.Teach | 1 | 0.02% |
| Justice.Petition | 1 | 0.02% |
| Ceremony.Open | 1 | 0.02% |
| Personnel.Employ | 1 | 0.02% |
| Economy.InflationAccelerate | 1 | 0.02% |
| Government.Confirm | 1 | 0.02% |
| Business.SupplyDisruption | 1 | 0.02% |
| Business.JobFair | 1 | 0.02% |
| Policy.EaseAccess | 1 | 0.02% |
| Government.Authorize | 1 | 0.02% |
| Personnel.GrantAuthority | 1 | 0.02% |
| Creation.Artwork | 1 | 0.02% |
| Training.Exercise | 1 | 0.02% |
| Training.Dive | 1 | 0.02% |
| Training.Practice | 1 | 0.02% |
| Military.Neutralize | 1 | 0.02% |
| Military.Inspect | 1 | 0.02% |
| Regulation.Require | 1 | 0.02% |
| Sport.Selection | 1 | 0.02% |
| Infrastructure.Restore | 1 | 0.02% |
| Education.Award | 1 | 0.02% |
| Ceremony.Perform | 1 | 0.02% |
| Ceremony.Farewell | 1 | 0.02% |
| Personnel.BecomeFreeAgent | 1 | 0.02% |
| Sport.MissGames | 1 | 0.02% |
| Governance.Vote | 1 | 0.02% |
| Cultural.Establish | 1 | 0.02% |
| Conflict.Separate | 1 | 0.02% |
| Business.Propose | 1 | 0.02% |
| Infrastructure.Restriction | 1 | 0.02% |
| Cultural.Host | 1 | 0.02% |
| Sport.ShowInterest | 1 | 0.02% |
| Personnel.Assign | 1 | 0.02% |
| Contact.Command | 1 | 0.02% |
| Infrastructure.ServiceRestored | 1 | 0.02% |
| Entertainment.Contest | 1 | 0.02% |
| Entertainment.Vote | 1 | 0.02% |
| Entertainment.Schedule | 1 | 0.02% |
| Entertainment.Represent | 1 | 0.02% |
| Business.FraudScheme | 1 | 0.02% |
| Personnel.Citizenship | 1 | 0.02% |
| Personnel.ResidencePermit | 1 | 0.02% |
| Political.Statement | 1 | 0.02% |
| Facility.Construct | 1 | 0.02% |
| Justice.Raid | 1 | 0.02% |
| Business.OpenOffice | 1 | 0.02% |
| Movement.BorderCrossing | 1 | 0.02% |
| Sport.Organize | 1 | 0.02% |
| Sport.Penalty | 1 | 0.02% |
| Organization.Open | 1 | 0.02% |
| Government.Publish | 1 | 0.02% |
| Business.Implement | 1 | 0.02% |
| Sport.SelectWinners | 1 | 0.02% |
| Performance.Participate | 1 | 0.02% |
| Justice.SubmitFalseDocument | 1 | 0.02% |
| Justice.ReportCrime | 1 | 0.02% |
| Life.Displace | 1 | 0.02% |
| Military.Disarm | 1 | 0.02% |
| Military.BeginClearance | 1 | 0.02% |
| Project.Start | 1 | 0.02% |
| Political.CampaignSupport | 1 | 0.02% |
| Business.Assess | 1 | 0.02% |
| Business.Forecast | 1 | 0.02% |
| Award.Honor | 1 | 0.02% |
| Award.Announce | 1 | 0.02% |
| Traffic.ChangeScheme | 1 | 0.02% |
| Weather.Anomaly | 1 | 0.02% |
| Military.MissileTest | 1 | 0.02% |
| Diplomatic.Propose | 1 | 0.02% |
| Policy.Reform | 1 | 0.02% |
| Policy.Draft | 1 | 0.02% |
| Military.Readiness | 1 | 0.02% |
| Conflict.Exchange | 1 | 0.02% |
| Contact.Threaten | 1 | 0.02% |
| Measurement.Record | 1 | 0.02% |
| Business.ControlChange | 1 | 0.02% |
| Social.PublicAction | 1 | 0.02% |
| Social.Participate | 1 | 0.02% |
| Social.Decorate | 1 | 0.02% |
| Justice.Punish | 1 | 0.02% |
| Government.Prioritize | 1 | 0.02% |
| Contact.Condemn | 1 | 0.02% |
| Conflict.Conflict | 1 | 0.02% |
| Government.BudgetRelease | 1 | 0.02% |
| Personnel.Layoff | 1 | 0.02% |
| Business.ProductionChange | 1 | 0.02% |
| Business.Deploy | 1 | 0.02% |
| Life.Discover | 1 | 0.02% |
| Economy.Forecast | 1 | 0.02% |
| Agriculture.PoorHarvest | 1 | 0.02% |
| Business.Partnership | 1 | 0.02% |
| Justice.Withdraw | 1 | 0.02% |
| Arts.FestivalOpening | 1 | 0.02% |
| Arts.HostCeremony | 1 | 0.02% |
| Award.Present | 1 | 0.02% |
| Arts.Win | 1 | 0.02% |
| Business.Loan | 1 | 0.02% |
| Life.Divorce | 1 | 0.02% |
| Contact.Correspondence | 1 | 0.02% |
| Policy.Oppose | 1 | 0.02% |
| Business.CeaseOperations | 1 | 0.02% |
| Business.SignAgreement | 1 | 0.02% |
| Personnel.Defeat | 1 | 0.02% |
| Government.WithdrawProposal | 1 | 0.02% |
| Personnel.GrantAccess | 1 | 0.02% |
| Transport.InstallControls | 1 | 0.02% |
| Government.ApproveLaw | 1 | 0.02% |
| Government.Complete | 1 | 0.02% |
| Campaign.HealthPromotion | 1 | 0.02% |
| Medical.Screening | 1 | 0.02% |
| Government.DevelopPolicy | 1 | 0.02% |
| Traffic.Violation | 1 | 0.02% |
| LawEnforcement.DetectViolation | 1 | 0.02% |
| Weather.Change | 1 | 0.02% |
| Government.SecurityMeasure | 1 | 0.02% |
| Regulation.Exclude | 1 | 0.02% |
| Business.ReportResult | 1 | 0.02% |
| Business.PromiseFix | 1 | 0.02% |
| Government.IssueAlert | 1 | 0.02% |
| Organization.Create | 1 | 0.02% |
| Business.Rank | 1 | 0.02% |
| Transaction.SignAgreement | 1 | 0.02% |
| Justice.RestrictEntry | 1 | 0.02% |
| Business.Funding | 1 | 0.02% |
| Military.Flight | 1 | 0.02% |
| Contest.Search | 1 | 0.02% |
| Contest.Invitation | 1 | 0.02% |
| Contest.Win | 1 | 0.02% |
| Contest.Final | 1 | 0.02% |
| Contest.Qualifier | 1 | 0.02% |
| Contest.Application | 1 | 0.02% |
| Life.Treat | 1 | 0.02% |
| Personnel.Alert | 1 | 0.02% |
| Social.Holiday | 1 | 0.02% |
| Competition.Contest | 1 | 0.02% |
| Crime.IllegalSale | 1 | 0.02% |
| Facility.Reopen | 1 | 0.02% |
| Facility.Close | 1 | 0.02% |
| Facility.Renovate | 1 | 0.02% |
| Artifact.Discovery | 1 | 0.02% |
| Performance.Rehearsal | 1 | 0.02% |
| Performance.Premiere | 1 | 0.02% |
| LawEnforcement.Operation | 1 | 0.02% |
| Movement.Displacement | 1 | 0.02% |
| Life.Deprive | 1 | 0.02% |
| Competition.Start | 1 | 0.02% |
| Conflict.Demining | 1 | 0.02% |
| Justice.DenyRequest | 1 | 0.02% |
| Justice.IssueOrder | 1 | 0.02% |
| Media.Feature | 1 | 0.02% |
| Conflict.Discover | 1 | 0.02% |
| Justice.Cordon | 1 | 0.02% |
| Conflict.Identify | 1 | 0.02% |
| Business.Operate | 1 | 0.02% |
| Contact.Accompany | 1 | 0.02% |
| Finance.ResumePayments | 1 | 0.02% |
| Business.RefuseConversion | 1 | 0.02% |
| Performance.Demonstrate | 1 | 0.02% |
| Regulation.ThreatenBlock | 1 | 0.02% |
| Justice.ViolateLaw | 1 | 0.02% |
| Contact.NonResponse | 1 | 0.02% |
| Regulation.Expire | 1 | 0.02% |
| Transfer.Receive | 1 | 0.02% |
| Health.Decline | 1 | 0.02% |
| Education.Suspend | 1 | 0.02% |
| Business.Distribute | 1 | 0.02% |
| Cyber.VulnerabilityRemediated | 1 | 0.02% |
| Business.SubmitProposal | 1 | 0.02% |
| Business.Present | 1 | 0.02% |
| Conflict.Theft | 1 | 0.02% |
| Sport.Inclusion | 1 | 0.02% |
| Sport.Scheduled | 1 | 0.02% |
| Transport.Closure | 1 | 0.02% |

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
| Crime.IllegalSale | 1 | 0.17% |
| Justice.FileClaim | 1 | 0.17% |
| Cultural.ProposeMemorial | 1 | 0.17% |
| Cultural.PlanOpening | 1 | 0.17% |
| Government.Directive | 1 | 0.17% |
| Life.Repress | 1 | 0.17% |
| Cultural.Install | 1 | 0.17% |
| Health.Confirm | 1 | 0.17% |
| Government.Prohibit | 1 | 0.17% |
| Health.Prepare | 1 | 0.17% |
| Health.Deploy | 1 | 0.17% |
| Life.Infect | 1 | 0.17% |
| Regulatory.Violate | 1 | 0.17% |
| Justice.Halt | 1 | 0.17% |
| Movement.Retrieve | 1 | 0.17% |
| Health.Illness | 1 | 0.17% |
| Movement.Arrive | 1 | 0.17% |
| Conflict.Theft | 1 | 0.17% |
| Conflict.Accuse | 1 | 0.17% |
| Military.PrepareOffensive | 1 | 0.17% |
| Military.Alert | 1 | 0.17% |
| Justice.Stop | 1 | 0.17% |
| Conflict.Protest | 1 | 0.17% |
| Contact.Demand | 1 | 0.17% |
| Transaction.ProvideFunding | 1 | 0.17% |
| Business.Crisis | 1 | 0.17% |
| Document.Publish | 1 | 0.17% |
| Document.Prepare | 1 | 0.17% |
| Ranking.Rise | 1 | 0.17% |
| Document.Create | 1 | 0.17% |
| Document.Cancel | 1 | 0.17% |
| Life.Illness | 1 | 0.17% |
| Medical.Surgery | 1 | 0.17% |
| Transaction.Aid | 1 | 0.17% |
| Justice.FileComplaint | 1 | 0.17% |
| Business.Advertise | 1 | 0.17% |
| Contact.Offer | 1 | 0.17% |
| Cultural.Performance | 1 | 0.17% |
| Cultural.Schedule | 1 | 0.17% |
| Contest.Participate | 1 | 0.17% |
| Business.RateDecrease | 1 | 0.17% |
| Contact.Cooperate | 1 | 0.17% |
| Personnel.Award | 1 | 0.17% |
| Life.Mourn | 1 | 0.17% |
| Conflict.Discover | 1 | 0.17% |
| Contact.Invite | 1 | 0.17% |
| Justice.IllegalPossession | 1 | 0.17% |
| LawEnforcement.Operation | 1 | 0.17% |
| Social.Participate | 1 | 0.17% |
| Justice.FileCase | 1 | 0.17% |
| Contact.Visit | 1 | 0.17% |
| Conflict.Demonstrate | 1 | 0.17% |
| Personnel.Elect | 1 | 0.17% |
| Product.Develop | 1 | 0.17% |
| Transport.MedicalEvacuation | 1 | 0.17% |
| State.Absence | 1 | 0.17% |
| Sport.Discipline | 1 | 0.17% |
| Sport.Elimination | 1 | 0.17% |
| Incident.Disappearance | 1 | 0.17% |
| Movement.Descend | 1 | 0.17% |
| Science.Experiment | 1 | 0.17% |
| Project.Construction | 1 | 0.17% |
| Contact.Statement | 1 | 0.17% |
| Policy.Propose | 1 | 0.17% |
| Policy.Suspend | 1 | 0.17% |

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
| Crime.Bribe | 1 | 0.16% |
| Justice.Detain | 1 | 0.16% |
| Government.IntroduceBill | 1 | 0.16% |
| Government.Review | 1 | 0.16% |
| Election.Hold | 1 | 0.16% |
| Business.FundingChange | 1 | 0.16% |
| Weather.TemperatureRise | 1 | 0.16% |
| Weather.Precipitation | 1 | 0.16% |
| Weather.Cyclone | 1 | 0.16% |
| Weather.Cooling | 1 | 0.16% |
| Government.EnactLaw | 1 | 0.16% |
| Manufacture.KeelLaying | 1 | 0.16% |
| Contact.Publish | 1 | 0.16% |
| Education.Training | 1 | 0.16% |
| Movement.Arrive | 1 | 0.16% |
| Ceremony.Open | 1 | 0.16% |
| Personnel.Certification | 1 | 0.16% |
| Sport.SendOff | 1 | 0.16% |
| Business.StartService | 1 | 0.16% |
| Business.Operate | 1 | 0.16% |
| Business.Expand | 1 | 0.16% |
| Transaction.IllicitTransfer | 1 | 0.16% |
| Crime.Extortion | 1 | 0.16% |
| Business.PriceDecrease | 1 | 0.16% |
| Public.Appearance | 1 | 0.16% |
| Arts.Entertain | 1 | 0.16% |
| Competition.Contest | 1 | 0.16% |
| Transaction.Give | 1 | 0.16% |
| Business.Start | 1 | 0.16% |
| Economic.Decline | 1 | 0.16% |
| Economic.Devaluation | 1 | 0.16% |
| Business.Close | 1 | 0.16% |
| Arts.Create | 1 | 0.16% |
| Conflict.War | 1 | 0.16% |
| Finding.Discover | 1 | 0.16% |
| Movement.Deploy | 1 | 0.16% |
| Security.Cordon | 1 | 0.16% |
| Assessment.Identify | 1 | 0.16% |
| Assessment.Conclude | 1 | 0.16% |
| Military.Neutralize | 1 | 0.16% |
| Policy.ProposeSanction | 1 | 0.16% |
| Transaction.Sell | 1 | 0.16% |
| Environment.Reclamation | 1 | 0.16% |
| Government.SignLaw | 1 | 0.16% |
| Publication.Publish | 1 | 0.16% |
| Government.ApproveLaw | 1 | 0.16% |
| Administrative.Submit | 1 | 0.16% |
| Project.Start | 1 | 0.16% |
| Ceremony.Install | 1 | 0.16% |
| Education.OrganizeCamp | 1 | 0.16% |
| Contact.Negotiate | 1 | 0.16% |
| Justice.Interrogate | 1 | 0.16% |
| Arts.Compose | 1 | 0.16% |
| Arts.Perform | 1 | 0.16% |
| Business.Contract | 1 | 0.16% |
| Transaction.Payment | 1 | 0.16% |
| Contact.Visit | 1 | 0.16% |
| Facility.Open | 1 | 0.16% |
| Justice.Release | 1 | 0.16% |
| Organization.Split | 1 | 0.16% |
| Government.Prohibit | 1 | 0.16% |
| Government.Withdraw | 1 | 0.16% |
| Government.SignAgreement | 1 | 0.16% |
| Justice.ReferCase | 1 | 0.16% |
| Justice.FileCharges | 1 | 0.16% |
| Ceremony.Opening | 1 | 0.16% |
| Business.Agreement | 1 | 0.16% |
| Artifact.Assemble | 1 | 0.16% |
| Life.BeBorn | 1 | 0.16% |
| Exhibition.Schedule | 1 | 0.16% |
| Government.Legislate | 1 | 0.16% |
| Government.Regulate | 1 | 0.16% |
| Science.Experiment | 1 | 0.16% |
| Science.Crystallization | 1 | 0.16% |
| Business.ImportDecline | 1 | 0.16% |
| Economic.Crisis | 1 | 0.16% |
| Money.Devaluation | 1 | 0.16% |
| Business.Discount | 1 | 0.16% |
| Business.ChangeSalesPractice | 1 | 0.16% |
| Contact.Advise | 1 | 0.16% |
| Transaction.Allocate | 1 | 0.16% |
| Sport.Transfer | 1 | 0.16% |
| Policy.ExtendSanctions | 1 | 0.16% |
| Conflict.Annexation | 1 | 0.16% |
| Conflict.Intervention | 1 | 0.16% |
| Contact.Interview | 1 | 0.16% |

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
| weapon | 38 | 0.16% |
| percentage | 33 | 0.14% |
| substance | 33 | 0.14% |
| commodity | 30 | 0.12% |
| work | 30 | 0.12% |
| holiday | 25 | 0.10% |
| disease | 25 | 0.10% |
| duration | 24 | 0.10% |
| score | 23 | 0.10% |
| aircraft | 20 | 0.08% |
| document | 20 | 0.08% |
| program | 20 | 0.08% |
| military_equipment | 20 | 0.08% |
| phone | 19 | 0.08% |
| agreement | 19 | 0.08% |
| equipment | 18 | 0.07% |
| vessel | 18 | 0.07% |
| food | 18 | 0.07% |
| sport | 17 | 0.07% |
| award_category | 17 | 0.07% |
| nutrient | 17 | 0.07% |
| creative_work | 16 | 0.07% |
| sector | 16 | 0.07% |
| crime | 15 | 0.06% |
| quantity | 15 | 0.06% |
| temperature | 15 | 0.06% |
| medical condition | 14 | 0.06% |
| event_name | 14 | 0.06% |
| legal document | 13 | 0.05% |
| currency | 12 | 0.05% |
| item | 12 | 0.05% |
| medical_condition | 12 | 0.05% |
| username | 11 | 0.05% |
| title | 10 | 0.04% |
| military_vehicle | 10 | 0.04% |
| industry | 10 | 0.04% |
| pathogen | 10 | 0.04% |
| celestial_body | 9 | 0.04% |
| legal provision | 9 | 0.04% |
| animal | 9 | 0.04% |
| social_group | 9 | 0.04% |
| project | 9 | 0.04% |
| munition | 9 | 0.04% |
| system | 8 | 0.03% |
| exam | 8 | 0.03% |
| armed_group | 8 | 0.03% |
| weather_condition | 8 | 0.03% |
| material | 7 | 0.03% |
| area | 7 | 0.03% |
| character | 7 | 0.03% |
| military_unit | 7 | 0.03% |
| weather_phenomenon | 7 | 0.03% |
| discipline | 7 | 0.03% |
| legal reference | 7 | 0.03% |
| technology | 6 | 0.02% |
| website | 6 | 0.02% |
| species | 6 | 0.02% |
| military_group | 6 | 0.02% |
| organism | 5 | 0.02% |
| language | 5 | 0.02% |
| percent | 5 | 0.02% |
| ethnic_group | 5 | 0.02% |
| historical event | 5 | 0.02% |
| exhibition | 5 | 0.02% |
| game | 5 | 0.02% |
| activity | 5 | 0.02% |
| component | 5 | 0.02% |
| legal_provision | 5 | 0.02% |
| legislation | 5 | 0.02% |
| route | 5 | 0.02% |
| firework | 5 | 0.02% |
| ethnic group | 5 | 0.02% |
| military equipment | 5 | 0.02% |
| service | 5 | 0.02% |
| song | 5 | 0.02% |
| status | 4 | 0.02% |
| zodiac_sign | 4 | 0.02% |
| distance | 4 | 0.02% |
| account number | 4 | 0.02% |
| condition | 4 | 0.02% |
| medical device | 4 | 0.02% |
| color | 4 | 0.02% |
| military unit | 4 | 0.02% |
| measure | 4 | 0.02% |
| medication | 4 | 0.02% |
| media type | 4 | 0.02% |
| rank | 4 | 0.02% |
| music_group | 4 | 0.02% |
| armed group | 3 | 0.01% |
| media | 3 | 0.01% |
| software | 3 | 0.01% |
| breed | 3 | 0.01% |
| scientific_phenomenon | 3 | 0.01% |
| galaxy | 3 | 0.01% |
| event name | 3 | 0.01% |
| treatment | 3 | 0.01% |
| religion | 3 | 0.01% |
| legal article | 3 | 0.01% |
| round | 3 | 0.01% |
| section | 3 | 0.01% |
| creative work | 3 | 0.01% |
| military_operation | 3 | 0.01% |
| artwork | 3 | 0.01% |
| show | 3 | 0.01% |
| statute | 3 | 0.01% |
| sports team | 3 | 0.01% |
| social network | 3 | 0.01% |
| legal_document | 3 | 0.01% |
| platform | 3 | 0.01% |
| competition stage | 3 | 0.01% |
| cadastral number | 3 | 0.01% |
| sports_event | 3 | 0.01% |
| cryptocurrency | 3 | 0.01% |
| festival | 3 | 0.01% |
| plant_part | 3 | 0.01% |
| medal | 3 | 0.01% |
| sports event | 2 | 0.01% |
| malware | 2 | 0.01% |
| book | 2 | 0.01% |
| instrument | 2 | 0.01% |
| domain | 2 | 0.01% |
| deity | 2 | 0.01% |
| initiative | 2 | 0.01% |
| email | 2 | 0.01% |
| legal_act | 2 | 0.01% |
| campaign | 2 | 0.01% |
| role | 2 | 0.01% |
| weight_class | 2 | 0.01% |
| legal charge | 2 | 0.01% |
| weight | 2 | 0.01% |
| people | 2 | 0.01% |
| identifier | 2 | 0.01% |
| injury | 2 | 0.01% |
| ranking | 2 | 0.01% |
| cultural_practice | 2 | 0.01% |
| weight category | 2 | 0.01% |
| contest | 2 | 0.01% |
| legal instrument | 2 | 0.01% |
| government | 2 | 0.01% |
| work of art | 2 | 0.01% |
| storm | 2 | 0.01% |
| phone_number | 2 | 0.01% |
| contact | 1 | 0.00% |
| series | 1 | 0.00% |
| political process | 1 | 0.00% |
| celestial body | 1 | 0.00% |
| zodiac sign | 1 | 0.00% |
| ethnicity | 1 | 0.00% |
| legal code | 1 | 0.00% |
| scientific_theory | 1 | 0.00% |
| galaxy_cluster | 1 | 0.00% |
| phone number | 1 | 0.00% |
| bank code | 1 | 0.00% |
| legal_article | 1 | 0.00% |
| nomination | 1 | 0.00% |
| drug | 1 | 0.00% |
| benchmark | 1 | 0.00% |
| season | 1 | 0.00% |
| cultural work | 1 | 0.00% |
| standard | 1 | 0.00% |
| speech | 1 | 0.00% |
| regulation | 1 | 0.00% |
| medium | 1 | 0.00% |
| legal case | 1 | 0.00% |
| anniversary | 1 | 0.00% |
| age rating | 1 | 0.00% |
| sports league | 1 | 0.00% |
| schedule | 1 | 0.00% |
| brand | 1 | 0.00% |
| registry | 1 | 0.00% |
| card | 1 | 0.00% |
| index | 1 | 0.00% |
| legal_code | 1 | 0.00% |
| category | 1 | 0.00% |
| social_handle | 1 | 0.00% |
| policy | 1 | 0.00% |
| honor | 1 | 0.00% |
| criminal group | 1 | 0.00% |
| nickname | 1 | 0.00% |
| missile | 1 | 0.00% |
| demonym | 1 | 0.00% |
| historical period | 1 | 0.00% |
| punishment | 1 | 0.00% |
| political affiliation | 1 | 0.00% |
| collection | 1 | 0.00% |
| hashtag | 1 | 0.00% |
| energy | 1 | 0.00% |
| object | 1 | 0.00% |
| alert_level | 1 | 0.00% |
| scale | 1 | 0.00% |
| operation | 1 | 0.00% |
| genre | 1 | 0.00% |
| benefit | 1 | 0.00% |
| conflict | 1 | 0.00% |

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
| prize | 6 | 0.20% |
| website | 6 | 0.20% |
| indicator | 6 | 0.20% |
| quantity | 6 | 0.20% |
| animal breed | 6 | 0.20% |
| aircraft | 5 | 0.17% |
| disease | 5 | 0.17% |
| military force | 5 | 0.17% |
| drug | 5 | 0.17% |
| phone | 4 | 0.13% |
| project | 4 | 0.13% |
| award | 4 | 0.13% |
| program | 4 | 0.13% |
| measurement | 4 | 0.13% |
| equipment | 4 | 0.13% |
| duration | 3 | 0.10% |
| military_unit | 3 | 0.10% |
| festival | 3 | 0.10% |
| technology | 3 | 0.10% |
| pathogen | 3 | 0.10% |
| weather | 3 | 0.10% |
| law | 3 | 0.10% |
| operation | 3 | 0.10% |
| feature | 3 | 0.10% |
| symptom | 3 | 0.10% |
| condition | 3 | 0.10% |
| kinship | 3 | 0.10% |
| job_title | 2 | 0.07% |
| media_outlet | 2 | 0.07% |
| geopolitical_entity | 2 | 0.07% |
| cryptocurrency | 2 | 0.07% |
| nationality | 2 | 0.07% |
| award category | 2 | 0.07% |
| legal provision | 2 | 0.07% |
| military unit | 2 | 0.07% |
| report | 2 | 0.07% |
| family | 2 | 0.07% |
| substance | 2 | 0.07% |
| material | 2 | 0.07% |
| sports event | 2 | 0.07% |
| ordinal | 1 | 0.03% |
| conference | 1 | 0.03% |
| odds | 1 | 0.03% |
| percentage | 1 | 0.03% |
| publication | 1 | 0.03% |
| legal_provision | 1 | 0.03% |
| area | 1 | 0.03% |
| holiday | 1 | 0.03% |
| promo_code | 1 | 0.03% |
| media | 1 | 0.03% |
| phone_number | 1 | 0.03% |
| agreement | 1 | 0.03% |
| social media handle | 1 | 0.03% |
| score | 1 | 0.03% |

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
| percent | 9 | 0.29% |
| nationality | 8 | 0.26% |
| media_outlet | 7 | 0.23% |
| job_title | 7 | 0.23% |
| artwork | 7 | 0.23% |
| route | 6 | 0.19% |
| injury | 6 | 0.19% |
| law | 5 | 0.16% |
| temperature | 5 | 0.16% |
| ordnance | 5 | 0.16% |
| disease | 5 | 0.16% |
| technology | 4 | 0.13% |
| phone | 4 | 0.13% |
| phenomenon | 4 | 0.13% |
| vessel | 4 | 0.13% |
| event name | 4 | 0.13% |
| ordinal | 3 | 0.10% |
| area | 3 | 0.10% |
| legislation | 3 | 0.10% |
| legal reference | 3 | 0.10% |
| commodity | 3 | 0.10% |
| court | 3 | 0.10% |
| category | 3 | 0.10% |
| duration | 3 | 0.10% |
| demographic | 3 | 0.10% |
| art_movement | 3 | 0.10% |
| demonym | 2 | 0.06% |
| weather | 2 | 0.06% |
| designation | 2 | 0.06% |
| service | 2 | 0.06% |
| medication | 2 | 0.06% |
| index | 2 | 0.06% |
| age rating | 2 | 0.06% |
| project | 2 | 0.06% |
| group | 2 | 0.06% |
| legal instrument | 2 | 0.06% |
| currency | 2 | 0.06% |
| program | 1 | 0.03% |
| animal | 1 | 0.03% |
| operation | 1 | 0.03% |
| political party | 1 | 0.03% |
| medical condition | 1 | 0.03% |
| measurement | 1 | 0.03% |
| agreement | 1 | 0.03% |
| condition | 1 | 0.03% |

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
| performed_by | 3 | 0.06% |
| owns_stake_in | 3 | 0.06% |
| founder_of | 2 | 0.04% |
| operated_by | 2 | 0.04% |
| issued_by | 2 | 0.04% |
| transferred_to | 2 | 0.04% |
| visible_from | 2 | 0.04% |
| reports | 2 | 0.04% |
| spokesperson_of | 2 | 0.04% |
| plays_for | 2 | 0.04% |
| sibling_of | 2 | 0.04% |
| accompanies | 2 | 0.04% |
| intended_for | 2 | 0.04% |
| quotes | 2 | 0.04% |
| nominated_by | 2 | 0.04% |
| reported_via | 2 | 0.04% |
| based_on | 2 | 0.04% |
| plays_role | 2 | 0.04% |
| diagnosed_with | 2 | 0.04% |
| treated_by | 2 | 0.04% |
| rescued | 2 | 0.04% |
| nationality | 2 | 0.04% |
| student_of | 2 | 0.04% |
| friend_of | 2 | 0.04% |
| seeded_as | 2 | 0.04% |
| supported_by | 2 | 0.04% |
| met_with | 2 | 0.04% |
| source_of | 2 | 0.04% |
| lawyer_of | 2 | 0.04% |
| awarded | 2 | 0.04% |
| held_at | 2 | 0.04% |
| competed_against | 2 | 0.04% |
| produces | 2 | 0.04% |
| ranked_above | 2 | 0.04% |
| accused_by | 2 | 0.04% |
| reported_on | 2 | 0.04% |
| guardian_of | 2 | 0.04% |
| symbol_of | 2 | 0.04% |
| amends | 2 | 0.04% |
| defeated | 2 | 0.04% |
| compiled_by | 2 | 0.04% |
| reviewed_by | 2 | 0.04% |
| head_of | 2 | 0.04% |
| origin_from | 2 | 0.04% |
| connects | 2 | 0.04% |
| controls | 2 | 0.04% |
| authored_by | 2 | 0.04% |
| mother_of | 2 | 0.04% |
| identified_as | 2 | 0.04% |
| performs_at | 2 | 0.04% |
| built_by | 2 | 0.04% |
| charged_with | 2 | 0.04% |
| has_role | 2 | 0.04% |
| born_on | 2 | 0.04% |
| selected_by | 2 | 0.04% |
| studied_at | 2 | 0.04% |
| inspired_by | 2 | 0.04% |
| corefers_to | 2 | 0.04% |
| reports_to | 2 | 0.04% |
| performs | 2 | 0.04% |
| stated_to | 2 | 0.04% |
| co_founded | 2 | 0.04% |
| has_activity | 2 | 0.04% |
| predecessor_of | 2 | 0.04% |
| hosted | 1 | 0.02% |
| detained_in | 1 | 0.02% |
| arrested_at | 1 | 0.02% |
| made_from | 1 | 0.02% |
| purchases_from | 1 | 0.02% |
| concerns | 1 | 0.02% |
| operates | 1 | 0.02% |
| formerly_worked_for | 1 | 0.02% |
| coach_of | 1 | 0.02% |
| has_alias | 1 | 0.02% |
| departs_from | 1 | 0.02% |
| travels_to | 1 | 0.02% |
| sentenced_by | 1 | 0.02% |
| attributed_to | 1 | 0.02% |
| plays_at | 1 | 0.02% |
| sponsor_of | 1 | 0.02% |
| visits | 1 | 0.02% |
| produced_by | 1 | 0.02% |
| authored | 1 | 0.02% |
| organizes | 1 | 0.02% |
| co_produced_with | 1 | 0.02% |
| releases | 1 | 0.02% |
| recipient_of | 1 | 0.02% |
| name_variant_of | 1 | 0.02% |
| reported_to | 1 | 0.02% |
| has_stake_in | 1 | 0.02% |
| commented_to | 1 | 0.02% |
| age_of | 1 | 0.02% |
| cooperates_with | 1 | 0.02% |
| treated_at | 1 | 0.02% |
| victim_of | 1 | 0.02% |
| transferred_authority_to | 1 | 0.02% |
| representative_of | 1 | 0.02% |
| reports_statement | 1 | 0.02% |
| signed_by | 1 | 0.02% |
| destination_of | 1 | 0.02% |
| offers | 1 | 0.02% |
| mentored_by | 1 | 0.02% |
| buried_in | 1 | 0.02% |
| occurs_on | 1 | 0.02% |
| occurs_during | 1 | 0.02% |
| separated_from | 1 | 0.02% |
| timed_to | 1 | 0.02% |
| honored_by | 1 | 0.02% |
| exhibited_at | 1 | 0.02% |
| held_in | 1 | 0.02% |
| publishes_on | 1 | 0.02% |
| has_handle | 1 | 0.02% |
| succeeded_by | 1 | 0.02% |
| detained_at | 1 | 0.02% |
| designed_by | 1 | 0.02% |
| creator_of | 1 | 0.02% |
| editor_of | 1 | 0.02% |
| bound_for | 1 | 0.02% |
| speaks_for | 1 | 0.02% |
| reader_of | 1 | 0.02% |
| listed_by | 1 | 0.02% |
| communicated_via | 1 | 0.02% |
| located_at | 1 | 0.02% |
| recovered_using | 1 | 0.02% |
| nicknamed | 1 | 0.02% |
| produced | 1 | 0.02% |
| charged_under | 1 | 0.02% |
| contact_for | 1 | 0.02% |
| served_under | 1 | 0.02% |
| will_chair | 1 | 0.02% |
| submitted_to | 1 | 0.02% |
| named | 1 | 0.02% |
| compared_with | 1 | 0.02% |
| convicted_by | 1 | 0.02% |
| upheld_by | 1 | 0.02% |
| succeeded | 1 | 0.02% |
| accused | 1 | 0.02% |
| resides_in | 1 | 0.02% |
| traveled_via | 1 | 0.02% |
| lends_to | 1 | 0.02% |
| former_position | 1 | 0.02% |
| candidate_for | 1 | 0.02% |
| commemorates | 1 | 0.02% |
| planned_to_join | 1 | 0.02% |
| previously_held | 1 | 0.02% |
| established_by | 1 | 0.02% |
| investigated_by | 1 | 0.02% |
| filed_with | 1 | 0.02% |
| staged_at | 1 | 0.02% |
| transfer_to | 1 | 0.02% |
| adopted_by | 1 | 0.02% |
| native_of | 1 | 0.02% |
| substituted_for | 1 | 0.02% |
| acquaintance_of | 1 | 0.02% |
| preparing_for_role | 1 | 0.02% |
| leads | 1 | 0.02% |
| ranked_in | 1 | 0.02% |
| south_of | 1 | 0.02% |
| sourced_from | 1 | 0.02% |
| accompanied_by | 1 | 0.02% |
| interviewed | 1 | 0.02% |
| broadcast_on | 1 | 0.02% |
| asked_about | 1 | 0.02% |
| initiated | 1 | 0.02% |
| reports_in | 1 | 0.02% |
| threatens | 1 | 0.02% |
| filed_claim_against | 1 | 0.02% |
| lost_to | 1 | 0.02% |
| exited | 1 | 0.02% |
| displaced_from | 1 | 0.02% |
| threatened_with_lawsuit | 1 | 0.02% |
| accused_of | 1 | 0.02% |
| seeks | 1 | 0.02% |
| launched | 1 | 0.02% |
| provides_access_to | 1 | 0.02% |
| provides | 1 | 0.02% |
| aspired_to_join | 1 | 0.02% |
| previously_affiliated_with | 1 | 0.02% |
| died_in | 1 | 0.02% |
| arrived_from | 1 | 0.02% |
| registered_in | 1 | 0.02% |
| announced_by | 1 | 0.02% |
| former_title | 1 | 0.02% |
| conducted_by | 1 | 0.02% |
| proposed_by | 1 | 0.02% |
| applied_to | 1 | 0.02% |
| competed_with | 1 | 0.02% |
| younger_than | 1 | 0.02% |
| aligned_with | 1 | 0.02% |
| depicted_in | 1 | 0.02% |
| photographed_by | 1 | 0.02% |
| no_longer_shareholder_of | 1 | 0.02% |
| informed | 1 | 0.02% |
| mentor_of | 1 | 0.02% |
| works_at | 1 | 0.02% |
| originated_in | 1 | 0.02% |
| formed_from | 1 | 0.02% |
| filed_complaint_against | 1 | 0.02% |
| started_in | 1 | 0.02% |
| destination | 1 | 0.02% |
| shareholder_of | 1 | 0.02% |
| worked_for | 1 | 0.02% |
| founded | 1 | 0.02% |
| has_capital | 1 | 0.02% |
| premiered_at | 1 | 0.02% |
| conducted | 1 | 0.02% |
| headed_to | 1 | 0.02% |
| evaluates | 1 | 0.02% |
| holder_of | 1 | 0.02% |
| sues | 1 | 0.02% |
| awarded_in | 1 | 0.02% |
| related_to | 1 | 0.02% |
| sponsored_by | 1 | 0.02% |
| gave_interview_to | 1 | 0.02% |
| acquires_stake_in | 1 | 0.02% |
| advisor_to | 1 | 0.02% |
| convicted_of | 1 | 0.02% |
| sentenced_to | 1 | 0.02% |
| previously_reported_by | 1 | 0.02% |
| former_spouse_of | 1 | 0.02% |
| worked_at | 1 | 0.02% |
| funded | 1 | 0.02% |
| negotiated_with | 1 | 0.02% |
| advised | 1 | 0.02% |
| will_meet | 1 | 0.02% |
| controlled_by | 1 | 0.02% |
| transferred_from | 1 | 0.02% |
| accompanied | 1 | 0.02% |
| owes | 1 | 0.02% |
| survived | 1 | 0.02% |
| has_theme | 1 | 0.02% |
| submitted_by | 1 | 0.02% |
| received_by | 1 | 0.02% |
| compatriot_of | 1 | 0.02% |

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
| died_of | 1 | 0.16% |
| cited_by | 1 | 0.16% |
| met_with | 1 | 0.16% |
| has_occupation | 1 | 0.16% |
| commissioned_by | 1 | 0.16% |
| prepared_by | 1 | 0.16% |
| timed_to | 1 | 0.16% |
| assisted | 1 | 0.16% |
| contacted | 1 | 0.16% |
| communicated_with | 1 | 0.16% |
| cooperates_with | 1 | 0.16% |
| adopted_by | 1 | 0.16% |
| manufacturer_of | 1 | 0.16% |
| based_on | 1 | 0.16% |
| runs | 1 | 0.16% |
| abbreviation_of | 1 | 0.16% |
| has_job_title | 1 | 0.16% |
| developed_by | 1 | 0.16% |
| detained_in | 1 | 0.16% |
| charged_under | 1 | 0.16% |
| quoted_by | 1 | 0.16% |
| originated_from | 1 | 0.16% |
| captain_of | 1 | 0.16% |
| broadcast_on | 1 | 0.16% |
| predecessor_of | 1 | 0.16% |
| played_against | 1 | 0.16% |
| appeared_on | 1 | 0.16% |
| uncle_of | 1 | 0.16% |
| searches_for | 1 | 0.16% |
| has_condition | 1 | 0.16% |
| created_by | 1 | 0.16% |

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
| founder_of | 1 | 0.16% |
| holds_office | 1 | 0.16% |
| also_known_as | 1 | 0.16% |
| located_near | 1 | 0.16% |
| crashed_near | 1 | 0.16% |
| communicated_with | 1 | 0.16% |
| compiled_by | 1 | 0.16% |
| directed_by | 1 | 0.16% |
| composed_music_for | 1 | 0.16% |
| driver_of | 1 | 0.16% |
| passenger_of | 1 | 0.16% |
| resident_of | 1 | 0.16% |
| initiated_by | 1 | 0.16% |
| operator_of | 1 | 0.16% |
| must_repay | 1 | 0.16% |
| authored_by | 1 | 0.16% |
| arranged_by | 1 | 0.16% |
| investigated_by | 1 | 0.16% |
| friend_of | 1 | 0.16% |
| born_in | 1 | 0.16% |
| born_on | 1 | 0.16% |
| graduated_from | 1 | 0.16% |
| organized_by | 1 | 0.16% |
| depicts | 1 | 0.16% |
| exhibited_at | 1 | 0.16% |
| provided_by | 1 | 0.16% |
| photographed_by | 1 | 0.16% |
| abbreviation_of | 1 | 0.16% |
| reports_data | 1 | 0.16% |
| transferred_to | 1 | 0.16% |

### Classifications

**train, actionability.** Majority class 92.8% of 797 answers. The marginal is `true_label`, not the menu.

#### train actionability

| label | count | share |
| --- | --- | --- |
| informational | 740 | 92.85% |
| advisory | 52 | 6.52% |
| requires action | 5 | 0.63% |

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
| announcement | 7 | 0.88% |
| advertisement | 6 | 0.75% |
| review | 2 | 0.25% |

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
| legal | 6 | 0.75% |
| technical | 2 | 0.25% |

**train, risk_level.** Majority class 42.3% of 796 answers. The marginal is `true_label`, not the menu.

#### train risk_level

| label | count | share |
| --- | --- | --- |
| none | 337 | 42.34% |
| low | 285 | 35.80% |
| moderate | 155 | 19.47% |
| high | 19 | 2.39% |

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
| timeless | 3 | 0.38% |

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
| technology | 14 | 1.76% |
| science | 7 | 0.88% |
| agriculture | 6 | 0.75% |

**train, urgency.** Majority class 90.0% of 797 answers. The marginal is `true_label`, not the menu.

#### train urgency

| label | count | share |
| --- | --- | --- |
| routine | 717 | 89.96% |
| elevated | 73 | 9.16% |
| urgent | 7 | 0.88% |

**val, actionability.** Majority class 94.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val actionability

| label | count | share |
| --- | --- | --- |
| informational | 94 | 94.00% |
| advisory | 5 | 5.00% |
| requires action | 1 | 1.00% |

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
| advertisement | 2 | 2.00% |
| opinion | 1 | 1.00% |
| review | 1 | 1.00% |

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
| high | 4 | 4.00% |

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
| technology | 2 | 2.00% |
| agriculture | 1 | 1.00% |
| finance | 1 | 1.00% |
| science | 1 | 1.00% |

**val, urgency.** Majority class 86.0% of 100 answers. The marginal is `true_label`, not the menu.

#### val urgency

| label | count | share |
| --- | --- | --- |
| routine | 86 | 86.00% |
| elevated | 12 | 12.00% |
| urgent | 2 | 2.00% |

**test, actionability.** Majority class 97.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test actionability

| label | count | share |
| --- | --- | --- |
| informational | 98 | 97.03% |
| advisory | 3 | 2.97% |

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
| speculative | 1 | 0.99% |

**test, document_genre.** Majority class 95.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test document_genre

| label | count | share |
| --- | --- | --- |
| news report | 96 | 95.05% |
| opinion | 2 | 1.98% |
| review | 2 | 1.98% |
| advertisement | 1 | 0.99% |

**test, formality.** Majority class 96.0% of 101 answers. The marginal is `true_label`, not the menu.

#### test formality

| label | count | share |
| --- | --- | --- |
| formal | 97 | 96.04% |
| informal | 4 | 3.96% |

**test, language_register.** Majority class 94.1% of 101 answers. The marginal is `true_label`, not the menu.

#### test language_register

| label | count | share |
| --- | --- | --- |
| plain | 95 | 94.06% |
| colloquial | 4 | 3.96% |
| technical | 2 | 1.98% |

**test, risk_level.** Majority class 47.5% of 101 answers. The marginal is `true_label`, not the menu.

#### test risk_level

| label | count | share |
| --- | --- | --- |
| none | 48 | 47.52% |
| low | 33 | 32.67% |
| moderate | 19 | 18.81% |
| high | 1 | 0.99% |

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
| technology | 1 | 0.99% |
| education | 1 | 0.99% |
| agriculture | 1 | 0.99% |
| science | 1 | 0.99% |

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
| accident_statistics | place | 1 | 100.00% |
| accident_statistics | period | 1 | 100.00% |
| accident_statistics | count | 1 | 100.00% |
| accident_statistics | fatalities | 1 | 100.00% |
| accident_statistics | injuries | 1 | 100.00% |
| accident_statistics | record_metadata | none |  |
| activist_plan | actors | 1 | 100.00% |
| activist_plan | intent | 1 | 100.00% |
| activist_plan | place | 1 | 100.00% |
| activist_plan | record_metadata | none |  |
| administrative_penalty | offense | 1 | 50.00% |
| administrative_penalty | fine | 1 | 50.00% |
| administrative_penalty | license_suspension | 1 | 50.00% |
| administrative_penalty | subjects | 1 | 50.00% |
| administrative_penalty | other_subject | 1 | 50.00% |
| administrative_penalty | amount | 1 | 50.00% |
| administrative_penalty | legal_basis | 1 | 50.00% |
| administrative_penalty | statute | 1 | 50.00% |
| administrative_penalty | record_metadata | none |  |
| advertisement_notice | advertiser | 1 | 100.00% |
| advertisement_notice | service | 1 | 100.00% |
| advertisement_notice | place | 1 | 100.00% |
| advertisement_notice | warning | 1 | 100.00% |
| advertisement_notice | city | 1 | 100.00% |
| advertisement_notice | record_metadata | none |  |
| agreement | subject | 2 | 66.67% |
| agreement | document | 1 | 33.33% |
| agreement | parties | 1 | 33.33% |
| agreement | party_a | 1 | 33.33% |
| agreement | party_b | 1 | 33.33% |
| agreement | term | 1 | 33.33% |
| agreement | time | 1 | 33.33% |
| agreement | record_metadata | none |  |
| agreement_profile | name | 1 | 100.00% |
| agreement_profile | signed | 1 | 100.00% |
| agreement_profile | implementation_start | 1 | 100.00% |
| agreement_profile | record_metadata | none |  |
| agreement_record | name | 1 | 100.00% |
| agreement_record | time | 1 | 100.00% |
| agreement_record | record_metadata | none |  |
| agreement_terms | place | 1 | 100.00% |
| agreement_terms | date | 1 | 100.00% |
| agreement_terms | opec_cut | 1 | 100.00% |
| agreement_terms | non_opec_cut | 1 | 100.00% |
| agreement_terms | total_cut | 1 | 100.00% |
| agreement_terms | russia_cut | 1 | 100.00% |
| agreement_terms | record_metadata | none |  |
| aid_action | agent | 1 | 100.00% |
| aid_action | actions | 1 | 100.00% |
| aid_action | cargo | 1 | 100.00% |
| aid_action | recipients | 1 | 100.00% |
| aid_action | places | 1 | 100.00% |
| aid_action | record_metadata | none |  |
| aid_flight | carrier | 1 | 100.00% |
| aid_flight | destination | 1 | 100.00% |
| aid_flight | cargo | 1 | 100.00% |
| aid_flight | channel | 1 | 100.00% |
| aid_flight | record_metadata | none |  |
| amnesty_report | group | 1 | 100.00% |
| amnesty_report | place | 1 | 100.00% |
| amnesty_report | place_2 | 1 | 100.00% |
| amnesty_report | province | 1 | 100.00% |
| amnesty_report | authority | 1 | 100.00% |
| amnesty_report | source | 1 | 100.00% |
| amnesty_report | record_metadata | none |  |
| apartment_listing | city | 6 | 100.00% |
| apartment_listing | type | 6 | 100.00% |
| apartment_listing | area | 6 | 100.00% |
| apartment_listing | price | 6 | 100.00% |
| apartment_listing | district | 2 | 33.33% |
| apartment_listing | street | 2 | 33.33% |
| apartment_listing | place | 1 | 16.67% |
| apartment_listing | address | 1 | 16.67% |
| apartment_listing | record_metadata | none |  |
| appearance | person | 1 | 100.00% |
| appearance | place | 1 | 100.00% |
| appearance | event | 1 | 100.00% |
| appearance | record_metadata | none |  |
| appointment | appointee | 8 | 88.89% |
| appointment | position | 7 | 77.78% |
| appointment | date | 3 | 33.33% |
| appointment | place | 3 | 33.33% |
| appointment | appointing_body | 2 | 22.22% |
| appointment | principal | 2 | 22.22% |
| appointment | time | 2 | 22.22% |
| appointment | full_name | 1 | 11.11% |
| appointment | appointed_by | 1 | 11.11% |
| appointment | previous_position | 1 | 11.11% |
| appointment | authority | 1 | 11.11% |
| appointment | organization | 1 | 11.11% |
| appointment | issuer | 1 | 11.11% |
| appointment | appointer | 1 | 11.11% |
| appointment | instrument | 1 | 11.11% |
| appointment | appointees | 1 | 11.11% |
| appointment | legal_basis | 1 | 11.11% |
| appointment | start_date | 1 | 11.11% |
| appointment | jurisdiction | 1 | 11.11% |
| appointment | office | 1 | 11.11% |
| appointment | announcer | 1 | 11.11% |
| appointment | record_metadata | none |  |
| approval_rating | body | 3 | 75.00% |
| approval_rating | rating | 2 | 50.00% |
| approval_rating | from | 2 | 50.00% |
| approval_rating | to | 2 | 50.00% |
| approval_rating | office | 1 | 25.00% |
| approval_rating | from_time | 1 | 25.00% |
| approval_rating | to_time | 1 | 25.00% |
| approval_rating | record_metadata | none |  |
| arrest_report | defendants | 1 | 100.00% |
| arrest_report | place_of_arrest | 1 | 100.00% |
| arrest_report | time | 1 | 100.00% |
| arrest_report | charges | 1 | 100.00% |
| arrest_report | court | 1 | 100.00% |
| arrest_report | term | 1 | 100.00% |
| arrest_report | detention_facility | 1 | 100.00% |
| arrest_report | record_metadata | none |  |
| article_byline | author | 1 | 100.00% |
| article_byline | place | 1 | 100.00% |
| article_byline | date | 1 | 100.00% |
| article_byline | outlet | 1 | 100.00% |
| article_byline | record_metadata | none |  |
| artwork | title | 5 | 100.00% |
| artwork | duration | 3 | 60.00% |
| artwork | place | 2 | 40.00% |
| artwork | author | 1 | 20.00% |
| artwork | time | 1 | 20.00% |
| artwork | price | 1 | 20.00% |
| artwork | location | 1 | 20.00% |
| artwork | subject | 1 | 20.00% |
| artwork | alias | 1 | 20.00% |
| artwork | record_metadata | none |  |
| asset_listing | resort | 1 | 100.00% |
| asset_listing | stadium | 1 | 100.00% |
| asset_listing | arena | 1 | 100.00% |
| asset_listing | other | 1 | 100.00% |
| asset_listing | place | 1 | 100.00% |
| asset_listing | status | 1 | 100.00% |
| asset_listing | record_metadata | none |  |
| asset_withdrawal | agent | 1 | 100.00% |
| asset_withdrawal | club | 1 | 100.00% |
| asset_withdrawal | assets | 1 | 100.00% |
| asset_withdrawal | record_metadata | none |  |
| atmospheric_reading | pressure | 1 | 100.00% |
| atmospheric_reading | night_humidity | 1 | 100.00% |
| atmospheric_reading | day_humidity | 1 | 100.00% |
| atmospheric_reading | record_metadata | none |  |
| authorization_limit | authorizer | 1 | 100.00% |
| authorization_limit | recipient | 1 | 100.00% |
| authorization_limit | limit | 1 | 100.00% |
| authorization_limit | destination | 1 | 100.00% |
| authorization_limit | record_metadata | none |  |
| average_income | period | 1 | 100.00% |
| average_income | amount | 1 | 100.00% |
| average_income | ratio_to_minimum | 1 | 100.00% |
| average_income | record_metadata | none |  |
| award_ceremony | date | 1 | 100.00% |
| award_ceremony | time | 1 | 100.00% |
| award_ceremony | venue | 1 | 100.00% |
| award_ceremony | address | 1 | 100.00% |
| award_ceremony | building | 1 | 100.00% |
| award_ceremony | floor | 1 | 100.00% |
| award_ceremony | record_metadata | none |  |
| award_listing | prize | 1 | 100.00% |
| award_listing | source | 1 | 100.00% |
| award_listing | record_metadata | none |  |
| award_notice | recipient | 1 | 100.00% |
| award_notice | year | 1 | 100.00% |
| award_notice | prize_amount | 1 | 100.00% |
| award_notice | lecture_deadline | 1 | 100.00% |
| award_notice | awarding_body | 1 | 100.00% |
| award_notice | record_metadata | none |  |
| award_record | recipient | 3 | 100.00% |
| award_record | issuer | 2 | 66.67% |
| award_record | award | 1 | 33.33% |
| award_record | date | 1 | 33.33% |
| award_record | title | 1 | 33.33% |
| award_record | reason | 1 | 33.33% |
| award_record | place | 1 | 33.33% |
| award_record | year | 1 | 33.33% |
| award_record | presenter | 1 | 33.33% |
| award_record | record_metadata | none |  |
| award_result | winner | 4 | 100.00% |
| award_result | category | 3 | 75.00% |
| award_result | prize | 2 | 50.00% |
| award_result | work | 2 | 50.00% |
| award_result | contest | 1 | 25.00% |
| award_result | nomination | 1 | 25.00% |
| award_result | year | 1 | 25.00% |
| award_result | record_metadata | none |  |
| award_winner | category | 11 | 100.00% |
| award_winner | winner | 11 | 100.00% |
| award_winner | work | 3 | 27.27% |
| award_winner | record_metadata | none |  |
| benefit_amounts | minimum_amount | 1 | 100.00% |
| benefit_amounts | maximum_amount | 1 | 100.00% |
| benefit_amounts | year | 1 | 100.00% |
| benefit_amounts | comparison_year | 1 | 100.00% |
| benefit_amounts | record_metadata | none |  |
| benefit_program | recipients | 1 | 100.00% |
| benefit_program | annual_amount | 1 | 100.00% |
| benefit_program | monthly_amount | 1 | 100.00% |
| benefit_program | daily_amount | 1 | 100.00% |
| benefit_program | payment_card | 1 | 100.00% |
| benefit_program | expiry | 1 | 100.00% |
| benefit_program | planned_launch | 1 | 100.00% |
| benefit_program | full_operation | 1 | 100.00% |
| benefit_program | beneficiary_count | 1 | 100.00% |
| benefit_program | budget | 1 | 100.00% |
| benefit_program | sponsor | 1 | 100.00% |
| benefit_program | record_metadata | none |  |
| bill_profile | number | 1 | 50.00% |
| bill_profile | author | 1 | 50.00% |
| bill_profile | initiators | 1 | 50.00% |
| bill_profile | proposal | 1 | 50.00% |
| bill_profile | introduced | 1 | 50.00% |
| bill_profile | rationale | 1 | 50.00% |
| bill_profile | selection_body | 1 | 50.00% |
| bill_profile | record_metadata | none |  |
| bill_proposal | legislature | 1 | 100.00% |
| bill_proposal | coauthor | 1 | 100.00% |
| bill_proposal | proposal | 1 | 100.00% |
| bill_proposal | record_metadata | none |  |
| bill_status | number | 1 | 100.00% |
| bill_status | title | 1 | 100.00% |
| bill_status | authors_count | 1 | 100.00% |
| bill_status | status_note | 1 | 100.00% |
| bill_status | record_metadata | none |  |
| birth_announcement | child | 1 | 100.00% |
| birth_announcement | name | 1 | 100.00% |
| birth_announcement | time | 1 | 100.00% |
| birth_announcement | parents | 1 | 100.00% |
| birth_announcement | record_metadata | none |  |
| board_candidate | name | 5 | 100.00% |
| board_candidate | role | 5 | 100.00% |
| board_candidate | organization | 5 | 100.00% |
| board_candidate | record_metadata | none |  |
| bout_listing | match | 1 | 100.00% |
| bout_listing | place | 1 | 100.00% |
| bout_listing | time | 1 | 100.00% |
| bout_listing | record_metadata | none |  |
| brand_item | brand | 3 | 100.00% |
| brand_item | item | 3 | 100.00% |
| brand_item | color | 1 | 33.33% |
| brand_item | record_metadata | none |  |
| broadcast_schedule | channel | 3 | 100.00% |
| broadcast_schedule | work | 2 | 66.67% |
| broadcast_schedule | dates | 2 | 66.67% |
| broadcast_schedule | place | 1 | 33.33% |
| broadcast_schedule | time | 1 | 33.33% |
| broadcast_schedule | timezone | 1 | 33.33% |
| broadcast_schedule | program | 1 | 33.33% |
| broadcast_schedule | premiere_date | 1 | 33.33% |
| broadcast_schedule | premiere_time | 1 | 33.33% |
| broadcast_schedule | schedule | 1 | 33.33% |
| broadcast_schedule | record_metadata | none |  |
| budget_impact | savings | 1 | 100.00% |
| budget_impact | horizon | 1 | 100.00% |
| budget_impact | record_metadata | none |  |
| budget_measure | organization | 1 | 100.00% |
| budget_measure | period | 1 | 100.00% |
| budget_measure | reduction_rate | 1 | 100.00% |
| budget_measure | amount | 1 | 100.00% |
| budget_measure | protected_items | 1 | 100.00% |
| budget_measure | record_metadata | none |  |
| budget_revenue | period | 3 | 100.00% |
| budget_revenue | amount | 3 | 100.00% |
| budget_revenue | record_metadata | none |  |
| budget_share | sponsor | 2 | 100.00% |
| budget_share | share | 2 | 100.00% |
| budget_share | record_metadata | none |  |
| byline | place | 3 | 100.00% |
| byline | author | 3 | 100.00% |
| byline | outlet | 2 | 66.67% |
| byline | date | 1 | 33.33% |
| byline | record_metadata | none |  |
| capital_change | company | 1 | 100.00% |
| capital_change | date | 1 | 100.00% |
| capital_change | previous_capital | 1 | 100.00% |
| capital_change | new_capital | 1 | 100.00% |
| capital_change | record_metadata | none |  |
| career_move | person | 1 | 100.00% |
| career_move | club | 1 | 100.00% |
| career_move | time | 1 | 100.00% |
| career_move | record_metadata | none |  |
| career_record | person | 1 | 100.00% |
| career_record | organization | 1 | 100.00% |
| career_record | start | 1 | 100.00% |
| career_record | position | 1 | 100.00% |
| career_record | position_start | 1 | 100.00% |
| career_record | record_metadata | none |  |
| career_stat | player | 1 | 100.00% |
| career_stat | club | 1 | 100.00% |
| career_stat | matches | 1 | 100.00% |
| career_stat | goals | 1 | 100.00% |
| career_stat | record_metadata | none |  |
| career_stint | club | 3 | 100.00% |
| career_stint | start | 2 | 66.67% |
| career_stint | end | 1 | 33.33% |
| career_stint | appearances | 1 | 33.33% |
| career_stint | seasons | 1 | 33.33% |
| career_stint | venue | 1 | 33.33% |
| career_stint | season | 1 | 33.33% |
| career_stint | record_metadata | none |  |
| cast_listing | names | 1 | 100.00% |
| cast_listing | record_metadata | none |  |
| cast_role | role | 3 | 100.00% |
| cast_role | performer | 3 | 100.00% |
| cast_role | record_metadata | none |  |
| casting_call | show | 1 | 100.00% |
| casting_call | season | 1 | 100.00% |
| casting_call | broadcaster | 1 | 100.00% |
| casting_call | contact | 1 | 100.00% |
| casting_call | region | 1 | 100.00% |
| casting_call | record_metadata | none |  |
| ceasefire_agreement | place | 1 | 100.00% |
| ceasefire_agreement | start_date | 1 | 100.00% |
| ceasefire_agreement | measure | 1 | 100.00% |
| ceasefire_agreement | record_metadata | none |  |
| ceasefire_update | new_settlements | 1 | 100.00% |
| ceasefire_update | aleppo_settlements | 1 | 100.00% |
| ceasefire_update | homs_settlements | 1 | 100.00% |
| ceasefire_update | idlib_settlements | 1 | 100.00% |
| ceasefire_update | total_settlements | 1 | 100.00% |
| ceasefire_update | place | 1 | 100.00% |
| ceasefire_update | record_metadata | none |  |
| ceremony | award | 1 | 50.00% |
| ceremony | date | 1 | 50.00% |
| ceremony | organizer | 1 | 50.00% |
| ceremony | name | 1 | 50.00% |
| ceremony | location | 1 | 50.00% |
| ceremony | occasion | 1 | 50.00% |
| ceremony | officiant | 1 | 50.00% |
| ceremony | record_metadata | none |  |
| ceremony_attendance | event | 3 | 100.00% |
| ceremony_attendance | attendee | 3 | 100.00% |
| ceremony_attendance | attendee_title | 3 | 100.00% |
| ceremony_attendance | record_metadata | none |  |
| ceremony_profile | name | 1 | 100.00% |
| ceremony_profile | alias | 1 | 100.00% |
| ceremony_profile | country | 1 | 100.00% |
| ceremony_profile | founder | 1 | 100.00% |
| ceremony_profile | first_awarded | 1 | 100.00% |
| ceremony_profile | annual_since | 1 | 100.00% |
| ceremony_profile | field | 1 | 100.00% |
| ceremony_profile | record_metadata | none |  |
| character_profile | name | 1 | 100.00% |
| character_profile | mentor | 1 | 100.00% |
| character_profile | record_metadata | none |  |
| city_group | criterion | 2 | 100.00% |
| city_group | cities | 2 | 100.00% |
| city_group | share_range | 1 | 50.00% |
| city_group | record_metadata | none |  |
| city_health_report | city | 1 | 100.00% |
| city_health_report | cases | 1 | 100.00% |
| city_health_report | period | 1 | 100.00% |
| city_health_report | change | 1 | 100.00% |
| city_health_report | high_incidence_places | 1 | 100.00% |
| city_health_report | record_metadata | none |  |
| cleaning_method | name | 5 | 100.00% |
| cleaning_method | water | 4 | 80.00% |
| cleaning_method | agent | 4 | 80.00% |
| cleaning_method | duration | 4 | 80.00% |
| cleaning_method | extra | 1 | 20.00% |
| cleaning_method | ratio | 1 | 20.00% |
| cleaning_method | record_metadata | none |  |
| clearance_operation | operator | 1 | 100.00% |
| clearance_operation | region | 1 | 100.00% |
| clearance_operation | ranges | 1 | 100.00% |
| clearance_operation | area | 1 | 100.00% |
| clearance_operation | frequency | 1 | 100.00% |
| clearance_operation | personnel | 1 | 100.00% |
| clearance_operation | equipment | 1 | 100.00% |
| clearance_operation | source | 1 | 100.00% |
| clearance_operation | record_metadata | none |  |
| clinical_finding | patient | 1 | 50.00% |
| clinical_finding | finding | 1 | 50.00% |
| clinical_finding | needed_specialist | 1 | 50.00% |
| clinical_finding | subject | 1 | 50.00% |
| clinical_finding | result | 1 | 50.00% |
| clinical_finding | comparison | 1 | 50.00% |
| clinical_finding | record_metadata | none |  |
| club_standing | club | 1 | 100.00% |
| club_standing | competition | 1 | 100.00% |
| club_standing | season | 1 | 100.00% |
| club_standing | place | 1 | 100.00% |
| club_standing | points | 1 | 100.00% |
| club_standing | record_metadata | none |  |
| club_status | club | 2 | 100.00% |
| club_status | achievement | 1 | 50.00% |
| club_status | obstacle | 1 | 50.00% |
| club_status | reason | 1 | 50.00% |
| club_status | person | 1 | 50.00% |
| club_status | status | 1 | 50.00% |
| club_status | record_metadata | none |  |
| color_trend | name | 1 | 100.00% |
| color_trend | code | 1 | 100.00% |
| color_trend | season | 1 | 100.00% |
| color_trend | record_metadata | none |  |
| comment | time | 6 | 100.00% |
| comment | author | 6 | 100.00% |
| comment | subject | 3 | 50.00% |
| comment | headline | 3 | 50.00% |
| comment | record_metadata | none |  |
| comment_thread | headline | 3 | 100.00% |
| comment_thread | time | 3 | 100.00% |
| comment_thread | author | 3 | 100.00% |
| comment_thread | record_metadata | none |  |
| commodity_quote | name | 2 | 100.00% |
| commodity_quote | price | 2 | 100.00% |
| commodity_quote | record_metadata | none |  |
| company_profile | name | 42 | 97.67% |
| company_profile | description | 8 | 18.60% |
| company_profile | parent | 6 | 13.95% |
| company_profile | founded | 6 | 13.95% |
| company_profile | activity | 5 | 11.63% |
| company_profile | revenue | 3 | 6.98% |
| company_profile | role | 3 | 6.98% |
| company_profile | product | 3 | 6.98% |
| company_profile | origin | 3 | 6.98% |
| company_profile | location | 3 | 6.98% |
| company_profile | status | 3 | 6.98% |
| company_profile | headquarters | 2 | 4.65% |
| company_profile | website | 2 | 4.65% |
| company_profile | owner | 2 | 4.65% |
| company_profile | founder | 2 | 4.65% |
| company_profile | market | 2 | 4.65% |
| company_profile | issue | 2 | 4.65% |
| company_profile | user_count | 2 | 4.65% |
| company_profile | director | 1 | 2.33% |
| company_profile | possible_fine | 1 | 2.33% |
| company_profile | portfolio | 1 | 2.33% |
| company_profile | projects_on_sale | 1 | 2.33% |
| company_profile | financial_partner | 1 | 2.33% |
| company_profile | city | 1 | 2.33% |
| company_profile | club | 1 | 2.33% |
| company_profile | revenue_year | 1 | 2.33% |
| company_profile | ancillary_share | 1 | 2.33% |
| company_profile | passengers | 1 | 2.33% |
| company_profile | max_fee_revenue | 1 | 2.33% |
| company_profile | seat_fee | 1 | 2.33% |
| company_profile | price | 1 | 2.33% |
| company_profile | descriptor | 1 | 2.33% |
| company_profile | client_of | 1 | 2.33% |
| company_profile | contractor | 1 | 2.33% |
| company_profile | ownership | 1 | 2.33% |
| company_profile | fleet_size | 1 | 2.33% |
| company_profile | deadweight | 1 | 2.33% |
| company_profile | focus | 1 | 2.33% |
| company_profile | ceo | 1 | 2.33% |
| company_profile | debt | 1 | 2.33% |
| company_profile | debt_date | 1 | 2.33% |
| company_profile | fleet | 1 | 2.33% |
| company_profile | site | 1 | 2.33% |
| company_profile | raw_material | 1 | 2.33% |
| company_profile | markets | 1 | 2.33% |
| company_profile | district | 1 | 2.33% |
| company_profile | representative | 1 | 2.33% |
| company_profile | former_founder | 1 | 2.33% |
| company_profile | current_founders | 1 | 2.33% |
| company_profile | office | 1 | 2.33% |
| company_profile | co_founder | 1 | 2.33% |
| company_profile | capital | 1 | 2.33% |
| company_profile | capital_date | 1 | 2.33% |
| company_profile | operator | 1 | 2.33% |
| company_profile | investment | 1 | 2.33% |
| company_profile | represents | 1 | 2.33% |
| company_profile | since | 1 | 2.33% |
| company_profile | amount | 1 | 2.33% |
| company_profile | reason | 1 | 2.33% |
| company_profile | company | 1 | 2.33% |
| company_profile | debt_to_aeroflot | 1 | 2.33% |
| company_profile | total_debt | 1 | 2.33% |
| company_profile | founders | 1 | 2.33% |
| company_profile | region | 1 | 2.33% |
| company_profile | record_metadata | none |  |
| compensation_claim | claimant | 1 | 100.00% |
| compensation_claim | respondent | 1 | 100.00% |
| compensation_claim | remedies | 1 | 100.00% |
| compensation_claim | record_metadata | none |  |
| competition_day | date | 1 | 100.00% |
| competition_day | day | 1 | 100.00% |
| competition_day | competition | 1 | 100.00% |
| competition_day | place | 1 | 100.00% |
| competition_day | record_metadata | none |  |
| competition_profile | name | 1 | 100.00% |
| competition_profile | parent_event | 1 | 100.00% |
| competition_profile | place | 1 | 100.00% |
| competition_profile | opening_date | 1 | 100.00% |
| competition_profile | award_date | 1 | 100.00% |
| competition_profile | participants | 1 | 100.00% |
| competition_profile | stages | 1 | 100.00% |
| competition_profile | record_metadata | none |  |
| competition_result | athlete | 23 | 76.67% |
| competition_result | medal | 9 | 30.00% |
| competition_result | place | 7 | 23.33% |
| competition_result | result | 7 | 23.33% |
| competition_result | rank | 7 | 23.33% |
| competition_result | score | 6 | 20.00% |
| competition_result | competition | 4 | 13.33% |
| competition_result | category | 3 | 10.00% |
| competition_result | team | 3 | 10.00% |
| competition_result | origin | 2 | 6.67% |
| competition_result | country | 2 | 6.67% |
| competition_result | roster | 2 | 6.67% |
| competition_result | event | 2 | 6.67% |
| competition_result | time | 2 | 6.67% |
| competition_result | teams | 2 | 6.67% |
| competition_result | date | 2 | 6.67% |
| competition_result | winner | 2 | 6.67% |
| competition_result | weight_class | 2 | 6.67% |
| competition_result | discipline | 2 | 6.67% |
| competition_result | region | 1 | 3.33% |
| competition_result | nationality | 1 | 3.33% |
| competition_result | athletes | 1 | 3.33% |
| competition_result | places | 1 | 3.33% |
| competition_result | venue | 1 | 3.33% |
| competition_result | opponent | 1 | 3.33% |
| competition_result | ranking | 1 | 3.33% |
| competition_result | record_metadata | none |  |
| concert | date | 1 | 100.00% |
| concert | time | 1 | 100.00% |
| concert | place | 1 | 100.00% |
| concert | venue | 1 | 100.00% |
| concert | host | 1 | 100.00% |
| concert | record_metadata | none |  |
| concession | group | 3 | 100.00% |
| concession | benefit | 2 | 66.67% |
| concession | sectors | 2 | 66.67% |
| concession | venue | 1 | 33.33% |
| concession | price | 1 | 33.33% |
| concession | record_metadata | none |  |
| conference | name | 1 | 100.00% |
| conference | location | 1 | 100.00% |
| conference | dates | 1 | 100.00% |
| conference | attendance | 1 | 100.00% |
| conference | record_metadata | none |  |
| construction_status | readiness | 1 | 100.00% |
| construction_status | place | 1 | 100.00% |
| construction_status | contractor | 1 | 100.00% |
| construction_status | planned_completion | 1 | 100.00% |
| construction_status | record_metadata | none |  |
| construction_tally | ditches | 1 | 100.00% |
| construction_tally | control_strips | 1 | 100.00% |
| construction_tally | fence | 1 | 100.00% |
| construction_tally | roads | 1 | 100.00% |
| construction_tally | record_metadata | none |  |
| consumer_claim | claimant | 1 | 100.00% |
| consumer_claim | remedy | 1 | 100.00% |
| consumer_claim | condition | 1 | 100.00% |
| consumer_claim | record_metadata | none |  |
| contact | phone | 3 | 100.00% |
| contact | channel | 2 | 66.67% |
| contact | name | 1 | 33.33% |
| contact | record_metadata | none |  |
| contact_channel | phone | 3 | 100.00% |
| contact_channel | platform | 2 | 66.67% |
| contact_channel | service | 1 | 33.33% |
| contact_channel | record_metadata | none |  |
| contact_info | channel | 1 | 100.00% |
| contact_info | phone | 1 | 100.00% |
| contact_info | record_metadata | none |  |
| contact_listing | organization | 1 | 100.00% |
| contact_listing | phone | 1 | 100.00% |
| contact_listing | record_metadata | none |  |
| contact_point | organization | 2 | 100.00% |
| contact_point | channel | 2 | 100.00% |
| contact_point | phone | 2 | 100.00% |
| contact_point | record_metadata | none |  |
| contact_request | organization | 1 | 100.00% |
| contact_request | phone | 1 | 100.00% |
| contact_request | alternate_phone | 1 | 100.00% |
| contact_request | record_metadata | none |  |
| content_removal | website | 2 | 100.00% |
| content_removal | removed_section | 2 | 100.00% |
| content_removal | source | 1 | 50.00% |
| content_removal | record_metadata | none |  |
| content_replacement | place | 1 | 100.00% |
| content_replacement | published_item | 1 | 100.00% |
| content_replacement | time | 1 | 100.00% |
| content_replacement | record_metadata | none |  |
| contest | name | 2 | 100.00% |
| contest | organizer | 1 | 50.00% |
| contest | stage | 1 | 50.00% |
| contest | submissions | 1 | 50.00% |
| contest | place | 1 | 50.00% |
| contest | jury | 1 | 50.00% |
| contest | final_time | 1 | 50.00% |
| contest | application_deadline | 1 | 50.00% |
| contest | age_range | 1 | 50.00% |
| contest | finalists | 1 | 50.00% |
| contest | prize_fund | 1 | 50.00% |
| contest | cash_prize | 1 | 50.00% |
| contest | record_metadata | none |  |
| contest_result | participants | 1 | 100.00% |
| contest_result | ranking | 1 | 100.00% |
| contest_result | contest | 1 | 100.00% |
| contest_result | record_metadata | none |  |
| contract | player | 1 | 100.00% |
| contract | club | 1 | 100.00% |
| contract | term | 1 | 100.00% |
| contract | status | 1 | 100.00% |
| contract | record_metadata | none |  |
| contract_extension | club | 1 | 100.00% |
| contract_extension | player | 1 | 100.00% |
| contract_extension | until | 1 | 100.00% |
| contract_extension | terms | 1 | 100.00% |
| contract_extension | salary | 1 | 100.00% |
| contract_extension | record_metadata | none |  |
| contract_negotiation | player | 1 | 100.00% |
| contract_negotiation | club | 1 | 100.00% |
| contract_negotiation | term | 1 | 100.00% |
| contract_negotiation | timeframe | 1 | 100.00% |
| contract_negotiation | speaker | 1 | 100.00% |
| contract_negotiation | record_metadata | none |  |
| contract_record | company | 2 | 100.00% |
| contract_record | amount | 1 | 50.00% |
| contract_record | unspent_advances | 1 | 50.00% |
| contract_record | status | 1 | 50.00% |
| contract_record | role | 1 | 50.00% |
| contract_record | record_metadata | none |  |
| contract_status | person | 1 | 100.00% |
| contract_status | status | 1 | 100.00% |
| contract_status | time | 1 | 100.00% |
| contract_status | record_metadata | none |  |
| contraindication | condition | 7 | 87.50% |
| contraindication | food | 4 | 50.00% |
| contraindication | reason | 1 | 12.50% |
| contraindication | product | 1 | 12.50% |
| contraindication | risk | 1 | 12.50% |
| contraindication | record_metadata | none |  |
| contribution | contributor | 2 | 100.00% |
| contribution | amount | 2 | 100.00% |
| contribution | period | 1 | 50.00% |
| contribution | date | 1 | 50.00% |
| contribution | record_metadata | none |  |
| control_status | controller | 2 | 100.00% |
| control_status | time | 2 | 100.00% |
| control_status | count | 1 | 50.00% |
| control_status | area | 1 | 50.00% |
| control_status | areas | 1 | 50.00% |
| control_status | place | 1 | 50.00% |
| control_status | record_metadata | none |  |
| correspondence | recipient | 2 | 100.00% |
| correspondence | document | 2 | 100.00% |
| correspondence | sender | 1 | 50.00% |
| correspondence | record_metadata | none |  |
| cost_estimate | amount | 2 | 100.00% |
| cost_estimate | subject | 2 | 100.00% |
| cost_estimate | record_metadata | none |  |
| country_ranking | country | 6 | 100.00% |
| country_ranking | rank | 6 | 100.00% |
| country_ranking | previous_rank | 1 | 16.67% |
| country_ranking | record_metadata | none |  |
| course_offering | name | 1 | 100.00% |
| course_offering | duration | 1 | 100.00% |
| course_offering | show | 1 | 100.00% |
| course_offering | organizer | 1 | 100.00% |
| course_offering | contact | 1 | 100.00% |
| course_offering | broadcaster | 1 | 100.00% |
| course_offering | record_metadata | none |  |
| court_review_stats | year | 1 | 100.00% |
| court_review_stats | share_sent_for_review | 1 | 100.00% |
| court_review_stats | cases_sent_for_review | 1 | 100.00% |
| court_review_stats | cases_reviewed | 1 | 100.00% |
| court_review_stats | final_decision_share | 1 | 100.00% |
| court_review_stats | record_metadata | none |  |
| coverage_forecast | year | 2 | 100.00% |
| coverage_forecast | total | 2 | 100.00% |
| coverage_forecast | increase | 1 | 50.00% |
| coverage_forecast | record_metadata | none |  |
| criminal_penalty | fine | 1 | 100.00% |
| criminal_penalty | mandatory_work | 1 | 100.00% |
| criminal_penalty | forced_labor | 1 | 100.00% |
| criminal_penalty | imprisonment | 1 | 100.00% |
| criminal_penalty | record_metadata | none |  |
| daily_forecast | date | 4 | 80.00% |
| daily_forecast | wind | 3 | 60.00% |
| daily_forecast | night_temperature | 3 | 60.00% |
| daily_forecast | daytime_temperature | 3 | 60.00% |
| daily_forecast | period | 2 | 40.00% |
| daily_forecast | wind_gusts | 2 | 40.00% |
| daily_forecast | temperature | 1 | 20.00% |
| daily_forecast | record_metadata | none |  |
| daily_serving | amount | 1 | 100.00% |
| daily_serving | nutrient | 1 | 100.00% |
| daily_serving | record_metadata | none |  |
| dance_demonstration | person | 1 | 100.00% |
| dance_demonstration | activity | 1 | 100.00% |
| dance_demonstration | place | 1 | 100.00% |
| dance_demonstration | record_metadata | none |  |
| dateline | place | 1 | 100.00% |
| dateline | date | 1 | 100.00% |
| dateline | source | 1 | 100.00% |
| dateline | record_metadata | none |  |
| debt_assessment | assessor | 1 | 100.00% |
| debt_assessment | debtor | 1 | 100.00% |
| debt_assessment | period | 1 | 100.00% |
| debt_assessment | total | 1 | 100.00% |
| debt_assessment | share_of_gdp | 1 | 100.00% |
| debt_assessment | record_metadata | none |  |
| debt_repayment | debtor | 1 | 100.00% |
| debt_repayment | minimum_payment | 1 | 100.00% |
| debt_repayment | body | 1 | 100.00% |
| debt_repayment | record_metadata | none |  |
| debt_settlement | debtor | 1 | 100.00% |
| debt_settlement | original_loan | 1 | 100.00% |
| debt_settlement | current_debt | 1 | 100.00% |
| debt_settlement | loan_year | 1 | 100.00% |
| debt_settlement | settlement_stake | 1 | 100.00% |
| debt_settlement | stake_company | 1 | 100.00% |
| debt_settlement | mediator | 1 | 100.00% |
| debt_settlement | project | 1 | 100.00% |
| debt_settlement | record_metadata | none |  |
| decree | issuer | 1 | 100.00% |
| decree | person | 1 | 100.00% |
| decree | action | 1 | 100.00% |
| decree | position | 1 | 100.00% |
| decree | effective | 1 | 100.00% |
| decree | record_metadata | none |  |
| decree_record | signatory | 1 | 100.00% |
| decree_record | position | 1 | 100.00% |
| decree_record | issuer | 1 | 100.00% |
| decree_record | restricted_goods | 1 | 100.00% |
| decree_record | territory | 1 | 100.00% |
| decree_record | record_metadata | none |  |
| deescalation_zone | announcer | 1 | 100.00% |
| deescalation_zone | zone | 1 | 100.00% |
| deescalation_zone | place | 1 | 100.00% |
| deescalation_zone | start | 1 | 100.00% |
| deescalation_zone | record_metadata | none |  |
| demographic_statistic | indicator | 3 | 100.00% |
| demographic_statistic | value | 3 | 100.00% |
| demographic_statistic | place | 3 | 100.00% |
| demographic_statistic | source | 1 | 33.33% |
| demographic_statistic | record_metadata | none |  |
| department_profile | name | 1 | 100.00% |
| department_profile | scope | 1 | 100.00% |
| department_profile | staffing | 1 | 100.00% |
| department_profile | reports_to | 1 | 100.00% |
| department_profile | record_metadata | none |  |
| departure | time | 1 | 100.00% |
| departure | place | 1 | 100.00% |
| departure | count | 1 | 100.00% |
| departure | group | 1 | 100.00% |
| departure | record_metadata | none |  |
| deployment | force | 1 | 50.00% |
| deployment | personnel | 1 | 50.00% |
| deployment | equipment | 1 | 50.00% |
| deployment | snowmobiles | 1 | 50.00% |
| deployment | mchs_personnel | 1 | 50.00% |
| deployment | mchs_equipment | 1 | 50.00% |
| deployment | aircraft | 1 | 50.00% |
| deployment | count | 1 | 50.00% |
| deployment | base | 1 | 50.00% |
| deployment | location | 1 | 50.00% |
| deployment | record_metadata | none |  |
| deployment_decision | decision_maker | 1 | 100.00% |
| deployment_decision | destination | 1 | 100.00% |
| deployment_decision | troop_count | 1 | 100.00% |
| deployment_decision | date | 1 | 100.00% |
| deployment_decision | record_metadata | none |  |
| deployment_report | actor | 1 | 100.00% |
| deployment_report | location | 1 | 100.00% |
| deployment_report | personnel | 1 | 100.00% |
| deployment_report | tanks | 1 | 100.00% |
| deployment_report | armored_vehicles | 1 | 100.00% |
| deployment_report | rocket_systems | 1 | 100.00% |
| deployment_report | artillery | 1 | 100.00% |
| deployment_report | aircraft | 1 | 100.00% |
| deployment_report | record_metadata | none |  |
| diet_menu | name | 1 | 100.00% |
| diet_menu | duration | 1 | 100.00% |
| diet_menu | weight_loss | 1 | 100.00% |
| diet_menu | daily_amount | 1 | 100.00% |
| diet_menu | record_metadata | none |  |
| diplomatic_activity | official | 1 | 100.00% |
| diplomatic_activity | period | 1 | 100.00% |
| diplomatic_activity | visits | 1 | 100.00% |
| diplomatic_activity | countries | 1 | 100.00% |
| diplomatic_activity | sessions | 1 | 100.00% |
| diplomatic_activity | record_metadata | none |  |
| diplomatic_initiative | partners | 1 | 100.00% |
| diplomatic_initiative | date | 1 | 100.00% |
| diplomatic_initiative | principle | 1 | 100.00% |
| diplomatic_initiative | parties | 1 | 100.00% |
| diplomatic_initiative | record_metadata | none |  |
| diplomatic_visit | visitor | 1 | 100.00% |
| diplomatic_visit | host | 1 | 100.00% |
| diplomatic_visit | place | 1 | 100.00% |
| diplomatic_visit | time | 1 | 100.00% |
| diplomatic_visit | record_metadata | none |  |
| directive | issuer | 3 | 100.00% |
| directive | subject | 3 | 100.00% |
| directive | deadline | 2 | 66.67% |
| directive | addressee | 2 | 66.67% |
| directive | co_addressee | 1 | 33.33% |
| directive | record_metadata | none |  |
| discovery_report | vessel | 1 | 100.00% |
| discovery_report | place | 1 | 100.00% |
| discovery_report | near | 1 | 100.00% |
| discovery_report | resource | 1 | 100.00% |
| discovery_report | record_metadata | none |  |
| dismissal | person | 2 | 66.67% |
| dismissal | position | 2 | 66.67% |
| dismissal | reason | 1 | 33.33% |
| dismissal | agent | 1 | 33.33% |
| dismissal | action | 1 | 33.33% |
| dismissal | employee | 1 | 33.33% |
| dismissal | record_metadata | none |  |
| dismissal_breakdown | total_named | 1 | 100.00% |
| dismissal_breakdown | police | 1 | 100.00% |
| dismissal_breakdown | justice_officials | 1 | 100.00% |
| dismissal_breakdown | health_staff | 1 | 100.00% |
| dismissal_breakdown | scientists | 1 | 100.00% |
| dismissal_breakdown | religious_figures | 1 | 100.00% |
| dismissal_breakdown | left_jobless | 1 | 100.00% |
| dismissal_breakdown | detained | 1 | 100.00% |
| dismissal_breakdown | record_metadata | none |  |
| document_approval | approver | 1 | 100.00% |
| document_approval | time | 1 | 100.00% |
| document_approval | item | 1 | 100.00% |
| document_approval | record_metadata | none |  |
| document_profile | subject | 1 | 100.00% |
| document_profile | length | 1 | 100.00% |
| document_profile | record_metadata | none |  |
| document_requirement | holder | 1 | 100.00% |
| document_requirement | documents | 1 | 100.00% |
| document_requirement | record_metadata | none |  |
| document_service | platform | 1 | 100.00% |
| document_service | offer | 1 | 100.00% |
| document_service | document | 1 | 100.00% |
| document_service | record_metadata | none |  |
| donation_details | recipient | 1 | 100.00% |
| donation_details | card | 1 | 100.00% |
| donation_details | account | 1 | 100.00% |
| donation_details | bank | 1 | 100.00% |
| donation_details | bik | 1 | 100.00% |
| donation_details | correspondent_account | 1 | 100.00% |
| donation_details | phone | 1 | 100.00% |
| donation_details | amount_still_needed | 1 | 100.00% |
| donation_details | record_metadata | none |  |
| eclipse_report | date | 1 | 100.00% |
| eclipse_report | time | 1 | 100.00% |
| eclipse_report | time_reference | 1 | 100.00% |
| eclipse_report | phenomenon | 1 | 100.00% |
| eclipse_report | best_visibility | 1 | 100.00% |
| eclipse_report | record_metadata | none |  |
| economic_indicator | indicator | 1 | 100.00% |
| economic_indicator | change | 1 | 100.00% |
| economic_indicator | period | 1 | 100.00% |
| economic_indicator | record_metadata | none |  |
| economic_result | indicator | 3 | 100.00% |
| economic_result | value | 3 | 100.00% |
| economic_result | period | 3 | 100.00% |
| economic_result | assessor | 2 | 66.67% |
| economic_result | place | 1 | 33.33% |
| economic_result | record_metadata | none |  |
| election_listing | place | 1 | 100.00% |
| election_listing | body | 1 | 100.00% |
| election_listing | seats | 1 | 100.00% |
| election_listing | candidates | 1 | 100.00% |
| election_listing | parties | 1 | 100.00% |
| election_listing | record_metadata | none |  |
| election_scheme | candidate | 1 | 100.00% |
| election_scheme | votes | 1 | 100.00% |
| election_scheme | controllers | 1 | 100.00% |
| election_scheme | record_metadata | none |  |
| energy_project | name | 1 | 100.00% |
| energy_project | participant | 1 | 100.00% |
| energy_project | cost | 1 | 100.00% |
| energy_project | timing | 1 | 100.00% |
| energy_project | record_metadata | none |  |
| energy_status | period | 1 | 100.00% |
| energy_status | electricity_produced | 1 | 100.00% |
| energy_status | coal_reserves | 1 | 100.00% |
| energy_status | anthracite_cover | 1 | 100.00% |
| energy_status | record_metadata | none |  |
| energy_stock_report | date | 1 | 100.00% |
| energy_stock_report | consumption | 1 | 100.00% |
| energy_stock_report | stocks | 1 | 100.00% |
| energy_stock_report | surplus | 1 | 100.00% |
| energy_stock_report | record_metadata | none |  |
| enforcement_operation | duration | 2 | 100.00% |
| enforcement_operation | agency | 1 | 50.00% |
| enforcement_operation | unit | 1 | 50.00% |
| enforcement_operation | place | 1 | 50.00% |
| enforcement_operation | period | 1 | 50.00% |
| enforcement_operation | activity | 1 | 50.00% |
| enforcement_operation | dates | 1 | 50.00% |
| enforcement_operation | driver_violations | 1 | 50.00% |
| enforcement_operation | pedestrian_violations | 1 | 50.00% |
| enforcement_operation | region | 1 | 50.00% |
| enforcement_operation | record_metadata | none |  |
| enrollment_figure | count | 2 | 100.00% |
| enrollment_figure | grade | 2 | 100.00% |
| enrollment_figure | record_metadata | none |  |
| environmental_threat | name | 4 | 100.00% |
| environmental_threat | description | 4 | 100.00% |
| environmental_threat | place | 1 | 25.00% |
| environmental_threat | record_metadata | none |  |
| equipment_handover | provider | 2 | 100.00% |
| equipment_handover | recipient | 2 | 100.00% |
| equipment_handover | time | 1 | 50.00% |
| equipment_handover | item | 1 | 50.00% |
| equipment_handover | place | 1 | 50.00% |
| equipment_handover | co_provider | 1 | 50.00% |
| equipment_handover | project | 1 | 50.00% |
| equipment_handover | program | 1 | 50.00% |
| equipment_handover | record_metadata | none |  |
| equipment_profile | name | 1 | 100.00% |
| equipment_profile | cost | 1 | 100.00% |
| equipment_profile | purpose | 1 | 100.00% |
| equipment_profile | record_metadata | none |  |
| escort_flights | agent | 1 | 100.00% |
| escort_flights | count | 1 | 100.00% |
| escort_flights | period | 1 | 100.00% |
| escort_flights | place | 1 | 100.00% |
| escort_flights | record_metadata | none |  |
| evacuation_plan | vehicles | 1 | 100.00% |
| evacuation_plan | destination_districts | 1 | 100.00% |
| evacuation_plan | blocked_until | 1 | 100.00% |
| evacuation_plan | origin | 1 | 100.00% |
| evacuation_plan | passengers | 1 | 100.00% |
| evacuation_plan | record_metadata | none |  |
| event_listing | place | 128 | 54.24% |
| event_listing | name | 119 | 50.42% |
| event_listing | date | 81 | 34.32% |
| event_listing | time | 78 | 33.05% |
| event_listing | event | 36 | 15.25% |
| event_listing | venue | 35 | 14.83% |
| event_listing | participants | 23 | 9.75% |
| event_listing | organizer | 16 | 6.78% |
| event_listing | address | 15 | 6.36% |
| event_listing | participant | 14 | 5.93% |
| event_listing | location | 12 | 5.08% |
| event_listing | dates | 11 | 4.66% |
| event_listing | action | 10 | 4.24% |
| event_listing | actor | 10 | 4.24% |
| event_listing | title | 9 | 3.81% |
| event_listing | competition | 8 | 3.39% |
| event_listing | occasion | 8 | 3.39% |
| event_listing | counterpart | 6 | 2.54% |
| event_listing | subject | 6 | 2.54% |
| event_listing | opponent | 6 | 2.54% |
| event_listing | status | 6 | 2.54% |
| event_listing | team | 5 | 2.12% |
| event_listing | sport | 5 | 2.12% |
| event_listing | topic | 5 | 2.12% |
| event_listing | duration | 5 | 2.12% |
| event_listing | purpose | 4 | 1.69% |
| event_listing | description | 4 | 1.69% |
| event_listing | result | 4 | 1.69% |
| event_listing | end_date | 4 | 1.69% |
| event_listing | speaker | 4 | 1.69% |
| event_listing | category | 4 | 1.69% |
| event_listing | city | 4 | 1.69% |
| event_listing | winner | 3 | 1.27% |
| event_listing | start_date | 3 | 1.27% |
| event_listing | body | 3 | 1.27% |
| event_listing | count | 3 | 1.27% |
| event_listing | athlete | 3 | 1.27% |
| event_listing | theme | 3 | 1.27% |
| event_listing | score | 3 | 1.27% |
| event_listing | person | 3 | 1.27% |
| event_listing | leader | 3 | 1.27% |
| event_listing | start | 3 | 1.27% |
| event_listing | end | 3 | 1.27% |
| event_listing | destination | 3 | 1.27% |
| event_listing | region | 3 | 1.27% |
| event_listing | year | 3 | 1.27% |
| event_listing | phone | 3 | 1.27% |
| event_listing | broadcaster | 2 | 0.85% |
| event_listing | season | 2 | 0.85% |
| event_listing | planned_duration | 2 | 0.85% |
| event_listing | start_time | 2 | 0.85% |
| event_listing | end_time | 2 | 0.85% |
| event_listing | admission | 2 | 0.85% |
| event_listing | format | 2 | 0.85% |
| event_listing | original_place | 2 | 0.85% |
| event_listing | host | 2 | 0.85% |
| event_listing | source | 2 | 0.85% |
| event_listing | district | 2 | 0.85% |
| event_listing | kind | 2 | 0.85% |
| event_listing | deadline | 2 | 0.85% |
| event_listing | audience | 2 | 0.85% |
| event_listing | price | 2 | 0.85% |
| event_listing | project | 2 | 0.85% |
| event_listing | agent | 2 | 0.85% |
| event_listing | prize | 2 | 0.85% |
| event_listing | hosts | 2 | 0.85% |
| event_listing | outlet | 2 | 0.85% |
| event_listing | dedication | 2 | 0.85% |
| event_listing | scale | 2 | 0.85% |
| event_listing | object | 2 | 0.85% |
| event_listing | group | 2 | 0.85% |
| event_listing | finish_date | 2 | 0.85% |
| event_listing | finish_location | 2 | 0.85% |
| event_listing | statement | 2 | 0.85% |
| event_listing | organization | 2 | 0.85% |
| event_listing | activity | 2 | 0.85% |
| event_listing | places | 2 | 0.85% |
| event_listing | match | 1 | 0.42% |
| event_listing | sales_peak | 1 | 0.42% |
| event_listing | stage | 1 | 0.42% |
| event_listing | teams | 1 | 0.42% |
| event_listing | venues | 1 | 0.42% |
| event_listing | cities | 1 | 0.42% |
| event_listing | local_venue | 1 | 0.42% |
| event_listing | matches | 1 | 0.42% |
| event_listing | area | 1 | 0.42% |
| event_listing | session | 1 | 0.42% |
| event_listing | organizers | 1 | 0.42% |
| event_listing | performer | 1 | 0.42% |
| event_listing | qualifying_mark | 1 | 0.42% |
| event_listing | partner | 1 | 0.42% |
| event_listing | reporter | 1 | 0.42% |
| event_listing | works_count | 1 | 0.42% |
| event_listing | program | 1 | 0.42% |
| event_listing | games | 1 | 0.42% |
| event_listing | evening_program | 1 | 0.42% |
| event_listing | evening_time | 1 | 0.42% |
| event_listing | what | 1 | 0.42% |
| event_listing | support | 1 | 0.42% |
| event_listing | sessions | 1 | 0.42% |
| event_listing | attendance | 1 | 0.42% |
| event_listing | threshold | 1 | 0.42% |
| event_listing | actual | 1 | 0.42% |
| event_listing | counterparts | 1 | 0.42% |
| event_listing | awarded_to | 1 | 0.42% |
| event_listing | non_working_days | 1 | 0.42% |
| event_listing | scope | 1 | 0.42% |
| event_listing | results_time | 1 | 0.42% |
| event_listing | age | 1 | 0.42% |
| event_listing | participant_1 | 1 | 0.42% |
| event_listing | participant_2 | 1 | 0.42% |
| event_listing | start_period | 1 | 0.42% |
| event_listing | spb_end | 1 | 0.42% |
| event_listing | position | 1 | 0.42% |
| event_listing | equipment | 1 | 0.42% |
| event_listing | visitor | 1 | 0.42% |
| event_listing | round | 1 | 0.42% |
| event_listing | loser | 1 | 0.42% |
| event_listing | beneficiary | 1 | 0.42% |
| event_listing | founded | 1 | 0.42% |
| event_listing | seller | 1 | 0.42% |
| event_listing | asset_holder | 1 | 0.42% |
| event_listing | method | 1 | 0.42% |
| event_listing | volume | 1 | 0.42% |
| event_listing | final_group | 1 | 0.42% |
| event_listing | shoot_time | 1 | 0.42% |
| event_listing | shoot_place | 1 | 0.42% |
| event_listing | invitee | 1 | 0.42% |
| event_listing | performers | 1 | 0.42% |
| event_listing | initiator | 1 | 0.42% |
| event_listing | span | 1 | 0.42% |
| event_listing | new_place | 1 | 0.42% |
| event_listing | award_date | 1 | 0.42% |
| event_listing | candidate | 1 | 0.42% |
| event_listing | election | 1 | 0.42% |
| event_listing | party_list | 1 | 0.42% |
| event_listing | approval_time | 1 | 0.42% |
| event_listing | band | 1 | 0.42% |
| event_listing | albums | 1 | 0.42% |
| event_listing | debut | 1 | 0.42% |
| event_listing | debut_year | 1 | 0.42% |
| event_listing | latest | 1 | 0.42% |
| event_listing | latest_date | 1 | 0.42% |
| event_listing | origin | 1 | 0.42% |
| event_listing | flight_count | 1 | 0.42% |
| event_listing | destinations | 1 | 0.42% |
| event_listing | islands | 1 | 0.42% |
| event_listing | return_date | 1 | 0.42% |
| event_listing | budget | 1 | 0.42% |
| event_listing | rival | 1 | 0.42% |
| event_listing | contest | 1 | 0.42% |
| event_listing | slots | 1 | 0.42% |
| event_listing | proposed_date | 1 | 0.42% |
| event_listing | proposers | 1 | 0.42% |
| event_listing | action_place | 1 | 0.42% |
| event_listing | service | 1 | 0.42% |
| event_listing | start_place | 1 | 0.42% |
| event_listing | oblast_crossing_date | 1 | 0.42% |
| event_listing | oblast | 1 | 0.42% |
| event_listing | meeting_date | 1 | 0.42% |
| event_listing | meeting_place | 1 | 0.42% |
| event_listing | blocks | 1 | 0.42% |
| event_listing | expected_attendance | 1 | 0.42% |
| event_listing | start_location | 1 | 0.42% |
| event_listing | distance | 1 | 0.42% |
| event_listing | motto | 1 | 0.42% |
| event_listing | force_size | 1 | 0.42% |
| event_listing | ensemble | 1 | 0.42% |
| event_listing | conductor | 1 | 0.42% |
| event_listing | met | 1 | 0.42% |
| event_listing | persons | 1 | 0.42% |
| event_listing | edition | 1 | 0.42% |
| event_listing | outcome | 1 | 0.42% |
| event_listing | day | 1 | 0.42% |
| event_listing | specialist | 1 | 0.42% |
| event_listing | site | 1 | 0.42% |
| event_listing | context | 1 | 0.42% |
| event_listing | warning | 1 | 0.42% |
| event_listing | decision_time | 1 | 0.42% |
| event_listing | mode | 1 | 0.42% |
| event_listing | cause | 1 | 0.42% |
| event_listing | record_metadata | none |  |
| evidence_requirement | party | 1 | 100.00% |
| evidence_requirement | obligation | 1 | 100.00% |
| evidence_requirement | subject | 1 | 100.00% |
| evidence_requirement | evidence | 1 | 100.00% |
| evidence_requirement | record_metadata | none |  |
| exam_details | subject | 2 | 100.00% |
| exam_details | candidates | 2 | 100.00% |
| exam_details | parts | 2 | 100.00% |
| exam_details | tasks | 2 | 100.00% |
| exam_details | duration | 2 | 100.00% |
| exam_details | minimum_score | 2 | 100.00% |
| exam_details | place | 1 | 50.00% |
| exam_details | record_metadata | none |  |
| exam_listing | date | 5 | 100.00% |
| exam_listing | subject | 3 | 60.00% |
| exam_listing | participants | 2 | 40.00% |
| exam_listing | subjects | 2 | 40.00% |
| exam_listing | exam | 1 | 20.00% |
| exam_listing | record_metadata | none |  |
| exhibition | name | 1 | 100.00% |
| exhibition | artist | 1 | 100.00% |
| exhibition | venue | 1 | 100.00% |
| exhibition | occasion | 1 | 100.00% |
| exhibition | record_metadata | none |  |
| exhibition_listing | name | 1 | 100.00% |
| exhibition_listing | opening_time | 1 | 100.00% |
| exhibition_listing | participants | 1 | 100.00% |
| exhibition_listing | record_metadata | none |  |
| expedition_profile | name | 1 | 100.00% |
| expedition_profile | organizer | 1 | 100.00% |
| expedition_profile | destination | 1 | 100.00% |
| expedition_profile | time | 1 | 100.00% |
| expedition_profile | record_metadata | none |  |
| facility_plan | name | 2 | 100.00% |
| facility_plan | future_use | 2 | 100.00% |
| facility_plan | location | 1 | 50.00% |
| facility_plan | deadline | 1 | 50.00% |
| facility_plan | capacity | 1 | 50.00% |
| facility_plan | record_metadata | none |  |
| facility_profile | name | 7 | 100.00% |
| facility_profile | location | 5 | 71.43% |
| facility_profile | dimensions | 1 | 14.29% |
| facility_profile | length | 1 | 14.29% |
| facility_profile | planted_in | 1 | 14.29% |
| facility_profile | cost | 1 | 14.29% |
| facility_profile | area | 1 | 14.29% |
| facility_profile | workforce | 1 | 14.29% |
| facility_profile | commissioning | 1 | 14.29% |
| facility_profile | address | 1 | 14.29% |
| facility_profile | district | 1 | 14.29% |
| facility_profile | capacity | 1 | 14.29% |
| facility_profile | designer | 1 | 14.29% |
| facility_profile | age | 1 | 14.29% |
| facility_profile | aircraft | 1 | 14.29% |
| facility_profile | record_metadata | none |  |
| family_profile | members | 1 | 50.00% |
| family_profile | children_count | 1 | 50.00% |
| family_profile | city | 1 | 50.00% |
| family_profile | region | 1 | 50.00% |
| family_profile | origin | 1 | 50.00% |
| family_profile | district | 1 | 50.00% |
| family_profile | size | 1 | 50.00% |
| family_profile | girls | 1 | 50.00% |
| family_profile | boys | 1 | 50.00% |
| family_profile | age_range | 1 | 50.00% |
| family_profile | housing | 1 | 50.00% |
| family_profile | debt | 1 | 50.00% |
| family_profile | mother_income | 1 | 50.00% |
| family_profile | father_income | 1 | 50.00% |
| family_profile | record_metadata | none |  |
| feature_listing | subject | 1 | 100.00% |
| feature_listing | publication | 1 | 100.00% |
| feature_listing | outlet | 1 | 100.00% |
| feature_listing | release | 1 | 100.00% |
| feature_listing | record_metadata | none |  |
| festival | name | 1 | 100.00% |
| festival | place | 1 | 100.00% |
| festival | dates | 1 | 100.00% |
| festival | participants | 1 | 100.00% |
| festival | record_metadata | none |  |
| film | title | 8 | 100.00% |
| film | genre | 8 | 100.00% |
| film | rating | 8 | 100.00% |
| film | director | 7 | 87.50% |
| film | directors | 1 | 12.50% |
| film | support | 1 | 12.50% |
| film | record_metadata | none |  |
| film_nomination | title | 5 | 100.00% |
| film_nomination | country | 5 | 100.00% |
| film_nomination | category | 5 | 100.00% |
| film_nomination | director | 3 | 60.00% |
| film_nomination | record_metadata | none |  |
| film_production | title | 1 | 100.00% |
| film_production | producer | 1 | 100.00% |
| film_production | lead | 1 | 100.00% |
| film_production | shoot_dates | 1 | 100.00% |
| film_production | place | 1 | 100.00% |
| film_production | record_metadata | none |  |
| film_profile | title | 5 | 100.00% |
| film_profile | director | 3 | 60.00% |
| film_profile | basis | 2 | 40.00% |
| film_profile | release_place | 2 | 40.00% |
| film_profile | co_production | 1 | 20.00% |
| film_profile | distributor | 1 | 20.00% |
| film_profile | release_date | 1 | 20.00% |
| film_profile | premiere_date | 1 | 20.00% |
| film_profile | period_depicted | 1 | 20.00% |
| film_profile | premiere | 1 | 20.00% |
| film_profile | scheduled_premiere | 1 | 20.00% |
| film_profile | producer | 1 | 20.00% |
| film_profile | genre | 1 | 20.00% |
| film_profile | planned_completion | 1 | 20.00% |
| film_profile | completion_status | 1 | 20.00% |
| film_profile | source | 1 | 20.00% |
| film_profile | reshoot_location | 1 | 20.00% |
| film_profile | record_metadata | none |  |
| film_project | title | 4 | 100.00% |
| film_project | creator | 2 | 50.00% |
| film_project | studio | 1 | 25.00% |
| film_project | screenwriter | 1 | 25.00% |
| film_project | alternate_title | 1 | 25.00% |
| film_project | director | 1 | 25.00% |
| film_project | cast | 1 | 25.00% |
| film_project | record_metadata | none |  |
| film_release | title | 1 | 100.00% |
| film_release | venue | 1 | 100.00% |
| film_release | character | 1 | 100.00% |
| film_release | franchise | 1 | 100.00% |
| film_release | record_metadata | none |  |
| final_pairing | prize | 1 | 100.00% |
| final_pairing | player_1 | 1 | 100.00% |
| final_pairing | player_2 | 1 | 100.00% |
| final_pairing | record_metadata | none |  |
| fire_response_summary | settlements_protected | 1 | 100.00% |
| fire_response_summary | population_protected | 1 | 100.00% |
| fire_response_summary | settlements_protected_last_day | 1 | 100.00% |
| fire_response_summary | population_last_day | 1 | 100.00% |
| fire_response_summary | aircraft_deployed | 1 | 100.00% |
| fire_response_summary | sorties | 1 | 100.00% |
| fire_response_summary | water_drops | 1 | 100.00% |
| fire_response_summary | water_mass | 1 | 100.00% |
| fire_response_summary | personnel | 1 | 100.00% |
| fire_response_summary | equipment | 1 | 100.00% |
| fire_response_summary | record_metadata | none |  |
| fixture | date | 3 | 100.00% |
| fixture | event | 1 | 33.33% |
| fixture | team_1 | 1 | 33.33% |
| fixture | team_2 | 1 | 33.33% |
| fixture | place | 1 | 33.33% |
| fixture | time | 1 | 33.33% |
| fixture | home_team | 1 | 33.33% |
| fixture | away_team | 1 | 33.33% |
| fixture | team | 1 | 33.33% |
| fixture | opponent | 1 | 33.33% |
| fixture | record_metadata | none |  |
| fixture_schedule | event | 1 | 100.00% |
| fixture_schedule | date | 1 | 100.00% |
| fixture_schedule | place | 1 | 100.00% |
| fixture_schedule | match_dates | 1 | 100.00% |
| fixture_schedule | record_metadata | none |  |
| flight_operation | operator | 1 | 100.00% |
| flight_operation | date | 1 | 100.00% |
| flight_operation | route | 1 | 100.00% |
| flight_operation | service | 1 | 100.00% |
| flight_operation | record_metadata | none |  |
| flight_schedule | end_date | 1 | 100.00% |
| flight_schedule | aircraft | 1 | 100.00% |
| flight_schedule | frequency | 1 | 100.00% |
| flight_schedule | day | 1 | 100.00% |
| flight_schedule | route | 1 | 100.00% |
| flight_schedule | record_metadata | none |  |
| flight_service | aircraft | 1 | 100.00% |
| flight_service | operator | 1 | 100.00% |
| flight_service | airport | 1 | 100.00% |
| flight_service | record_metadata | none |  |
| forecast | date | 1 | 50.00% |
| forecast | location | 1 | 50.00% |
| forecast | hazard | 1 | 50.00% |
| forecast | scope | 1 | 50.00% |
| forecast | condition | 1 | 50.00% |
| forecast | subject | 1 | 50.00% |
| forecast | time | 1 | 50.00% |
| forecast | place | 1 | 50.00% |
| forecast | authors | 1 | 50.00% |
| forecast | expected_month | 1 | 50.00% |
| forecast | outlet | 1 | 50.00% |
| forecast | record_metadata | none |  |
| forum_listing | name | 1 | 100.00% |
| forum_listing | place | 1 | 100.00% |
| forum_listing | time | 1 | 100.00% |
| forum_listing | record_metadata | none |  |
| friendly_fire_incident | perpetrator | 1 | 100.00% |
| friendly_fire_incident | location | 1 | 100.00% |
| friendly_fire_incident | killed | 1 | 100.00% |
| friendly_fire_incident | wounded | 1 | 100.00% |
| friendly_fire_incident | time | 1 | 100.00% |
| friendly_fire_incident | record_metadata | none |  |
| fund_report | fund | 1 | 100.00% |
| fund_report | amount | 1 | 100.00% |
| fund_report | record_metadata | none |  |
| funding_allocation | recipient | 1 | 100.00% |
| funding_allocation | source | 1 | 100.00% |
| funding_allocation | amount | 1 | 100.00% |
| funding_allocation | time | 1 | 100.00% |
| funding_allocation | purpose | 1 | 100.00% |
| funding_allocation | record_metadata | none |  |
| funding_commitment | payer | 1 | 100.00% |
| funding_commitment | amount | 1 | 100.00% |
| funding_commitment | time | 1 | 100.00% |
| funding_commitment | purpose | 1 | 100.00% |
| funding_commitment | record_metadata | none |  |
| funding_directive | issuer | 1 | 100.00% |
| funding_directive | recipient | 1 | 100.00% |
| funding_directive | source | 1 | 100.00% |
| funding_directive | project | 1 | 100.00% |
| funding_directive | amount_2017 | 1 | 100.00% |
| funding_directive | year_2017 | 1 | 100.00% |
| funding_directive | amount_2018 | 1 | 100.00% |
| funding_directive | year_2018 | 1 | 100.00% |
| funding_directive | deadline | 1 | 100.00% |
| funding_directive | record_metadata | none |  |
| funding_report | period | 1 | 100.00% |
| funding_report | allocated | 1 | 100.00% |
| funding_report | share | 1 | 100.00% |
| funding_report | received | 1 | 100.00% |
| funding_report | prior_year | 1 | 100.00% |
| funding_report | prior_allocation | 1 | 100.00% |
| funding_report | prior_share | 1 | 100.00% |
| funding_report | record_metadata | none |  |
| galaxy_profile | name | 1 | 100.00% |
| galaxy_profile | distance | 1 | 100.00% |
| galaxy_profile | reference | 1 | 100.00% |
| galaxy_profile | comparison | 1 | 100.00% |
| galaxy_profile | magnification | 1 | 100.00% |
| galaxy_profile | record_metadata | none |  |
| gift | recipient | 2 | 100.00% |
| gift | agents | 1 | 50.00% |
| gift | on_behalf_of | 1 | 50.00% |
| gift | giver | 1 | 50.00% |
| gift | item | 1 | 50.00% |
| gift | record_metadata | none |  |
| gift_rule | issuer | 1 | 100.00% |
| gift_rule | prohibition | 1 | 100.00% |
| gift_rule | affected_group | 1 | 100.00% |
| gift_rule | exception | 1 | 100.00% |
| gift_rule | duty | 1 | 100.00% |
| gift_rule | resulting_ownership | 1 | 100.00% |
| gift_rule | record_metadata | none |  |
| goal | scorer | 5 | 100.00% |
| goal | minute | 5 | 100.00% |
| goal | record_metadata | none |  |
| government_decision | issuer | 1 | 100.00% |
| government_decision | instrument | 1 | 100.00% |
| government_decision | date | 1 | 100.00% |
| government_decision | addressee | 1 | 100.00% |
| government_decision | record_metadata | none |  |
| government_decree | issuer | 1 | 100.00% |
| government_decree | date | 1 | 100.00% |
| government_decree | subject | 1 | 100.00% |
| government_decree | record_metadata | none |  |
| government_program | subject | 1 | 100.00% |
| government_program | deadline | 1 | 100.00% |
| government_program | budget | 1 | 100.00% |
| government_program | record_metadata | none |  |
| graduation_ceremony | institution | 1 | 100.00% |
| graduation_ceremony | place | 1 | 100.00% |
| graduation_ceremony | edition | 1 | 100.00% |
| graduation_ceremony | recipient_force | 1 | 100.00% |
| graduation_ceremony | graduates_count | 1 | 100.00% |
| graduation_ceremony | faculty | 1 | 100.00% |
| graduation_ceremony | cohort_year | 1 | 100.00% |
| graduation_ceremony | record_metadata | none |  |
| harvest_report | item | 3 | 100.00% |
| harvest_report | volume | 2 | 66.67% |
| harvest_report | comparison_volume | 2 | 66.67% |
| harvest_report | progress | 1 | 33.33% |
| harvest_report | place | 1 | 33.33% |
| harvest_report | comparison_period | 1 | 33.33% |
| harvest_report | record_metadata | none |  |
| health_alert | affected_group | 1 | 100.00% |
| health_alert | timeframe | 1 | 100.00% |
| health_alert | hazard | 1 | 100.00% |
| health_alert | issuer | 1 | 100.00% |
| health_alert | record_metadata | none |  |
| health_report | region | 1 | 100.00% |
| health_report | diseases | 1 | 100.00% |
| health_report | weekly_cases | 1 | 100.00% |
| health_report | period | 1 | 100.00% |
| health_report | record_metadata | none |  |
| health_statistic | condition | 3 | 100.00% |
| health_statistic | place | 3 | 100.00% |
| health_statistic | figure | 3 | 100.00% |
| health_statistic | record_metadata | none |  |
| hearing | time | 2 | 100.00% |
| hearing | body | 1 | 50.00% |
| hearing | format | 1 | 50.00% |
| hearing | subject | 1 | 50.00% |
| hearing | venue | 1 | 50.00% |
| hearing | topic | 1 | 50.00% |
| hearing | chair | 1 | 50.00% |
| hearing | record_metadata | none |  |
| heritage_finding | place | 1 | 100.00% |
| heritage_finding | objects | 1 | 100.00% |
| heritage_finding | years | 1 | 100.00% |
| heritage_finding | cities | 1 | 100.00% |
| heritage_finding | threat | 1 | 100.00% |
| heritage_finding | record_metadata | none |  |
| hiring_barrier | issue | 1 | 100.00% |
| hiring_barrier | share | 1 | 100.00% |
| hiring_barrier | respondents | 1 | 100.00% |
| hiring_barrier | group | 1 | 100.00% |
| hiring_barrier | record_metadata | none |  |
| holiday_observance | name | 1 | 100.00% |
| holiday_observance | place | 1 | 100.00% |
| holiday_observance | date | 1 | 100.00% |
| holiday_observance | recurrence | 1 | 100.00% |
| holiday_observance | record_metadata | none |  |
| holiday_profile | name | 2 | 100.00% |
| holiday_profile | linked_figure | 1 | 50.00% |
| holiday_profile | natural_elements | 1 | 50.00% |
| holiday_profile | origin_time | 1 | 50.00% |
| holiday_profile | origin_place | 1 | 50.00% |
| holiday_profile | recognized_by | 1 | 50.00% |
| holiday_profile | observed_on | 1 | 50.00% |
| holiday_profile | record_metadata | none |  |
| hotel_project | place | 1 | 100.00% |
| hotel_project | rooms | 1 | 100.00% |
| hotel_project | categories | 1 | 100.00% |
| hotel_project | record_metadata | none |  |
| housing_report | facility | 1 | 100.00% |
| housing_report | households | 1 | 100.00% |
| housing_report | utilities | 1 | 100.00% |
| housing_report | residents | 1 | 100.00% |
| housing_report | record_metadata | none |  |
| housing_stock | place | 1 | 100.00% |
| housing_stock | date | 1 | 100.00% |
| housing_stock | emergency_houses | 1 | 100.00% |
| housing_stock | five_story_buildings | 1 | 100.00% |
| housing_stock | low_rise_buildings | 1 | 100.00% |
| housing_stock | record_metadata | none |  |
| hunting_ban | issuer | 1 | 100.00% |
| hunting_ban | species | 1 | 100.00% |
| hunting_ban | prohibited_activity | 1 | 100.00% |
| hunting_ban | valid_until | 1 | 100.00% |
| hunting_ban | record_metadata | none |  |
| illumination_project | monuments | 1 | 100.00% |
| illumination_project | bridges | 1 | 100.00% |
| illumination_project | fixtures | 1 | 100.00% |
| illumination_project | ring | 1 | 100.00% |
| illumination_project | record_metadata | none |  |
| incident_report | place | 172 | 56.21% |
| incident_report | time | 100 | 32.68% |
| incident_report | date | 70 | 22.88% |
| incident_report | location | 63 | 20.59% |
| incident_report | victim | 51 | 16.67% |
| incident_report | outcome | 36 | 11.76% |
| incident_report | victims | 27 | 8.82% |
| incident_report | cause | 23 | 7.52% |
| incident_report | source | 23 | 7.52% |
| incident_report | facility | 22 | 7.19% |
| incident_report | target | 22 | 7.19% |
| incident_report | action | 21 | 6.86% |
| incident_report | suspect | 20 | 6.54% |
| incident_report | agent | 19 | 6.21% |
| incident_report | status | 17 | 5.56% |
| incident_report | person | 16 | 5.23% |
| incident_report | perpetrator | 16 | 5.23% |
| incident_report | fatalities | 16 | 5.23% |
| incident_report | damage | 15 | 4.90% |
| incident_report | incident | 15 | 4.90% |
| incident_report | actor | 15 | 4.90% |
| incident_report | subject | 14 | 4.58% |
| incident_report | destination | 14 | 4.58% |
| incident_report | event | 13 | 4.25% |
| incident_report | injured | 13 | 4.25% |
| incident_report | vehicle | 12 | 3.92% |
| incident_report | condition | 10 | 3.27% |
| incident_report | district | 9 | 2.94% |
| incident_report | city | 9 | 2.94% |
| incident_report | agency | 8 | 2.61% |
| incident_report | origin | 8 | 2.61% |
| incident_report | injury | 8 | 2.61% |
| incident_report | aircraft | 7 | 2.29% |
| incident_report | organization | 7 | 2.29% |
| incident_report | area | 7 | 2.29% |
| incident_report | region | 7 | 2.29% |
| incident_report | distance | 6 | 1.96% |
| incident_report | stolen_items | 6 | 1.96% |
| incident_report | count | 6 | 1.96% |
| incident_report | site | 6 | 1.96% |
| incident_report | charge | 6 | 1.96% |
| incident_report | period | 6 | 1.96% |
| incident_report | duration | 6 | 1.96% |
| incident_report | offense | 5 | 1.63% |
| incident_report | amount | 5 | 1.63% |
| incident_report | reason | 5 | 1.63% |
| incident_report | type | 5 | 1.63% |
| incident_report | street | 5 | 1.63% |
| incident_report | substance | 5 | 1.63% |
| incident_report | quantity | 5 | 1.63% |
| incident_report | affected | 5 | 1.63% |
| incident_report | perpetrators | 5 | 1.63% |
| incident_report | method | 5 | 1.63% |
| incident_report | age | 5 | 1.63% |
| incident_report | authority | 5 | 1.63% |
| incident_report | object | 5 | 1.63% |
| incident_report | operator | 4 | 1.31% |
| incident_report | victim_age | 4 | 1.31% |
| incident_report | casualties | 4 | 1.31% |
| incident_report | what | 4 | 1.31% |
| incident_report | address | 4 | 1.31% |
| incident_report | vessel | 4 | 1.31% |
| incident_report | allegation | 4 | 1.31% |
| incident_report | act | 4 | 1.31% |
| incident_report | injuries | 4 | 1.31% |
| incident_report | role | 4 | 1.31% |
| incident_report | items | 4 | 1.31% |
| incident_report | magnitude | 4 | 1.31% |
| incident_report | hospital | 4 | 1.31% |
| incident_report | diagnosis | 3 | 0.98% |
| incident_report | assessment | 3 | 0.98% |
| incident_report | finding | 3 | 0.98% |
| incident_report | description | 3 | 0.98% |
| incident_report | weapon | 3 | 0.98% |
| incident_report | investigating_body | 3 | 0.98% |
| incident_report | value | 3 | 0.98% |
| incident_report | recipient | 3 | 0.98% |
| incident_report | item | 3 | 0.98% |
| incident_report | issue | 3 | 0.98% |
| incident_report | deaths | 3 | 0.98% |
| incident_report | when | 3 | 0.98% |
| incident_report | where | 3 | 0.98% |
| incident_report | penalty | 3 | 0.98% |
| incident_report | suspects | 3 | 0.98% |
| incident_report | agents | 3 | 0.98% |
| incident_report | company | 3 | 0.98% |
| incident_report | effect | 3 | 0.98% |
| incident_report | device | 3 | 0.98% |
| incident_report | depth | 3 | 0.98% |
| incident_report | instrument | 3 | 0.98% |
| incident_report | owner | 3 | 0.98% |
| incident_report | manner | 3 | 0.98% |
| incident_report | injured_count | 3 | 0.98% |
| incident_report | who | 3 | 0.98% |
| incident_report | arrest_place | 2 | 0.65% |
| incident_report | arrest_time | 2 | 0.65% |
| incident_report | weapons | 2 | 0.65% |
| incident_report | subjects | 2 | 0.65% |
| incident_report | threat | 2 | 0.65% |
| incident_report | vector | 2 | 0.65% |
| incident_report | malware | 2 | 0.65% |
| incident_report | responding_unit | 2 | 0.65% |
| incident_report | context | 2 | 0.65% |
| incident_report | detainee | 2 | 0.65% |
| incident_report | disposition | 2 | 0.65% |
| incident_report | seized | 2 | 0.65% |
| incident_report | rescuer | 2 | 0.65% |
| incident_report | affected_area | 2 | 0.65% |
| incident_report | name | 2 | 0.65% |
| incident_report | seized_item | 2 | 0.65% |
| incident_report | incident_date | 2 | 0.65% |
| incident_report | report_date | 2 | 0.65% |
| incident_report | arrested | 2 | 0.65% |
| incident_report | patient | 2 | 0.65% |
| incident_report | carrier | 2 | 0.65% |
| incident_report | other_vessel | 2 | 0.65% |
| incident_report | group | 2 | 0.65% |
| incident_report | responders | 2 | 0.65% |
| incident_report | announcer | 2 | 0.65% |
| incident_report | investigator | 2 | 0.65% |
| incident_report | trigger | 2 | 0.65% |
| incident_report | detained_count | 2 | 0.65% |
| incident_report | opponent | 2 | 0.65% |
| incident_report | activity | 2 | 0.65% |
| incident_report | killed | 2 | 0.65% |
| incident_report | wounded | 2 | 0.65% |
| incident_report | concealment | 2 | 0.65% |
| incident_report | sender | 2 | 0.65% |
| incident_report | route | 2 | 0.65% |
| incident_report | proposer | 2 | 0.65% |
| incident_report | departure | 2 | 0.65% |
| incident_report | treatment | 2 | 0.65% |
| incident_report | missing | 2 | 0.65% |
| incident_report | evacuated | 2 | 0.65% |
| incident_report | occasion | 2 | 0.65% |
| incident_report | bail | 2 | 0.65% |
| incident_report | problem | 2 | 0.65% |
| incident_report | measure | 2 | 0.65% |
| incident_report | road | 2 | 0.65% |
| incident_report | outlet | 2 | 0.65% |
| incident_report | affected_facility | 2 | 0.65% |
| incident_report | people_present | 2 | 0.65% |
| incident_report | shelling_count | 2 | 0.65% |
| incident_report | fatality | 2 | 0.65% |
| incident_report | claim | 2 | 0.65% |
| incident_report | storm | 2 | 0.65% |
| incident_report | kilometer | 2 | 0.65% |
| incident_report | admission_date | 1 | 0.33% |
| incident_report | identifier | 1 | 0.33% |
| incident_report | court | 1 | 0.33% |
| incident_report | sentence | 1 | 0.33% |
| incident_report | introduced | 1 | 0.33% |
| incident_report | reference | 1 | 0.33% |
| incident_report | nearby_vessel | 1 | 0.33% |
| incident_report | arming_status | 1 | 0.33% |
| incident_report | sites | 1 | 0.33% |
| incident_report | inspector | 1 | 0.33% |
| incident_report | violation | 1 | 0.33% |
| incident_report | platform | 1 | 0.33% |
| incident_report | most_affected | 1 | 0.33% |
| incident_report | ransom | 1 | 0.33% |
| incident_report | infected_low | 1 | 0.33% |
| incident_report | infected_high | 1 | 0.33% |
| incident_report | countries | 1 | 0.33% |
| incident_report | arrest_count | 1 | 0.33% |
| incident_report | minors | 1 | 0.33% |
| incident_report | accomplices | 1 | 0.33% |
| incident_report | stolen_property | 1 | 0.33% |
| incident_report | stolen_amount | 1 | 0.33% |
| incident_report | related_place | 1 | 0.33% |
| incident_report | checkpoint | 1 | 0.33% |
| incident_report | from_place | 1 | 0.33% |
| incident_report | to_place | 1 | 0.33% |
| incident_report | restriction | 1 | 0.33% |
| incident_report | admin_unit | 1 | 0.33% |
| incident_report | displacement | 1 | 0.33% |
| incident_report | shelter | 1 | 0.33% |
| incident_report | dwelling | 1 | 0.33% |
| incident_report | property | 1 | 0.33% |
| incident_report | stolen_goods | 1 | 0.33% |
| incident_report | possible_sentence | 1 | 0.33% |
| incident_report | toxic_agent | 1 | 0.33% |
| incident_report | time_context | 1 | 0.33% |
| incident_report | school_grade | 1 | 0.33% |
| incident_report | sanction | 1 | 0.33% |
| incident_report | entity | 1 | 0.33% |
| incident_report | related_entity | 1 | 0.33% |
| incident_report | follow_up_date | 1 | 0.33% |
| incident_report | phenomenon | 1 | 0.33% |
| incident_report | priority_area | 1 | 0.33% |
| incident_report | cost_per_hectare | 1 | 0.33% |
| incident_report | distance_from_shore | 1 | 0.33% |
| incident_report | water_temperature | 1 | 0.33% |
| incident_report | search_time | 1 | 0.33% |
| incident_report | location_detail | 1 | 0.33% |
| incident_report | framework | 1 | 0.33% |
| incident_report | property_damage | 1 | 0.33% |
| incident_report | disputed_sum | 1 | 0.33% |
| incident_report | perpetrator_role | 1 | 0.33% |
| incident_report | disposal_place | 1 | 0.33% |
| incident_report | places | 1 | 0.33% |
| incident_report | leader | 1 | 0.33% |
| incident_report | admitted | 1 | 0.33% |
| incident_report | discharged | 1 | 0.33% |
| incident_report | passenger | 1 | 0.33% |
| incident_report | excluded_place | 1 | 0.33% |
| incident_report | complex | 1 | 0.33% |
| incident_report | aftermath | 1 | 0.33% |
| incident_report | collision | 1 | 0.33% |
| incident_report | cases | 1 | 0.33% |
| incident_report | species | 1 | 0.33% |
| incident_report | restored | 1 | 0.33% |
| incident_report | still_without_power | 1 | 0.33% |
| incident_report | settlements | 1 | 0.33% |
| incident_report | status_time | 1 | 0.33% |
| incident_report | actors | 1 | 0.33% |
| incident_report | reference_point | 1 | 0.33% |
| incident_report | treated_area | 1 | 0.33% |
| incident_report | damaged_hayfields | 1 | 0.33% |
| incident_report | damaged_farmland | 1 | 0.33% |
| incident_report | banks | 1 | 0.33% |
| incident_report | loss | 1 | 0.33% |
| incident_report | error | 1 | 0.33% |
| incident_report | medical_finding | 1 | 0.33% |
| incident_report | preliminary_cause | 1 | 0.33% |
| incident_report | payment | 1 | 0.33% |
| incident_report | alias | 1 | 0.33% |
| incident_report | departure_time | 1 | 0.33% |
| incident_report | decision_time | 1 | 0.33% |
| incident_report | passengers | 1 | 0.33% |
| incident_report | landing | 1 | 0.33% |
| incident_report | protesters | 1 | 0.33% |
| incident_report | affected_homes | 1 | 0.33% |
| incident_report | affected_people | 1 | 0.33% |
| incident_report | detainees | 1 | 0.33% |
| incident_report | person_hit | 1 | 0.33% |
| incident_report | product | 1 | 0.33% |
| incident_report | manufacturer | 1 | 0.33% |
| incident_report | conclusion | 1 | 0.33% |
| incident_report | named_detainee | 1 | 0.33% |
| incident_report | police_on_site | 1 | 0.33% |
| incident_report | basis | 1 | 0.33% |
| incident_report | accuser | 1 | 0.33% |
| incident_report | accused | 1 | 0.33% |
| incident_report | service | 1 | 0.33% |
| incident_report | affected_count | 1 | 0.33% |
| incident_report | conduct | 1 | 0.33% |
| incident_report | case | 1 | 0.33% |
| incident_report | result | 1 | 0.33% |
| incident_report | offender | 1 | 0.33% |
| incident_report | bribe | 1 | 0.33% |
| incident_report | payer | 1 | 0.33% |
| incident_report | body | 1 | 0.33% |
| incident_report | proposal | 1 | 0.33% |
| incident_report | intended_destination | 1 | 0.33% |
| incident_report | mountain | 1 | 0.33% |
| incident_report | park | 1 | 0.33% |
| incident_report | found_time | 1 | 0.33% |
| incident_report | dropoff | 1 | 0.33% |
| incident_report | absence_since | 1 | 0.33% |
| incident_report | confirmed_killed | 1 | 0.33% |
| incident_report | statute | 1 | 0.33% |
| incident_report | hazard | 1 | 0.33% |
| incident_report | people_affected | 1 | 0.33% |
| incident_report | organizations_affected | 1 | 0.33% |
| incident_report | active_fires | 1 | 0.33% |
| incident_report | personnel | 1 | 0.33% |
| incident_report | equipment | 1 | 0.33% |
| incident_report | water_dropped | 1 | 0.33% |
| incident_report | response | 1 | 0.33% |
| incident_report | seized_goods | 1 | 0.33% |
| incident_report | test_purchase | 1 | 0.33% |
| incident_report | officer | 1 | 0.33% |
| incident_report | plate | 1 | 0.33% |
| incident_report | alert | 1 | 0.33% |
| incident_report | alert_place | 1 | 0.33% |
| incident_report | alert_time | 1 | 0.33% |
| incident_report | alert_status | 1 | 0.33% |
| incident_report | wave_place | 1 | 0.33% |
| incident_report | wave_height | 1 | 0.33% |
| incident_report | recruiters | 1 | 0.33% |
| incident_report | recruiter | 1 | 0.33% |
| incident_report | transit | 1 | 0.33% |
| incident_report | arresting_body | 1 | 0.33% |
| incident_report | country | 1 | 0.33% |
| incident_report | besieged_settlements | 1 | 0.33% |
| incident_report | controlling_group | 1 | 0.33% |
| incident_report | affected_residents | 1 | 0.33% |
| incident_report | original_area | 1 | 0.33% |
| incident_report | sold_area | 1 | 0.33% |
| incident_report | price | 1 | 0.33% |
| incident_report | required_work | 1 | 0.33% |
| incident_report | completed_work | 1 | 0.33% |
| incident_report | blocker | 1 | 0.33% |
| incident_report | unit | 1 | 0.33% |
| incident_report | local_time_note | 1 | 0.33% |
| incident_report | destroyed | 1 | 0.33% |
| incident_report | damaged | 1 | 0.33% |
| incident_report | secondary_hazard | 1 | 0.33% |
| incident_report | fine | 1 | 0.33% |
| incident_report | mass | 1 | 0.33% |
| incident_report | vessels | 1 | 0.33% |
| incident_report | escort | 1 | 0.33% |
| incident_report | from | 1 | 0.33% |
| incident_report | to | 1 | 0.33% |
| incident_report | perpetrator_group | 1 | 0.33% |
| incident_report | stored_items | 1 | 0.33% |
| incident_report | funds | 1 | 0.33% |
| incident_report | victim_count | 1 | 0.33% |
| incident_report | serious_count | 1 | 0.33% |
| incident_report | russian_victims | 1 | 0.33% |
| incident_report | people_aboard | 1 | 0.33% |
| incident_report | host | 1 | 0.33% |
| incident_report | participant | 1 | 0.33% |
| incident_report | occupation | 1 | 0.33% |
| incident_report | vaccination | 1 | 0.33% |
| incident_report | temperature | 1 | 0.33% |
| incident_report | accident_count | 1 | 0.33% |
| incident_report | other_vehicle | 1 | 0.33% |
| incident_report | victim_birth_year | 1 | 0.33% |
| incident_report | reserve_duration | 1 | 0.33% |
| incident_report | consumption_change | 1 | 0.33% |
| incident_report | companions | 1 | 0.33% |
| incident_report | injured_total | 1 | 0.33% |
| incident_report | seriously_injured | 1 | 0.33% |
| incident_report | lightly_injured | 1 | 0.33% |
| incident_report | enrollment | 1 | 0.33% |
| incident_report | capacity | 1 | 0.33% |
| incident_report | village | 1 | 0.33% |
| incident_report | area_checked | 1 | 0.33% |
| incident_report | national_team_subset | 1 | 0.33% |
| incident_report | other_players | 1 | 0.33% |
| incident_report | competition | 1 | 0.33% |
| incident_report | confirmed_dead | 1 | 0.33% |
| incident_report | consequence | 1 | 0.33% |
| incident_report | death_toll | 1 | 0.33% |
| incident_report | start_date | 1 | 0.33% |
| incident_report | region_code | 1 | 0.33% |
| incident_report | participants | 1 | 0.33% |
| incident_report | speed | 1 | 0.33% |
| incident_report | districts | 1 | 0.33% |
| incident_report | charges | 1 | 0.33% |
| incident_report | year | 1 | 0.33% |
| incident_report | extent | 1 | 0.33% |
| incident_report | detail | 1 | 0.33% |
| incident_report | citizenship | 1 | 0.33% |
| incident_report | complainant | 1 | 0.33% |
| incident_report | original | 1 | 0.33% |
| incident_report | altered | 1 | 0.33% |
| incident_report | dateline | 1 | 0.33% |
| incident_report | incident_time | 1 | 0.33% |
| incident_report | compartment | 1 | 0.33% |
| incident_report | municipality | 1 | 0.33% |
| incident_report | department | 1 | 0.33% |
| incident_report | people_on_board | 1 | 0.33% |
| incident_report | club_players | 1 | 0.33% |
| incident_report | survivors | 1 | 0.33% |
| incident_report | suspected_cause | 1 | 0.33% |
| incident_report | start | 1 | 0.33% |
| incident_report | displaced | 1 | 0.33% |
| incident_report | territory_occupied | 1 | 0.33% |
| incident_report | economic_contraction | 1 | 0.33% |
| incident_report | incident_type | 1 | 0.33% |
| incident_report | pilot | 1 | 0.33% |
| incident_report | stated_cause | 1 | 0.33% |
| incident_report | confirmation | 1 | 0.33% |
| incident_report | hospitalized | 1 | 0.33% |
| incident_report | discovery_time | 1 | 0.33% |
| incident_report | discovery_place | 1 | 0.33% |
| incident_report | settlement | 1 | 0.33% |
| incident_report | birth_years | 1 | 0.33% |
| incident_report | fire_time | 1 | 0.33% |
| incident_report | size | 1 | 0.33% |
| incident_report | intended_action | 1 | 0.33% |
| incident_report | second_location | 1 | 0.33% |
| incident_report | organizer | 1 | 0.33% |
| incident_report | targets | 1 | 0.33% |
| incident_report | alert_level | 1 | 0.33% |
| incident_report | movement_speed | 1 | 0.33% |
| incident_report | wind_speed | 1 | 0.33% |
| incident_report | gusts | 1 | 0.33% |
| incident_report | affected_areas | 1 | 0.33% |
| incident_report | dead | 1 | 0.33% |
| incident_report | production | 1 | 0.33% |
| incident_report | latest_death_time | 1 | 0.33% |
| incident_report | planned_repair | 1 | 0.33% |
| incident_report | loot | 1 | 0.33% |
| incident_report | displaced_persons | 1 | 0.33% |
| incident_report | people_along_contact_line | 1 | 0.33% |
| incident_report | pensions_lost | 1 | 0.33% |
| incident_report | schools_damaged | 1 | 0.33% |
| incident_report | schools_damaged_this_year | 1 | 0.33% |
| incident_report | houses_needing_repair | 1 | 0.33% |
| incident_report | progress | 1 | 0.33% |
| incident_report | obstacle | 1 | 0.33% |
| incident_report | contents | 1 | 0.33% |
| incident_report | weight | 1 | 0.33% |
| incident_report | responder | 1 | 0.33% |
| incident_report | speaker | 1 | 0.33% |
| incident_report | request | 1 | 0.33% |
| incident_report | army | 1 | 0.33% |
| incident_report | commander | 1 | 0.33% |
| incident_report | debt | 1 | 0.33% |
| incident_report | denial | 1 | 0.33% |
| incident_report | vehicles | 1 | 0.33% |
| incident_report | second_vehicle | 1 | 0.33% |
| incident_report | position | 1 | 0.33% |
| incident_report | stated_reason | 1 | 0.33% |
| incident_report | reporter | 1 | 0.33% |
| incident_report | scale | 1 | 0.33% |
| incident_report | crime | 1 | 0.33% |
| incident_report | entry | 1 | 0.33% |
| incident_report | additional_victims | 1 | 0.33% |
| incident_report | concern | 1 | 0.33% |
| incident_report | counterpart | 1 | 0.33% |
| incident_report | record_metadata | none |  |
| index_listing | name | 1 | 100.00% |
| index_listing | compiler | 1 | 100.00% |
| index_listing | coverage | 1 | 100.00% |
| index_listing | record_metadata | none |  |
| index_profile | name | 1 | 100.00% |
| index_profile | publisher | 1 | 100.00% |
| index_profile | criteria | 1 | 100.00% |
| index_profile | record_metadata | none |  |
| inflation_reading | period | 7 | 87.50% |
| inflation_reading | basis | 4 | 50.00% |
| inflation_reading | consumer_prices | 4 | 50.00% |
| inflation_reading | food | 4 | 50.00% |
| inflation_reading | nonfood | 4 | 50.00% |
| inflation_reading | services | 4 | 50.00% |
| inflation_reading | rate | 4 | 50.00% |
| inflation_reading | source | 1 | 12.50% |
| inflation_reading | as_of | 1 | 12.50% |
| inflation_reading | record_metadata | none |  |
| infrastructure_profile | country | 1 | 100.00% |
| infrastructure_profile | facility | 1 | 100.00% |
| infrastructure_profile | inlet_capacity | 1 | 100.00% |
| infrastructure_profile | outlet_capacity | 1 | 100.00% |
| infrastructure_profile | record_metadata | none |  |
| infrastructure_project | cost | 2 | 100.00% |
| infrastructure_project | length | 2 | 100.00% |
| infrastructure_project | object | 1 | 50.00% |
| infrastructure_project | bridge_length | 1 | 50.00% |
| infrastructure_project | funding_sources | 1 | 50.00% |
| infrastructure_project | status | 1 | 50.00% |
| infrastructure_project | deadline | 1 | 50.00% |
| infrastructure_project | name | 1 | 50.00% |
| infrastructure_project | place | 1 | 50.00% |
| infrastructure_project | underwater_length | 1 | 50.00% |
| infrastructure_project | record_metadata | none |  |
| ingredient_list | dough | 1 | 100.00% |
| ingredient_list | meat | 1 | 100.00% |
| ingredient_list | sauce | 1 | 100.00% |
| ingredient_list | tomatoes | 1 | 100.00% |
| ingredient_list | cucumbers | 1 | 100.00% |
| ingredient_list | record_metadata | none |  |
| inquiry | requesters | 1 | 100.00% |
| inquiry | co_requester | 1 | 100.00% |
| inquiry | addressee | 1 | 100.00% |
| inquiry | addressee_title | 1 | 100.00% |
| inquiry | second_addressee | 1 | 100.00% |
| inquiry | instrument | 1 | 100.00% |
| inquiry | record_metadata | none |  |
| inspection_profile | name | 1 | 100.00% |
| inspection_profile | parent | 1 | 100.00% |
| inspection_profile | formed_date | 1 | 100.00% |
| inspection_profile | predecessor | 1 | 100.00% |
| inspection_profile | record_metadata | none |  |
| inspection_report | body | 1 | 50.00% |
| inspection_report | place | 1 | 50.00% |
| inspection_report | time | 1 | 50.00% |
| inspection_report | outcome | 1 | 50.00% |
| inspection_report | start_date | 1 | 50.00% |
| inspection_report | sites_checked | 1 | 50.00% |
| inspection_report | violations | 1 | 50.00% |
| inspection_report | target | 1 | 50.00% |
| inspection_report | record_metadata | none |  |
| installation_plan | quantity | 1 | 100.00% |
| installation_plan | unit_cost | 1 | 100.00% |
| installation_plan | total_cost | 1 | 100.00% |
| installation_plan | deadline | 1 | 100.00% |
| installation_plan | location | 1 | 100.00% |
| installation_plan | item | 1 | 100.00% |
| installation_plan | record_metadata | none |  |
| installation_record | object | 1 | 100.00% |
| installation_record | time | 1 | 100.00% |
| installation_record | place | 1 | 100.00% |
| installation_record | facility | 1 | 100.00% |
| installation_record | record_metadata | none |  |
| institution_profile | name | 1 | 100.00% |
| institution_profile | established | 1 | 100.00% |
| institution_profile | established_by | 1 | 100.00% |
| institution_profile | record_metadata | none |  |
| instrument_profile | name | 2 | 100.00% |
| instrument_profile | kind | 2 | 100.00% |
| instrument_profile | location | 2 | 100.00% |
| instrument_profile | record_metadata | none |  |
| interview | interviewee | 2 | 100.00% |
| interview | outlet | 2 | 100.00% |
| interview | interviewer | 1 | 50.00% |
| interview | place | 1 | 50.00% |
| interview | record_metadata | none |  |
| interview_credit | interviewer | 1 | 100.00% |
| interview_credit | editor | 1 | 100.00% |
| interview_credit | outlet | 1 | 100.00% |
| interview_credit | rubric | 1 | 100.00% |
| interview_credit | record_metadata | none |  |
| investigation_assignment | body | 1 | 100.00% |
| investigation_assignment | subject | 1 | 100.00% |
| investigation_assignment | record_metadata | none |  |
| investment_announcement | recipient | 1 | 100.00% |
| investment_announcement | amount | 1 | 100.00% |
| investment_announcement | period | 1 | 100.00% |
| investment_announcement | agent | 1 | 100.00% |
| investment_announcement | record_metadata | none |  |
| investment_project | facility | 1 | 100.00% |
| investment_project | place | 1 | 100.00% |
| investment_project | amount | 1 | 100.00% |
| investment_project | record_metadata | none |  |
| investment_refusal | investors | 1 | 100.00% |
| investment_refusal | amount | 1 | 100.00% |
| investment_refusal | target | 1 | 100.00% |
| investment_refusal | place | 1 | 100.00% |
| investment_refusal | reason | 1 | 100.00% |
| investment_refusal | planned_period | 1 | 100.00% |
| investment_refusal | record_metadata | none |  |
| investment_summary | region | 1 | 100.00% |
| investment_summary | project_count | 1 | 100.00% |
| investment_summary | amount | 1 | 100.00% |
| investment_summary | record_metadata | none |  |
| job_fair | organizer | 1 | 100.00% |
| job_fair | target_group | 1 | 100.00% |
| job_fair | vacancies | 1 | 100.00% |
| job_fair | salary | 1 | 100.00% |
| job_fair | benefits | 1 | 100.00% |
| job_fair | record_metadata | none |  |
| june_case_outcomes | period | 1 | 100.00% |
| june_case_outcomes | civil_final_decisions | 1 | 100.00% |
| june_case_outcomes | acquitted | 1 | 100.00% |
| june_case_outcomes | released_from_punishment | 1 | 100.00% |
| june_case_outcomes | cases_opened | 1 | 100.00% |
| june_case_outcomes | sentences_reduced | 1 | 100.00% |
| june_case_outcomes | record_metadata | none |  |
| justified_tariff | rate | 1 | 100.00% |
| justified_tariff | time | 1 | 100.00% |
| justified_tariff | issuer | 1 | 100.00% |
| justified_tariff | record_metadata | none |  |
| kuznetskie_medvedi_ticket_price | sector | 2 | 100.00% |
| kuznetskie_medvedi_ticket_price | price | 2 | 100.00% |
| kuznetskie_medvedi_ticket_price | team | 1 | 50.00% |
| kuznetskie_medvedi_ticket_price | competition | 1 | 50.00% |
| kuznetskie_medvedi_ticket_price | old_price | 1 | 50.00% |
| kuznetskie_medvedi_ticket_price | record_metadata | none |  |
| land_allocation | count | 1 | 100.00% |
| land_allocation | area | 1 | 100.00% |
| land_allocation | region | 1 | 100.00% |
| land_allocation | record_metadata | none |  |
| legal_case | defendant | 46 | 50.55% |
| legal_case | court | 35 | 38.46% |
| legal_case | charge | 27 | 29.67% |
| legal_case | statute | 15 | 16.48% |
| legal_case | plaintiff | 13 | 14.29% |
| legal_case | place | 11 | 12.09% |
| legal_case | authority | 10 | 10.99% |
| legal_case | status | 9 | 9.89% |
| legal_case | outcome | 9 | 9.89% |
| legal_case | charges | 9 | 9.89% |
| legal_case | sentence | 9 | 9.89% |
| legal_case | amount | 9 | 9.89% |
| legal_case | suspect | 8 | 8.79% |
| legal_case | time | 8 | 8.79% |
| legal_case | defendants | 8 | 8.79% |
| legal_case | penalty | 7 | 7.69% |
| legal_case | subject | 7 | 7.69% |
| legal_case | date | 7 | 7.69% |
| legal_case | offense | 6 | 6.59% |
| legal_case | arrest_date | 6 | 6.59% |
| legal_case | judge | 5 | 5.49% |
| legal_case | fine | 5 | 5.49% |
| legal_case | action | 4 | 4.40% |
| legal_case | investigating_body | 4 | 4.40% |
| legal_case | facility | 4 | 4.40% |
| legal_case | agency | 4 | 4.40% |
| legal_case | hearing_date | 4 | 4.40% |
| legal_case | allegation | 3 | 3.30% |
| legal_case | claim | 3 | 3.30% |
| legal_case | case | 3 | 3.30% |
| legal_case | prosecutor | 3 | 3.30% |
| legal_case | custody_status | 3 | 3.30% |
| legal_case | document | 3 | 3.30% |
| legal_case | restriction | 2 | 2.20% |
| legal_case | verdict | 2 | 2.20% |
| legal_case | body | 2 | 2.20% |
| legal_case | filing_date | 2 | 2.20% |
| legal_case | complainant | 2 | 2.20% |
| legal_case | detention_place | 2 | 2.20% |
| legal_case | detention_term | 2 | 2.20% |
| legal_case | location | 2 | 2.20% |
| legal_case | venue | 2 | 2.20% |
| legal_case | additional_charge | 2 | 2.20% |
| legal_case | prison_term | 2 | 2.20% |
| legal_case | instrument | 2 | 2.20% |
| legal_case | person | 1 | 1.10% |
| legal_case | plaintiff_person | 1 | 1.10% |
| legal_case | defense_lawyer | 1 | 1.10% |
| legal_case | compensation | 1 | 1.10% |
| legal_case | court_costs | 1 | 1.10% |
| legal_case | next_hearing | 1 | 1.10% |
| legal_case | position | 1 | 1.10% |
| legal_case | asset_action | 1 | 1.10% |
| legal_case | charging_authority | 1 | 1.10% |
| legal_case | vote | 1 | 1.10% |
| legal_case | additional_measure | 1 | 1.10% |
| legal_case | claimants | 1 | 1.10% |
| legal_case | measure | 1 | 1.10% |
| legal_case | compensation_azattyk | 1 | 1.10% |
| legal_case | compensation_zanoza | 1 | 1.10% |
| legal_case | airline | 1 | 1.10% |
| legal_case | regulator | 1 | 1.10% |
| legal_case | ministry | 1 | 1.10% |
| legal_case | disputed_fee | 1 | 1.10% |
| legal_case | until | 1 | 1.10% |
| legal_case | suspects | 1 | 1.10% |
| legal_case | co_suspect | 1 | 1.10% |
| legal_case | witness | 1 | 1.10% |
| legal_case | source | 1 | 1.10% |
| legal_case | case_type | 1 | 1.10% |
| legal_case | term | 1 | 1.10% |
| legal_case | related_company | 1 | 1.10% |
| legal_case | alleged_year | 1 | 1.10% |
| legal_case | filing | 1 | 1.10% |
| legal_case | additional_penalty | 1 | 1.10% |
| legal_case | co_defendant | 1 | 1.10% |
| legal_case | incident_date | 1 | 1.10% |
| legal_case | appeals_court | 1 | 1.10% |
| legal_case | appeal_time | 1 | 1.10% |
| legal_case | occupation | 1 | 1.10% |
| legal_case | stolen_amount | 1 | 1.10% |
| legal_case | maximum_penalty | 1 | 1.10% |
| legal_case | object | 1 | 1.10% |
| legal_case | detention_extended_until | 1 | 1.10% |
| legal_case | sanction | 1 | 1.10% |
| legal_case | preventive_measure | 1 | 1.10% |
| legal_case | detention_facility | 1 | 1.10% |
| legal_case | first_hearing | 1 | 1.10% |
| legal_case | proceeding_mode | 1 | 1.10% |
| legal_case | patent_count | 1 | 1.10% |
| legal_case | favored_party | 1 | 1.10% |
| legal_case | opponent | 1 | 1.10% |
| legal_case | trial_court | 1 | 1.10% |
| legal_case | conviction_date | 1 | 1.10% |
| legal_case | appellate_court | 1 | 1.10% |
| legal_case | subjects | 1 | 1.10% |
| legal_case | reporting_body | 1 | 1.10% |
| legal_case | charge_date | 1 | 1.10% |
| legal_case | proceeding | 1 | 1.10% |
| legal_case | arrest_place | 1 | 1.10% |
| legal_case | detention_until | 1 | 1.10% |
| legal_case | lawyer | 1 | 1.10% |
| legal_case | suspected_offense | 1 | 1.10% |
| legal_case | evidence | 1 | 1.10% |
| legal_case | decision | 1 | 1.10% |
| legal_case | appeal_period | 1 | 1.10% |
| legal_case | fact | 1 | 1.10% |
| legal_case | investigators | 1 | 1.10% |
| legal_case | filing_time | 1 | 1.10% |
| legal_case | plaintiffs | 1 | 1.10% |
| legal_case | hearing_court | 1 | 1.10% |
| legal_case | sentencing_court | 1 | 1.10% |
| legal_case | company | 1 | 1.10% |
| legal_case | claimed_amount | 1 | 1.10% |
| legal_case | awarded_amount | 1 | 1.10% |
| legal_case | state_fee | 1 | 1.10% |
| legal_case | address | 1 | 1.10% |
| legal_case | premises | 1 | 1.10% |
| legal_case | occupied_since | 1 | 1.10% |
| legal_case | lower_court | 1 | 1.10% |
| legal_case | max_fine | 1 | 1.10% |
| legal_case | hearing_length | 1 | 1.10% |
| legal_case | victims_count | 1 | 1.10% |
| legal_case | ruling | 1 | 1.10% |
| legal_case | cause | 1 | 1.10% |
| legal_case | beneficiary | 1 | 1.10% |
| legal_case | alias | 1 | 1.10% |
| legal_case | law | 1 | 1.10% |
| legal_case | cases_filed | 1 | 1.10% |
| legal_case | case_year | 1 | 1.10% |
| legal_case | alleged_group | 1 | 1.10% |
| legal_case | release | 1 | 1.10% |
| legal_case | release_year | 1 | 1.10% |
| legal_case | plot | 1 | 1.10% |
| legal_case | agent | 1 | 1.10% |
| legal_case | site | 1 | 1.10% |
| legal_case | introduced | 1 | 1.10% |
| legal_case | deadline | 1 | 1.10% |
| legal_case | region | 1 | 1.10% |
| legal_case | license_suspension | 1 | 1.10% |
| legal_case | issuer | 1 | 1.10% |
| legal_case | holder | 1 | 1.10% |
| legal_case | basis | 1 | 1.10% |
| legal_case | appellant | 1 | 1.10% |
| legal_case | max_sentence | 1 | 1.10% |
| legal_case | offense_description | 1 | 1.10% |
| legal_case | co_plaintiff | 1 | 1.10% |
| legal_case | organization | 1 | 1.10% |
| legal_case | main_figure | 1 | 1.10% |
| legal_case | project | 1 | 1.10% |
| legal_case | alleged_amount | 1 | 1.10% |
| legal_case | allocation | 1 | 1.10% |
| legal_case | period | 1 | 1.10% |
| legal_case | potential_victim | 1 | 1.10% |
| legal_case | custody | 1 | 1.10% |
| legal_case | order | 1 | 1.10% |
| legal_case | places | 1 | 1.10% |
| legal_case | max_penalty | 1 | 1.10% |
| legal_case | theft_count | 1 | 1.10% |
| legal_case | record_metadata | none |  |
| legal_instrument | name | 1 | 100.00% |
| legal_instrument | effective_date | 1 | 100.00% |
| legal_instrument | tax_rate | 1 | 100.00% |
| legal_instrument | record_metadata | none |  |
| legal_provision | article | 1 | 100.00% |
| legal_provision | source | 1 | 100.00% |
| legal_provision | text | 1 | 100.00% |
| legal_provision | record_metadata | none |  |
| legal_reform | initiator | 1 | 100.00% |
| legal_reform | instrument | 1 | 100.00% |
| legal_reform | related_instrument | 1 | 100.00% |
| legal_reform | effective_time | 1 | 100.00% |
| legal_reform | record_metadata | none |  |
| legal_request | applicant | 1 | 100.00% |
| legal_request | addressee | 1 | 100.00% |
| legal_request | legal_basis | 1 | 100.00% |
| legal_request | subject | 1 | 100.00% |
| legal_request | record_metadata | none |  |
| legislation_status | instrument | 1 | 100.00% |
| legislation_status | status | 1 | 100.00% |
| legislation_status | bodies | 1 | 100.00% |
| legislation_status | expected_time | 1 | 100.00% |
| legislation_status | record_metadata | none |  |
| legislative_action | place | 1 | 100.00% |
| legislative_action | instrument | 1 | 100.00% |
| legislative_action | action | 1 | 100.00% |
| legislative_action | record_metadata | none |  |
| legislative_change | law | 1 | 100.00% |
| legislative_change | adopted_by | 1 | 100.00% |
| legislative_change | effect | 1 | 100.00% |
| legislative_change | record_metadata | none |  |
| legislative_outcome | actor | 1 | 100.00% |
| legislative_outcome | body | 1 | 100.00% |
| legislative_outcome | action | 1 | 100.00% |
| legislative_outcome | measure | 1 | 100.00% |
| legislative_outcome | target_law | 1 | 100.00% |
| legislative_outcome | record_metadata | none |  |
| legislative_proposal | subject | 3 | 37.50% |
| legislative_proposal | instrument | 2 | 25.00% |
| legislative_proposal | amends | 2 | 25.00% |
| legislative_proposal | deadline | 2 | 25.00% |
| legislative_proposal | initiator | 2 | 25.00% |
| legislative_proposal | law | 2 | 25.00% |
| legislative_proposal | threshold | 2 | 25.00% |
| legislative_proposal | region | 1 | 12.50% |
| legislative_proposal | discount | 1 | 12.50% |
| legislative_proposal | tax | 1 | 12.50% |
| legislative_proposal | status | 1 | 12.50% |
| legislative_proposal | sponsor | 1 | 12.50% |
| legislative_proposal | legislature | 1 | 12.50% |
| legislative_proposal | drafter | 1 | 12.50% |
| legislative_proposal | article | 1 | 12.50% |
| legislative_proposal | published_time | 1 | 12.50% |
| legislative_proposal | published_on | 1 | 12.50% |
| legislative_proposal | readiness | 1 | 12.50% |
| legislative_proposal | planned_time | 1 | 12.50% |
| legislative_proposal | body | 1 | 12.50% |
| legislative_proposal | developer | 1 | 12.50% |
| legislative_proposal | proposed_date | 1 | 12.50% |
| legislative_proposal | assessment | 1 | 12.50% |
| legislative_proposal | assessor | 1 | 12.50% |
| legislative_proposal | target | 1 | 12.50% |
| legislative_proposal | initiators | 1 | 12.50% |
| legislative_proposal | beneficiary | 1 | 12.50% |
| legislative_proposal | record_metadata | none |  |
| legislative_vote | body | 1 | 50.00% |
| legislative_vote | measure | 1 | 50.00% |
| legislative_vote | time | 1 | 50.00% |
| legislative_vote | in_favor | 1 | 50.00% |
| legislative_vote | against | 1 | 50.00% |
| legislative_vote | for_count | 1 | 50.00% |
| legislative_vote | against_count | 1 | 50.00% |
| legislative_vote | subject | 1 | 50.00% |
| legislative_vote | record_metadata | none |  |
| library_reopening | facility | 1 | 100.00% |
| library_reopening | place | 1 | 100.00% |
| library_reopening | closed_in | 1 | 100.00% |
| library_reopening | reopened | 1 | 100.00% |
| library_reopening | tour_days | 1 | 100.00% |
| library_reopening | tour_time | 1 | 100.00% |
| library_reopening | phone | 1 | 100.00% |
| library_reopening | record_metadata | none |  |
| license_annulment | authority | 1 | 100.00% |
| license_annulment | action | 1 | 100.00% |
| license_annulment | targets | 1 | 100.00% |
| license_annulment | place | 1 | 100.00% |
| license_annulment | other_place | 1 | 100.00% |
| license_annulment | time | 1 | 100.00% |
| license_annulment | record_metadata | none |  |
| loan_application | identity | 1 | 100.00% |
| loan_application | passport | 1 | 100.00% |
| loan_application | age | 1 | 100.00% |
| loan_application | amount | 1 | 100.00% |
| loan_application | term | 1 | 100.00% |
| loan_application | decision_time | 1 | 100.00% |
| loan_application | record_metadata | none |  |
| location_listing | city | 6 | 100.00% |
| location_listing | country | 6 | 100.00% |
| location_listing | record_metadata | none |  |
| market_comparison | russia_volume | 1 | 100.00% |
| market_comparison | western_europe_volume | 1 | 100.00% |
| market_comparison | period | 1 | 100.00% |
| market_comparison | record_metadata | none |  |
| market_quote | instrument | 2 | 100.00% |
| market_quote | rate | 2 | 100.00% |
| market_quote | high | 2 | 100.00% |
| market_quote | official | 2 | 100.00% |
| market_quote | time | 1 | 50.00% |
| market_quote | record_metadata | none |  |
| market_report | period | 1 | 100.00% |
| market_report | excluded_count | 1 | 100.00% |
| market_report | current_count | 1 | 100.00% |
| market_report | turnover | 1 | 100.00% |
| market_report | illegal_share | 1 | 100.00% |
| market_report | record_metadata | none |  |
| market_snapshot | public_procurement | 1 | 50.00% |
| market_snapshot | domestic_production | 1 | 50.00% |
| market_snapshot | import_drop | 1 | 50.00% |
| market_snapshot | domestic_share_2015 | 1 | 50.00% |
| market_snapshot | domestic_share_2016 | 1 | 50.00% |
| market_snapshot | forecast_share | 1 | 50.00% |
| market_snapshot | place | 1 | 50.00% |
| market_snapshot | monetary_base_manat | 1 | 50.00% |
| market_snapshot | monetary_base_usd | 1 | 50.00% |
| market_snapshot | prior_date | 1 | 50.00% |
| market_snapshot | prior_base_manat | 1 | 50.00% |
| market_snapshot | dollarization | 1 | 50.00% |
| market_snapshot | record_metadata | none |  |
| market_statistic | period | 2 | 66.67% |
| market_statistic | change | 2 | 66.67% |
| market_statistic | comparison_period | 2 | 66.67% |
| market_statistic | destination | 1 | 33.33% |
| market_statistic | share | 1 | 33.33% |
| market_statistic | source | 1 | 33.33% |
| market_statistic | record_metadata | none |  |
| match | date | 6 | 100.00% |
| match | weekday | 6 | 100.00% |
| match | group | 6 | 100.00% |
| match | time | 6 | 100.00% |
| match | home_team | 6 | 100.00% |
| match | away_team | 6 | 100.00% |
| match | broadcaster | 6 | 100.00% |
| match | record_metadata | none |  |
| match_fixture | date | 7 | 100.00% |
| match_fixture | opponent | 5 | 71.43% |
| match_fixture | place | 3 | 42.86% |
| match_fixture | team | 3 | 42.86% |
| match_fixture | competition | 1 | 14.29% |
| match_fixture | round | 1 | 14.29% |
| match_fixture | team_1 | 1 | 14.29% |
| match_fixture | team_2 | 1 | 14.29% |
| match_fixture | match | 1 | 14.29% |
| match_fixture | origin | 1 | 14.29% |
| match_fixture | record_metadata | none |  |
| match_mention | matchup | 1 | 100.00% |
| match_mention | record_metadata | none |  |
| match_proposal | opponent | 1 | 100.00% |
| match_proposal | matches | 1 | 100.00% |
| match_proposal | venue | 1 | 100.00% |
| match_proposal | record_metadata | none |  |
| match_report | match | 1 | 100.00% |
| match_report | score | 1 | 100.00% |
| match_report | veterans | 1 | 100.00% |
| match_report | opponents | 1 | 100.00% |
| match_report | commentator | 1 | 100.00% |
| match_report | record_metadata | none |  |
| match_result | score | 22 | 70.97% |
| match_result | winner | 15 | 48.39% |
| match_result | loser | 13 | 41.94% |
| match_result | round | 11 | 35.48% |
| match_result | competition | 9 | 29.03% |
| match_result | result | 8 | 25.81% |
| match_result | place | 6 | 19.35% |
| match_result | date | 5 | 16.13% |
| match_result | home | 4 | 12.90% |
| match_result | away | 4 | 12.90% |
| match_result | team_1 | 3 | 9.68% |
| match_result | team_2 | 3 | 9.68% |
| match_result | tries | 3 | 9.68% |
| match_result | conversions | 3 | 9.68% |
| match_result | stage | 3 | 9.68% |
| match_result | venue | 2 | 6.45% |
| match_result | duration | 2 | 6.45% |
| match_result | time | 2 | 6.45% |
| match_result | matchup | 1 | 3.23% |
| match_result | day | 1 | 3.23% |
| match_result | team | 1 | 3.23% |
| match_result | opponent | 1 | 3.23% |
| match_result | margin | 1 | 3.23% |
| match_result | series | 1 | 3.23% |
| match_result | hat_trick | 1 | 3.23% |
| match_result | record_metadata | none |  |
| material_profile | name | 1 | 100.00% |
| material_profile | base_metal | 1 | 100.00% |
| material_profile | additives | 1 | 100.00% |
| material_profile | form | 1 | 100.00% |
| material_profile | thickness | 1 | 100.00% |
| material_profile | strength_comparison | 1 | 100.00% |
| material_profile | record_metadata | none |  |
| medal_result | occupation | 6 | 100.00% |
| medal_result | medal | 4 | 66.67% |
| medal_result | discipline | 4 | 66.67% |
| medal_result | athlete | 4 | 66.67% |
| medal_result | athletes | 2 | 33.33% |
| medal_result | category | 2 | 33.33% |
| medal_result | result | 2 | 33.33% |
| medal_result | team | 1 | 16.67% |
| medal_result | record_metadata | none |  |
| medal_target | body | 1 | 100.00% |
| medal_target | goal | 1 | 100.00% |
| medal_target | event | 1 | 100.00% |
| medal_target | year | 1 | 100.00% |
| medal_target | benchmark | 1 | 100.00% |
| medal_target | record_metadata | none |  |
| media_item | outlet | 1 | 100.00% |
| media_item | author_role | 1 | 100.00% |
| media_item | artifact | 1 | 100.00% |
| media_item | record_metadata | none |  |
| media_outlet_profile | name | 1 | 100.00% |
| media_outlet_profile | russian_name | 1 | 100.00% |
| media_outlet_profile | record_metadata | none |  |
| media_profile | name | 1 | 100.00% |
| media_profile | descriptor | 1 | 100.00% |
| media_profile | record_metadata | none |  |
| media_report | outlet | 2 | 100.00% |
| media_report | source | 1 | 50.00% |
| media_report | date | 1 | 50.00% |
| media_report | record_metadata | none |  |
| medical_aid | provider | 1 | 100.00% |
| medical_aid | patients | 1 | 100.00% |
| medical_aid | record_metadata | none |  |
| meeting | participant | 7 | 70.00% |
| meeting | date | 7 | 70.00% |
| meeting | place | 6 | 60.00% |
| meeting | counterparty | 2 | 20.00% |
| meeting | subject | 2 | 20.00% |
| meeting | counterparts | 2 | 20.00% |
| meeting | counterpart | 1 | 10.00% |
| meeting | participants | 1 | 10.00% |
| meeting | body | 1 | 10.00% |
| meeting | time | 1 | 10.00% |
| meeting | other_participant | 1 | 10.00% |
| meeting | event | 1 | 10.00% |
| meeting | host | 1 | 10.00% |
| meeting | guest | 1 | 10.00% |
| meeting | record_metadata | none |  |
| meeting_plan | place | 1 | 100.00% |
| meeting_plan | host | 1 | 100.00% |
| meeting_plan | invitees | 1 | 100.00% |
| meeting_plan | record_metadata | none |  |
| merger_plan | clubs | 1 | 100.00% |
| merger_plan | training_base | 1 | 100.00% |
| merger_plan | home_matches | 1 | 100.00% |
| merger_plan | record_metadata | none |  |
| metallurg_ticket_price | sector | 4 | 100.00% |
| metallurg_ticket_price | price | 4 | 100.00% |
| metallurg_ticket_price | team | 1 | 25.00% |
| metallurg_ticket_price | season | 1 | 25.00% |
| metallurg_ticket_price | record_metadata | none |  |
| military_deployment | force | 1 | 100.00% |
| military_deployment | place | 1 | 100.00% |
| military_deployment | time | 1 | 100.00% |
| military_deployment | size | 1 | 100.00% |
| military_deployment | command | 1 | 100.00% |
| military_deployment | record_metadata | none |  |
| minimum_wage | place | 6 | 100.00% |
| minimum_wage | amount | 6 | 100.00% |
| minimum_wage | record_metadata | none |  |
| missile_plan | missile | 1 | 100.00% |
| missile_plan | count | 1 | 100.00% |
| missile_plan | distance | 1 | 100.00% |
| missile_plan | impact_distance | 1 | 100.00% |
| missile_plan | target_area | 1 | 100.00% |
| missile_plan | deadline | 1 | 100.00% |
| missile_plan | record_metadata | none |  |
| mono_diet | name | 1 | 100.00% |
| mono_diet | max_duration | 1 | 100.00% |
| mono_diet | daily_amount | 1 | 100.00% |
| mono_diet | meals | 1 | 100.00% |
| mono_diet | record_metadata | none |  |
| mortgage_forecast | source | 1 | 100.00% |
| mortgage_forecast | metric | 1 | 100.00% |
| mortgage_forecast | near_term_level | 1 | 100.00% |
| mortgage_forecast | near_term_time | 1 | 100.00% |
| mortgage_forecast | later_level | 1 | 100.00% |
| mortgage_forecast | later_time | 1 | 100.00% |
| mortgage_forecast | record_metadata | none |  |
| navigation_period | subject | 1 | 100.00% |
| navigation_period | status | 1 | 100.00% |
| navigation_period | start | 1 | 100.00% |
| navigation_period | end | 1 | 100.00% |
| navigation_period | record_metadata | none |  |
| negotiation | parties | 1 | 100.00% |
| negotiation | counterparty | 1 | 100.00% |
| negotiation | status | 1 | 100.00% |
| negotiation | record_metadata | none |  |
| negotiation_attempt | place | 1 | 100.00% |
| negotiation_attempt | participants | 1 | 100.00% |
| negotiation_attempt | time | 1 | 100.00% |
| negotiation_attempt | result | 1 | 100.00% |
| negotiation_attempt | record_metadata | none |  |
| network | stations | 1 | 100.00% |
| network | total_capacity | 1 | 100.00% |
| network | deadline | 1 | 100.00% |
| network | record_metadata | none |  |
| news_item | place | 3 | 100.00% |
| news_item | summary | 3 | 100.00% |
| news_item | record_metadata | none |  |
| nutrition_fact | food | 1 | 100.00% |
| nutrition_fact | amount | 1 | 100.00% |
| nutrition_fact | calories | 1 | 100.00% |
| nutrition_fact | record_metadata | none |  |
| nutrition_profile | food | 1 | 100.00% |
| nutrition_profile | amount | 1 | 100.00% |
| nutrition_profile | energy | 1 | 100.00% |
| nutrition_profile | fiber | 1 | 100.00% |
| nutrition_profile | record_metadata | none |  |
| official_profile | name | 3 | 100.00% |
| official_profile | title | 3 | 100.00% |
| official_profile | organization | 2 | 66.67% |
| official_profile | record_metadata | none |  |
| oil_supply_plan | reduced_source | 1 | 100.00% |
| oil_supply_plan | alternative_origin | 1 | 100.00% |
| oil_supply_plan | destination | 1 | 100.00% |
| oil_supply_plan | assessment | 1 | 100.00% |
| oil_supply_plan | record_metadata | none |  |
| olympic_result | games | 7 | 100.00% |
| olympic_result | medals | 7 | 100.00% |
| olympic_result | record_metadata | none |  |
| operation_report | vessel | 1 | 50.00% |
| operation_report | aircraft | 1 | 50.00% |
| operation_report | second_aircraft | 1 | 50.00% |
| operation_report | theater | 1 | 50.00% |
| operation_report | sorties | 1 | 50.00% |
| operation_report | targets | 1 | 50.00% |
| operation_report | enemy | 1 | 50.00% |
| operation_report | missile | 1 | 50.00% |
| operation_report | port | 1 | 50.00% |
| operation_report | name | 1 | 50.00% |
| operation_report | place | 1 | 50.00% |
| operation_report | time | 1 | 50.00% |
| operation_report | venues_checked | 1 | 50.00% |
| operation_report | protocols | 1 | 50.00% |
| operation_report | drivers_cited | 1 | 50.00% |
| operation_report | detained | 1 | 50.00% |
| operation_report | detention_reason | 1 | 50.00% |
| operation_report | record_metadata | none |  |
| operation_summary | operations | 1 | 100.00% |
| operation_summary | volume_seized | 1 | 100.00% |
| operation_summary | admin_cases | 1 | 100.00% |
| operation_summary | record_metadata | none |  |
| organization_profile | name | 12 | 100.00% |
| organization_profile | location | 4 | 33.33% |
| organization_profile | principle | 1 | 8.33% |
| organization_profile | leader | 1 | 8.33% |
| organization_profile | residents | 1 | 8.33% |
| organization_profile | country | 1 | 8.33% |
| organization_profile | place | 1 | 8.33% |
| organization_profile | year | 1 | 8.33% |
| organization_profile | abbreviation | 1 | 8.33% |
| organization_profile | type | 1 | 8.33% |
| organization_profile | founders | 1 | 8.33% |
| organization_profile | founded | 1 | 8.33% |
| organization_profile | record_metadata | none |  |
| outage_schedule | location | 1 | 100.00% |
| outage_schedule | end_date | 1 | 100.00% |
| outage_schedule | volume | 1 | 100.00% |
| outage_schedule | period | 1 | 100.00% |
| outage_schedule | cause | 1 | 100.00% |
| outage_schedule | record_metadata | none |  |
| outbreak_record | disease | 1 | 100.00% |
| outbreak_record | time | 1 | 100.00% |
| outbreak_record | scope | 1 | 100.00% |
| outbreak_record | record_metadata | none |  |
| overall_standings | winner | 1 | 100.00% |
| overall_standings | country | 1 | 100.00% |
| overall_standings | second | 1 | 100.00% |
| overall_standings | third | 1 | 100.00% |
| overall_standings | record_metadata | none |  |
| ownership_limit | limit | 1 | 100.00% |
| ownership_limit | applies_to | 1 | 100.00% |
| ownership_limit | place | 1 | 100.00% |
| ownership_limit | excluded | 1 | 100.00% |
| ownership_limit | record_metadata | none |  |
| ownership_outcome | remaining_stake_holder | 1 | 100.00% |
| ownership_outcome | remaining_stake | 1 | 100.00% |
| ownership_outcome | controlling_stake | 1 | 100.00% |
| ownership_outcome | asset_retained | 1 | 100.00% |
| ownership_outcome | record_metadata | none |  |
| ownership_stake | company | 7 | 87.50% |
| ownership_stake | owner | 5 | 62.50% |
| ownership_stake | share | 4 | 50.00% |
| ownership_stake | stake | 4 | 50.00% |
| ownership_stake | holder | 3 | 37.50% |
| ownership_stake | issuer | 1 | 12.50% |
| ownership_stake | record_metadata | none |  |
| pardon_act | signer | 1 | 100.00% |
| pardon_act | date | 1 | 100.00% |
| pardon_act | count | 1 | 100.00% |
| pardon_act | record_metadata | none |  |
| pardon_decree | issuer | 1 | 100.00% |
| pardon_decree | occasion | 1 | 100.00% |
| pardon_decree | names_count | 1 | 100.00% |
| pardon_decree | political_prisoners_named | 1 | 100.00% |
| pardon_decree | record_metadata | none |  |
| participant_listing | project | 1 | 100.00% |
| participant_listing | participants | 1 | 100.00% |
| participant_listing | record_metadata | none |  |
| participant_summary | count | 1 | 100.00% |
| participant_summary | group | 1 | 100.00% |
| participant_summary | age | 1 | 100.00% |
| participant_summary | record_metadata | none |  |
| party_rating | party | 4 | 100.00% |
| party_rating | rating | 4 | 100.00% |
| party_rating | record_metadata | none |  |
| passport_measure | signer | 1 | 100.00% |
| passport_measure | document | 1 | 100.00% |
| passport_measure | beneficiaries | 1 | 100.00% |
| passport_measure | spokesperson | 1 | 100.00% |
| passport_measure | record_metadata | none |  |
| pathogen_profile | name | 1 | 100.00% |
| pathogen_profile | circulation_place | 1 | 100.00% |
| pathogen_profile | record_metadata | none |  |
| payment_obligation | year | 3 | 100.00% |
| payment_obligation | amount | 3 | 100.00% |
| payment_obligation | includes | 1 | 33.33% |
| payment_obligation | payee | 1 | 33.33% |
| payment_obligation | record_metadata | none |  |
| penalty | offense | 3 | 100.00% |
| penalty | amount | 3 | 100.00% |
| penalty | record_metadata | none |  |
| pension_statistics | as_of | 1 | 100.00% |
| pension_statistics | average_pension | 1 | 100.00% |
| pension_statistics | average_income | 1 | 100.00% |
| pension_statistics | record_metadata | none |  |
| performance | performer | 1 | 100.00% |
| performance | song | 1 | 100.00% |
| performance | country | 1 | 100.00% |
| performance | order | 1 | 100.00% |
| performance | record_metadata | none |  |
| performance_listing | work | 2 | 100.00% |
| performance_listing | composer | 2 | 100.00% |
| performance_listing | conductor | 1 | 50.00% |
| performance_listing | venue | 1 | 50.00% |
| performance_listing | choreographer | 1 | 50.00% |
| performance_listing | premiere_date | 1 | 50.00% |
| performance_listing | record_metadata | none |  |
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
| person_profile | new_position | 1 | 0.11% |
| person_profile | tenure_length | 1 | 0.11% |
| person_profile | score | 1 | 0.11% |
| person_profile | school | 1 | 0.11% |
| person_profile | nomination | 1 | 0.11% |
| person_profile | contest | 1 | 0.11% |
| person_profile | studies | 1 | 0.11% |
| person_profile | interests | 1 | 0.11% |
| person_profile | treatment_place | 1 | 0.11% |
| person_profile | prior_office | 1 | 0.11% |
| person_profile | elephants_killed | 1 | 0.11% |
| person_profile | tigers_killed | 1 | 0.11% |
| person_profile | leopards_killed | 1 | 0.11% |
| person_profile | person | 1 | 0.11% |
| person_profile | registry | 1 | 0.11% |
| person_profile | jurisdiction | 1 | 0.11% |
| person_profile | diplomatic_post | 1 | 0.11% |
| person_profile | ambassadorial_post | 1 | 0.11% |
| person_profile | death_year | 1 | 0.11% |
| person_profile | burial_place | 1 | 0.11% |
| person_profile | former_spouse | 1 | 0.11% |
| person_profile | partner | 1 | 0.11% |
| person_profile | of | 1 | 0.11% |
| person_profile | appointed | 1 | 0.11% |
| person_profile | prior_record | 1 | 0.11% |
| person_profile | cause_of_death | 1 | 0.11% |
| person_profile | latin_name | 1 | 0.11% |
| person_profile | handle | 1 | 0.11% |
| person_profile | date | 1 | 0.11% |
| person_profile | days_imprisoned | 1 | 0.11% |
| person_profile | background | 1 | 0.11% |
| person_profile | former_organization | 1 | 0.11% |
| person_profile | registration | 1 | 0.11% |
| person_profile | street | 1 | 0.11% |
| person_profile | lawyer | 1 | 0.11% |
| person_profile | listing | 1 | 0.11% |
| person_profile | representative_of | 1 | 0.11% |
| person_profile | subject | 1 | 0.11% |
| person_profile | prior_placement | 1 | 0.11% |
| person_profile | entered_family | 1 | 0.11% |
| person_profile | relation_to_defendant | 1 | 0.11% |
| person_profile | last_club | 1 | 0.11% |
| person_profile | quoted_by | 1 | 0.11% |
| person_profile | later_title | 1 | 0.11% |
| person_profile | start_date | 1 | 0.11% |
| person_profile | predecessor | 1 | 0.11% |
| person_profile | employed_since | 1 | 0.11% |
| person_profile | correspondent_since | 1 | 0.11% |
| person_profile | representative | 1 | 0.11% |
| person_profile | previous_organization | 1 | 0.11% |
| person_profile | first_name | 1 | 0.11% |
| person_profile | second_name | 1 | 0.11% |
| person_profile | plate | 1 | 0.11% |
| person_profile | geopolitical_entity | 1 | 0.11% |
| person_profile | candidacy | 1 | 0.11% |
| person_profile | claimed_age | 1 | 0.11% |
| person_profile | arrival | 1 | 0.11% |
| person_profile | craft | 1 | 0.11% |
| person_profile | former_position | 1 | 0.11% |
| person_profile | administration | 1 | 0.11% |
| person_profile | previous_role | 1 | 0.11% |
| person_profile | previous_place | 1 | 0.11% |
| person_profile | facility | 1 | 0.11% |
| person_profile | job | 1 | 0.11% |
| person_profile | previous_period | 1 | 0.11% |
| person_profile | social_name | 1 | 0.11% |
| person_profile | later_club | 1 | 0.11% |
| person_profile | associated_person | 1 | 0.11% |
| person_profile | sentence | 1 | 0.11% |
| person_profile | client | 1 | 0.11% |
| person_profile | employment | 1 | 0.11% |
| person_profile | custody | 1 | 0.11% |
| person_profile | session | 1 | 0.11% |
| person_profile | duration | 1 | 0.11% |
| person_profile | registered_at | 1 | 0.11% |
| person_profile | resident_since | 1 | 0.11% |
| person_profile | citizenship_since | 1 | 0.11% |
| person_profile | chair_since | 1 | 0.11% |
| person_profile | member_since | 1 | 0.11% |
| person_profile | family_origin | 1 | 0.11% |
| person_profile | committee | 1 | 0.11% |
| person_profile | project | 1 | 0.11% |
| person_profile | city | 1 | 0.11% |
| person_profile | band | 1 | 0.11% |
| person_profile | family | 1 | 0.11% |
| person_profile | approval | 1 | 0.11% |
| person_profile | married_since | 1 | 0.11% |
| person_profile | son | 1 | 0.11% |
| person_profile | ban_duration | 1 | 0.11% |
| person_profile | substance | 1 | 0.11% |
| person_profile | prospective_position | 1 | 0.11% |
| person_profile | start_year | 1 | 0.11% |
| person_profile | additional_title | 1 | 0.11% |
| person_profile | current_location | 1 | 0.11% |
| person_profile | residence_status | 1 | 0.11% |
| person_profile | suspicion | 1 | 0.11% |
| person_profile | property | 1 | 0.11% |
| person_profile | alleged_ties | 1 | 0.11% |
| person_profile | public_role | 1 | 0.11% |
| person_profile | business_role | 1 | 0.11% |
| person_profile | regions_run | 1 | 0.11% |
| person_profile | total_distance | 1 | 0.11% |
| person_profile | father | 1 | 0.11% |
| person_profile | previous_post | 1 | 0.11% |
| person_profile | destination | 1 | 0.11% |
| person_profile | flight_hours | 1 | 0.11% |
| person_profile | appointed_role | 1 | 0.11% |
| person_profile | resignation_date | 1 | 0.11% |
| person_profile | career_place | 1 | 0.11% |
| person_profile | posting | 1 | 0.11% |
| person_profile | statement | 1 | 0.11% |
| person_profile | career_end | 1 | 0.11% |
| person_profile | record_metadata | none |  |
| personnel_action | person | 5 | 100.00% |
| personnel_action | action | 5 | 100.00% |
| personnel_action | position | 4 | 80.00% |
| personnel_action | rank | 3 | 60.00% |
| personnel_action | date | 1 | 20.00% |
| personnel_action | signed_by | 1 | 20.00% |
| personnel_action | reason | 1 | 20.00% |
| personnel_action | record_metadata | none |  |
| personnel_change | action | 4 | 80.00% |
| personnel_change | position | 3 | 60.00% |
| personnel_change | person | 3 | 60.00% |
| personnel_change | successor | 2 | 40.00% |
| personnel_change | organization | 2 | 40.00% |
| personnel_change | departed | 1 | 20.00% |
| personnel_change | time | 1 | 20.00% |
| personnel_change | date | 1 | 20.00% |
| personnel_change | agent | 1 | 20.00% |
| personnel_change | tenure | 1 | 20.00% |
| personnel_change | place | 1 | 20.00% |
| personnel_change | official | 1 | 20.00% |
| personnel_change | new_role | 1 | 20.00% |
| personnel_change | record_metadata | none |  |
| petition | author | 1 | 50.00% |
| petition | occupation | 1 | 50.00% |
| petition | time | 1 | 50.00% |
| petition | authors | 1 | 50.00% |
| petition | addressee | 1 | 50.00% |
| petition | request | 1 | 50.00% |
| petition | platform | 1 | 50.00% |
| petition | record_metadata | none |  |
| photo_credit | source | 1 | 100.00% |
| photo_credit | record_metadata | none |  |
| photo_post | city | 6 | 100.00% |
| photo_post | country | 6 | 100.00% |
| photo_post | caption | 6 | 100.00% |
| photo_post | author | 6 | 100.00% |
| photo_post | date | 6 | 100.00% |
| photo_post | time | 6 | 100.00% |
| photo_post | record_metadata | none |  |
| physiological_change | time | 5 | 100.00% |
| physiological_change | effect | 5 | 100.00% |
| physiological_change | record_metadata | none |  |
| pilot_project | organizer | 1 | 100.00% |
| pilot_project | name | 1 | 100.00% |
| pilot_project | duration | 1 | 100.00% |
| pilot_project | audience_threshold | 1 | 100.00% |
| pilot_project | goal | 1 | 100.00% |
| pilot_project | follow_up | 1 | 100.00% |
| pilot_project | record_metadata | none |  |
| pipeline_project | name | 1 | 100.00% |
| pipeline_project | section_length | 1 | 100.00% |
| pipeline_project | permit_timing | 1 | 100.00% |
| pipeline_project | commissioning | 1 | 100.00% |
| pipeline_project | record_metadata | none |  |
| planned_agreement | time | 1 | 100.00% |
| planned_agreement | subject | 1 | 100.00% |
| planned_agreement | record_metadata | none |  |
| player_profile | name | 6 | 100.00% |
| player_profile | team | 5 | 83.33% |
| player_profile | all_star_note | 5 | 83.33% |
| player_profile | position | 1 | 16.67% |
| player_profile | club | 1 | 16.67% |
| player_profile | age | 1 | 16.67% |
| player_profile | record_metadata | none |  |
| player_situation | player | 1 | 100.00% |
| player_situation | place | 1 | 100.00% |
| player_situation | record_metadata | none |  |
| player_stat_line | player | 2 | 100.00% |
| player_stat_line | games | 2 | 100.00% |
| player_stat_line | points | 1 | 50.00% |
| player_stat_line | goals_assists | 1 | 50.00% |
| player_stat_line | season | 1 | 50.00% |
| player_stat_line | assists | 1 | 50.00% |
| player_stat_line | record_metadata | none |  |
| policy_action | actor | 1 | 100.00% |
| policy_action | instrument | 1 | 100.00% |
| policy_action | time | 1 | 100.00% |
| policy_action | deadline | 1 | 100.00% |
| policy_action | cost_claim | 1 | 100.00% |
| policy_action | record_metadata | none |  |
| policy_announcement | start_date | 1 | 100.00% |
| policy_announcement | measure | 1 | 100.00% |
| policy_announcement | official | 1 | 100.00% |
| policy_announcement | record_metadata | none |  |
| policy_assessment | actor | 1 | 100.00% |
| policy_assessment | object | 1 | 100.00% |
| policy_assessment | assessment | 1 | 100.00% |
| policy_assessment | record_metadata | none |  |
| policy_commitment | actor | 1 | 100.00% |
| policy_commitment | measure | 1 | 100.00% |
| policy_commitment | budget_share | 1 | 100.00% |
| policy_commitment | equipment_share | 1 | 100.00% |
| policy_commitment | record_metadata | none |  |
| policy_decision | subject | 1 | 100.00% |
| policy_decision | status | 1 | 100.00% |
| policy_decision | date | 1 | 100.00% |
| policy_decision | body | 1 | 100.00% |
| policy_decision | record_metadata | none |  |
| policy_document | name | 1 | 100.00% |
| policy_document | place | 1 | 100.00% |
| policy_document | record_metadata | none |  |
| policy_limit | agent | 1 | 100.00% |
| policy_limit | limit | 1 | 100.00% |
| policy_limit | record_metadata | none |  |
| policy_measure | actor | 1 | 100.00% |
| policy_measure | proposal | 1 | 100.00% |
| policy_measure | aligns_with | 1 | 100.00% |
| policy_measure | deadline | 1 | 100.00% |
| policy_measure | record_metadata | none |  |
| policy_position | actor | 2 | 100.00% |
| policy_position | measure | 2 | 100.00% |
| policy_position | proposed_price | 2 | 100.00% |
| policy_position | stance | 1 | 50.00% |
| policy_position | current_price | 1 | 50.00% |
| policy_position | volume | 1 | 50.00% |
| policy_position | record_metadata | none |  |
| poll_report | sample_size | 2 | 100.00% |
| poll_report | organization | 1 | 50.00% |
| poll_report | date | 1 | 50.00% |
| poll_report | place | 1 | 50.00% |
| poll_report | locations | 1 | 50.00% |
| poll_report | publication_date | 1 | 50.00% |
| poll_report | fieldwork | 1 | 50.00% |
| poll_report | organizer | 1 | 50.00% |
| poll_report | partner | 1 | 50.00% |
| poll_report | age | 1 | 50.00% |
| poll_report | margin_of_error | 1 | 50.00% |
| poll_report | geography | 1 | 50.00% |
| poll_report | nato_support | 1 | 50.00% |
| poll_report | nato_oppose | 1 | 50.00% |
| poll_report | best_security_option_nato | 1 | 50.00% |
| poll_report | record_metadata | none |  |
| poll_result | person | 10 | 100.00% |
| poll_result | rating | 7 | 70.00% |
| poll_result | date | 3 | 30.00% |
| poll_result | source | 2 | 20.00% |
| poll_result | peak_rating | 1 | 10.00% |
| poll_result | low_rating | 1 | 10.00% |
| poll_result | average_rating | 1 | 10.00% |
| poll_result | record_metadata | none |  |
| pool_inventory | location | 1 | 100.00% |
| pool_inventory | count | 1 | 100.00% |
| pool_inventory | facility_type | 1 | 100.00% |
| pool_inventory | source | 1 | 100.00% |
| pool_inventory | record_metadata | none |  |
| population_figure | group | 2 | 100.00% |
| population_figure | count | 2 | 100.00% |
| population_figure | place | 2 | 100.00% |
| population_figure | record_metadata | none |  |
| population_stat | source | 1 | 100.00% |
| population_stat | time | 1 | 100.00% |
| population_stat | place | 1 | 100.00% |
| population_stat | count | 1 | 100.00% |
| population_stat | record_metadata | none |  |
| population_statistic | group | 1 | 100.00% |
| population_statistic | count | 1 | 100.00% |
| population_statistic | place | 1 | 100.00% |
| population_statistic | time | 1 | 100.00% |
| population_statistic | record_metadata | none |  |
| portal_profile | name | 2 | 100.00% |
| portal_profile | broadcast | 1 | 50.00% |
| portal_profile | registered_users | 1 | 50.00% |
| portal_profile | monthly_new_users | 1 | 50.00% |
| portal_profile | reference_period | 1 | 50.00% |
| portal_profile | services_available | 1 | 50.00% |
| portal_profile | record_metadata | none |  |
| poverty_count | period | 1 | 100.00% |
| poverty_count | count | 1 | 100.00% |
| poverty_count | source | 1 | 100.00% |
| poverty_count | record_metadata | none |  |
| power_station | site | 3 | 100.00% |
| power_station | capacity | 2 | 66.67% |
| power_station | operator | 1 | 33.33% |
| power_station | type | 1 | 33.33% |
| power_station | count | 1 | 33.33% |
| power_station | commissioning | 1 | 33.33% |
| power_station | relative_location | 1 | 33.33% |
| power_station | record_metadata | none |  |
| premiere_listing | work | 1 | 100.00% |
| premiere_listing | date | 1 | 100.00% |
| premiere_listing | record_metadata | none |  |
| price_assessment | commodity | 1 | 100.00% |
| price_assessment | price | 1 | 100.00% |
| price_assessment | unit | 1 | 100.00% |
| price_assessment | assessment | 1 | 100.00% |
| price_assessment | record_metadata | none |  |
| price_change | item | 9 | 100.00% |
| price_change | change | 8 | 88.89% |
| price_change | period | 2 | 22.22% |
| price_change | price | 1 | 11.11% |
| price_change | direction | 1 | 11.11% |
| price_change | place | 1 | 11.11% |
| price_change | cause | 1 | 11.11% |
| price_change | source | 1 | 11.11% |
| price_change | record_metadata | none |  |
| price_formula | authority | 1 | 100.00% |
| price_formula | benchmark | 1 | 100.00% |
| price_formula | threshold | 1 | 100.00% |
| price_formula | border | 1 | 100.00% |
| price_formula | entry_tariff | 1 | 100.00% |
| price_formula | fx | 1 | 100.00% |
| price_formula | record_metadata | none |  |
| price_obstacle | factor | 1 | 100.00% |
| price_obstacle | cause | 1 | 100.00% |
| price_obstacle | record_metadata | none |  |
| price_quote | product | 5 | 100.00% |
| price_quote | price | 5 | 100.00% |
| price_quote | place | 1 | 20.00% |
| price_quote | time | 1 | 20.00% |
| price_quote | record_metadata | none |  |
| prior_case | year | 1 | 100.00% |
| prior_case | defendant | 1 | 100.00% |
| prior_case | charge | 1 | 100.00% |
| prior_case | outcome | 1 | 100.00% |
| prior_case | reason | 1 | 100.00% |
| prior_case | record_metadata | none |  |
| prior_decision | issuer | 1 | 100.00% |
| prior_decision | time | 1 | 100.00% |
| prior_decision | instrument | 1 | 100.00% |
| prior_decision | company | 1 | 100.00% |
| prior_decision | record_metadata | none |  |
| prior_feature | person | 2 | 100.00% |
| prior_feature | publication | 2 | 100.00% |
| prior_feature | time | 2 | 100.00% |
| prior_feature | record_metadata | none |  |
| prior_installment | description | 1 | 100.00% |
| prior_installment | release | 1 | 100.00% |
| prior_installment | box_office | 1 | 100.00% |
| prior_installment | record_metadata | none |  |
| prior_poverty_count | period | 1 | 100.00% |
| prior_poverty_count | place | 1 | 100.00% |
| prior_poverty_count | count | 1 | 100.00% |
| prior_poverty_count | group | 1 | 100.00% |
| prior_poverty_count | record_metadata | none |  |
| prior_recovery | year | 1 | 100.00% |
| prior_recovery | place | 1 | 100.00% |
| prior_recovery | waterbody | 1 | 100.00% |
| prior_recovery | object | 1 | 100.00% |
| prior_recovery | nickname | 1 | 100.00% |
| prior_recovery | operation | 1 | 100.00% |
| prior_recovery | operation_time | 1 | 100.00% |
| prior_recovery | record_metadata | none |  |
| privatization_plan | company | 3 | 75.00% |
| privatization_plan | target_stake | 3 | 75.00% |
| privatization_plan | current_stake | 1 | 25.00% |
| privatization_plan | asset | 1 | 25.00% |
| privatization_plan | stake | 1 | 25.00% |
| privatization_plan | expected_proceeds | 1 | 25.00% |
| privatization_plan | venue | 1 | 25.00% |
| privatization_plan | organizer | 1 | 25.00% |
| privatization_plan | assistant | 1 | 25.00% |
| privatization_plan | record_metadata | none |  |
| prize | items | 2 | 66.67% |
| prize | contest | 1 | 33.33% |
| prize | award | 1 | 33.33% |
| prize | amount | 1 | 33.33% |
| prize | provider | 1 | 33.33% |
| prize | record_metadata | none |  |
| procedure_statistic | count | 1 | 100.00% |
| procedure_statistic | frequency | 1 | 100.00% |
| procedure_statistic | place | 1 | 100.00% |
| procedure_statistic | instrument | 1 | 100.00% |
| procedure_statistic | record_metadata | none |  |
| product | name | 15 | 83.33% |
| product | size | 3 | 16.67% |
| product | title | 2 | 11.11% |
| product | platform | 2 | 11.11% |
| product | ingredient | 2 | 11.11% |
| product | also_contains | 2 | 11.11% |
| product | indication | 2 | 11.11% |
| product | publisher | 1 | 5.56% |
| product | year | 1 | 5.56% |
| product | cost | 1 | 5.56% |
| product | alias | 1 | 5.56% |
| product | output | 1 | 5.56% |
| product | time | 1 | 5.56% |
| product | temperature | 1 | 5.56% |
| product | developer | 1 | 5.56% |
| product | publisher_brand | 1 | 5.56% |
| product | age_rating | 1 | 5.56% |
| product | launch_date | 1 | 5.56% |
| product | launch_place | 1 | 5.56% |
| product | category | 1 | 5.56% |
| product | price | 1 | 5.56% |
| product | origin | 1 | 5.56% |
| product | emission_class | 1 | 5.56% |
| product | fuel_use | 1 | 5.56% |
| product | distance | 1 | 5.56% |
| product | producer | 1 | 5.56% |
| product | seller | 1 | 5.56% |
| product | sale_time | 1 | 5.56% |
| product | platforms | 1 | 5.56% |
| product | maker | 1 | 5.56% |
| product | message | 1 | 5.56% |
| product | feature | 1 | 5.56% |
| product | range | 1 | 5.56% |
| product | type | 1 | 5.56% |
| product | record_metadata | none |  |
| product_finding | company | 1 | 100.00% |
| product_finding | origin | 1 | 100.00% |
| product_finding | product | 1 | 100.00% |
| product_finding | destination | 1 | 100.00% |
| product_finding | record_metadata | none |  |
| product_profile | name | 1 | 100.00% |
| product_profile | purpose | 1 | 100.00% |
| product_profile | origin | 1 | 100.00% |
| product_profile | components | 1 | 100.00% |
| product_profile | record_metadata | none |  |
| product_release | company | 1 | 100.00% |
| product_release | product | 1 | 100.00% |
| product_release | date | 1 | 100.00% |
| product_release | honoree | 1 | 100.00% |
| product_release | record_metadata | none |  |
| product_seizure | product | 1 | 100.00% |
| product_seizure | manufacturer | 1 | 100.00% |
| product_seizure | place | 1 | 100.00% |
| product_seizure | packages | 1 | 100.00% |
| product_seizure | weight | 1 | 100.00% |
| product_seizure | fat_content | 1 | 100.00% |
| product_seizure | record_metadata | none |  |
| production | title | 1 | 100.00% |
| production | playwright | 1 | 100.00% |
| production | director | 1 | 100.00% |
| production | venue | 1 | 100.00% |
| production | artistic_director | 1 | 100.00% |
| production | record_metadata | none |  |
| production_credit | name | 2 | 100.00% |
| production_credit | role | 2 | 100.00% |
| production_credit | record_metadata | none |  |
| production_figure | place | 1 | 100.00% |
| production_figure | period | 1 | 100.00% |
| production_figure | volume | 1 | 100.00% |
| production_figure | record_metadata | none |  |
| production_project | place | 1 | 100.00% |
| production_project | product | 1 | 100.00% |
| production_project | volume | 1 | 100.00% |
| production_project | record_metadata | none |  |
| production_record | facility | 1 | 100.00% |
| production_record | abbreviation | 1 | 100.00% |
| production_record | product | 1 | 100.00% |
| production_record | period | 1 | 100.00% |
| production_record | quantity | 1 | 100.00% |
| production_record | status | 1 | 100.00% |
| production_record | record_metadata | none |  |
| production_report | location | 1 | 50.00% |
| production_report | start | 1 | 50.00% |
| production_report | stand_in | 1 | 50.00% |
| production_report | stands_for | 1 | 50.00% |
| production_report | plant | 1 | 50.00% |
| production_report | year | 1 | 50.00% |
| production_report | bitumen | 1 | 50.00% |
| production_report | gasoline | 1 | 50.00% |
| production_report | diesel | 1 | 50.00% |
| production_report | aromatics | 1 | 50.00% |
| production_report | feedstock | 1 | 50.00% |
| production_report | light_products_share | 1 | 50.00% |
| production_report | record_metadata | none |  |
| program_listing | name | 3 | 100.00% |
| program_listing | count | 2 | 66.67% |
| program_listing | guest | 1 | 33.33% |
| program_listing | topic | 1 | 33.33% |
| program_listing | duration | 1 | 33.33% |
| program_listing | origin | 1 | 33.33% |
| program_listing | record_metadata | none |  |
| program_profile | name | 1 | 100.00% |
| program_profile | agency | 1 | 100.00% |
| program_profile | record_metadata | none |  |
| program_results | region | 1 | 100.00% |
| program_results | leaders_trained | 1 | 100.00% |
| program_results | partner | 1 | 100.00% |
| program_results | record_metadata | none |  |
| project_listing | location | 2 | 100.00% |
| project_listing | region | 2 | 100.00% |
| project_listing | capacity | 2 | 100.00% |
| project_listing | cost | 2 | 100.00% |
| project_listing | completion | 1 | 50.00% |
| project_listing | operator | 1 | 50.00% |
| project_listing | record_metadata | none |  |
| project_profile | name | 6 | 100.00% |
| project_profile | annual_output | 2 | 33.33% |
| project_profile | site | 2 | 33.33% |
| project_profile | developer | 1 | 16.67% |
| project_profile | max_diameter | 1 | 16.67% |
| project_profile | test_sections | 1 | 16.67% |
| project_profile | cost | 1 | 16.67% |
| project_profile | duration | 1 | 16.67% |
| project_profile | investment_this_year | 1 | 16.67% |
| project_profile | jobs | 1 | 16.67% |
| project_profile | location | 1 | 16.67% |
| project_profile | capacity | 1 | 16.67% |
| project_profile | purpose | 1 | 16.67% |
| project_profile | implementers | 1 | 16.67% |
| project_profile | funder | 1 | 16.67% |
| project_profile | associated_person | 1 | 16.67% |
| project_profile | description | 1 | 16.67% |
| project_profile | website | 1 | 16.67% |
| project_profile | record_metadata | none |  |
| project_status | name | 2 | 66.67% |
| project_status | status | 2 | 66.67% |
| project_status | facility | 1 | 33.33% |
| project_status | planned_completion | 1 | 33.33% |
| project_status | completion_window | 1 | 33.33% |
| project_status | delay_from_complaints | 1 | 33.33% |
| project_status | delay_from_lawsuits | 1 | 33.33% |
| project_status | parties | 1 | 33.33% |
| project_status | site | 1 | 33.33% |
| project_status | region | 1 | 33.33% |
| project_status | partner | 1 | 33.33% |
| project_status | deadline | 1 | 33.33% |
| project_status | record_metadata | none |  |
| project_terms | area | 1 | 100.00% |
| project_terms | lease | 1 | 100.00% |
| project_terms | start | 1 | 100.00% |
| project_terms | submitted | 1 | 100.00% |
| project_terms | record_metadata | none |  |
| proposal_ranking | first | 1 | 100.00% |
| proposal_ranking | first_count | 1 | 100.00% |
| proposal_ranking | third | 1 | 100.00% |
| proposal_ranking | third_count | 1 | 100.00% |
| proposal_ranking | total | 1 | 100.00% |
| proposal_ranking | record_metadata | none |  |
| protest_report | place | 1 | 100.00% |
| protest_report | district | 1 | 100.00% |
| protest_report | region | 1 | 100.00% |
| protest_report | demand | 1 | 100.00% |
| protest_report | crowd_estimate_deputy | 1 | 100.00% |
| protest_report | crowd_estimate_police | 1 | 100.00% |
| protest_report | police_present | 1 | 100.00% |
| protest_report | record_metadata | none |  |
| provision_comparison | russia | 1 | 100.00% |
| provision_comparison | norway | 1 | 100.00% |
| provision_comparison | leader | 1 | 100.00% |
| provision_comparison | record_metadata | none |  |
| public_hearing | place | 1 | 100.00% |
| public_hearing | organizer | 1 | 100.00% |
| public_hearing | subject | 1 | 100.00% |
| public_hearing | votes_for | 1 | 100.00% |
| public_hearing | votes_against | 1 | 100.00% |
| public_hearing | abstained | 1 | 100.00% |
| public_hearing | record_metadata | none |  |
| publication | author | 6 | 85.71% |
| publication | outlet | 5 | 71.43% |
| publication | date | 3 | 42.86% |
| publication | place | 2 | 28.57% |
| publication | title | 1 | 14.29% |
| publication | publisher | 1 | 14.29% |
| publication | circulation | 1 | 14.29% |
| publication | url | 1 | 14.29% |
| publication | source | 1 | 14.29% |
| publication | location | 1 | 14.29% |
| publication | record_metadata | none |  |
| publication_credit | interviewer | 1 | 100.00% |
| publication_credit | editor | 1 | 100.00% |
| publication_credit | outlet | 1 | 100.00% |
| publication_credit | record_metadata | none |  |
| publication_plan | publisher | 1 | 100.00% |
| publication_plan | analog | 1 | 100.00% |
| publication_plan | timing | 1 | 100.00% |
| publication_plan | goal | 1 | 100.00% |
| publication_plan | outlet | 1 | 100.00% |
| publication_plan | record_metadata | none |  |
| qualification_update | count | 1 | 100.00% |
| qualification_update | group | 1 | 100.00% |
| qualification_update | record_metadata | none |  |
| qualifier | name | 1 | 100.00% |
| qualifier | time | 1 | 100.00% |
| qualifier | record_metadata | none |  |
| quarantine_report | date | 1 | 100.00% |
| quarantine_report | kindergartens | 1 | 100.00% |
| quarantine_report | schools | 1 | 100.00% |
| quarantine_report | region | 1 | 100.00% |
| quarantine_report | source | 1 | 100.00% |
| quarantine_report | fully_closed | 1 | 100.00% |
| quarantine_report | record_metadata | none |  |
| ranking_entry | rank | 20 | 100.00% |
| ranking_entry | player | 20 | 100.00% |
| ranking_entry | team | 20 | 100.00% |
| ranking_entry | league | 20 | 100.00% |
| ranking_entry | position | 20 | 100.00% |
| ranking_entry | record_metadata | none |  |
| ranking_result | leader | 1 | 33.33% |
| ranking_result | streak | 1 | 33.33% |
| ranking_result | followers | 1 | 33.33% |
| ranking_result | outsider | 1 | 33.33% |
| ranking_result | ranked_above_outsider | 1 | 33.33% |
| ranking_result | country | 1 | 33.33% |
| ranking_result | place | 1 | 33.33% |
| ranking_result | out_of | 1 | 33.33% |
| ranking_result | comparison_year | 1 | 33.33% |
| ranking_result | record_metadata | none |  |
| rate_change | agent | 1 | 100.00% |
| rate_change | product | 1 | 100.00% |
| rate_change | ready_housing_cut | 1 | 100.00% |
| rate_change | newbuild_cut | 1 | 100.00% |
| rate_change | base_rate | 1 | 100.00% |
| rate_change | discounted_rate | 1 | 100.00% |
| rate_change | record_metadata | none |  |
| rate_decision | actor | 1 | 100.00% |
| rate_decision | time | 1 | 100.00% |
| rate_decision | change | 1 | 100.00% |
| rate_decision | new_level | 1 | 100.00% |
| rate_decision | record_metadata | none |  |
| rate_forecast | subject | 1 | 100.00% |
| rate_forecast | place | 1 | 100.00% |
| rate_forecast | target | 1 | 100.00% |
| rate_forecast | time | 1 | 100.00% |
| rate_forecast | record_metadata | none |  |
| rating_entry | role | 6 | 100.00% |
| rating_entry | official | 5 | 83.33% |
| rating_entry | score | 5 | 83.33% |
| rating_entry | votes | 4 | 66.67% |
| rating_entry | place | 1 | 16.67% |
| rating_entry | record_metadata | none |  |
| rating_report | subject | 1 | 100.00% |
| rating_report | issuer | 1 | 100.00% |
| rating_report | period | 1 | 100.00% |
| rating_report | record_metadata | none |  |
| reader_inquiry | asker | 1 | 100.00% |
| reader_inquiry | outlet | 1 | 100.00% |
| reader_inquiry | amount | 1 | 100.00% |
| reader_inquiry | place | 1 | 100.00% |
| reader_inquiry | legal_reference | 1 | 100.00% |
| reader_inquiry | record_metadata | none |  |
| reconstruction_project | company | 1 | 100.00% |
| reconstruction_project | time | 1 | 100.00% |
| reconstruction_project | sites | 1 | 100.00% |
| reconstruction_project | record_metadata | none |  |
| record_event | date | 1 | 100.00% |
| record_event | place | 1 | 100.00% |
| record_event | length | 1 | 100.00% |
| record_event | cooks | 1 | 100.00% |
| record_event | duration | 1 | 100.00% |
| record_event | audience | 1 | 100.00% |
| record_event | brand | 1 | 100.00% |
| record_event | record_metadata | none |  |
| recovery_report | object | 1 | 100.00% |
| recovery_report | place | 1 | 100.00% |
| recovery_report | region | 1 | 100.00% |
| recovery_report | waterbody | 1 | 100.00% |
| recovery_report | depth | 1 | 100.00% |
| recovery_report | recovery_vehicle | 1 | 100.00% |
| recovery_report | built | 1 | 100.00% |
| recovery_report | manufacturer | 1 | 100.00% |
| recovery_report | destination | 1 | 100.00% |
| recovery_report | destination_place | 1 | 100.00% |
| recovery_report | record_metadata | none |  |
| reform_plan | actor | 1 | 100.00% |
| reform_plan | target | 1 | 100.00% |
| reform_plan | time | 1 | 100.00% |
| reform_plan | implementer | 1 | 100.00% |
| reform_plan | approver | 1 | 100.00% |
| reform_plan | record_metadata | none |  |
| regional_price | region | 6 | 100.00% |
| regional_price | item | 6 | 100.00% |
| regional_price | price | 6 | 100.00% |
| regional_price | time | 1 | 16.67% |
| regional_price | record_metadata | none |  |
| regulatory_change | effective_date | 2 | 66.67% |
| regulatory_change | jurisdiction | 2 | 66.67% |
| regulatory_change | effective_from | 1 | 33.33% |
| regulatory_change | legal_basis | 1 | 33.33% |
| regulatory_change | transferred_function | 1 | 33.33% |
| regulatory_change | recipient | 1 | 33.33% |
| regulatory_change | authority | 1 | 33.33% |
| regulatory_change | decision_date | 1 | 33.33% |
| regulatory_change | subject | 1 | 33.33% |
| regulatory_change | record_metadata | none |  |
| related_item | title | 1 | 100.00% |
| related_item | record_metadata | none |  |
| release_listing | work | 1 | 100.00% |
| release_listing | artist | 1 | 100.00% |
| release_listing | date | 1 | 100.00% |
| release_listing | record_metadata | none |  |
| renovation_plan | facility | 1 | 100.00% |
| renovation_plan | location | 1 | 100.00% |
| renovation_plan | deadline | 1 | 100.00% |
| renovation_plan | record_metadata | none |  |
| renovation_project | object | 1 | 50.00% |
| renovation_project | place | 1 | 50.00% |
| renovation_project | funding | 1 | 50.00% |
| renovation_project | occasion | 1 | 50.00% |
| renovation_project | site | 1 | 50.00% |
| renovation_project | duration | 1 | 50.00% |
| renovation_project | hvac_cost | 1 | 50.00% |
| renovation_project | carpet_cost | 1 | 50.00% |
| renovation_project | total_cost | 1 | 50.00% |
| renovation_project | completed | 1 | 50.00% |
| renovation_project | record_metadata | none |  |
| reporting_deadline | task | 1 | 100.00% |
| reporting_deadline | place | 1 | 100.00% |
| reporting_deadline | deadline | 1 | 100.00% |
| reporting_deadline | record_metadata | none |  |
| research_finding | researcher | 1 | 100.00% |
| research_finding | place | 1 | 100.00% |
| research_finding | period | 1 | 100.00% |
| research_finding | finding | 1 | 100.00% |
| research_finding | record_metadata | none |  |
| research_report | work | 1 | 100.00% |
| research_report | venue | 1 | 100.00% |
| research_report | mapped_sites | 1 | 100.00% |
| research_report | record_metadata | none |  |
| reserve_capacity | total | 1 | 100.00% |
| reserve_capacity | crimea | 1 | 100.00% |
| reserve_capacity | sevastopol | 1 | 100.00% |
| reserve_capacity | record_metadata | none |  |
| reserve_exam | date | 3 | 100.00% |
| reserve_exam | status | 3 | 100.00% |
| reserve_exam | subjects | 2 | 66.67% |
| reserve_exam | subject | 1 | 33.33% |
| reserve_exam | record_metadata | none |  |
| resignation | person | 1 | 100.00% |
| resignation | position | 1 | 100.00% |
| resignation | president | 1 | 100.00% |
| resignation | record_metadata | none |  |
| resignation_demand | demander | 1 | 100.00% |
| resignation_demand | target | 1 | 100.00% |
| resignation_demand | instrument | 1 | 100.00% |
| resignation_demand | deadline | 1 | 100.00% |
| resignation_demand | record_metadata | none |  |
| resignation_reasons | first | 1 | 100.00% |
| resignation_reasons | second | 1 | 100.00% |
| resignation_reasons | third | 1 | 100.00% |
| resignation_reasons | fourth | 1 | 100.00% |
| resignation_reasons | fifth | 1 | 100.00% |
| resignation_reasons | record_metadata | none |  |
| resort_listing | resort | 10 | 100.00% |
| resort_listing | region | 10 | 100.00% |
| resort_listing | record_metadata | none |  |
| resort_project | name | 1 | 50.00% |
| resort_project | place | 1 | 50.00% |
| resort_project | comparison | 1 | 50.00% |
| resort_project | facility | 1 | 50.00% |
| resort_project | base | 1 | 50.00% |
| resort_project | record_metadata | none |  |
| result_record | team | 2 | 100.00% |
| result_record | competition | 2 | 100.00% |
| result_record | time | 2 | 100.00% |
| result_record | result | 2 | 100.00% |
| result_record | record_metadata | none |  |
| retail_stock | place | 1 | 100.00% |
| retail_stock | time | 1 | 100.00% |
| retail_stock | area | 1 | 100.00% |
| retail_stock | midyear_area | 1 | 100.00% |
| retail_stock | record_metadata | none |  |
| retail_threshold | count | 1 | 100.00% |
| retail_threshold | floor_area | 1 | 100.00% |
| retail_threshold | record_metadata | none |  |
| road_closure | road | 2 | 50.00% |
| road_closure | until | 2 | 50.00% |
| road_closure | segment | 2 | 50.00% |
| road_closure | status | 2 | 50.00% |
| road_closure | place | 1 | 25.00% |
| road_closure | duration | 1 | 25.00% |
| road_closure | city | 1 | 25.00% |
| road_closure | work | 1 | 25.00% |
| road_closure | time | 1 | 25.00% |
| road_closure | record_metadata | none |  |
| road_project | route | 1 | 100.00% |
| road_project | length | 1 | 100.00% |
| road_project | surface | 1 | 100.00% |
| road_project | record_metadata | none |  |
| road_section | project | 1 | 100.00% |
| road_section | start | 1 | 100.00% |
| road_section | designer | 1 | 100.00% |
| road_section | chosen_route | 1 | 100.00% |
| road_section | record_metadata | none |  |
| roster_plan | team | 1 | 100.00% |
| roster_plan | period | 1 | 100.00% |
| roster_plan | target | 1 | 100.00% |
| roster_plan | time | 1 | 100.00% |
| roster_plan | record_metadata | none |  |
| route_listing | origin | 1 | 100.00% |
| route_listing | destination | 1 | 100.00% |
| route_listing | route | 1 | 100.00% |
| route_listing | record_metadata | none |  |
| route_schedule | destination | 3 | 100.00% |
| route_schedule | days | 3 | 100.00% |
| route_schedule | origin | 1 | 33.33% |
| route_schedule | operator | 1 | 33.33% |
| route_schedule | frequency | 1 | 33.33% |
| route_schedule | record_metadata | none |  |
| sales_report | period | 1 | 100.00% |
| sales_report | units | 1 | 100.00% |
| sales_report | revenue | 1 | 100.00% |
| sales_report | seven_month_area | 1 | 100.00% |
| sales_report | seven_month_revenue | 1 | 100.00% |
| sales_report | receipts | 1 | 100.00% |
| sales_report | record_metadata | none |  |
| sales_restriction | place | 1 | 100.00% |
| sales_restriction | period | 1 | 100.00% |
| sales_restriction | additional_period | 1 | 100.00% |
| sales_restriction | near | 1 | 100.00% |
| sales_restriction | issuer | 1 | 100.00% |
| sales_restriction | covers | 1 | 100.00% |
| sales_restriction | also_covers | 1 | 100.00% |
| sales_restriction | purpose | 1 | 100.00% |
| sales_restriction | record_metadata | none |  |
| sanction | subject | 4 | 100.00% |
| sanction | amount | 4 | 100.00% |
| sanction | violation | 4 | 100.00% |
| sanction | record_metadata | none |  |
| schedule | start | 1 | 100.00% |
| schedule | end | 1 | 100.00% |
| schedule | purpose | 1 | 100.00% |
| schedule | record_metadata | none |  |
| school_project | name | 1 | 100.00% |
| school_project | location | 1 | 100.00% |
| school_project | record_metadata | none |  |
| school_ranking | place | 3 | 100.00% |
| school_ranking | school | 3 | 100.00% |
| school_ranking | location | 3 | 100.00% |
| school_ranking | record_metadata | none |  |
| scientific_finding | time | 1 | 100.00% |
| scientific_finding | duration | 1 | 100.00% |
| scientific_finding | place | 1 | 100.00% |
| scientific_finding | result | 1 | 100.00% |
| scientific_finding | species | 1 | 100.00% |
| scientific_finding | record_metadata | none |  |
| season_preparation | subject | 1 | 100.00% |
| season_preparation | region | 1 | 100.00% |
| season_preparation | season | 1 | 100.00% |
| season_preparation | record_metadata | none |  |
| season_stats | matches | 1 | 100.00% |
| season_stats | goals | 1 | 100.00% |
| season_stats | assists | 1 | 100.00% |
| season_stats | penalty_goals | 1 | 100.00% |
| season_stats | record_metadata | none |  |
| service_access | operator | 1 | 100.00% |
| service_access | portal | 1 | 100.00% |
| service_access | price | 1 | 100.00% |
| service_access | requirement | 1 | 100.00% |
| service_access | identity_system | 1 | 100.00% |
| service_access | record_metadata | none |  |
| service_disruption | city | 1 | 100.00% |
| service_disruption | place | 1 | 100.00% |
| service_disruption | period | 1 | 100.00% |
| service_disruption | work | 1 | 100.00% |
| service_disruption | source | 1 | 100.00% |
| service_disruption | record_metadata | none |  |
| service_listing | facility | 1 | 100.00% |
| service_listing | place | 1 | 100.00% |
| service_listing | start | 1 | 100.00% |
| service_listing | turnaround | 1 | 100.00% |
| service_listing | independent_price | 1 | 100.00% |
| service_listing | record_metadata | none |  |
| service_network | region | 1 | 100.00% |
| service_network | service_windows | 1 | 100.00% |
| service_network | offices | 1 | 100.00% |
| service_network | remote_units | 1 | 100.00% |
| service_network | population_coverage | 1 | 100.00% |
| service_network | services_range | 1 | 100.00% |
| service_network | daily_visitors | 1 | 100.00% |
| service_network | satisfaction | 1 | 100.00% |
| service_network | record_metadata | none |  |
| service_statistic | year | 2 | 100.00% |
| service_statistic | provider | 2 | 100.00% |
| service_statistic | channel | 2 | 100.00% |
| service_statistic | recipients | 2 | 100.00% |
| service_statistic | place | 1 | 50.00% |
| service_statistic | most_demanded | 1 | 50.00% |
| service_statistic | record_metadata | none |  |
| session | ordinal | 1 | 100.00% |
| session | body | 1 | 100.00% |
| session | record_metadata | none |  |
| settlement_list | primary | 1 | 100.00% |
| settlement_list | additional | 1 | 100.00% |
| settlement_list | record_metadata | none |  |
| shelling_report | date | 1 | 100.00% |
| shelling_report | attacker | 1 | 100.00% |
| shelling_report | target | 1 | 100.00% |
| shelling_report | count | 1 | 100.00% |
| shelling_report | wounded | 1 | 100.00% |
| shelling_report | killed | 1 | 100.00% |
| shelling_report | place | 1 | 100.00% |
| shelling_report | record_metadata | none |  |
| shelter_report | place | 1 | 100.00% |
| shelter_report | people | 1 | 100.00% |
| shelter_report | children | 1 | 100.00% |
| shelter_report | record_metadata | none |  |
| signing | player | 1 | 100.00% |
| signing | club | 1 | 100.00% |
| signing | previous_club | 1 | 100.00% |
| signing | previous_goals | 1 | 100.00% |
| signing | goals_for_new_club | 1 | 100.00% |
| signing | record_metadata | none |  |
| social_post | handle | 4 | 100.00% |
| social_post | date | 4 | 100.00% |
| social_post | time | 4 | 100.00% |
| social_post | author | 3 | 75.00% |
| social_post | publisher | 1 | 25.00% |
| social_post | record_metadata | none |  |
| source | outlet | 1 | 100.00% |
| source | record_metadata | none |  |
| source_attribution | source | 3 | 50.00% |
| source_attribution | outlet | 2 | 33.33% |
| source_attribution | office | 1 | 16.67% |
| source_attribution | organization | 1 | 16.67% |
| source_attribution | agency | 1 | 16.67% |
| source_attribution | record_metadata | none |  |
| speed_record | vehicle | 1 | 100.00% |
| speed_record | speed | 1 | 100.00% |
| speed_record | time | 1 | 100.00% |
| speed_record | record_metadata | none |  |
| stadium_profile | name | 1 | 100.00% |
| stadium_profile | location | 1 | 100.00% |
| stadium_profile | area | 1 | 100.00% |
| stadium_profile | capacity | 1 | 100.00% |
| stadium_profile | concert_capacity | 1 | 100.00% |
| stadium_profile | construction_since | 1 | 100.00% |
| stadium_profile | initial_cost | 1 | 100.00% |
| stadium_profile | later_cost | 1 | 100.00% |
| stadium_profile | commissioned | 1 | 100.00% |
| stadium_profile | record_metadata | none |  |
| stage_result | stage | 1 | 100.00% |
| stage_result | location | 1 | 100.00% |
| stage_result | athlete | 1 | 100.00% |
| stage_result | result | 1 | 100.00% |
| stage_result | winner | 1 | 100.00% |
| stage_result | second | 1 | 100.00% |
| stage_result | third | 1 | 100.00% |
| stage_result | record_metadata | none |  |
| standings_entry | team | 8 | 100.00% |
| standings_entry | points | 8 | 100.00% |
| standings_entry | position | 6 | 75.00% |
| standings_entry | place | 2 | 25.00% |
| standings_entry | after | 1 | 12.50% |
| standings_entry | record_metadata | none |  |
| standings_update | team | 2 | 100.00% |
| standings_update | place | 2 | 100.00% |
| standings_update | points | 1 | 50.00% |
| standings_update | matches | 1 | 50.00% |
| standings_update | record_metadata | none |  |
| statement | speaker | 9 | 90.00% |
| statement | source | 3 | 30.00% |
| statement | text | 2 | 20.00% |
| statement | claim | 2 | 20.00% |
| statement | outlet | 2 | 20.00% |
| statement | subject | 1 | 10.00% |
| statement | time | 1 | 10.00% |
| statement | pledge | 1 | 10.00% |
| statement | platform | 1 | 10.00% |
| statement | content | 1 | 10.00% |
| statement | date | 1 | 10.00% |
| statement | issuer | 1 | 10.00% |
| statement | title | 1 | 10.00% |
| statement | record_metadata | none |  |
| statement_record | speaker | 1 | 100.00% |
| statement_record | venue | 1 | 100.00% |
| statement_record | source | 1 | 100.00% |
| statement_record | record_metadata | none |  |
| statistic | subject | 1 | 100.00% |
| statistic | count | 1 | 100.00% |
| statistic | period | 1 | 100.00% |
| statistic | comparison | 1 | 100.00% |
| statistic | baseline | 1 | 100.00% |
| statistic | record_metadata | none |  |
| street_naming | city | 1 | 100.00% |
| street_naming | street_count | 1 | 100.00% |
| street_naming | lane_count | 1 | 100.00% |
| street_naming | timeframe | 1 | 100.00% |
| street_naming | streets | 1 | 100.00% |
| street_naming | lanes | 1 | 100.00% |
| street_naming | decision_body | 1 | 100.00% |
| street_naming | record_metadata | none |  |
| student_attestation | beneficiaries | 1 | 100.00% |
| student_attestation | place | 1 | 100.00% |
| student_attestation | cutoff_date | 1 | 100.00% |
| student_attestation | recognizing_place | 1 | 100.00% |
| student_attestation | record_metadata | none |  |
| study_finding | agency | 1 | 100.00% |
| study_finding | place | 1 | 100.00% |
| study_finding | result | 1 | 100.00% |
| study_finding | record_metadata | none |  |
| study_report | researchers | 1 | 100.00% |
| study_report | organization | 1 | 100.00% |
| study_report | method | 1 | 100.00% |
| study_report | outlet | 1 | 100.00% |
| study_report | record_metadata | none |  |
| submission_instructions | email | 1 | 100.00% |
| submission_instructions | platform | 1 | 100.00% |
| submission_instructions | mark | 1 | 100.00% |
| submission_instructions | record_metadata | none |  |
| subsistence_minimum_change | change | 1 | 100.00% |
| subsistence_minimum_change | period | 1 | 100.00% |
| subsistence_minimum_change | source | 1 | 100.00% |
| subsistence_minimum_change | record_metadata | none |  |
| support_program | region | 1 | 100.00% |
| support_program | instrument | 1 | 100.00% |
| support_program | funding | 1 | 100.00% |
| support_program | oversight | 1 | 100.00% |
| support_program | record_metadata | none |  |
| survey | organizer | 1 | 100.00% |
| survey | dates | 1 | 100.00% |
| survey | method | 1 | 100.00% |
| survey | respondents | 1 | 100.00% |
| survey | source | 1 | 100.00% |
| survey | record_metadata | none |  |
| survey_finding | population | 1 | 100.00% |
| survey_finding | share | 1 | 100.00% |
| survey_finding | stated_action | 1 | 100.00% |
| survey_finding | record_metadata | none |  |
| survey_profile | conductor | 1 | 100.00% |
| survey_profile | scope | 1 | 100.00% |
| survey_profile | sample_size | 1 | 100.00% |
| survey_profile | record_metadata | none |  |
| system_rollout | start | 1 | 100.00% |
| system_rollout | system | 1 | 100.00% |
| system_rollout | record_metadata | none |  |
| tariff_band | consumption | 3 | 100.00% |
| tariff_band | rate | 3 | 100.00% |
| tariff_band | record_metadata | none |  |
| tariff_change | item | 1 | 100.00% |
| tariff_change | place | 1 | 100.00% |
| tariff_change | maximum_increase | 1 | 100.00% |
| tariff_change | effective_date | 1 | 100.00% |
| tariff_change | example_base | 1 | 100.00% |
| tariff_change | example_increase | 1 | 100.00% |
| tariff_change | record_metadata | none |  |
| tariff_example | species | 1 | 100.00% |
| tariff_example | within_quota | 1 | 100.00% |
| tariff_example | over_quota | 1 | 100.00% |
| tariff_example | record_metadata | none |  |
| tax_benefit | facility | 1 | 100.00% |
| tax_benefit | tax | 1 | 100.00% |
| tax_benefit | start_date | 1 | 100.00% |
| tax_benefit | end_condition | 1 | 100.00% |
| tax_benefit | legal_basis | 1 | 100.00% |
| tax_benefit | record_metadata | none |  |
| tax_policy | tax | 1 | 100.00% |
| tax_policy | introduced | 1 | 100.00% |
| tax_policy | place | 1 | 100.00% |
| tax_policy | record_metadata | none |  |
| tax_rule | tax | 1 | 100.00% |
| tax_rule | taxable_objects | 1 | 100.00% |
| tax_rule | residential_rate_cap | 1 | 100.00% |
| tax_rule | other_rate_cap | 1 | 100.00% |
| tax_rule | excluded_benefit | 1 | 100.00% |
| tax_rule | record_metadata | none |  |
| taxi_fleet_report | count | 1 | 100.00% |
| taxi_fleet_report | comparison | 1 | 100.00% |
| taxi_fleet_report | reference_year | 1 | 100.00% |
| taxi_fleet_report | idle_share | 1 | 100.00% |
| taxi_fleet_report | record_metadata | none |  |
| team_medal_tally | team | 4 | 100.00% |
| team_medal_tally | rank | 4 | 100.00% |
| team_medal_tally | medals | 3 | 75.00% |
| team_medal_tally | total | 1 | 25.00% |
| team_medal_tally | gold | 1 | 25.00% |
| team_medal_tally | silver | 1 | 25.00% |
| team_medal_tally | bronze | 1 | 25.00% |
| team_medal_tally | record_metadata | none |  |
| team_result | team | 4 | 100.00% |
| team_result | misses | 3 | 75.00% |
| team_result | gap | 2 | 50.00% |
| team_result | place | 2 | 50.00% |
| team_result | time | 1 | 25.00% |
| team_result | total | 1 | 25.00% |
| team_result | silver | 1 | 25.00% |
| team_result | bronze | 1 | 25.00% |
| team_result | event | 1 | 25.00% |
| team_result | record_metadata | none |  |
| team_roster | team | 1 | 100.00% |
| team_roster | competition | 1 | 100.00% |
| team_roster | men | 1 | 100.00% |
| team_roster | women | 1 | 100.00% |
| team_roster | pairs | 1 | 100.00% |
| team_roster | ice_dance | 1 | 100.00% |
| team_roster | record_metadata | none |  |
| territorial_control | authority | 1 | 100.00% |
| territorial_control | earlier_date | 1 | 100.00% |
| territorial_control | earlier_share | 1 | 100.00% |
| territorial_control | later_date | 1 | 100.00% |
| territorial_control | later_share | 1 | 100.00% |
| territorial_control | record_metadata | none |  |
| test_report | location | 1 | 100.00% |
| test_report | subject | 1 | 100.00% |
| test_report | outcome | 1 | 100.00% |
| test_report | record_metadata | none |  |
| threat_report | actor | 1 | 100.00% |
| threat_report | action | 1 | 100.00% |
| threat_report | target | 1 | 100.00% |
| threat_report | location | 1 | 100.00% |
| threat_report | distance | 1 | 100.00% |
| threat_report | decision_maker | 1 | 100.00% |
| threat_report | source | 1 | 100.00% |
| threat_report | record_metadata | none |  |
| tourism_record | place | 1 | 100.00% |
| tourism_record | year | 1 | 100.00% |
| tourism_record | period | 1 | 100.00% |
| tourism_record | visitors | 1 | 100.00% |
| tourism_record | change | 1 | 100.00% |
| tourism_record | comparison_year | 1 | 100.00% |
| tourism_record | source | 1 | 100.00% |
| tourism_record | leaders | 1 | 100.00% |
| tourism_record | record_metadata | none |  |
| tourism_statistic | country | 4 | 100.00% |
| tourism_statistic | arrivals | 3 | 75.00% |
| tourism_statistic | growth | 3 | 75.00% |
| tourism_statistic | period | 2 | 50.00% |
| tourism_statistic | source | 1 | 25.00% |
| tourism_statistic | year | 1 | 25.00% |
| tourism_statistic | rank | 1 | 25.00% |
| tourism_statistic | record_metadata | none |  |
| tournament_profile | name | 2 | 100.00% |
| tournament_profile | place | 2 | 100.00% |
| tournament_profile | zone | 1 | 50.00% |
| tournament_profile | cohort | 1 | 50.00% |
| tournament_profile | participants | 1 | 50.00% |
| tournament_profile | groups | 1 | 50.00% |
| tournament_profile | end_date | 1 | 50.00% |
| tournament_profile | record_metadata | none |  |
| tournament_result | place | 3 | 75.00% |
| tournament_result | team | 3 | 75.00% |
| tournament_result | record | 3 | 75.00% |
| tournament_result | points | 2 | 50.00% |
| tournament_result | location | 1 | 25.00% |
| tournament_result | goals | 1 | 25.00% |
| tournament_result | sport | 1 | 25.00% |
| tournament_result | competition | 1 | 25.00% |
| tournament_result | stage | 1 | 25.00% |
| tournament_result | venue | 1 | 25.00% |
| tournament_result | division | 1 | 25.00% |
| tournament_result | winner | 1 | 25.00% |
| tournament_result | record_metadata | none |  |
| trade_figure | period | 2 | 100.00% |
| trade_figure | change | 2 | 100.00% |
| trade_figure | value | 2 | 100.00% |
| trade_figure | record_metadata | none |  |
| trade_target | parties | 1 | 100.00% |
| trade_target | from_amount | 1 | 100.00% |
| trade_target | to_amount | 1 | 100.00% |
| trade_target | record_metadata | none |  |
| traffic_closure | street | 3 | 100.00% |
| traffic_closure | city | 2 | 66.67% |
| traffic_closure | dates | 2 | 66.67% |
| traffic_closure | hours | 2 | 66.67% |
| traffic_closure | detour | 1 | 33.33% |
| traffic_closure | record_metadata | none |  |
| traffic_measurement | place | 1 | 100.00% |
| traffic_measurement | time | 1 | 100.00% |
| traffic_measurement | source | 1 | 100.00% |
| traffic_measurement | speed | 1 | 100.00% |
| traffic_measurement | segment | 1 | 100.00% |
| traffic_measurement | record_metadata | none |  |
| traffic_report | date | 1 | 100.00% |
| traffic_report | place | 1 | 100.00% |
| traffic_report | accidents | 1 | 100.00% |
| traffic_report | violations_found | 1 | 100.00% |
| traffic_report | serious_violations | 1 | 100.00% |
| traffic_report | drunk_driving_cases | 1 | 100.00% |
| traffic_report | system_recorded | 1 | 100.00% |
| traffic_report | red_light_violations | 1 | 100.00% |
| traffic_report | speeding_violations | 1 | 100.00% |
| traffic_report | source | 1 | 100.00% |
| traffic_report | record_metadata | none |  |
| traffic_restriction | street | 3 | 100.00% |
| traffic_restriction | restriction | 2 | 66.67% |
| traffic_restriction | sign | 2 | 66.67% |
| traffic_restriction | from | 1 | 33.33% |
| traffic_restriction | to | 1 | 33.33% |
| traffic_restriction | time_from | 1 | 33.33% |
| traffic_restriction | time_to | 1 | 33.33% |
| traffic_restriction | near | 1 | 33.33% |
| traffic_restriction | distance | 1 | 33.33% |
| traffic_restriction | place | 1 | 33.33% |
| traffic_restriction | start_date | 1 | 33.33% |
| traffic_restriction | end_date | 1 | 33.33% |
| traffic_restriction | measure | 1 | 33.33% |
| traffic_restriction | source | 1 | 33.33% |
| traffic_restriction | record_metadata | none |  |
| traffic_schedule_change | location | 1 | 100.00% |
| traffic_schedule_change | place_context | 1 | 100.00% |
| traffic_schedule_change | extension | 1 | 100.00% |
| traffic_schedule_change | effective_from | 1 | 100.00% |
| traffic_schedule_change | operator | 1 | 100.00% |
| traffic_schedule_change | schedule | 1 | 100.00% |
| traffic_schedule_change | direction_from | 1 | 100.00% |
| traffic_schedule_change | direction_to | 1 | 100.00% |
| traffic_schedule_change | record_metadata | none |  |
| train_service | train | 1 | 100.00% |
| train_service | route_from | 1 | 100.00% |
| train_service | route_to | 1 | 100.00% |
| train_service | stop | 1 | 100.00% |
| train_service | start_year | 1 | 100.00% |
| train_service | annual_operating_cost | 1 | 100.00% |
| train_service | current_travel_time | 1 | 100.00% |
| train_service | planned_travel_time | 1 | 100.00% |
| train_service | planned_count | 1 | 100.00% |
| train_service | record_metadata | none |  |
| train_trip | origin | 1 | 100.00% |
| train_trip | destination | 1 | 100.00% |
| train_trip | time | 1 | 100.00% |
| train_trip | service | 1 | 100.00% |
| train_trip | season | 1 | 100.00% |
| train_trip | groups | 1 | 100.00% |
| train_trip | record_metadata | none |  |
| training_camp | name | 1 | 50.00% |
| training_camp | organizer | 1 | 50.00% |
| training_camp | region | 1 | 50.00% |
| training_camp | location | 1 | 50.00% |
| training_camp | site | 1 | 50.00% |
| training_camp | water_body | 1 | 50.00% |
| training_camp | duration | 1 | 50.00% |
| training_camp | participants | 1 | 50.00% |
| training_camp | unit | 1 | 50.00% |
| training_camp | dives | 1 | 50.00% |
| training_camp | depth | 1 | 50.00% |
| training_camp | underwater_time | 1 | 50.00% |
| training_camp | frequency | 1 | 50.00% |
| training_camp | start_date | 1 | 50.00% |
| training_camp | team | 1 | 50.00% |
| training_camp | place | 1 | 50.00% |
| training_camp | record_metadata | none |  |
| training_course | participants | 1 | 100.00% |
| training_course | period | 1 | 100.00% |
| training_course | location | 1 | 100.00% |
| training_course | subject | 1 | 100.00% |
| training_course | unit | 1 | 100.00% |
| training_course | district | 1 | 100.00% |
| training_course | record_metadata | none |  |
| training_plan | agent | 1 | 100.00% |
| training_plan | time | 1 | 100.00% |
| training_plan | business_nominees | 1 | 100.00% |
| training_plan | social_sphere_trainees | 1 | 100.00% |
| training_plan | record_metadata | none |  |
| training_sortie | unit | 1 | 100.00% |
| training_sortie | aircraft | 1 | 100.00% |
| training_sortie | activity | 1 | 100.00% |
| training_sortie | place | 1 | 100.00% |
| training_sortie | record_metadata | none |  |
| transaction | amount | 13 | 59.09% |
| transaction | time | 5 | 22.73% |
| transaction | buyer | 4 | 18.18% |
| transaction | stake | 3 | 13.64% |
| transaction | payer | 3 | 13.64% |
| transaction | purpose | 3 | 13.64% |
| transaction | item | 2 | 9.09% |
| transaction | object | 2 | 9.09% |
| transaction | asset | 2 | 9.09% |
| transaction | beneficiary | 2 | 9.09% |
| transaction | payee | 2 | 9.09% |
| transaction | year | 2 | 9.09% |
| transaction | donor | 2 | 9.09% |
| transaction | period | 2 | 9.09% |
| transaction | player | 2 | 9.09% |
| transaction | origin | 2 | 9.09% |
| transaction | destination | 2 | 9.09% |
| transaction | sold | 1 | 4.55% |
| transaction | total | 1 | 4.55% |
| transaction | share | 1 | 4.55% |
| transaction | price | 1 | 4.55% |
| transaction | provider | 1 | 4.55% |
| transaction | source | 1 | 4.55% |
| transaction | recipients | 1 | 4.55% |
| transaction | agent | 1 | 4.55% |
| transaction | company | 1 | 4.55% |
| transaction | intermediary | 1 | 4.55% |
| transaction | date | 1 | 4.55% |
| transaction | description | 1 | 4.55% |
| transaction | recipient | 1 | 4.55% |
| transaction | amount_claimed | 1 | 4.55% |
| transaction | amount_paid | 1 | 4.55% |
| transaction | reason | 1 | 4.55% |
| transaction | beneficiary_company | 1 | 4.55% |
| transaction | initial_amount | 1 | 4.55% |
| transaction | revised_amount | 1 | 4.55% |
| transaction | target | 1 | 4.55% |
| transaction | related_person | 1 | 4.55% |
| transaction | amount_alt | 1 | 4.55% |
| transaction | subject | 1 | 4.55% |
| transaction | beneficiary_project | 1 | 4.55% |
| transaction | sellers | 1 | 4.55% |
| transaction | result | 1 | 4.55% |
| transaction | role | 1 | 4.55% |
| transaction | lender | 1 | 4.55% |
| transaction | borrower | 1 | 4.55% |
| transaction | type | 1 | 4.55% |
| transaction | buyout | 1 | 4.55% |
| transaction | record_metadata | none |  |
| transfer_listing | seller | 1 | 100.00% |
| transfer_listing | player | 1 | 100.00% |
| transfer_listing | buyer | 1 | 100.00% |
| transfer_listing | fee | 1 | 100.00% |
| transfer_listing | time | 1 | 100.00% |
| transfer_listing | record_metadata | none |  |
| transfer_offer | player | 1 | 100.00% |
| transfer_offer | selling_club | 1 | 100.00% |
| transfer_offer | bidding_clubs | 1 | 100.00% |
| transfer_offer | fee | 1 | 100.00% |
| transfer_offer | preferred_destination | 1 | 100.00% |
| transfer_offer | record_metadata | none |  |
| transfer_report | player | 2 | 100.00% |
| transfer_report | club | 1 | 50.00% |
| transfer_report | fee | 1 | 50.00% |
| transfer_report | position | 1 | 50.00% |
| transfer_report | current_club | 1 | 50.00% |
| transfer_report | age | 1 | 50.00% |
| transfer_report | nationality | 1 | 50.00% |
| transfer_report | interested_club | 1 | 50.00% |
| transfer_report | interested_club_location | 1 | 50.00% |
| transfer_report | offered_salary | 1 | 50.00% |
| transfer_report | record_metadata | none |  |
| treatment_report | surgery_place | 1 | 100.00% |
| treatment_report | surgery_cost | 1 | 100.00% |
| treatment_report | rehabilitation_cost | 1 | 100.00% |
| treatment_report | return_time | 1 | 100.00% |
| treatment_report | record_metadata | none |  |
| turkey_visit | date | 1 | 100.00% |
| turkey_visit | place | 1 | 100.00% |
| turkey_visit | counterpart | 1 | 100.00% |
| turkey_visit | agreements | 1 | 100.00% |
| turkey_visit | protocol | 1 | 100.00% |
| turkey_visit | meetings | 1 | 100.00% |
| turkey_visit | record_metadata | none |  |
| upcoming_match | team | 3 | 75.00% |
| upcoming_match | opponent | 3 | 75.00% |
| upcoming_match | date | 3 | 75.00% |
| upcoming_match | time | 1 | 25.00% |
| upcoming_match | participants | 1 | 25.00% |
| upcoming_match | stage | 1 | 25.00% |
| upcoming_match | record_metadata | none |  |
| vacancy_report | city | 1 | 100.00% |
| vacancy_report | source | 1 | 100.00% |
| vacancy_report | vacancy_count | 1 | 100.00% |
| vacancy_report | worker_share | 1 | 100.00% |
| vacancy_report | outlet | 1 | 100.00% |
| vacancy_report | record_metadata | none |  |
| vacancy_summary | employers | 1 | 100.00% |
| vacancy_summary | vacancies | 1 | 100.00% |
| vacancy_summary | enterprises | 1 | 100.00% |
| vacancy_summary | special_places | 1 | 100.00% |
| vacancy_summary | record_metadata | none |  |
| vehicle_profile | name | 1 | 100.00% |
| vehicle_profile | maker | 1 | 100.00% |
| vehicle_profile | max_speed | 1 | 100.00% |
| vehicle_profile | status | 1 | 100.00% |
| vehicle_profile | record_metadata | none |  |
| vehicle_recall | brand | 2 | 100.00% |
| vehicle_recall | location | 2 | 100.00% |
| vehicle_recall | issue | 2 | 100.00% |
| vehicle_recall | quantity | 1 | 50.00% |
| vehicle_recall | cause | 1 | 50.00% |
| vehicle_recall | hazard | 1 | 50.00% |
| vehicle_recall | production_start | 1 | 50.00% |
| vehicle_recall | production_end | 1 | 50.00% |
| vehicle_recall | remedy | 1 | 50.00% |
| vehicle_recall | service_place | 1 | 50.00% |
| vehicle_recall | record_metadata | none |  |
| vessel_profile | name | 3 | 100.00% |
| vessel_profile | project | 3 | 100.00% |
| vessel_profile | fleet | 2 | 66.67% |
| vessel_profile | series_position | 2 | 66.67% |
| vessel_profile | builder | 2 | 66.67% |
| vessel_profile | record_metadata | none |  |
| video_release | product | 1 | 100.00% |
| video_release | producer | 1 | 100.00% |
| video_release | date | 1 | 100.00% |
| video_release | occasion | 1 | 100.00% |
| video_release | record_metadata | none |  |
| violation_report | reporter | 1 | 100.00% |
| violation_report | count | 1 | 100.00% |
| violation_report | aleppo | 1 | 100.00% |
| violation_report | damascus | 1 | 100.00% |
| violation_report | hama | 1 | 100.00% |
| violation_report | record_metadata | none |  |
| visit_report | visitors | 1 | 100.00% |
| visit_report | site | 1 | 100.00% |
| visit_report | record_metadata | none |  |
| vote_math | defectors_expected | 1 | 100.00% |
| vote_math | maximum_defectors | 1 | 100.00% |
| vote_math | record_metadata | none |  |
| vote_result | votes | 4 | 100.00% |
| vote_result | candidate | 3 | 75.00% |
| vote_result | proposer | 1 | 25.00% |
| vote_result | proposal | 1 | 25.00% |
| vote_result | record_metadata | none |  |
| wage_change | place | 1 | 100.00% |
| wage_change | time | 1 | 100.00% |
| wage_change | increase | 1 | 100.00% |
| wage_change | resulting_amount | 1 | 100.00% |
| wage_change | record_metadata | none |  |
| weather_forecast | wind | 11 | 68.75% |
| weather_forecast | conditions | 10 | 62.50% |
| weather_forecast | day | 8 | 50.00% |
| weather_forecast | night_temperature | 7 | 43.75% |
| weather_forecast | day_temperature | 7 | 43.75% |
| weather_forecast | location | 5 | 31.25% |
| weather_forecast | region | 5 | 31.25% |
| weather_forecast | night | 5 | 31.25% |
| weather_forecast | time | 4 | 25.00% |
| weather_forecast | region_temperature | 3 | 18.75% |
| weather_forecast | date | 3 | 18.75% |
| weather_forecast | place | 2 | 12.50% |
| weather_forecast | moscow_temperature | 2 | 12.50% |
| weather_forecast | precipitation | 2 | 12.50% |
| weather_forecast | period | 2 | 12.50% |
| weather_forecast | gusts | 1 | 6.25% |
| weather_forecast | temperature | 1 | 6.25% |
| weather_forecast | region_place | 1 | 6.25% |
| weather_forecast | outlook | 1 | 6.25% |
| weather_forecast | source | 1 | 6.25% |
| weather_forecast | record_metadata | none |  |
| weather_report | place | 1 | 100.00% |
| weather_report | time | 1 | 100.00% |
| weather_report | deviation | 1 | 100.00% |
| weather_report | record_metadata | none |  |
| weather_warning | date | 2 | 100.00% |
| weather_warning | issuer | 1 | 50.00% |
| weather_warning | agency | 1 | 50.00% |
| weather_warning | areas | 1 | 50.00% |
| weather_warning | hazard | 1 | 50.00% |
| weather_warning | location | 1 | 50.00% |
| weather_warning | wind_speed | 1 | 50.00% |
| weather_warning | visibility | 1 | 50.00% |
| weather_warning | start | 1 | 50.00% |
| weather_warning | end | 1 | 50.00% |
| weather_warning | temperature_drop | 1 | 50.00% |
| weather_warning | record_metadata | none |  |
| wildlife_incident | affected | 1 | 100.00% |
| wildlife_incident | cause | 1 | 100.00% |
| wildlife_incident | place | 1 | 100.00% |
| wildlife_incident | consequence | 1 | 100.00% |
| wildlife_incident | record_metadata | none |  |
| winner | name | 3 | 100.00% |
| winner | photo | 3 | 100.00% |
| winner | basis | 3 | 100.00% |
| winner | record_metadata | none |  |
| work_profile | title | 1 | 100.00% |
| work_profile | type | 1 | 100.00% |
| work_profile | creator | 1 | 100.00% |
| work_profile | format | 1 | 100.00% |
| work_profile | record_metadata | none |  |
| yield_record | early | 1 | 100.00% |
| yield_record | later | 1 | 100.00% |
| yield_record | year_2016 | 1 | 100.00% |
| yield_record | record_metadata | none |  |

**val.**

| record type | field | count | coverage of records |
| --- | --- | --- | --- |
| ad_profile | client | 1 | 100.00% |
| ad_profile | producer | 1 | 100.00% |
| ad_profile | lead_actress | 1 | 100.00% |
| ad_profile | director | 1 | 100.00% |
| ad_profile | supporting_actress | 1 | 100.00% |
| ad_profile | record_metadata | none |  |
| agreement | parties | 1 | 100.00% |
| agreement | counterparty | 1 | 100.00% |
| agreement | place | 1 | 100.00% |
| agreement | subject | 1 | 100.00% |
| agreement | start | 1 | 100.00% |
| agreement | horizon | 1 | 100.00% |
| agreement | record_metadata | none |  |
| appointment | date | 1 | 100.00% |
| appointment | place | 1 | 100.00% |
| appointment | record_metadata | none |  |
| award | place | 3 | 100.00% |
| award | prize | 3 | 100.00% |
| award | record_metadata | none |  |
| award_nomination | nominee | 2 | 100.00% |
| award_nomination | award | 2 | 100.00% |
| award_nomination | category | 2 | 100.00% |
| award_nomination | record_metadata | none |  |
| budget_proposal | subject | 1 | 100.00% |
| budget_proposal | magnitude | 1 | 100.00% |
| budget_proposal | record_metadata | none |  |
| casualty_report | killed | 3 | 100.00% |
| casualty_report | wounded | 3 | 100.00% |
| casualty_report | side | 2 | 66.67% |
| casualty_report | victims | 1 | 33.33% |
| casualty_report | record_metadata | none |  |
| casualty_summary | period | 1 | 100.00% |
| casualty_summary | location | 1 | 100.00% |
| casualty_summary | incidents | 1 | 100.00% |
| casualty_summary | injured | 1 | 100.00% |
| casualty_summary | minors | 1 | 100.00% |
| casualty_summary | record_metadata | none |  |
| cleanup_report | place | 1 | 100.00% |
| cleanup_report | region | 1 | 100.00% |
| cleanup_report | organizer | 1 | 100.00% |
| cleanup_report | local_place | 1 | 100.00% |
| cleanup_report | length_cleared | 1 | 100.00% |
| cleanup_report | river | 1 | 100.00% |
| cleanup_report | record_metadata | none |  |
| clinical_finding | patient | 1 | 100.00% |
| clinical_finding | condition | 1 | 100.00% |
| clinical_finding | earliest_return | 1 | 100.00% |
| clinical_finding | record_metadata | none |  |
| club_coefficient | club | 4 | 100.00% |
| club_coefficient | country_code | 4 | 100.00% |
| club_coefficient | coefficient | 4 | 100.00% |
| club_coefficient | record_metadata | none |  |
| club_result | club | 1 | 100.00% |
| club_result | competition | 1 | 100.00% |
| club_result | place | 1 | 100.00% |
| club_result | record_metadata | none |  |
| comment_item | time | 5 | 100.00% |
| comment_item | author | 5 | 100.00% |
| comment_item | headline | 3 | 60.00% |
| comment_item | speaker | 2 | 40.00% |
| comment_item | quote | 2 | 40.00% |
| comment_item | players | 1 | 20.00% |
| comment_item | record_metadata | none |  |
| company_profile | name | 1 | 100.00% |
| company_profile | product | 1 | 100.00% |
| company_profile | customer | 1 | 100.00% |
| company_profile | record_metadata | none |  |
| competition_result | event | 1 | 100.00% |
| competition_result | place | 1 | 100.00% |
| competition_result | prize_fund | 1 | 100.00% |
| competition_result | winner | 1 | 100.00% |
| competition_result | winner_place | 1 | 100.00% |
| competition_result | record_metadata | none |  |
| consular_expansion | country | 1 | 100.00% |
| consular_expansion | cities | 1 | 100.00% |
| consular_expansion | record_metadata | none |  |
| contact | phone | 3 | 100.00% |
| contact | name | 2 | 66.67% |
| contact | agency | 1 | 33.33% |
| contact | channel | 1 | 33.33% |
| contact | record_metadata | none |  |
| contest_summary | participants | 1 | 100.00% |
| contest_summary | coverage | 1 | 100.00% |
| contest_summary | organizer | 1 | 100.00% |
| contest_summary | record_metadata | none |  |
| contract | party | 1 | 100.00% |
| contract | counterparty | 1 | 100.00% |
| contract | date | 1 | 100.00% |
| contract | amount | 1 | 100.00% |
| contract | object | 1 | 100.00% |
| contract | record_metadata | none |  |
| cost_estimate | source | 1 | 100.00% |
| cost_estimate | amount | 1 | 100.00% |
| cost_estimate | affected | 1 | 100.00% |
| cost_estimate | record_metadata | none |  |
| crop_results | wheat_and_barley | 1 | 100.00% |
| crop_results | rice | 1 | 100.00% |
| crop_results | corn | 1 | 100.00% |
| crop_results | record_metadata | none |  |
| diplomatic_change | organization | 1 | 100.00% |
| diplomatic_change | location | 1 | 100.00% |
| diplomatic_change | new_status | 1 | 100.00% |
| diplomatic_change | record_metadata | none |  |
| draw_listing | competition | 1 | 100.00% |
| draw_listing | place | 1 | 100.00% |
| draw_listing | date | 1 | 100.00% |
| draw_listing | known_participants | 1 | 100.00% |
| draw_listing | total_participants | 1 | 100.00% |
| draw_listing | record_metadata | none |  |
| economic_report | region | 1 | 100.00% |
| economic_report | period | 1 | 100.00% |
| economic_report | speaker | 1 | 100.00% |
| economic_report | record_metadata | none |  |
| equipment_loss | artillery | 1 | 100.00% |
| equipment_loss | tanks | 1 | 100.00% |
| equipment_loss | bmp | 1 | 100.00% |
| equipment_loss | vehicles | 1 | 100.00% |
| equipment_loss | record_metadata | none |  |
| european_qualification | club | 6 | 100.00% |
| european_qualification | competition | 6 | 100.00% |
| european_qualification | path | 3 | 50.00% |
| european_qualification | place | 1 | 16.67% |
| european_qualification | record_metadata | none |  |
| evaluation_criteria | indicator | 6 | 100.00% |
| evaluation_criteria | record_metadata | none |  |
| event_listing | name | 11 | 64.71% |
| event_listing | date | 7 | 41.18% |
| event_listing | place | 6 | 35.29% |
| event_listing | time | 4 | 23.53% |
| event_listing | opponent | 3 | 17.65% |
| event_listing | venue | 3 | 17.65% |
| event_listing | city | 2 | 11.76% |
| event_listing | participant | 2 | 11.76% |
| event_listing | visitor | 1 | 5.88% |
| event_listing | host | 1 | 5.88% |
| event_listing | destination | 1 | 5.88% |
| event_listing | original_time | 1 | 5.88% |
| event_listing | new_time | 1 | 5.88% |
| event_listing | reason | 1 | 5.88% |
| event_listing | status | 1 | 5.88% |
| event_listing | actor | 1 | 5.88% |
| event_listing | document | 1 | 5.88% |
| event_listing | start_date | 1 | 5.88% |
| event_listing | end_date | 1 | 5.88% |
| event_listing | edition | 1 | 5.88% |
| event_listing | speaker | 1 | 5.88% |
| event_listing | event | 1 | 5.88% |
| event_listing | team | 1 | 5.88% |
| event_listing | status_time | 1 | 5.88% |
| event_listing | end | 1 | 5.88% |
| event_listing | competition | 1 | 5.88% |
| event_listing | location | 1 | 5.88% |
| event_listing | address | 1 | 5.88% |
| event_listing | start_time | 1 | 5.88% |
| event_listing | end_time | 1 | 5.88% |
| event_listing | phone | 1 | 5.88% |
| event_listing | item | 1 | 5.88% |
| event_listing | exhibition | 1 | 5.88% |
| event_listing | concert | 1 | 5.88% |
| event_listing | contest | 1 | 5.88% |
| event_listing | border | 1 | 5.88% |
| event_listing | program | 1 | 5.88% |
| event_listing | adult_score | 1 | 5.88% |
| event_listing | children_score | 1 | 5.88% |
| event_listing | teams | 1 | 5.88% |
| event_listing | record_metadata | none |  |
| exercise | name | 1 | 100.00% |
| exercise | dates | 1 | 100.00% |
| exercise | place | 1 | 100.00% |
| exercise | personnel | 1 | 100.00% |
| exercise | equipment | 1 | 100.00% |
| exercise | belarus_contingent | 1 | 100.00% |
| exercise | record_metadata | none |  |
| experiment_record | reactor | 2 | 100.00% |
| experiment_record | duration | 2 | 100.00% |
| experiment_record | organization | 2 | 100.00% |
| experiment_record | mode | 1 | 50.00% |
| experiment_record | time | 1 | 50.00% |
| experiment_record | record_metadata | none |  |
| export_report | volume | 1 | 100.00% |
| export_report | destinations | 1 | 100.00% |
| export_report | time | 1 | 100.00% |
| export_report | record_metadata | none |  |
| flight | aircraft_name | 1 | 100.00% |
| flight | aircraft_type | 1 | 100.00% |
| flight | airline | 1 | 100.00% |
| flight | origin | 1 | 100.00% |
| flight | arrival_place | 1 | 100.00% |
| flight | time | 1 | 100.00% |
| flight | record_metadata | none |  |
| force_assessment | location | 1 | 100.00% |
| force_assessment | total | 1 | 100.00% |
| force_assessment | mercenaries | 1 | 100.00% |
| force_assessment | local_separatists | 1 | 100.00% |
| force_assessment | regular_troops | 1 | 100.00% |
| force_assessment | record_metadata | none |  |
| funding_project | donor | 1 | 100.00% |
| funding_project | recipient | 1 | 100.00% |
| funding_project | amount | 1 | 100.00% |
| funding_project | name | 1 | 100.00% |
| funding_project | implementer | 1 | 100.00% |
| funding_project | duration | 1 | 100.00% |
| funding_project | record_metadata | none |  |
| fundraising_appeal | amount | 1 | 100.00% |
| fundraising_appeal | beneficiary | 1 | 100.00% |
| fundraising_appeal | destination | 1 | 100.00% |
| fundraising_appeal | record_metadata | none |  |
| harvest_forecast | year | 1 | 100.00% |
| harvest_forecast | target | 1 | 100.00% |
| harvest_forecast | market_share | 1 | 100.00% |
| harvest_forecast | previous_volume | 1 | 100.00% |
| harvest_forecast | region | 1 | 100.00% |
| harvest_forecast | record_metadata | none |  |
| housing_record | type | 1 | 100.00% |
| housing_record | city | 1 | 100.00% |
| housing_record | address | 1 | 100.00% |
| housing_record | rooms | 1 | 100.00% |
| housing_record | occupants | 1 | 100.00% |
| housing_record | record_metadata | none |  |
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
| incident_report | condition | 2 | 4.00% |
| incident_report | passengers | 1 | 2.00% |
| incident_report | drivers | 1 | 2.00% |
| incident_report | road | 1 | 2.00% |
| incident_report | marker | 1 | 2.00% |
| incident_report | actor | 1 | 2.00% |
| incident_report | purpose | 1 | 2.00% |
| incident_report | possible_penalty | 1 | 2.00% |
| incident_report | birth_date | 1 | 2.00% |
| incident_report | detainee | 1 | 2.00% |
| incident_report | evidence | 1 | 2.00% |
| incident_report | position | 1 | 2.00% |
| incident_report | method | 1 | 2.00% |
| incident_report | organization | 1 | 2.00% |
| incident_report | alleged_agent | 1 | 2.00% |
| incident_report | injured | 1 | 2.00% |
| incident_report | cause_status | 1 | 2.00% |
| incident_report | claimed_by | 1 | 2.00% |
| incident_report | violation | 1 | 2.00% |
| incident_report | survivors | 1 | 2.00% |
| incident_report | pathogen | 1 | 2.00% |
| incident_report | waterbody | 1 | 2.00% |
| incident_report | country | 1 | 2.00% |
| incident_report | strain | 1 | 2.00% |
| incident_report | confirmed_by | 1 | 2.00% |
| incident_report | case_status | 1 | 2.00% |
| incident_report | deaths | 1 | 2.00% |
| incident_report | finding | 1 | 2.00% |
| incident_report | examining_body | 1 | 2.00% |
| incident_report | legal_basis | 1 | 2.00% |
| incident_report | authority | 1 | 2.00% |
| incident_report | affected_count | 1 | 2.00% |
| incident_report | age_range | 1 | 2.00% |
| incident_report | area | 1 | 2.00% |
| incident_report | owner | 1 | 2.00% |
| incident_report | court | 1 | 2.00% |
| incident_report | object | 1 | 2.00% |
| incident_report | destination | 1 | 2.00% |
| incident_report | victim_count | 1 | 2.00% |
| incident_report | price | 1 | 2.00% |
| incident_report | harm | 1 | 2.00% |
| incident_report | injury | 1 | 2.00% |
| incident_report | aircraft | 1 | 2.00% |
| incident_report | description | 1 | 2.00% |
| incident_report | casualties | 1 | 2.00% |
| incident_report | city | 1 | 2.00% |
| incident_report | type | 1 | 2.00% |
| incident_report | district | 1 | 2.00% |
| incident_report | firearm | 1 | 2.00% |
| incident_report | carbine | 1 | 2.00% |
| incident_report | ammunition | 1 | 2.00% |
| incident_report | explosive | 1 | 2.00% |
| incident_report | mass | 1 | 2.00% |
| incident_report | storage | 1 | 2.00% |
| incident_report | city_area | 1 | 2.00% |
| incident_report | loss | 1 | 2.00% |
| incident_report | stolen_items | 1 | 2.00% |
| incident_report | case | 1 | 2.00% |
| incident_report | substance | 1 | 2.00% |
| incident_report | context | 1 | 2.00% |
| incident_report | scale | 1 | 2.00% |
| incident_report | last_seen | 1 | 2.00% |
| incident_report | attacker | 1 | 2.00% |
| incident_report | weapon | 1 | 2.00% |
| incident_report | count | 1 | 2.00% |
| incident_report | record_metadata | none |  |
| inspection_report | agency | 1 | 100.00% |
| inspection_report | period | 1 | 100.00% |
| inspection_report | count | 1 | 100.00% |
| inspection_report | scope | 1 | 100.00% |
| inspection_report | violations | 1 | 100.00% |
| inspection_report | violation_place | 1 | 100.00% |
| inspection_report | fine | 1 | 100.00% |
| inspection_report | record_metadata | none |  |
| investment_project | company | 1 | 100.00% |
| investment_project | facility | 1 | 100.00% |
| investment_project | place | 1 | 100.00% |
| investment_project | area | 1 | 100.00% |
| investment_project | investment | 1 | 100.00% |
| investment_project | deadline | 1 | 100.00% |
| investment_project | record_metadata | none |  |
| job_offer | employer | 1 | 100.00% |
| job_offer | program | 1 | 100.00% |
| job_offer | city | 1 | 100.00% |
| job_offer | age_range | 1 | 100.00% |
| job_offer | wage | 1 | 100.00% |
| job_offer | schedule | 1 | 100.00% |
| job_offer | duties | 1 | 100.00% |
| job_offer | application_place | 1 | 100.00% |
| job_offer | application_hours | 1 | 100.00% |
| job_offer | lunch_break | 1 | 100.00% |
| job_offer | required_documents | 1 | 100.00% |
| job_offer | phone | 1 | 100.00% |
| job_offer | record_metadata | none |  |
| legal_case | court | 8 | 53.33% |
| legal_case | defendant | 8 | 53.33% |
| legal_case | charge | 5 | 33.33% |
| legal_case | accused | 4 | 26.67% |
| legal_case | outcome | 3 | 20.00% |
| legal_case | amount | 3 | 20.00% |
| legal_case | sentence | 2 | 13.33% |
| legal_case | place | 2 | 13.33% |
| legal_case | plaintiff | 2 | 13.33% |
| legal_case | duration | 2 | 13.33% |
| legal_case | statute | 2 | 13.33% |
| legal_case | charge_2 | 2 | 13.33% |
| legal_case | filer | 1 | 6.67% |
| legal_case | respondents | 1 | 6.67% |
| legal_case | filing_date | 1 | 6.67% |
| legal_case | demand | 1 | 6.67% |
| legal_case | year | 1 | 6.67% |
| legal_case | agent | 1 | 6.67% |
| legal_case | suspects | 1 | 6.67% |
| legal_case | filing | 1 | 6.67% |
| legal_case | remedy | 1 | 6.67% |
| legal_case | officials | 1 | 6.67% |
| legal_case | co_accused | 1 | 6.67% |
| legal_case | complainant | 1 | 6.67% |
| legal_case | penalty | 1 | 6.67% |
| legal_case | charge_explosives | 1 | 6.67% |
| legal_case | charge_weapons | 1 | 6.67% |
| legal_case | related_person | 1 | 6.67% |
| legal_case | agency | 1 | 6.67% |
| legal_case | detention | 1 | 6.67% |
| legal_case | seized_narcotic | 1 | 6.67% |
| legal_case | heroin_content | 1 | 6.67% |
| legal_case | seized_psychotropic | 1 | 6.67% |
| legal_case | narcotic_charge | 1 | 6.67% |
| legal_case | psychotropic_charge | 1 | 6.67% |
| legal_case | possible_penalty | 1 | 6.67% |
| legal_case | counsel | 1 | 6.67% |
| legal_case | prosecutor | 1 | 6.67% |
| legal_case | hearing_date | 1 | 6.67% |
| legal_case | status | 1 | 6.67% |
| legal_case | allegation | 1 | 6.67% |
| legal_case | time | 1 | 6.67% |
| legal_case | record_metadata | none |  |
| match_result | score | 7 | 100.00% |
| match_result | home | 3 | 42.86% |
| match_result | away | 3 | 42.86% |
| match_result | winner | 2 | 28.57% |
| match_result | loser | 2 | 28.57% |
| match_result | competition | 2 | 28.57% |
| match_result | opponent | 2 | 28.57% |
| match_result | scorer | 1 | 14.29% |
| match_result | team | 1 | 14.29% |
| match_result | time | 1 | 14.29% |
| match_result | record_metadata | none |  |
| negotiation_status | actor | 1 | 100.00% |
| negotiation_status | counterpart | 1 | 100.00% |
| negotiation_status | subject | 1 | 100.00% |
| negotiation_status | duration | 1 | 100.00% |
| negotiation_status | record_metadata | none |  |
| observer_deployment | who | 1 | 100.00% |
| observer_deployment | period | 1 | 100.00% |
| observer_deployment | host | 1 | 100.00% |
| observer_deployment | record_metadata | none |  |
| organization_profile | name | 1 | 100.00% |
| organization_profile | founded | 1 | 100.00% |
| organization_profile | parent | 1 | 100.00% |
| organization_profile | ownership | 1 | 100.00% |
| organization_profile | record_metadata | none |  |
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
| pet_record | owner | 3 | 100.00% |
| pet_record | breed | 3 | 100.00% |
| pet_record | place | 2 | 66.67% |
| pet_record | pet | 2 | 66.67% |
| pet_record | pets | 1 | 33.33% |
| pet_record | other_pet | 1 | 33.33% |
| pet_record | record_metadata | none |  |
| petition | platform | 1 | 100.00% |
| petition | addressee | 1 | 100.00% |
| petition | author | 1 | 100.00% |
| petition | demand_1 | 1 | 100.00% |
| petition | demand_2 | 1 | 100.00% |
| petition | record_metadata | none |  |
| playoff_listing | team_a | 1 | 100.00% |
| playoff_listing | team_b | 1 | 100.00% |
| playoff_listing | score | 1 | 100.00% |
| playoff_listing | record_metadata | none |  |
| pot_assignment | pot | 8 | 100.00% |
| pot_assignment | country | 7 | 87.50% |
| pot_assignment | club | 7 | 87.50% |
| pot_assignment | holder | 1 | 12.50% |
| pot_assignment | role | 1 | 12.50% |
| pot_assignment | record_metadata | none |  |
| processing_time_change | procedure | 1 | 100.00% |
| processing_time_change | old_period | 1 | 100.00% |
| processing_time_change | new_period | 1 | 100.00% |
| processing_time_change | record_metadata | none |  |
| product | name | 2 | 100.00% |
| product | developer | 1 | 50.00% |
| product | deadline | 1 | 50.00% |
| product | manufacturer | 1 | 50.00% |
| product | processor | 1 | 50.00% |
| product | os | 1 | 50.00% |
| product | battery | 1 | 50.00% |
| product | main_camera | 1 | 50.00% |
| product | front_camera | 1 | 50.00% |
| product | display | 1 | 50.00% |
| product | warranty | 1 | 50.00% |
| product | phone | 1 | 50.00% |
| product | website | 1 | 50.00% |
| product | record_metadata | none |  |
| product_mention | brand | 1 | 100.00% |
| product_mention | model | 1 | 100.00% |
| product_mention | record_metadata | none |  |
| product_profile | name | 1 | 100.00% |
| product_profile | developer | 1 | 100.00% |
| product_profile | status | 1 | 100.00% |
| product_profile | record_metadata | none |  |
| program_statistics | applications | 1 | 100.00% |
| program_statistics | plots_granted | 1 | 100.00% |
| program_statistics | sakhalin_applications | 1 | 100.00% |
| program_statistics | deadline | 1 | 100.00% |
| program_statistics | record_metadata | none |  |
| project_profile | name | 3 | 100.00% |
| project_profile | period | 1 | 33.33% |
| project_profile | target_year | 1 | 33.33% |
| project_profile | baseline_year | 1 | 33.33% |
| project_profile | location | 1 | 33.33% |
| project_profile | facility | 1 | 33.33% |
| project_profile | status | 1 | 33.33% |
| project_profile | record_metadata | none |  |
| promotion | organizer | 1 | 100.00% |
| promotion | code | 1 | 100.00% |
| promotion | end_date | 1 | 100.00% |
| promotion | end_time | 1 | 100.00% |
| promotion | timezone | 1 | 100.00% |
| promotion | tier_1_threshold | 1 | 100.00% |
| promotion | tier_1_discount | 1 | 100.00% |
| promotion | tier_2_threshold | 1 | 100.00% |
| promotion | tier_2_discount | 1 | 100.00% |
| promotion | tier_3_threshold | 1 | 100.00% |
| promotion | tier_3_discount | 1 | 100.00% |
| promotion | record_metadata | none |  |
| proposal | author | 1 | 100.00% |
| proposal | document | 1 | 100.00% |
| proposal | presentation_time | 1 | 100.00% |
| proposal | recipient | 1 | 100.00% |
| proposal | record_metadata | none |  |
| publication | dateline | 1 | 100.00% |
| publication | author | 1 | 100.00% |
| publication | date | 1 | 100.00% |
| publication | outlet | 1 | 100.00% |
| publication | record_metadata | none |  |
| quota_rule | subject | 1 | 100.00% |
| quota_rule | format | 1 | 100.00% |
| quota_rule | season | 1 | 100.00% |
| quota_rule | clubs | 1 | 100.00% |
| quota_rule | domestic_players | 1 | 100.00% |
| quota_rule | total_players | 1 | 100.00% |
| quota_rule | record_metadata | none |  |
| ranking_result | country | 12 | 100.00% |
| ranking_result | rank | 12 | 100.00% |
| ranking_result | time | 4 | 33.33% |
| ranking_result | change | 1 | 8.33% |
| ranking_result | record_metadata | none |  |
| rate_decision | actor | 1 | 100.00% |
| rate_decision | change | 1 | 100.00% |
| rate_decision | range_low | 1 | 100.00% |
| rate_decision | range_high | 1 | 100.00% |
| rate_decision | record_metadata | none |  |
| report_profile | title | 1 | 100.00% |
| report_profile | english_title | 1 | 100.00% |
| report_profile | commissioner | 1 | 100.00% |
| report_profile | preparer | 1 | 100.00% |
| report_profile | occasion | 1 | 100.00% |
| report_profile | occasion_date | 1 | 100.00% |
| report_profile | coverage | 1 | 100.00% |
| report_profile | first_compiled | 1 | 100.00% |
| report_profile | not_compiled | 1 | 100.00% |
| report_profile | purpose | 1 | 100.00% |
| report_profile | record_metadata | none |  |
| settlement_project | working_name | 1 | 100.00% |
| settlement_project | district | 1 | 100.00% |
| settlement_project | status | 1 | 100.00% |
| settlement_project | record_metadata | none |  |
| statement | speaker | 2 | 100.00% |
| statement | outlet | 1 | 50.00% |
| statement | date | 1 | 50.00% |
| statement | source | 1 | 50.00% |
| statement | quote | 1 | 50.00% |
| statement | record_metadata | none |  |
| statistic | place | 1 | 100.00% |
| statistic | value | 1 | 100.00% |
| statistic | year | 1 | 100.00% |
| statistic | comparison_value | 1 | 100.00% |
| statistic | record_metadata | none |  |
| store_listing | name | 1 | 100.00% |
| store_listing | parent | 1 | 100.00% |
| store_listing | record_metadata | none |  |
| temperature_reading | place | 2 | 100.00% |
| temperature_reading | reading | 2 | 100.00% |
| temperature_reading | time | 1 | 50.00% |
| temperature_reading | record_metadata | none |  |
| training_course | dateline | 1 | 100.00% |
| training_course | date | 1 | 100.00% |
| training_course | source | 1 | 100.00% |
| training_course | trainers | 1 | 100.00% |
| training_course | trainees | 1 | 100.00% |
| training_course | venue | 1 | 100.00% |
| training_course | area | 1 | 100.00% |
| training_course | record_metadata | none |  |
| training_report | place | 1 | 100.00% |
| training_report | region | 1 | 100.00% |
| training_report | date | 1 | 100.00% |
| training_report | day | 1 | 100.00% |
| training_report | venue | 1 | 100.00% |
| training_report | record_metadata | none |  |
| transaction | buyer | 1 | 50.00% |
| transaction | commodity | 1 | 50.00% |
| transaction | quantity | 1 | 50.00% |
| transaction | source | 1 | 50.00% |
| transaction | payer | 1 | 50.00% |
| transaction | recipient | 1 | 50.00% |
| transaction | amount | 1 | 50.00% |
| transaction | record_metadata | none |  |
| travel_plan | traveler | 1 | 100.00% |
| travel_plan | time | 1 | 100.00% |
| travel_plan | destination | 1 | 100.00% |
| travel_plan | record_metadata | none |  |
| unit_restructuring | motorized_rifle_from | 1 | 100.00% |
| unit_restructuring | motorized_rifle_to | 1 | 100.00% |
| unit_restructuring | tank_from | 1 | 100.00% |
| unit_restructuring | tank_to | 1 | 100.00% |
| unit_restructuring | record_metadata | none |  |
| vacant_slots | category | 1 | 100.00% |
| vacant_slots | count | 1 | 100.00% |
| vacant_slots | record_metadata | none |  |
| visit | visitor | 1 | 100.00% |
| visit | host | 1 | 100.00% |
| visit | place | 1 | 100.00% |
| visit | date | 1 | 100.00% |
| visit | visit_type | 1 | 100.00% |
| visit | record_metadata | none |  |
| wage_increase | place | 1 | 100.00% |
| wage_increase | order_date | 1 | 100.00% |
| wage_increase | start_date | 1 | 100.00% |
| wage_increase | amount_from | 1 | 100.00% |
| wage_increase | amount_to | 1 | 100.00% |
| wage_increase | coverage | 1 | 100.00% |
| wage_increase | below_minimum | 1 | 100.00% |
| wage_increase | record_metadata | none |  |

**test.**

| record type | field | count | coverage of records |
| --- | --- | --- | --- |
| agreement_profile | name | 1 | 100.00% |
| agreement_profile | signed | 1 | 100.00% |
| agreement_profile | target_year | 1 | 100.00% |
| agreement_profile | limit | 1 | 100.00% |
| agreement_profile | record_metadata | none |  |
| aid_allocation | recipient | 1 | 100.00% |
| aid_allocation | purpose | 1 | 100.00% |
| aid_allocation | amount | 1 | 100.00% |
| aid_allocation | record_metadata | none |  |
| allegation | claimant | 1 | 100.00% |
| allegation | accused | 1 | 100.00% |
| allegation | amount | 1 | 100.00% |
| allegation | duration | 1 | 100.00% |
| allegation | record_metadata | none |  |
| budget_allocation | amount | 1 | 100.00% |
| budget_allocation | source | 1 | 100.00% |
| budget_allocation | program | 1 | 100.00% |
| budget_allocation | budget_year | 1 | 100.00% |
| budget_allocation | instrument | 1 | 100.00% |
| budget_allocation | record_metadata | none |  |
| budget_projection | change | 1 | 100.00% |
| budget_projection | amount | 1 | 100.00% |
| budget_projection | record_metadata | none |  |
| budget_proposal | proposer | 1 | 100.00% |
| budget_proposal | recipient | 1 | 100.00% |
| budget_proposal | co_recipient | 1 | 100.00% |
| budget_proposal | amount | 1 | 100.00% |
| budget_proposal | reduction | 1 | 100.00% |
| budget_proposal | period | 1 | 100.00% |
| budget_proposal | record_metadata | none |  |
| bus_route_detour | routes | 6 | 100.00% |
| bus_route_detour | path | 6 | 100.00% |
| bus_route_detour | record_metadata | none |  |
| byline | location | 1 | 100.00% |
| byline | author | 1 | 100.00% |
| byline | date | 1 | 100.00% |
| byline | outlet | 1 | 100.00% |
| byline | record_metadata | none |  |
| camp_listing | name | 1 | 100.00% |
| camp_listing | time | 1 | 100.00% |
| camp_listing | place | 1 | 100.00% |
| camp_listing | participants | 1 | 100.00% |
| camp_listing | record_metadata | none |  |
| career_record | person | 2 | 100.00% |
| career_record | club | 2 | 100.00% |
| career_record | start | 1 | 50.00% |
| career_record | duration | 1 | 50.00% |
| career_record | period | 1 | 50.00% |
| career_record | record_metadata | none |  |
| clinical_finding | patient | 3 | 75.00% |
| clinical_finding | diagnosis | 3 | 75.00% |
| clinical_finding | finding | 1 | 25.00% |
| clinical_finding | patients | 1 | 25.00% |
| clinical_finding | facility | 1 | 25.00% |
| clinical_finding | record_metadata | none |  |
| company_profile | name | 9 | 100.00% |
| company_profile | herd | 3 | 33.33% |
| company_profile | biosecurity_level | 3 | 33.33% |
| company_profile | founded | 2 | 22.22% |
| company_profile | products | 1 | 11.11% |
| company_profile | market_cap | 1 | 11.11% |
| company_profile | holding | 1 | 11.11% |
| company_profile | manager | 1 | 11.11% |
| company_profile | description | 1 | 11.11% |
| company_profile | founders | 1 | 11.11% |
| company_profile | status | 1 | 11.11% |
| company_profile | website | 1 | 11.11% |
| company_profile | license | 1 | 11.11% |
| company_profile | license_date | 1 | 11.11% |
| company_profile | profit_2016 | 1 | 11.11% |
| company_profile | profit_2017 | 1 | 11.11% |
| company_profile | regions | 1 | 11.11% |
| company_profile | zone | 1 | 11.11% |
| company_profile | full_name | 1 | 11.11% |
| company_profile | operates | 1 | 11.11% |
| company_profile | record_metadata | none |  |
| compensation_detail | salary | 1 | 100.00% |
| compensation_detail | lost_payment | 1 | 100.00% |
| compensation_detail | record_metadata | none |  |
| competition_result | athlete | 8 | 88.89% |
| competition_result | event | 7 | 77.78% |
| competition_result | time | 3 | 33.33% |
| competition_result | medal | 1 | 11.11% |
| competition_result | origin | 1 | 11.11% |
| competition_result | winner | 1 | 11.11% |
| competition_result | second_place | 1 | 11.11% |
| competition_result | third_place | 1 | 11.11% |
| competition_result | discipline | 1 | 11.11% |
| competition_result | class | 1 | 11.11% |
| competition_result | place | 1 | 11.11% |
| competition_result | record_metadata | none |  |
| complaint | complainant | 1 | 100.00% |
| complaint | agency | 1 | 100.00% |
| complaint | dates | 1 | 100.00% |
| complaint | followup_date | 1 | 100.00% |
| complaint | outcome | 1 | 100.00% |
| complaint | record_metadata | none |  |
| content_budget | company | 1 | 100.00% |
| content_budget | amount | 1 | 100.00% |
| content_budget | year | 1 | 100.00% |
| content_budget | purpose | 1 | 100.00% |
| content_budget | shows | 1 | 100.00% |
| content_budget | record_metadata | none |  |
| criminal_organization | name | 1 | 100.00% |
| criminal_organization | group_count | 1 | 100.00% |
| criminal_organization | subgroup | 1 | 100.00% |
| criminal_organization | record_metadata | none |  |
| disciplinary_sanction | authority | 1 | 100.00% |
| disciplinary_sanction | subject | 1 | 100.00% |
| disciplinary_sanction | ban | 1 | 100.00% |
| disciplinary_sanction | fine | 1 | 100.00% |
| disciplinary_sanction | competition | 1 | 100.00% |
| disciplinary_sanction | record_metadata | none |  |
| dismissal_statistic | period | 1 | 100.00% |
| dismissal_statistic | place | 1 | 100.00% |
| dismissal_statistic | reason | 1 | 100.00% |
| dismissal_statistic | count | 1 | 100.00% |
| dismissal_statistic | source | 1 | 100.00% |
| dismissal_statistic | record_metadata | none |  |
| document_requirement | applicants | 1 | 100.00% |
| document_requirement | document | 1 | 100.00% |
| document_requirement | purpose | 1 | 100.00% |
| document_requirement | record_metadata | none |  |
| event_listing | name | 10 | 43.48% |
| event_listing | date | 8 | 34.78% |
| event_listing | place | 6 | 26.09% |
| event_listing | location | 5 | 21.74% |
| event_listing | participants | 5 | 21.74% |
| event_listing | time | 5 | 21.74% |
| event_listing | title | 4 | 17.39% |
| event_listing | event | 4 | 17.39% |
| event_listing | outcome | 3 | 13.04% |
| event_listing | match | 2 | 8.70% |
| event_listing | competition | 2 | 8.70% |
| event_listing | end_date | 2 | 8.70% |
| event_listing | person | 2 | 8.70% |
| event_listing | start_time | 2 | 8.70% |
| event_listing | venue | 2 | 8.70% |
| event_listing | relative_time | 1 | 4.35% |
| event_listing | facility | 1 | 4.35% |
| event_listing | round | 1 | 4.35% |
| event_listing | start_date | 1 | 4.35% |
| event_listing | host | 1 | 4.35% |
| event_listing | city_count | 1 | 4.35% |
| event_listing | actor | 1 | 4.35% |
| event_listing | theme | 1 | 4.35% |
| event_listing | scope | 1 | 4.35% |
| event_listing | participant | 1 | 4.35% |
| event_listing | participant_count | 1 | 4.35% |
| event_listing | topic | 1 | 4.35% |
| event_listing | discipline | 1 | 4.35% |
| event_listing | distance | 1 | 4.35% |
| event_listing | registration_deadline | 1 | 4.35% |
| event_listing | organizer | 1 | 4.35% |
| event_listing | festival | 1 | 4.35% |
| event_listing | opening_time | 1 | 4.35% |
| event_listing | address | 1 | 4.35% |
| event_listing | disciplines | 1 | 4.35% |
| event_listing | admission | 1 | 4.35% |
| event_listing | occasion | 1 | 4.35% |
| event_listing | term | 1 | 4.35% |
| event_listing | dates | 1 | 4.35% |
| event_listing | subject | 1 | 4.35% |
| event_listing | period | 1 | 4.35% |
| event_listing | record_metadata | none |  |
| exhibition | title | 1 | 100.00% |
| exhibition | organizer | 1 | 100.00% |
| exhibition | venue | 1 | 100.00% |
| exhibition | end_date | 1 | 100.00% |
| exhibition | record_metadata | none |  |
| experiment_report | organization | 1 | 100.00% |
| experiment_report | cubic_share | 1 | 100.00% |
| experiment_report | temperature | 1 | 100.00% |
| experiment_report | instrument | 1 | 100.00% |
| experiment_report | record_metadata | none |  |
| facility_profile | name | 2 | 100.00% |
| facility_profile | location | 1 | 50.00% |
| facility_profile | general_contractor | 1 | 50.00% |
| facility_profile | general_designer | 1 | 50.00% |
| facility_profile | parent | 1 | 50.00% |
| facility_profile | building | 1 | 50.00% |
| facility_profile | built | 1 | 50.00% |
| facility_profile | departments_treatment | 1 | 50.00% |
| facility_profile | departments_diagnostic | 1 | 50.00% |
| facility_profile | attached_population | 1 | 50.00% |
| facility_profile | record_metadata | none |  |
| festival_report | symbol | 1 | 100.00% |
| festival_report | audience | 1 | 100.00% |
| festival_report | occasion | 1 | 100.00% |
| festival_report | place | 1 | 100.00% |
| festival_report | record_metadata | none |  |
| film_profile | title | 2 | 100.00% |
| film_profile | producer | 2 | 100.00% |
| film_profile | age_rating | 2 | 100.00% |
| film_profile | director | 1 | 50.00% |
| film_profile | runtime | 1 | 50.00% |
| film_profile | record_metadata | none |  |
| financial_result | company | 1 | 100.00% |
| financial_result | period | 1 | 100.00% |
| financial_result | end_date | 1 | 100.00% |
| financial_result | revenue | 1 | 100.00% |
| financial_result | prior_revenue | 1 | 100.00% |
| financial_result | net_profit | 1 | 100.00% |
| financial_result | eps | 1 | 100.00% |
| financial_result | record_metadata | none |  |
| fixture | date | 1 | 100.00% |
| fixture | venue | 1 | 100.00% |
| fixture | competition | 1 | 100.00% |
| fixture | team | 1 | 100.00% |
| fixture | opponent | 1 | 100.00% |
| fixture | record_metadata | none |  |
| funding_rule | beneficiaries | 1 | 100.00% |
| funding_rule | threshold | 1 | 100.00% |
| funding_rule | rate_from | 1 | 100.00% |
| funding_rule | rate_to | 1 | 100.00% |
| funding_rule | annual_amount | 1 | 100.00% |
| funding_rule | year | 1 | 100.00% |
| funding_rule | record_metadata | none |  |
| import_report | period | 3 | 100.00% |
| import_report | total_vehicles | 3 | 100.00% |
| import_report | cars | 3 | 100.00% |
| import_report | trucks | 3 | 100.00% |
| import_report | buses | 3 | 100.00% |
| import_report | special_vehicles | 3 | 100.00% |
| import_report | value | 3 | 100.00% |
| import_report | record_metadata | none |  |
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
| incident_report | target | 1 | 2.44% |
| incident_report | target_area | 1 | 2.44% |
| incident_report | suspect | 1 | 2.44% |
| incident_report | charge | 1 | 2.44% |
| incident_report | day | 1 | 2.44% |
| incident_report | victim_birth_year | 1 | 2.44% |
| incident_report | stolen_amount | 1 | 2.44% |
| incident_report | aircraft | 1 | 2.44% |
| incident_report | crash_place | 1 | 2.44% |
| incident_report | crash_time | 1 | 2.44% |
| incident_report | bodies_found | 1 | 2.44% |
| incident_report | fragments_found | 1 | 2.44% |
| incident_report | people_aboard | 1 | 2.44% |
| incident_report | unfound_share | 1 | 2.44% |
| incident_report | effect | 1 | 2.44% |
| incident_report | vehicles | 1 | 2.44% |
| incident_report | finder | 1 | 2.44% |
| incident_report | item | 1 | 2.44% |
| incident_report | caliber | 1 | 2.44% |
| incident_report | manufacture_date | 1 | 2.44% |
| incident_report | hazard | 1 | 2.44% |
| incident_report | method | 1 | 2.44% |
| incident_report | disease | 1 | 2.44% |
| incident_report | first_detected | 1 | 2.44% |
| incident_report | first_site | 1 | 2.44% |
| incident_report | district | 1 | 2.44% |
| incident_report | settlements | 1 | 2.44% |
| incident_report | districts_affected | 1 | 2.44% |
| incident_report | districts_total | 1 | 2.44% |
| incident_report | detector | 1 | 2.44% |
| incident_report | other_vehicle | 1 | 2.44% |
| incident_report | pollutant | 1 | 2.44% |
| incident_report | excess | 1 | 2.44% |
| incident_report | manner | 1 | 2.44% |
| incident_report | subject | 1 | 2.44% |
| incident_report | procedure | 1 | 2.44% |
| incident_report | procedure_time | 1 | 2.44% |
| incident_report | result | 1 | 2.44% |
| incident_report | matches | 1 | 2.44% |
| incident_report | opponent | 1 | 2.44% |
| incident_report | record_metadata | none |  |
| index_profile | name | 1 | 100.00% |
| index_profile | compiler | 1 | 100.00% |
| index_profile | record_metadata | none |  |
| issue_report | issue | 1 | 100.00% |
| issue_report | status | 1 | 100.00% |
| issue_report | place | 1 | 100.00% |
| issue_report | record_metadata | none |  |
| labor_issue | affected_group | 1 | 100.00% |
| labor_issue | issue | 1 | 100.00% |
| labor_issue | speaker | 1 | 100.00% |
| labor_issue | record_metadata | none |  |
| legal_case | defendant | 9 | 60.00% |
| legal_case | court | 5 | 33.33% |
| legal_case | charge | 5 | 33.33% |
| legal_case | statute | 5 | 33.33% |
| legal_case | place | 3 | 20.00% |
| legal_case | amount | 3 | 20.00% |
| legal_case | company | 2 | 13.33% |
| legal_case | sentence | 2 | 13.33% |
| legal_case | charges | 2 | 13.33% |
| legal_case | status | 2 | 13.33% |
| legal_case | plaintiff | 2 | 13.33% |
| legal_case | recipient | 2 | 13.33% |
| legal_case | judge | 1 | 6.67% |
| legal_case | date | 1 | 6.67% |
| legal_case | defendants | 1 | 6.67% |
| legal_case | time | 1 | 6.67% |
| legal_case | payer | 1 | 6.67% |
| legal_case | payee | 1 | 6.67% |
| legal_case | complainant | 1 | 6.67% |
| legal_case | agent | 1 | 6.67% |
| legal_case | article | 1 | 6.67% |
| legal_case | suspect | 1 | 6.67% |
| legal_case | co_defendant | 1 | 6.67% |
| legal_case | detention_term | 1 | 6.67% |
| legal_case | maximum_penalty_man | 1 | 6.67% |
| legal_case | maximum_penalty_woman | 1 | 6.67% |
| legal_case | contract_time | 1 | 6.67% |
| legal_case | consequence_time | 1 | 6.67% |
| legal_case | purpose | 1 | 6.67% |
| legal_case | official | 1 | 6.67% |
| legal_case | title | 1 | 6.67% |
| legal_case | count | 1 | 6.67% |
| legal_case | authority | 1 | 6.67% |
| legal_case | claim_amount | 1 | 6.67% |
| legal_case | basis | 1 | 6.67% |
| legal_case | offense_date | 1 | 6.67% |
| legal_case | investigation_duration | 1 | 6.67% |
| legal_case | facility | 1 | 6.67% |
| legal_case | record_metadata | none |  |
| legislation | name | 2 | 100.00% |
| legislation | introduced | 1 | 50.00% |
| legislation | sponsors | 1 | 50.00% |
| legislation | review | 1 | 50.00% |
| legislation | status | 1 | 50.00% |
| legislation | signed_by | 1 | 50.00% |
| legislation | adopted_by | 1 | 50.00% |
| legislation | adopted_on | 1 | 50.00% |
| legislation | approved_by | 1 | 50.00% |
| legislation | approved_on | 1 | 50.00% |
| legislation | subject | 1 | 50.00% |
| legislation | record_metadata | none |  |
| legislative_action | body | 1 | 100.00% |
| legislative_action | action | 1 | 100.00% |
| legislative_action | instrument | 1 | 100.00% |
| legislative_action | record_metadata | none |  |
| legislative_rule | threshold | 1 | 100.00% |
| legislative_rule | body | 1 | 100.00% |
| legislative_rule | record_metadata | none |  |
| living_wage_statistic | period | 1 | 100.00% |
| living_wage_statistic | working_age | 1 | 100.00% |
| living_wage_statistic | overall | 1 | 100.00% |
| living_wage_statistic | pensioners | 1 | 100.00% |
| living_wage_statistic | place | 1 | 100.00% |
| living_wage_statistic | record_metadata | none |  |
| match | round | 1 | 100.00% |
| match | team | 1 | 100.00% |
| match | opponent | 1 | 100.00% |
| match | score | 1 | 100.00% |
| match | record_metadata | none |  |
| match_report | date | 1 | 100.00% |
| match_report | venue | 1 | 100.00% |
| match_report | score | 1 | 100.00% |
| match_report | winner | 1 | 100.00% |
| match_report | match_type | 1 | 100.00% |
| match_report | record_metadata | none |  |
| match_result | score | 2 | 100.00% |
| match_result | competition | 2 | 100.00% |
| match_result | winner | 1 | 50.00% |
| match_result | opponent | 1 | 50.00% |
| match_result | place | 1 | 50.00% |
| match_result | time | 1 | 50.00% |
| match_result | round | 1 | 50.00% |
| match_result | date | 1 | 50.00% |
| match_result | home | 1 | 50.00% |
| match_result | away | 1 | 50.00% |
| match_result | venue | 1 | 50.00% |
| match_result | scorer | 1 | 50.00% |
| match_result | minute | 1 | 50.00% |
| match_result | record_metadata | none |  |
| meeting | speaker | 1 | 100.00% |
| meeting | time | 1 | 100.00% |
| meeting | body | 1 | 100.00% |
| meeting | record_metadata | none |  |
| military_exercise | name | 1 | 100.00% |
| military_exercise | dates | 1 | 100.00% |
| military_exercise | location_belarus | 1 | 100.00% |
| military_exercise | location_russia | 1 | 100.00% |
| military_exercise | ranges_belarus | 1 | 100.00% |
| military_exercise | ranges_russia | 1 | 100.00% |
| military_exercise | record_metadata | none |  |
| monthly_extraction | agent | 1 | 100.00% |
| monthly_extraction | place | 1 | 100.00% |
| monthly_extraction | amount | 1 | 100.00% |
| monthly_extraction | frequency | 1 | 100.00% |
| monthly_extraction | record_metadata | none |  |
| naming_decision | instrument | 1 | 100.00% |
| naming_decision | time | 1 | 100.00% |
| naming_decision | place | 1 | 100.00% |
| naming_decision | names | 1 | 100.00% |
| naming_decision | record_metadata | none |  |
| news_contact | messenger | 1 | 100.00% |
| news_contact | phone | 1 | 100.00% |
| news_contact | record_metadata | none |  |
| nomination | nominator | 1 | 100.00% |
| nomination | nominee | 1 | 100.00% |
| nomination | position | 1 | 100.00% |
| nomination | record_metadata | none |  |
| oil_price | grade | 3 | 100.00% |
| oil_price | change | 3 | 100.00% |
| oil_price | price | 3 | 100.00% |
| oil_price | venue | 2 | 66.67% |
| oil_price | time | 1 | 33.33% |
| oil_price | record_metadata | none |  |
| pardon_report | issuer | 1 | 100.00% |
| pardon_report | from_working_group_list | 1 | 100.00% |
| pardon_report | working_group_list_size | 1 | 100.00% |
| pardon_report | total_pardoned | 1 | 100.00% |
| pardon_report | life_sentences_changed | 1 | 100.00% |
| pardon_report | record_metadata | none |  |
| penalty_profile | offense | 1 | 100.00% |
| penalty_profile | fine | 1 | 100.00% |
| penalty_profile | record_metadata | none |  |
| pension_statistic | source | 1 | 100.00% |
| pension_statistic | period | 1 | 100.00% |
| pension_statistic | amount | 1 | 100.00% |
| pension_statistic | record_metadata | none |  |
| pension_target | amount | 1 | 100.00% |
| pension_target | timeframe | 1 | 100.00% |
| pension_target | benchmark | 1 | 100.00% |
| pension_target | record_metadata | none |  |
| performance | event | 1 | 100.00% |
| performance | performers | 1 | 100.00% |
| performance | group | 1 | 100.00% |
| performance | ensemble | 1 | 100.00% |
| performance | record_metadata | none |  |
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
| planting_action | place | 4 | 100.00% |
| planting_action | quantity | 4 | 100.00% |
| planting_action | species | 4 | 100.00% |
| planting_action | participants | 1 | 25.00% |
| planting_action | record_metadata | none |  |
| policy_change | actor | 1 | 100.00% |
| policy_change | instrument | 1 | 100.00% |
| policy_change | effective_date | 1 | 100.00% |
| policy_change | approver | 1 | 100.00% |
| policy_change | record_metadata | none |  |
| procedure_count | count | 2 | 100.00% |
| procedure_count | procedure | 2 | 100.00% |
| procedure_count | time | 2 | 100.00% |
| procedure_count | place | 1 | 50.00% |
| procedure_count | patients | 1 | 50.00% |
| procedure_count | record_metadata | none |  |
| procedure_ranking | procedure | 4 | 100.00% |
| procedure_ranking | rank | 3 | 75.00% |
| procedure_ranking | detail | 1 | 25.00% |
| procedure_ranking | record_metadata | none |  |
| product | name | 2 | 100.00% |
| product | producer | 1 | 50.00% |
| product | technology | 1 | 50.00% |
| product | expected_release | 1 | 50.00% |
| product | occasion | 1 | 50.00% |
| product | kind | 1 | 50.00% |
| product | author | 1 | 50.00% |
| product | arranger | 1 | 50.00% |
| product | record_metadata | none |  |
| product_spec | name | 1 | 100.00% |
| product_spec | element_count | 1 | 100.00% |
| product_spec | matrix | 1 | 100.00% |
| product_spec | resolution | 1 | 100.00% |
| product_spec | status | 1 | 100.00% |
| product_spec | record_metadata | none |  |
| project_profile | name | 1 | 100.00% |
| project_profile | start | 1 | 100.00% |
| project_profile | place | 1 | 100.00% |
| project_profile | supporter | 1 | 100.00% |
| project_profile | record_metadata | none |  |
| protest_letter | signatory | 1 | 100.00% |
| protest_letter | signatory_2 | 1 | 100.00% |
| protest_letter | signatory_3 | 1 | 100.00% |
| protest_letter | instrument | 1 | 100.00% |
| protest_letter | record_metadata | none |  |
| quiz_result | organizer | 1 | 100.00% |
| quiz_result | activity | 1 | 100.00% |
| quiz_result | winner | 1 | 100.00% |
| quiz_result | prize | 1 | 100.00% |
| quiz_result | record_metadata | none |  |
| recommendation | addressee | 1 | 100.00% |
| recommendation | authority | 1 | 100.00% |
| recommendation | purpose | 1 | 100.00% |
| recommendation | record_metadata | none |  |
| repayment | earner | 2 | 100.00% |
| repayment | amount | 2 | 100.00% |
| repayment | deadline | 2 | 100.00% |
| repayment | obligor | 1 | 50.00% |
| repayment | record_metadata | none |  |
| road_transfer | asset | 1 | 100.00% |
| road_transfer | owner_property | 1 | 100.00% |
| road_transfer | recipient | 1 | 100.00% |
| road_transfer | length | 1 | 100.00% |
| road_transfer | past_maintenance_cost | 1 | 100.00% |
| road_transfer | record_metadata | none |  |
| sales_scheme | down_payment | 1 | 100.00% |
| sales_scheme | balance | 1 | 100.00% |
| sales_scheme | order_share | 1 | 100.00% |
| sales_scheme | delivery_time | 1 | 100.00% |
| sales_scheme | record_metadata | none |  |
| sanctions_listing | duration | 1 | 100.00% |
| sanctions_listing | valid_until | 1 | 100.00% |
| sanctions_listing | persons | 1 | 100.00% |
| sanctions_listing | companies | 1 | 100.00% |
| sanctions_listing | imposed | 1 | 100.00% |
| sanctions_listing | record_metadata | none |  |
| service_listing | service | 1 | 100.00% |
| service_listing | current_place | 1 | 100.00% |
| service_listing | since | 1 | 100.00% |
| service_listing | prospective_place | 1 | 100.00% |
| service_listing | record_metadata | none |  |
| source_attribution | source | 1 | 100.00% |
| source_attribution | record_metadata | none |  |
| spending_report | spenders | 1 | 100.00% |
| spending_report | amount | 1 | 100.00% |
| spending_report | place | 1 | 100.00% |
| spending_report | record_metadata | none |  |
| statement | speaker | 1 | 100.00% |
| statement | subject | 1 | 100.00% |
| statement | source | 1 | 100.00% |
| statement | record_metadata | none |  |
| team_standing | team | 3 | 100.00% |
| team_standing | medals | 3 | 100.00% |
| team_standing | record_metadata | none |  |
| terminology_directive | issuer | 1 | 100.00% |
| terminology_directive | affected_staff | 1 | 100.00% |
| terminology_directive | banned_term | 1 | 100.00% |
| terminology_directive | banned_phrase | 1 | 100.00% |
| terminology_directive | replacement | 1 | 100.00% |
| terminology_directive | record_metadata | none |  |
| territory_change | area_added | 1 | 100.00% |
| territory_change | region | 1 | 100.00% |
| territory_change | added_to | 1 | 100.00% |
| territory_change | record_metadata | none |  |
| traffic_advisory | issuer | 1 | 100.00% |
| traffic_advisory | audience | 1 | 100.00% |
| traffic_advisory | recommendation | 1 | 100.00% |
| traffic_advisory | record_metadata | none |  |
| traffic_closure | date | 1 | 100.00% |
| traffic_closure | place | 1 | 100.00% |
| traffic_closure | street | 1 | 100.00% |
| traffic_closure | from | 1 | 100.00% |
| traffic_closure | to | 1 | 100.00% |
| traffic_closure | time | 1 | 100.00% |
| traffic_closure | reason | 1 | 100.00% |
| traffic_closure | source | 1 | 100.00% |
| traffic_closure | record_metadata | none |  |
| transaction | signatory | 1 | 50.00% |
| transaction | counterparty | 1 | 50.00% |
| transaction | date | 1 | 50.00% |
| transaction | subject | 1 | 50.00% |
| transaction | buyer | 1 | 50.00% |
| transaction | asset | 1 | 50.00% |
| transaction | price | 1 | 50.00% |
| transaction | regulator | 1 | 50.00% |
| transaction | status | 1 | 50.00% |
| transaction | record_metadata | none |  |
| travel_rule | place | 1 | 100.00% |
| travel_rule | duration | 1 | 100.00% |
| travel_rule | period | 1 | 100.00% |
| travel_rule | record_metadata | none |  |
| upcoming_match | date | 1 | 100.00% |
| upcoming_match | home | 1 | 100.00% |
| upcoming_match | away | 1 | 100.00% |
| upcoming_match | competition | 1 | 100.00% |
| upcoming_match | record_metadata | none |  |
| vessel_profile | name | 2 | 100.00% |
| vessel_profile | project | 2 | 100.00% |
| vessel_profile | class | 2 | 100.00% |
| vessel_profile | type | 2 | 100.00% |
| vessel_profile | recipient | 2 | 100.00% |
| vessel_profile | deadline | 2 | 100.00% |
| vessel_profile | record_metadata | none |  |
| wage_figure | place | 4 | 100.00% |
| wage_figure | amount | 4 | 100.00% |
| wage_figure | record_metadata | none |  |
| weather_forecast | place | 4 | 100.00% |
| weather_forecast | time | 3 | 75.00% |
| weather_forecast | temperature | 2 | 50.00% |
| weather_forecast | phenomenon | 2 | 50.00% |
| weather_forecast | agent | 1 | 25.00% |
| weather_forecast | record_metadata | none |  |

### Provenance

| head | who wrote the gold |
| --- | --- |
| entities | llm_real |
| relations | llm_real |
| events | llm_real |
| classifications | llm_real |
| structures | llm_real |
