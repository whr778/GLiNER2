# Outcome-supervised RL for event training

**Status 2026-12-26:** historical record of the work named in this file. Current event-line state is in `WHITE_PAPER_EVENTS.md`, `PAPER_3_DOCUMENT_EVENTS_AND_COREF.md`, and `EXPERIMENT_CATALOG.md`. Claims in this file that name a live base or a next run are frozen at the date of the work.

**Status:** proposal, 2026-12-23. Nothing in this paper has been built, and no RL arm has been scored. Figures quoted from earlier runs keep their original metric names. The EventRL numbers below are the source paper's ACE05 results, not measurements on this fork.

Companion to [[PAPER_3_DOCUMENT_EVENTS_AND_COREF]] (document-level event records), [[EVENT_ARGUMENT_DIAGNOSIS]] (strict argument F1 and the trigger link), [[MENU_SPEC]] (full-menu over-fire), and [[LIFE_OF_A_SAMPLE]] (the training path a sample actually takes). Source paper: Gao et al., [EventRL: Enhancing Event Extraction with Outcome Supervision for Large Language Models](https://huggingface.co/papers/2402.11430), arXiv:2402.11430. Open item: [[TODO]] row 52.

## Metrics used in this paper

Every figure names its type. Training losses and decoded F1 scores are different measurements.

| metric | units | what it scores |
|---|---|---|
| strict micro-F1 | — | exact match on the decoded structure. Headline for event heads on this fork |
| `event_trigger` strict micro-F1 | — | `(event_type, trigger)` |
| `event_argument` strict micro-F1 | — | `(event_type, role, entity, trigger_key)`. The selection metric on CASIE and WikiEvents fine-tunes |
| `event_cluster_argument` strict micro-F1 | — | argument F1 after coreferent-trigger merge |
| Arg-C F1 | — | OneIE `(event_type, role, entity)` with no trigger requirement. Quoted only inside `event_argument` strict ≤ Arg-C ≤ relaxed |
| entity strict micro-F1 | — | companion head. Event RL must not be read without it |
| classification F1 | — | companion head. Classification has collapsed under interventions that never targeted it |
| document F1 | — | per-document strict F1 used as an RL reward. Empty gold and empty prediction scores `1`; empty gold and any prediction scores `0` |
| proposal hit rate | — | share of gold spans present in the candidate pool with `gold_injection_prob=0` |
| BCE / record field loss | nats | current training objective. A falling loss is evidence the treatment trained, and evidence of decoded quality only when decoded F1 moves with it |

A training-loss drop answers: did the BCE terms go down. A decoded strict micro-F1 answers: did the structure the evaluator actually scores get better. Those two can move apart, and that gap is the reason this paper exists.

## Abstract

EventRL trains generative LLMs for event extraction by scoring the decoded extraction with Trigger-F1 and Argument-F1, then updating the policy toward samples that beat a greedy baseline. The useful claim is outcome supervision: the training signal should follow the structure the task is scored on.

This fork trains a schema-conditioned boundary encoder. Span candidates are scored with BCE. Record fields are scored with BCE. Gold spans are injected into the candidate pool on an anneal. Eval and checkpoint selection run the discrete decode and score strict `event_argument` micro-F1. `decode_group` detaches logits before thresholding, so the decode is outside the training graph.

The proposed experiments keep the current SFT recipe as the control and add an outcome term on the decode this model already runs. The first measurement is cheap: on a frozen event checkpoint, log BCE, injection-off proposal hit rate, and decoded strict F1 on the same validation documents. An RL arm is worth a GPU only if those quantities disagree.

## 1. What EventRL actually does

EventRL starts from an SFT checkpoint. For each document the model produces two extractions: greedy decode \(\hat{Y}\) and nucleus sample \(Y\). Each is scored against gold \(Y^*\) with Trigger-F1 and Argument-F1. The advantage is

\[
A = R(Y, Y^*) - R(\hat{Y}, Y^*).
\]

The update is REINFORCE / self-critical sequence training (Rennie et al., 2017): increase the log-probability of the sampled extraction when it beats greedy, decrease it when it loses.

Three rewards are tried:

| name | reward |
|---|---|
| Argument-F1 | \(F1_{\mathrm{arg}}\) |
| Average-F1 | \(\frac{1}{2}(F1_{\mathrm{trig}} + F1_{\mathrm{arg}})\) |
| Product-F1 | \(F1_{\mathrm{trig}} \times F1_{\mathrm{arg}}\) |

Two stabilizers carry the ablations. A teacher-force threshold sends a sample back to gold supervision when greedy F1 is below \(\tau\). Advantage clipping sets a floor \(A_{\mathrm{clip}} = \max(A, A_{\min})\). On LLaMa-7B ACE05, removing teacher-force dropped Argument-F1 from `42.34` to `27.25`; removing advantage clipping dropped it from `42.34` to `39.68`. Product-F1 was the reward EventRL most often preferred. Held-in average of trigger and argument F1 for LLaMa-7B rose from SFT `56.03` to Product-F1 `60.72`. Those are ACE05 generative-LLM figures.

EventRL's diagnosis of SFT is the part that transfers. A wrong event type or a wrong argument role can differ from gold by a small token change, so NLL barely moves, while the decoded structure is wrong and every argument hanging off that trigger is lost. The paper uses the evaluation metric as the reward because event extraction already has one. A learned reward model is left unused.

## 2. What this fork trains and what it scores

### 2.1 Training path

The boundary head proposes sparse start/end pairs, scores them, and trains `candidate_pair_loss` on those logits. Event records add `_record_loss`: instance / trigger terms and role-field BCE (`_list_field_bce`). Gold injection writes gold spans into the training pool:

```781:781:gliner2/models/boundary/model.py
                gold_injection_prob=injection if self.training else 0.0,
```

CASIE fine-tunes from `whr778/gliner2-eb23a` anneal injection from `0.75` to `0.25` and select on `eval_event_argument_strict_micro_f1`. Eval forces injection off. The dry-run recall probe does the same:

```2185:2188:gliner2/training/trainer.py
                outputs = self.model(
                    batch,
                    gold_injection_prob=0.0,
                    collect_diagnostics=True,
                )
```

So the pool the loss sees during training is richer than the pool decode sees at eval, until the anneal finishes, and even then CASIE still injects at `0.25`.

### 2.2 Decode path

Natural-mode event decode keeps a trigger instance when its detached probability clears the anchor gate:

```1906:1911:gliner2/models/boundary/records.py
    obj_prob = torch.sigmoid(group.object_logits.detach() / temperature).tolist()
    select_thr = object_threshold if group.spec.mode == "anchorless" else anchor_threshold
    order = sorted(range(ni), key=lambda i: (-obj_prob[i], i))
    selected_instances = [
        inst for inst in order if obj_prob[inst] >= select_thr
    ]
```

Roles are then assigned, exclusive fields are allocated, and optional coreference merge runs. Strict argument match requires the trigger link:

```41:43:gliner2/training/eval_metrics.py
* **Event arguments** — strict ``(event_type, role, entity, trigger_key)``, where
  ``trigger_key`` is the mention's ``triggers`` sorted into a tuple; relaxed =
  ``(event_type, role)`` exact + entity overlap, dropping the trigger link.
```

Training never calls this decode. The loss is a function of logits. The metric is a function of the decoded set.

### 2.3 Measured gaps the outcome term would see

These are earlier measurements on this line. They are the reason a decode-level reward is even a candidate.

| measurement | value | source |
|---|---|---|
| gold role candidates reachable, `eb22e` epoch 1, injection off | `38.3%` (`28.8%` not in pool, `32.9%` trigger missing) | [[TODO]] row 49, `probe_role_candidates.py` |
| same probe, scheduled injection `0.9559` | `97.1%` candidates present, median gold role P `0.0155` | same |
| CASIE 64-doc overfit ceiling before `eb22g` | argument strict micro-F1 near `0.25`, proposal-limited | [[EXPERIMENT_CATALOG]] `overfit-events-eb22e` |
| full-menu CASIE article, threshold `0.3`, `p5link-junc_w03` | 320-type menu fired 225 types, 773 instances | [[TODO]] row 23, one document |
| single-run floor, event strict micro-F1 | `±0.02` | event configs and [[TODO]] |

Injection-on candidate presence and injection-off decoded F1 already disagree. That is the train/eval gap in this architecture: gold injection and BCE can look healthy while the production decode cannot reach the gold trigger.

## 3. Mapping EventRL onto this encoder

The policy here is the discrete decode, after one encoder forward:

1. Which starts and ends enter the top-k proposal.
2. Which candidate pairs survive the pair threshold.
3. Which triggers seed instances.
4. Which arguments attach to which instance.
5. Whether coreferent triggers merge.

EventRL's token policy, Python-dataclass outputs, code-pretrained LLaMa, and few-shot GPT-4 setup belong to a generative LLM. The transferable pieces are the reward, the self-critical baseline, the teacher-force fallback, and the rule that SFT stays in the mix.

Gold injection is already teacher forcing for the candidate pool. A decode-level teacher-force threshold is the missing analogue: when greedy document F1 is below a validation-picked \(\tau\), skip the RL update and take the BCE step.

## 4. Candidate techniques

Ranked by fit to this architecture. Each one is a possible future experiment. None is approved to run.

### 4.1 Self-critical training on decoded event F1

Keep the encoder forward. Decode twice: production greedy decode, and a stochastic decode (temperature on the keep/drop Bernoulli, or Gumbel noise on pair logits). Reward the sample with document-level strict F1. Advantage is \(R_{\mathrm{sample}} - R_{\mathrm{greedy}}\). Mix the policy-gradient term with the existing BCE so the run remains an SFT continuation.

This is the first RL arm, because it optimizes the metric the trainer already selects on.

### 4.2 EventRL rewards, rewritten for this decode

Use the same match rules as `eval_metrics`. Candidate rewards:

| reward | formula | why it matches this fork |
|---|---|---|
| Argument-F1 | document strict `event_argument` F1 | the CASIE / WikiEvents selection metric |
| Average-F1 | mean of trigger F1 and argument F1 | argument-only reward can ignore missed triggers |
| Product-F1 | trigger F1 \(\times\) argument F1 | a missed trigger zeros the arguments that hang off it |
| Cluster argument-F1 | `event_cluster_argument` | use when coref merge is on |

Report trigger, argument, entity, and classification beside the reward. Entity and event score levels have moved in opposite phase on this line ([[TODO]] row 41). Classification has collapsed under untargeted interventions ([[TODO]] row 3).

Document F1 needs the empty-document convention in the metrics table, fixed before the first run. Corpus micro-F1 remains the eval headline. The reward is per document because the RL update is per document.

### 4.3 Minimum-risk training

Sample \(K\) decodes, weight them by their probability under the keep/drop policy, and minimize expected \(1 - F1\). This is the structured-prediction cousin of EventRL and is usually stabler than single-sample REINFORCE. It is the second arm if SCST is noisy on sparse event documents.

### 4.4 GRPO-style group sampling

The expensive step is the encoder. After one forward, sample a group of decodes, score each with F1, and normalize advantages inside the group. Decode is cheap relative to mmBERT. The group mean is a within-document baseline and needs no learned value head.

### 4.5 Process rewards along the actual pipeline

EventRL cites process supervision and then uses only the final F1. This fork has measurable intermediate outcomes:

1. Proposal: injection-off gold hit rate for triggers and arguments.
2. Trigger decode: strict trigger F1.
3. Binding: strict argument F1 given the decoded trigger.
4. Menu: absent-type firing count under the production menu.

A missed proposal cannot be repaired by role BCE. Rewarding reachability is the RL form of the injection-off ceiling already measured.

### 4.6 Policy gradient on the proposal

`start_top_k`, `end_top_k`, and `candidate_budget` are discrete. Gold injection hides misses during training and is off at eval. Treat "keep this start/end in the top-k" as an action, reward gold coverage or downstream F1, and leave pair scoring on BCE. This waits until a decode-F1 arm has shown that the gap is real on the chosen checkpoint.

### 4.7 Constrained reward for menu over-fire

EventRL's two error types were undefined event types and structure mismatch. The analogue here is full-menu over-fire ([[TODO]] row 23) and wrong-trigger binding. Maximize gold-menu argument F1 subject to a cap on absent-type firings, or add a negative reward for firing a type that is not in the document gold. Dose-20 negatives already attack this with BCE. A decode-level constraint attacks the operating point the viewer actually runs.

### 4.8 Stabilizers

Include these in the first RL arm:

- Teacher-force fallback when greedy document F1 is below \(\tau\), with \(\tau\) picked on validation.
- Advantage clip.
- BCE mix, or a KL anchor to the SFT checkpoint, so event RL cannot walk entity F1 off.

EventRL's ablations lost a large amount of argument F1 without teacher-force and without clipping.

### 4.9 DPO on decoded structures

Preference pairs are easy to build: gold decode \(\succ\) greedy decode \(\succ\) a worse sample, ranked by strict F1. DPO needs \(\log \pi(\mathrm{decode} \mid \mathrm{doc})\). Today the model has candidate logits, not a normalized probability over full event records. SCST and MRT can use the Bernoulli keep probabilities already implied by the logits. DPO waits on that likelihood.

## 5. Control that is not RL

Soft-F1, or a differentiable decode (Gumbel-softmax / straight-through on the keep decisions), is the control for any outcome-supervision arm. If soft-F1 already closes the train/eval gap, REINFORCE is extra variance for the same objective.

A continued-SFT arm on the same data, schedule, and warm start is the other control. An RL win over a missing SFT continuation is uninterpretable.

## 6. First measurement, before any RL step

On a frozen `eb23a` event fine-tune, same validation documents, injection off:

- candidate / record BCE
- proposal hit rate for gold triggers and gold arguments
- greedy decoded `event_trigger` strict micro-F1
- greedy decoded `event_argument` strict micro-F1
- entity strict micro-F1
- full-menu absent-type firing count, if the production menu is in scope

If decoded F1 already tracks the loss, outcome RL has little to add. If the loss is low while decoded F1 stalls, or while proposal hit rate stays near the `38.3%` injection-off figure, the EventRL diagnosis holds here.

This measurement can run locally. It does not need a new training objective.

## 7. Experiment order, if the gap is real

One change at a time. One corpus first: CASIE or WikiEvents. Warm start from the current event checkpoint. Same data, same eval, same test set as the control.

1. Control: continue SFT.
2. Soft-F1 auxiliary, same data and schedule.
3. SCST with Product-F1, teacher-force fallback, advantage clip, BCE mix.
4. Only if (3) moves argument strict micro-F1 past the `±0.02` floor and (1)–(2) do not: MRT or GRPO as a stability follow-up, then proposal-level REINFORCE or the menu constraint as separate arms.

Pick on validation. Score the blind test once. Quote the `±0.02` strict micro-F1 floor beside any delta. Report entity and classification beside the event heads.

## 8. Gates

**A gate must be able to fail.** If the RL term is wired and never applied, the run must say so. A treatment flag in the config is not that proof.

**Prove the treatment applied, from inside the run.** One deterministic line per arm, after logging exists:

- mean \(R_{\mathrm{sample}} - R_{\mathrm{greedy}}\)
- fraction of steps that took the RL update
- fraction of steps that took the teacher-force fallback
- injection-off gold hit rate
- mean document reward

A once-only flag captured before the first decode is a gate that cannot fail.

**Pair every form gate with a correctness companion.** Counting RL steps is the form gate. Decoded strict argument F1, with entity F1 beside it, is the correctness companion. A reward that cannot go down when decode gets worse is not a gate.

**No arm without a control.** Continued SFT is the control. Soft-F1 is the non-RL outcome control. Two RL arms that both keep gold injection at `1.0` train the same pool and cannot be read as a decode-F1 result.

**A delta is not a result without a noise floor.** Quote `±0.02` strict micro-F1 beside any event delta. Relations, if they move, carry the `±0.041` floor.

**Pick on validation, score the blind test once.** Reward choice, \(\tau\), clip, and decode temperature are validation decisions.

**Never compare across a changed test set.** An RL score on a rebuilt CASIE split is a new measurement.

## 9. What stays out of the first experiment

Token-level PPO, a learned reward model, RLHF, and code-data pretraining stay out. Gold F1 is already the metric.

A from-scratch base run stays out. The first RL arm is a continuation of an event SFT checkpoint.

Forecasting stays a separate open item ([[EVENT_FORECASTING]], [[TODO]] row 51). Outcome RL here scores extraction of described events.

Relation and classification rewards stay out of the first arm. Those heads have their own open failures, and mixing them into the first reward would confound the event readout.

## 10. Open decisions

1. First corpus: CASIE (5 event types, small menu) or WikiEvents (48 event types, closer to the over-fire problem).
2. Reward: Product-F1 as the EventRL default, or Argument-F1 because that is the selection metric. Pick on validation.
3. Stochastic decode: temperature on keep/drop, or Gumbel on pair logits. Trace both on a few real documents before training.
4. Whether the first reward uses the gold menu or the production model schema. Gold-menu F1 matches current fine-tune selection. Model-schema firing count is the over-fire companion.
5. Whether cluster argument F1 replaces instance argument F1 when coref merge is on. Record which decode ran.

## 11. Trace notes, 2026-12-23

Read from the current tree, not from a new training run:

- Training injects gold spans; eval sets `gold_injection_prob=0.0`.
- `decode_group` detaches object logits before the threshold.
- CASIE `casie-eb23a.yaml` selects on `eval_event_argument_strict_micro_f1`, injection `0.75 -> 0.25`.
- Strict argument match includes `trigger_key`.
- No RL trainer, reward, or decode sampler exists in `gliner2/`.

No RL arm was scored in this trace. The injection-off reachability figures above are the reason the first measurement in §6 is worth running.
