# Few-Shot Dynamics Adaptation for State-Based World Models with MAML

## English presentation script

Nine minutes of presentation, followed by one minute of questions.

The script contains approximately 1044 spoken words. The time allocations are rehearsal targets, not measured delivery times. Aim for a clear pace with short pauses for the charts. If rehearsal runs long, shorten explanations rather than rushing the results.

Slides 1-10 form the talk. Slide 11 remains on screen for questions. Slides 12-14 are backup material and are outside the nine-minute talk.

The script uses a single-presenter voice. The team may assign sections without implying individual research contributions.

| Slide | Topic | Window | Duration |
| --- | --- | --- | --- |
| 1 | Few-Shot Dynamics Adaptation for State-Based World Models with MAML | 0:00-0:25 | 25 s |
| 2 | World-model adaptation under physical change | 0:25-1:20 | 55 s |
| 3 | Learning an initialization for adaptation | 1:20-2:25 | 65 s |
| 4 | Paired evaluation on unseen dynamics | 2:25-3:20 | 55 s |
| 5 | Sine regression confirms useful few-shot adaptation | 3:20-4:15 | 55 s |
| 6 | Cartpole gains emerge with 100 support transitions | 4:15-5:20 | 65 s |
| 7 | More source training substantially improves Reacher | 5:20-6:20 | 60 s |
| 8 | Reacher extrapolation favors MAML at K=100 | 6:20-7:25 | 65 s |
| 9 | Local accuracy and rollout quality can disagree | 7:25-8:25 | 60 s |
| 10 | When MAML helps world-model prediction | 8:25-9:00 | 35 s |
| 11 | Questions | 9:00-10:00 | 60 s |

## Slide 1: Few-Shot Dynamics Adaptation for State-Based World Models with MAML

**Timing:** 0:00-0:25 (25 seconds)

Hello everyone. We are Zeqi Li, Shengnan Cai, and Zhaotan Lin. Our project asks whether a world model can adapt when the physical environment changes, using only a small set of new observations. We study MAML and identify the conditions where it improves prediction over ordinary pretraining and fine-tuning.

**Delivery cue:** Introduce the team, then pause on the research question.

## Slide 2: World-model adaptation under physical change

**Timing:** 0:25-1:20 (55 seconds)

A world model predicts how an environment evolves under actions. Our model takes an observed state and an action, predicts the next state, and feeds that prediction back to generate a longer trajectory. When motor strength or damping changes, the old model can become inaccurate. We ask whether a few labeled transitions from the new environment can restore useful predictions. We use two established DeepMind Control Suite environments. In Cartpole, we vary actuator gain and damping. In Reacher, we vary the two joint actuator gains. The model never receives these physical parameters. This isolates the dynamics component of a state-based world model, with prediction quality as our application objective.

**Delivery cue:** Explain recursive prediction before naming the two environments.

## Slide 3: Learning an initialization for adaptation

**Timing:** 1:20-2:25 (65 seconds)

MAML stands for model-agnostic meta-learning. It learns an initialization that performs well after a small number of gradient updates. For each source task, an inner loop updates the model using support data. An outer loop evaluates that updated model on separate query data and improves the shared initialization. We implement the exact second-order gradient through the inner updates. Our main baseline uses the same neural network, but pretrains it directly on pooled source transitions. At test time, both methods adapt using exactly the same support samples. We also evaluate each model with zero updates. Those frozen controls tell us whether adaptation helps, while ordinary fine-tuning tells us whether meta-training adds value. The application follows prior work on meta-learned dynamics adaptation, with our contribution centered on controlled prediction experiments.

**Delivery cue:** Contrast the training objectives, then distinguish the two comparisons.

## Slide 4: Paired evaluation on unseen dynamics

**Timing:** 2:25-3:20 (55 seconds)

We separate source training, validation, and final testing. Validation alone selects checkpoints, adaptation learning rates, and update counts. The final dynamics studies use three trained seeds and three independently collected batches of support and query trajectories. Every method sees the same target data, and support and query episodes are separate. We test single-parameter changes, new combinations within the source ranges, and changes outside those ranges. The support budget K is twenty or one hundred transition labels. We measure both one-step prediction and the error at step one hundred of a recursive rollout. We also report the ninety-fifth percentile to track large errors. Final comparisons match the full source-sampling budgets.

**Delivery cue:** Define K and H100 explicitly. Leave implementation details for questions.

## Slide 5: Sine regression confirms useful few-shot adaptation

**Timing:** 3:20-4:15 (55 seconds)

Before interpreting the physical tasks, we checked that our shared MAML implementation could learn to adapt. We used the original paper's sine-regression task family, with new amplitudes and phases at test time. Both methods receive the same source-label budget. After five validation-tuned updates, MAML reduces test error by about seventy-five percent with five samples, eighty-seven percent with ten, and ninety-three percent with twenty. Every training seed favors MAML at every support size. Before adaptation, the two models have almost identical errors. The advantage therefore emerges through adaptation. This gives us a positive control for the implementation and a clear starting point for asking whether that benefit carries over to recursive physical prediction.

**Delivery cue:** Point to the three support sizes and emphasize similar frozen errors.

## Slide 6: Cartpole gains emerge with 100 support transitions

**Timing:** 4:15-5:20 (65 seconds)

Our final Cartpole comparison addresses a fairness issue in the earlier baseline. We increase ordinary pretraining's source draws to match MAML's full budget, while keeping the dataset, architecture, loss, and available update count fixed. This chart shows combination tasks, where both physical parameters change within their source ranges. With twenty support transitions, fine-tuning has the lower hundred-step error. With one hundred, MAML has the lower error: its mean improves by twenty-four point eight five percent, and its ninety-fifth percentile improves by eight point seven nine percent. All three seed averages agree on these improvements. Across independently collected trajectories, agreement is weaker, and extreme errors can still be larger. The supported result is a conditional benefit for adapting to combinations with more support data.

**Delivery cue:** Compare K=20 first, then explain the K=100 mean and p95 improvements.

## Slide 7: More source training substantially improves Reacher

**Timing:** 5:20-6:20 (60 seconds)

In Reacher, the initial three-hundred-update experiment favored ordinary fine-tuning. We therefore tested whether the training budget limited MAML. Both methods continued to fifteen hundred available updates, using the same data, model, and loss. We preserved the checkpoint-selection rule and evaluated fresh test trajectories. MAML's hundred-step mean error falls by forty-seven to sixty-six percent across all task groups and both support budgets. Mean and tail metrics improve in every paired seed and collection cell. Ordinary fine-tuning also improves, but less in mean error. An important detail is that validation selects checkpoints before the final iteration. The experiment measures the benefit of a larger training budget with checkpoint selection, rather than assuming that the last weights are best.

**Delivery cue:** Keep the comparison explicit: extended-budget MAML versus short-budget MAML.

## Slide 8: Reacher extrapolation favors MAML at K=100

**Timing:** 6:20-7:25 (65 seconds)

We can now compare the methods under the extended budget. This chart shows new physical configurations outside the source parameter range. At twenty support transitions, ordinary fine-tuning still performs better. At one hundred, MAML reduces mean hundred-step error from about zero point three zero one to zero point two six nine, a ten point six eight percent improvement. All three training-seed averages and all three collection averages favor MAML, as do eight of the nine paired cells. Adaptation also cuts MAML's error by sixty-one percent relative to its own frozen model. The tail advantage over fine-tuning is smaller and less consistent. Within the source parameter ranges, fine-tuning still leads. This identifies a concrete setting where meta-learned adaptation improves extrapolative prediction.

**Delivery cue:** Distinguish the competitive 10.68% gain from the 61.29% gain over frozen MAML.

## Slide 9: Local accuracy and rollout quality can disagree

**Timing:** 7:25-8:25 (60 seconds)

The connection to world models becomes especially important when we compare prediction horizons. In Reacher, MAML has lower one-step error across the evaluated groups and support budgets. Yet at twenty support transitions on out-of-range tasks, its one-step error is twenty-two percent lower than fine-tuning, while its hundred-step error is forty-nine percent higher. In a recursive rollout, the model feeds its own predicted state into the next step. Small local errors can change future inputs, so a better one-step score does not guarantee a better long trajectory. Our experiments establish this ranking change, while its exact mechanism remains open. The practical implication is to evaluate adaptation at the intended prediction horizon and to inspect both average and tail behavior.

**Delivery cue:** The chart normalizes each metric to fine-tuning=100. Pause on the ranking reversal.

## Slide 10: When MAML helps world-model prediction

**Timing:** 8:25-9:00 (35 seconds)

Our study confirms useful few-shot adaptation and identifies two settings where MAML improves hundred-step prediction: Cartpole combinations and Reacher extrapolation, both with one hundred support transitions. Ordinary fine-tuning remains stronger with twenty. Support size, source training, and prediction horizon shape the value of adaptation. Our paired comparisons provide a framework for evaluating these conditions. Thank you. We welcome your questions.

**Delivery cue:** Finish the final sentence by 9:00 and switch to the questions slide.

## Questions: 9:00-10:00

Keep each answer to about 20-30 seconds. Use the backup tables only when they directly answer a question. See [the Q&A preparation](qa_notes.md) for suggested answers.
