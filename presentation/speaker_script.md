# Few-Shot Dynamics Adaptation for State-Based World Models with MAML

## English presentation script

Nine minutes of presentation, followed by one minute of questions.

The script contains approximately 1086 spoken words. The time allocations are rehearsal targets, not measured delivery times. Aim for a clear pace with short pauses for the charts. If rehearsal runs long, shorten explanations rather than rushing the results.

Slides 1-10 present the main narrative. Slides 11-13 provide a quick review of the complete results and research context, with ten seconds allocated to each. Slide 14 is the final Thank you / Questions screen. All thirteen content slides fit within the nine-minute talk.

The script uses a single-presenter voice. The team may assign sections without implying individual research contributions.

| Slide | Topic | Window | Duration |
| --- | --- | --- | --- |
| 1 | Few-Shot Dynamics Adaptation for State-Based World Models with MAML | 0:00-0:20 | 20 s |
| 2 | World-model adaptation under physical change | 0:20-1:10 | 50 s |
| 3 | Learning an initialization for adaptation | 1:10-2:10 | 60 s |
| 4 | Paired evaluation on unseen dynamics | 2:10-3:00 | 50 s |
| 5 | Sine regression: few-shot adaptation | 3:00-3:50 | 50 s |
| 6 | Cartpole: adaptation under matched source exposure | 3:50-4:55 | 65 s |
| 7 | Reacher: training budget and checkpoint selection | 4:55-5:55 | 60 s |
| 8 | Reacher: adaptation and recursive prediction | 5:55-7:00 | 65 s |
| 9 | Local accuracy and rollout quality can disagree | 7:00-7:55 | 55 s |
| 10 | When MAML helps world-model prediction | 7:55-8:30 | 35 s |
| 11 | Cartpole: complete final comparisons | 8:30-8:40 | 10 s |
| 12 | Reacher: complete final comparisons | 8:40-8:50 | 10 s |
| 13 | Research context and evaluation scope | 8:50-9:00 | 10 s |
| 14 | Thank you / Questions | 9:00-10:00 | 60 s |

## Slide 1: Few-Shot Dynamics Adaptation for State-Based World Models with MAML

**Timing:** 0:00-0:20 (20 seconds)

Hello everyone. We are Zeqi Li, Shengnan Cai, and Zhaotan Lin. Our project asks whether a world model can adapt when the physical environment changes, using only a small set of new observations. We study MAML and identify the conditions where it improves prediction over ordinary pretraining and fine-tuning.

**Delivery cue:** Introduce the team, then pause on the research question.

## Slide 2: World-model adaptation under physical change

**Timing:** 0:20-1:10 (50 seconds)

A world model predicts how an environment evolves under actions. Our model takes an observed state and an action, predicts the next state, and feeds that prediction back to generate a longer trajectory. When motor strength or damping changes, the old model can become inaccurate. We ask whether a few labeled transitions from the new environment can restore useful predictions. We use two established DeepMind Control Suite environments. In Cartpole, we vary actuator gain and damping. In Reacher, we vary the two joint actuator gains. The model never receives these physical parameters. This isolates the dynamics component of a state-based world model, with prediction quality as our application objective.

**Delivery cue:** Explain recursive prediction before naming the two environments.

## Slide 3: Learning an initialization for adaptation

**Timing:** 1:10-2:10 (60 seconds)

MAML stands for model-agnostic meta-learning. It learns an initialization that performs well after a small number of gradient updates. For each source task, an inner loop updates the model using support data. An outer loop evaluates that updated model on separate query data and improves the shared initialization. We implement the exact second-order gradient through the inner updates. Our main baseline uses the same neural network, but pretrains it directly on pooled source transitions. At test time, both methods adapt using exactly the same support samples. We also evaluate each model with zero updates. Those frozen controls tell us whether adaptation helps, while ordinary fine-tuning tells us whether meta-training adds value. The application follows prior work on meta-learned dynamics adaptation, with our contribution centered on controlled prediction experiments.

**Delivery cue:** Contrast the training objectives, then distinguish the two comparisons.

## Slide 4: Paired evaluation on unseen dynamics

**Timing:** 2:10-3:00 (50 seconds)

We separate source training, validation, and final testing. Validation alone selects checkpoints, adaptation learning rates, and update counts. The final dynamics studies use three trained seeds and three independently collected batches of support and query trajectories. Every method sees the same target data, and support and query episodes are separate. We test single-parameter changes, new combinations within the source ranges, and changes outside those ranges. The support budget K is twenty or one hundred transition labels. We measure both one-step prediction and the error at step one hundred of a recursive rollout. We also report the ninety-fifth percentile to track large errors. Final comparisons match the full source-sampling budgets.

**Delivery cue:** Define K and H100 explicitly. Leave implementation details for questions.

## Slide 5: Sine regression: few-shot adaptation

**Timing:** 3:00-3:50 (50 seconds)

Before interpreting the physical tasks, we checked that our shared MAML implementation could learn to adapt. We used the original paper's sine-regression task family, with new amplitudes and phases at test time. These curves show test error after each support update. Shaded bands show variation across the three training seeds. Both methods receive the same source-label budget. After five validation-tuned updates, MAML reduces test error by about seventy-five percent with five samples, eighty-seven percent with ten, and ninety-three percent with twenty. Every seed favors MAML at each support size. The advantage emerges through adaptation, giving us a positive control before we move to physical prediction.

**Delivery cue:** Follow the blue adaptation curves across the three panels. Compare endpoints at update 5.

## Slide 6: Cartpole: adaptation under matched source exposure

**Timing:** 3:50-4:55 (65 seconds)

Our final Cartpole comparison matches ordinary pretraining's full source-draw budget to MAML, while keeping the dataset, architecture, loss, and available update count fixed. These scientific plots show every task group with one hundred support transitions. The left panel reports mean hundred-step error, and the right reports the ninety-fifth percentile. Error bars summarize variation across training seeds. For combination tasks, MAML lowers the mean by twenty-four point eight five percent and p95 by eight point seven nine percent. All three seed averages agree, although agreement across trajectory collections is weaker. Out-of-range tails remain larger, and with twenty support transitions, fine-tuning still leads. The supported benefit concerns adapting to combinations with more support data.

**Delivery cue:** Identify mean versus p95, then point to the combination bars. Keep the out-of-range boundary explicit.

## Slide 7: Reacher: training budget and checkpoint selection

**Timing:** 4:55-5:55 (60 seconds)

The initial Reacher experiment allowed only three hundred source updates. We extended both methods to fifteen hundred while preserving the data, architecture, loss, and checkpoint rule. These are the validation curves from our paper. Each color represents a training seed. The vertical dotted line marks the old budget, and the dots mark the selected checkpoints. Both methods reach their selected checkpoints after the old limit. On fresh test tasks, MAML's hundred-step mean error improves by forty-seven to sixty-six percent across groups and support budgets. Mean and tail metrics improve in every paired seed and collection cell. The final weights are not the best checkpoints, so the result supports a larger training budget together with validation-based selection.

**Delivery cue:** Identify the dotted 300-update line and selected dots. Distinguish the plotted validation curves from the stated fresh-test improvement.

## Slide 8: Reacher: adaptation and recursive prediction

**Timing:** 5:55-7:00 (65 seconds)

These rollout curves come directly from our paper. The left panel uses twenty support transitions, and the right uses one hundred. Dashed lines show frozen models, while solid lines show adapted models. Blue represents MAML and orange represents pooled pretraining. At twenty transitions, ordinary fine-tuning has lower hundred-step error. At one hundred, MAML lowers the endpoint mean from about zero point three zero one to zero point two six nine, a ten point six eight percent improvement. All three seed averages and all three collection averages favor MAML. Adaptation also improves MAML substantially relative to its own frozen predictor. Its p95 advantage over fine-tuning is smaller and less consistent. The competitive benefit therefore depends on the support budget.

**Delivery cue:** Explain the colors and line styles before comparing the endpoints. The curves average the same paired evaluation cells.

## Slide 9: Local accuracy and rollout quality can disagree

**Timing:** 7:00-7:55 (55 seconds)

The connection to world models becomes especially important when we compare prediction horizons. In Reacher, MAML has lower one-step error across the evaluated groups and support budgets. Yet at twenty support transitions on out-of-range tasks, its one-step error is twenty-two percent lower than fine-tuning, while its hundred-step error is forty-nine percent higher. In a recursive rollout, the model feeds its own predicted state into the next step. Small local errors can change future inputs, so a better one-step score does not guarantee a better long trajectory. Our experiments establish this ranking change, while its exact mechanism remains open. The practical implication is to evaluate adaptation at the intended prediction horizon and to inspect both average and tail behavior.

**Delivery cue:** Compare the raw normalized errors in the table. Pause on the ranking reversal between one-step and step-100 prediction.

## Slide 10: When MAML helps world-model prediction

**Timing:** 7:55-8:30 (35 seconds)

Our study confirms useful few-shot adaptation and identifies two settings where MAML improves hundred-step prediction: Cartpole combinations and Reacher extrapolation, both with one hundred support transitions. Ordinary fine-tuning remains stronger with twenty. Support size, source training, and prediction horizon shape the value of adaptation. Our paired comparisons provide a framework for evaluating these conditions. The following tables show the complete comparisons.

**Delivery cue:** Summarize the supported gains, then transition to the complete tables for a brief visual review.

## Slide 11: Cartpole: complete final comparisons

**Timing:** 8:30-8:40 (10 seconds)

These are all final Cartpole comparisons at both support budgets. The combination-task benefit at one hundred transitions appears in both mean and p95.

**Delivery cue:** Show the whole table. Point to the K=100 combination row without reading each number. Allow a brief viewing pause.

## Slide 12: Reacher: complete final comparisons

**Timing:** 8:40-8:50 (10 seconds)

Here are the complete Reacher results. MAML's competitive mean-error gain appears outside the source range with one hundred support transitions.

**Delivery cue:** Point to the final row and allow a brief viewing pause. The full table also shows the other task groups.

## Slide 13: Research context and evaluation scope

**Timing:** 8:50-9:00 (10 seconds)

These studies frame our contribution: adapting observed-state dynamics and evaluating recursive predictions. Thank you. We welcome your questions.

**Delivery cue:** Briefly show the research foundations and scope, then switch to the final Thank you / Questions slide by 9:00.

## Questions: 9:00-10:00

Keep each answer to about 20-30 seconds. Return to the complete comparison tables on slides 11-12 when useful. See [the Q&A preparation](qa_notes.md) for suggested answers.
