# English presentation script, version 19

This 14-slide draft introduces Cartpole and Reacher, state-based world models under physical change, and MAML on slides 2-4. The conclusion connects the demonstrated gains, their conditions, and evaluation at the intended prediction horizon. Timing remains provisional.

Complete notes and source attribution are preserved in `speaker_notes_v19.json` and the PowerPoint. Slides 8 and 11 contain the full result tables. The closing notes retain question preparation.

## Slide 1: Few-Shot Dynamics Adaptation for State-Based World Models with MAML

Hello everyone. We are Zeqi Li, Shengnan Cai, and Zhaotan Lin. Our project asks whether a world model can adapt when the physical environment changes, using only a small set of new observations. We study MAML and identify the conditions where it improves prediction over ordinary pretraining and fine-tuning.

Delivery cue: Introduce the team and the research question.

## Slide 2: Cartpole and Reacher

These are the two control benchmarks used in our study. Cartpole moves a cart along a track to swing up and balance a pole. Reacher rotates a two-joint arm to reach a target. The pictures are direct renders from our simulators. Both environments have measurable physical states, such as positions, angles, and velocities, and actions that change their motion. Our experiments use the observed transitions to study motion prediction. Before deciding how to move, an agent can benefit from predicting what an action will do. This leads to the idea of a world model.

Delivery cue: Identify the moving cart and pole, then the arm and target. Explain the benchmark goals and close with the motion-prediction question.

## Slide 3: World Models in Changing Environments

A state-based world model learns how physical states change in response to actions. Its dynamics model predicts the next state from the current state and action. This published network illustrates that mapping directly. The inputs on the left include physical measurements, such as joint angles and velocities, together with an action. The network predicts a change, which is added to the current observation to produce the next-state prediction on the right. Repeating predictions produces a future trajectory that can support planning and control. Now imagine that a motor becomes weaker or damping increases. The same action can produce different motion, reducing the accuracy of the learned predictor. We ask whether twenty or one hundred new motion examples can help it adapt. Each example records a state, an action, and the resulting next state. Ordinary pretraining can be fine-tuned on these examples. MAML instead trains the starting parameters specifically for rapid adaptation.

Delivery cue: Read the original diagram from physical measurements and action on the left to the predicted observation on the right. Explain that this is a published example of the prediction mapping. Connect changed physics to the small-data adaptation question, then introduce MAML on the next page.

## Slide 4: MAML: Model-Agnostic Meta-Learning

MAML stands for Model-Agnostic Meta-Learning. We use it to train the starting parameters of our dynamics predictor for rapid adaptation. This is Figure One from the original MAML paper. Theta is the shared starting point. The starred points illustrate task-specific optima, and the gradient symbols show directions for changing the parameters. In the inner loop, each physical configuration adapts its own copy of the shared model using support transitions. In the outer loop, separate query transitions from that configuration measure prediction after adaptation. We differentiate through the inner updates to improve the common starting point. Ordinary pretraining directly fits pooled source data. MAML instead optimizes prediction after adaptation. Both methods later adapt using the same target support data. We first check this learning behavior on sine regression.

Delivery cue: Connect the previous page's predictor to theta. Explain task copies and query-based updates using the original figure, then introduce the paired sine-regression example.

## Slide 5: Few-shot adaptation on one unseen function

Here is a concrete example from our existing sine-regression experiment. Both panels show the same previously unseen function and the same five labeled support points, marked in purple. The dashed curve is the true function. Blue shows the prediction before adaptation; orange shows it after five gradient updates. MAML is on the left, and pretraining is on the right. After adaptation, MAML’s curve follows the true function more closely. The next slide shows whether this holds across many test functions.

Delivery cue: Read the shared color key before comparing the paired original panels. Distinguish the five support points from the independent query points used for the aggregate evaluation.

## Slide 6: MAML vs. Fine-Tuning on Sine Curves

Each task is a sine function with a different amplitude and phase. We give the model only 5, 10, or 20 labeled points and test it on 600 unseen functions.
With the same source-label budget, MAML achieves lower error than pretraining and fine-tuning at all three support sizes. After five updates, the reductions are 74.8%, 86.8%, and 93.1%, respectively.

Delivery cue: Define each sine task and K before reading the curves. Match the three displayed reductions to the three panels at update five.

## Slide 7: Cartpole Results with 100 Adaptation Transitions

We now test Cartpole using 100 new transitions. Both methods use the same model, data, and source-sampling budget.
Single and combination tasks change one or both parameters within the training range. Out-of-range tasks go beyond that range.
We measure prediction error at step 100. The left panel shows the mean, and the right shows p95. Lower is better.
MAML wins on both metrics only for combination tasks, reducing mean error by 24.85% and p95 by 8.79%.

Delivery cue: Introduce the physical-data split and matched comparison, then define H100 before reading the original mean and p95 panels.

## Slide 8: Cartpole Results with 20 and 100 Transitions

With 20 samples, fine-tuning performs better in all groups, on both mean and p95. This shows that training for fast adaptation does not guarantee better performance with very limited data.
With 100 samples, MAML improves and beats fine-tuning on both metrics for combination tasks. Its advantage therefore depends on both the support size and the type of parameter change.
For out-of-range tasks, MAML has slightly lower mean error but higher p95, so the average improvement comes with worse tail performance.

Delivery cue: Start with the reading key, distinguish p95 from seed standard deviation, and then anchor the comparison on the highlighted K=100 combination row.

## Slide 9: Reacher with 300 vs. 1,500 Source Updates

We compare source-training budgets of three hundred and fifteen hundred updates for both Reacher methods, holding the data, model, and loss fixed. Each budget selects its best checkpoint using validation tasks. In this original paper figure, colors identify the training seeds. The dotted vertical line marks the old three-hundred-update limit. Filled dots show the validation-selected checkpoints within the extended budget; they occur before the end of training. The plotted curves use the inherited validation criterion before adaptation retuning. The statement below the graph reports a separate fresh-test comparison. For out-of-range tasks with one hundred adaptation transitions, MAML mean error falls from zero point five six eight to zero point two six nine, a fifty-two point seven percent reduction relative to its own three-hundred-budget model. Across all three task groups and both support budgets, the mean-error reduction ranges from forty-seven point four to sixty-six point two percent. This establishes the benefit available from a larger training budget together with checkpoint selection.

Delivery cue: Explain the dotted limit and selected dots before discussing the test result. Explicitly compare extended-budget MAML with its own 300-update-budget arm.

## Slide 10: Reacher: MAML vs. Fine-Tuning on Out-of-Range Tasks

These original manuscript curves show out-of-range Reacher tasks, using models selected within the fifteen-hundred-update source budget. K counts target transition labels: twenty in the left panel and one hundred in the right. Blue is MAML and orange is pooled pretraining. Dashed lines are frozen predictors with no target updates; solid lines are adapted predictors. Compare dashed and solid lines of the same color to see adaptation gains. Compare the two solid lines to judge MAML against ordinary fine-tuning. At twenty labels, fine-tuning has lower hundred-step mean error. At one hundred, MAML reaches about zero point two six nine versus zero point three zero one, a ten point six eight percent reduction. All three seed averages and all three collection averages favor MAML at this endpoint. The next table gives every task group and the tail errors.

Delivery cue: Identify the two panels, colors, and line styles. Separate within-method adaptation gains from the comparison between adapted methods. Read the hundred-step endpoints.

## Slide 11: Reacher: Full Comparison Across Task Groups

This table completes the Reacher comparison for validation-selected models from the extended source budget. Every value is a step-one-hundred normalized prediction error, so lower is better. K is the number of target labels, FT is pretraining plus fine-tuning, and p95 measures the episode-error tail. The plus-or-minus terms are standard deviations across three trained seeds after averaging three collections; they are not confidence intervals. The highlighted final row locates MAML's competitive mean advantage: out-of-range tasks with one hundred labels. Mean error is ten point six eight percent lower than fine-tuning. The p95 average is two point four nine percent lower, with mixed agreement across seeds and collections. Fine-tuning leads in the other five rows. Together with the curves, the full table shows how the benefit depends on target support size and task variation.

Delivery cue: Read the metric key, then compare the highlighted final row. Distinguish the episode-tail statistic from the seed standard deviation and the stronger mean result from the smaller tail difference.

## Slide 12: One-Step and 100-Step Predictions Favor Different Models

This comparison shows why prediction horizon matters for a world model. The setting is Reacher with out-of-range physical parameters and twenty target transitions, using models selected within the fifteen-hundred-update source budget. One-step prediction starts from the true current state. A recursive rollout feeds each predicted state into the next prediction. Both rows report normalized mean squared error, so lower is better. The final column compares MAML with ordinary pretraining plus fine-tuning. MAML has twenty-two point one three percent lower one-step error, but forty-nine point four zero percent higher hundred-step error. The method ranking therefore changes with the prediction horizon. The practical lesson is to evaluate adaptation at the horizon for which the world model will be used, alongside average and tail errors.

Delivery cue: Compare the two testing protocols and point to the lower error in each row. Then advance to the conclusion to connect the demonstrated gains, their conditions, and the evaluation lesson for world models.

## Slide 13: Conclusion

Our experiments show that MAML can learn useful initial parameters for few-shot adaptation. Sine regression confirms gains at all three tested support sizes. In the physical benchmarks, we identify two clear gains with one hundred support transitions: twenty-four point eight five percent lower hundred-step mean error for combined Cartpole changes, and ten point six eight percent lower error for out-of-range Reacher tasks after extended training. These benefits depend on the task variation, support size, and source training. With twenty transitions, ordinary fine-tuning has lower hundred-step mean error in both final physical benchmarks. For world models, the practical lesson is to evaluate adaptation at the prediction horizon the application needs, and to report both average and tail errors. This connects useful few-shot learning to the quality of the future trajectories a world model predicts.

Delivery cue: Start with the sine-regression positive control. Read the two relative improvements and their 100-transition condition. Briefly state the 20-transition boundary, then close on prediction horizon and mean/tail evaluation for world models.

## Slide 14: Thank you / Questions

Thank you. We welcome your questions.

Delivery cue: Leave this slide on screen for questions. Slides 8 and 11 contain the complete results.
