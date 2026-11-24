# Few-Shot Dynamics Adaptation for State-Based World Models with MAML

## English presentation script

This explanatory draft prioritizes clarity and complete evidence. Timing will be set after content review.

The script contains approximately 1537 spoken words. Pause at the original MAML figure and result figures so the audience can identify inputs, comparisons, and axes before interpreting the results.

Slides 1-4 introduce the application, MAML with the original paper figure, and the evaluation. Slides 5-11 present the experiments and complete comparisons. Slides 12-13 connect the findings to prior research and conclude. Slide 14 is the final Thank you / Questions screen.

The script uses a single-presenter voice. The team may assign sections without implying individual research contributions.

| Slide | Topic |
| --- | --- |
| 1 | Few-Shot Dynamics Adaptation for State-Based World Models with MAML |
| 2 | Can a world model adapt when the physics changes? |
| 3 | MAML: Model-Agnostic Meta-Learning |
| 4 | Paired evaluation on unseen dynamics |
| 5 | Sine regression: few-shot adaptation |
| 6 | Cartpole: adaptation under matched source exposure |
| 7 | Cartpole: complete final comparisons |
| 8 | Reacher: training budget and checkpoint selection |
| 9 | Reacher: adaptation and recursive prediction |
| 10 | Reacher: final results (1,500-update budget) |
| 11 | Local accuracy and rollout quality can disagree |
| 12 | Research foundations and contribution |
| 13 | When MAML helps world-model prediction |
| 14 | Thank you / Questions |

## Slide 1: Few-Shot Dynamics Adaptation for State-Based World Models with MAML

Hello everyone. We are Zeqi Li, Shengnan Cai, and Zhaotan Lin. Our project asks whether a world model can adapt when the physical environment changes, using only a small set of new observations. We study MAML and identify the conditions where it improves prediction over ordinary pretraining and fine-tuning.

**Delivery cue:** Introduce the team and the research question.

## Slide 2: Can a world model adapt when the physics changes?

A state-based world model predicts the next physical state from the current state and action. Repeating these predictions produces a future trajectory. If motor strength or damping changes, the same action can produce a different motion, and the learned predictor may become inaccurate. Each fixed physical configuration is one task. Cartpole varies actuator gain and damping; Reacher varies its two joint actuator gains. One labeled sample is a state, action, and next-state transition. The physical parameters are never supplied to the model. We ask when MAML improves prediction over ordinary pretraining and fine-tuning using only twenty or one hundred new transition labels.

**Delivery cue:** Follow the four visible sections: world-model prediction, physical change, task definition, and the comparison being tested.

## Slide 3: MAML: Model-Agnostic Meta-Learning

MAML stands for Model-Agnostic Meta-Learning. This is Figure One from the original paper. Theta is the shared initialization. The starred points represent task-specific optima, and the gradient symbols describe how each task's loss changes with the parameters. The dashed paths illustrate task-specific adaptation. The solid meta-learning path improves the shared starting point. In the inner loop, each task uses a copy of the model and updates it on support examples. In the outer loop, separate query examples measure prediction after that adaptation. Their errors improve the shared initialization. This objective distinguishes MAML from ordinary pretraining: MAML optimizes prediction after adaptation, while pretraining optimizes pooled prediction before adaptation. For our dynamics models, tasks are physical configurations and examples are observed transitions.

**Delivery cue:** Use the original figure and symbol key to connect the shared initialization, task optima, and the two loops. Finish with the visible training-objective comparison.

## Slide 4: Paired evaluation on unseen dynamics

We compare MAML with pooled pretraining followed by fine-tuning, abbreviated FT. Both use the same architecture and receive identical target data. Each method also has a frozen control with no target updates. Support data are the twenty or one hundred transitions used for adaptation. Query episodes are separate and used for evaluation. We repeat the comparisons with three trained seeds and three independent trajectory collections. Source tasks train the models. Validation tasks select checkpoints and adaptation settings, and new test tasks evaluate those fixed choices. NMSE means normalized mean squared state error, using scales fitted on source data. Lower is better. H100 is the endpoint error at the hundredth recursive prediction, where previous predictions become later inputs. The mean describes average endpoint quality; p95 is the ninety-fifth percentile of episode endpoint errors.

**Delivery cue:** Define support, query, and frozen before explaining validation selection. Emphasize that H100 is an endpoint metric and p95 describes the episode-error tail.

## Slide 5: Sine regression: few-shot adaptation

Each sine-regression task is a function with its own amplitude and phase. K counts the labeled input-output points available from that new function: five, ten, or twenty. The curves measure mean squared prediction error on six hundred unseen test functions as support updates are applied. MAML and ordinary pretraining receive the same source-label budget. Shaded bands show variation across three trained seeds, and learning rates are selected on separate validation tasks. After five updates, MAML lowers error by seventy-four point eight percent at K equals five, eighty-six point eight percent at ten, and ninety-three point one percent at twenty, relative to pretraining and fine-tuning. All three seeds favor MAML at each support size. This confirms useful few-shot adaptation in the shared implementation before we interpret physical prediction.

**Delivery cue:** Define each sine task and K before reading the curves. Match the three displayed reductions to the three panels at update five.

## Slide 6: Cartpole: adaptation under matched source exposure

This final Cartpole comparison matches the full source-draw budget at nine hundred eighty-four thousand per method and seed, while preserving the dataset, model, loss, and available update count. The plotted target budget is one hundred transition labels. Single tasks change one physical parameter within its source range. Combination tasks change both within their ranges. Out-of-range tasks place at least one beyond its source range. The left panel reports mean hundred-step error and the right reports the ninety-fifth percentile. Error bars show training-seed variation after averaging trajectory collections. On combination tasks, MAML lowers mean error by twenty-four point eight five percent and p95 by eight point seven nine percent relative to matched pretraining and fine-tuning. With twenty labels, fine-tuning leads. With one hundred, out-of-range p95 remains higher for MAML.

**Delivery cue:** Explain the matched exposure and three shift groups. Read the mean and p95 panels together, then identify the supported combination-task gain and the remaining boundaries.

## Slide 7: Cartpole: complete final comparisons

This table contains every final Cartpole task group at both support budgets. All metrics describe normalized error at the hundredth recursive prediction, and lower is better. K is the number of target support labels. FT is ordinary pretraining and fine-tuning with the matched source-draw budget. The mean columns describe average episode error, while p95 describes the episode-error tail. Every plus-minus term is the standard deviation across three trained seeds after averaging the three trajectory collections. It is not a ninety-five percent confidence interval. With twenty labels, fine-tuning leads on mean and p95 in all groups. At one hundred labels, the highlighted combination row favors MAML on both metrics. Out-of-range mean is slightly lower for MAML, while its p95 is larger.

**Delivery cue:** Start with the reading key, distinguish p95 from seed standard deviation, and then anchor the comparison on the highlighted K=100 combination row.

## Slide 8: Reacher: training budget and checkpoint selection

We compare source-training budgets of three hundred and fifteen hundred updates for both Reacher methods, holding the data, model, and loss fixed. Each budget selects its best checkpoint using validation tasks. In this original paper figure, colors identify the training seeds. The dotted vertical line marks the old three-hundred-update limit. Filled dots show the validation-selected checkpoints within the extended budget; they occur before the end of training. The plotted curves use the inherited validation criterion before adaptation retuning. The statement below the graph reports a separate fresh-test comparison. Extended-budget MAML reduces its hundred-step mean error by forty-seven point four to sixty-six point two percent relative to its own three-hundred-budget models. That range covers three task groups and two support budgets. This establishes the benefit available from a larger training budget together with checkpoint selection.

**Delivery cue:** Explain the dotted limit and selected dots before discussing the test result. Explicitly compare extended-budget MAML with its own 300-update-budget arm.

## Slide 9: Reacher: adaptation and recursive prediction

These original manuscript curves show out-of-range Reacher tasks, using models selected within the fifteen-hundred-update source budget. K counts target transition labels: twenty in the left panel and one hundred in the right. Blue is MAML and orange is pooled pretraining. Dashed lines are frozen predictors with no target updates; solid lines are adapted predictors. Compare dashed and solid lines of the same color to see adaptation gains. Compare the two solid lines to judge MAML against ordinary fine-tuning. At twenty labels, fine-tuning has lower hundred-step mean error. At one hundred, MAML reaches about zero point two six nine versus zero point three zero one, a ten point six eight percent reduction. All three seed averages and all three collection averages favor MAML at this endpoint. The next table gives every task group and the tail errors.

**Delivery cue:** Identify the two panels, colors, and line styles. Separate within-method adaptation gains from the comparison between adapted methods. Read the hundred-step endpoints.

## Slide 10: Reacher: final results (1,500-update budget)

This table completes the Reacher comparison for validation-selected models from the extended source budget. Every value is a step-one-hundred normalized prediction error, so lower is better. K is the number of target labels, FT is pretraining plus fine-tuning, and p95 measures the episode-error tail. The plus-or-minus terms are standard deviations across three trained seeds after averaging three collections; they are not confidence intervals. The highlighted final row locates MAML's competitive mean advantage: out-of-range tasks with one hundred labels. Mean error is ten point six eight percent lower than fine-tuning. The p95 average is two point four nine percent lower, with mixed agreement across seeds and collections. Fine-tuning leads in the other five rows. Together with the curves, the full table shows how the benefit depends on target support size and task variation.

**Delivery cue:** Read the metric key, then compare the highlighted final row. Distinguish the episode-tail statistic from the seed standard deviation and the stronger mean result from the smaller tail difference.

## Slide 11: Local accuracy and rollout quality can disagree

This comparison shows why prediction horizon matters for a world model. The setting is Reacher with out-of-range physical parameters and twenty target transitions, using models selected within the fifteen-hundred-update source budget. One-step prediction starts from the true current state. A recursive rollout feeds each predicted state into the next prediction. Both rows report normalized mean squared error, so lower is better. The final column compares MAML with ordinary pretraining plus fine-tuning. MAML has twenty-two point one three percent lower one-step error, but forty-nine point four zero percent higher hundred-step error. The method ranking therefore changes with the prediction horizon. The practical lesson is to evaluate adaptation at the horizon for which the world model will be used, alongside average and tail errors.

**Delivery cue:** Read the setting, distinguish the two input protocols, and compare the final column. End on the practical implication for world-model evaluation.

## Slide 12: Research foundations and contribution

Our project connects four research foundations. MAML supplies an initialization optimized for fast adaptation and the sine-regression positive control. Learning to Adapt, by Nagabandi and colleagues, is the closest dynamics-adaptation work: it meta-learns a dynamics prior that can be updated from recent data for control. World Models motivates learned future trajectories, while the DeepMind Control Suite supplies our physical benchmarks. Our contribution is a controlled comparison of sine regression, Cartpole, and Reacher using a shared MAML implementation. We examine how source training budget, target support size, and prediction horizon affect adaptation. Paired target data, source-exposure controls, and mean and tail evaluation make the comparisons interpretable. The physical experiments study observed-state dynamics and recorded-action rollouts in two simulators.

**Delivery cue:** Connect each linked paper title to its role in the project, then state the empirical contribution and the evaluated scope.

## Slide 13: When MAML helps world-model prediction

We can now answer the research question. Sine regression confirms useful few-shot adaptation in our shared MAML implementation. For physical dynamics, the two main gains compare hundred-step mean error with ordinary pretraining plus fine-tuning, using one hundred target transitions. On Cartpole combination tasks, MAML lowers this error by twenty-four point eight five percent after matching full source draws. On Reacher out-of-range tasks, it lowers the error by ten point six eight percent with the fifteen-hundred-update source budget and validation-selected models. At twenty target transitions, fine-tuning leads in the final dynamics comparisons. These findings identify support size, source training, and prediction horizon as key conditions for using meta-learned adaptation in state-based world models.

**Delivery cue:** Connect the sine positive control to the two conditional dynamics gains. State the shared metric and baseline once, then close on the conditions governing adaptation. Advance to the closing slide before inviting questions.

## Slide 14: Thank you / Questions

Thank you. We welcome your questions.

**Delivery cue:** Leave this slide on screen. Return to the complete result tables on slides 7 and 10 when useful.

## Questions

Return to the complete comparison tables on slides 7 and 10 when useful. See [the Q&A preparation](qa_notes.md) for suggested answers. Keep explanations focused on the question and distinguish measured results from possible mechanisms.
