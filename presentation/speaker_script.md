# Few-Shot Dynamics Adaptation for State-Based World Models with MAML

## English presentation script

This explanatory draft prioritizes clarity and complete evidence. Timing will be set after content review.

The script contains approximately 1908 spoken words. Pause at diagrams and figures so the audience can identify inputs, comparisons, and axes before interpreting the results.

Slides 1-9 introduce the application, MAML, and the evaluation. Slides 10-16 present the experiments and complete comparisons. Slides 17-18 connect the findings to prior research and conclude. Slide 19 is the final Thank you / Questions screen.

The script uses a single-presenter voice. The team may assign sections without implying individual research contributions.

| Slide | Topic |
| --- | --- |
| 1 | Few-Shot Dynamics Adaptation for State-Based World Models with MAML |
| 2 | World-model prediction under physical change |
| 3 | What is a task, and what is a sample? |
| 4 | MAML: learning a starting point that adapts |
| 5 | How MAML trains across tasks |
| 6 | Adaptation in a new environment |
| 7 | A paired evaluation on unseen dynamics |
| 8 | One-step accuracy and recursive prediction |
| 9 | The experimental evidence sequence |
| 10 | Sine regression: few-shot adaptation |
| 11 | Cartpole: adaptation under matched source exposure |
| 12 | Cartpole: complete final comparisons |
| 13 | Reacher: training budget and checkpoint selection |
| 14 | Reacher: adaptation and recursive prediction |
| 15 | Reacher: complete final comparisons |
| 16 | Local accuracy and rollout quality can disagree |
| 17 | Research foundations and contribution |
| 18 | When MAML helps world-model prediction |
| 19 | Thank you / Questions |

## Slide 1: Few-Shot Dynamics Adaptation for State-Based World Models with MAML

Hello everyone. We are Zeqi Li, Shengnan Cai, and Zhaotan Lin. Our project asks whether a world model can adapt when the physical environment changes, using only a small set of new observations. We study MAML and identify the conditions where it improves prediction over ordinary pretraining and fine-tuning.

**Delivery cue:** Introduce the team and the research question.

## Slide 2: World-model prediction under physical change

A world model predicts how an environment evolves under actions. We study its dynamics component: a neural network takes an observed state and an action, then predicts the next state. Feeding its prediction back into the model produces a longer imagined trajectory. This becomes difficult when the physical environment changes. For example, the same action may produce a different motion after motor strength or damping changes. We ask whether a small set of new transition observations can restore useful predictions. Our application is a state-based world model, so we work directly with observed physical states and isolate the adaptation of the transition predictor.

**Delivery cue:** Read the input-model-output diagram from left to right. Connect a physical change to a changed next-state prediction.

## Slide 3: What is a task, and what is a sample?

Here, a task means one fixed physical configuration. In Cartpole, configurations differ in actuator gain and joint damping. In Reacher, they differ in shoulder and wrist actuator gains. The model never receives these parameter values. It only observes transition examples: a state, an action, and the resulting next state. One such triple is one labeled sample. Our test groups distinguish a single changed parameter, combinations of two parameters inside the source ranges, and configurations outside those ranges. These groups help us separate interpolation from extrapolation in physical parameters. The parameters remain fixed while we collect a task's support and query trajectories.

**Delivery cue:** Define task before describing the three shift groups. Emphasize that a sample is a transition, not a whole episode.

## Slide 4: MAML: learning a starting point that adapts

MAML stands for Model-Agnostic Meta-Learning. Its central idea is to learn a useful starting point for future learning. Ordinary pretraining adjusts the model to predict the source data well. MAML trains the starting parameters according to how well a task-specific model predicts after learning from a small support set. This means adaptation is part of the training objective. The starting model does not need to solve every new environment immediately. It should become useful after a few updates using the new observations. Model-agnostic refers to its use of gradient-based adaptation with different model architectures. In our project, both methods use the same neural dynamics architecture.

**Delivery cue:** Lead with the plain-language definition. Use the two training objectives to explain what is learned differently.

## Slide 5: How MAML trains across tasks

This diagram shows one meta-training iteration. Each source task begins with a separate copy of the same initialization, theta. First, the inner loop fits that copy to the task's support examples. Second, we evaluate the adapted copy on different query examples from the same task. The query loss measures whether the small support update generalizes. Finally, the outer loop combines these query losses and improves the common initialization. We repeat this process across source tasks. Our implementation differentiates through the support updates, including the second-order terms. The key distinction is that the outer objective scores performance after adaptation. The query examples are part of source training here, while final test queries are used only for evaluation.

**Delivery cue:** Follow one task row first, then explain the shared outer update. The three rows are a schematic, not the actual training-batch size.

## Slide 6: Adaptation in a new environment

At test time, we start each new task from its saved initialization. Support data are the labeled transitions available for updating that model. Query data come from different episodes and measure prediction after adaptation. MAML and ordinary fine-tuning receive identical support samples and query trajectories. Their learning rates and update counts are selected separately on validation tasks, before testing. We also retain a frozen version of each model, with zero updates. This gives us two distinct comparisons. Adapted versus frozen measures whether learning from the new data helps that model. Adapted MAML versus ordinary fine-tuning measures whether meta-training provides a competitive benefit. We report both because a large adaptation gain does not automatically imply a better final predictor.

**Delivery cue:** Define support and query before reading the two model paths. Separate adaptation gain from competitive gain.

## Slide 7: A paired evaluation on unseen dynamics

We separate source training, validation, and final testing. The source data contain ten thousand eight hundred unique transitions per dynamics domain. Validation selects checkpoints, adaptation rates, and update counts. The test configurations and trajectories are fresh after those choices are fixed. We use three independently trained seeds and three trajectory collections. Within each test cell, methods see identical supports and queries, with separate episodes for support and query collection. The target support budget is twenty or one hundred transition labels sampled from a four-hundred-transition candidate pool. Final comparisons match the full available source-draw budgets. This is a control on sampled exposure; MAML still uses more computation because it differentiates through adaptation.

**Delivery cue:** Explain the separation of decisions from final testing. Clarify that nine paired cells contain only three independently trained models per arm.

## Slide 8: One-step accuracy and recursive prediction

A one-step prediction starts from the true observed state every time. A recursive rollout starts from one true initial state and then uses its own predicted states as inputs. Both receive the recorded action sequence. This distinction matters because local prediction errors can change future model inputs. We evaluate the normalized error at each horizon, and H100 means the error at the hundredth predicted state. It is an endpoint error, not the sum of errors along the trajectory. Mean H100 describes average endpoint quality. The ninety-fifth percentile describes the upper tail of episode errors. We calculate those metrics within each seed, task group, and collection, then summarize across collections and training seeds.

**Delivery cue:** Trace where the input state comes from in each row. Define H100 and p95 before showing any result figure.

## Slide 9: The experimental evidence sequence

Our experiments address three linked questions. First, sine regression checks whether the shared MAML implementation can learn useful few-shot adaptation in a known task family. Second, Cartpole tests physical prediction under a final comparison that matches source-sample exposure. Third, Reacher asks whether an initially weak result was partly explained by insufficient source training. Both Reacher methods retain the three-hundred-update baseline and receive an extended fifteen-hundred-update budget. Throughout, we examine adaptation against frozen prediction as well as competition with ordinary fine-tuning. This sequence connects an implementation positive control to the practical conditions that shape world-model adaptation.

**Delivery cue:** Use this slide as the transition from method to results. Distinguish each experiment's question before revealing its outcome.

## Slide 10: Sine regression: few-shot adaptation

Each sine-regression task is a different amplitude and phase. The model sees a few input-output pairs from that function and predicts other points. Before interpreting the physical tasks, we checked that our shared MAML implementation could learn to adapt. We used the original paper's sine-regression task family, with new amplitudes and phases at test time. These curves show test error after each support update. Shaded bands show variation across the three training seeds. Both methods receive the same source-label budget. After five validation-tuned updates, MAML reduces test error by about seventy-five percent with five samples, eighty-seven percent with ten, and ninety-three percent with twenty. Every seed favors MAML at each support size. The advantage emerges through adaptation, giving us a positive control before we move to physical prediction.

**Delivery cue:** Explain what varies between sine tasks, then compare adaptation curves and their endpoints at update five.

## Slide 11: Cartpole: adaptation under matched source exposure

Our final Cartpole comparison matches ordinary pretraining's full source-draw budget to MAML, while keeping the dataset, architecture, loss, and available update count fixed. These scientific plots show every task group with one hundred support transitions. The left panel reports mean hundred-step error, and the right reports the ninety-fifth percentile. Error bars summarize variation across training seeds. For combination tasks, MAML lowers the mean by twenty-four point eight five percent and p95 by eight point seven nine percent. All three seed averages agree, although agreement across trajectory collections is weaker. Out-of-range tails remain larger, and with twenty support transitions, fine-tuning still leads. The supported benefit concerns adapting to combinations with more support data.

**Delivery cue:** Identify mean versus p95, then point to the combination bars. Keep the out-of-range boundary explicit.

## Slide 12: Cartpole: complete final comparisons

This table shows every final Cartpole group and both support budgets. Fine-tuning has lower mean and p95 in all groups with twenty transitions. With one hundred transitions, the combination-task row favors MAML on both metrics. Out-of-range mean also falls slightly, but its p95 is substantially larger. The entries report means and standard deviations across the three trained seeds after averaging trajectory collections. The full table therefore locates the positive result precisely: the clearest competitive benefit concerns combinations with more support data. Mean improvement alone is not enough to describe the tail behavior.

**Delivery cue:** Use the highlighted K=100 combination row as the anchor. Compare the out-of-range mean and p95 without reading every cell.

## Slide 13: Reacher: training budget and checkpoint selection

The initial Reacher experiment allowed only three hundred source updates. We extended both methods to fifteen hundred while preserving the data, architecture, loss, and checkpoint rule. These are the validation curves from our paper. Each color represents a training seed. The vertical dotted line marks the old budget, and the dots mark the selected checkpoints. Both methods reach their selected checkpoints after the old limit. On fresh test tasks, MAML's hundred-step mean error improves by forty-seven to sixty-six percent across groups and support budgets. Mean and tail metrics improve in every paired seed and collection cell. The final weights are not the best checkpoints, so the result supports a larger training budget together with validation-based selection.

**Delivery cue:** Identify the dotted 300-update line and selected dots. Distinguish the plotted validation curves from the stated fresh-test improvement.

## Slide 14: Reacher: adaptation and recursive prediction

These rollout curves come directly from our paper. The left panel uses twenty support transitions, and the right uses one hundred. Dashed lines show frozen models, while solid lines show adapted models. Blue represents MAML and orange represents pooled pretraining. At twenty transitions, ordinary fine-tuning has lower hundred-step error. At one hundred, MAML lowers the endpoint mean from about zero point three zero one to zero point two six nine, a ten point six eight percent improvement. All three seed averages and all three collection averages favor MAML. Adaptation also improves MAML substantially relative to its own frozen predictor. Its p95 advantage over fine-tuning is smaller and less consistent. The competitive benefit therefore depends on the support budget.

**Delivery cue:** Explain the colors and line styles before comparing the endpoints. The curves average the same paired evaluation cells.

## Slide 15: Reacher: complete final comparisons

The complete Reacher table shows that the advantage is concentrated in out-of-range prediction with one hundred support transitions. The highlighted row gives mean error of about zero point two six nine for MAML and zero point three zero one for fine-tuning. The p95 difference is much smaller. Fine-tuning remains stronger at twenty transitions and in the in-range groups. This separates the substantial improvement from MAML's own frozen predictor from its narrower competitive advantage over fine-tuning. The variation across seeds and collections is part of the result, so we keep both the full table and the rollout curves.

**Delivery cue:** Anchor the explanation on the highlighted final row, then identify where fine-tuning remains stronger.

## Slide 16: Local accuracy and rollout quality can disagree

The connection to world models becomes especially important when we compare prediction horizons. In Reacher, MAML has lower one-step error across the evaluated groups and support budgets. Yet at twenty support transitions on out-of-range tasks, its one-step error is twenty-two percent lower than fine-tuning, while its hundred-step error is forty-nine percent higher. In a recursive rollout, the model feeds its own predicted state into the next step. Small local errors can change future inputs, so a better one-step score does not guarantee a better long trajectory. Our experiments establish this ranking change, while its exact mechanism remains open. The practical implication is to evaluate adaptation at the intended prediction horizon and to inspect both average and tail behavior.

**Delivery cue:** Compare the raw normalized errors in the table. Pause on the ranking reversal between one-step and step-100 prediction.

## Slide 17: Research foundations and contribution

Our project connects several established research directions. Finn and colleagues provide the MAML objective and the sine-regression task family. Nagabandi and colleagues show how a meta-learned dynamics prior can support rapid adaptation for control. World-model research motivates evaluating trajectories generated by learned dynamics, and the DeepMind Control Suite provides established physical environments. Our contribution is a controlled prediction study connecting those ideas: the same adaptation core, paired target data, resource controls, and joint analysis of local, long-horizon, and tail errors. The scope is observed-state dynamics under fixed task parameters. The prediction findings motivate a later controller study, but control returns are not measured here.

**Delivery cue:** State each research connection briefly, then give the project's empirical contribution and its prediction-level scope.

## Slide 18: When MAML helps world-model prediction

We can now answer the research question. Our shared implementation learns useful few-shot adaptation on sine regression. For state-based world-model dynamics, competitive gains depend on the setting. With one hundred support transitions, MAML lowers Cartpole combination-task mean and p95 under matched source exposure. After extended source training, it also lowers Reacher out-of-range mean error. Ordinary fine-tuning remains stronger with twenty transitions in the final dynamics studies. The practical lesson is to evaluate adaptation at the intended prediction horizon and support budget, comparing both frozen and fine-tuned baselines and checking tail behavior. These results make the value of meta-learned adaptation concrete and identify the conditions that govern it. Thank you. We welcome your questions.

**Delivery cue:** Close with the supported gains and the evaluation lesson. Leave the final Thank you / Questions slide on screen.

## Questions

Return to the complete comparison tables on slides 12 and 15 when useful. See [the Q&A preparation](qa_notes.md) for suggested answers. Keep explanations focused on the question and distinguish measured results from possible mechanisms.
