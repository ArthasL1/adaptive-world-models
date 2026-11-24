# Slide-by-slide independent-reading review

Review date: 2026-11-24. Reviewed the rendered 14-slide deck and checked scientific definitions against `paper/main.tex`. The audience should be able to follow the complete deck without hearing the narration. Speaker notes do not substitute for essential visible definitions.

Status: slide 2 was revised in version 5. Slides 3 and 4 are revised in version 6. Slides 5-14 remain under collaborative review. The original paper figure and scientific result images remain unchanged.

## Slide 1: Title

Keep the current title, authors, course, and template. The cover establishes scope and identity. Definitions belong in the following slides.

## Slide 2: Motivation and research question

Implemented four visible sections: state-based world-model prediction, why physical changes require adaptation, physical tasks and transition labels, and the comparison with pretraining plus fine-tuning at 20 or 100 new transitions. Repeated prediction now connects the next-state predictor to a future trajectory. The narration follows the same sequence.

## Slide 3: MAML

Implemented in version 6. Original Figure 1 remains the only method illustration. Its dimensions and image bytes are preserved. The expanded method name is now in the title, freeing space for a symbol key and two concise loop descriptions.

Implemented figure key:

- `theta`: shared initial model parameters.
- `theta_i*`: task-specific optima.
- `gradient L_i`: the loss gradient for task i.

Implemented right-hand text:

**Inner loop:** Adapt a copy of the model using a task's support examples.

**Outer loop:** Improve the shared initialization using query error after adaptation.

Implemented bottom statement: **MAML optimizes prediction after adaptation. Pretraining optimizes pooled prediction before adaptation.**

Support and query are defined on slide 4. The starred points are conceptual optima, not a claim that a few updates exactly reach them. The symbol key is below the image. Repeated wording was replaced to preserve readable type sizes and the original artwork.

## Slide 4: Evaluation protocol

Implemented in version 6. Four text groups now define the comparison methods, target data, validation selection, and error metrics before the result slides:

- Support: labeled examples used for target updates; K is their count.
- Query: separate episodes used only for evaluation.
- Frozen: zero target updates.
- FT: ordinary pooled pretraining followed by fine-tuning.
- NMSE: normalized mean squared state error, using source-state scales; lower is better.
- H100: the error at the hundredth recursive prediction, rather than an accumulated sum.
- p95: the 95th percentile of episode endpoint errors, computed within each evaluation cell before aggregation.

The visible text preserves validation-only checkpoint and adaptation selection, shared architecture and target data, and three trained seeds with three trajectory collections. Nine paired evaluation cells are based on three independently trained models per arm.

Core definitions are in the main body, at 23 px in the 960-by-600 layout. Source-state normalization and matched full source-draw budgets remain in the footer. Within-cell calculation and aggregation details stay in notes and should be repeated concisely in the full-result table captions. No extra page was needed.

## Slide 5: Sine regression

Priority: medium. Keep all three adaptation curves. The page already shows a clear effect, but should identify what changes between tasks and what K counts in this domain.

Suggested setup: **One task is a sine function with its own amplitude A and phase phi. K = 5, 10, or 20 labeled input-output pairs; evaluate on 600 unseen functions.**

Define MSE as mean squared prediction error and spell out FT or define it on slide 4. Retain the three-training-seed uncertainty description and validation-selected learning rates. Map the reported reductions to their support sizes: **74.8%, 86.8%, and 93.1% lower MSE at K = 5, 10, and 20 after five updates.**

The conclusion concerns the shared implementation's useful few-shot adaptation, not an exact replication of every original-paper setting.

## Slide 6: Cartpole source-exposure control

Priority: high. Replace the generic sentence about covering every task group with the experiment's intervention and target support budget. State **K = 100 transition labels; full source draws matched at 984,000 per method and seed.**

Define the plotted shift groups at their first appearance:

- Single: one physical parameter changes within its source range.
- Combination: both change within their source ranges.
- Out of range: at least one exceeds its source range.

Explain H100 NMSE and p95 on slide 4 or in a readable caption. The positive statement must identify its comparator: **On combination tasks, MAML has 24.85% lower mean and 8.79% lower p95 than matched pretraining + fine-tuning.**

Keep the all-group image and the K=20 boundary. Matched full source draws do not mean equal compute or equal exposure at selected checkpoints.

## Slide 7: Complete Cartpole table

Priority: medium. Use the whitespace above the table for a reading key: **Step-100 normalized MSE; lower is better. K = support labels. FT = pretraining + fine-tuning.** Define p95 on the protocol page or beside this key.

Preserve every row and the highlighted K=100 combination row. Expand SD to standard deviation across three trained seeds after collection averaging. The two different summaries must be distinguishable: p95 describes the episode-error tail, while the plus/minus term describes variation across training seeds.

## Slide 8: Reacher training budget

Priority: high. Define the original figure's markers visibly: **Dotted vertical line: previous 300-update budget. Filled dots: validation-selected checkpoints.** The colored curves represent three training seeds.

State that both methods receive a larger available budget with the same data, model, and loss, and the best validation checkpoint is selected within each budget. The plotted metric is validation H100 before subsequent adaptation retuning.

The test statement compares MAML with its own shorter-budget arm: **Fresh test: extended-budget MAML lowers H100 mean by 47.4-66.2% relative to 300-budget MAML across the six group/support comparisons.** It is not a percentage improvement over fine-tuning, and the selected models are not necessarily the terminal 1,500-update weights.

## Slide 9: Reacher recursive prediction

Priority: medium. The original image includes colors and line styles. Add the semantic key **Frozen = no target updates; pooled adapted = ordinary pretraining + fine-tuning.** Identify the 1,500-update available source budget and out-of-range tasks.

Keep K definitions readable. State both visible conditions: **Fine-tuning leads at K=20. At K=100, MAML lowers step-100 mean from 0.301 to 0.269 (10.68%).** The curves average three training seeds and three trajectory collections. The next page reports tails.

## Slide 10: Complete Reacher table

Priority: medium. Add the same metric and abbreviation key as slide 7 and identify the extended-budget models. The highlighted row gives the clearest mean benefit. Keep every other group and both support budgets.

The p95 column reports averages of within-cell 95th percentiles. It should not be described as a globally pooled quantile or as a uniformly consistent improvement. No new statistical claim is needed.

## Slide 11: One-step versus recursive prediction

Priority: medium. This is already a strong explanatory page. Promote **Reacher, out-of-range tasks, K=20, extended source budget** from the small footer to a readable subtitle.

Rename the final column **MAML vs. fine-tuning**. State that lower NMSE is better. Keep the distinction between true-state one-step inputs and recursively predicted inputs. Four decimal places would be sufficient for reading if the table is edited, while the source values remain unchanged.

The practical conclusion is **Evaluate adaptation at the intended prediction horizon.** The ranking reversal is measured; its exact cause is not established by this comparison alone.

## Slide 12: Research foundations and contribution

Priority: low. Retain the literature-to-project mapping. Give the closest dynamics-adaptation paper a recognizable short title or a hyperlink so an independent reader can identify it from the deck.

Make the contribution concrete: **A controlled comparison across sine regression, Cartpole, and Reacher, measuring how source budget, target support size, and prediction horizon affect adaptation.** Preserve the prediction-level scope rather than implying an evaluated controller or real robot.

## Slide 13: Conclusions

Priority: medium. Specify the metric and comparator in the two physical-task gains: **H100 mean relative to ordinary pretraining + fine-tuning.** Keep the K=100 conditions, matched-source Cartpole comparison, and extended-training Reacher setting.

Link the opening statement to the positive control: **Sine regression verifies useful few-shot adaptation in our implementation.** Keep the observation that fine-tuning leads at K=20 in the final dynamics comparisons. End with the measured dimensions that govern the outcome: support size, source training budget, and prediction horizon. Do not generalize the observed conditions into a universal guarantee about MAML.

## Slide 14: Closing

Keep Thank you / Questions last. The team and repository address are sufficient for this page. Make the repository URL clickable in a future edit and check intended audience access before distribution. This review did not change repository visibility.

## Revision order

Slides 3 and 4 now establish the vocabulary used by the rest of the deck. Next revise slides 5 and 6, then the table reading keys and Reacher annotations. Finish with the contribution and conclusion pages. Keep figures intact and reuse space by replacing generic wording instead of adding dense paragraphs.

## Next detailed pass: slides 5 and 6

For slide 5, replace the current setup sentence with two readable lines:

**One task: y = A sin(x - phi), with task-specific amplitude A and phase phi.**

**K = 5, 10, or 20 labeled points per function; test on 600 unseen functions.**

Keep the original plot. Explain MSE as mean squared prediction error, and retain the three-seed shading description. Replace the range-only conclusion with:

**After five updates, MAML lowers MSE by 74.8%, 86.8%, and 93.1% at K = 5, 10, and 20, respectively, relative to pretraining + fine-tuning.**

For slide 6, replace the generic setup sentence with:

**K = 100 target transitions; full source draws matched at 984,000 per method and seed.**

Add a concise reading key for the three plotted groups. Single and Combination mean one and two changed physical parameters within the source ranges; Out of range means at least one parameter beyond those ranges. This key is essential when those group names first appear. Keep the plot large by replacing generic wording and using the caption area.

The conclusion should explicitly name its comparator:

**Combination tasks: MAML lowers H100 mean by 24.85% and p95 by 8.79% relative to matched pretraining + fine-tuning.**

Keep the K=20 boundary and the out-of-range tail result visible. Full source-draw matching is a sampled-exposure control, not an equal-compute claim.
