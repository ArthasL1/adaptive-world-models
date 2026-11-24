# Slide-by-slide independent-reading review

Review date: 2026-11-24. Reviewed the rendered 14-slide deck and checked scientific definitions against `paper/main.tex`. The audience should be able to follow the complete deck without hearing the narration. Speaker notes do not substitute for essential visible definitions.

Status: slide 2 was revised in version 5. Slides 3 and 4 are revised in version 6. Slides 5 and 6 are revised in version 7. Slides 7 and 8 are revised in version 8. Slides 9-14 remain under collaborative review. The original paper figure and scientific result images remain unchanged.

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

Implemented in version 7. The setup defines a task as a function with its own amplitude and phase, and defines K as the number of labeled points from that function. It identifies the 600 unseen test functions. The conclusion maps the five-update MSE reductions directly to K=5, 10, and 20: 74.8%, 86.8%, and 93.1% relative to pretraining plus fine-tuning.

The original image, all three panels, and their display width are preserved. The caption spells out MSE and the standard deviation across three training seeds, and retains equal source-label budgets and validation-selected learning rates. This is evidence of useful few-shot adaptation in the shared implementation, not an exact replication of every original-paper setting.

## Slide 6: Cartpole source-exposure control

Implemented in version 7. The setup states K=100 target transitions and 984,000 full source draws per method and seed. A two-line reading key defines Single and Combination as one and two changed physical parameters within their source ranges, and Out of range as at least one parameter beyond its source range.

The original all-group plot and its display width are preserved. The conclusion names MAML, the H100 mean and p95 improvements (24.85% and 8.79%), and the matched pretraining-plus-fine-tuning comparator. The K=20 boundary and the higher K=100 out-of-range MAML p95 remain visible. Error bars are identified as standard deviations over three trained seeds after averaging three collections.

Full source-draw matching controls sampled exposure rather than compute, and selected checkpoints can have different exposure. These distinctions remain in the notes.

## Slide 7: Complete Cartpole table

Implemented in version 8. Two reading lines above the unchanged table define step-100 normalized MSE, the direction of improvement, K, FT, and p95. All values, rows, column widths, and the highlighted combination-task row are preserved.

The footer spells out standard deviation across three trained seeds after collection averaging, and states that p95 is calculated within each seed/group/collection cell before averaging. These distinguish episode-error tails from training-seed variability. The narration explicitly distinguishes the plus/minus terms from a 95% confidence interval.

## Slide 8: Reacher training budget

Implemented in version 8. The setup gives both source budgets and identifies the fixed data, model, and loss. A visible figure key explains the dotted 300-update limit and the validation-selected checkpoints. The original manuscript figure remains unchanged at the same display size.

The two-line test statement explicitly compares extended-budget MAML with its own 300-update-budget models. The footer distinguishes validation curves before retuning from the fresh-test range across three task groups and two support budgets, and states that each budget selects its best validation checkpoint. Notes retain the exact selected iterations and clarify that all source runs continue to 1,500.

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

Slides 2-8 are now refined. Next revise slides 9 and 10, followed by the horizon comparison, research context, and conclusions. Preserve the original figures and complete tables.

## Next detailed pass: slides 9 and 10

### Slide 9: distinguish adaptation from competitive performance

State the setting in a compact subtitle: out-of-range Reacher tasks and checkpoints selected within a 1,500-update source budget. K counts target support-transition labels.

The original figure legend needs a semantic reading key:

**Frozen = no target updates. Pooled adapted = ordinary pretraining + fine-tuning.**

The same-model dashed-to-solid comparison measures adaptation gain. The blue-to-orange solid-line comparison measures MAML's competitive performance after adaptation. Keep the original figure, line styles, and colors.

Suggested two-condition conclusion:

**K=20: fine-tuning has lower H100 mean.**

**K=100: MAML lowers H100 mean from 0.301 to 0.269 (10.68%).**

This is an endpoint comparison. The curves average the same three training seeds and three independent trajectory collections. They do not display p95; the following complete table supplies that result. This page should explain the conditional change in method ranking, not suggest that adaptation gain alone proves superiority over the baseline.

### Slide 10: show where the Reacher advantage holds

Use the same reading conventions as slide 7: step-100 normalized state error, lower is better, K as target labels, FT as ordinary pretraining plus fine-tuning, and p95 as the episode-error tail. Explicitly identify models selected within the 1,500-update budget.

Keep all six task-group/support rows and the highlighted K=100 out-of-range row. The mean values are 0.268683 versus 0.300818 (10.68% lower), while p95 values are 0.810891 versus 0.831640 (2.49% lower). Fine-tuning leads in the other five rows. State the mean benefit precisely without claiming uniformly improved tails: p95 agreement across seeds and collections is mixed.

Suggested conclusion:

**MAML's competitive mean advantage occurs on out-of-range tasks at K=100.**

Retain standard-deviation and p95-aggregation explanations, as in the Cartpole table. An independent reader should be able to distinguish the robustly repeated mean result from the smaller, less consistent tail difference without relying on the narration.
