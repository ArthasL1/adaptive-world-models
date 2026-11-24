# Slide-by-slide independent-reading review

Review date: 2026-11-24. Reviewed the rendered 14-slide deck and checked scientific definitions against `paper/main.tex`. The audience should be able to follow the complete deck without hearing the narration. Speaker notes do not substitute for essential visible definitions.

Status: slide 2 was revised in version 5. Slides 3 and 4 are revised in version 6. Slides 5 and 6 are revised in version 7. Slides 7 and 8 are revised in version 8. Slides 9 and 10 are revised in version 9. Slides 11-14 remain under collaborative review. The original paper figure and scientific result images remain unchanged.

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

Implemented in version 9. The setup identifies out-of-range tasks and models selected within a 1,500-update source budget. A visible legend key defines frozen prediction and pooled adaptation. The original figure and its display dimensions are unchanged.

The two-line conclusion states both conditions: fine-tuning has lower H100 mean at K=20; MAML reaches 0.269 versus 0.301 at K=100, a 10.68% reduction. The source line defines K and the three-seed, three-collection averaging. Narration distinguishes dashed-to-solid comparisons within a method from the solid-line comparison between methods. Tail results follow on slide 10.

## Slide 10: Complete Reacher table

Implemented in version 9. The title identifies the 1,500-update source budget. The same two-line key as the Cartpole table defines step-100 normalized MSE, the direction of improvement, K, FT, and p95. All six data rows, numeric cells, column widths, and the highlighted final row are preserved.

The conclusion locates MAML's mean advantage on out-of-range tasks at K=100. A secondary line states the 2.49% average p95 reduction and mixed agreement across seeds and collections. The footer distinguishes seed standard deviation from within-cell p95 calculation and averaging. Notes give the validation-selection protocol and exact seed/collection agreement counts.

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

Slides 2-10 are now refined. Next revise slides 11 and 12, followed by the conclusions and closing. Preserve the original figures and complete tables.

## Next detailed pass: slides 11 and 12

### Slide 11: make the horizon comparison self-contained

The current page contains the measured ranking reversal, but its experimental setting is buried in the footer. Promote this subtitle to the body:

**Reacher, out-of-range tasks, K=20. Models selected within a 1,500-update source budget.**

Keep the input distinction visible: one-step prediction uses the true current state; recursive prediction feeds the model's predicted state into the next step. Define NMSE as normalized MSE and state that lower is better.

Rename the last column **MAML vs. fine-tuning** to identify the denominator. Four decimal places are sufficient for the raw values: one-step 0.0163 versus 0.0209, and H100 0.4747 versus 0.3177. The percentages should continue to be calculated from the original unrounded data: 22.13% lower and 49.40% higher, respectively.

Suggested conclusion:

**Evaluate adaptation at the intended prediction horizon.**

This presents the ranking reversal as a useful world-model evaluation finding. It supports horizon-specific evaluation; it does not by itself identify the exact causal mechanism of error accumulation. Keep that distinction in the narration without filling the slide with defensive qualifications.

### Slide 12: connect identifiable prior work to a concrete contribution

Retain the literature-to-project table. Use recognizable titles as well as author-year labels. For the closest dynamics-adaptation work, use **Learning to Adapt · Nagabandi et al. (2019)** as a compact label and link to the full paper, **Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning** (ICLR 2019, https://arxiv.org/abs/1803.11347). The existing bibliography contains the full citation.

The four connections are complementary: MAML supplies adaptation-oriented initialization; Nagabandi et al. connect meta-learning to dynamics adaptation; World Models motivates learned future trajectories; DeepMind Control Suite supplies the physical benchmarks.

Replace the generic contribution sentence with two concrete statements:

**Our study: sine regression, Cartpole, and Reacher with a shared MAML implementation.**

**We measure how source training budget, support size, and prediction horizon affect adaptation.**

A short supporting line can identify paired target data, source-exposure controls, and mean/tail evaluation. Keep the footer focused positively on the evaluated scope: **Observed-state dynamics and recorded-action rollouts in two simulators.** Detailed exclusions need not compete with the contribution in the main body. This is an empirical evaluation contribution, consistent with the course project and the completed evidence.
