# Slide-by-slide independent-reading review

Review date: 2026-11-24. Reviewed the rendered 12-slide deck and checked scientific definitions against `paper/main.tex`. The audience should be able to follow the complete deck without hearing the narration. Speaker notes do not substitute for essential visible definitions.

Status: the deck now has 12 slides. Version 12 removes the standalone research-context and conclusion pages after user feedback about repetition and visual density. Slides 1-11 retain their reviewed visible content; the closing page is now slide 12. The original paper figure and scientific result images remain unchanged.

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

Implemented in version 10. The visible setup identifies Reacher, out-of-range tasks, K=20 target transitions, and model selection within a 1,500-update source budget. The input-protocol explanation distinguishes a true state for one-step prediction from a predicted state for the next recursive prediction. NMSE and its direction of improvement are stated above the table.

The last column is now labeled MAML vs. fine-tuning. Raw errors display four decimal places, while the 22.13% reduction and 49.40% increase retain calculations from the original unrounded data. The conclusion is Evaluate adaptation at the intended prediction horizon. The source line identifies three-seed, three-collection averaging. Narration presents the measured ranking reversal and its evaluation implication; notes retain the distinction between an observed reversal and an isolated causal explanation.

## Slide 12: Closing

The centered Thank you / Questions page follows the prediction-horizon result directly. The authors and clickable repository address are retained. All footer numbers use a 12-slide total, and no page follows the closing screen.

The final two sentences of slide 11's narration summarize the established findings before the closing invitation. Related work, the contribution statement, and the full bibliography remain available in the Q&A notes and report. The deck does not repeat those materials on standalone text-heavy pages.

## Complete-deck review

The 12-slide sequence retains the research question, original MAML explanation, evaluation protocol, sine positive control, complete Cartpole and Reacher evidence, and the prediction-horizon implication. The main gains and their conditions remain visible on the result pages. The complete tables on slides 7 and 10 remain before Thank you for independent inspection and questions.

All original scientific images and the three numeric tables are preserved. Changes to retained page images are limited to the page-count footers. Speaker notes, the English script, Q&A page references, and presentation documentation use the new sequence.

The removed research-context and conclusion pages remain recoverable in version 11 and Git history. Repository metadata checked on 2026-11-24 reports private visibility, so the professor needs access to use the repository link. This revision does not change visibility.

## Remaining presentation preparation

The content sequence is complete. Timing is deliberately unassigned. A later rehearsal can set the nine-minute speaking plan and one-minute question period, with brief treatment of the complete tables. Presenter allocation can be decided then.
