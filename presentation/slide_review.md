# Slide-by-slide independent-reading review

Review date: 2026-11-24. Reviewed the rendered 12-slide deck and checked scientific definitions against `paper/main.tex`. The audience should be able to follow the complete deck without hearing the narration. Speaker notes do not substitute for essential visible definitions.

Status: the deck has 12 slides. Version 13 replaces the text-heavy introduction and protocol pages with direct simulator views and an original paired experimental example. Metric and protocol definitions are integrated into the relevant result pages. Scientific result values and the original figure content remain unchanged.

## Slide 1: Title

Keep the current title, authors, course, and template. The cover establishes scope and identity. Definitions belong in the following slides.

## Slide 2: Physical task views and research question

Revised in version 13. Direct renders of the study's Cartpole and Reacher simulators replace the text-only introduction. Each image is paired with the physical parameters that vary. Two short statements explain state/action prediction and the few-shot research question. The footer defines a task and a labeled transition and identifies the benchmark.

The images are illustrative environment views, not model predictions. Their nominal parameters, resets, camera, simulator versions, source-code hashes, and output hashes are recorded in `environment_view_manifest.json`. The model consumes states and actions. No image encoder or new quantitative result is implied.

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

## Slide 4: A concrete few-shot adaptation example

Revised in version 13. The slide shows the paired task-2 panels from the existing sine-regression example figure. The original image bytes are embedded unchanged, using native crops to display MAML and ordinary pretraining side by side. Both panels retain their axes, true function, support points, and before/after curves. A readable common key explains the original colors; the MAML panel also retains the original legend.

The view uses the same five support points and five updates. Validation-selected rates and the distinction between illustrative dense curves and independent evaluation queries remain in the source caption and notes. The example introduces adaptation visually before the aggregate results on slide 5. The crop manifest records the precise original region and selection.

The previous protocol information is retained at its point of use: matched architecture/data and H100 on slide 6; validation-selected settings, disjoint episodes, seed variation, and p95 aggregation on slides 7 and 10; frozen controls beside the original rollout curves on slide 9. The complete protocol also remains in the Q&A notes and report.

## Slide 5: Sine regression

Implemented in version 7. The setup defines a task as a function with its own amplitude and phase, and defines K as the number of labeled points from that function. It identifies the 600 unseen test functions. The conclusion maps the five-update MSE reductions directly to K=5, 10, and 20: 74.8%, 86.8%, and 93.1% relative to pretraining plus fine-tuning.

The original image, all three panels, and their display width are preserved. The caption spells out MSE and the standard deviation across three training seeds, and retains equal source-label budgets and validation-selected learning rates. This is evidence of useful few-shot adaptation in the shared implementation, not an exact replication of every original-paper setting.

## Slide 6: Cartpole source-exposure control

Implemented in version 7. The setup states K=100 target transitions and 984,000 full source draws per method and seed. A two-line reading key defines Single and Combination as one and two changed physical parameters within their source ranges, and Out of range as at least one parameter beyond its source range.

The original all-group plot and its display width are preserved. The conclusion names MAML, the H100 mean and p95 improvements (24.85% and 8.79%), and the matched pretraining-plus-fine-tuning comparator. The K=20 boundary and the higher K=100 out-of-range MAML p95 remain visible. Error bars are identified as standard deviations over three trained seeds after averaging three collections.

Full source-draw matching controls sampled exposure rather than compute, and selected checkpoints can have different exposure. These distinctions remain in the notes.

## Slide 7: Complete Cartpole table

Implemented in version 8. Two reading lines above the unchanged table define step-100 normalized MSE, the direction of improvement, K, FT, and p95. All values, rows, column widths, and the highlighted combination-task row are preserved.

The version-13 footer adds validation-only selection and disjoint support/query episodes. It identifies the plus/minus terms as seed standard deviation after collection averaging and defines p95 within each cell before averaging. These distinguish episode-error tails from training-seed variability. The narration explicitly distinguishes the plus/minus terms from a 95% confidence interval.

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

All original scientific images and the three numeric tables are preserved. Version 13 changes slides 2 and 4 and the explanatory text on slides 6, 7, and 10. Speaker notes, the English script, Q&A page references, and presentation documentation use the new sequence.

The removed research-context and conclusion pages remain recoverable in version 11 and Git history. Repository metadata checked on 2026-11-24 reports private visibility, so the professor needs access to use the repository link. This revision does not change visibility.

## Remaining presentation preparation

The content sequence is complete. Timing is deliberately unassigned. A later rehearsal can set the nine-minute speaking plan and one-minute question period, with brief treatment of the complete tables. Presenter allocation can be decided then.
