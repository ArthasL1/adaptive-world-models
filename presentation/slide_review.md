# Slide-by-slide independent-reading review

Review date: 2026-11-24. Reviewed the rendered 14-slide deck and checked scientific definitions against `paper/main.tex`. The audience should be able to follow the complete deck without hearing the narration. Speaker notes do not substitute for essential visible definitions.

Status: slide 2 was revised in version 5. Slides 3 and 4 are revised in version 6. Slides 5 and 6 are revised in version 7. Slides 7 and 8 are revised in version 8. Slides 9 and 10 are revised in version 9. Slides 11 and 12 are revised in version 10. Slides 13 and 14 are revised in version 11. The complete 14-slide sequence has now been reviewed. The original paper figure and scientific result images remain unchanged.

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

## Slide 12: Research foundations and contribution

Implemented in version 10. The table retains four literature-to-project connections, with clickable titles for MAML, Learning to Adapt, World Models, and DeepMind Control Suite. Author-year labels remain visible. The closest prior paper is abbreviated on the slide, with its full title and source in the notes.

Two statements specify the contribution: a shared MAML implementation across sine regression, Cartpole, and Reacher; and analysis of source training budget, support size, and prediction horizon. The footer identifies observed-state dynamics, recorded-action rollouts, paired target data, source-exposure controls, and mean/tail evaluation. All content remains consistent with the completed prediction study.

## Slide 13: Conclusions

Implemented in version 11. The first statement ties useful few-shot adaptation to the sine-regression positive control. A shared comparison line defines the two dynamics gains as H100 mean relative to ordinary pretraining plus fine-tuning with K=100 target transitions.

The two findings identify their experimental conditions: Cartpole combination tasks with matched full source draws and a 24.85% mean reduction; Reacher out-of-range tasks under the 1,500-update source budget and a 10.68% mean reduction. The page retains the K=20 boundary in the final dynamics comparisons. It closes on support size, source training, and prediction horizon as conditions shaping the benefit of adaptation.

The footer defines H100 and the observed-state scope. The speaker script completes the scientific conclusion here and advances to slide 14 before the closing invitation.

## Slide 14: Closing

Implemented in version 11. Thank you, Questions, the three authors, and the repository address share the same horizontal center. The repository address is a clickable external hyperlink. The original sparse closing style is preserved, and no page follows it.

The closing invitation now has its own script and delivery cue in `talk.closing`, included in the English script and PowerPoint notes. Notes refer back to the full tables on slides 7 and 10 for questions. Repository metadata checked on 2026-11-24 reports private visibility; the professor needs access before using the link. This review does not change visibility or invite collaborators.

## Complete-deck review

The rendered 14-slide sequence was reviewed again after the final revisions. The title and authors match throughout. The research question on slide 2 is answered by the conditional findings on slide 13. The original MAML figure on slide 3 and all five scientific images retain their original content.

| Pages | Review outcome |
| --- | --- |
| 1-2 | Establish project identity, state-based world-model dynamics, physical tasks, transition labels, and the research question. |
| 3-4 | Explain MAML with the original paper figure, then define support/query data, baselines, validation selection, and metrics. |
| 5 | Identify the sine positive control and map each improvement to its support size. |
| 6-7 | Present the matched-source Cartpole comparison, visible task-group definitions, complete results, and seed/tail conventions. |
| 8-10 | Separate the Reacher source-budget comparison from within-method adaptation and the final comparison with fine-tuning. |
| 11 | Identify the experiment and show why method rankings must be evaluated at the intended horizon. |
| 12 | Connect identifiable prior work to the project's concrete empirical contribution. |
| 13-14 | Answer the research question with the supported conditions, then close with the team and repository link. |

The independent-reading sequence contains the definitions needed to interpret the main figures and conclusions. H100 consistently denotes the step-100 endpoint error. The result tables distinguish seed standard deviation from the within-cell 95th-percentile episode error. Numeric claims retain their method comparator and task/support conditions. The three training seeds and three trajectory collections are not described as nine independent trained models.

The complete tables on slides 7 and 10 remain the densest pages. They support independent inspection and questions, while their highlights identify the main results. Their speaking time can be reduced during a later timing pass without removing evidence. All result tables remain before the closing screen, as requested.

The English narration follows the visible page order and separates the conclusion from the closing invitation. The scientific figures, experiment data, and study conclusions are unchanged. No additional slide, diagram, or experiment is needed to complete this content pass.

## Remaining presentation preparation

The page-by-page content pass is complete. Timing is deliberately unassigned. A later rehearsal can set the nine-minute speaking plan, shorten narration for the complete tables, and reserve one minute for questions. Presenter allocation can be decided then. Repository access is the remaining distribution consideration because the repository is currently private.
