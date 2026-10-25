# Frozen-model Revalidation and Independent Task Evaluation

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: code execution with descriptive analysis
- Origin Date: 2026-10-19
- Verification Status: protocol fixed before full validation and before generating test trajectories
- Version Label: revalidation_v1

## Question and fixed components

Can validation that includes combinations and repeated support draws choose adaptation settings that transfer better, and where does exact MAML outperform or fail relative to pooled fine-tuning?

Reuse the three seeds of MAML and pooled checkpoints from `outputs/cartpole_multistep_single`. Preserve every weight, normalization buffer, source training configuration, and source checkpoint choice. Do not retrain or reselect checkpoints. Only target adaptation settings are selected again. Existing test environments are historical development data and do not enter this round's validation or new test measurements.

## New tasks and trajectories

The exact 42 physical configurations are fixed in [cartpole_revalidation.json](../../configs/cartpole_revalidation.json). Every parameter pair is distinct from all 19 historical source/validation/test pairs, and validation/test pairs are mutually disjoint. Single-factor tasks necessarily share the nominal value of the unchanged factor. Some individual factor levels recur across different combinations; independent tasks mean disjoint parameter pairs and independently generated trajectories, not disjoint marginals.

Validation has six single-factor tasks and eight combination tasks, all within the source factor ranges. The final test has eight new single-factor tasks, twelve new in-range combinations, and eight out-of-range tasks covering gain, damping, and joint shifts. The combination tasks include new intermediate factor values; they are not restricted to recombinations of exactly observed source levels. Out-of-range tasks are not used to select adaptation settings and provide an extrapolation boundary.

Keep collection mechanics unchanged: 12 episodes per environment, 100 steps per episode, four support episodes and eight disjoint query episodes, stratified angle resets, and uniform actions held for five steps. Generate fresh independent episode streams for validation and test, distinct from historical collection. The full data budget is 50,400 transitions: 16,800 validation and 33,600 test. This is our few-shot protocol on official DMC, not an official benchmark leaderboard.

Test parameter specifications are fixed and committed before execution, but test trajectories are generated only after the validation selection seal exists. A separate command verifies the seal and source hashes before creating test data. No test score may change the parameter grid, objective, task definitions, support seeds, or selected settings within this experiment.

## Selection ladder

For each method, training seed, and support budget K=20/100/200, select a single rate/update pair. Apply it to all final test groups; never select per test task or per test group. Candidate rates retain the earlier grid [0.001, 0.01, 0.05, 0.1, 0.2]; update counts are [1, 3, 5, 10, 20], with one zero-update candidate as a conservative option. All candidates use the same nested supports. Ties favor fewer updates, then a smaller rate.

| Strategy | Validation inputs | Purpose |
| --- | --- | --- |
| `legacy_fixed` | Earlier setting: rate 0.1, 20 updates | Preserve the previous deployment reference |
| `single_draw` | Six new single-factor tasks, support draw 0 | New-data selection control |
| `single_repeated` | The same single-factor tasks, ten support draws | Isolate repeated-support selection relative to `single_draw` |
| `balanced_repeated` | Six single-factor and eight combination tasks, ten draws each | **Primary expanded-validation strategy** |
| `frozen` | No target update | Separate adaptation benefit from initialization quality |

The primary selector averages H10 state NMSE over the original 40-start cohort (window eligibility 20, stride 20). Within a validation type, environments and support draws have equal weight; `balanced_repeated` gives single-factor and combination types equal 50/50 weight despite their different counts. This objective is held fixed so a change in validation composition is not confounded with changing the selection horizon. Per-budget selection differs from the previous one-setting-for-all-budgets deployment, and is explicit in every strategy comparison. Source training remains unchanged.

Store every validation score, including nonfinite candidates. A candidate with any nonfinite contribution receives infinite mean score; no failing task is discarded. The seal records the protocol hash, execution-code hashes, checkpoint hashes, validation-file hashes, and all selected settings. Full validation and test stages require clean source checkouts. The test stage checks that the completed validation run and its seal are unchanged.

## Independent test and interpretation

For all strategies, use the same ten nested support draws and the same independent query episodes in each new environment. Reuse the original adaptation implementation. Report H1/H5/H10/H20 from the 40-start cohort, and H10/H50/H100 from common episode starts; retain all eight H100 episode errors, tails, threshold exceedances, and nonfinite counts. Zero-update controls and repeated strategies may have duplicate predictions; preserve their labels and avoid redundant computation.

Primary comparisons are MAML versus pooled fine-tuning under `balanced_repeated`, and each method's `balanced_repeated` versus `legacy_fixed`. The two intermediate selectors diagnose changes in sampling and validation task type; they are not test-based competitors from which to choose a new winner.

Average environments and support draws within each training seed; report mean and sample SD across three trained seeds. Report the three test groups and budgets separately, plus paired per-environment differences and support-draw variability. Any aggregate must state its group weights. Episode-tail summaries pool prediction outcomes within a seed, including repeated predictions of the same episode under different support draws; these are not independent physical episodes. Do not treat thirty seed/draw combinations as thirty independent trained models, claim statistical significance from three seeds, or interpret task associations as isolated causal effects.

The predeclared extrapolation set spans a limited gain/damping range on one simulator. A positive result is conditional on this task family and fixed model bank; a failure is preserved. A new future protocol must reserve another independent test set after this one has been inspected.

## Verification and bounded execution

Run a small validation-only smoke before full execution; it may not access test trajectories or produce a usable final-test seal. Test task/seed separation, equal type weighting, validation-only selection, and rejection of a modified seal. Existing adaptation/open-loop correctness tests remain applicable. Verify source model and normalization hashes before and after each stage. Each stage has a 2,400-second time bound, with process/output monitoring; report any failure rather than hiding or reusing partial test results.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.revalidation validation --output outputs/cartpole_revalidation_smoke_v1 --data data/cartpole_revalidation_smoke_v1 --smoke
.\.venv\Scripts\python.exe -m adaptive_world_models.revalidation validation --output outputs/cartpole_revalidation_v1
.\.venv\Scripts\python.exe -m adaptive_world_models.revalidation test --output outputs/cartpole_revalidation_v1
```

Do not overwrite existing runs. Raw trajectories and checkpoints remain local; compact metric tables, selected settings, provenance, and figures are versioned in the private repository.
