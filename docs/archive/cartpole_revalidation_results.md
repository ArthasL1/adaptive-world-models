# Expanded Validation and Independent Cartpole Test

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded execution and descriptive analysis
- Origin Date: 2026-10-19
- Verification Status: both stages completed; selections, source hashes, raw archives, and figures verified
- Version Label: cartpole_revalidation_v1

## Main finding

The unchanged MAML checkpoints show a conditional advantage on the new in-range test tasks. For combinations, MAML reduces mean H100 error relative to ordinary fine-tuning by 6.8%, 15.5%, and 16.3% at K=20, 100, and 200; all three training seeds favor MAML at each budget. Out-of-range tasks do not show a consistent aggregate advantage. Better mean error and a lower 95th percentile do not guarantee a better worst case.

Expanded validation did **not** change deployment settings: all 54 selections chose learning rate 0.1 and 20 updates, exactly the legacy setting. Consequently, there is no improvement attributable to the validation intervention itself. The new test changes physical tasks and trajectories, so differences from earlier test results cannot be credited to better models, better tuning, or any single causal factor. Earlier unfavorable results remain valid for their development tasks.

## Design and independence

The [predeclared plan](cartpole_revalidation_plan.md) and [configuration](../../configs/cartpole_revalidation.json) fix this experiment. We reuse seeds 0/1/2 of exact MAML and pooled pretraining from `outputs/cartpole_multistep_single`. We do not retrain, reselect checkpoints, refit normalization, or change the architecture, source data, source optimizer, training budget, adaptation implementation, or selection objective. All saved source checkpoint files, including normalization, have identical hashes before and after execution. Source training cost is inherited from the [earlier study](multistep_loss_results.md), not included in this evaluation's timing.

| Component | Specification |
| --- | --- |
| Validation | 6 new single-factor tasks and 8 new combinations |
| Independent test | 8 new single-factor tasks, 12 new in-range combinations, 8 out-of-range tasks |
| Changes | Actuator gain and additive damping; source ranges [0.6, 1.4] and [0, 0.2] |
| Collection | 12 episodes per task, 100 transitions per episode, unchanged stratified resets and action policy |
| Support/query separation | First 4 episodes form a 400-transition support pool; last 8 are independent query episodes |
| Support evaluation | 10 random draws with nested K=20/100/200 subsets; identical samples across methods and training seeds |
| Target adaptation | Full-batch gradient updates on the selected support subset |
| Data volume | 16,800 validation and 33,600 test transitions |
| Selector | H10 state NMSE on 40 query starts per task; same objective as before |
| Search | Rates 0.001/0.01/0.05/0.1/0.2, update counts 1/3/5/10/20, plus zero updates |

All 42 new parameter pairs differ from the 19 historical pairs and from each other. Some individual factor levels recur, as they must for nominal single-factor changes. The new combinations include intermediate factor values, so they are not solely recombinations of exactly observed training levels. Out-of-range tasks are excluded from validation. The collection code audits earlier data manifests, including smoke runs, for reused episode streams and test parameter pairs. During preflight, a candidate test seed was found to overlap a validation-only smoke stream; it was replaced before full validation and before generating any final-test trajectories. Final collection seeds are 40100101 for validation and 70100101 for test.

Validation ran from clean source `f1b2918cc9ca7280f8cc8332a5e18d0c57dd3a94`. The resulting [selection seal](../../results/cartpole_revalidation_selection_v1/selection_seal.json) was committed and published in `4b15ac030be53d1f4482945b94ddbf8ae9651116` before generating the independent test trajectories. Test execution started from that clean commit and verified the protocol, execution code, checkpoint, validation-metric, and validation-manifest hashes. No test result changed a setting in this experiment.

## Validation selection outcome

Each selector chooses one setting per method, trained seed, and support budget, then applies it globally to every test group. `single_draw` uses six single-factor validation tasks and draw 0; `single_repeated` uses the same tasks and ten draws; the primary `balanced_repeated` includes all 14 tasks and ten draws with equal 50/50 weight for single-factor and combination groups. `legacy_fixed` and `frozen` are controls.

All three selectors chose 0.1/20 in all 18 method/seed/budget cases: 54 selections in total. No zero-update setting won. The full 65,520 validation scores are archived. At K=100, the primary selected validation score averaged across seeds is 0.004107 for MAML and 0.004625 for fine-tuning. The upper update boundary of the search remains selected; this experiment does not establish that 20 is globally optimal or test longer adaptation.

All four adapted strategies produce identical test records at their shared settings. The analysis verifies 15,120 duplicate-setting comparisons, including episode errors. Repeated support draws and broader validation improved the evidence available for selection, but yielded no different decision or measured performance gain in this grid.

![Selection controls](../../results/cartpole_revalidation_v1/selection_ladder.png)

## Independent prediction results

All results below use the primary expanded selector. Means first average environments and support draws within each trained seed, then average the three seeds; SD is the sample SD across those three trained models. It is not a confidence interval. H10 uses 40 overlapping-window starts per environment, whereas H100 averages trajectory errors from eight episode starts. H10 and H100 magnitudes therefore differ in both horizon and start cohort; the archives also retain H10 from the same episode starts as H100.

At K=100:

| Test group | MAML H10 mean +/- SD | Fine-tuning H10 mean +/- SD | MAML H100 mean +/- SD | Fine-tuning H100 mean +/- SD |
| --- | ---: | ---: | ---: | ---: |
| Single factor | 0.002743 +/- 0.000060 | 0.003294 +/- 0.000195 | 0.152153 +/- 0.020188 | 0.173442 +/- 0.012133 |
| In-range combinations | 0.004066 +/- 0.000162 | 0.004564 +/- 0.000149 | 0.190712 +/- 0.001792 | 0.225672 +/- 0.016757 |
| Out of range | 0.034159 +/- 0.000845 | 0.034171 +/- 0.000471 | 0.611637 +/- 0.022510 | 0.612351 +/- 0.029479 |

The full H100 budget comparison is:

| Test group | K | MAML mean +/- SD | Fine-tuning mean +/- SD | MAML error reduction | Seeds favoring MAML |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single factor | 20 | 0.207435 +/- 0.013098 | 0.228976 +/- 0.011014 | 9.4% | 2/3 |
| Single factor | 100 | 0.152153 +/- 0.020188 | 0.173442 +/- 0.012133 | 12.3% | 2/3 |
| Single factor | 200 | 0.149578 +/- 0.023031 | 0.161505 +/- 0.013132 | 7.4% | 2/3 |
| In-range combinations | 20 | 0.251232 +/- 0.007571 | 0.269667 +/- 0.019437 | 6.8% | 3/3 |
| In-range combinations | 100 | 0.190712 +/- 0.001792 | 0.225672 +/- 0.016757 | 15.5% | 3/3 |
| In-range combinations | 200 | 0.180818 +/- 0.001579 | 0.216077 +/- 0.016838 | 16.3% | 3/3 |
| Out of range | 20 | 1.168779 +/- 0.088755 | 1.112477 +/- 0.046375 | -5.1% | 1/3 |
| Out of range | 100 | 0.611637 +/- 0.022510 | 0.612351 +/- 0.029479 | 0.1% | 2/3 |
| Out of range | 200 | 0.605411 +/- 0.022090 | 0.600898 +/- 0.030468 | -0.8% | 1/3 |

Positive reduction means lower MAML error. H10 favors MAML in all three seeds at every budget for both in-range groups. Its relative improvement is 11.9%/16.7%/16.4% for single-factor tasks and 2.9%/10.9%/11.8% for combinations. Out-of-range H10 reductions are -2.6%, 0.04%, and 1.0%. The small out-of-range differences do not support a useful aggregate advantage.

![Independent test curves](../../results/cartpole_revalidation_v1/independent_test.png)

## Adaptation benefit and tail limitations

The advantage is not explained by a better unadapted MAML predictor. At K=100, frozen versus adapted H100 means are:

| Test group | Frozen MAML | Adapted MAML | Frozen pooled | Fine-tuned pooled |
| --- | ---: | ---: | ---: | ---: |
| Single factor | 1.565881 | 0.152153 | 0.244189 | 0.173442 |
| In-range combinations | 1.551736 | 0.190712 | 0.398862 | 0.225672 |
| Out of range | 1.661195 | 0.611637 | 0.708975 | 0.612351 |

MAML starts substantially worse and benefits strongly from support updates on average. This is consistent with a useful learned adaptation initialization; it does not by itself isolate the representation or optimization mechanism. Out-of-range pooled adaptation at K=20 actually worsens mean H100 from 0.708975 to 1.112477. A validation distribution that excludes extrapolation cannot guarantee safe extrapolative adaptation.

For each seed, tails pool all environment x support-draw x query-episode prediction outcomes in a group, then the table averages the three seed statistics. Thus "mean seed maximum" is not the maximum across all seeds. Repeated predictions of the same query episode are not independent episodes.

| K=100 group | Method | Mean seed p95 | Mean seed maximum | H100 error > 1 |
| --- | --- | ---: | ---: | ---: |
| Single factor | MAML | 0.507533 | 4.056165 | 3.75% |
| Single factor | Fine-tuning | 1.070537 | 3.444224 | 5.21% |
| In-range combinations | MAML | 0.589065 | 5.892028 | 3.19% |
| In-range combinations | Fine-tuning | 0.943113 | 5.445426 | 4.79% |
| Out of range | MAML | 3.391782 | 17.746985 | 12.86% |
| Out of range | Fine-tuning | 3.237823 | 15.047003 | 15.52% |

MAML has fewer threshold exceedances in all three groups and a lower p95 in the two in-range groups, yet a higher mean seed maximum in every group. The largest individual K=100 out-of-range H100 error is 19.178410 for MAML and 15.943530 for fine-tuning, both on the gain=1.55/damping=0.25 task, seed 1, draw 6, query episode index 1. No primary H100 prediction is nonfinite. Finite predictions can still be very inaccurate.

## Task and support-sampling boundaries

The [complete task table](../../results/cartpole_revalidation_v1/task_boundaries.csv) reports every task and budget, including both favorable and unfavorable cases. At K=100, MAML has lower mean H10 on 7/8 single-factor, 10/12 combination, and 5/8 out-of-range tasks; corresponding H100 counts are 6/8, 9/12, and 6/8. A majority of task wins can coexist with negligible aggregate advantage because a few failures are large.

The following are post-test illustrations, not a subset used for model selection:

| Gain / damping | Group | MAML H10 / fine-tuning | MAML H100 / fine-tuning | Interpretation at K=100 |
| --- | --- | ---: | ---: | --- |
| 0.625 / 0.05 | Single factor | 0.001036 / 0.001388 | 0.456806 / 0.357895 | Better short predictions, worse long predictions |
| 1.05 / 0.05 | Single factor | 0.017967 / 0.017348 | 0.475666 / 0.360167 | Failure exists even near nominal parameters |
| 1.075 / 0.08 | Combination | 0.000296 / 0.000752 | 0.008080 / 0.053047 | Both horizons favor MAML in every seed |
| 1.55 / 0.05 | Out of range | 0.101967 / 0.096788 | 0.879374 / 0.625070 | Both horizons favor fine-tuning in every seed |
| 1.85 / 0.05 | Out of range | 0.092710 / 0.100834 | 0.968788 / 1.158902 | MAML wins despite the larger gain shift |
| 1.55 / 0.25 | Out of range | 0.058288 / 0.050293 | 1.915395 / 1.681664 | Both methods have large long-horizon errors |

Distance from the source parameter range alone is therefore not a complete explanation. Each physical task has its own sampled trajectories. Parameter variation, state/action occupancy, support information, and recursive error accumulation remain confounded in these task associations. The map below describes observed cases; it is not a causal map or a learned decision boundary.

![Task associations](../../results/cartpole_revalidation_v1/task_boundaries.png)

On this independent grid, both methods' group mean H10 and H100 improve monotonically from K=20 to 100 to 200. The earlier "more support can hurt" observation remains true in particular cases, but is not universal. For MAML, among the 30 paired seed/draw comparisons of group mean H100, K=20 to 100 worsens in 1/30 single-factor, 0/30 combination, and 4/30 out-of-range cases. From K=100 to 200, the counts rise to 14/30, 4/30, and 16/30. These counts describe dependent draw comparisons, not 30 independent trained replications.

At K=100, the mean within-seed SD over ten support draws of group mean H100 is 0.0172/0.0088/0.2233 for MAML across the three groups, versus 0.0222/0.0075/0.1778 for fine-tuning. Out-of-range MAML group means range from 0.3227 to 1.2377 across seed/draw pairs. Thus a modest training-seed SD of the draw-averaged result can hide substantial support-sampling sensitivity. Ten draws reuse four support episodes; they do not measure variability across ten independently collected support pools.

## Interpretation and next controlled question

Together with the [sine positive control](sinusoid_reproduction_results.md), the evidence now supports a narrower application claim: exact MAML can provide useful limited-data adaptation on some new physical-dynamics tasks, including the predeclared in-range combinations here. It does not establish universal superiority, globally safe updates, an optimal task distribution, or improved closed-loop control. K=20/100/200 counts transitions, not independent episodes, and is not equivalent to the sine experiment's 5/10/20 independent scalar observations.

The strongest next question is whether support information and query coverage explain the remaining task and rollout failures. First use a predeclared diagnostic with matched state/action probes across dynamics parameters, repeated independently collected support pools, and a support-only identification/context baseline plus a clearly labeled true-parameter oracle. Freeze the current gradient methods for that comparison. Keep a later source-task-diversity intervention separate, because it requires retraining. Consider another robot only under the existing [task suitability criteria](https://github.com/ArthasL1/adaptive-world-models/blob/ca8b8356664d08222244d95f8056490eb3a23c2d/docs/task_suitability.md), rather than selecting an environment for a hoped-for win.

This round does not run those additional experiments. H10 remains the selected objective; H100/tail-aware selection would be a separate intervention. Any future tuning prompted by this report must use development data and reserve another new independent test, since this test has now been inspected. With three training seeds, one simulator, one behavior policy, fixed source checkpoints, and a finite search ending at 20 updates, these are descriptive conditional findings, not statistical significance or a new benchmark claim.

## Verification, cost, and reproduction

Four new checks cover task/episode separation, historical smoke contamination, selector weighting and validation-only input, and seal tampering. Together with the two existing budget-diagnostic checks, all six targeted checks passed; earlier 28 scientific checks remain recorded, for 32 distinct checks across the project. Ruff passes. The analysis recomputes all selections, verifies 25,200 unique test records and their sealed settings, and reads all 30 archived raw-metric CSV files back losslessly. Figures were visually inspected. [verification.json](../../results/cartpole_revalidation_v1/verification.json) records analysis hashes, archive hashes, counts, and source revisions. Provenance includes dependency versions and data manifests with raw-file hashes.

Full validation took 201.406 seconds and independent testing took 195.750 seconds on CPU with one PyTorch thread, including collection in each stage. No source training was performed. Raw trajectories and checkpoints remain local and ignored by Git; metrics, provenance, selected settings, figures, and this report are versioned.

Analysis can be reproduced directly from the retained local run using a new result path:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_revalidation.py --run outputs/cartpole_revalidation_v1 --output results/cartpole_revalidation_analysis_repeat
```

For a full deterministic rerun, use a clean separate checkout with the pinned dependencies and the unchanged source checkpoints/provenance from the earlier single-step study. Preserve the historical source data manifests but do not copy this round's generated validation/test datasets into that rerun workspace. Simply choosing a new output path in the current populated workspace is insufficient: the historical-data audit intentionally rejects reused episode streams and previously seen test tasks. The source model bank must be restored from the retained local artifacts or reproduced using the earlier study's documented commands.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.revalidation validation --output outputs/cartpole_revalidation_v1
.\.venv\Scripts\python.exe scripts/analyze_revalidation.py --run outputs/cartpole_revalidation_v1 --output results/cartpole_revalidation_selection_repeat --selection-only
# Commit the selection-only archive before generating independent-test trajectories.
.\.venv\Scripts\python.exe -m adaptive_world_models.revalidation test --output outputs/cartpole_revalidation_v1
.\.venv\Scripts\python.exe scripts/analyze_revalidation.py --run outputs/cartpole_revalidation_v1 --output results/cartpole_revalidation_repeat
```

A deterministic rerun of these already inspected tasks checks reproducibility; it does not create a new blind test. A future scientific test requires a new versioned protocol with new task pairs and episode streams.
