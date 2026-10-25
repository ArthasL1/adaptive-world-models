# Three-Seed Coverage and MAML Adaptation Diagnostic

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded experiment execution and descriptive analysis
- Origin Date: 2026-10-18
- Verification Status: VERIFIED for execution, recorded controls, and descriptive calculations; no statistical superiority claim
- Version Label: coverage_diagnostic_v2
- Experiment source commit: `fd17118a8788f7c88ac58aeb750436e23cef11b7`

## Main finding

MAML is learning a useful adaptation procedure, but this experiment does not establish an advantage over ordinary pretraining and fine-tuning. Under short training, its weaker initialization accounts for much of the final gap. Longer source training closes that gap under the original adaptation grid. A wider validation search improves unseen-combination predictions for both methods, but favors ordinary fine-tuning and can harm other types of shifts. Adaptation quality must therefore be measured on independent trajectories and multi-step predictions, not inferred from a falling support loss.

The four conditions, including training length and search ranges, were specified in [the diagnostic plan](coverage_diagnostic_plan.md) before the matrix ran. Three independent model/minibatch seeds, 0, 1, and 2, share one fixed collected dataset per protocol. Target support sampling is held fixed across methods and training seeds. The two validation physical configurations alone select checkpoints and adaptation settings. All inspected held-out configurations are now development diagnostics, not an untouched final test.

## What changed and was verified

- Added stratified simulator initial states and separate coverage statistics for support/query trajectories. The new protocol retains 1,200 transitions per configuration: 400 available support transitions and 800 query transitions. Twelve episodes of 100 steps replace six episodes of 200 steps. Every support/query partition covers four initial angle strata.
- Added `maml_frozen`, which uses the selected MAML checkpoint with zero parameter updates. It does not reuse the pooled model. Its predictions are invariant to the displayed target budget.
- Retained exact second-order MAML, disjoint support/query episodes, source-only normalization, the same target samples across methods, and strictly open-loop evaluation.
- Completed 18 trained model fits: two source methods, three seeds, and three trained conditions. The fourth condition reuses the 1500-iteration checkpoints. Recorded 6,912 primary metric rows and 864 retrospective adaptation diagnostic rows.
- All 11 correctness tests and Ruff checks pass. All 480 previously recorded seed-zero metric rows reproduce exactly on the regenerated original dataset. The original simulator arrays were independently checked for equality. The upstream dm_control/NumPy deprecation warning remains, with no failed assertion.
- All four experiment provenance records identify a clean source checkout. Compact results, validation candidate scores, logs, checkpoint hashes, normalization values, and figures are preserved in [the result archive](../../results/cartpole_diagnostic_v2). Raw trajectories and model weights remain local in ignored directories.

## Data coverage

Across nine training configurations, the original support and query pools contain no upright samples, defined as cos(theta) > 0.8. The new support pools contain 14.89% upright transition inputs and the new query pools contain 15.51%. Per-environment occupied angle bins increase from 2-5 to 8-11 of 12 for support, and from 2-6 to 10-12 for query. These are the complete collection statistics; the earlier three-environment reset probe had different seed allocation and higher upright fractions.

Coverage is broader, not uniform. Four support episodes can still differ appreciably from eight query episodes. For example, the fixed 100-transition support sample for the high-gain out-of-range environment has 6% cart-boundary samples (abs(x) > 1.7), while its 800 query transitions have none. The held-out damping environment has 1% versus 0%. These are distribution diagnostics, not evidence that boundary contacts alone cause the observed failures.

Changing resets also changes query trajectories and normalization. For example, the source standard deviation of cos(theta) changes from 0.1012 to 0.7128. Therefore, the absolute errors below cannot be compared across the original and broad datasets as a causal estimate of coverage benefit. Comparisons among the three broad-data conditions use identical data and normalization.

## Results at 100 target transitions and horizon 10

Values are environment means within each seed, then mean +/- sample SD over three training seeds. Lower normalized state MSE is better. Each split has two, four, and two physical configurations respectively. SD measures training variability on fixed data; it is not a confidence interval or environment-population uncertainty.

The primary unseen-combination comparison is:

| Condition | Pooled + fine-tuning | MAML + adaptation | MAML relative error gap |
| --- | ---: | ---: | ---: |
| Original data, 300 iterations | 0.09989 +/- 0.02320 | 0.12204 +/- 0.03096 | +22.17% |
| Broad data, 300 iterations | 0.01447 +/- 0.00052 | 0.01529 +/- 0.00066 | +5.63% |
| Broad data, 1500 iterations | 0.01021 +/- 0.00016 | 0.01011 +/- 0.00020 | -1.00% |
| Same 1500 checkpoints, expanded validation grid | 0.00580 +/- 0.00037 | 0.00673 +/- 0.00048 | +15.92% |

The small MAML advantage in the third row appears in all three paired seeds, but the fourth row favors fine-tuning in all three. Neither is a significance claim. The paired mean error differences and their SDs are -0.0001025 +/- 0.0000643 and +0.0009238 +/- 0.0003552, respectively. Under the original data, seed 2 reverses the average ranking, illustrating the instability of the first small pilot.

The expanded validation grid selects learning rate 0.1 and 20 updates for both trained methods in every seed; the original grid selected 0.05 and 5 updates. The step count remains at the expanded grid boundary, so convergence or optimal tuning has not been established. We retain this validation-selected result rather than choosing the test-favorable grid.

Results for all three shifts using those expanded-grid choices are:

| Method | Single-factor shifts | Unseen combinations | Out-of-range shifts |
| --- | ---: | ---: | ---: |
| Frozen pooled model | 0.00147 +/- 0.00005 | 0.01508 +/- 0.00065 | 0.01791 +/- 0.00112 |
| Pooled + fine-tuning | 0.00238 +/- 0.00011 | 0.00580 +/- 0.00037 | 0.01927 +/- 0.00140 |
| Frozen MAML | 0.00141 +/- 0.00011 | 0.01550 +/- 0.00048 | 0.01772 +/- 0.00014 |
| MAML + adaptation | 0.00293 +/- 0.00038 | 0.00673 +/- 0.00048 | 0.01961 +/- 0.00193 |

![Initialization and adaptation](../../results/cartpole_diagnostic_v2/initialization_and_adaptation.png)

Persistence, random initialization plus adaptation, every budget (20/100/200), every horizon (1/5/10/20), and every seed/environment are retained in the CSV files. The random-initialization baseline still shares source normalization and is not a strict target-only learner.

## Why MAML initially trails, and what remains unresolved

**1. Short training leaves a weaker initialization.** On broad-data unseen combinations at 300 iterations, frozen MAML has error 0.022085 versus 0.020987 for the frozen pooled model: an initial deficit of 0.001097. Adaptation reduces MAML error by 0.006798 versus 0.006515 for pooled training. Thus MAML gains slightly more from the available updates but still finishes 0.000814 worse. This exact decomposition isolates initialization quality from update benefit; it does not explain which optimization mechanism caused the initialization difference.

**2. Source training length matters.** On the same broad dataset with the same original adaptation grid, extending training from 300 to 1500 iterations reduces MAML unseen-combination error from 0.015287 to 0.010109 and removes its initial short-run deficit relative to fine-tuning. All broad-data 300-iteration checkpoints are selected at the final iteration. Longer-run selected iterations are 1100/1350/850 for pooled training and 1500/1200/1500 for MAML. This supports a short-training limitation; it does not prove either method has converged. Mean source-training time per seed is 2.73 seconds for pooled training and 11.36 seconds for MAML at 1500 iterations on this CPU setup. Equal outer iterations are not equal computation.

**3. More updates can overfit the support trajectories.** At learning rate 0.1, MAML's single-factor support delta NMSE decreases from 0.11843 to 0.09525 over 20 updates, while independent-query delta NMSE rises from 0.01151 to 0.01543. Horizon-10 error rises from 0.001413 to 0.002929. The held-out damping configuration drives this aggregate deterioration; the held-out gain configuration improves. This is an observed support/query generalization failure, consistent with overfitting a small, unevenly covered support set. It is not a proof that all environments should receive fewer updates.

**4. Better one-step prediction can coexist with worse rollouts.** For out-of-range shifts, MAML query delta NMSE decreases from 0.11629 to 0.08346, yet horizon-10 state error increases from 0.01772 to 0.01961. This is not solely an artifact of different delta/state normalization: on identical rollout start points, one-step state NMSE also decreases from 0.000280 to 0.000220. The high-gain configuration's horizon-10 error worsens while the high-damping configuration improves. This directly motivates evaluating a multi-step objective and rollout stability; it does not identify a unique cause of accumulated model error.

**5. The meta-training and deployment updates are mismatched.** MAML is trained through three updates at learning rate 0.01 with 32 support samples, but the expanded validation selection applies twenty updates at 0.1 to 100 samples. The source checkpoint criterion is one-step error, whereas adaptation selection and the headline result use horizon 10. These are documented design mismatches and plausible contributors, not causal findings from this experiment. Two single-factor validation environments also cannot guarantee a setting that transfers uniformly to combinations and out-of-range shifts.

![Adaptation path diagnostics](../../results/cartpole_diagnostic_v2/adaptation_diagnostics.png)

These diagnostic test curves were generated after the four-condition comparison. They explain outcomes and do not choose the reported learning rates, update counts, or checkpoints. The strongest positive statement supported here is that MAML adaptation lowers unseen-combination error by 56.60% relative to its own frozen initialization after longer training and validation retuning. Ordinary fine-tuning still produces a lower final error in that setting.

## Next research step

Keep MAML as the primary method and test whether its adaptation objective produces stable multi-step predictions. First compare one-step versus horizon-10 checkpoint selection under otherwise fixed training. Then align meta-training and deployment update settings, and compare one-step versus multi-step adaptation losses under the same target-transition budget. Apply comparable validation searches to pooled fine-tuning. Increase independent support-trajectory coverage and collection seeds before making a generalization claim. Freeze a new final environment grid before selecting methods using this development diagnostic.

## Reproduction

Run from the repository root using the project environment. Every output directory must be new.

```powershell
.\.venv\Scripts\awm.exe collect --config configs/cartpole_official_3seeds.json --data data/cartpole_official_3seeds
.\.venv\Scripts\awm.exe collect --config configs/cartpole_coverage_300.json --data data/cartpole_coverage_v2
.\.venv\Scripts\awm.exe run --config configs/cartpole_official_3seeds.json --data data/cartpole_official_3seeds --output outputs/cartpole_official_3seeds
.\.venv\Scripts\awm.exe run --config configs/cartpole_coverage_300.json --data data/cartpole_coverage_v2 --output outputs/cartpole_coverage_300
.\.venv\Scripts\awm.exe run --config configs/cartpole_coverage_1500.json --data data/cartpole_coverage_v2 --output outputs/cartpole_coverage_1500
.\.venv\Scripts\awm.exe evaluate --config configs/cartpole_coverage_1500_retuned.json --data data/cartpole_coverage_v2 --checkpoints outputs/cartpole_coverage_1500 --output outputs/cartpole_coverage_1500_retuned
.\.venv\Scripts\python.exe scripts/analyze_diagnostics.py --output outputs/cartpole_diagnostic_analysis_repeat
```

The analysis script verifies original seed-zero metric reproduction, frozen-control invariance, and the algebraic gap decomposition. Its SHA-256 is stored in `verification.json`. Experiment provenance refers to the clean experiment source commit; the analysis script and this interpretation are recorded in the subsequent result commit.
