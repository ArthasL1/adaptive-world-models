# Cartpole Support-budget Diagnostic Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: diagnostic execution and descriptive validation
- Origin Date: 2026-10-19
- Verification Status: completed; 336 original measurements reproduced exactly; 21,600 diagnostic rows verified
- Version Label: budget_diagnostic_v1_results

## Finding

The earlier statement that more support data worsens Cartpole predictions is too broad. At the original update settings, repeating support sampling changes the unseen-combination **mean** from an increasing-error curve to a curve that improves from 20 to 100 samples and then worsens somewhat at 200. However, this does not make the problem disappear: many individual paired draws still worsen, and out-of-range tasks retain a strong nonmonotonic sample-budget effect. Both MAML and ordinary fine-tuning are affected.

The update trajectories also show a generalization problem: fitting the support set longer can reduce its loss while increasing independent query error. Reducing the update rate helps combination-task rollouts but harms the current single-factor validation tasks, so it is not a universally better setting. These findings support revising the validation/task protocol before another source-loss modification. They do not identify a single causal mechanism or establish MAML superiority.

## Fixed design and reproduction check

The [plan](cartpole_budget_diagnostic_plan.md) and [protocol](../../configs/cartpole_budget_diagnostic.json) were committed before execution. The diagnostic started from clean source `62aabb534714da22f1387c7bd3fb5e026576e9b8` after the [sine positive control](sinusoid_reproduction_results.md) completed.

No source model was retrained. We reused seeds 0/1/2 from `outputs/cartpole_multistep_single`, with the same data and checkpoint hashes. For MAML and pooled pretraining, we evaluated 10 nested support draws, budgets 20/100/200, rates 0.1/0.01, and updates 0/1/3/5/10/20. The two validation environments remain distinct from eight previously inspected development-test environments. Queries use separate episodes. More support samples change the mean-loss gradient estimate, not the number of optimization steps.

Draw zero exactly reproduces the earlier support-selection rule. All **336** comparable original H1/H10/H100 metrics match exactly. The full diagnostic contains **21,600 unique records**, completed in 310.9 seconds on CPU, with no nonfinite H100 episodes. Finite errors can still be very large. Original H10 uses 40 eligible starts per environment; H100 uses eight common episode starts, so the horizons have different starting cohorts.

Unless stated otherwise, results below average environments and support draws within each seed and then report the mean +/- sample SD over **three independently trained seeds**. Ten support draws do not create thirty independently trained models. All queries and support pools are shared across training seeds.

## 1. Support sampling changes the apparent sample-size curve

Combination-task H10 NMSE at the original rate 0.1 and 20 updates:

| Method and support cohort | K=20 | K=100 | K=200 |
| --- | ---: | ---: | ---: |
| MAML, original draw | 0.003672 +/- 0.000168 | 0.006450 +/- 0.000492 | 0.023507 +/- 0.001131 |
| MAML, ten-draw mean | 0.033325 +/- 0.002085 | 0.017000 +/- 0.000771 | 0.019407 +/- 0.000950 |
| Fine-tuning, original draw | 0.005573 +/- 0.000038 | 0.005694 +/- 0.000324 | 0.015285 +/- 0.000733 |
| Fine-tuning, ten-draw mean | 0.027895 +/- 0.000840 | 0.012334 +/- 0.000622 | 0.013374 +/- 0.000751 |

MAML's ten-draw H100 means are 1.3981, 0.9209, and 1.0405; fine-tuning's are 1.6183, 0.7492, and 0.8601. MAML's small H10 advantage on the original K=20 draw is not preserved in the ten-draw H10 mean.

The average improvement does **not** imply improvement for most paired draws. For MAML, 18 of 30 seed/draw combinations worsen from K=20 to K=100 in both H10 and H100 after averaging the four combination environments. Larger supports reduce several particularly bad small-support outcomes enough to lower the overall mean. The table below averages training seeds and environments within each fixed draw; these ten rows describe support variability, not ten trained-model replications.

| Support draw | MAML H10, K=20 | K=100 | K=200 |
| ---: | ---: | ---: | ---: |
| 0, original | 0.003672 | 0.006450 | 0.023507 |
| 1 | 0.053817 | 0.011855 | 0.017717 |
| 2 | 0.003844 | 0.033869 | 0.026515 |
| 3 | 0.003997 | 0.017221 | 0.020061 |
| 4 | 0.032601 | 0.013973 | 0.008930 |
| 5 | 0.155664 | 0.032935 | 0.019766 |
| 6 | 0.003325 | 0.014106 | 0.013083 |
| 7 | 0.067337 | 0.007463 | 0.016563 |
| 8 | 0.004789 | 0.016015 | 0.032316 |
| 9 | 0.004207 | 0.016116 | 0.015607 |

Thus, three training seeds with one shared support draw substantially underdescribe evaluation variability. The original draw happened to be among the best at K=20 and K=100, but not at K=200. It was fixed beforehand, not deliberately selected for good performance.

![Support resampling](../../results/cartpole_budget_diagnostic_v1/support_resampling.png)

Validation behaves differently: MAML H10 improves from 0.001457 to 0.000963 to 0.000890 as K increases; fine-tuning improves from 0.002098 to 0.001663 to 0.001566. Single-factor development means also generally improve with larger supports. These counterexamples rule out a universal claim that our implementation intrinsically deteriorates whenever more support data is supplied.

## 2. More updates can improve support fit while harming queries

For combination tasks, MAML, K=100, rate 0.1, averaged over ten support draws:

| Updates | Support delta MSE | Independent query delta MSE | H10 NMSE | H100 NMSE |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0.487769 | 0.317522 | 0.041364 | 1.707416 |
| 1 | 0.214378 | 0.121265 | 0.017592 | 1.130559 |
| 3 | 0.127525 | 0.064890 | 0.009137 | 0.583199 |
| 5 | 0.108191 | 0.059299 | 0.008629 | 0.526361 |
| 10 | 0.088920 | 0.063835 | 0.010601 | 0.616747 |
| 20 | 0.073065 | 0.083186 | 0.017000 | 0.920866 |

After update five, support loss keeps falling while independent one-step and multistep query errors rise. This is evidence of impaired support-to-query generalization along the adaptation path, rather than merely a failure of long-horizon error accumulation. It is consistent with excessive fitting to an unrepresentative support pool, but the experiment does not isolate occupancy shift, model misspecification, and optimization geometry from each other. Update five is a recorded diagnostic snapshot, not a newly selected deployment setting.

At K=100 and 20 updates, changing only the predeclared rate gives:

| Method and group | H10 at 0.1 | H10 at 0.01 | H100 at 0.1 | H100 at 0.01 |
| --- | ---: | ---: | ---: | ---: |
| MAML, validation | 0.000963 | 0.003799 | 0.141393 | 0.270005 |
| Fine-tuning, validation | 0.001663 | 0.003443 | 0.241944 | 0.333828 |
| MAML, combinations | 0.017000 | 0.009520 | 0.920866 | 0.487241 |
| Fine-tuning, combinations | 0.012334 | 0.010518 | 0.749241 | 0.538147 |
| MAML, out of range | 0.017221 | 0.017727 | 0.872040 | 0.686954 |
| Fine-tuning, out of range | 0.017079 | 0.015671 | 0.838057 | 0.577248 |

The smaller rate helps combination rollouts, and at that rate MAML's combination mean is lower than fine-tuning's. However, it worsens both validation metrics for both methods. Promoting it on the basis of already inspected development tests would be test-driven selection. The original validation set contains only two single-factor shifts and does not measure robustness across the full claimed shift types.

Objective mismatch also remains relevant. For pooled fine-tuning on combination tasks, reducing the rate raises query delta MSE from 0.071268 to 0.077712 but lowers H10/H100. For out-of-range MAML, query delta MSE rises from 0.066266 to 0.091194 while H100 improves. Thus, lower one-step error and lower recursive prediction error are distinct targets, even after accounting for support resampling.

![Update sensitivity](../../results/cartpole_budget_diagnostic_v1/update_sensitivity.png)

## 3. The out-of-range failure remains, especially at high actuator gain

For out-of-range MAML at rate 0.1 and 20 updates, H10 means are 0.008780, 0.017221, and 0.017445 for K=20/100/200. In 27 of 30 paired seed/draw comparisons, K=100 worsens both H10 and H100 versus K=20; the corresponding fine-tuning counts are also 27/30. This is a persistent phenomenon in the current development tasks, not just the original support draw.

Exploratory decomposition shows opposite behavior in the two environments. High-gain MAML H10 increases from 0.016108 to 0.033388 to 0.033928, whereas high-damping H10 decreases from 0.001453 to 0.001053 to 0.000962. Their H100 curves show the same opposing directions. This localizes the problem within the existing task set; it does not establish that all gain-shift tasks will behave this way or that task identity is an acceptable test-time tuning signal.

## 4. Initial gradient and coverage diagnostics constrain the explanation

On combination tasks, increasing K from 20 to 200 improves MAML's initial gradient cosine with the full support gradient from 0.939 to 0.997, with the independent one-step query gradient from 0.872 to 0.918, and with the H10 query gradient from 0.821 to 0.862. The support/query angle-histogram L1 distance decreases from 0.777 to 0.577. The mean support-gradient norm decreases slightly, from 2.819 to 2.672; it does not scale linearly with sample count because the loss is averaged.

Therefore, the evidence does not support a blanket explanation that adding samples inherently corrupts the first gradient or multiplies the effective learning rate. Larger supports can improve the initial direction while later updates generalize poorly. These cosine values are local diagnostics, not guarantees about twenty finite updates. Coarse angle coverage does not characterize all velocities, actions, or trajectory dependencies. Query gradients are never used to update the model.

For high-gain out-of-range MAML, initial alignment instead weakens with larger supports: query-H10 cosine falls from 0.648 to 0.569. This is consistent with task-dependent support/query mismatch but is not a causal proof. Fresh episodes and matched state/action probes are needed to distinguish that possibility from extrapolation and model limitations.

## Implication for the research plan

The sine result confirms the intended fast-adaptation behavior under a suitable known task distribution. The Cartpole diagnostic identifies three separate concerns: large support-draw variability, update settings that transfer poorly across shift types, and disagreement between one-step fitting and recursive prediction. None is resolved simply by adding a multi-step outer loss.

The next bounded protocol intervention should broaden **validation task types and support resampling** while keeping source checkpoints and other modeling choices fixed. Generate new validation configurations and episodes, including independent combinations, and reserve a new untouched final grid. First assess whether settings selected there transfer across the claimed regimes. Then isolate source-task diversity or support excitation in separate interventions; do not change all components together. Add a support-only context/identification baseline before treating a new named dataset as inherently suitable for MAML. See [task_suitability.md](https://github.com/ArthasL1/adaptive-world-models/blob/ca8b8356664d08222244d95f8056490eb3a23c2d/docs/task_suitability.md).

## Artifacts and reproduction

All per-environment records, per-seed means, paired budget differences, summary means/SDs, provenance, and PNG/PDF figures are archived under [results/cartpole_budget_diagnostic_v1](../../results/cartpole_budget_diagnostic_v1). The [verification record](../../results/cartpole_budget_diagnostic_v1/verification.json) includes source/checkpoint/data provenance, input and archived-metric hashes, and exact reproduction counts. Two dedicated checks passed before the full run; analysis checks verify record counts, uniqueness, and original metrics. Figures were inspected visually.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.budget_diagnostic --output outputs/cartpole_budget_diagnostic_v1
.\.venv\Scripts\python.exe scripts/analyze_budget_diagnostic.py --run outputs/cartpole_budget_diagnostic_v1 --output results/cartpole_budget_diagnostic_v1
```

Use new paths for reruns. These are retrospective development diagnostics on fixed episodes, not an independent final benchmark, significance test, causal identification study, or control-performance evaluation.
