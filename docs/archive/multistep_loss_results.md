# Multi-step Outer Loss: Three-seed Stability Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: controlled execution and descriptive validation
- Origin Date: 2026-10-18
- Verification Status: VERIFIED for execution, matched controls, and descriptive comparisons
- Version Label: multistep_v4
- Experiment source commit: `c47ff3a2a1db613ac6833ac6fb9e6b6cf3eaa158`

## Outcome

The tested ten-step outer training loss does **not** improve overall post-adaptation 100-step prediction stability. MAML's aggregate mean error increases by 1.14%; its training-seed dispersion decreases, but its mean seed-level p95 and worst episode error increase. Pooled pretraining with the same loss followed by ordinary fine-tuning improves single-factor shifts, but worsens unseen combinations and out-of-range shifts. Its aggregate mean increases by 4.41%, and all three seeds have worse p95 errors.

The matched teacher-forcing control does not show a general gain from additional source labels. Relative to that control, recursive training has some local benefits but still does not improve overall mean H100 error. These results preserve the single-step reference and provide a negative result for this particular loss, horizon, normalization, adaptation regime, and development dataset. They do not show that all multi-step objectives fail.

## Controlled comparison and verification

The [predeclared plan](multistep_loss_plan.md) specifies three conditions, each with seeds 0/1/2 and both source methods: 18 trained fits in total.

| Condition | Source objective | Target adaptation |
| --- | --- | --- |
| Single | Original one-step loss | Original one-step SGD |
| Teacher | One-step losses on all transitions in fragments of up to ten steps | Unchanged |
| Rollout | Differentiable open-loop loss across the same fragments and labels | Unchanged |

The dataset, normalization, architecture, initializations, source task/support/anchor samples, optimizer settings, 1500 iterations, checkpoint selector, and target support/query episodes remain fixed. MAML keeps exact second-order differentiation, 100 source support transitions, and 20 inner updates at learning rate 0.1. Ordinary fine-tuning uses those same deployment settings. The source outer objective changes for both methods; inner losses do not change. All loss conditions retain source **delta** standard deviation normalization; evaluation retains source **state** standard deviation normalization. No loss scaling, horizon weighting, gradient clipping, manifold projection, or adaptation hyperparameter was changed to rescue a result.

Anchors near episode ends have shorter fragments; no fragment crosses an episode or partition boundary. Teacher and Rollout use identical target terms and weights. Their labels appear about 9.55 times as often as in Single, with repeated overlapping fragments; this is extra supervision and computation on the same collected source dataset. Thus Single-to-Rollout includes both the objective change and extra label exposure. Teacher-to-Rollout isolates recursive prediction at the same supervised targets. Target adaptation budgets are identical in all comparisons.

Verification passed:

- All 22 correctness tests, including original-versus-H1 equivalence and analytical multi-step meta-gradients, and Ruff checks.
- A ten-iteration source/validation-only smoke fit for every condition before the committed full matrix.
- All three runs started from the same clean source revision, completed, and used identical manifests and fixed prior-validation deployment settings.
- Actual task, support, and anchor sample-stream hashes match across all three conditions for every method/seed. Teacher/Rollout target counts match exactly.
- The new Single condition exactly reproduces all three v3 fully aligned seeds: final and selected model hashes, logged training losses, primary metrics, long-rollout metrics, episode errors, and adaptation selection.
- Persistence and random-initialization controls are identical across conditions. All long-rollout statistics recompute from episode records, with zero nonfinite predictions at recorded horizons.

The [archive](../../results/cartpole_multistep_v4) contains 5,184 primary metric rows, 2,592 long-rollout aggregate rows, episode details, logs, hashes, checkpoint metadata, paired comparisons, and PNG/PDF figures. Weights and raw trajectories remain in the local ignored directories.

## Main endpoint: 100-step prediction

Budget: 100 target transitions. Each environment contributes the same eight query-episode starts and recorded action sequences; no intermediate true state is fed back. Entries are mean +/- sample SD over three training seeds, after averaging environments within each seed. Lower normalized state MSE is better. The all-environment summary weights each of eight environments equally, rather than each of the three categories equally.

| Method / objective | Single-factor shifts | Unseen combinations | Out-of-range shifts | All environments |
| --- | ---: | ---: | ---: | ---: |
| MAML / Single | 0.1695 +/- 0.0304 | 0.5810 +/- 0.0793 | 1.0436 +/- 0.1683 | 0.5937 +/- 0.0796 |
| MAML / Teacher | 0.1722 +/- 0.0233 | 0.5956 +/- 0.0681 | 1.0260 +/- 0.1495 | 0.5974 +/- 0.0661 |
| MAML / Rollout | 0.1709 +/- 0.0264 | 0.5821 +/- 0.0601 | 1.0671 +/- 0.1063 | 0.6005 +/- 0.0388 |
| Fine-tuning / Single | 0.1801 +/- 0.0351 | 0.4965 +/- 0.0310 | 0.9968 +/- 0.0512 | 0.5425 +/- 0.0353 |
| Fine-tuning / Teacher | 0.1840 +/- 0.0296 | 0.5032 +/- 0.0312 | 1.0599 +/- 0.0347 | 0.5626 +/- 0.0306 |
| Fine-tuning / Rollout | 0.1676 +/- 0.0254 | 0.5229 +/- 0.0365 | 1.0523 +/- 0.0300 | 0.5664 +/- 0.0253 |

Paired Single-to-Rollout differences use the same training seeds:

| Method | Category | Change in mean H100 | Seeds with lower error |
| --- | --- | ---: | ---: |
| MAML | Single-factor | +0.84% | 1/3 |
| MAML | Combinations | +0.19% | 2/3 |
| MAML | Out of range | +2.25% | 1/3 |
| MAML | All environments | +1.14% | 2/3 |
| Fine-tuning | Single-factor | -6.96% | 2/3 |
| Fine-tuning | Combinations | +5.32% | 0/3 |
| Fine-tuning | Out of range | +5.56% | 1/3 |
| Fine-tuning | All environments | +4.41% | 0/3 |

MAML's all-environment paired difference is +0.006779 +/- 0.048101. Its two improving seeds do not offset deterioration in the third. Its smaller SD measures less optimization-seed variability, not lower prediction error or smaller episode tails. Fine-tuning's paired aggregate difference is +0.023928 +/- 0.015361, with all three seeds worse.

At the same Rollout objective, MAML remains worse than fine-tuning on the mean H100 of each category and overall. The between-method aggregate gap narrows because fine-tuning deteriorates more; this is not a MAML improvement over its own Single reference.

![Training objective comparison](../../results/cartpole_multistep_v4/loss_comparison.png)

## Episode tails and worst environments

Compute each p95 by pooling the 64 episode errors **within one seed**, then summarize those three p95 values. The maximum column is the largest single episode error across all three seeds. Counts include 192 episode predictions, which reuse the same 64 episodes across optimization seeds and are not independent population replicates. NMSE > 1 is a descriptive threshold, not a calibrated safety criterion.

| Method / objective | Mean seed p95 +/- SD | Largest episode NMSE | Episodes with NMSE > 1 |
| --- | ---: | ---: | ---: |
| MAML / Single | 2.7603 +/- 0.5374 | 4.7619 | 36/192 |
| MAML / Teacher | 2.7262 +/- 0.3187 | 4.6078 | 40/192 |
| MAML / Rollout | 2.8795 +/- 0.2786 | 5.1284 | 37/192 |
| Fine-tuning / Single | 2.5995 +/- 0.1169 | 4.3654 | 37/192 |
| Fine-tuning / Teacher | 2.8132 +/- 0.0293 | 4.6035 | 35/192 |
| Fine-tuning / Rollout | 2.7878 +/- 0.0195 | 4.9495 | 35/192 |

For MAML, Single-to-Rollout p95 improves only in seed 1: the seed-ordered values change from [2.3853, 3.3761, 2.5197] to [2.8112, 3.1859, 2.6413]. Two seed maxima worsen. Fine-tuning's p95 worsens in **all three seeds**, despite a smaller threshold-exceedance count. Counting exceedances alone would miss the larger severity of the remaining errors.

The worst environment by H100 mean is `test_gain_ood` in every fit of both adapted methods. MAML's seed-ordered worst-environment means change from [1.6458, 2.3127, 2.1237] to [1.8203, 2.1896, 2.1963]. The problematic high actuator-gain extrapolation persists. See [all worst-environment records](../../results/cartpole_multistep_v4/worst_environment.csv) and [per-seed tail records](../../results/cartpole_multistep_v4/episode_tail_statistics.csv).

![Paired seed tail diagnostics](../../results/cartpole_multistep_v4/episode_tails.png)

## What the additional-supervision control shows

Teacher alone increases aggregate H100 error by 0.61% for MAML and 3.70% for fine-tuning, relative to Single. It worsens combination errors in every seed for both methods. Additional overlapping supervision is not sufficient to improve stability in this protocol.

Rollout versus Teacher lowers MAML's combination mean by 2.28% but raises its out-of-range mean by 4.00%; aggregate H100 still increases by 0.53%. Fine-tuning improves single-factor H100 by 8.90% in all three seeds, but worsens combinations by 3.92% in all three; aggregate error rises by 0.69%. The isolated recursive-loss effect is therefore mixed, rather than a consistent gain obscured only by the different data weighting.

## Frozen models and adaptation

The frozen references reveal a useful distinction. The table uses H100 averaged over all eight environments and three seeds.

| Source model | Single, no updates | Rollout, no updates | Single, after updates | Rollout, after updates |
| --- | ---: | ---: | ---: | ---: |
| Pooled | 0.4247 | 0.3929 | 0.5425 | 0.5664 |
| MAML | 1.5148 | 1.3822 | 0.5937 | 0.6005 |

Multi-step pooled training improves the frozen model, but the fixed one-step fine-tuning procedure does not preserve that aggregate advantage. This supports investigating compatibility between source objectives and deployment updates. It does not establish a causal explanation by itself: changing target adaptation would require a separate validation-controlled experiment. For MAML, the outer loss already evaluates the post-update model, yet the tested objective still does not improve its adapted predictions; the pooled-model observation alone cannot explain MAML's result.

Frozen MAML also improves in absolute error, so this experiment does not repeat the previous initialization-collapse explanation for misleading adaptation gains. Nevertheless, frozen MAML remains much worse than the adapted model and the frozen pooled model. Adaptation-harm counts stay at 3/24 environment/seed pairs for MAML and 12/24 for fine-tuning in all three conditions; unchanged harm counts conceal shifts in absolute severity.

## Shorter horizons and support-budget sensitivity

At the primary H10 endpoint, with 40 query starts per environment and budget 100, the means are:

| Method / objective | Single-factor | Combinations | Out of range |
| --- | ---: | ---: | ---: |
| MAML / Single | 0.002445 | 0.006450 | 0.019233 |
| MAML / Teacher | 0.002482 | 0.006556 | 0.019186 |
| MAML / Rollout | 0.002494 | 0.006465 | 0.019726 |
| Fine-tuning / Single | 0.002371 | 0.005694 | 0.019159 |
| Fine-tuning / Teacher | 0.002528 | 0.005788 | 0.019611 |
| Fine-tuning / Rollout | 0.002337 | 0.005934 | 0.020068 |

MAML's primary H10 means worsen slightly in all categories; its out-of-range SD increases from 0.000600 to 0.002089. Fine-tuning improves only the single-factor mean. The full seed summaries retain SDs and all horizons. The common-start long-rollout cohort has different H10 values and must not be conflated with the primary 40-window cohort.

At support budget 20, MAML Rollout improves the single-factor and out-of-range H10 means by 4.93% and 3.63%, but worsens combinations by 2.78%. At budget 200, all three MAML H10 means worsen (+0.42%, +3.27%, +5.32%). For both adapted methods, the unseen-combination H10 mean worsens at every tested budget. These sensitivity results do not establish a broadly better few-shot model or monotonic benefit from more target data.

![Common-start horizon curves](../../results/cartpole_multistep_v4/long_rollout_curves.png)

## Source costs and checkpoint choices

Wall times below are averages per seed from sequential CPU runs with one Torch thread. They are local measurements, not hardware-independent benchmarks. Training losses from different objectives have different scales; compare the common validation metric instead of their raw loss values.

| Source method / objective | Seconds per seed | Selected iterations, seeds 0/1/2 | Outer state-target terms per seed |
| --- | ---: | --- | ---: |
| MAML / Single | 65.83 | 1500 / 1450 / 1350 | 384,000 |
| MAML / Teacher | 68.74 | 1500 / 1450 / 1350 | 3,665,822 / 3,669,049 / 3,668,243 |
| MAML / Rollout | 80.90 | 1500 / 1400 / 1350 | Same as Teacher |
| Pooled / Single | 2.98 | 1400 / 1100 / 1250 | 576,000 |
| Pooled / Teacher | 5.63 | 1400 / 1250 / 1500 | 5,500,534 / 5,500,240 / 5,500,413 |
| Pooled / Rollout | 15.76 | 1400 / 1100 / 1250 | Same as Teacher |

Target terms count supervised state vectors, each with five coordinates, including repeated labels. Original source support-plus-anchor draws remain 984,000 for MAML and 576,000 for pooled training per fit. MAML additionally reuses each support set for twenty inner updates. Rollout increases MAML training wall time by about 23% and pooled training time by about 5.28 times relative to Single. The same collected source data and target adaptation budget do not imply equal source compute.

MAML Rollout's selected validation H10 scores are 0.000898 / 0.000977 / 0.001093, compared with 0.000875 / 0.000928 / 0.000897 for Single. Thus the negative test result is not hiding a clear improvement in the existing validation objective. No H100 test metric or tail statistic was used for checkpoint selection.

## Interpretation and next research decision

Keep Single as the current adapted-model reference. Do not promote this Rollout condition as a stability improvement or claim an established MAML advantage. The supported finding is narrower: ten-step open-loop outer training reduces some seed dispersion and improves the frozen pooled predictor, but fails to improve the post-adaptation long-horizon errors and tails that motivate the project.

A useful next diagnostic would measure how the unchanged one-step adaptation updates alter multistep validation error, by state coordinate and update count, for both source objectives. This would distinguish a damaging deployment update from a source objective that already fails before adaptation. If changing inner objectives, normalization, horizon, or loss weights later, predeclare separate controls and select them only on validation data. No such changes were made in this study.

These are finite-horizon prediction experiments on previously inspected Cartpole development environments with one collection seed. Three optimization seeds do not quantify environment-population or data-collection uncertainty. Short-horizon mean losses do not directly minimize a hundred-step tail risk, and the current data cannot identify a single reason for the failure. No closed-loop control, asymptotic stability, significance, or novelty claim follows. A fresh held-out grid and a second environment are still needed for the main research claim.

## Reproduction

Use the project-local environment and the source revision above. The v2 dataset and v3 full-alignment outputs must be present to reproduce the exact-baseline verification. They are generated by the earlier plans; raw data and tensors are intentionally not committed. For a new run, select unused output paths or a separate checkout; commands refuse to overwrite an existing run.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
foreach ($condition in @('single', 'teacher', 'rollout')) {
    .\.venv\Scripts\awm.exe run --config "configs/cartpole_multistep_$condition.json" --data data/cartpole_coverage_v2 --output "outputs/cartpole_multistep_$condition" --device cpu
    if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $condition" }
}
```

The analysis script is committed with the results, after training. Run it at that results revision against completed runs:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_multistep.py --output results/cartpole_multistep_v4
```

The script refuses an existing analysis directory. It verifies configuration differences, source/data identity, sample streams, legacy reproduction, fixed adaptation, and reconstructed episode statistics before producing tables and figures. `verification.json` records the analysis/helper script hashes, archived input hashes, original checkpoint hashes, and selected/final model-state hashes. Compact artifacts preserve raw run bytes where necessary so their hashes remain valid in Git.
