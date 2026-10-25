# Checkpoint Alignment, Adaptation Alignment, and Rollout Stability

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: controlled execution and descriptive validation
- Origin Date: 2026-10-18
- Verification Status: VERIFIED for execution and controlled comparisons; no significance or general stability claim
- Version Label: alignment_v3
- Experiment source commit: `475c283a08e4597eb18a22e806db0912584b849e`

## Outcome

Aligning MAML's deployment updates with meta-training modestly improves mean 10-step test error, but does not consistently improve 100-step prediction stability. Changing checkpoint selection alone has little effect. Increasing the source support set alone also has little effect. Full alignment substantially improves validation error, yet the corresponding test improvement is small and mixed across seeds. On unseen parameter combinations, the 100-step mean error gets worse.

The study preserves MAML as the primary method. The evidence points toward testing the multi-step **training objective** next, rather than claiming that checkpoint selection or update alignment has solved long-rollout error accumulation.

## Controlled design

All four conditions use seeds 0/1/2, the same broad-coverage dataset, 1500 outer iterations, identical architecture and normalization, identical target support samples, and disjoint support/query episodes. There are 24 trained model fits: two source methods per condition and three seeds. MAML uses exact second-order gradients. See [the plan fixed before execution](alignment_plan.md).

| Condition | Checkpoint horizon | Source support size | MAML inner learning rate | Inner steps |
| --- | ---: | ---: | ---: | ---: |
| A: matched H1 reference | 1 | 32 | 0.01 | 3 |
| B: H10 selector only | 10 | 32 | 0.01 | 3 |
| C: support size aligned | 10 | 100 | 0.01 | 3 |
| D: full update alignment | 10 | 100 | 0.1 | 20 |

Every condition evaluates pooled/MAML adaptation at learning rate 0.1 for 20 steps, fixed from the previous validation search. No new test-driven or validation-driven search is performed after changing checkpoints. Checkpoint scoring uses those deployment settings and 100 validation support samples in every condition. H1 and H10 selectors share exactly the same query start points. Pooled training always draws 96 source transitions per task. Nested MAML support sampling preserves the query/task random stream when the support size changes.

The new H1 reference differs from the previous legacy reference in these shared controls: deployment-matched checkpoint updates, matched validation starts, and nested source sampling. Compare A/B/C/D within this matrix; differences from the previous report are not isolated effects of the new checkpoint horizon.

## Verification

- All 16 correctness tests pass, including analytical exact-MAML gradients through 1/3/20 inner steps, matched checkpoint windows, nested source sampling, and open-loop 100-step prediction. Ruff passes.
- A source/validation-only 20-iteration smoke run verified the full update regime before the matrix ran.
- A and B have identical final model-state hashes and identical logged training losses, for both methods in every seed. Thus their comparison changes checkpoint selection, not source optimization.
- Pooled final model states match in all four conditions. Selected pooled models match exactly across B/C/D. The analysis also checks the precise configuration differences, identical dataset manifests, and fixed evaluation update settings.
- Every run started from a clean source checkout. All runs completed; no nonfinite episode predictions occurred at any recorded long-rollout horizon.
- Archived 6,912 primary metrics, 3,456 long-rollout aggregate rows, episode-level errors, all selection scores, training logs, source/checkpoint hashes, and analysis tables in [the result directory](../../results/cartpole_alignment_v3). Raw simulation data and checkpoint weights remain local.

## Primary 10-step results

Budget: 100 target transitions. Values are mean +/- sample SD across three training seeds after averaging environments within each seed. Lower normalized state MSE is better. The primary evaluation uses 40 query starts per environment.

| Model/condition | Single-factor shifts | Unseen combinations | Out-of-range shifts |
| --- | ---: | ---: | ---: |
| MAML A | 0.002762 +/- 0.000285 | 0.006610 +/- 0.000184 | 0.019496 +/- 0.001866 |
| MAML B | 0.002847 +/- 0.000307 | 0.006627 +/- 0.000248 | 0.019693 +/- 0.001731 |
| MAML C | 0.002811 +/- 0.000255 | 0.006605 +/- 0.000197 | 0.019626 +/- 0.001767 |
| MAML D | 0.002445 +/- 0.000448 | 0.006450 +/- 0.000492 | 0.019233 +/- 0.000600 |
| Pooled + fine-tuning, B/C/D | 0.002371 +/- 0.000322 | 0.005694 +/- 0.000324 | 0.019159 +/- 0.001886 |

The isolated C-to-D update-alignment contrast reduces the three mean errors by 13.0%, 2.35%, and 2.00%. Each split improves in two of the three paired seeds, not all three. The paired unseen-combination difference is -0.000155 +/- 0.000689. Fully aligned MAML remains worse than the fixed fine-tuning baseline on each split's primary mean. These descriptive numbers do not establish statistical superiority or failure of MAML in general.

The A-to-B checkpoint change slightly worsens the primary MAML means by 3.05%, 0.25%, and 1.01%. The B-to-C support-size change reduces them by only 1.25%, 0.33%, and 0.34%. Small changes of checkpoint score or sample count alone do not resolve the original gap in this setting.

## Independent long-rollout diagnostic

Use one start at the beginning of each of eight disjoint query episodes per environment, with the same starts at horizons 1/5/10/20/50/100. No intermediate true states are fed back. This cohort differs from the 40-start primary evaluation, so do not directly equate their H10 means. The following table reports horizon 100 at budget 100.

| Model/condition | Single-factor shifts | Unseen combinations | Out-of-range shifts |
| --- | ---: | ---: | ---: |
| MAML A | 0.1979 +/- 0.0376 | 0.5318 +/- 0.0385 | 1.0885 +/- 0.0840 |
| MAML B | 0.1869 +/- 0.0228 | 0.5279 +/- 0.0483 | 1.1051 +/- 0.0673 |
| MAML C | 0.1963 +/- 0.0377 | 0.5329 +/- 0.0403 | 1.1022 +/- 0.0719 |
| MAML D | 0.1695 +/- 0.0304 | 0.5810 +/- 0.0793 | 1.0436 +/- 0.1683 |
| Pooled + fine-tuning, B/C/D | 0.1801 +/- 0.0351 | 0.4965 +/- 0.0310 | 0.9968 +/- 0.0512 |

For C-to-D, mean H100 error improves by 13.7% on single-factor shifts and 5.3% out of range, but worsens by 9.0% on unseen combinations. Only one of three paired seeds improves on the combination and out-of-range groups. The latter mean improves because one favorable change outweighs the other two; its SD increases from 0.0719 to 0.1683. The unseen-combination paired difference is +0.0480 +/- 0.0838. Full alignment therefore does not deliver consistent long-rollout stability.

![Controlled alignment comparison](../../results/cartpole_alignment_v3/alignment_comparison.png)

![Common-start horizon curves](../../results/cartpole_alignment_v3/long_rollout_curves.png)

## Why the adaptation-harm count is insufficient

At horizon 100, the number of environment/seed pairs whose adapted mean error exceeds their own frozen model is 11/24 for A, 12/24 for B, 11/24 for C, and 3/24 for D. This apparent improvement must be interpreted alongside the much weaker frozen initialization in D.

For unseen combinations, frozen MAML's H100 mean increases from 0.5821 in C to 1.7074 in D, while its adapted error increases from 0.5329 to 0.5810. Thus a much larger reduction relative to its own frozen model coexists with a worse final prediction. At primary H10, the same frozen error increases from 0.01596 to 0.04136. Full alignment produces a model more dependent on adaptation; it does not make the unadapted model a stronger predictor. The meta-objective optimizes post-adaptation query loss, so it does not directly enforce good zero-update predictions.

Absolute tail diagnostics also fail to show uniform improvement. There are 192 long-rollout episodes per method across the three seeds and eight environments; these are not independent population replicates.

| H100 tail statistic | MAML C | MAML D |
| --- | ---: | ---: |
| Episodes with NMSE > 1 | 35 / 192 | 36 / 192 |
| Largest recorded episode NMSE | 4.7139 | 4.7619 |
| Per-seed global episode p95, seed 0 | 2.8862 | 2.3853 |
| Per-seed global episode p95, seed 1 | 3.1830 | 3.3761 |
| Per-seed global episode p95, seed 2 | 2.7351 | 2.5197 |

Each p95 is computed from all 64 environment/episode errors within one seed, not by averaging environment percentiles. The threshold of 1 is a descriptive normalized-error scale, not a safety threshold. Zero nonfinite predictions indicates numerical completion only; it is not evidence of accurate or asymptotically stable rollouts.

## Budget sensitivity, validation transfer, and cost

The fully aligned training support size is 100. At budgets 20 and 200, support size is deliberately unmatched. Outcomes are strongly nonuniform: at budget 20, C-to-D improves combination H10 error from 0.00640 to 0.00367, but worsens single-factor error from 0.02843 to 0.04781. At budget 200, combination error worsens from 0.01814 to 0.02351, while single-factor error improves. All these results are retained. More support samples do not monotonically improve prediction under the current fixed update rule and sampled trajectories.

Mean selected validation H10 error falls from approximately 0.002081 in C to 0.000900 in D, a much larger improvement than the held-out combination mean. Two validation environments are insufficient to establish uniform transfer to every shift. This discrepancy motivates checking objective and distribution coverage, but does not identify either as the unique cause.

Mean MAML training-loop time per seed increases from 18.81 seconds in C to 103.43 seconds in D, about 5.5 times longer. The pooled loop takes about 3.83 seconds. These CPU timings include periodic validation and exclude process startup, final evaluation, and plotting. C and D draw the same number of source transitions per outer batch; D repeatedly uses them in twenty inner updates instead of three. A/B use smaller source support sets. The comparison is not compute matched. D selects checkpoints at iterations 1500/1450/1350; optimization convergence has not been established.

## Interpretation and next experiment

The two requested changes have now been isolated. Checkpoint-horizon alignment alone is insufficient. Matching the inner update regime improves short-horizon means somewhat, but generalization across shifts, seed-to-seed reliability, and long-horizon tails remain unresolved. Three optimization seeds on one collected dataset describe training variability only. All inspected environments are development diagnostics; this is not an untouched final-test result, a control-return benchmark, or a proof of general stability.

The next controlled experiment should change the **outer query loss** from one-step prediction to a short open-loop multi-step loss, while keeping the aligned update regime fixed. Give pooled training a corresponding multi-step-loss baseline and preserve the same transition budget and evaluation protocol. Retain both absolute error and frozen-model controls so a weaker initialization cannot masquerade as better stability. Treat this as a hypothesis to test, not a promised improvement. A fresh final environment grid and independent collection seeds remain necessary before a main-study claim.

## Reproduction

Run from the repository root. The broad dataset already exists; each output directory must be new.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\awm.exe run --config configs/cartpole_alignment_h1.json --data data/cartpole_coverage_v2 --output outputs/cartpole_alignment_h1
.\.venv\Scripts\awm.exe run --config configs/cartpole_alignment_h10.json --data data/cartpole_coverage_v2 --output outputs/cartpole_alignment_h10
.\.venv\Scripts\awm.exe run --config configs/cartpole_alignment_support.json --data data/cartpole_coverage_v2 --output outputs/cartpole_alignment_support
.\.venv\Scripts\awm.exe run --config configs/cartpole_alignment_full.json --data data/cartpole_coverage_v2 --output outputs/cartpole_alignment_full
.\.venv\Scripts\python.exe scripts/analyze_alignment.py --output outputs/cartpole_alignment_analysis_repeat
```

The analysis script verifies the controlled contrasts and reproduces all summaries and figures. Its SHA-256 and every archived top-level source artifact hash are recorded in `verification.json`. The experiment commit is recorded above; the analysis script and interpretation are versioned in the subsequent results commit.
