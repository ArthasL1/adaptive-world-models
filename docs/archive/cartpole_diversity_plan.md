# Fixed-Data Source Task Diversity

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded controlled experiment
- Origin Date: 2026-10-21
- Verification Status: design fixed before full execution; tests and validation-only smoke precede training
- Version Label: cartpole_diversity_v1

## Question and primary outcomes

Does a denser set of source dynamics tasks improve exact MAML at K=20 on out-of-range target environments, under fixed source transition and training-update budgets? Primary outcomes are the out-of-range H100 endpoint mean, seed-wise episode p95, and maximum at K=20. Also report K=100/200, single-factor and combination shifts, H10, threshold-one exceedances, every individual H100 outcome, and matched ordinary fine-tuning. Lower mean alone is not improved tail stability.

This follows the sealed context comparison, where K=20 out-of-range MAML lost to fine-tuning in every seed. Do not reuse those observed test pairs to select this intervention. Keep MAML as the primary method and preserve all negative results. No new architecture, loss, adaptation rate, or source combination exposure is introduced.

## Two source allocations

| Property | tasks9 | tasks25 |
| --- | --- | --- |
| Distinct physical configurations | 9 original anchors | Same 9 anchors plus 16 new axis-only configurations |
| Total source transitions | 10,800 | 10,800 |
| Source support / query transitions | 5,400 / 5,400 | 5,400 / 5,400 |
| Episode length | 50 transitions | 50 transitions |
| Episodes across all tasks | 216 | 216 |
| Nominal task data | 24 episodes, 1,200 transitions | Identical 24 episodes, 1,200 transitions |
| Other task data | 24 episodes each | 8 episodes each |
| Nominal / gain / damping source mass | 1/9, 4/9, 4/9 | Identical |
| Gain range / damping range | [0.6, 1.4] / [0, 0.2] | Identical |
| Joint factor changes in source | None | None |

Use the original nine parameter anchors. Split each of the eight non-nominal anchor strata into three children: the original parameter and two new nearby values, given in the [configuration](../../configs/cartpole_diversity.json). The nominal stratum remains a single physical task. This yields 25 distinct tasks, not 27. Each parent retains 1,200 transitions and equal sampling probability. Gain/damping first moments, ranges, and factor-type mass match between allocations. Higher moments need not match: this is a denser parameter discretization, not a distribution-free manipulation of a scalar task count.

Each parent has 24 fixed episode slots. Slots 0:12 are source support and 12:24 source query. In tasks25, each non-nominal child receives four support slots and four query slots, each containing all four reset strata. In tasks9, all slots retain the original parameter. Identical slot seeds give paired initial states and held actions across conditions. The 4,400 transitions whose parameters are unchanged are copied exactly, and all source actions are checked to match by slot. Each condition receives 10,800 unique transitions; reuse between conditions reduces actual simulation calls but does not change either model's data budget.

This requires a newly trained nine-task baseline. Historical source episodes were 100 steps with a 1:2 support/query partition; both current arms instead use 50-step episodes and a 1:1 partition so the dense allocation retains complete reset-stratum coverage in both partitions. Uniform held actions, stratified reset policy, and action hold five remain fixed. Target collection and H100 evaluation remain 100 steps. Do not attribute differences from historical model scores solely to task diversity.

## Common normalization and paired optimization

Fit state/delta normalization once on the 4,400 common source transitions, all within each arm's 10,800-transition budget. No target data or additional calibration trajectories enter normalization. Use the same resulting buffers in both arms, including the state scales used to score all predictions. This avoids a condition-specific denominator or effective learning-rate change. The calibration subset has higher nominal-task weight than the full source pool; it is identical in both arms.

Keep the 4,933-parameter residual 64-64 Tanh MLP, normalized single-step delta loss, 1,500 Adam updates at 0.001, meta-batch four, gradient clipping five, source support K=100, source query 64, and full second-order MAML with 20 inner updates at 0.1. Ordinary pretraining keeps 96 examples per task draw and the same architecture. Target fine-tuning and MAML both retain 20 updates at 0.1 for all budgets.

For each training seed 0/1/2, initialize both arms and both methods identically. At each iteration choose four distinct parent strata, then a child index within each non-nominal parent; tasks9 maps every child to the anchor. The parent/child draw sequence is identical across conditions and methods. Per-parent/iteration transition RNGs prevent pool-size-dependent random-number consumption from changing later task draws. Record task-schedule and actual-data digests separately: actual sampled data should differ under the intervention.

For each arm/seed, MAML draws 984,000 transitions and receives 384,000 outer query loss terms; pooled training draws 576,000 direct loss examples. These budgets match across source allocations within each method, not between MAML and pooled training. MAML's inner computations are also identical across allocations. Measure wall-clock cost; do not equate matched updates with identical runtime.

## Validation, independent testing, and controls

Freeze 14 new validation and 28 new test parameter pairs before training. Audit all target pairs against historical manifests and all planned source pairs. Source parameters may intentionally recur across studies, but source trajectory streams are new. Added source configurations stay on the single-factor axes and do not extend the parameter bounds.

Each target task has 20 independent 100-step episodes: three disjoint four-episode support pools followed by eight shared query episodes. K=20/100/200 samples are nested within each pool and identical across all methods, allocations, and seeds. Validation checkpoint selection remains balanced single-factor/combination H10 at K=100, every 50 iterations, using three support pools and the earlier 40-start window20/stride20 cohort. Use the earliest minimum; no adaptation sweep and no out-of-range test selection.

Select both MAML and pooled checkpoints under this identical validation rule. Seal all twelve selected model checkpoints, normalization/initialization hashes, source/validation files, code, and validation records in a committed archive before collecting fresh test data. Evaluate adapted MAML, ordinary fine-tuning, frozen MAML, and frozen pooled models for each allocation. Source-model training seeds and support pools are different replication levels. All three seeds share the source dataset; this does not measure source-collection variability.

## Integrity and bounded execution

Audit explicit episode seeds for variable-size source files, not the legacy fixed-size file-index formula. Validate equal data counts, support/query disjointness, reset strata, physical ranges/means, no source combination tasks, normalization equality, initial-state equality, and matching parent/child schedules. Reuse the existing tested exact-MAML core and strictly open-loop evaluator.

The smoke uses both full source allocations with separate source seed 340100101, two validation-only target tasks at seed 360100101, eight training updates, one trained seed, and every evaluation path. It cannot access final test tasks. Full source seed is 300100101, validation seed 310100101, and test seed 330100101. Each full stage has a 2,400-second bound and requires a clean committed source checkout. Preserve failures; never silently stop or overwrite runs.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m adaptive_world_models.diversity_run train --smoke --output outputs/cartpole_diversity_smoke_v1 --data data/cartpole_diversity_smoke_v1
.\.venv\Scripts\python.exe -m adaptive_world_models.diversity_run train --output outputs/cartpole_diversity_v1
# Archive and commit selection before collecting the new test tasks.
.\.venv\Scripts\python.exe -m adaptive_world_models.diversity_run test --output outputs/cartpole_diversity_v1
```

Report three-seed means and sample SD, matched seed contrasts, support-pool variability, and all unfavorable tails. No significance claim from three training seeds, and no claim that this custom simulator intervention is a new official benchmark. Raw data and weights remain local; English reports, compact metrics, provenance, and figures are versioned. Recollection with the same streams is rejected in this workspace; retained outputs support reanalysis.

## Pre-execution verification

The two-allocation validation smoke completed all four training paths and sixteen evaluation rows, with finite H100 errors and no test collection. All 10,800 paired source action transitions and their episode initial states match exactly. The full suite initially passed 53 checks; after adding an explicit pairing invariant, all nine diversity tests and then the full 54-test suite passed before full execution. Ruff passes for the added implementation and tests. The smoke and its provenance remain under `outputs/cartpole_diversity_smoke_v1`; its different source streams and two target pairs are included in historical audits.
