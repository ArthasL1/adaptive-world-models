# Cartpole Source-Exposure Control: Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: authorized bounded experiment, descriptive analysis, and course report update
- Date: 2026-10-25
- Status: completed; no new method or further experiment is proposed
- Protocol revision: `8d3c54a8e6497ab058fdc4638a699080062289eb`
- Committed validation selection: `0c40200267bd05cfb26abc08adc99b6eec28b00c`
- Plan: [fixed protocol](cartpole_fairness_plan.md)
- Evidence: `../../results/cartpole_fairness_v1`; raw arrays and weights remain local

## Answer to the fairness question

Matching ordinary pretraining's full source-draw budget to MAML does not produce
a consistent improvement in H100 mean or tails. At the primary out-of-range
K=20 endpoint, the matched pooled model lowers mean error by 0.79% but raises
p95 by 2.98% relative to the old pooled model. At K=100, mean and p95 increase
0.20% and 2.36%. All three seed averages show the p95 deterioration at both K.
These are descriptive outcomes under the inherited checkpoint-selection rule,
not a claim that larger source batches cannot help.

MAML retains a conditional positive application result. At K=100 on combination
tasks, its mean and p95 are 24.85% and 8.79% lower than matched-draw fine-tuning,
with all three seed averages agreeing. Collection agreement is weaker, and the
mean cell maximum is 34.85% worse. The primary K=20 comparison favors ordinary
fine-tuning in every group and seed average for both mean and p95. The course
story is useful adaptation with a clear support-size and tail boundary.

## What changed and what stayed fixed

Only the pooled per-task source batch changes, from 96 to 164. All arms retain
the same nine-task training arrays (10,800 unique transitions), original
source-only normalization, residual width-64 Tanh network, one-step loss, Adam
rate 0.001, four tasks per update, norm-5 clipping, 1,500 updates, and seeds 0/1/2.
Initial weights and task schedules are paired. MAML's three selected models are
unchanged. Historical source data, experiments, and checkpoints are unchanged.

| Full training budget per seed | MAML | Pooled-96 | Pooled-164 |
| --- | ---: | ---: | ---: |
| Source transition draws | 984,000 | 576,000 | 984,000 |
| Direct outer-loss target terms | 384,000 | 576,000 | 984,000 |
| Optimizer updates | 1,500 | 1,500 | 1,500 |
| Source draws per task/update | 100 support + 64 query | 96 | 164 |

Draw counts count sampling, not repeated reuse in MAML's 20 inner updates.
Matching counts does not equalize computation or support/query label roles.
Increasing a pooled batch also changes gradient averaging; exposure and batch
size are coupled by the requirement to hold update count fixed.

All three pooled-96 replays exactly reproduce historical selected and terminal
weights, initialization, task/sample streams, all 30 logged training losses and
validation scores, and selected iterations. Pooled-164 completes 1,500 updates
and saves terminal Adam state. The selection rule remains H10, K=100, rate
0.1/20, every 50 updates, on the original 14 validation configurations with three
support pools. Selected iterations for seeds 0/1/2 are:

| Model | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Fixed MAML | 1050 | 1200 | 1150 |
| Pooled-96 | 1150 | 1100 | 900 |
| Pooled-164 | 1150 | 1400 | 900 |

The matched quantity is the full available training budget. The selected weights
can come from different iterations and therefore need not have consumed equal
draws at the instant they were saved. This is an exposure comparison under a
fixed validation policy, not a fixed-iteration or H100-optimal checkpoint test.

## Validation selection and untouched test

Adaptation selection reuses the independent conservative study's 18 validation
tasks and three support/query collections. No test outcomes select settings.
The 17 candidates are zero updates and four rates (0.001, 0.01, 0.05, 0.1) crossed
with four step counts (1, 5, 10, 20). Each method/K shares one setting across seeds.
Selection averages paired H100 mean/p95 ratios to its own frozen model with
equal group/seed/collection weights. A candidate is ineligible if any group and
metric ratio, averaged over seeds/collections, exceeds 1.10. Ties prefer fewer
updates then a smaller rate. This is a validation guard, not a test guarantee.

| Model | K=20 rate / steps | K=100 rate / steps |
| --- | --- | --- |
| MAML | 0.05 / 10 | 0.05 / 20 |
| Pooled-96 | 0.001 / 5 | 0.01 / 5 |
| Pooled-164 | 0.001 / 10 | 0.01 / 5 |

The full validation archive and selections were committed before test collection.
The test contains 28 new physical pairs: eight single-factor, twelve combination,
and eight out-of-range tasks. They were predeclared by shifting the previous
conservative grid's nonnominal parameters by 0.0049. Historical pairs and stream
seeds were checked for reuse. This tests fresh configurations within a known
family, not a new family of distribution shift.

Three independent collections use seeds 1610100101, 1620100101, and 1630100101;
support sampling uses 1710100101. Each task/collection has four support-pool and
eight separate query episodes, all 100 steps: 100,800 new transitions in total.
K=20/100 nested support samples and queries are identical across arms and model
seeds. K counts labels consumed by adaptation, not the 400-transition support
pool or total collection cost.

Each arm retains frozen, legacy rate-0.1/20, validation-selected, and fixed-old-
choice controls. In the last control, both pooled arms use pooled-96's selected
setting; MAML repeats its own selected setting for an identity check. No test
retuning or exclusion of unfavorable cells occurred.

## Fresh test results

H100 is normalized state error at step 100, not accumulated error. P95 and maxima
pool episodes only within group/seed/collection. Collections are averaged within
each seed, followed by the mean and sample SD over three seeds. A global worst
episode differs from an average of cell maxima. Nine paired seed/collection cells
are not nine independently trained models.

| Out-of-range K | Selected method | H100 mean | H100 p95 | Mean cell maximum | Global worst episode |
| ---: | --- | ---: | ---: | ---: | ---: |
| 20 | MAML | 1.475009 | 7.216921 | 14.829039 | 21.407940 |
| 20 | Pooled-96 | 1.084099 | 2.970780 | 6.201031 | 7.254075 |
| 20 | Pooled-164 | 1.075564 | 3.059306 | 6.103976 | 6.861146 |
| 100 | MAML | 0.997520 | 4.805189 | 16.962919 | 34.226097 |
| 100 | Pooled-96 | 1.061386 | 3.075196 | 6.359913 | 7.876455 |
| 100 | Pooled-164 | 1.063539 | 3.147794 | 6.305666 | 7.651951 |

The generated manuscript table contains every group/budget and its seed SD;
`test/summary.csv` preserves all metrics, candidates, and full precision.

### Exposure versus retuning

At out-of-range K=20, holding pooled-96 adaptation fixed on pooled-164 gives
H100 1.082835 and p95 3.090612: a 0.12% mean reduction and 4.03% p95 increase
versus the old arm. Retuning the new arm then reduces mean/p95 by 0.67%/1.01%.
Thus the modest selected-mean improvement is mostly associated with the different
adaptation setting, not a large gain from increased exposure alone.

At K=100 both pooled settings are identical, so retuning has exactly zero effect.
The new pooled mean worsens in both in-range groups at both K, and out-of-range
p95 worsens in every seed average at both K. Mean cell maxima out of range fall
1.57%/0.85%, illustrating that the tail measures need not move together.

### Adaptation benefit versus competitive benefit

At K=20, matched-draw fine-tuning beats MAML in mean and p95 in every group and
all three seed averages. Out of range, MAML mean is 37.14% higher and p95 135.90%
higher. Its mean and p95 are worse in eight and nine of nine paired cells,
respectively. Smaller seed SD alone does not establish better prediction.

At combination K=100, MAML mean is 0.313473 versus 0.417107 and p95 is 1.348521
versus 1.478443. All seeds favor MAML; only two of three collection means and
one of three collection p95 averages agree. Six of nine cells favor its mean,
five favor its p95. Its mean cell maximum rises 34.85%, and global worst episode
is 8.721235 versus 5.063517. This is a conditional positive result with a clear
extreme-error limitation.

At out-of-range K=100, MAML mean is 6.21% lower than matched fine-tuning, supported
by two seeds, one collection average, and four of nine cells. Its p95 is 52.65%
higher in the aggregate and worse in every seed average. The mean cell maximum
is 169.01% higher. The weak mean agreement does not support a reliable
extrapolation advantage.

Relative to its own frozen model, combination K=100 MAML reduces mean/p95 by
75.50%/70.85%; all seed and collection averages agree. Out-of-range K=100 mean
falls 35.34% in all seed and collection averages, while p95 falls only 10.64%
with mixed directions. At K=20, out-of-range mean falls 4.40%, but p95 rises
34.22% and mean cell maximum rises 71.61%. A successful adaptation objective
does not imply superiority to a stronger frozen or fine-tuned initialization.

![Validation-selected Cartpole mean and p95; error bars show SD over three trained seeds.](../../results/cartpole_fairness_v1/test_analysis/fairness_summary.png)

## Verification, cost, and reproduction

All 95 correctness tests passed before the full run. The new tests cover draw
counts, target geometry, nested supports, the selection role, missing/duplicate
candidates, and the group-harm guard. Ruff checks passed for the runner, tests, analyzer, and report asset
builder. The fixed experimental implementation was not changed after selection.

Two preliminary failures were retained rather than silently discarded. The first
smoke stopped at preflight because an older strict hash check rejected a known
historical path-lookup refactor; the existing published boundary-study verifier
resolved that exact allowed change. The next smoke correctly rejected an
incomplete validation-group subset. A corrected two-update smoke completed
306 records in 6.72 seconds using existing validation data, before full execution.
Neither failed smoke collected final test data or produced a setting choice.

The full replay/training/validation stage took 459.375 seconds; fresh test
collection/evaluation took 195.844 seconds on the recorded single-thread CPU
setup. These exclude testing, audits, writing, and earlier experiments. The
three pooled-164 training/selection loops took approximately 12 seconds each.

Separate analysis reloaded the raw arrays and reconstructed all 16,524 validation
and 6,048 test case records. It verified 13,219,200/4,838,400 finite episode-step
entries, 2,448/576 summary rows, and 324/504 support identities. First recursive
and teacher steps agree. Frozen K invariance, identical-setting controls, source
and checkpoint seals, normalization buffers, initializations, task schedules,
and full-budget counters pass. The final comparison figure was visually checked.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m adaptive_world_models.cartpole_fairness smoke
.\.venv\Scripts\python.exe -m adaptive_world_models.cartpole_fairness train-validate
.\.venv\Scripts\python.exe scripts/analyze_cartpole_fairness.py validation
# Commit the complete selection archive before collecting test data.
.\.venv\Scripts\python.exe -m adaptive_world_models.cartpole_fairness test
.\.venv\Scripts\python.exe scripts/analyze_cartpole_fairness.py test
.\.venv\Scripts\python.exe scripts/build_course_report_assets.py
```

These commands document the original execution order, not an overwrite recipe.
Stages refuse existing output directories. A full replay requires the recorded
protocol revision and historical source artifacts in a clean reproduction
checkout, without this experiment's already collected test data. Published code
and selection seals must remain intact; do not delete current results to rerun.
The analyzer's `verify` function can audit preserved raw outputs without writing
new analysis files. Large source arrays and checkpoints are local dependencies,
so the compact Git repository alone is not a self-contained dataset release.

## Interpretation safeguards and course closure

The interpretation checks cover eleven common pitfalls. Group-stratified paired
contrasts avoid hiding reversals in a pooled mean (Simpson's paradox); aggregate
gains are not assigned to every task (ecological inference); no cases are selected
for successful adaptation (Berkson/collider selection); error tails retain their
observed frequency (base-rate neglect); the sealed independent test limits
regression-to-the-mean claims; all finite and unfavorable cases are retained
(survivorship bias); multiple groups and metrics remain descriptive
(look-elsewhere effects); the fixed protocol and preserved history document
analysis choices (forking paths); the controlled intervention is batch exposure,
not an identified failure mechanism (correlation versus causation); temporal
ordering rules out test outcomes determining this run's chosen settings
(reverse causality). These checks are scope statements, not a statistical proof.

The intervention also couples batch size, gradient averaging, and checkpoint
selection. Equal full draw budgets do not imply equal selected-checkpoint exposure
or equal computation. Validation sees examples of each shift family; fresh test
pairs are near an existing grid. Three trained seeds cannot establish broad
robustness. No significance, new algorithm, visual model, or control-return claim
is made.

This completes the last authorized experiment. The updated nine-page English
report integrates the sine positive control, conditional Cartpole benefit, and
Reacher training-budget result. Method exploration is closed. Remaining course
work is author review, verified contributions/disclosure, presentation, and
submission; no email or submission has been sent.
