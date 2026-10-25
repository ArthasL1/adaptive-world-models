# Boundary-Preserving Task Diversity: Development Diagnostic

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded controlled experiment and descriptive validation
- Origin Date: 2026-10-21
- Verification Status: training and evaluation complete; 61 tests passed; historical predictions reproduced exactly; both figures inspected
- Version Label: cartpole_boundary_v1
- Evidence class: previously analyzed target tasks, not a new independent final test

## Main conclusion

Preserving all source data at the nominal and four boundary tasks while subdividing
only interior tasks does **not** solve the primary small-support extrapolation
problem. With 20 support transitions, 17-task MAML has 3.08% higher H100 mean,
7.87% higher p95, and 8.24% higher mean seed-wise maximum than nine-task MAML.
The p95 and maximum worsen in all three training seeds.

Relative to 25 tasks, 17 tasks recover some average performance: mean and p95 fall
3.83% and 3.63%, respectively, with two seeds improving. However, the mean seed-wise
maximum rises 11.72%, and every seed worsens. The boundary-preserving mixture is
therefore a partial mean-error recovery, not a general stability improvement.

MAML still has a conditional few-shot advantage over ordinary fine-tuning: within
the 17-task arm, its primary H100 mean is 19.95% lower in aggregate and lower in
all three seeds. This negative source-allocation result does not invalidate the
earlier sine positive control or imply that MAML cannot adapt from small supports.

## What was held fixed

The [plan](cartpole_boundary_plan.md) and [configuration](../../configs/cartpole_boundary.json)
were committed before full training. The new arm reuses existing source tensors:
five intact tasks with 1,200 transitions each and twelve interior subtasks with
400 each. Total source data remain 10,800 transitions, with 5,400 support and
5,400 query transitions in disjoint episodes. Each of the nine parent strata
retains 1,200 transitions. Nominal and boundary tasks use the exact nine-task
arrays; interior subtasks use the exact 25-task arrays. No new source trajectories
or physical parameter labels are supplied to the model.

All arms retain the 4,933-parameter residual 64-64 Tanh MLP, normalized single-step
loss, 1,500 Adam updates, meta-batch four, and exact second-order MAML. Source
adaptation uses 100 supports, 64 queries, rate .1, and 20 updates. Target adaptation
also uses .1 and 20 updates at K=20/100/200. Ordinary pooled pretraining uses 96
examples per task draw. Within each method and seed, source transition draws are
unchanged: 984,000 for MAML and 576,000 for pooled training. MAML has 384,000 outer
query terms. These budgets match across allocations, not between methods.

All eighteen checkpoints match initial-state hashes within seed, normalization
hashes, and parent/child schedule digests. Normalization uses the same 4,400 common
source transitions. An additional 168-batch audit matches each new source batch
to its retained boundary/interior counterpart. The generalized task lookup is the
only change to existing training code; a source-hash audit permits exactly that
replacement. Historical seals and artifacts remain unchanged.

The source intervention is not pure task count. Weighted means and ranges remain
fixed, but gain variance is .044444/.044578/.039081 and damping variance is
.002978/.002998/.002719 for 9/17/25 tasks. Interior per-task density still drops
from 1,200 to 400 transitions in the 17-task arm. Boundary mass, neighborhood
coverage, and parameter variance differ between 17 and 25 tasks.

The same 14 validation tasks select checkpoints using balanced H10 at K=100,
three support pools, and 50-update intervals. Selected MAML iterations are
1350/1300/1300; pooled iterations are 1150/1100/1050 for seeds 0/1/2. Validation
scores remain higher than the corresponding nine-task scores in all six models.
Nothing was selected using this round's target results.

## Primary result: out-of-range MAML at K=20

Values are mean +/- sample SD across three training seeds. Within each seed,
statistics pool eight out-of-range tasks, three support pools, and eight query
episodes. H100 measures normalized error at the 100th prediction step, not the
average error over a trajectory. Each table maximum is the mean of three
seed-specific maxima, not the single largest value. Lower is better.

| Metric | 9 tasks | 17 tasks | 25 tasks |
| --- | ---: | ---: | ---: |
| H100 mean | 1.082735 +/- 0.103883 | 1.116068 +/- 0.131253 | 1.160571 +/- 0.088643 |
| Episode p95 | 4.971388 +/- 0.020677 | 5.362467 +/- 0.243854 | 5.564196 +/- 0.221934 |
| Episode maximum | 10.957445 +/- 1.609634 | 11.859907 +/- 2.355993 | 10.615980 +/- 1.463041 |

| Metric | 17 vs 9 | Seeds improved | 17 vs 25 | Seeds improved |
| --- | ---: | ---: | ---: | ---: |
| Mean | +3.08% | 1/3 | -3.83% | 2/3 |
| p95 | +7.87% | 0/3 | -3.63% | 2/3 |
| Maximum | +8.24% | 0/3 | +11.72% | 0/3 |

The H100 mean triples for seeds 0/1/2 are 1.077010/1.189362/.981833 for nine tasks,
1.051132/1.267131/1.029941 for seventeen, and 1.096818/1.261796/1.123099 for twenty-five.
Seventeen-task variability does not shrink: its sample SD is .131253 versus
.103883 and .088643. Endpoint exceedance above one is 27.95%/27.26%/28.99% for
9/17/25 tasks. That threshold-specific improvement coexists with worse p95 and
maxima relative to nine tasks. No H100 outcome is nonfinite.

![Primary paired training seeds](../../results/cartpole_boundary_v1/primary_paired_seeds.png)

## Where the primary change occurs

Six of eight task means worsen from nine to seventeen tasks; six improve from
twenty-five to seventeen. The high-gain/high-damping joint task `dt_ood_07`
(gain 1.8875, damping .4375) has means .726836/.892518/1.175672 for 9/17/25 tasks.
It shows partial recovery from the dense allocation, while staying worse than nine.
The high-gain-only task `dt_ood_02` has 2.774852/2.853994/2.779975; preserving boundary
mass does not help this task relative to either baseline.

| Support pool | 9-task mean | 17-task mean | 25-task mean |
| --- | ---: | ---: | ---: |
| 0 | 1.427350 | 1.493107 | 1.537846 |
| 1 | .986124 | 1.022539 | 1.062028 |
| 2 | .834732 | .832557 | .881839 |

The 17-task mean improves over 25 in every pool, but improves over nine only
slightly in pool 2. Among 576 matched seed/task/pool/query outcomes, 241 improve
over nine and 327 improve over twenty-five. These are paired descriptive counts,
not independent experimental replications.

The largest 17-task primary error is 14.565005: seed 1, `dt_ood_02`, support pool 0,
query episode 5. The same case is 12.799736 for nine tasks and 12.297850 for
twenty-five. Support sensitivity also persists on a fixed query: for seed 0,
`dt_ood_01`, query episode 0, changing nine to seventeen tasks improves pool 0
from 4.868901 to 1.657752 but worsens pool 2 from 1.190102 to 5.882333. This is
evidence of heterogeneous support-conditioned outcomes, not proof of a specific
coverage or gradient mechanism.

## Ordinary fine-tuning and frozen controls

At out-of-range K=20, the following H100 means retain all controls:

| Method | 9 tasks | 17 tasks | 25 tasks |
| --- | ---: | ---: | ---: |
| Adapted MAML | 1.082735 | 1.116068 | 1.160571 |
| Ordinary fine-tuning | 1.366268 | 1.394152 | 1.380482 |
| MAML without updates | 1.536102 | 1.640520 | 1.649143 |
| Pooled model without updates | 1.286474 | 1.291866 | 1.236415 |

Seventeen-task fine-tuning also fails to improve over either source allocation.
Adapted 17-task MAML is better in mean than fine-tuning and pooled-frozen in all
three seeds. It improves over its own frozen model in two seeds; seed 1 changes
from 1.260929 to 1.267131. Its average gain over frozen MAML is 31.97%, but its
episode p95 rises from 4.938486 to 5.362467 and maximum from 7.060294 to 11.859907.
Useful average adaptation and adverse extreme outcomes coexist.

## Secondary outcomes

The table reports 17-task MAML relative changes. Negative is better. These
predeclared secondary outcomes do not replace the primary negative result.

| Shift | K | Mean vs 9 | p95 vs 9 | Maximum vs 9 | Mean vs 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single factor | 20 | -1.75% | +2.74% | +8.15% | +6.95% |
| Single factor | 100 | -10.87% | -17.78% | -33.18% | -14.46% |
| Single factor | 200 | -11.73% | -12.62% | -4.63% | -12.85% |
| Combination | 20 | -3.18% | -13.97% | +1.57% | -5.22% |
| Combination | 100 | +6.03% | +4.37% | +11.58% | -6.79% |
| Combination | 200 | +9.99% | +21.49% | +7.45% | -3.39% |
| Out of range | 20 | +3.08% | +7.87% | +8.24% | -3.83% |
| Out of range | 100 | +6.03% | -8.43% | +16.78% | -.28% |
| Out of range | 200 | +9.67% | +3.77% | -4.59% | -.36% |

Single-factor K=100/200 means improve over both baselines in all three seeds.
Combination K=20 means improve over nine in every seed. Those are useful local
benefits. At combination K=200, mean, p95, and maximum all worsen relative to nine
in all seeds. At out-of-range K=200, means worsen relative to nine in all seeds.
Even with seventeen tasks, single-factor mean error rises from K=100 to K=200,
and out-of-range maximum rises from K=20 to K=100. More support is not a guarantee
of improvement in every statistic.

![All budgets and target groups](../../results/cartpole_boundary_v1/boundary_comparison.png)

## Interpretation and next decision

Restoring boundary data is insufficient to explain away the nine-versus-25-task
failure. The 17-versus-25 contrast is compatible with some benefit from the restored
boundary allocation for mean error, but the tail changes oppose a broad stability
claim. Interior task dilution, changed source distributions, nonlinear adaptation,
and validation-selection alignment remain possible contributors. This contrast
does not isolate their individual causal effects.

Retain nine tasks as the reference for the primary small-support extrapolation
endpoint. Do not promote seventeen tasks as a generally superior configuration.
The next bounded diagnostic should freeze these settings and assess collection
robustness and support-conditioned adaptation failures, including frozen versus
adapted extreme-query outcomes. A new source/target episode collection is needed
before treating the observed allocation ordering as robust. Task count alone is
not an established remedy. Keep a second robot domain behind the existing task
suitability gate, with final choices frozen before another untouched final test.

## Integrity, cost, and limitations

- Training source commit: `3a15aba14b60494a7c5514aebc58969e54e548f1`.
- Selection committed before diagnostic evaluation: `1cda222d4d7f049907b639f7a4ab3debebc7560d`.
- New training/validation took 420.266 seconds on CPU; complete three-arm target
  evaluation took 165.640 seconds. MAML training times were 121.406/124.985/124.375
  seconds; pooled times were 15.688/15.875/15.938. Wall time is recorded, not held
  identical across runs; update and sampling budgets are the controlled quantities.
- The eight-update validation-only smoke completed. All 61 tests and Ruff passed.
  Archives contain 7,560 new checkpoint-validation rows and 9,072 target rows,
  including 3,024 new and 6,048 exactly reproduced historical records. There are
  72,576 episode outcomes, not that many independent experiments.
- All 504 frozen-invariance cases pass. Checkpoint/data/code hashes and lossless
  compressed CSV payloads are verified. All 1,188 summary rows were independently recomputed, including per-seed values, means, and sample SDs. Raw weights and datasets remain local.
- Python 3.12.14, PyTorch 2.7.1+cu126, NumPy 2.5.4, dm_control 1.0.49, MuJoCo 3.16.0;
  CPU execution uses one PyTorch thread and deterministic algorithms.
- The target grid informed this follow-up hypothesis. This is development evidence,
  not an independent replication on fresh targets. Three seeds do not establish
  statistical significance; SD describes seed dispersion only. No formal tests or
  confidence intervals are claimed. Prediction errors do not demonstrate control
  performance or general visual-world-model adaptation.

The statistical fallacy audit covers 11/11 categories: subgroup reversals are
reported rather than hidden (Simpson's paradox); aggregate outcomes are not assigned
to individual tasks (ecological fallacy); the fixed task grid's selection limits are
explicit (Berkson/selection bias); no post-outcome covariate filtering is performed
(collider bias); task weights and denominators are retained (base-rate neglect);
restored performance is not attributed solely to the intervention after an observed
bad result (regression to the mean); all adverse and nonfinite checks are retained
(survivorship bias); secondary comparisons are descriptive (look-elsewhere effect);
the protocol was fixed before the new run (forking paths); no pure task-count or
coverage mechanism is claimed (correlation/causation); and the intervention precedes
new outcomes without inferring a reverse causal relationship. These checks limit
interpretation; they do not remove selection from prior inspection of this grid.

## Artifacts and reproduction

- [Selection archive](../../results/cartpole_boundary_selection_v1), including configuration,
  source mapping, checkpoint metadata, logs, validation records, and source exposure.
- [Complete summaries](../../results/cartpole_boundary_v1/summary.csv),
  [paired seed contrasts](../../results/cartpole_boundary_v1/paired_seed_contrasts.csv),
  [paired primary episodes](../../results/cartpole_boundary_v1/ood_k20_paired_episodes.csv),
  and [integrity record](../../results/cartpole_boundary_v1/integrity.json).
- Follow the commands in the [fixed plan](cartpole_boundary_plan.md). Existing
  directories are not overwritten. Reanalysis can use a new result directory;
  retraining needs a new output and a separately archived/committed selection seal.
  Reproducing the historical 9/25 collection/training stage itself requires its
  original source commit and documented collection audit conditions. The new
  boundary runner explicitly verifies and reuses historical artifacts; it does
  not rewrite their seals to authorize new code.
