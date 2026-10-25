# Reacher Training-Budget Contrast: 300 Versus 1,500 Updates

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: code experiment and independent descriptive audit
- Date: 2026-10-24
- Version: reacher_budget_v1_results
- Status: three seeds completed; validation sealed before fresh-task test
- Scope: unchanged source data, architecture, and loss; no state-structure intervention

## Finding

The 300-update budget materially limited Reacher MAML under this protocol.
Increasing the available budget to 1,500, with the original validation checkpoint
selector retained, lowers MAML H100 means by 47.41-66.20% across the three groups
and K=20/100. H100 mean, p95, and mean cell maximum improve in all three trained
seeds, all three collection averages, and all nine seed/collection cells in
every group/budget comparison. This is a consistent improvement over the old
MAML arm, not evidence of universal superiority over ordinary fine-tuning.

At the primary out-of-range K=20 endpoint, MAML mean/p95 decreases from
0.902704/2.646165 to 0.474718/1.295645. The longer-budget fine-tuning baseline
still wins at 0.317743/0.946061. Fine-tuning also wins both in-range groups at
K=20 and K=100. However, at out-of-range K=100, MAML H100 becomes 0.268683 versus
0.300818 for fine-tuning, a 10.68% reduction. All three seed averages and all
three collection averages agree, with eight of nine paired cells favoring MAML.
The seed reductions are 5.48%, 9.59%, and 18.19%.

The K=100 out-of-range p95 advantage is only 2.49% and is inconsistent: two of
three seeds, one of three collection averages, and six of nine cells favor MAML.
Its mean cell maximum is 11.91% lower, but its globally worst episode remains
higher (2.715450 versus 2.322429). Preserve this distinction between mean gains
and tail robustness. The positive result revises the earlier 300-budget
conclusion while retaining the primary K=20 failure boundary.

## What this comparison isolates

The [predeclared protocol](reacher_budget_plan.md) extends source training for
both exact second-order MAML and ordinary pooled pretraining to 1,500 optimizer
updates. The original 300-budget models remain unchanged. Source data comprise
the same 10,800 transitions from nine physical tasks, with the same normalization,
model, optimizer, loss, task batches, and target adaptation implementation.

The old checkpoints did not contain Adam state. We therefore replayed the
original seeded training path and verified the entire first 300-update prefix:
selected and terminal weight hashes, initialization, sample-stream digests,
target counts, and all six logged losses/validation scores match exactly for
all six models. Adam steps then continue uninterrupted; no optimizer reset is
introduced at 300. Full 300/1,500 optimizer snapshots are retained locally.

Each method uses 196,800 source transition draws per seed by update 300 and
984,000 by update 1,500. These are repeated draws from the same finite dataset,
not additional environment interactions. Exact MAML requires more computation
than pooled training; matched source draws do not imply matched wall time.

The primary arms use the best checkpoint **within** each budget, selected with
the unchanged original K=20/H100/.1-rate/20-update validation rule every 50
source updates. All models are nevertheless trained through 1,500. The result
is a budget-and-selection-policy comparison, not a comparison of terminal
300-versus-1,500 weights. Adaptation retuning uses the same 12 validation tasks
and three trajectory collections as the preceding experiment; no new validation
or source data were collected.

Execution/protocol commit: `3e0cb3315d06c4a579504583fbee5ed81140017e`. Selection seal and validation archive were published before test collection at `f915784dd38c7311f2a2944436d0255d539919db`.

## Learning curves and chosen checkpoints

| Seed | Method | Old selected update | New selected update | New selector score | Terminal-1500 selector score | Source training/selection seconds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | maml | 250 | 500 | 0.416013 | 1.333328 | 70.531 |
| 0 | pretrained | 300 | 450 | 0.698726 | 0.989356 | 4.875 |
| 1 | maml | 300 | 650 | 0.322601 | 0.891203 | 70.828 |
| 1 | pretrained | 300 | 450 | 0.348257 | 1.774876 | 4.844 |
| 2 | maml | 300 | 750 | 0.355545 | 1.100676 | 70.656 |
| 2 | pretrained | 300 | 500 | 0.431768 | 0.797117 | 4.813 |

The plotted metric uses the original checkpoint selector, not the subsequently
retuned adaptation setting. A late rise can reflect overfitting, optimization,
or sensitivity to that fixed adaptation setting; it does not uniquely identify
a failure mechanism or prove convergence under every possible selector.

![Learning curves](../../results/reacher_budget_v1/analysis/training_curves.png)

## Adaptation choices and fair controls

All arms use the same 17 candidates: zero updates or learning rates
.001/.01/.05/.1 crossed with 1/5/10/20 updates. Selection combines H100 mean and
p95 ratios to the same model's frozen predictions with the unchanged group
guard. One setting per method/K/arm is shared across the three trained seeds.
All 7,344 old validation records are reused with archive/input hashes verified;
7,344 new records evaluate the longer-budget models on identical data. The old
300-arm selections are exactly reproduced from these records.

| Training budget | Method | K | Learning rate | Adaptation steps |
| ---: | --- | ---: | ---: | ---: |
| 300 | maml | 20 | 0.01 | 10 |
| 300 | maml | 100 | 0.05 | 20 |
| 300 | finetune | 20 | 0.001 | 1 |
| 300 | finetune | 100 | 0.01 | 5 |
| 1500 | maml | 20 | 0.01 | 20 |
| 1500 | maml | 100 | 0.05 | 20 |
| 1500 | finetune | 20 | 0.001 | 10 |
| 1500 | finetune | 100 | 0.01 | 5 |

Test controls include frozen prediction, legacy .1/20 updates, each arm's own
selected setting, and the 300-arm selected setting held fixed. The last control
separates a training/checkpoint effect from adaptation retuning. It duplicates
the selected setting exactly for the 300 arm; duplicates are verified and are
not additional independent observations.

## Fresh-test results

Twenty-four previously unused physical pairs span single-factor interpolation,
in-range combinations, and out-of-range gains. Three new independent trajectory
batches contain four support-pool and eight query episodes per task, 100 steps
per episode. Total new collection: 86,400 transitions. K=20/100 supports are
nested and identical across methods, budget arms, and trained seeds. K measures
labels consumed by adaptation, not all 400 support-pool transitions collected.

H100 is source-normalized state error at the 100th open-loop step. P95 and maximum
are computed over 64 query episodes per group/seed/batch, then averaged across
batches within each trained seed. Tables report the mean and sample SD over
three trained seeds. The mean maximum differs from the globally worst episode,
which is archived separately. No significance claim is made.

### K=20 (primary)

| Group | Method | Budget | H100 mean +/- SD | P95 +/- SD | Mean cell maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| single | maml | 300 | 0.873635 +/- 0.385209 | 2.784652 +/- 1.246026 | 5.706076 |
| single | maml | 1500 | 0.321438 +/- 0.061387 | 0.891878 +/- 0.236316 | 1.736271 |
| single | finetune | 300 | 0.189549 +/- 0.028298 | 0.527236 +/- 0.106945 | 1.096444 |
| single | finetune | 1500 | 0.144479 +/- 0.021391 | 0.429820 +/- 0.040344 | 1.212632 |
| composition | maml | 300 | 0.819272 +/- 0.458593 | 2.478556 +/- 1.569498 | 6.041752 |
| composition | maml | 1500 | 0.310340 +/- 0.039051 | 0.833322 +/- 0.144471 | 1.381144 |
| composition | finetune | 300 | 0.213681 +/- 0.024000 | 0.624272 +/- 0.045615 | 1.031541 |
| composition | finetune | 1500 | 0.172970 +/- 0.019743 | 0.540512 +/- 0.052803 | 0.913533 |
| ood | maml | 300 | 0.902704 +/- 0.312532 | 2.646165 +/- 1.318883 | 6.357076 |
| ood | maml | 1500 | 0.474718 +/- 0.042587 | 1.295645 +/- 0.200633 | 1.901519 |
| ood | finetune | 300 | 0.351983 +/- 0.017392 | 0.926418 +/- 0.061075 | 1.705251 |
| ood | finetune | 1500 | 0.317743 +/- 0.037956 | 0.946061 +/- 0.172275 | 1.755213 |

![Budget comparison at K=20](../../results/reacher_budget_v1/analysis/budget_k20.png)

### K=100 (secondary)

| Group | Method | Budget | H100 mean +/- SD | P95 +/- SD | Mean cell maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| single | maml | 300 | 0.600009 +/- 0.216521 | 1.607408 +/- 0.526803 | 3.238283 |
| single | maml | 1500 | 0.225874 +/- 0.054154 | 0.682117 +/- 0.172238 | 1.625338 |
| single | finetune | 300 | 0.197686 +/- 0.024774 | 0.549044 +/- 0.095984 | 1.138844 |
| single | finetune | 1500 | 0.148917 +/- 0.021920 | 0.463057 +/- 0.052908 | 1.197283 |
| composition | maml | 300 | 0.604177 +/- 0.227150 | 1.827380 +/- 0.765441 | 3.697725 |
| composition | maml | 1500 | 0.204225 +/- 0.043262 | 0.727419 +/- 0.125250 | 1.274136 |
| composition | finetune | 300 | 0.214938 +/- 0.026677 | 0.637090 +/- 0.040327 | 1.114833 |
| composition | finetune | 1500 | 0.171629 +/- 0.020695 | 0.538932 +/- 0.025156 | 0.960896 |
| ood | maml | 300 | 0.568316 +/- 0.134865 | 1.622101 +/- 0.168029 | 3.190120 |
| ood | maml | 1500 | 0.268683 +/- 0.048636 | 0.810891 +/- 0.091640 | 1.484209 |
| ood | finetune | 300 | 0.334533 +/- 0.017904 | 0.879685 +/- 0.037025 | 1.626280 |
| ood | finetune | 1500 | 0.300818 +/- 0.034796 | 0.831640 +/- 0.068435 | 1.684812 |

![Budget comparison at K=100](../../results/reacher_budget_v1/analysis/budget_k100.png)

## Paired budget effects and consistency

Negative changes favor the 1,500-budget arm. These compare both budgets on the
same fresh queries, not scores from different historical tests.

| K | Group | Method | H100 change | P95 change | Max change | Better H100 seeds / batches / cells |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 20 | single | maml | -63.21% | -67.97% | -69.57% | 3/3; 3/3; 9/9 |
| 20 | single | finetune | -23.78% | -18.48% | +10.60% | 3/3; 3/3; 9/9 |
| 20 | composition | maml | -62.12% | -66.38% | -77.14% | 3/3; 3/3; 9/9 |
| 20 | composition | finetune | -19.05% | -13.42% | -11.44% | 3/3; 3/3; 9/9 |
| 20 | ood | maml | -47.41% | -51.04% | -70.09% | 3/3; 3/3; 9/9 |
| 20 | ood | finetune | -9.73% | +2.12% | +2.93% | 3/3; 3/3; 8/9 |
| 100 | single | maml | -62.35% | -57.56% | -49.81% | 3/3; 3/3; 9/9 |
| 100 | single | finetune | -24.67% | -15.66% | +5.13% | 3/3; 3/3; 9/9 |
| 100 | composition | maml | -66.20% | -60.19% | -65.54% | 3/3; 3/3; 9/9 |
| 100 | composition | finetune | -20.15% | -15.41% | -13.81% | 3/3; 3/3; 9/9 |
| 100 | ood | maml | -52.72% | -50.01% | -53.47% | 3/3; 3/3; 9/9 |
| 100 | ood | finetune | -10.08% | -5.46% | +3.60% | 3/3; 3/3; 8/9 |

## Training versus adaptation retuning

All values below are H100 means. `Fixed300` applies the old selected adaptation
setting to the new weights. Its comparison with the old selected model holds
adaptation fixed; the final column adds validation retuning.

| K | Group | Method | 300 selected | 1500 fixed300 | 1500 selected |
| ---: | --- | --- | ---: | ---: | ---: |
| 20 | single | maml | 0.873635 | 0.355566 | 0.321438 |
| 20 | single | finetune | 0.189549 | 0.143784 | 0.144479 |
| 20 | composition | maml | 0.819272 | 0.344796 | 0.310340 |
| 20 | composition | finetune | 0.213681 | 0.172460 | 0.172970 |
| 20 | ood | maml | 0.902704 | 0.476628 | 0.474718 |
| 20 | ood | finetune | 0.351983 | 0.319807 | 0.317743 |
| 100 | single | maml | 0.600009 | 0.225874 | 0.225874 |
| 100 | single | finetune | 0.197686 | 0.148917 | 0.148917 |
| 100 | composition | maml | 0.604177 | 0.204225 | 0.204225 |
| 100 | composition | finetune | 0.214938 | 0.171629 | 0.171629 |
| 100 | ood | maml | 0.568316 | 0.268683 | 0.268683 |
| 100 | ood | finetune | 0.334533 | 0.300818 | 0.300818 |

Most of the primary MAML improvement survives with adaptation held fixed.
At out-of-range K=20, the fixed300 control lowers H100 by 47.20% and p95 by
54.17% relative to the old weights, in every seed and collection cell. Retuning
from ten to twenty adaptation steps adds only a 0.40% mean reduction and raises
p95 by 6.83%; the latter worsens in every seed average. The sealed selection is
retained rather than replaced after seeing test outcomes. At K=100, selected
adaptation is unchanged, so its entire budget contrast holds adaptation fixed.

The ordinary baseline also benefits from longer source training: H100 mean
improves by 9.73-24.67% across groups/budgets. Tail behavior is mixed. Its
out-of-range K=20 p95 rises 2.12%, and the mean cell maximum rises 2.93%/3.60%
at K=20/100. Source optimization can improve average predictions without
uniformly improving the extremes.

These controls support additional training and the resulting validation-selected
weights as a substantial contributor to the improvement. They do not isolate
the benefit of terminal update 1,500 or prove that all earlier limitations were
caused by undertraining.

## Frozen and one-step controls

| K | Group | Method | 1500 frozen H100 | 1500 selected H100 | Frozen one-step NMSE | Selected one-step NMSE |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 20 | single | maml | 0.577324 | 0.321438 | 0.008215 | 0.005292 |
| 20 | single | finetune | 0.143831 | 0.144479 | 0.006278 | 0.006196 |
| 20 | composition | maml | 0.554359 | 0.310340 | 0.010830 | 0.006675 |
| 20 | composition | finetune | 0.172486 | 0.172970 | 0.008186 | 0.008061 |
| 20 | ood | maml | 0.694092 | 0.474718 | 0.026041 | 0.016312 |
| 20 | ood | finetune | 0.320239 | 0.317743 | 0.021457 | 0.020949 |
| 100 | single | maml | 0.577324 | 0.225874 | 0.008215 | 0.003856 |
| 100 | single | finetune | 0.143831 | 0.148917 | 0.006278 | 0.005933 |
| 100 | composition | maml | 0.554359 | 0.204225 | 0.010830 | 0.003782 |
| 100 | composition | finetune | 0.172486 | 0.171629 | 0.008186 | 0.007617 |
| 100 | ood | maml | 0.694092 | 0.268683 | 0.026041 | 0.007715 |
| 100 | ood | finetune | 0.320239 | 0.300818 | 0.021457 | 0.019286 |

At out-of-range K=100, adapting the longer-budget MAML initialization lowers
H100 mean by 61.29% and p95 by 47.91% relative to its frozen predictions, with
all nine cells agreeing. Fine-tuning lowers its own frozen mean by 6.06%.
Thus the MAML result includes a real support-conditioned adaptation benefit,
not only a stronger unadapted predictor.

Selected MAML has lower true-state one-step error than selected fine-tuning in
every group/budget and every seed average. At out-of-range K=20 it is 22.13%
lower despite 49.40% higher H100. At K=100 it is 60.00% lower and H100 is 10.68%
lower. These comparisons retain a local-versus-recursive accuracy gap; they do
not identify state-manifold drift as its cause.

## Verification, costs, and limits

All 91 tests and Ruff checks passed before the full run. The bounded smoke used
two source updates; no smoke outcomes changed the protocol. All six 300-update
prefixes match historical results exactly, including weight/sample hashes and
loss/validation traces. Adam step counters are independently verified at 300
and 1,500; selected snapshots match the minimum of the recorded validation curve.

The independent audit reloads 14,688 validation and 6,912 test case records from
raw arrays: 11,750,400 and 5,529,600 episode-step records, respectively. It verifies
all 3,264/768 summary rows, 432/864 support hashes, source normalization buffers,
held-fixed and duplicate-setting controls, source/archive hashes, and full error
curves. All evaluated outcomes are finite. Three scientific figures were inspected.

The complete training/validation stage took 345.734 seconds; fresh-test collection/evaluation took 128.547 seconds on CPU. These exclude separate audit/plotting and earlier source training.

Longer optimization is tested on one fixed finite source dataset and the retained
checkpoint-selection rule. This does not establish an optimal training budget,
full convergence, a general failure of MAML, or performance of jointly retuned
checkpoint/adaptation selection. Three trained seeds and a fixed physical grid
support descriptive conclusions only. Mean, p95, maximum, and collection effects
can disagree; retain all of them. Absolute scores across different task grids or
across Cartpole/Reacher must not be compared as if they were paired interventions.

## Course decision

Replace the blanket 300-budget Reacher loss narrative with a conditional result:
MAML benefits strongly from sufficient source optimization and support data,
but ordinary pretraining remains stronger in the smallest-support regime and
in-range H100 comparisons. Preserve K=20 as the primary endpoint and label the
K=100 out-of-range advantage as a secondary, descriptive finding. The course
story now connects the sine positive control, Cartpole's conditional gains,
and Reacher's training-budget and support-budget dependence.

Retain this completed contrast and prioritize the English course report and
presentation. No further training sweep or state-structure experiment was run.
The current evidence does not require a structure intervention to establish a
meaningful application study. If the remaining K=20 rollout gap becomes the
next research question, first diagnose constraint violations on validation
trajectories; only then consider a separately declared, matched intervention
for both methods. This test has now been inspected and cannot be reused as an
untouched final test for any such method choice.

## Artifacts and reproduction

[Validation seal](../../results/reacher_budget_v1/validation/selection_seal.json),
[complete test summary](../../results/reacher_budget_v1/test/summary.csv),
[paired contrasts](../../results/reacher_budget_v1/analysis/paired_comparisons.csv),
[global episode maxima](../../results/reacher_budget_v1/analysis/global_episode_maxima.csv),
and [independent audit](../../results/reacher_budget_v1/analysis/test_audit.json).
Full arrays, every 50-update weight snapshot, and Adam state remain local.
Compact results, protocol, source code, metadata, and figures are versioned.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_budget smoke
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_budget train-validate
.\.venv\Scripts\python.exe scripts/analyze_reacher_budget.py validation
# Publish the complete validation archive and selection seal before fresh test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_budget test
.\.venv\Scripts\python.exe scripts/analyze_reacher_budget.py test
```

Full deterministic reproduction needs a separate checkout at the recorded source
revision, pinned dependencies, and the retained historical source/validation
artifacts. Existing outputs are protected; stream audits reject reused collection
seeds. The old 300-budget and all earlier test archives remain unchanged.
