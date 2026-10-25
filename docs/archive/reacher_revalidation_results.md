# Reacher: Frozen-Model Adaptation Selection and Independent Test

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: code execution, independent numerical audit, descriptive interpretation
- Date: 2026-10-24
- Status: validation sealed before test; all three trained seeds and three new trajectory collections completed
- Version: reacher_revalidation_v1_results
- Course role: complete the bounded second-domain experiment and transition to report preparation

## Main finding

Validation-selected adaptation improves the fixed MAML model relative to its own
frozen initialization and the inherited .1/20 setting, but **does not establish
a competitive MAML advantage on Reacher**. The selected ordinary fine-tuning
baseline has lower H100 mean and p95 in every group at both K values, in all
three training seeds and all nine seed/collection cells. Frozen pooled models
also remain much stronger than selected MAML.

At primary out-of-range K=20, selected MAML H100 is 0.903507, versus 1.505934
under the legacy update, 1.059130 without updates, 0.372385 for selected
fine-tuning, and 0.372639 for frozen pooled prediction. MAML selection improves
the legacy mean by 40.00% and p95 by 45.12%, but its selected mean and p95 remain
142.63% and 158.77% higher than selected fine-tuning. The baseline's K=20 update
is so small that its result is practically the frozen pooled result; no
meaningful few-shot benefit should be inferred from that near-tie.

This is evidence about the **existing 300-iteration pilot-trained checkpoints**.
It is not evidence that all MAML models or all Reacher training regimes fail.
The successful sine positive control, conditional Cartpole results, and this
negative competitive result belong in the same course-project argument.

## Fixed protocol and separation

The [predeclared plan](reacher_revalidation_plan.md) fixes the residual model,
source-only normalization, three trained seeds, and all checkpoint choices.
No retraining, checkpoint reselection, architecture change, or new adaptation
loss was introduced. Checkpoints remain bound to pilot archive commit
`6a2a2cf5ba4b9efab1fc53be4681a660390bca34`.

- Runner/protocol commit before validation:
  `1bca5aa806e78d8e8e3794e776c105572c1b69db`.
- Validation archive and selection commit before test collection:
  `2c191703a9d406769e67ad29f79c6dc834b747a5`.
- Twelve new validation tasks: four per single-factor, composition, and
  out-of-range group. Twenty-four new test tasks: eight per group. All physical
  pairs differ from source and previous pilot validation pairs.
- Three independent support/query trajectory batches per stage; every task has
  four 100-step support-pool episodes and eight 100-step query episodes. K=20
  is nested within K=100, and methods/seeds share the same data.
- 43,200 validation plus 86,400 test transitions. K denotes transitions consumed
  by adaptation, not total collection cost: each support pool contains 400
  transitions. The 24 task parameters are fixed across the three test batches;
  only trajectories/support draws are independently resampled.
- One setting per method/K, shared across seeds and task groups. Seventeen
  candidates per method include zero updates. Selection minimizes equal-weight
  paired mean/p95 ratios to the method's frozen baseline, with the predeclared
  group harm guard. No test results select rates or update counts.

## Validation-selected settings

| Method | K | Learning rate | Updates | Validation ratio score |
| --- | ---: | ---: | ---: | ---: |
| MAML | 20 | 0.01 | 10 | 0.875031 |
| MAML | 100 | 0.05 | 20 | 0.597035 |
| Ordinary fine-tuning | 20 | 0.001 | 1 | 0.999833 |
| Ordinary fine-tuning | 100 | 0.01 | 5 | 0.977660 |

A score below one improves the chosen validation objective relative to that
method's own zero-update baseline; scores across different initializations are
not absolute performance comparisons. Fine-tuning K=20 barely improves this
objective (0.999833). The independent test preserves this near-zero benefit.

## Independent test: complete H100 comparison

Lower is better. Means and sample SDs are over **three trained seeds**, after
averaging the three collections within each seed. P95 and maximum are first
computed across the 64 query episodes in each group/seed/collection. The table's
maximum is the average of those cell maxima, **not** the global worst episode.
The full global extremes are separately archived. No confidence interval or
significance claim follows from three seeds.

### K=20 (primary)

| Group | Model/update | H100 mean +/- SD | H100 p95 +/- SD | Mean cell maximum |
| --- | --- | ---: | ---: | ---: |
| single | MAML frozen | 0.930573 +/- 0.428618 | 2.995012 +/- 1.689012 | 5.258093 |
| single | MAML legacy | 1.013352 +/- 0.230823 | 3.379620 +/- 0.574466 | 6.208216 |
| single | MAML selected | 0.711609 +/- 0.293627 | 2.065081 +/- 0.980357 | 4.762998 |
| single | Pooled frozen | 0.196094 +/- 0.021128 | 0.575486 +/- 0.068632 | 0.950161 |
| single | Pooled legacy | 0.661712 +/- 0.066296 | 2.319729 +/- 0.093439 | 4.363469 |
| single | Pooled selected | 0.196037 +/- 0.021105 | 0.575777 +/- 0.067920 | 0.949667 |
| composition | MAML frozen | 0.994954 +/- 0.434564 | 3.213730 +/- 1.718430 | 5.221492 |
| composition | MAML legacy | 0.968374 +/- 0.281624 | 2.914689 +/- 0.593533 | 5.669541 |
| composition | MAML selected | 0.783393 +/- 0.306938 | 2.407159 +/- 1.057156 | 4.520421 |
| composition | Pooled frozen | 0.224350 +/- 0.019297 | 0.637916 +/- 0.066841 | 1.188731 |
| composition | Pooled legacy | 0.595454 +/- 0.070990 | 1.861380 +/- 0.361512 | 3.576835 |
| composition | Pooled selected | 0.224100 +/- 0.019213 | 0.636713 +/- 0.066003 | 1.187780 |
| ood | MAML frozen | 1.059130 +/- 0.439464 | 2.959443 +/- 1.551324 | 5.716696 |
| ood | MAML legacy | 1.505934 +/- 0.396910 | 4.774976 +/- 1.223563 | 9.790852 |
| ood | MAML selected | 0.903507 +/- 0.293694 | 2.620318 +/- 1.114861 | 5.296839 |
| ood | Pooled frozen | 0.372639 +/- 0.010915 | 1.013168 +/- 0.088817 | 1.532153 |
| ood | Pooled legacy | 1.038299 +/- 0.067932 | 3.490448 +/- 0.074594 | 6.748737 |
| ood | Pooled selected | 0.372385 +/- 0.010878 | 1.012622 +/- 0.089142 | 1.529410 |

![Independent test at K=20](../../results/reacher_revalidation_v1/analysis/test_k20.png)

### K=100 (secondary)

| Group | Model/update | H100 mean +/- SD | H100 p95 +/- SD | Mean cell maximum |
| --- | --- | ---: | ---: | ---: |
| single | MAML frozen | 0.930573 +/- 0.428618 | 2.995012 +/- 1.689012 | 5.258093 |
| single | MAML legacy | 0.542342 +/- 0.242782 | 1.480417 +/- 0.592310 | 3.099414 |
| single | MAML selected | 0.485463 +/- 0.228147 | 1.335625 +/- 0.517784 | 2.733919 |
| single | Pooled frozen | 0.196094 +/- 0.021128 | 0.575486 +/- 0.068632 | 0.950161 |
| single | Pooled legacy | 0.320340 +/- 0.065351 | 0.912077 +/- 0.156920 | 2.027784 |
| single | Pooled selected | 0.191883 +/- 0.023110 | 0.588010 +/- 0.048702 | 0.905286 |
| composition | MAML frozen | 0.994954 +/- 0.434564 | 3.213730 +/- 1.718430 | 5.221492 |
| composition | MAML legacy | 0.566053 +/- 0.207398 | 1.548659 +/- 0.347080 | 2.563563 |
| composition | MAML selected | 0.538797 +/- 0.200432 | 1.484429 +/- 0.376961 | 2.569004 |
| composition | Pooled frozen | 0.224350 +/- 0.019297 | 0.637916 +/- 0.066841 | 1.188731 |
| composition | Pooled legacy | 0.349324 +/- 0.042190 | 1.007036 +/- 0.118696 | 2.083085 |
| composition | Pooled selected | 0.222224 +/- 0.015407 | 0.611613 +/- 0.019023 | 1.265393 |
| ood | MAML frozen | 1.059130 +/- 0.439464 | 2.959443 +/- 1.551324 | 5.716696 |
| ood | MAML legacy | 0.766306 +/- 0.220730 | 2.327732 +/- 0.661532 | 5.143488 |
| ood | MAML selected | 0.713342 +/- 0.193996 | 2.191661 +/- 0.641261 | 4.734004 |
| ood | Pooled frozen | 0.372639 +/- 0.010915 | 1.013168 +/- 0.088817 | 1.532153 |
| ood | Pooled legacy | 0.450451 +/- 0.036933 | 1.320439 +/- 0.109836 | 2.104213 |
| ood | Pooled selected | 0.361743 +/- 0.012667 | 1.029736 +/- 0.062793 | 1.453039 |

![Independent test at K=100](../../results/reacher_revalidation_v1/analysis/test_k100.png)

## Does selection improve stability consistently?

Selected MAML improves H100 mean relative to its own frozen initialization in
all nine seed/collection cells in each group at both budgets. Mean reductions
at K=20 are 23.53%, 21.26%, and 14.69% for single/composition/out-of-range tasks.
P95 reductions are 31.05%, 25.10%, and 11.46%; the out-of-range reduction holds
in all seed averages but only seven of nine individual cells. Thus there is a
real adaptation benefit relative to MAML's own weak initial predictor, alongside
a clear loss against the stronger ordinary baseline.

Against the legacy update, every MAML group/budget has lower aggregate H100
mean and p95, but not every seed/collection comparison improves. For example,
K=20 composition p95 improves in only two of three trained seeds; K=100
single-factor mean improves in only two of three collection averages. The
K=100 composition mean maximum even increases slightly (2.563563 to 2.569004).
Do not label this universally improved long-horizon stability.

| K | Group | Method | Mean change vs legacy | P95 change vs legacy | Max change vs legacy | Better mean seeds / collections / cells |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 20 | single | maml | -29.78% | -38.90% | -23.28% | 3/3; 3/3; 8/9 |
| 20 | single | finetune | -70.37% | -75.18% | -78.24% | 3/3; 3/3; 9/9 |
| 20 | composition | maml | -19.10% | -17.41% | -20.27% | 3/3; 3/3; 8/9 |
| 20 | composition | finetune | -62.36% | -65.79% | -66.79% | 3/3; 3/3; 9/9 |
| 20 | ood | maml | -40.00% | -45.12% | -45.90% | 3/3; 3/3; 9/9 |
| 20 | ood | finetune | -64.14% | -70.99% | -77.34% | 3/3; 3/3; 9/9 |
| 100 | single | maml | -10.49% | -9.78% | -11.79% | 3/3; 2/3; 6/9 |
| 100 | single | finetune | -40.10% | -35.53% | -55.36% | 3/3; 3/3; 9/9 |
| 100 | composition | maml | -4.82% | -4.15% | +0.21% | 3/3; 3/3; 6/9 |
| 100 | composition | finetune | -36.38% | -39.27% | -39.25% | 3/3; 3/3; 9/9 |
| 100 | ood | maml | -6.91% | -5.85% | -7.96% | 3/3; 3/3; 8/9 |
| 100 | ood | finetune | -19.69% | -22.02% | -30.95% | 3/3; 3/3; 9/9 |

Selected ordinary fine-tuning strongly improves the bad legacy-update baseline.
Relative to frozen pooled prediction, however, K=20 H100 changes are only about
-0.03%, -0.11%, and -0.07%. At K=100, H100 improves by approximately 2.15%, 0.95%,
and 2.92%, while single-factor/out-of-range p95 worsen and composition maxima
worsen. Neither method establishes a large, uniform adaptation benefit against
the frozen pooled baseline in this protocol.

Increasing K from 20 to 100 lowers the selected MAML mean and p95 in every group.
Since the selected learning rate/update count also changes with K, this contrast
does not isolate a causal effect of sample count. The legacy fixed-setting
contrast is retained in the table for that separate descriptive comparison.

## One-step prediction and recursive error

All rollouts start from the same true query state and then feed back predicted
states for 100 steps under the same actions. A separate teacher-forced path
evaluates independent one-step accuracy at actual states; it never supplies
states to the recursive path. Errors use source-state standard deviations.

At out-of-range K=20, MAML's legacy adaptation cuts true-state one-step NMSE
from 0.027480 to 0.013626, but raises H100 from 1.059130 to 1.505934. Fine-tuning
cuts one-step error from 0.022564 to 0.014229 while raising H100 from 0.372639
to 1.038299. These are direct counterexamples to treating lower local error as
proof of a better long rollout. Selected MAML sacrifices some local accuracy
(0.022300) while improving H100 (0.903507).

At out-of-range K=100, selected MAML has better one-step error than selected
fine-tuning (0.011253 versus 0.020655), but worse H100 (0.713342 versus 0.361743).
The curves show the accumulation difference; they do not uniquely identify
whether representation geometry, optimization, coverage, or model bias causes it.
Cosine/sine outputs remain unconstrained, exactly as in the frozen pilot model.

![Recursive error curves](../../results/reacher_revalidation_v1/analysis/test_curves.png)

## Integrity, costs, and limitations

All 86 tests and Ruff checks passed before full execution. The smoke used old
pilot physical tasks and a separate random stream, without changing the grid.
The independent audit reloaded every saved trace and recomputed 7,344 validation
and 2,592 test records, 5,875,200 and 2,073,600 episode-step records, all 1,632/288
summary means and SDs, and all 216/432 support hashes. Both stages are finite.
Checkpoint/source-data hashes, source-only normalization, nested/matched support,
zero-update invariance, selection seals, and raw output hashes were verified.
All three figures were visually inspected.

Validation collection/evaluation took 211.969 seconds; the test took 119.797 seconds on CPU. These are measured stage costs, excluding separate audits/plotting and prior source training. No retraining occurred in this round.

The experiment is low-dimensional state-based prediction in a simulator with
known state access and stationary hidden gain changes. Source training used only
nine axis-aligned physical tasks and a 300-update pilot budget. The original
checkpoint selection itself used the legacy adaptation setting; the user-requested
fixed-checkpoint constraint prevents jointly retuning checkpoint choice here.
Consequently these results cannot rule out better MAML training or checkpoint
selection. Query actions come from a fixed exploratory policy, not a learned
controller. There is no reward/planning/visual benchmark result. Fixed test gains
and three trained seeds do not support broad population or significance claims.

Group/seed/collection tables address aggregation and selection biases; all
candidate results remain archived. No outcome-based failure filtering, post-test
retuning, or benchmark replacement occurred. Development history is preserved.
Associations between local and recursive error do not establish causation.

## Course decision and reproducible artifacts

Close this bounded experiment and keep the course scope at sine, Cartpole, and
Reacher. The mainline is **when few-shot dynamics adaptation helps and why its
benefit must be tested against strong baselines at the intended rollout horizon**.
MAML remains the primary method; the conclusion need not be universal superiority.
Use the [course completion map](https://github.com/ArthasL1/adaptive-world-models/blob/ca8b8356664d08222244d95f8056490eb3a23c2d/docs/course_project_completion.md) for the nine-page
report, related-work gaps, presentation, and remaining submission requirements.
No additional method or environment sweep is automatically initiated.

Artifacts: [validation selection](../../results/reacher_revalidation_v1/validation/selection_seal.json),
[complete test summary](../../results/reacher_revalidation_v1/test/summary.csv),
[paired comparisons](../../results/reacher_revalidation_v1/analysis/paired_comparisons.csv),
[global episode maxima](../../results/reacher_revalidation_v1/analysis/global_episode_maxima.csv),
and [independent test audit](../../results/reacher_revalidation_v1/analysis/test_audit.json).
Raw arrays/checkpoints stay local; compact outcomes, manifests, hashes and code
are versioned. The recorded source revision and retained pilot artifacts are
required for deterministic reproduction. Existing runs are protected against
overwrite, and historical episode streams cannot be collected a second time.

```powershell
# Original ordered workflow, in a separate checkout with retained source artifacts:
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_revalidation --role validation
.\.venv\Scripts\python.exe scripts/analyze_reacher_revalidation.py --role validation
# Publish and verify the selection seal before test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_revalidation --role test
.\.venv\Scripts\python.exe scripts/analyze_reacher_revalidation.py --role test
```
