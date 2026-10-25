# Reacher Transfer Pilot: Pipeline Complete, Adaptation Benefit Unestablished

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded experiment with descriptive validation
- Date: 2026-10-24
- Status: three-seed, three-validation-collection pilot completed
- Execution source: `fcfd645e88a6e18252b8c20cb057ab403e55f59e`
- Evidence class: validation only; no final-test tasks or episodes collected

## Outcome

The Reacher collection, exact-MAML training, normalization, adaptation, and
common-start recursive evaluation pipeline works under the bounded budget.
All predictions are finite. However, the current fixed .1/20 update does not
establish useful long-horizon adaptation: frozen pooled pretraining has the
lowest aggregate H100 in every validation group at both K=20 and K=100.
MAML does not beat ordinary fine-tuning on any of those aggregate H100 means.
Do not interpret pipeline completion as a positive application result.

This pilot follows the failed MAML consistency/transfer gate in the
[final Cartpole control](cartpole_conservative_results.md). Cartpole method
iteration is closed. Reacher was chosen for controlled physical variation and
resource feasibility before seeing its performance, not because MAML was expected
to win. No further Cartpole tuning is part of this transition.

## Protocol and physical checks

Use the official DMC `reacher/easy` implementation, with independently scaled
shoulder and wrist actuator gears. Native damping, masses, joint limits, and
official reset behavior remain unchanged. The six-component state is the cosine
and sine of each joint angle plus both joint velocities. Two actions control the
motors. Hidden gains are metadata only and never learner inputs.

The official goal position is randomized, but goal geometry does not define a
dynamics task. It is omitted from joint-state prediction; the pilot does not
predict reward or evaluate a controller. Same-state/action tests verify that
changing the gain changes the next state, changing one gain affects only its
intended actuator, changing goal position leaves joint dynamics unchanged, and
repeated seeded simulation is exact. The implementation and robot structure were
checked against the [official environment](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/reacher.py)
and [model](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/reacher.xml).
The installed dm_control 1.0.49 Python/XML file hashes are archived.

The [fixed plan](reacher_pilot_plan.md) uses nine source tasks: nominal gains (1,1),
four shoulder-only and four wrist-only changes at .6/.8/1.2/1.4. Six validation
tasks comprise two single-factor, two combination, and two out-of-range pairs.
All task pairs are distinct between source and validation. Three independent
validation collections share those physical tasks but not episode streams.

Each task has twelve 100-step episodes, four support and eight query. The total
collection is 32,400 transitions: 10,800 source and 21,600 validation. K=20/100
supports are nested and shared across models and trained seeds. The candidate
pool contains 400 transitions; K is the adaptation-label count, not the entire
interaction cost. Uniform actions are held for five control steps.

Train both methods for 300 iterations with three seeds and a width-64, two-hidden-
layer Tanh residual model (5,126 parameters). Full second-order MAML uses 100
support and 64 query transitions per sampled source task; pooled pretraining uses
164, matching source transition draws at 196,800 per method and seed. This matches
label-draw budgets, not compute. Source support/query episodes are disjoint.
Normalization is fit on source data only and matches every saved checkpoint.

Checkpoint selection uses post-adaptation K=20 H100 on validation collection 1,
every 50 iterations. The selected MAML iterations are 250/300/300; pooled models
select 300/300/300. Full evaluation includes all three validation collections.
Collections 2/3 use new trajectories on the same validation tasks; none is an
untouched-task final test. Adaptation settings were fixed for feasibility and have
not yet been tuned for this domain. Cartpole weights or selected fractions are
not transferred.

## Validation results

H100 is source-normalized state error at the final step from one common initial
state per query episode. Values below average collections and trained seeds;
the archive includes all seed/collection cells and sample SDs.

| Group | K | Frozen MAML | Adapted MAML | Frozen pooled | Ordinary fine-tuning |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single-factor | 20 | 0.9097 | 0.6667 | 0.1985 | 0.3934 |
| Combination | 20 | 1.0118 | 0.9411 | 0.2387 | 0.6100 |
| Out-of-range | 20 | 0.9314 | 1.1340 | 0.3314 | 0.9861 |
| Single-factor | 100 | 0.9097 | 0.5517 | 0.1985 | 0.3419 |
| Combination | 100 | 1.0118 | 0.6085 | 0.2387 | 0.3551 |
| Out-of-range | 100 | 0.9314 | 0.6378 | 0.3314 | 0.5042 |

At out-of-range K=20, MAML teacher NMSE falls from 0.02810 to 0.01246 with
adaptation, while H100 increases from 0.9314 to 1.1340. Fine-tuning teacher NMSE
falls from 0.02430 to 0.01463, while H100 increases from 0.3314 to 0.9861.
Local improvement again does not establish a recursive benefit. MAML improves
relative to its own frozen model in the other five group/budget aggregates, but
still loses to the stronger frozen pooled comparator.

For out-of-range K=20, adapted MAML p95/mean maximum are 3.4288/4.4190, versus
2.7496/3.6876 for fine-tuning and 0.7924/0.9239 for frozen pooled. Each tail cell
contains only two tasks x eight query episodes = 16 outcomes. Average cells
within a seed before the three-seed mean/SD; these tails are pilot diagnostics,
not reliable rare-event estimates or comparable populations to Cartpole tails.

![Reacher validation H100](../../results/reacher_pilot_v1/validation_h100.png)

## Verification, cost, and limits

- A separate two-update, one-seed smoke completed in 15.532 seconds, producing
  24 finite cases. It tested execution, not learning performance.
- The full project suite passed 81 tests before the full pilot, including five
  new Reacher physical/leakage checks and three new Cartpole gate checks.
- Full pilot time: 101.485 seconds on CPU with one PyTorch thread, including
  17.157 seconds of collection. MAML training/selection took about 21.4-22.4
  seconds per seed; pooled training/selection about 1.34-1.38 seconds per seed.
- All 432 case records and 345,600 episode-step predictions were checked against
  raw traces. No nonfinite value occurs. At step one, teacher and recursive errors
  agree exactly. Queries never enter adaptation.
- All 36 support-set identities match across trained seeds and methods; 108
  frozen-control groups are invariant to K. Adaptation does not mutate weights
  or buffers in the loaded source models. Every Cartpole checkpoint remains unchanged.
- Dataset, execution-code, dependency, checkpoint, and installed simulator hashes
  are preserved. All nine saved models' normalization buffers exactly match
  source-only recomputation. The figure was visually inspected.
- Independent reaggregation reproduces all 192 archived means and sample SDs;
  every result checksum and all three compressed curve partitions were verified.
- The 300-update budget, six validation tasks, inherited update settings, and
  checkpoint-selection reuse limit interpretation. Most checkpoints lie at the
  budget boundary, but this alone does not prove that more training will help.
  Different states, resets, parameter families, and scales preclude direct
  comparison of absolute error with Cartpole.

The [archive](../../results/reacher_pilot_v1) includes case/episode records, complete
curves, source-normalization statistics, checkpoint metadata and training logs,
matched-support hashes, summaries, provenance, and figure files. Datasets,
checkpoint weights, and raw full traces remain local. Reanalyze into a fresh path:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_reacher_pilot.py --output results/reacher_pilot_reanalysis_v2
```

## Next decision and interpretation audit

Before a formal Reacher test, define a bounded, matched validation protocol for
adaptation rate/update count, explicitly retaining zero updates. Determine whether
adaptation can beat frozen pooled prediction under the intended target shift and
K budget, and preserve the negative answer if it cannot. Fix the formal training
budget and choices before collecting final tasks and three independent support/
query batches. Do not expand shifts merely to obtain a MAML win.

All 11 fallacy categories were checked: report groups and seed/collection cells
separately (Simpson/ecological); retain all planned outcomes (selection/Berkson,
survivorship); do not filter on successful adaptation (collider); state denominators
and small tail populations (base rates); do not attribute new-domain differences
to improvement (regression to the mean); do not replace the fixed pilot with its
best subgroup (look-elsewhere/forking paths); do not infer a neural mechanism or
causal direction from local/recursive associations (correlation and reverse
causality). No significance, novelty, final-test, or control-performance claim is made.
