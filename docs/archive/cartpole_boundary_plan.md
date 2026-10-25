## Material Passport

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

- Artifact: boundary-preserving source-diversity experiment plan.
- Mode: bounded code experiment, followed by descriptive validation.
- Status: fixed before full 17-task training.
- Language: English. Communication with the project team is Chinese.
- Evidence class: development diagnostic using previously analyzed target tasks.

## Question and primary contrast

Does preserving the source boundary mass while subdividing only interior tasks
improve exact MAML's out-of-range prediction with 20 support transitions?
The primary outcomes are H100 endpoint NMSE mean, episode p95, and episode maximum,
computed per training seed and then summarized as mean and sample SD across seeds
0, 1, and 2. Lower is better. Report both 17-minus-9 and 17-minus-25 paired contrasts.
Do not select a winner from only one tail statistic.

## Source intervention

The retained 9- and 25-task arms contain 10,800 transitions each. Construct a third
arm entirely from their existing, paired source episode bank:

| Parent strata | Parameters | Allocation in the 17-task arm |
| --- | --- | --- |
| Nominal | gain 1, damping .05 | 24 episodes, 1,200 transitions |
| Gain boundaries | .6 and 1.4, damping .05 | 24 episodes / 1,200 transitions each |
| Damping boundaries | 0 and .2, gain 1 | 24 episodes / 1,200 transitions each |
| Interior gain | .8 and 1.2 families | Three children per parent, 8 episodes / 400 transitions each |
| Interior damping | .02 and .1 families | Three children per parent, 8 episodes / 400 transitions each |

Thus 5 intact tasks plus 12 interior subtasks give 17 tasks. Every parent retains
1,200 transitions, half support and half query; all episodes have 50 transitions.
Exact boundary mass is 1/9 per boundary, as in the 9-task arm, rather than 1/27
as in the 25-task arm. The same reset and action slots are reused. No true physical
parameters enter the learner. Normalization uses the identical 4,400 common source
transitions. Weighted parameter means and overall ranges are preserved.

The intervention changes the physical source distribution and data per interior
task together. It is not a pure test of task count. Comparing 17 against 25 changes
boundary neighborhoods, while comparing 17 against 9 changes interior diversity.

## Fixed training, selection, and evaluation

- Exact second-order MAML and ordinary pooled pretraining: same 4,933-parameter
  model, single-step outer loss, optimizer, 1,500 iterations, and batch sizes.
- MAML source inner adaptation: learning rate .1, 20 updates, 100 support samples.
- Same deterministic parent/child schedule, initialization, normalization, source
  sample RNG, and total transition draws for each method and seed.
- Checkpoints selected by the same balanced H10 validation objective, every 50
  iterations, on the same 14 validation tasks and three support pools at K=100.
  Select the earliest minimum. Do not select on the retained test metrics.
- Target adaptation: .1 learning rate, 20 updates, K=20/100/200. Three independent
  support pools per task, eight disjoint query episodes per pool.
- Same 28 retained targets, query trajectories, and nested support indices as the
  completed 9-versus-25 study. Primary analysis: eight out-of-range tasks at K=20.
- Secondary: all groups/budgets, ordinary fine-tuning, MAML and pooled frozen
  controls, H10/H50 errors, per-task/pool/episode outcomes, and nonfinite counts.

## Integrity and interpretation

Preserve historical seals and checkpoints. Verify archived inputs/results against
published commit c59f1adec46f7af02390365ba30080fe0845656d and original training code
against its recorded commit. The sole shared training change replaces the old
condition-specific child lookup with a lookup that falls back to the intact
parent's task. A strict source-hash check permits exactly this replacement.
New modules receive their own execution hash and selection seal.

Run an eight-update smoke test on retained validation tasks only, then commit the
source and plan. Train the six new models with a bounded 2,400-second stage. Check
matched costs and initialization, archive and commit selection before diagnostic
evaluation. Recompute all 6,048 historical target records and require exact equality
with the sealed old results; append 3,024 new records. Preserve all raw metrics in
lossless compressed CSV archives and inspect figures before reporting.

This target set informed the present hypothesis, so the result cannot serve as a
new independent final test. Three training seeds describe variability, not a
population significance result. Repeated support pools and episodes share models
and targets and must not be treated as independent training replicates. A successful
contrast would support this source-mixture explanation on the retained diagnostic
set, not establish a universal causal mechanism or MAML superiority.

## Commands

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.boundary_run train --output outputs/cartpole_boundary_smoke_v1 --smoke
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m adaptive_world_models.boundary_run train --output outputs/cartpole_boundary_v1
.\.venv\Scripts\python.exe scripts/analyze_boundary.py selection --output results/cartpole_boundary_selection_v1
# Commit the selection archive before the following command.
.\.venv\Scripts\python.exe -m adaptive_world_models.boundary_run evaluate --output outputs/cartpole_boundary_v1
.\.venv\Scripts\python.exe scripts/analyze_boundary.py results --output results/cartpole_boundary_v1
```
