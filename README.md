# Adaptive World Models

**Research question:** Can MAML adapt an action-conditioned world model to unseen combinations of physical dynamics changes more effectively than pooled pretraining followed by fine-tuning, under the same target-data budget?

CSCI5150 course project by Zeqi Li, Shengnan Cai, and Zhaotan Lin.

This repository starts with state-based dynamics prediction in the official DeepMind Control Suite. It implements full second-order MAML, pooled pretraining, fine-tuning, frozen-model evaluation, random initialization with adaptation, and a persistence baseline. The course scope is now fixed to state-based sine, Cartpole, and Reacher evidence; visual modeling is outside the current deliverable.

## Current course milestone

The [Cartpole source-exposure control](docs/cartpole_fairness_results.md) is complete.
Ordinary pretraining now draws 984,000 source transitions per seed, matching
MAML's full training budget, with fixed data/model/loss and 1,500 updates. Three
exact historical replays, validation-only selection, 28 fresh test pairs, and
three independent collections preserve the controls. Increased pooled exposure
does not consistently improve H100: out-of-range K=20 mean falls only 0.79%
while p95 rises 2.98%. At K=100, MAML beats matched fine-tuning on combination
mean/p95 by 24.85%/8.79% in all seed averages, but its maximum error is worse.
Ordinary fine-tuning wins every group's mean and p95 at K=20. The original H10
checkpoint policy remains a limitation. No further method search is planned.

The [Reacher training-budget contrast](docs/reacher_budget_results.md) is complete:
three seeds per method, identical source data/model/loss, exact replay of the
300-update baseline, and training continued to 1,500 updates. Validation-only
checkpoint/adaptation choices were sealed before 24 fresh tasks and three
independent trajectory collections. MAML H100 means improve by 47.41-66.20%
across groups and K=20/100; means, p95, and mean cell maxima improve in all nine
seed/collection cells relative to its 300-budget arm. Ordinary fine-tuning
still wins at K=20. At out-of-range K=100, MAML H100 is 0.268683 versus 0.300818
for fine-tuning, a 10.68% reduction in all three seed averages; its small p95
advantage is not consistent across seeds and collections. Most primary gains
survive with adaptation settings fixed. This updates the earlier
[300-budget comparison](docs/reacher_revalidation_results.md), without claiming
universal MAML superiority. The [course completion map](docs/course_project_completion.md)
connects the evidence to the required nine-page report and presentation.

## Scope and status

- Initial environment: `cartpole/swingup`.
- Changes: actuator gear multiplier and additive generalized-coordinate damping.
- Source training includes single-factor changes around a nominal configuration.
- Tests separate held-out single-factor configurations, combinations, and out-of-range factor levels. The latest independent grid also includes new intermediate factor values within the source ranges.
- The few-shot protocol and physical interventions are our extensions, not an official DMC leaderboard protocol.
- The initial pilot, coverage diagnostic, alignment ladder, multi-step outer-loss ablation, sine positive control, repeated-support diagnostic, sealed independent revalidation test, independent-support identification diagnosis, sealed learned-context comparison, fixed-data task-diversity contrasts, frozen-model collection replication, conservative adaptation, Reacher training-budget contrast, and Cartpole source-exposure control have completed. All 95 scientific correctness tests passed in the latest full suite, including shared-core sine meta-gradients, exact update paths, selection integrity, historical data separation, physical replay, support identification, recursive error decomposition, and exact training replay.
- The sine positive control demonstrates few-shot MAML gains in all three seeds against validation-tuned pooled pretraining with the same source label count. At five updates, MAML MSE is 0.5443/0.2300/0.0910 for K=5/10/20, versus 2.1631/1.7413/1.3135 for pooled fine-tuning. Fixed-rate repeated updates can still become unstable.
- Cartpole now shows a conditional MAML advantage on a fresh grid with unchanged checkpoints: in-range combination H100 error is 6.8%/15.5%/16.3% lower at K=20/100/200, with all three seeds agreeing. Out-of-range aggregate advantages disappear, and mean seed maxima can be worse even when mean error and p95 improve. Earlier development failures remain preserved.
- Expanded validation includes 14 new tasks and ten support draws. All 54 selections still choose rate 0.1 and 20 updates, so retuning itself causes no improvement. The choices were committed before collecting 28 independent test tasks; ten draws from the same support pool are not ten independent collections.
- A subsequent development diagnosis keeps the same queries but collects three independent support pools per task. MAML H100 is lower than fine-tuning and a new ridge residual-head baseline in every seed/group/budget aggregate, including out-of-range tasks; support-pool variation remains large. This does not replace the earlier out-of-range near-tie or establish universal extrapolation gains.
- Privileged identification with the exact simulator recovers gain/damping from even 20 support transitions to approximately data precision. This demonstrates usable parameter information under a strong physical prior, not equivalence to a learned baseline. The ridge head can produce extreme recursive errors, motivating a separate learned low-dimensional context comparison.
- The learned-context comparison uses 14 fresh validation tasks, 28 independently sealed test tasks, three training seeds, and three support pools. The context model improves out-of-range H100 over its no-context control at K=100/200 but worsens single-factor means. Shuffled-delta context performs almost identically at K=100, so physical identification by the encoder is unproven. MAML beats fine-tuning in all seed/group means except out-of-range K=20, where it is 19.3% worse; out-of-range p95 also worsens when increasing K from 100 to 200.
- A fixed-data source-diversity contrast is now complete: nine versus 25 tasks, 10,800 transitions per arm, identical model/loss/adaptation and training budgets, three seeds, and a sealed fresh test. At K=20 out of range, 25-task MAML raises H100 mean by 7.19% and p95 by 11.92% in every seed, while lowering the mean seed-wise maximum by 3.12%. MAML still beats corresponding ordinary fine-tuning in every seed. Denser source discretization did not improve this primary endpoint; reduced boundary mass and per-task density remain hypotheses.
- The tested ten-step outer loss does not improve overall post-adaptation H100 error or episode tails. Lower seed dispersion alone does not establish better prediction stability.
- The boundary-preserving 17-task follow-up retains 10,800 transitions and all training settings. At out-of-range K=20 it reduces mean/p95 relative to 25 tasks but remains worse than nine: +3.08% mean, +7.87% p95, and +8.24% mean seed-wise maximum. Both tail measures worsen in every seed versus nine, and maxima worsen in every seed versus 25. MAML still beats matching fine-tuning in mean in all seeds, with a 19.95% aggregate reduction. This reused grid is a development diagnostic; all 6,048 historical records reproduce exactly.
- The frozen-model replication collects three fresh support/query batches (100,800 transitions) on the inspected 28-task grid, retaining all 9/17/25-task checkpoints, three trained seeds, and .1/20 adaptation. At out-of-range K=20, MAML H100 relative to fine-tuning changes by -2.37%/+1.81%/+17.68%; its p95 and maxima are worse in all allocations. The earlier roughly 20% advantage does not replicate at comparable magnitude. In-range H100 gains persist in every seed at K=20/100, while lower true-state one-step error can coexist with worse recursive prediction. Crossed support/query evaluation shows substantial support-conditioned sensitivity, without identifying a unique cause. No method change or Reacher experiment was started in that round.
- The sealed conservative-update control is complete with six unchanged nine-task checkpoints, 18 new validation and 28 new test configurations, and three independent collections per split. Validation selects displacement fractions MAML .5/1 and fine-tuning .25/.5 for K=20/100. At out-of-range K=20, MAML lowers H100 mean/p95/max by 10.90%/30.08%/28.99%, but worsens one seed, one collection, and in-range means. It fails the predeclared gate; fine-tuning passes. Cartpole method iteration is now closed, preserving the stronger baseline and all negative evidence.
- The Reacher transfer pilot used three seeds, 300 training iterations, nine source tasks, six validation tasks, and three validation collections. Hidden shoulder/wrist gains change joint dynamics; state and action dimensions are 6/2. Formal adaptation validation and independent testing subsequently completed, followed by the paired 300-versus-1,500 training-budget control above. No state-structure intervention has been run.
- See the latest [Reacher budget results](docs/reacher_budget_results.md), [Reacher adaptation test](docs/reacher_revalidation_results.md), [Reacher pilot results](docs/reacher_pilot_results.md), [conservative-update results and Cartpole closure](docs/cartpole_conservative_results.md), [collection replication and error decomposition](docs/cartpole_replication_results.md), [boundary-preserving results](docs/cartpole_boundary_results.md), [fixed-data diversity results](docs/cartpole_diversity_results.md), [learned-context results](docs/cartpole_context_results.md), [identification and independent-support results](docs/cartpole_identification_results.md), [expanded-validation results](docs/cartpole_revalidation_results.md), [sine reproduction](docs/sinusoid_reproduction_results.md), [Cartpole support-budget analysis](docs/cartpole_budget_diagnostic_results.md), and [task suitability memo](docs/task_suitability.md). Earlier [multi-step loss](docs/multistep_loss_results.md), [alignment](docs/alignment_results.md), [coverage](docs/coverage_diagnostic_results.md), and [initial pilot](docs/pilot_results.md) results remain preserved.
- The course experiment scope is closed to the completed sine, Cartpole, and Reacher studies. Remaining work is the report, presentation, team review, and submission; no new method or environment is planned.

## Installation

Use a dedicated virtual environment. The initial local environment uses Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The lock file records the tested Windows environment, including a CUDA 12.6 PyTorch wheel. CPU execution is sufficient for the initial small MLP pilot. For another platform, install an appropriate PyTorch build and resolve `pyproject.toml`, then record a separate platform lock.

## Reproduce the pilot

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\awm.exe collect --config configs/cartpole_pilot.json --data data/cartpole_pilot_v1
.\.venv\Scripts\awm.exe run --config configs/cartpole_pilot.json --data data/cartpole_pilot_v1 --output outputs/cartpole_pilot_v1 --device cpu
```

Collection refuses to overwrite nonempty datasets. Runs refuse to overwrite existing output directories. Choose a new versioned path for a new experiment.

Outputs include dataset checksums, run provenance, source training logs, model checkpoints, validation-only adaptation selection, per-environment metrics, and PNG/PDF figures.

## Reproduce the three-seed diagnostic

The [fixed diagnostic plan](docs/coverage_diagnostic_plan.md) specifies four conditions and their limitations. Run the commands in its [result note](docs/coverage_diagnostic_results.md#reproduction). The expanded protocol uses stratified simulator resets and twelve shorter episodes while keeping 1,200 transitions per configuration. It is a custom initial-state distribution, not the standard swing-up reset benchmark.

`awm evaluate` reuses saved checkpoints, verifies their data and training configuration, and changes only validation-based adaptation selection. Dataset identity is independent of training seeds and hyperparameters. The older dataset manifest format remains supported for its original configuration.

## Evaluation rules

The [alignment plan](docs/alignment_plan.md) fixes deployment settings from prior validation and matches checkpoint-scoring starts across horizons. The subsequent [outer-loss plan](docs/multistep_loss_plan.md) keeps those settings and isolates recursive prediction from additional source supervision. Its [result note](docs/multistep_loss_results.md#reproduction) gives reproduction commands. Neither update alignment nor the tested ten-step outer loss has established consistent long-rollout stability or a MAML advantage.

1. Environment configurations do not overlap across splits.
2. Support and query come from different episodes.
3. Every method receives the same nested target support samples.
4. Normalization uses source training data only.
5. Checkpoints and adaptation hyperparameters use validation environments only.
6. Open-loop predictions receive recorded future actions but no intermediate true states.
7. Report variability across independent training seeds and environments in the final study.
8. Random initialization shares source-derived normalization; it isolates learned initialization rather than representing a strictly target-only learner.
9. Lower prediction error alone does not demonstrate better control performance.

See [the research plan](docs/research_plan.md), [protocol](docs/protocol.md), and [experiment log](docs/experiment_log.md).

## Reproduce the positive control and support-budget diagnostic

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.sinusoid --config configs/sinusoid_reproduction.json --output outputs/sinusoid_reproduction_v1
.\.venv\Scripts\python.exe scripts/analyze_sinusoid.py --run outputs/sinusoid_reproduction_v1 --output results/sinusoid_reproduction_v1
.\.venv\Scripts\python.exe -m adaptive_world_models.budget_diagnostic --output outputs/cartpole_budget_diagnostic_v1
.\.venv\Scripts\python.exe scripts/analyze_budget_diagnostic.py --run outputs/cartpole_budget_diagnostic_v1 --output results/cartpole_budget_diagnostic_v1
```

The Cartpole diagnostic requires the saved single-step checkpoints and coverage-v2 data from the prior study. Use new output paths for reruns. The sine experiment is a paper-informed PyTorch reproduction, not an exact execution of the original TensorFlow program. All nonfinite or unfavorable task outcomes remain in the result tables. Existing Cartpole test groups have been inspected repeatedly and are development diagnostics; future final evaluation requires new tasks and episodes.

## Reproduce expanded validation and the independent test

Follow the [revalidation protocol](docs/cartpole_revalidation_plan.md) and the [full reproduction instructions](docs/cartpole_revalidation_results.md#verification-cost-and-reproduction). Source models stay fixed; selection is completed and archived before test collection. The historical-data audit rejects previously generated streams and test tasks, so a full deterministic rerun requires a separate clean checkout with the original source artifacts, not just a new output path in this populated workspace. Existing local outputs can be reanalyzed directly into a new result directory. The independent test was untouched at selection time; after this report it is development evidence for any future method changes.

The [identification plan](docs/cartpole_identification_plan.md) and its [result note](docs/cartpole_identification_results.md#verification-and-reproduction) document the latest development diagnostic and reproduction commands. Its fixed query tasks have already been inspected; fresh support collections do not make them a new blind test.

## Version control

The private remote is `ArthasL1/adaptive-world-models`. Initial publication uses the authenticated GitHub connector. Local and remote commit identities are verified before advancing local references. Ordinary terminal `git push` still requires a separate Git credential-manager login; no credentials are stored in this repository. Data and checkpoints stay local, while compact result snapshots are versioned.

## References

- Finn, Abbeel, and Levine (2017). [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://proceedings.mlr.press/v70/finn17a.html).
- Nagabandi et al. (2019). [Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning](https://arxiv.org/abs/1803.11347).
- Lee et al. (2020). [Context-aware Dynamics Model for Generalization in Model-Based Reinforcement Learning](https://proceedings.mlr.press/v119/lee20g.html).
- [DeepMind Control Suite official implementation](https://github.com/google-deepmind/dm_control).

## Attribution

The experiment implementation is project-specific. Simulation is provided by the separately installed `dm_control` and MuJoCo packages. MAML and related adaptation ideas are prior work. This code does not claim to reproduce the full GrBAL control system.


## Reproduce the sealed context comparison

The [context plan](docs/cartpole_context_plan.md) fixes training, task pairs, controls, and the selection seal. The [result report](docs/cartpole_context_results.md) documents costs, limits, and failure boundaries. Existing MAML/pooled checkpoints are unchanged. Full test collection requires the committed selection seal; raw datasets and weights remain local.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.context_run train --output outputs/cartpole_context_v1
# Archive and commit the selection before independent test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.context_run test --output outputs/cartpole_context_v1
.\.venv\Scripts\python.exe scripts/analyze_context.py --output results/cartpole_context_v1
```

## Reproduce fixed-data source diversity

The [diversity plan](docs/cartpole_diversity_plan.md) fixes paired source collections, normalization, equal data/update budgets, and the selection seal. The [result report](docs/cartpole_diversity_results.md) preserves the negative primary result and mixed tail behavior. The historical nine-task checkpoint is not the matched baseline: both new allocations are retrained under the common collection and normalization protocol.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.diversity_run train --output outputs/cartpole_diversity_v1
.\.venv\Scripts\python.exe scripts/analyze_diversity.py selection --output results/cartpole_diversity_selection_v1
# Commit selection before independent test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.diversity_run test --output outputs/cartpole_diversity_v1
.\.venv\Scripts\python.exe scripts/analyze_diversity.py test --output results/cartpole_diversity_v1
```

## Reproduce boundary-preserving source diversity

The [17-task plan](docs/cartpole_boundary_plan.md) retains nominal and boundary data
while subdividing only interior tasks. The [result report](docs/cartpole_boundary_results.md)
compares three seeds against the retained 9/25 arms, with identical target data and
fixed adaptation. This is development evidence on previously analyzed targets.
The new runner verifies historical artifacts against their published commits and
requires exact replay of all old target records. Historical seals remain unchanged.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.boundary_run train --output outputs/cartpole_boundary_v1
.\.venv\Scripts\python.exe scripts/analyze_boundary.py selection --output results/cartpole_boundary_selection_v1
# Commit selection before diagnostic evaluation.
.\.venv\Scripts\python.exe -m adaptive_world_models.boundary_run evaluate --output outputs/cartpole_boundary_v1
.\.venv\Scripts\python.exe scripts/analyze_boundary.py results --output results/cartpole_boundary_v1
```

Use new directories for reanalysis. Retraining requires a separately archived and
committed seal. Original 9/25 full-run entry points retain their strict execution
hash checks and should be reproduced from their original recorded source commit.

## Reproduce frozen-model collection replication

The [replication plan](docs/cartpole_replication_plan.md) fixes three fresh support
and query collections, K=20/100, both zero-update controls, common-start recursive
curves, and a signed error decomposition. The [results](docs/cartpole_replication_results.md)
include paired and crossed collection analyses without retraining or tuning.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.replication --data data/cartpole_replication_v1 --output outputs/cartpole_replication_v1
.\.venv\Scripts\python.exe scripts/analyze_replication.py --output results/cartpole_replication_v1
```

Full deterministic recollection requires the recorded execution commit, retained
source artifacts, and a separate checkout; the stream audit rejects already used
seeds. Reanalyze retained local outputs into a new result directory instead of
overwriting an archive. Raw traces stay local and compact outcomes are versioned.


## Conservative adaptation and Reacher transfer

The [conservative-update plan](docs/cartpole_conservative_plan.md) fixes endpoint
fractions, validation-only selection, and the stopping gate. Its complete
[results](docs/cartpole_conservative_results.md) retain partial MAML benefits and
the stronger fine-tuning improvement. Source checkpoints remain unchanged.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.conservative validation
.\.venv\Scripts\python.exe scripts/analyze_conservative.py validation --output results/cartpole_conservative_selection_v1
# Commit the validation archive before fresh-test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.conservative test
.\.venv\Scripts\python.exe scripts/analyze_conservative.py test --output results/cartpole_conservative_v1
```

The [Reacher transfer plan](docs/reacher_pilot_plan.md) uses hidden shoulder/wrist
actuator gains and a six-component joint state. Its first bounded experiment is
validation-only, with three seeds and 300 training iterations; no final-test data
are collected. It reuses the MAML core, not Cartpole weights or selected fractions.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_pilot
.\.venv\Scripts\python.exe scripts/analyze_reacher_pilot.py --output results/reacher_pilot_v1
```

Existing datasets/output directories are protected. Reanalysis uses a new result
path. A deterministic full rerun requires the recorded source revision and a
separate checkout with the needed historical artifacts; collecting genuinely new
data requires disjoint seeds and a newly recorded protocol.

## Completed Reacher adaptation validation and test

[Protocol](docs/reacher_revalidation_plan.md), [results](docs/reacher_revalidation_results.md),
and [course completion map](docs/course_project_completion.md). Validation uses
identical candidate grids and includes zero updates; its selection seal was
published before collecting the new test tasks. All models and normalization
remain fixed within that experiment. The later training-budget control below
tests the limitation of those 300-update models separately.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_revalidation --role validation
.\.venv\Scripts\python.exe scripts/analyze_reacher_revalidation.py --role validation
# Publish the validation archive and selection seal before test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_revalidation --role test
.\.venv\Scripts\python.exe scripts/analyze_reacher_revalidation.py --role test
```

The same protected-directory and historical-stream rules apply. The experimental
stage described here is complete. The later budget control and course-report
status below supersede this stage's interpretation. Unfavorable results remain
part of the application study, not a reason to restart method selection.

## Completed Reacher training-budget control

[Protocol](docs/reacher_budget_plan.md) and [results](docs/reacher_budget_results.md).
Both methods train through 1,500 updates on the unchanged source arrays. All six
300-update prefixes match exactly. Validation selects a checkpoint within each
budget, then selects target adaptation on the same prior validation data.
The complete selection seal precedes new test collection. Frozen, legacy,
selected, and fixed-old-setting controls remain available in the compact archive.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_budget smoke
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_budget train-validate
.\.venv\Scripts\python.exe scripts/analyze_reacher_budget.py validation
# Publish the complete validation archive and selection seal before fresh test collection.
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_budget test
.\.venv\Scripts\python.exe scripts/analyze_reacher_budget.py test
```

Full reproduction uses a separate checkout at the recorded revision and the
retained historical data/checkpoints. Existing directories and stream seeds are
protected. Compact evidence and figures are versioned; raw arrays, every
50-update snapshot, and full optimizer state remain local. The present result
supports a training-budget limitation and a conditional K=100 out-of-range mean
advantage. No state-structure experiment has been run.

## English course report draft

**Title:** Few-Shot Dynamics Adaptation for State-Based World Models with MAML

The [manuscript](paper/main.tex), [PDF](paper/report_draft.pdf), and
[draft status and evidence map](paper/README.md) connect the sine positive
control, Cartpole exposure control, and paired Reacher budget experiment. The
[literature matrix](docs/literature_matrix.md) now covers ten primary works.

The world-model framing is explicit: we adapt an action-conditioned model of
observed state transitions and evaluate its recursive predictions under changed
physics. Perception, reward/termination modeling, planning, and learned control
are outside the implementation. The framing update adds no experiment or claim
of downstream control improvement.

The final Cartpole comparison now includes pooled-164, matching MAML's 984,000
full-budget source draws while retaining the old 576,000-draw pooled-96 arm.
The report distinguishes full budgets from selected checkpoint iterations and
discloses the inherited H10 checkpoint rule. Sine and Reacher also match source
draw budgets. The nine-page draft retains both positive results and failure
boundaries; see the [completed control](docs/cartpole_fairness_results.md) for
full tables, costs, audits, and reproduction instructions.

```powershell
.\.venv\Scripts\python.exe scripts/build_course_report_assets.py
# Compile paper/main.tex with a LaTeX engine and BibTeX, or Tectonic.
# Source data/checkpoints are required only to regenerate the manuscript assets.
```

The draft is not a course submission. Team review, a final disclosure check,
presentation preparation, and submission remain.
