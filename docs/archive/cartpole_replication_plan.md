# Frozen-Model Collection Replication and Error Decomposition

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded experiment with descriptive validation
- Date: 2026-10-24
- Status: protocol fixed before new full collection
- Evidence class: fresh trajectories on previously inspected physical tasks

## Question and frozen inputs

Do the 9/17/25-task results survive independent support and query collection,
and does adaptation change true-state one-step accuracy or recursive error
accumulation? Reuse every selected MAML and pooled checkpoint for seeds 0/1/2.
Do not retrain, reselect checkpoints, refit normalization, change losses, or tune
adaptation. Both methods retain learning rate .1 and 20 updates. K=20 is primary;
K=100 is a fixed secondary comparison. Frozen MAML and frozen pooled controls
receive no updates. Verify all model/data/code seals against the published source
and selection archives without changing historical contracts.

## New collections and pairings

Keep the previous 28 test parameter pairs: eight single-factor, twelve combination,
and eight out-of-range tasks. Collect three independent batches. Each batch/task
has four support and eight query episodes, each 100 steps, using the same uniform
held-action policy and four reset strata. Total collection is 100,800 transitions:
33,600 available support and 67,200 query transitions. Each adapted model receives
only K selected support transitions. Simulator reset access and candidate support
collection costs must not be confused with the K-shot adaptation label budget.

Audit new episode seeds against all historical manifests, including explicit source
seed lists and the smoke batch. Support and query episodes and all three collection
streams are disjoint. K=20 is nested in K=100. Identical support indices and query
trajectories are used across allocations, methods, and trained seeds.

Primary results pair support batch b with query batch b. Also evaluate all nine
support/query batch crossings without collecting extra data. This permits a fixed
query comparison across support batches and a fixed adapted model comparison across
query batches. The nine crossings are not nine independent collections. Keep model
seed and collection index separate; three collections do not create nine independently
trained models. No new validation or test-driven selection occurs.

## Error decomposition

Start every recursive rollout at the true query initial state and supply its recorded
future actions. Never insert intermediate true states. At the same time indices,
evaluate a separate teacher-forced branch using the actual preceding state.
For model f, predicted state xhat, actual state x, and source state scale s:

```
local_t      = (f(x[t-1], a[t-1]) - x[t]) / s
propagated_t = (f(xhat[t-1], a[t-1]) - f(x[t-1], a[t-1])) / s
total_t      = local_t + propagated_t
MSE(total)   = MSE(local) + MSE(propagated) + 2 * mean(local * propagated)
```

Preserve the signed interaction term. The propagated-input term measures the model's
response to its own state deviation; it is not an independently identified causal
mechanism or an additive nonnegative share of total error. Error cancellation is possible.
Teacher forcing is evaluation-only and never supplies labels to adaptation.

Record all 100 steps, with one common query-start cohort for every horizon:

- H1/H5/H10/H20/H50/H100 endpoint means; episode H100 p95/max and exceedance above one.
- Mean teacher-forced state NMSE and delta-normalized loss over query transitions.
- Average recursive NMSE across all 100 steps (AUC/100), separately from H100.
- Local, propagated-input, and signed interaction curves; per-state-component errors.
- Predicted cosine/sine unit-circle defect as an observation, with no projection.
- Per-query-episode H100, teacher-forced mean, and trajectory-average errors.

Primary comparisons: adapted MAML versus fine-tuning; each method versus its frozen
initialization; 17/25 versus nine source tasks. Report three-seed means/sample SD after
averaging collections, plus separate collection results and all nine seed/collection
cells. Compute p95/max within each seed and collection, then average collections,
so adding batches does not silently change the size of the tail population.

For crossed batches, decompose the finite 3x3 matrix of task-averaged errors into
support, query, and interaction mean-square terms. These are descriptive sensitivity
components for three observed batches, not population variance estimates.

## Integrity, bounded execution, and decision gate

Analytical tests must verify exact decomposition, signed interactions, common-start
metrics, no intermediate-state leakage, and independent collection streams. Run a
small smoke before full execution. Commit source/configuration before new full data
collection. Use CPU with one PyTorch thread and deterministic algorithms; stop only
on a documented error or the 2,400-second stage deadline. Preserve adverse outcomes.
Verify source checkpoints, buffers, original execution modules, and new data before
and after evaluation. Raw per-episode full traces remain local; archive their hashes,
all case-level summaries, and full aggregate time curves in compact files.

Complete this replication and decomposition before any method change or Reacher run.
Stable single-step deterioration would motivate a targeted support/update diagnostic;
improved one-step accuracy with worse recursion would motivate a propagation/representation
diagnostic. Collection-dependent reversals would limit the current ranking claim.
These patterns narrow hypotheses but do not establish causal explanations. No novelty,
statistical significance, or unseen-task final-test claim is planned for this round.

## Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m adaptive_world_models.replication --smoke --data data/cartpole_replication_smoke_v2 --output outputs/cartpole_replication_smoke_v2
# Commit source and configuration before the full run.
.\.venv\Scripts\python.exe -m adaptive_world_models.replication --data data/cartpole_replication_v1 --output outputs/cartpole_replication_v1
.\.venv\Scripts\python.exe scripts/analyze_replication.py --output results/cartpole_replication_v1
```
