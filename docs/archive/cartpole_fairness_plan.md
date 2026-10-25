# Cartpole Source-Exposure Fairness Control

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: authorized bounded code experiment and descriptive evidence handoff
- Date: 2026-10-25
- Status: protocol fixed before training and fresh test collection
- Requested stopping point: complete this control, update the English course report, and add no new method

## Intervention and preserved controls

Keep the nine-task source arrays (10,800 unique transitions), source-only
normalization, width-64 residual model, one-step loss, Adam learning rate 0.001,
four source tasks per update, clipping threshold 5, and 1,500 updates unchanged.
Reuse training seeds 0/1/2 and the exact paired task schedules/initializations.
Only ordinary pretraining's per-task batch size changes from 96 to 164.
Its source draws increase from 576,000 to 984,000, matching MAML's 100 support
plus 64 query draws per task. Repeated inner reuse is not counted as new draws;
compute and the roles/counts of outer targets remain unequal.

MAML's three selected nine-task checkpoints are fixed. Retain the original
pooled-96 checkpoints. Replay pooled-96 training and require exact initialization,
selected/final weight hashes, sample/task streams, all 30 recorded losses and
validation scores, and selected iterations before accepting the new arm.

Preserve the historical checkpoint rule for both pooled arms: validation H10,
K=100, rate 0.1 and 20 updates, every 50 source updates, the same 14 independent
validation configurations and three support pools. This isolates source exposure
under that rule; it does not claim checkpoint selection is optimal for H100.
All runs continue to 1,500 and retain terminal weights and Adam state.

## Adaptation validation

Reuse the independent conservative study's 18 validation configurations and
three support/query collections, with exactly the same support sampling seeds.
These examples contain single-factor, combination, and out-of-range changes;
the later test is not blind to the type of shift. No old test data select settings.

For each of MAML, pooled-96, and pooled-164, compare zero updates and the existing
grid of rates {0.001, 0.01, 0.05, 0.1} crossed with steps {1, 5, 10, 20}.
Select one setting per method/K, shared across seeds. Equal-weight the paired
H100 mean and p95 ratios to that model's own frozen control across groups,
seeds, and collections. Reject a candidate if either metric's average ratio
within any group exceeds 1.10. Ties favor fewer steps and then a lower rate.
This reuses the established Reacher validation policy, not a new method.

Commit the protocol/runner before full execution and the complete validation
archive, choices, source/checkpoint/data/code hashes before collecting test data.
The test runner checks the committed seal and recomputes validation choices.

## Fresh paired test and interpretation

Use the 28 new physical pairs fixed in `configs/cartpole_fairness.json` (8 single,
12 combination, 8 out-of-range) and three fresh collection seeds. Audit all pairs
and streams against historical manifests before any collection. Each task/batch
has four support-pool and eight query episodes, each 100 steps; total fresh
collection cost is 100,800 transitions. K=20 is primary and K=100 secondary.
Nested support sets and queries are shared across methods and trained seeds.

Evaluate frozen, legacy rate-0.1/20, validation-selected, and fixed-old-choice
controls. For the last control, both pooled arms use pooled-96's selected setting;
MAML repeats its own selected setting as an identity check. This separates
exposure effects under a common setting from subsequent adaptation retuning.

Report H100 mean, within-cell episode p95, mean cell maximum, global worst
episode, seed SDs, and paired seed/collection agreement. Also retain true-state
one-step errors and all recursive curves. Pool tails only within a group/seed/
collection, then average collections within a seed; nine cells do not represent
nine independently trained models. No significance or universal robustness claim.

## Execution integrity

Use the project environment, deterministic CPU execution and one PyTorch thread.
Run correctness tests and a two-update smoke on existing validation data first.
Each full stage has a 2,400-second deadline, flushed progress, and protected output
directories. Keep all raw arrays/checkpoints local; version compact summaries and
provenance in the user's repository. Preserve and report failures. Historical
experiment modules and archives remain unchanged. Stop after analysis and the
course report update, irrespective of which method wins.
