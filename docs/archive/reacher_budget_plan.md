# Reacher Training Budget: 300 Versus 1,500 Updates

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded training and validation/test experiment
- Date: 2026-10-24
- Status: fixed before full execution
- Version: reacher_budget_v1
- User authorization: extend both methods to 1,500 updates, retain the 300-update
  baseline, preserve data/model/loss, use validation only, then collect fresh test tasks.

## Question and experimental boundary

Does increasing the source optimization budget improve Reacher adaptation and
change the comparison between MAML and ordinary pretraining? This addresses an
unresolved limitation of the earlier 300-update pilot. It does not assume that
more training will help, prove convergence, or authorize state-geometry changes.
The course mainline remains few-shot dynamics adaptation and its limitations.

Keep all original source arrays, their ordering and support/query partition,
source-only normalization, hidden physical gains, width-64 residual architecture,
exact second-order MAML, one-step loss, inner rate=.1/20 steps, optimizer, gradient
clipping, task batch size, and per-update data budgets unchanged. Seeds remain
0/1/2. No source or validation data are newly collected.

## Exact paired training trajectory

Original checkpoints do not include optimizer state. Replay each method from the
same seeded initialization and sample stream, then continue the uninterrupted
Adam trajectory to 1,500 updates. At update 300, require exact equality with the
old final-state hash, validation-selected state hash, selected iteration/score,
sample-stream digest, target count, and all six logged losses/validation scores.
Reject a mismatched prefix before interpreting the longer run. Never resume Adam
from a selected weight checkpoint with reset optimizer moments and call it an
equivalent continuation. Preserve all old files and save new optimizer snapshots.

Source data remain 10,800 unique transitions. Each method draws 196,800 source
transitions by update 300 and 984,000 by update 1,500 per seed. Source draws are
matched between methods within each arm; computation is not equal because exact
MAML differentiates through inner updates. Report wall time separately.

Save snapshots and validation scores every 50 updates. The main arms are the
best checkpoint within each budget using the unchanged original selection rule:
pilot validation collection 0, K=20, H100, fixed .1/20 adaptation. The 300-budget
checkpoint can be at iteration 250 or 300; the 1,500-budget checkpoint need not
be the terminal model. Train all runs through 1,500 regardless. This tests the
larger budget under the same selection procedure, not fixed-terminal checkpoints
or joint re-optimization of checkpoint and adaptation settings.

## Adaptation selection

Reuse the 12 independent validation task pairs and three support/query collections
from `reacher_revalidation_v1`. These were never source-training tasks or final
test data. Use the identical 17-candidate grid and mean/p95 selection objective
with its 1.10 group guard. Choose one setting per method/K/budget arm, shared
across trained seeds. K=20 is primary and K=100 secondary.

The old 300-arm validation records and choices can be reused only after checking
their committed archive hashes, every source checkpoint/data hash, and unchanged
evaluation code. Recompute their choices from all 7,344 archived records. Evaluate
the new 1,500 arm on the exact same validation data. Preserve both arms in a new
14,688-record selection archive. Commit it before collecting final test data.

## Independent final test and contrasts

Predeclare 24 new physical pairs in the same three regimes: eight single-factor,
eight in-range combinations, eight out-of-range. Audit against every historical
Reacher manifest. Collect three independent support/query batches using disjoint
episode streams; each task has four support-pool and eight query episodes of 100
steps. Total new test collection is 86,400 transitions. K denotes labels consumed
by adaptation, not the cost of the 400-transition candidate support pool.

Both training-budget arms use identical supports and queries, with nested
K=20/100 subsets. Report four controls per method/arm: frozen; legacy .1/20;
arm-specific validation-selected adaptation; and the 300-arm selected setting
held fixed. The last control separates weight/checkpoint improvements from
retuning effects. It equals selected adaptation exactly in the 300 arm; duplicate
settings are verified and do not count as independent evidence.

Compute H100 mean, episode p95, and maximum, alongside true-state one-step error,
H1/H10/H50 and mean error over the 100 rollout steps. Evaluate genuine open-loop
rollouts from shared query starts. Pool 64 query endpoints per group/seed/batch
for tails, average batches within seeds, then report three-seed mean and sample
SD. Show all seed and batch reversals. The mean maximum is not the global worst
episode, which is separately retained. Do not pool absolute scores with Cartpole.

## Interpretation and stopping rule

The primary contrast is 1,500 versus 300 within each method at K=20, reporting
all groups and both mean and tails. The paired MAML-versus-fine-tuning comparison
answers whether longer training closes the competitive gap. The fixed300 control
checks whether a gain depends on retuning. K=100 and learning curves are secondary.

If both methods improve while MAML still loses, insufficient training contributed
to absolute error but does not explain away the competitive gap. If selected
checkpoints stay early or improvements reverse by seed/group, report that mixed
evidence. A budget boundary does not prove nonconvergence or guarantee benefits
from another extension. Complete this single contrast without automatically
expanding budgets or starting state-structure experiments. Decide any next step
from the result and the course-report need.

## Integrity and interpretation audit

Run bounded smoke and meaningful tests for optimizer/numeric equivalence, exact
prefix checks, unchanged source configuration, split separation, and per-arm
selection. Preserve failures rather than omitting candidates or unfavorable
seeds. Record code/Git/dependency/data/checkpoint hashes and timed stage status.
Use the existing numerical audit conventions; raw arrays and weights stay local.

Address Simpson/ecological effects by group and episode summaries; selection
and Berkson bias with a fixed protocol and all results; collider/survivorship
bias by preserving failures; base-rate differences with explicit groups;
regression to the mean with fresh tasks/collections; look-elsewhere and forking
paths with fixed budgets and a committed selection; correlation/causation and
reverse causality with bounded claims about the training intervention. Three
trained seeds support descriptive evidence, not significance or population claims.

Preflight: 91 tests passed; Ruff clean. A two-update smoke completed in
4.453 seconds with finite candidate results. Its settings and outcomes do not
change the full-run protocol.
