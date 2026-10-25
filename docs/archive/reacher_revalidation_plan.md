# Reacher Frozen-Model Validation and Independent Test

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan and code run
- Date: 2026-10-24
- Status: protocol fixed before new validation collection
- Version: reacher_revalidation_v1
- Boundary: finish the second-domain evidence for the CSCI5150 application project;
  no retraining, architecture changes, new methods, or additional environments.

## Question and frozen material

Can validation-selected learning rates and update counts make few-shot Reacher
dynamics adaptation useful relative to its own frozen initialization and to
ordinary pretraining and fine-tuning? K=20 is primary; K=100 is secondary.

Use the exact second-order MAML and pooled-pretraining checkpoints from the
three-seed Reacher pilot at Git commit 6a2a2cf. Freeze weights, selected training
iterations, source-only normalization, hidden-width-64 residual architecture,
one-step adaptation loss, and collection policy. The original training budget
was 300 updates per seed, with equal source transition draws for both methods.
This is an independent test of those fixed pilot-trained models, not a claim
that either training procedure has converged or exhausted its potential.

## Task and data separation

The configuration enumerates 12 validation and 24 test physical parameter pairs:
4/8 each for single-factor interpolation, in-range combinations, and out-of-range
gains. All are distinct from source, pilot validation, and each other. Both
actuator gains are hidden from learners. The deterministic grid is fixed before
collecting outcomes; it is not a random sample of all possible robot changes.

Each stage collects three independent batches of 12 episodes per task, each 100
steps long. Four episodes form the support pool; eight disjoint episodes form
query data. Official resets and uniform actions held for five steps are retained.
Each method and trained seed receives the identical support samples and queries.
The K=20 samples are nested within K=100. New episode streams are checked against
all historical manifests. Test collection is blocked until validation choices,
code hashes, model hashes, and results have been committed to Git.

Total new formal data: 43,200 validation plus 86,400 test transitions. No new
training data or model fitting is performed outside target adaptation.

## Matched selection rule

Both methods receive the identical 17 candidates: zero updates, or learning
rates {0.001, 0.01, 0.05, 0.1} crossed with {1, 5, 10, 20} updates. Select one
setting per method and support budget, shared across all seeds and task groups.
Incremental SGD prefixes exactly reproduce separately restarted candidates.

For each seed, collection, and group, divide H100 mean and episode p95 by the
corresponding method's zero-update values. Minimize the equal-weight average of
these two ratios across the 27 cells. A candidate is eligible only if each group's
average mean ratio and p95 ratio is at most 1.10. This guard is an aggregate
validation constraint, not a test guarantee. Break ties by fewer updates, then
smaller rate. Zero updates remain eligible and can win. The maximum error is
reported as a secondary diagnostic, not tuned. No test-based reselection.

## Test contrasts and interpretation

Report frozen, validation-selected, and legacy rate=.1/20-update variants for
both initializations. Legacy controls measure the effect of selection; they do
not get another search. If selected and another variant coincide, retain both
labels and verify exact equality. Use shared query starts and actions for genuine
100-step open-loop predictions; never feed intermediate states into a rollout.

Record true-state one-step NMSE, H1/H10/H50/H100 state NMSE, mean error over the
100 steps, and full error curves. Compute p95 and maximum across 64 query
episodes per group/seed/collection on test (32 on validation). Average collections
within each trained seed, then report the mean and sample SD over three seeds.
The reported maximum is the mean of cell maxima, not a global maximum; additionally
report the largest individual episode error. Collections and tasks are not extra
trained seeds. No significance tests or universal superiority claims.

Judge adaptation relative to its own frozen model and compare both selected
methods with the strong frozen pooled baseline. Report all groups and both K,
including reversals across seeds/collections. Do not hide negative findings behind
a favorable aggregate or infer control/reward performance from prediction error.
Absolute NMSE is not comparable across Cartpole and Reacher normalizations.

## Verification and completion

Test exact SGD-prefix equivalence, frozen-source preservation, zero selection,
group-harm rejection, task separation, and hierarchical tail aggregation. Retain
existing meta-gradient, normalization, simulator, and open-loop tests. Run a
bounded smoke on old pilot physical tasks with new streams; it cannot inform
candidate or new-task selection. Nonfinite outputs stop and preserve the run;
do not omit individual failed candidates or rerun only unfavorable seeds.

Archive compact metrics, support identities, curves, selection scores, manifests,
hashes, dependency versions, and Git revisions. Keep checkpoints and raw arrays
local. Complete the independent test even if validation chooses zero updates.
Then close this experimental stage and build the course evidence map and report
outline. New research sweeps are outside this protocol.

## Interpretation audit

Address Simpson effects with group breakdowns; ecological inference with episode
tails; selection/Berkson bias with fixed grids and all outcomes; collider bias by
avoiding failure-conditioned filtering; base rates with equal explicit groups;
regression to the mean with independent tasks and collections; survivorship with
preserved failures; look-elsewhere effects with one bounded validation grid;
forking paths with committed selection; correlation versus causation by limiting
claims to the controlled setting contrast; and reverse causality by not treating
observed error patterns as identified mechanisms. Three trained seeds support
descriptive evidence, not broad population inference.

Preflight completed: 86 tests passed; Ruff clean; bounded smoke completed with
204 finite candidate records in 7.125 seconds. Smoke outcomes do not change the
predeclared grid, objective, or new physical tasks.
