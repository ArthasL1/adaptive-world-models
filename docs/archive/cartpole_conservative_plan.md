# Conservative Adaptation: Last Bounded Cartpole Method Control

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded experiment with descriptive validation
- Date: 2026-10-24
- Status: fixed before full validation collection
- Evidence goal: independent validation selection followed by fresh physical tasks

## Intervention and frozen inputs

Retain the nine-task MAML and pooled checkpoints for seeds 0/1/2, with their
source normalization, architecture, loss, and selected training iterations.
Compute the existing full adaptation with learning rate 0.1 and 20 updates.
For each parameter tensor, deploy:

```
theta(lambda) = theta_initial + lambda * (theta_full - theta_initial)
lambda in {0, 0.1, 0.25, 0.5, 0.75, 1}
```

This restricts the endpoint displacement relative to each model's own full update.
It is not gradient clipping, a change to the inner learning rate, a shared absolute
norm radius, or a new training objective. Preserve exact bitwise endpoints at
lambda=0 and lambda=1. Do not alter normalization buffers. Both methods use the
same candidate fractions and selection rule. Record actual displacement norms.
No task parameters are learner inputs. No new source model is trained.

## Independent data and budgets

Use 18 new validation configurations (six each: single-factor, combination,
out-of-range) and 28 new test configurations (8/12/8). The exact grid and disjoint
seeds are fixed in `configs/cartpole_conservative.json`; audit against every
historical manifest. These are new parameter pairs in the existing task family,
not a new robot or a qualitatively new shift distribution. Validation explicitly
includes extrapolation examples, so this is not extrapolation-blind selection.

Collect three independent batches in each split. Every task/batch has four support
episodes and eight independent query episodes, each 100 steps, with the retained
reset/action policy. Pair support and query within a batch. K=20 is primary;
K=100 is a nested secondary budget. Supports and queries are identical across
methods and model seeds. Total collection is 165,600 transitions: 64,800 validation
and 100,800 test, with one third in candidate support pools. K is the number of
adaptation labels consumed, not the total collection cost. Smoke uses historical
physical configurations and disjoint streams, never the new validation/test grid.

## Validation-only selection

Choose one lambda per method and K, shared across all three trained seeds and all
test tasks. Do not select per model seed, test group, task, or collection. For each
validation group and lambda, compute H100 mean, episode p95, and maximum within
each seed/collection; average those nine cells. Divide its mean and p95 by the
corresponding full-update values. The score is the equal-group average of
`0.5 * mean_ratio + 0.5 * p95_ratio`. A candidate is eligible only if its mean
cell maximum is no higher than full adaptation in every validation group.
Ties favor smaller lambda. Full update is always an eligible finite comparator.
Zero update is eligible; selecting it means adaptation was not retained.

Commit the complete validation results, selected strengths, code hashes, source
checkpoint hashes, protocol hash, and data hashes before collecting any test
trajectories. Recompute choices from validation records when verifying the seal.
Tests evaluate only frozen, full, and selected strengths; there is no test sweep.

## Evaluation and stopping decision

Use the retained common-start 100-step recursive evaluator and independent
teacher-forced one-step diagnostic. Report H100 mean, p95, maximum, error curves,
and AUC/100, with the existing signed local/propagated-input decomposition.
Compute tails within a seed/collection/group (64 out-of-range episodes), average
collections within a seed, then report mean and sample SD across three seeds.
Report collection averages separately. Shared data do not create nine independent
trained models. No significance or population tail-probability claim is planned.

The primary decision concerns **MAML, out-of-range, K=20**, relative to its full
update. Count a consistent useful improvement only if all conditions hold:

1. The selected lambda is strictly between zero and one.
2. Mean and p95 both decrease in every trained-seed average and every collection
   average; no single favorable mean can replace these checks.
3. The aggregate mean cell maximum does not increase.
4. Aggregate mean and p95 are no worse than frozen MAML, so merely moving toward
   a better zero-update control is not enough if it still loses to that control.
5. K=100 out-of-range and both in-range groups at both budgets have no more than
   5% aggregate mean/p95 deterioration relative to their corresponding full update.

Apply the same checks descriptively to fine-tuning. A generic benefit must not be
presented as a MAML-specific contribution. These are practical decision rules,
not statistical significance thresholds. Preserve every endpoint and unfavorable
result. Do not expand the fraction grid or revise the rule after seeing outcomes.

If the MAML gate fails, close Cartpole method iteration, summarize its conditional
few-shot evidence, and begin a bounded Reacher transfer pilot with a separately
specified dynamics protocol. Do not keep tuning Cartpole to obtain a win. If the
gate passes, report the benefit and limitations before any further intervention.

## Integrity and execution

Tests cover endpoint identity, norm scaling, unchanged source parameters/buffers,
validation-only selection, maximum guard, missing cells, seed sharing, and stream
separation. Run a small validation-only smoke, then commit source before the full
validation stage. Each stage has a 2,400-second deadline; CPU execution uses one
PyTorch thread and deterministic algorithms. Verify unchanged weights/code/data
before and after each stage. Retain local raw traces and version compact case,
episode, curve, selection, cost, and provenance artifacts. Report any failed smoke
or repair; never silently discard a scientific outcome.
