# Results

The study asks when MAML improves few-shot adaptation of state-based world-model
dynamics relative to pooled pretraining followed by fine-tuning. A sine-regression
positive control establishes useful adaptation in a known task family; Cartpole
and Reacher test its effectiveness for recursive physical prediction.

All studies use training seeds 0, 1, and 2. Final dynamics tests cross these seeds
with three independently collected support/query batches. Each reported dynamics
mean first averages collections within a trained seed, then averages the three
seed values. The [report](../paper/report_draft.pdf) includes seed standard
deviations, protocols, and interpretation.

## Sine regression: a few-shot positive control

After five validation-tuned updates, MAML improves test mean squared error at
every support size in every training seed. Both methods receive the same full
source-label budget.

| Support points | MAML MSE | Fine-tuning MSE | Reduction |
| ---: | ---: | ---: | ---: |
| 5 | 0.5443 | 2.1631 | 74.8% |
| 10 | 0.2300 | 1.7413 | 86.8% |
| 20 | 0.0910 | 1.3135 | 93.1% |

The unadapted errors are similar, so the advantage emerges through adaptation.
The fixed paper learning rate also favors MAML after one update; repeated
updates with that same rate can diverge. Validation-selected settings retain
the gains at the reported endpoint.

[Summary data](../results/sinusoid_reproduction_v1/summary.csv) ·
[Detailed record](archive/sinusoid_reproduction_results.md)

## Cartpole: matching source exposure

The final control gives pooled pretraining 984,000 source draws per seed,
matching MAML's full budget. Data, model, loss, and 1,500 available updates stay
fixed. The original pooled model with 576,000 draws is retained as a control.

At K=100, MAML has lower combination-task mean and p95 error than matched
fine-tuning. At K=20, matched fine-tuning has lower mean and p95 in all groups.

| Support transitions | Test group | MAML H100 mean | Matched FT H100 mean | MAML p95 | Matched FT p95 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 20 | Single-factor | 0.482061 | 0.323116 | 2.480926 | 1.345506 |
| 20 | Combination | 0.517277 | 0.438390 | 2.290030 | 1.619779 |
| 20 | Out of range | 1.475009 | 1.075564 | 7.216921 | 3.059306 |
| 100 | Single-factor | 0.413351 | 0.309619 | 1.813791 | 1.283525 |
| 100 | Combination | 0.313473 | 0.417107 | 1.348521 | 1.478443 |
| 100 | Out of range | 0.997520 | 1.063539 | 4.805189 | 3.147794 |

The K=100 combination improvement is 24.85% in mean and 8.79% in p95, with all
three seed averages agreeing. Agreement across trajectory collections is mixed,
and the mean cell maximum is 34.85% higher. Out-of-range mean improves by 6.21%,
with weaker agreement, while p95 increases by 52.65%.

Matching the pooled source-draw budget changes its out-of-range K=20 mean by
-0.79% and p95 by +2.98% relative to the old pooled arm. Thus the extra exposure
does not explain away the observed support-size and tail-error patterns.

[Summary data](../results/cartpole_fairness_v1/test/summary.csv) ·
[Paired comparisons](../results/cartpole_fairness_v1/test_analysis/paired_comparisons.csv) ·
[Detailed record](archive/cartpole_fairness_results.md)

## Reacher: source training changes the comparison

Extending both methods from 300 to 1,500 available updates preserves source
data, architecture, loss, and the original checkpoint rule. MAML's H100 mean
improves by 47.41-66.20% across groups and support budgets relative to its shorter
budget. Mean, p95, and mean cell maximum improve in every seed/collection cell.

For the extended-budget models, the out-of-range comparison is:

| Support transitions | MAML H100 mean | FT H100 mean | MAML p95 | FT p95 |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 0.474718 | 0.317743 | 1.295645 | 0.946061 |
| 100 | 0.268683 | 0.300818 | 0.810891 | 0.831640 |

At K=100, MAML's mean is 10.68% lower, with all three seed averages, all three
collection averages, and eight of nine paired cells agreeing. Its p95 advantage
is 2.49% and less consistent; its globally worst episode remains larger.
Fine-tuning has lower H100 means at K=20 and in both in-range groups at either K.

MAML has lower one-step errors across the evaluated groups. The change in
ranking over 100 recursive steps shows why local accuracy and rollout quality
need separate evaluation.

[Summary data](../results/reacher_budget_v1/test/summary.csv) ·
[Paired comparisons](../results/reacher_budget_v1/analysis/paired_comparisons.csv) ·
[Detailed record](archive/reacher_budget_results.md)

## Reacher: geometry-preserving adaptation

The later structure experiment uses a separate fresh test: 24 new physical
configurations, three independent trajectory collections, and the same three
training seeds. Both learners retain 1,500 updates and matched source sampling
streams. All original models are re-evaluated on these new tasks; the absolute
scores below must not be compared directly with the earlier budget-test scores.

The angular-increment model predicts joint rotations and velocity increments,
keeping its angle representations on the unit circle during training, adaptation,
and rollout. The comparison retains residual prediction, output-only projection,
recursive projection, and frozen controls for both MAML and ordinary fine-tuning.

| K | Learner | Residual mean / p95 | Recursive projection mean / p95 | Angular increments mean / p95 |
| ---: | --- | ---: | ---: | ---: |
| 20 | MAML | 0.59112 / 1.48839 | 0.48198 / 1.31101 | 0.42394 / 1.20186 |
| 20 | Fine-tuning | 0.36002 / 0.89529 | 0.34575 / 0.91726 | 0.33006 / 0.91286 |
| 100 | MAML | 0.33037 / 1.07459 | 0.28115 / 0.97087 | 0.23471 / 0.94598 |
| 100 | Fine-tuning | 0.35431 / 0.92625 | 0.33635 / 0.88875 | 0.25379 / 1.03493 |

On out-of-range tasks, angular MAML improves mean/p95 relative to residual MAML
by 28.28%/19.25% at K=20 and 28.96%/11.97% at K=100. It improves these metrics
over recursively projected MAML as well, with the same direction in all three
seed averages. The K=100 comparison holds target adaptation settings unchanged.
At K=20, a fixed-setting diagnostic still improves on residual MAML, while the
larger selected-setting improvement also includes validation re-selection.

With the same angular architecture at K=100 out of range, MAML has 7.52% lower
mean and 8.60% lower p95 than fine-tuning. Fine-tuning remains stronger at K=20.
The full group results retain important distinctions: recursive projection has
lower K=20 compositional errors than angular MAML, and projected fine-tuning has
lower out-of-range K=100 p95 despite a higher mean. Geometry and meta-learning
therefore provide separate, conditional benefits.

[Fresh-test summary](../results/reacher_structured_v1/test_diagnostics/summary.csv) ·
[Paired contrasts](../results/reacher_structured_v1/test_diagnostics/paired_contrasts.csv) ·
[Detailed record](reacher_structured_results.md)

## Reading the comparisons

- **H100** is state-normalized squared error at step 100, averaged over state
  dimensions; it is an endpoint error rather than an area under the error curve.
- **K** counts transition labels used for adaptation. Dynamics supports are
  sampled from a 400-transition pool; that collection cost is separate from K.
- **p95** and cell maxima are calculated within each group/seed/collection before
  aggregation. The global worst episode is a different statistic.
- Full source draws match in the final comparisons. Selected checkpoint
  iterations and compute costs can differ. Cartpole retains its H10 checkpoint
  rule, and Reacher uses the best validation checkpoint within each budget.
- The three trained seeds and repeated collections support descriptive
  comparisons on the specified task families. Absolute scores across the two
  domains use different normalizations.

The experiments evaluate action-conditioned state prediction. The report's
Discussion connects these results to world-model use and collects the remaining
scope limitations. Earlier diagnostics are indexed in the [research archive](archive/README.md).
