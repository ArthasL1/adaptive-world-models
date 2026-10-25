# Coverage and Adaptation Diagnostic Plan

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded experiment execution and descriptive analysis
- Origin Date: 2026-10-18
- Verification Status: protocol specified before running the diagnostic matrix
- Version Label: coverage_diagnostic_v2

## Questions and fixed comparisons

The first pilot favored pooled pretraining plus fine-tuning. This diagnostic asks whether MAML starts with a weaker predictor, whether target updates help that predictor, and whether source training length or a narrow validation search contributes to the gap. It does not search test performance for a winning setting.

Run three independent model/minibatch seeds, 0, 1, and 2, in each trained condition. Fix target support sampling to seed 0 across these runs. Report environment means within each seed, then the mean and sample standard deviation across three seeds; trajectory windows are not independent replicates. All conditions retain the original nine source, two validation, and eight held-out physical configurations.

| Condition | Collection | Source iterations | Adaptation selection |
| --- | --- | ---: | --- |
| official_3seeds | Original official swing-up resets | 300 | Original validation grid |
| coverage_300 | Stratified initial states | 300 | Original validation grid |
| coverage_1500 | Same stratified dataset | 1500 | Original validation grid |
| coverage_1500_retuned | Same dataset and 1500-iteration checkpoints | No retraining | Expanded validation grid |

The original grid is learning rates {0.001, 0.01, 0.05} and steps {1, 3, 5}. The expanded grid is {0.001, 0.01, 0.05, 0.1, 0.2} and {1, 3, 5, 10, 20}. Each adapted method selects its own pair using only two validation environments, 100 support transitions, and horizon-10 open-loop error. The selection transfers unchanged to all test environments and budgets. Source checkpoints still use the original one-step validation criterion to preserve the training-length comparison. This criterion is potentially misaligned with the reported multi-step objective; this run does not resolve that issue.

## Coverage intervention

Use the official dm_control cartpole/swingup dynamics with the existing actuator/damping interventions. Change the initial-state distribution explicitly: each support/query partition contains complete cycles through angle centers 0, pi/2, pi, and -pi/2, with independent uniform jitter of +/- pi/12. Cart position is uniform in [-0.5, 0.5], cart velocity in [-0.5, 0.5], and pole angular velocity in [-1, 1]. Use the same bounded uniform actions held for five steps. No physics parameters are inputs to the collection policy or learned model.

The original protocol uses six episodes of 200 transitions (two support, four query). The new protocol uses twelve episodes of 100 transitions (four support, eight query). Both contain 1,200 transitions per configuration: 400 in the support pool and 800 in the query pool. Both evaluate 40 open-loop query windows per configuration at the configured stride. The support budgets remain 20, 100, and 200.

This is a custom system-identification protocol on a recognized simulator, not the standard swing-up benchmark reset distribution or a benchmark return result. Simulator reset access is assumed; no claim is made that a physical robot can obtain these states for free. The broad dataset changes both initial states and episode length/reset frequency. Its queries and train-derived normalization also differ from the original dataset. Consequently, absolute NMSE changes across these two datasets do not isolate a causal effect of training coverage. Training-length and validation-retuning comparisons do use identical data and normalization.

Measure coverage separately for support and query inputs: 12 angle-bin counts, fraction with cos(theta) > 0.8, upper-half occupancy, cart-boundary occupancy, and state ranges. Choose the reset protocol based on source-environment coverage, not held-out predictive rankings.

## Baselines and interpretation

Evaluate persistence, frozen pooled initialization, pooled initialization plus fine-tuning, frozen MAML initialization, MAML plus adaptation, and random initialization plus adaptation. Frozen MAML uses precisely the selected MAML checkpoint with zero parameter updates. Every method receives identical support and query data. The random-initialization baseline uses shared source normalization and therefore is not a strict target-only learner.

Decompose the adaptation comparison on the same query data: final gap equals initialization gap plus the difference between the two adaptation effects. Positive error reduction after updates indicates useful adaptation even if the final predictor remains worse. Preserve per-seed outcomes, unfavorable results, all validation candidates, source costs, hashes, and source revision. Three seeds on a single collected dataset describe optimization variability; they do not establish significance, environment-population uncertainty, or general superiority.

Do not use these inspected configurations as an untouched final test in a future main study. Freeze new final environments before further method development.
