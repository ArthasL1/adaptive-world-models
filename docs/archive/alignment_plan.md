# Checkpoint and Adaptation Alignment Plan

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: controlled code experiments and descriptive validation
- Origin Date: 2026-10-18
- Verification Status: specified before executing the four-condition matrix
- Version Label: alignment_v3

## Fixed experimental ladder

Use the existing broad-coverage dataset and physical environment splits without recollection. Run independent training seeds 0, 1, and 2, with identical target support samples (sampling seed 0), train-only normalization, architecture, outer optimizer, and 1500 outer iterations in each condition. Every learned evaluation uses the same support/query episodes. Preserve exact second-order differentiation.

| Condition | Checkpoint horizon | MAML source support | Inner learning rate | Inner steps |
| --- | ---: | ---: | ---: | ---: |
| alignment_h1 | 1 | 32 | 0.01 | 3 |
| alignment_h10 | 10 | 32 | 0.01 | 3 |
| alignment_support | 10 | 100 | 0.01 | 3 |
| alignment_full | 10 | 100 | 0.1 | 20 |

The first contrast changes only the checkpoint horizon. The second isolates support-set size. The third aligns the optimizer learning rate and number of updates together, without also changing sample count. It does not separately identify learning-rate versus step-count effects. Ordinary pooled training always draws 96 transitions per source task; increasing MAML support does not silently increase the baseline's training budget. Each MAML query batch remains 64 transitions. Larger support sets increase source-example exposure, and twenty inner updates increase computation; record these costs instead of claiming equal compute.

Use nested source-support permutations in all four conditions. The first 32 samples of a 100-sample support set are identical, and changing support size does not consume a different random stream for later query batches or task selection. Save final and selected model-state hashes. The final training states and logged training losses for h1 versus h10 must match, because checkpoint scoring does not influence source optimizer updates. Pooled training final states must match in all conditions; selected pooled models must match among the three h10 conditions.

## Validation and checkpoint isolation

Fix deployment adaptation to prior **validation-selected** settings: learning rate 0.1 and 20 updates for pooled/MAML, and 0.2 and 20 updates for random initialization. Do not re-search them after changing checkpoints. Use these same pooled/MAML deployment settings and 100 validation support transitions when scoring checkpoints in all four conditions. Both h1 and h10 checkpoint criteria use the same 40 query starts per validation environment (window eligibility horizon 20, stride 20), so changing the horizon does not also change the sampled starts.

The h1 reference is a new controlled baseline: relative to the previous experiment, checkpoint adaptation is already fixed to deployment settings, validation starts are matched, and MAML source sampling is nested. Therefore the new reference is not an exact reproduction of the previous legacy selector. Interpret the paired h1-versus-h10 contrast within this matrix, not an uncontrolled comparison against the old report.

Source losses remain one-step delta prediction losses in every condition. This experiment changes checkpoint selection and adaptation alignment; it does not introduce a multi-step training loss. The headline aligned budget is 100 target transitions. Budgets 20 and 200 remain sensitivity analyses and are intentionally not support-size matched to the fully aligned training condition.

## Stability measurements fixed in advance

Retain the existing primary evaluation: budgets 20/100/200, horizons 1/5/10/20, and 40 query windows per physical configuration. Add a separate long-rollout diagnostic at budget 100: one start at the beginning of each of the eight disjoint query episodes, evaluated at horizons 1/5/10/20/50/100. All long-rollout horizons share exactly the same starts and recorded action sequences, without intermediate true states. Their h10 values need not equal the 40-window primary h10 values.

Record mean, median, 95th percentile, maximum, nonfinite count, and the count of episode NMSE > 1 for each environment/seed/horizon. The NMSE threshold of 1 is a descriptive scale threshold, not a calibrated safety criterion. Never discard nonfinite predictions; mark affected aggregate errors as infinite. Retain episode-level errors. Summaries report environment means within each training seed, then mean and sample SD over the three training seeds. Also report adaptation-harm counts: how often an adapted model's environment-mean error exceeds its own frozen initialization. These counts describe the 24 environment/seed pairs, not independent population samples. Quantiles over eight episodes are descriptive only; do not average per-environment quantiles and call the result a global percentile.

Inspect horizon 100, worst-environment means, per-episode tails, and harm counts even when horizon 10 improves. No asymptotic or closed-loop control stability claim follows from this finite-horizon prediction diagnostic. The dataset, validation split, and previously inspected test configurations remain development data. Three optimization seeds do not quantify collection-seed or environment-population uncertainty.

## Execution and failure handling

First run correctness tests and a short source/validation-only smoke run of the full 20-update, 100-support configuration. Then commit the source and run the fixed matrix. Keep the 900-second per-method timeout. A numerical failure is a recorded outcome, not a reason to silently reduce the inner learning rate after seeing test rankings. Preserve the original reports and all unfavorable outcomes. Any follow-up configuration would require a separately labeled, validation-driven experiment.
