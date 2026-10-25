# Cartpole Support-budget Diagnostic

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: diagnostic execution and descriptive validation
- Origin Date: 2026-10-19
- Verification Status: fixed before executing the diagnostic
- Version Label: budget_diagnostic_v1

Run only after assessing the sine positive control. Reuse the three existing single-step fully aligned Cartpole MAML and pooled checkpoints, with no source retraining or checkpoint replacement. Preserve original source/data hashes. Use the ten environments in validation and the previously inspected development-test groups, with their roles recorded separately. This is not a new unbiased test of model selection.

For each trained seed and method, evaluate budgets 20/100/200, learning rates 0.1 and 0.01, and update counts 0/1/3/5/10/20. The smaller rate is a predeclared sensitivity control, not a test-selected replacement. Use ten nested support resamples, with sampling seed `1000 * resample + environment_index_within_split`; resample zero exactly reproduces the earlier support protocol. All methods share samples; queries remain disjoint episodes. Three optimization seeds and ten support draws are distinct uncertainty sources, not thirty independently trained models.

At each snapshot, record support and full-query one-step delta-normalized MSE, the original 40-start H1/H10 state NMSE, common-episode H100 NMSE, nonfinite count, and parameter-update norm. At the initialization, record support-gradient norm and cosine alignment with the full 400-transition support gradient, the full-query one-step gradient, and the differentiable primary H10 query gradient. Query gradients are diagnostics only and never update a model. Record support/query angle-histogram distance and support upright fraction as coarse coverage descriptors; they do not fully describe support informativeness.

First reproduce earlier test metrics at resample zero, rate 0.1, step 20. Then compare 20-to-100-to-200 sample changes across resamples and training seeds. Determine whether the apparent pattern survives support resampling, whether lower one-step loss accompanies higher multistep error, and whether rate/update sensitivity changes the pattern. Gradient alignment is a local directional diagnostic; it is not a proof of the effect of twenty finite updates. Correlations with coverage are descriptive, not causal. Preserve all unfavorable or nonfinite outcomes, and never promote the best retrospective test setting as a validated deployment choice.

This experiment can identify sensitivity and counterexamples to a simple monotonic-sample explanation. It cannot by itself prove task diversity, source coverage, loss mismatch, or update scale to be the unique cause. A subsequent intervention requires separate validation selection and fresh final test tasks.
