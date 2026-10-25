# Sine Regression Reproduction and Task Suitability

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: code execution and descriptive validation
- Origin Date: 2026-10-19
- Verification Status: protocol fixed before full training and test inspection
- Version Label: sinusoid_v1

## Purpose and source audit

First establish whether this project's exact-MAML implementation can recover a known few-shot regression result. Then use that positive control to diagnose Cartpole's nonmonotonic support-budget results. Neither a successful toy reproduction nor a negative Cartpole result establishes a universal MAML advantage or failure. Task suitability remains an empirical question; no paper, environment, or dataset is mandatory for the final application.

Sources: [Finn et al., 2017, Section 5.1](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf) and [official implementation](https://github.com/cbfinn/maml/tree/a7f45f1bcd7457fe97b227a21e89b8a82cc5fa49). The paper specifies an inner learning rate of 0.01, whereas the official script's default is 0.001 and its example command does not override it. Use the paper's **0.01** explicitly. The code supplies a 70,000-iteration example, meta-batch size 25, Adam learning rate 0.001, truncated-normal weights with standard deviation 0.01, and zero biases. Record source-file hashes in `sinusoid_reference_manifest.json`; upstream source files are kept only in the ignored local reference directory.

This is a paper-informed PyTorch reproduction using our existing `adapt()` and `prediction_loss()` functions, not a bitwise execution of the original TensorFlow program. Task batching passes differentiable independent fast weights into that same core loop. A task-count factor cancels the loss reduction across independent tasks; tests verify equality to individual task updates and exact meta-gradients, including multiple updates.

## Fixed training matrix

For seeds 0/1/2, train a two-hidden-layer 40-unit ReLU regressor on noiseless functions y = A sin(x - phase), with A uniform on [0.1, 5], phase uniform on [0, pi], and x uniform on [-5, 5]. Every optimizer step draws 25 fresh functions and 20 points per function, split into 10 support and 10 query examples. The task parameters never enter the model. All methods start from identical weights and receive identical function/input streams within a seed.

| Method | Source objective | Source labels used per task |
| --- | --- | ---: |
| MAML | Query MSE after one support update at 0.01, with full second-order gradients | 20 |
| Pooled, all labels | Ordinary supervised MSE over support and query points | 20 |
| Pooled, support only | Ordinary supervised MSE over support points, matching official pretraining code | 10 |
| Random initialization | No source optimization; evaluation control only | 0 |

Use 70,000 Adam updates at 0.001, default moments and epsilon 1e-8, no normalization, weight decay, clipping, or learning-rate schedule. Save the **final iteration** as the predeclared checkpoint; validation logs do not select an earlier checkpoint. Each trained method sees 1,750,000 sampled source functions. MAML and pooled-all use 35,000,000 source labels; pooled-support uses 17,500,000. Wall time and stream digests must be recorded, without an equal-compute claim. Per-method timeout is 1,800 seconds. A 100-iteration source/validation-only smoke run and 26 correctness tests passed before full execution.

## Held-out evaluation

Reserve 200 validation functions and 600 test functions using separate recorded random streams. Explicitly reject reserved function identities from training. This is in-distribution task generalization: all splits share the same amplitude/phase ranges but not function identities. Generate 20 support points and 100 independent query points per function; K = 5, 10, and 20 use nested prefixes. This common, larger query set differs from the official script's K-sized query sets and reduces evaluation noise. Save arrays locally and their hashes in provenance. Use the same evaluation functions and points for every training seed and method.

Retain every update from 0 to 10 on the same K support points. Report:

1. **Paper-rate protocol:** every method uses 0.01. This isolates initialization under identical update settings, but is not the only baseline comparison.
2. **Validation-rate protocol:** for each method/seed/K, choose a learning rate from [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3] using mean query MSE after five updates on validation functions. Freeze that choice for all test update counts. The headline comparison is five test updates against the tuned pooled-all baseline. Retain the official-support baseline as well.

Report per-seed mean held-out MSE and mean +/- sample SD across three training seeds, plus paired differences, task win fractions, adaptation improvement versus zero updates, nonfinite counts, and the entire sample/update curves. Preserve divergent validation candidates and test failures, rather than discarding affected functions. No significance claim from three seeds. Use fixed test task indices 0/1/2 for illustrative function plots; do not select the best-looking curves. Dense plotting grids are illustration only and do not replace the saved independent query metric.

A positive control is supported if the predeclared few-shot query results consistently improve on zero-update MAML and the strong tuned pooled baseline across seeds, with the endpoint/conditions reported explicitly. A mixed result must be reported as mixed rather than prompting unrecorded test-driven changes. This tests a known behavior, not exact reproduction of the paper's numeric plot values or a new method.

## Return to Cartpole after the positive control

If the sine experiment supports few-shot learning, use existing Cartpole checkpoints for a diagnostic without retraining. Examine how support size, support resampling, learning rate, and update count affect held-out one-step and multistep errors. Separate validation evidence from retrospective development-test diagnostics. Compare sampled support composition and update magnitude; more samples alter the gradient estimate under a fixed number of mean-loss updates, not the number of optimizer steps. Preserve the original sample-seed-zero results and broaden support resampling before assigning a mechanism. Do not silently select a new setting on already inspected test environments.

## Task suitability criteria to revisit with evidence

- Shared structure must transfer across tasks, while the correct mapping still depends on an unobserved task variable. A large pooled dataset with one common mapping is not automatically a meta-learning benchmark.
- Small support sets should contain information identifying the relevant variation. If visual appearance changes but physical dynamics do not, the benefit may come from perception invariance rather than parameter adaptation.
- The adaptation gradient should help on independent query data from the same task. Coverage mismatch, correlated support episodes, and inappropriate update scales can defeat this condition.
- Meta-training needs representative variation across tasks, not merely many correlated frames from a few settings. Sine training draws fresh functions; the current Cartpole source contains only nine physical configurations. This is a design difference and a hypothesis, not a causal finding.
- Distinguish in-distribution fast adaptation, unseen factor combinations, and extrapolation. A gain on one does not imply a gain on the others.
- Compare against tuned pooled fine-tuning and suitable structured or context-based alternatives. The sinusoid family has a simple known linear basis, so this positive control does not imply MAML is the best possible solver.

Candidate application families to investigate later include robot/system calibration with latent dynamics parameters, sensor calibration, and related task-dependent inverse mappings. Evaluate their task identity, identifiability, diversity, and baselines before choosing a named dataset. These are candidates, not established MAML wins or a commitment to switch domains.
