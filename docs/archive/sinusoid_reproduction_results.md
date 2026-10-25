# Sine Regression Positive Control

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: code execution and descriptive validation
- Origin Date: 2026-10-19
- Verification Status: completed; source streams, validation selection, data hashes, and archived task curves verified
- Version Label: sinusoid_v1_results

## Finding

The existing exact-MAML inner loop passes the predeclared few-shot positive control. After five updates at validation-selected learning rates, MAML improves over both its own zero-update initialization and ordinary pooled pretraining plus fine-tuning at K = 5, 10, and 20 in **all three training seeds**. The stronger pooled baseline receives the same source label count as MAML and its own validation-selected adaptation rate.

This is a qualitative, paper-informed reproduction of the sine regression setting in [Finn et al. (2017), Section 5.1](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf), implemented in PyTorch using our existing `adapt()` and `prediction_loss()`. It is not an exact numerical reproduction of the original TensorFlow plots. It confirms a known behavior on this task family, not a general advantage on dynamics modeling.

## Protocol and audit

The [frozen plan](sinusoid_reproduction_plan.md) and [reference manifest](../sinusoid_reference_manifest.json) document the paper and [pinned official implementation](https://github.com/cbfinn/maml/tree/a7f45f1bcd7457fe97b227a21e89b8a82cc5fa49). Source commit: `3aba754ec96c47ed42de234936ee24d83964284e`. All nine trained fits completed from a clean source checkout: three methods times seeds 0/1/2. Random initialization is an additional evaluation-only control.

- Functions: y = A sin(x - phase), A in [0.1, 5], phase in [0, pi], x in [-5, 5]. Task identities do not enter the learner.
- Network: 1-40-40-1 ReLU, truncated-normal weights, zero biases, no normalization.
- Each fit: 70,000 Adam updates at 0.001, 25 fresh functions per update. MAML uses one exact second-order support update at 0.01, 10 support and 10 query points per function. Final-iteration checkpoints are fixed in advance.
- Matched-label pooled pretraining uses all 20 points; the official-code-style pooled control uses only 10 support points. Function/input streams and starting weights match within each seed.
- Evaluation: 200 separate validation functions, 600 held-out test functions, nested 5/10/20-point supports, and 100 independent query points per function. All methods and training seeds share evaluation data. Training explicitly rejects reserved function identities.
- Adaptation rate is selected separately for each method/seed/K on validation MSE after five updates. Every step from 0 through 10 is retained, together with the fixed-rate 0.01 comparison.

The paper specifies inner rate 0.01; the official script defaults to 0.001. This experiment explicitly uses 0.01 during meta-training. Our 100-point query set differs from the official script's K-point query evaluation. These differences, the framework change, and random-number implementations prevent a claim of exact published-number replication.

## Main result: five validation-tuned updates

Values are mean test MSE +/- sample SD across **three training seeds**, after averaging all 600 functions within each seed. Lower is better. SD is not a confidence interval, and the shared test functions are not three independent test datasets.

| Support points | MAML | Pooled all labels + fine-tuning | Pooled support only + fine-tuning | Random initialization + updates |
| ---: | ---: | ---: | ---: | ---: |
| 5 | **0.5443 +/- 0.1596** | 2.1631 +/- 0.1189 | 2.1801 +/- 0.0510 | 4.2014 +/- 0.00003 |
| 10 | **0.2300 +/- 0.1419** | 1.7413 +/- 0.0485 | 1.8054 +/- 0.0216 | 4.1711 +/- 0.00003 |
| 20 | **0.0910 +/- 0.0526** | 1.3135 +/- 0.1181 | 1.5324 +/- 0.0273 | 4.1595 +/- 0.00002 |

MAML reduces aggregate MSE relative to the matched-label baseline by 74.8%, 86.8%, and 93.1%, respectively. Before adaptation, MAML MSE is 2.9421 +/- 0.0015, while pooled-all MSE is 2.9342 +/- 0.0021. The advantage therefore comes from adaptation, not a better zero-update predictor.

| Seed | K=5: MAML / pooled-all | K=10: MAML / pooled-all | K=20: MAML / pooled-all |
| ---: | ---: | ---: | ---: |
| 0 | 0.6579 / 2.1216 | 0.3929 / 1.7914 | 0.1512 / 1.4498 |
| 1 | 0.6131 / 2.0705 | 0.1636 / 1.6947 | 0.0679 / 1.2419 |
| 2 | 0.3619 / 2.2972 | 0.1336 / 1.7377 | 0.0539 / 1.2488 |

Across these nine seed/budget comparisons, MAML beats pooled-all on 581-597 of 600 individual functions. It does not win on every function. The complete paired records are in [paired_comparisons.csv](../../results/sinusoid_reproduction_v1/paired_comparisons.csv).

MAML's selected rates for K=5/10/20 are (0.003, 0.003, 0.01), (0.003, 0.01, 0.01), and (0.01, 0.01, 0.01) for seeds 0/1/2. Pooled-all selects (0.01, 0.01, 0.03) for every seed. No test observations select these settings.

## Fixed paper rate: a positive one-update result with instability after repeated updates

At the shared rate 0.01, **one update** gives MAML MSE 0.6491, 0.3746, and 0.2249 at K=5/10/20, versus pooled-all 2.3610, 2.2200, and 2.1508. This directly supports fast adaptation under the meta-training update count.

However, keeping the same rate for five updates gives MAML K=5 MSE **373.0052 +/- 645.3282**, much worse than pooled-all. Seed 0, task 43 becomes nonfinite at updates 7-10. At K=10, the ten-update mean is approximately 1.00e20, even though it is finite; numerical finiteness is not a stability criterion. K=20 remains well behaved in this run. All of these outcomes remain in the tables and plots.

The validation-rate test curves have no nonfinite errors through ten updates. The original validation search still contains 112 candidate/step rows with at least one nonfinite function; these candidates are preserved in [validation_metrics.csv](../../results/sinusoid_reproduction_v1/validation_metrics.csv). They were not silently removed from selection.

![Adaptation curves](../../results/sinusoid_reproduction_v1/adaptation_curves.png)

The fixed seed-0/task-0/1/2 examples below were specified before test inspection. They include imperfect reconstructions; no favorable functions were selected afterward.

![Fixed examples](../../results/sinusoid_reproduction_v1/example_functions.png)

## Verification, costs, and limits

The four sine checks verify independent-task batching against the original inner loop, including exact meta-gradients for one and three updates, task separation, and unchanged initialization during evaluation. The earlier 22 scientific tests passed with the shared-core change. Two subsequent Cartpole diagnostic checks verify its differentiable H10 loss and exact equivalence of incremental versus original 20-step adaptation: 28 checks passed in total across these runs.

The archive verifies identical source sample streams across trained methods, final checkpoint iterations, validation-only rate selection, saved evaluation hashes, and lossless float32 CSV round trips for all 24 task-curve tables. It contains 792 per-seed summary rows and every test-function/update error. Raw arrays and weights remain local, with hashes recorded in [verification.json](../../results/sinusoid_reproduction_v1/verification.json). PNG/PDF figures were inspected visually.

Mean training-loop time per seed was 166.2 seconds for MAML, 64.6 seconds for pooled-all, and 60.8 seconds for pooled-support on CPU. The entire training/evaluation run took 907.8 seconds. Each method draws 1.75 million source functions; MAML and pooled-all use 35 million source labels, versus 17.5 million for pooled-support. Equal target data and matched source labels do not imply equal source computation.

The experiment is noiseless, low dimensional, and within the training task distribution. Its success does not validate Cartpole's entire modeling pipeline, demonstrate long-horizon stability, or establish superiority to a task-specific solver: this sine family admits a simple sine/cosine linear basis. It does justify proceeding from implementation validation to an empirical investigation of **which task distributions and adaptation settings make MAML useful**.

## Reproduction

Run from the repository root in the project-local environment. Use new output paths if these directories already exist.

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.sinusoid --config configs/sinusoid_reproduction.json --output outputs/sinusoid_reproduction_v1
.\.venv\Scripts\python.exe scripts/analyze_sinusoid.py --run outputs/sinusoid_reproduction_v1 --output results/sinusoid_reproduction_v1
```

The next diagnostic is defined in [cartpole_budget_diagnostic_plan.md](cartpole_budget_diagnostic_plan.md). It changes no source checkpoint and separates repeated support sampling from learning-rate/update-count sensitivity.
