# Support-Conditioned Context Baseline

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded development experiment with sealed independent evaluation
- Origin Date: 2026-10-21
- Verification Status: design fixed before full execution; correctness tests and smoke precede it
- Version Label: cartpole_context_v1

## Question and scope

Can a learned two-dimensional context extract useful dynamics information from a small support set? The earlier privileged simulator diagnostic established identifiability only under an exact known simulator structure. This experiment removes that structure and all physical-parameter supervision. Exact MAML remains the primary project method. Its three historical checkpoints and ordinary pretrained checkpoints remain unchanged. Source-task diversity is a later, separate intervention.

Use deterministic support-set aggregation, inspired by [Conditional Neural Processes](https://proceedings.mlr.press/v80/garnelo18a.html), and a context-conditioned transition decoder. [Context-aware Dynamics Models](https://proceedings.mlr.press/v119/lee20g.html) motivate context-conditioned dynamics in this application. This is a small squared-error residual baseline, not a reproduction of either published system: it has no probabilistic predictive head, backward dynamics loss, or control evaluation. A new component alone does not establish novelty.

## Fixed model and learning rules

An encoder maps each normalized transition (state, action, delta) through 11-32-32 Tanh layers, averages embeddings across support points, and maps the mean to two Tanh context coordinates. A residual decoder maps normalized state, action, and context through 8-64-64-5 layers. Neither encoder nor decoder receives environment identities, gain/damping values, rewards, or query targets at inference. Query rollouts keep the support-derived context fixed.

Train two models independently from identical initialization per seed:

- `context`: query prediction conditioned on the encoded support set; gradients train encoder and decoder jointly.
- `no_context`: identical architecture and optimizer, but context forced to zero during training and evaluation. Encoder gradients are zero. This isolates the value of conditioning within this training protocol; it is not ordinary fine-tuning.

Use the historical nine source tasks, source-only normalization, 1,500 iterations, Adam 0.001, meta-batch four, 100 support and 64 query transitions, single-step query loss, and gradient clipping at five. Match and verify the complete source sampling digest against original MAML for each seed. Both new models draw 984,000 transitions, of which 384,000 are direct query loss terms; the disabled-context model discards the support information. Original MAML uses the support for 20 inner updates, whereas the new encoder uses one forward pass. Original pooled training drew 576,000 direct training examples. These are not equal compute or equal effective supervision comparisons. Report parameter counts and measured runtime separately.

Select each new checkpoint every 50 iterations by H10 state NMSE at K=100, averaged across three independent support pools and equally across single and combination validation types. Use the same 40 rollout starts per environment as earlier H10 selection (window 20, stride 20). Earliest minimum wins ties. No architecture, context dimension, training rate, or support budget sweep. Existing MAML and fine-tuning use their historical checkpoint and fixed adaptation rate 0.1 with 20 updates; they are reference baselines, not newly checkpoint-matched training runs.

## Task separation and support sampling

Fix 14 validation pairs and 28 test pairs before training. Audit both roles against every historical dataset manifest, including smoke runs. All parameter pairs and all collection streams must be new. The JSON configuration records the exact task list. Task choices span the existing parameter ranges and extrapolation ranges; they are not chosen from model outcomes.

Collect 20 episodes of 100 steps per task using the unchanged stratified reset and uniform held-action policy. Episodes 0:4, 4:8, and 8:12 form three disjoint support pools; episodes 12:20 form eight fixed query episodes. Each support pool contains all four reset strata. Sample nested K=20/100/200 support sets, identical across methods and training seeds. Three training seeds and three independent support pools are different replication levels; the pools share query trajectories and must not be counted as independent trained models.

The smoke uses two separate validation-only task pairs and collection seed 260100101, ten training iterations, and all eight methods on validation data only. Full validation seed is 250100101 and fresh test seed 270100101. Never collect fresh test trajectories until selected models, source/code hashes, and validation records are sealed and committed.

## Comparators and diagnostic controls

Evaluate `context`, `no_context`, exact `maml`, ordinary `finetune`, `maml_frozen`, and `pooled_frozen` on identical support/query data. Add two predeclared inference diagnostics using the trained context model:

- `context_zero`: replace inferred context by zero. Zero may be outside the learned context distribution; interpret only as an ablation, not a deployment baseline.
- `context_shuffled`: deterministically permute support deltas relative to state/action inputs, preserving their empirical marginals. Permuting whole tuples would leave mean aggregation unchanged, so it is not used. This is a deliberately corrupted support control, not an alternative algorithm.

No physical oracle or parameter regressor is trained in this experiment. Context coordinates are arbitrary latent axes; any relation to known parameters is post-hoc diagnosis only. Do not select the best of the diagnostic controls using test results.

## Outcomes and integrity

Primary report: H10 on 40 starts and H100 endpoint state NMSE on eight episode starts, by shift type and K. Also retain every episode H100 outcome, seed-wise p95/max, nonfinite counts, and threshold-one exceedances. H100 means error at the hundredth predicted state, not an average over the entire trajectory. Report means and sample SD across the three trained seeds; no significance claim. Preserve all task results and failures, including worse outcomes.

Tests cover support/query separation, nested budgets, permutation invariance, disrupted input/delta pairing, encoder gradient finite differences, disabled-context gradients, normalization immutability, validation-only balancing, and genuinely open-loop prediction. Full stages require a clean committed checkout, verify source checkpoint and code hashes before/after, and stop at the declared 2,400-second stage boundary. Raw trajectories and weights remain local; compact records, manifests, configuration, figures, and reports are versioned in the private repository.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_context.py
.\.venv\Scripts\python.exe -m adaptive_world_models.context_run train --smoke --output outputs/cartpole_context_smoke_v1 --data data/cartpole_context_smoke_v1
.\.venv\Scripts\python.exe -m adaptive_world_models.context_run train --output outputs/cartpole_context_v1
# Archive and commit the selection seal before the next command.
.\.venv\Scripts\python.exe -m adaptive_world_models.context_run test --output outputs/cartpole_context_v1
```

Historical-stream audits intentionally reject recollection in this same data tree. Reanalysis uses retained outputs; deterministic full reruns require a separate clean workspace and the same recorded source data.

## Pre-execution verification

On 2026-10-21, all 45 project tests passed, including seven new context checks. Ruff checks passed for the new implementation and tests. The validation-only smoke completed both ten-iteration training runs and all eight evaluation methods on two independent smoke tasks. Its 24 checkpoint-selection records and 16 evaluation records are retained under `outputs/cartpole_context_smoke_v1`; no final test task was collected. The test suite emitted upstream dm-control / NumPy deprecation warnings, with no failed tests.
