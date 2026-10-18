# Adaptive World Models

**Research question:** Can MAML adapt an action-conditioned world model to unseen combinations of physical dynamics changes more effectively than pooled pretraining followed by fine-tuning, under the same target-data budget?

CSCI5150 course project by Zeqi Li, Shengnan Cai, and Zhaotan Lin.

This repository starts with state-based dynamics prediction in the official DeepMind Control Suite. It implements full second-order MAML, pooled pretraining, fine-tuning, frozen-model evaluation, random initialization with adaptation, and a persistence baseline. Visual world models are an optional later extension.

## Scope and status

- Initial environment: `cartpole/swingup`.
- Changes: actuator gear multiplier and additive generalized-coordinate damping.
- Source training includes single-factor changes around a nominal configuration.
- Tests separate held-out single-factor configurations, unseen combinations of seen factor levels, and out-of-range factor levels.
- The few-shot protocol and physical interventions are our extensions, not an official DMC leaderboard protocol.
- The initial pilot, coverage diagnostic, alignment ladder, and multi-step outer-loss ablation have completed. Twenty-two correctness tests pass. The latest study compares one-step, matched-supervision teacher-forced, and ten-step open-loop source objectives for both MAML and ordinary fine-tuning, with three seeds and 100-step tail diagnostics.
- MAML benefits from adaptation but has no established advantage over ordinary fine-tuning. Results depend on source training length, the adaptation regime, and the test shift.
- The tested ten-step outer loss does not improve overall post-adaptation H100 error or episode tails. Lower seed dispersion alone does not establish better prediction stability.
- See the [multi-step loss analysis](docs/multistep_loss_results.md), [latest artifacts](results/cartpole_multistep_v4), [alignment analysis](docs/alignment_results.md), [coverage analysis](docs/coverage_diagnostic_results.md), and preserved [initial pilot](docs/pilot_results.md).

## Installation

Use a dedicated virtual environment. The initial local environment uses Python 3.12.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

The lock file records the tested Windows environment, including a CUDA 12.6 PyTorch wheel. CPU execution is sufficient for the initial small MLP pilot. For another platform, install an appropriate PyTorch build and resolve `pyproject.toml`, then record a separate platform lock.

## Reproduce the pilot

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\awm.exe collect --config configs/cartpole_pilot.json --data data/cartpole_pilot_v1
.\.venv\Scripts\awm.exe run --config configs/cartpole_pilot.json --data data/cartpole_pilot_v1 --output outputs/cartpole_pilot_v1 --device cpu
```

Collection refuses to overwrite nonempty datasets. Runs refuse to overwrite existing output directories. Choose a new versioned path for a new experiment.

Outputs include dataset checksums, run provenance, source training logs, model checkpoints, validation-only adaptation selection, per-environment metrics, and PNG/PDF figures.

## Reproduce the three-seed diagnostic

The [fixed diagnostic plan](docs/coverage_diagnostic_plan.md) specifies four conditions and their limitations. Run the commands in its [result note](docs/coverage_diagnostic_results.md#reproduction). The expanded protocol uses stratified simulator resets and twelve shorter episodes while keeping 1,200 transitions per configuration. It is a custom initial-state distribution, not the standard swing-up reset benchmark.

`awm evaluate` reuses saved checkpoints, verifies their data and training configuration, and changes only validation-based adaptation selection. Dataset identity is independent of training seeds and hyperparameters. The older dataset manifest format remains supported for its original configuration.

## Evaluation rules

The [alignment plan](docs/alignment_plan.md) fixes deployment settings from prior validation and matches checkpoint-scoring starts across horizons. The subsequent [outer-loss plan](docs/multistep_loss_plan.md) keeps those settings and isolates recursive prediction from additional source supervision. Its [result note](docs/multistep_loss_results.md#reproduction) gives reproduction commands. Neither update alignment nor the tested ten-step outer loss has established consistent long-rollout stability or a MAML advantage.

1. Environment configurations do not overlap across splits.
2. Support and query come from different episodes.
3. Every method receives the same nested target support samples.
4. Normalization uses source training data only.
5. Checkpoints and adaptation hyperparameters use validation environments only.
6. Open-loop predictions receive recorded future actions but no intermediate true states.
7. Report variability across independent training seeds and environments in the final study.
8. Random initialization shares source-derived normalization; it isolates learned initialization rather than representing a strictly target-only learner.
9. Lower prediction error alone does not demonstrate better control performance.

See [the research plan](docs/research_plan.md), [protocol](docs/protocol.md), and [experiment log](docs/experiment_log.md).

## Version control

The private remote is `ArthasL1/adaptive-world-models`. Initial publication uses the authenticated GitHub connector. Local and remote commit identities are verified before advancing local references. Ordinary terminal `git push` still requires a separate Git credential-manager login; no credentials are stored in this repository. Data and checkpoints stay local, while compact result snapshots are versioned.

## References

- Finn, Abbeel, and Levine (2017). [Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks](https://proceedings.mlr.press/v70/finn17a.html).
- Nagabandi et al. (2019). [Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning](https://arxiv.org/abs/1803.11347).
- Lee et al. (2020). [Context-aware Dynamics Model for Generalization in Model-Based Reinforcement Learning](https://proceedings.mlr.press/v119/lee20g.html).
- [DeepMind Control Suite official implementation](https://github.com/google-deepmind/dm_control).

## Attribution

The experiment implementation is project-specific. Simulation is provided by the separately installed `dm_control` and MuJoCo packages. MAML and related adaptation ideas are prior work. This code does not claim to reproduce the full GrBAL control system.

