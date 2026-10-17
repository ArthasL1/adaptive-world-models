# Experiment Log

## 2026-10-18: Project initialization

- Established the project direction with the user: MAML adaptation to held-out combinations of dynamics changes.
- Created a dedicated local workspace and virtual environment.
- Selected the state-based cartpole pilot before optional visual experiments.
- Identified negligible native cartpole damping as a protocol concern; selected an explicit additive intervention and a matched-trajectory effectiveness test.
- Created a private GitHub repository under `ArthasL1/adaptive-world-models`.
- Environment installation, correctness tests, and initial experiment results are recorded below when verified.

## 2026-10-18: Verified Cartpole pipeline pilot

- Installed the project into its isolated Python 3.12.14 virtual environment.
- Verified PyTorch 2.7.1+cu126, CUDA visibility, dm-control 1.0.49, and MuJoCo 3.16.0.
- Eight scientific correctness tests passed; Ruff and `pip check` passed.
- Collected 22,800 transitions across 19 configurations and 114 episodes.
- Ran pooled training and exact MAML for 300 outer iterations each with training seed 0.
- Evaluated five methods on eight held-out environments, three support budgets, and four horizons, producing 480 metric rows.
- Repeated the run without changing code, configuration, or data. Metrics and adaptation selection matched byte-for-byte.
- Source commit: `95abab4ee30fdfed96daa01064bf419a9b0e27c9`.
- At a target budget of 100 transitions, ordinary fine-tuning had lower mean 10-step test error than MAML in all three test groups. This is a descriptive single-seed observation.
- Nominal random-action trajectories remained below the upright configuration; improve coverage before interpreting broader robot-control implications.
- Saved compact result artifacts under `results/cartpole_pilot_v1`; raw data and checkpoints remain in ignored local directories.

## Next experiment decisions

1. Add MAML without target updates as a control to separate initialization quality from adaptation benefit.
2. Review collection coverage and define a broader, shared behavior policy.
3. Extend validation-only learning-rate and step searches: the pilot selected the largest offered rate and step count for all adapted methods.
4. Check longer training on validation environments, then run at least three independent training seeds.
5. Freeze a new final test grid before the main study, because the current test grid is now a development diagnostic.
6. Add the second DMC environment after the Cartpole protocol is stable.

