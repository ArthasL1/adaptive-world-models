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

## 2026-10-18: Three-seed coverage and adaptation diagnostic

- Completed the coverage/control/training-length/search matrix in `coverage_diagnostic_plan.md` using clean source commit `fd17118a8788f7c88ac58aeb750436e23cef11b7`.
- Improved source upright occupancy from 0% to 14.89% in support pools and 15.51% in query pools, with the same total transition count. Resets and episode lengths differ, so this is not a causal comparison of training coverage alone.
- Added and verified frozen MAML; ran seeds 0/1/2 with fixed target support samples, six baselines, three budgets, and four horizons. Archived 6,912 primary metrics and 864 adaptation-path diagnostics.
- On unseen combinations at budget 100/horizon 10, MAML's broad-data gap changes from +5.63% after 300 iterations to -1.00% after 1500 with the original adaptation grid. Validation-only expanded retuning changes the gap to +15.92%, favoring fine-tuning; both methods' absolute composition errors improve.
- Frozen-model controls show that short-run initialization quality accounts for much of the gap. Retrospective losses also reveal support/query generalization failure in one single-factor shift and worsening long rollouts despite better one-step error in the high-gain out-of-range shift.
- Eleven correctness tests and Ruff pass. All 480 original seed-zero metric rows reproduce exactly. See `coverage_diagnostic_results.md` for variability, limitations, costs, and reproduction commands.
- Next: isolate checkpoint horizon, align meta-training/deployment adaptation settings, and test multi-step losses with matched target-data budgets. Retain these environments as development diagnostics and freeze a fresh final test before method selection.

## 2026-10-18: Controlled checkpoint and adaptation alignment

- Completed four predeclared conditions with seeds 0/1/2: matched H1 selector, H10 selector, 100-sample source support, and full learning-rate/step-count alignment. Source commit: `475c283a08e4597eb18a22e806db0912584b849e`.
- Sixteen correctness tests passed, including 20-step exact meta-gradients and 100-step open-loop diagnostics. Model-state hashes prove that changing checkpoint horizon did not change optimizer trajectories; pooled training stayed fixed across all conditions.
- Archived 6,912 primary and 3,456 long-rollout metrics, with episode details and no nonfinite episode predictions.
- Checkpoint horizon and source support size alone had little effect. Full update alignment reduced primary H10 mean errors by 13.0%, 2.35%, and 2.00% relative to support-size alignment, but only two of three seeds improved per split.
- At H100, full alignment improved single-factor and out-of-range means but worsened unseen-combination error by 9.0%. The adaptation-harm count fell from 11/24 to 3/24 while the frozen model became much worse; absolute tail exceedances did not improve.
- Full MAML training took about 5.5 times the support-aligned MAML loop time. No consistent stability or superiority claim is supported. See `alignment_results.md` for tables, caveats, costs, and reproduction.
- Next hypothesis: an open-loop multi-step outer query loss, with a comparable pooled-training baseline and unchanged target-data evaluation.

## 2026-10-18: Multi-step outer-loss ablation

- Completed three predeclared source objectives with seeds 0/1/2 for exact MAML and pooled training: original one-step, teacher-forced losses on matched ten-step fragments, and differentiable open-loop losses on those same fragments. Source commit: `c47ff3a2a1db613ac6833ac6fb9e6b6cf3eaa158`.
- Kept every original task/support/anchor sample, source normalization, 1500-iteration budget, checkpoint selector, and one-step inner/deployment update unchanged. Sample-stream hashes match, and teacher/open-loop target counts match. Extra target-term exposure is about 9.55 times the one-step outer loss; it is not equal source compute.
- All three new one-step seeds exactly reproduce the previous fully aligned states, losses, metrics, and episode errors. Twenty-two tests and Ruff pass. All runs completed; 5,184 primary and 2,592 long-rollout rows were archived with zero nonfinite episode predictions.
- Open-loop MAML increases aggregate H100 mean error by 1.14% despite reducing seed SD. Mean seed p95 rises from 2.7603 to 2.8795 and the maximum episode error from 4.7619 to 5.1284. Ordinary fine-tuning improves single-factor H100 but worsens combinations and out-of-range shifts; its aggregate error rises 4.41%.
- The matched teacher-forcing control also fails to improve overall H100 error. The isolated teacher-to-open-loop contrast is mixed. Neither extra supervision nor recursive ten-step training establishes better overall adapted-model stability.
- Frozen pooled H100 improves while adapted pooled H100 worsens, motivating a future validation-only diagnosis of how deployment updates affect multistep error. This is a hypothesis, not an established explanation of MAML's result. Keep the single-step adapted baseline and preserve all negative results; see `multistep_loss_results.md`.

