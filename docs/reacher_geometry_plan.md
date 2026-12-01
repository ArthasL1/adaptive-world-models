# Reacher geometry intervention: validation protocol

## Material Passport

- Origin: academic-research-suite / experiment-agent, bounded execution
- Date: 2026-12-01
- Status: specified before intervention outcomes
- Version: reacher_geometry_v1
- Scope: experiment source, validation analysis, and results only; no manuscript or presentation changes

## Question and intervention

Does preserving the unit-circle representation of the two joint angles improve recursive prediction after few-shot adaptation, beyond correcting the displayed output alone?

Reacher states are `(cos shoulder, sin shoulder, cos wrist, sin wrist, shoulder velocity, wrist velocity)`. The existing residual MLP does not enforce unit-length angle pairs. Geometry violations alone do not establish a cause of rollout error. We intervene directly with a fixed, parameter-free projection.

For a predicted pair `(c,s)`, use `(c,s) / sqrt(c*c+s*s)` when its norm exceeds `1e-8`; otherwise use `(1,0)` and count the fallback. Velocities are unchanged. Physical parameters and query labels never enter this transformation.

Three prediction modes use the same weights and action sequences:

1. `raw`: historical recursive prediction.
2. `output_projection`: project each displayed output from the raw trajectory, but feed raw states into the next prediction. At H100 this is endpoint-only correction. This is the control for a geometrically corrected score without changing the recursive dynamics.
3. `recursive_projection`: project after each model prediction and feed the projected state into the next prediction.

Both raw and projected teacher-forced predictions are measured separately. Query truth supplies metric targets and teacher-forced inputs only, never a recursive input after initialization.

## Fixed inputs and paired comparisons

- Reuse the six selected models from the existing 1,500-update Reacher study, seeds 0/1/2, verifying their published hashes.
- Reuse all 12 independent adaptation-validation tasks and three archived trajectory collections. Do not read or score final-test trajectories for this stage.
- Preserve the archived validation-selected learning rate and update count for each method and K; include frozen prediction. Do not tune projection strength or adaptation settings.
- Preserve K=20 and K=100 nested supports and the original sampling seeds. The same samples and eight independent query episodes are shared across methods, prediction modes, and training seeds.
- Use the checkpoint normalization unchanged. No source training or checkpoint changes.
- Match every raw per-task metric against the previously archived validation record; exact equality is required.
- Preserve the manuscript, slides, existing outputs, and all data/checkpoint hashes.

## Outcomes and aggregation

Primary: adapted MAML, out-of-range validation tasks, K=20, H100 normalized mean error and within-cell p95. K=100 is the declared secondary endpoint. Report all three shift groups and both methods, including frozen controls.

Also report H1/H10/H50, trajectory-average error, wrapped angle MSE in radians squared, velocity NMSE, and mean absolute circle defect. Raw predicted states and per-episode curves remain in local arrays. p95 is computed across task/episode endpoints within each group/seed/collection, then collections are averaged within seeds. Summaries use three training seeds and descriptive SDs, not nine independent trained replications or significance claims.

The output-only and recursive projections have identical H1 predictions. Only recursive projection can alter velocity predictions at later horizons; velocity comparisons therefore help distinguish a feedback effect from correcting cos/sin coordinates at scoring time.

## Predetermined development gate

The thresholds in `configs/reacher_geometry.json` control whether a separate structured-training pilot is justified. At either declared K, adapted MAML must improve out-of-range H100 mean by at least 5%, not worsen p95, improve mean in at least two of three training-seed averages and two of three collection averages, and avoid more than 10% worsening of mean or p95 in any shift group at that K. Recursive projection must also improve out-of-range endpoint velocity NMSE by at least 2% relative to output-only projection. All thresholds must pass together at that K.

This gate is a conservative project-management choice, not a statistical test or a threshold chosen from intervention results. K=20 remains primary even if only K=100 passes. A passing gate permits a separately specified structured-training pilot; it does not establish that geometry is the sole mechanism, that MAML uniquely benefits, or that the new approach generalizes. A failed gate ends this bounded intervention without another parameter sweep.

## Execution and verification

1. Unit tests: unit-circle projection, velocity preservation, defined zero-norm behavior, exact raw replay, and recursive independence from future query labels.
2. Smoke evaluation: one training seed and one validation collection across all task groups and K values; verify all archived raw metrics.
3. Full evaluation: three training seeds and three validation collections, CPU with one PyTorch thread, hard timeout 1,800 seconds.
4. Reconstruct aggregation and gate from raw records; verify input and manuscript hashes are unchanged.
5. Archive source/configuration hashes, Git revision, dependency versions, support hashes, compact result tables, and raw-output hashes. Discuss any report revision only after completed evidence is available.

## Related work and scope

Structure-preserving dynamics learning is established prior work, for example Duruisseaux et al. (2023), *Lie Group Forced Variational Integrator Networks for Learning and Control of Robot Systems*, https://proceedings.mlr.press/v211/duruisseaux23a.html. This intervention is a small diagnostic of angular representation in the existing MAML application, not a reproduction of LieFVIN or a claim of a new geometric principle.
