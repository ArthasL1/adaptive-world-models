# Structured Reacher dynamics: bounded experiment

## Material Passport

- Origin: academic-research-suite / experiment-agent
- Date: 2026-12-01
- Status: specified after the projection validation gate and before structured-model outcomes
- Version: reacher_structured_v1
- Scope: experiment files only; manuscript and presentation remain unchanged

## Motivation and intervention

The fixed-model projection intervention passed its declared development gate at K=20 and K=100. This justifies testing whether the predictor itself can preserve angular geometry. It does not prove a uniquely MAML-related mechanism.

Replace the six-dimensional unconstrained residual output by four normalized increments: two wrapped angular increments and two velocity increments. Decode each angle increment by a rotation of its current unit-circle pair, and add velocity increments. The input remains six state coordinates and two actions. No physical parameters, query labels, rewards, or policy inputs are added. A two-layer 64-unit tanh backbone is retained. The smaller output head has 130 fewer parameters; this is a representation intervention, not an exactly parameter-matched comparison.

All normalization is fitted on the same nine source tasks. Angular increments use atan2(cross, dot), avoiding the discontinuity from subtracting wrapped angle coordinates. Training and adaptation retain the original six-dimensional, source-delta-normalized single-step squared error. The model enforces valid angle geometry, not mechanical consistency or guaranteed rollout stability.

## Paired training and selection

- Train both exact second-order MAML and ordinary pooled pretraining, seeds 0/1/2.
- Reuse the original source dataset, 1,500 optimizer updates, 4 tasks/update, MAML 100 support + 64 query draws/task and pooled 164 draws/task. Keep optimizer, clipping, inner adaptation (0.1, 20 steps), and the one-step loss unchanged.
- Reconstruct and verify each historical source sample-stream digest and draw count. MAML and pooled training remain draw-count matched, although MAML uses more derivative computation.
- Select checkpoints by the unchanged H100 validation policy every 50 updates on the original six checkpoint-validation tasks. Train all 1,500 updates even if an earlier checkpoint is selected.
- Select final adaptation from the same 17 candidates (zero, four learning rates times four update counts) using the same 12 adaptation-validation tasks, three trajectory collections, and existing mean/p95 selection rule with a 10% group harm guard. One choice per method/K is shared across seeds and groups.
- A two-update, one-task validation smoke checks the pipeline before the full bounded three-seed run. Stop and preserve the run on nonfinite values or failed audits; do not silently replace seeds or tune the architecture.

## Evaluation plan and interpretation

Before reading new test outcomes, seal all checkpoints/settings, record 24 new physical configurations (eight per shift group), and collect three new independent support/query batches. Audit these against all historical manifests. Keep K=20 primary and K=100 secondary. Use identical support/query episodes and initial conditions across all methods and architecture variants.

Compare the original predictor raw, with output-only projection, and with recursive projection, plus the native structured predictor. Include both MAML and fine-tuning, frozen and validation-selected adaptation. Also evaluate the structured predictor with the historical adaptation settings as a diagnostic of representation versus adaptation re-selection. Retain all task groups and outcomes, without a further search after final evaluation.

Evaluate H1/H10/H50/H100, within-cell p95, teacher-forced error, angle error, velocity error, and circle defect. Average collections within training seed, then summarize the three seeds. The training seeds, not individual episodes, are the trained replications. Use descriptive uncertainty and paired differences rather than treating all episodes as independent trained models.

Success has several distinct meanings: a useful geometric representation, improvement beyond cheap post-processing, and additional benefit from meta-learning. Report these separately. A benefit shared by fine-tuning is still evidence for the representation, but is not a MAML-specific advantage. Do not claim a new geometric principle or broader robotic control performance.

No report or slide edits are authorized at this stage. Any later integration requires completed, audited evidence and discussion with the user.
