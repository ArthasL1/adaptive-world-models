# Reacher Transfer Pilot After Cartpole Closure

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded pipeline experiment
- Date: 2026-10-24
- Status: protocol fixed before pilot training
- Evidence target: implementation, data, and resource suitability; validation only

## Rationale and task definition

The Cartpole conservative-update gate fails for MAML. Close that sequence and
transfer the shared implementation to DMC `reacher/easy`. This small two-link
robot has separately named shoulder and wrist actuators. The official task
randomizes a geometric target; target location and easy/hard reward tolerance
do not themselves define new dynamics. We instead multiply the two actuator
gears independently, preserving native damping, masses, and joint limits.

Sources: [official environment](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/reacher.py)
and [official robot model](https://github.com/google-deepmind/dm_control/blob/main/dm_control/suite/reacher.xml).
Execute the installed dm_control 1.0.49 implementation and record its file hashes.
This few-shot dynamics protocol is our extension, not an official DMC score.

The state contains cosine/sine of each joint angle and the two joint velocities;
actions are the two motor commands. Joint state is available from simulator
observations. Exclude target displacement because this pilot predicts joint
dynamics, not goal-conditioned reward. The official model disables contacts;
the target geometry does not alter the joint transition law. Verify this and
actuator-specific interventions with same-state/action tests. Hidden gain values
never enter the learned input or adaptation. Keep the official randomized reset.

## Bounded pilot design

- Nine source tasks: nominal (1,1), four shoulder gains .6/.8/1.2/1.4 with nominal
  wrist, and four wrist gains at the same levels with nominal shoulder.
- Six validation tasks: two single-factor, two combinations, and two out-of-range
  gain pairs, explicitly listed in `configs/reacher_pilot.json`.
- Source: twelve 100-step episodes per task, four support and eight query.
  Validation: three independent batches with the same partition. Uniform actions
  are held for five simulator steps. Total collection: 32,400 transitions.
- No final-test tasks or data are collected. Validation batch 1 selects training
  checkpoints; batches 2/3 expose collection sensitivity. Report all three as
  validation evidence, never as an independent test.
- Reuse the exact second-order MAML core and two-hidden-layer width-64 Tanh
  residual model. Input/output dimensions change to the new state/action spaces.
  Fit normalization on source data only. No Cartpole weights transfer.
- Train MAML and pooled pretraining with seeds 0/1/2 for 300 iterations each.
  Use four tasks per iteration, MAML support/query sizes 100/64, and pooled batch
  size 164, matching source transition draws. Optimizer and full .1/20 adaptation
  remain fixed starting settings; this pilot does not select adaptation strength.
- Select checkpoints every 50 iterations using validation-batch-1 post-adaptation
  H100 at K=20, from common query starts. Evaluate frozen MAML, adapted MAML,
  frozen pooled, and ordinary fine-tuning at K=20/100 on all validation batches.
- Record one-step accuracy, H10/H50/H100, AUC/100, full curves, and episode tails.
  Unprojected cosine/sine predictions remain unconstrained; do not silently correct
  the representation or interpret angles with a different error metric.

This is a 300-iteration feasibility pilot, not the 1,500-iteration Cartpole budget
or a method-superiority study. Architecture shape, task family, reset policy, and
state scale differ, so absolute errors are not comparable across environments.

## Integrity and completion criteria

Test actuator selectivity, meaningful same-state transition variation, target
independence, state representation, deterministic replay, and no intermediate
query-state use. Run a two-update, one-seed smoke on separate random streams,
then commit the protocol and source before the full pilot. Require finite
training and evaluation, unchanged source normalization/checkpoints during
adaptation, matched supports, and no modification of any Cartpole checkpoint.
Record data/code/dependency hashes, original DMC implementation hashes, times,
and all adverse outcomes. The full stage has a 1,200-second deadline; each
training method also has a 180-second limit. Do not stop based on method ranking.

After completion, report pipeline feasibility and observed failure boundaries.
The next formal study needs a separate frozen training/validation protocol,
matched tuning for both learners, and untouched test tasks with three independent
support/query collections. Do not carry Cartpole's selected fractions over as
an established Reacher choice or pick the next task grid for favorable MAML results.
