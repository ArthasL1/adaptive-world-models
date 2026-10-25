# Pilot Protocol v1

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Environment construction

Use the official `cartpole/swingup` implementation. Multiply `actuator_gear` by the configured actuator scale. Add the configured nonnegative damping coefficient to every generalized velocity coordinate's original `dof_damping`. The latter is additive because the native cartpole damping values are very small. Keep interventions fixed throughout an episode and record their values in the manifest. Learners receive observations and actions, never the intervention parameters.

The nominal pilot configuration has actuator scale 1.0 and added damping 0.05. It is therefore a modified environment, not the unmodified official nominal task. Training varies one factor at a time. Composition tests use combinations of factor levels individually present in training. Validation uses held-out single-factor values; no composition test feedback is used to choose settings.

## Data

The pilot contains 19 environment configurations, six episodes each, and 200 transitions per episode: 22,800 transitions in total. The first two episodes per environment form the support pool; the other four form the query pool. Within meta-training, sample support and query transitions only from their respective pools.

Use uniform random actions held for five control steps. This policy is an initial system-identification probe, not an expert controller. Inspect state ranges, rewards, and representative trajectories before extending the study. Broad task-state coverage has not yet been established.

Every episode uses a distinct, recorded simulator and action seed. Methods share identical recorded data. Target support sets are sampled without replacement and nested across budgets. Correlated transitions are not independent experimental replicates.

## Models and fitting

A two-hidden-layer tanh MLP predicts normalized state increments. State and increment statistics are fitted on source training data only. All learned methods share the architecture and initial random seed.

MAML uses exact differentiation through three inner SGD steps. Pooled pretraining uses Adam on the same available source data. The pilot matches outer iteration counts and per-task unique transition budgets, not total gradient FLOPs; MAML's repeated inner steps cost more. Source training wall time is recorded. The pilot does not establish that either method has converged.

Select each source checkpoint using post-adaptation one-step normalized state MSE on validation environments, with the fixed training inner-loop settings. Subsequently select the adaptation learning rate and step count for each method using validation 10-step error at a budget of 100 transitions. Freeze that choice across test budgets. The random-initialization baseline receives the same source normalization statistics and validation tuning as the learned methods.

## Measurements

For each query episode, start rollouts at intervals of 20 steps. Use the same eligible starts for all horizons and methods. Supply recorded future actions and recursively predicted states. Evaluate at horizons 1, 5, 10, and 20 without teacher forcing. Normalize state errors by source state standard deviations.

Record one aggregate error per training seed, environment, method, support budget, and horizon. Pilot figures average environments and are descriptive. A single training seed supplies no estimate of training uncertainty. Final statistical analysis must treat training seeds and environment configurations as the sampling units, not individual correlated frames.

## Limitations and next checks

- One domain and one training seed are insufficient for the final study.
- Two validation configurations are a pilot convenience and should be expanded before final evaluation.
- A held-out test grid may become a development set if repeatedly used to revise methods. Freeze a new final test grid before the main study.
- Longer training, broader collection coverage, and a context-based baseline are planned checks.
- State prediction does not by itself establish control improvement.
- The first pilot is not a novelty assessment or a GrBAL reproduction.

