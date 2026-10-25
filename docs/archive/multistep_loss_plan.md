# Multi-step Outer Loss Ablation

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: controlled code experiments and descriptive validation
- Origin Date: 2026-10-18
- Verification Status: specified before running or inspecting the new test results
- Version Label: multistep_v4

## Question and fixed conditions

Does a differentiable open-loop source training loss improve 100-step prediction and episode tails after few-shot adaptation? Use the fully aligned v3 setting as the reference, with three training seeds (0, 1, 2) per condition and both exact second-order MAML and pooled pretraining followed by ordinary fine-tuning.

| Condition | Source outer objective | Maximum sequence length |
| --- | --- | ---: |
| single | Original one-step prediction loss | 1 |
| teacher | One-step losses on every valid transition of the same longer fragments | 10 |
| rollout | Open-loop prediction loss averaged over every valid future step | 10 |

The teacher condition controls additional supervision and the changed weighting of source transitions. Comparing teacher with rollout isolates recursive prediction at identical targets, masks, normalization, and weights. Comparing single with rollout measures the practical intervention but also includes greater source-label exposure. We do not call that contrast equal compute or equal target-term exposure. Ten steps is fixed in advance to match the existing checkpoint prediction horizon; no horizon or loss-weight search is conducted on test data.

Keep the dataset, all environment/episode partitions, source-only normalization, model width, initialization, seed streams, 1500 optimizer iterations, four tasks per meta-batch, Adam learning rate 0.001, gradient clipping 5, validation every 50 iterations, and 900-second per-method timeout unchanged. Each MAML task still samples 100 support transitions and 64 outer anchors; pooled training still samples 96 anchors. MAML inner adaptation and all deployment adaptation remain **one-step** losses with the previous learning rates and update counts (MAML/pooled: 0.1 and 20). The outer objective changes for MAML and pooled pretraining together; target fine-tuning is unchanged. This is not a study of multi-step inner adaptation.

## Sampling, loss, and accounting

Preserve every original eligible anchor, including the final nine transitions of each episode. From an anchor, use up to ten consecutive actions and future labels, truncating at the episode end. Never wrap across episodes or the support/query boundary. The single condition uses the original flat transition sampler. Both longer-fragment conditions use the exact same flattened anchor ordering and RNG calls, so all task choices, MAML supports, and first states/actions match across the three conditions. Save a digest of this actual sampled stream for every fit and verify equality afterward. Retain and reproduce the previous fully aligned single-step result.

For rollout, start at the true anchor state and feed each prediction into the next model call. All valid intermediate errors contribute and gradients flow through every predicted state, including the full MAML adaptation graph. The loss is the sum of squared state errors divided by the **same source delta standard deviation as the original loss**, then divided by the number of valid scalar targets. Do not change to state standard deviation, add horizon-dependent weights, project states back onto a manifold, detach predictions, or inject intermediate true states. The teacher control uses identical labels and normalization, but each transition starts from its true state. Padded values are excluded before prediction and loss computation.

Uniform anchors followed by truncated fragments induce unequal transition exposure: later steps can appear in multiple overlapping fragments. This weighting is shared by teacher and rollout, but differs from single. At horizon ten with 100-step episodes, the expected fragment length is 9.55. Record actual outer target terms, original anchor/support draws, training wall time, selected iteration, and final/selected model hashes. Source target terms count repeated labels, not newly collected data or independent samples. The original `source_transition_draws` field counts support draws plus outer anchors; `outer_target_terms` explicitly records the additional supervision. Support labels are reused for twenty inner updates, as before.

## Checkpoint and stability rules

Keep the previous validation-only H10 selector: 100 support transitions, 20 updates at 0.1, query-window eligibility 20, stride 20. Keep all fixed prior-validation deployment choices. Do not select checkpoints by test H100 or tail statistics.

Primary evaluation remains budgets 20/100/200 at horizons 1/5/10/20. The main stability endpoint is budget 100, horizon 100, starting from each of eight disjoint query episodes per environment. Horizons 1/5/10/20/50/100 share these same episode starts and recorded actions. Report environment means within each seed, then mean and sample SD across three seeds, plus paired seed differences and the number of improving seeds. Include frozen MAML and pooled references: a weaker frozen model can make adaptation benefit look larger without improving absolute predictions.

For tails, pool the 64 episode errors within each training seed (and also summarize each shift category), then compute p95, maximum, and count above NMSE 1. Preserve all episode-level errors and nonfinite outcomes. Do not average per-environment quantiles and label them global percentiles. Report worst-environment means and compare both learned methods using the same objective. Mean H100, seed dispersion, and tails must be considered jointly; lower H10 or lower mean H100 alone is insufficient evidence of consistent stability. These are descriptive finite-horizon diagnostics on previously inspected development environments, not control stability guarantees or statistical significance tests. Three optimization seeds leave collection and environment uncertainty unmeasured.

## Execution and reproducibility

Before the full matrix, test horizon-one equivalence, analytic multi-step meta-gradients, absence of teacher forcing in rollout, boundary/mask handling, and identical sampling streams. Run a short source/validation-only smoke fit of all three objectives. Commit code, configurations, and this plan before the full runs. Never overwrite previous runs. Preserve numerical failures without silently retuning the optimizer. Archive compact metrics, logs, episode errors, configuration/provenance, checkpoint metadata, paired contrasts, plots, and analysis verification hashes; keep raw datasets and checkpoint tensors local.

Pre-run check completed: 22 tests passed; lint passed. Ten-iteration source/validation-only fits of all three conditions completed with finite losses and validation scores. Sample-stream digests matched across all three conditions for each method, and teacher/rollout had identical target counts (36,520 pooled; 24,394 MAML). No settings were changed following the smoke check.
