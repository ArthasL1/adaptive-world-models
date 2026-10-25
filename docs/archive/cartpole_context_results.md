# Learned Support Context: Independent Test Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded experiment and descriptive analysis
- Origin Date: 2026-10-21
- Verification Status: all stages completed; 45 correctness tests passed; selection sealed before independent test collection; three figures inspected
- Version Label: cartpole_context_v1

## Main finding

The small learned support-context baseline does not establish a general advantage over its independently trained no-context control. It improves out-of-range mean H100 error at K=100/200 but worsens single-factor error in every seed and budget. Destroying the support input/delta pairing changes group means very little at K=100. This does not establish that the latent code identifies physical parameters.

Exact MAML remains useful under specific support regimes: it outperforms ordinary fine-tuning in all three seeds on single-factor and combination group means at every budget, and out of range at K=100/200. The opposite result holds out of range at K=20: all three seeds favor fine-tuning, and MAML mean H100 is 19.3% higher. Larger support also does not guarantee better tails: out-of-range MAML p95 rises from 2.2421 at K=100 to 3.2406 at K=200.

## What was fixed

The [pre-execution plan](cartpole_context_plan.md) and [configuration](../../configs/cartpole_context.json) define the model, all task pairs, and controls. Both new models use the same nine source environments, normalization, source-transition stream, optimizer rate, 1,500 updates, and single-step query loss. The new decoder has 5,061 parameters and the encoder/context head 1,506, for 6,567 stored parameters versus 4,933 in the historical dynamics MLP. In the no-context control the encoder is inactive; the two context input columns also receive no learning signal.

Historical MAML and pooled checkpoints are unchanged, with 20 support-gradient updates at rate 0.1. The new models select checkpoints using 14 fresh validation tasks, three independent support pools, and equal weights for single-factor and combination H10. Historical checkpoints were selected under their original validation protocol. Thus comparisons with MAML are application references with different architecture, source optimization, and checkpoint selection; the cleanest conditioning ablation is context versus no-context under the new matched training protocol.

Twenty-eight fresh test parameter pairs were collected only after the selection archive was committed. Each task has three disjoint four-episode support pools and eight fixed query episodes. Budgets are nested K=20/100/200. Supports and queries are shared across all eight methods and three training seeds. No true physical parameters enter a learner. This is a custom stratified-reset DMC study, not an official benchmark score.

## H100 at 100 support transitions

Mean +/- sample SD across three trained seeds; first average over all environments and the three support pools within a shift type. H100 is the error at the hundredth predicted state. Lower is better. These are descriptive results, not significance tests.

| Shift | MAML | Fine-tuning | Learned context | No-context training |
| --- | ---: | ---: | ---: | ---: |
| Single factor | 0.096749 +/- 0.016853 | 0.176284 +/- 0.019510 | 0.291265 +/- 0.024913 | 0.259208 +/- 0.022182 |
| Combination | 0.235604 +/- 0.025565 | 0.273084 +/- 0.007307 | 0.318457 +/- 0.019753 | 0.325147 +/- 0.007841 |
| Out of range | 0.531086 +/- 0.016431 | 0.624966 +/- 0.021859 | 0.708933 +/- 0.028660 | 0.777066 +/- 0.034844 |

At K=100, MAML lowers H100 relative to fine-tuning by 45.1%, 13.7%, and 15.0% in the three groups; every seed agrees. Against no-context training, the context model is 12.4% worse on single-factor shifts, 2.1% better on combinations, and 8.8% better out of range. The combination benefit occurs in only two of three seeds, while the out-of-range benefit occurs in all three. This is a conditional positive result for the context model, not a general replacement for gradient adaptation.

![Primary prediction results](../../results/cartpole_context_v1/prediction_comparison.png)

## Budget dependence and the MAML failure boundary

Relative change is MAML / fine-tuning - 1, computed from the group mean. Negative means MAML is better. Seed wins count the three separate seed-wise group comparisons, not individual trajectories.

| Shift | K | MAML H100 | Fine-tuning H100 | Relative change | MAML seed wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single factor | 20 | 0.182353 | 0.248343 | -26.6% | 3/3 |
| Single factor | 100 | 0.096749 | 0.176284 | -45.1% | 3/3 |
| Single factor | 200 | 0.084775 | 0.157418 | -46.1% | 3/3 |
| Combination | 20 | 0.334224 | 0.411350 | -18.7% | 3/3 |
| Combination | 100 | 0.235604 | 0.273084 | -13.7% | 3/3 |
| Combination | 200 | 0.211899 | 0.260529 | -18.7% | 3/3 |
| Out of range | 20 | 0.823291 | 0.689866 | +19.3% | 0/3 |
| Out of range | 100 | 0.531086 | 0.624966 | -15.0% | 3/3 |
| Out of range | 200 | 0.535683 | 0.600486 | -10.8% | 3/3 |

Increasing MAML support from 20 to 100 improves every group mean in this test. From 100 to 200, single-factor and combination means improve again, while the out-of-range mean increases slightly from 0.531086 to 0.535683. The earlier observation that more samples can hurt is therefore conditional on shift and support realization, not a universal inverse sample-size trend. These are different fresh tasks and queries from the preceding diagnosis; cross-study changes cannot be attributed solely to a model improvement.

## Tail behavior

The table gives the mean of the three seed-wise p95 or maximum values, pooling task/support-pool/query-episode outcomes within each seed. Shared query trajectories and duplicated frozen predictions are not independent observations.

| Shift | Method | K=100 p95 | K=100 maximum |
| --- | --- | ---: | ---: |
| Single factor | MAML | 0.488326 | 2.671514 |
| Single factor | Fine-tuning | 1.005628 | 4.395953 |
| Single factor | Learned context | 1.284731 | 2.014141 |
| Single factor | No-context training | 1.192239 | 1.946650 |
| Combination | MAML | 1.323283 | 4.087677 |
| Combination | Fine-tuning | 1.512563 | 5.538537 |
| Combination | Learned context | 1.486428 | 2.656956 |
| Combination | No-context training | 1.658724 | 2.397550 |
| Out of range | MAML | 2.242088 | 8.872103 |
| Out of range | Fine-tuning | 2.744115 | 9.971769 |
| Out of range | Learned context | 2.336261 | 3.863908 |
| Out of range | No-context training | 2.546597 | 3.552882 |

MAML has lower K=100 p95 and maxima than fine-tuning in all three aggregate groups. However, its maxima exceed those of the context/no-context models despite much lower means. The latter models make more frequent moderate errors: for out-of-range K=100, the fraction of endpoint errors above one is 11.46% for MAML, 16.49% for fine-tuning, 21.70% for context, and 23.96% for no-context. Smaller maximum error alone would give an incomplete ranking.

The overall largest recorded endpoint error is 23.7598 for MAML, seed 1, K=20, support pool 2, query episode 5, on gain 1.575 / damping 0.275. All values remain in the archive; no H100 outcome is nonfinite. Out-of-range K=20 MAML p95 is 4.7904 versus fine-tuning 2.9069. At K=200, MAML p95 is 3.2406 versus 2.9413 even though its mean is lower. There is no general long-rollout stability claim.

![Tail comparison](../../results/cartpole_context_v1/tail_comparison.png)

## Does the context use paired dynamics information?

These controls use the same trained context checkpoint. Zero context at inference is distinct from a model trained without context.

| Shift | Correct context H100 | Shuffled-delta context H100 | Zero context H100 |
| --- | ---: | ---: | ---: |
| Single factor | 0.291265 +/- 0.024913 | 0.290083 +/- 0.015578 | 1.187442 +/- 0.059613 |
| Combination | 0.318457 +/- 0.019753 | 0.317103 +/- 0.018796 | 1.347116 +/- 0.092937 |
| Out of range | 0.708933 +/- 0.028660 | 0.705415 +/- 0.014145 | 1.849838 +/- 0.018218 |

At K=100, shuffled deltas change H100 means by only -0.41%, -0.43%, and -0.50%. At K=20 the changes are larger but still mixed (+3.69%, -2.59%, +0.86%). The corruption disrupts correspondence between an input and its delta, but preserves both empirical marginals. Marginals can themselves contain environment information, so this does not prove that the encoder ignores all task information.

Zeroing context causes much larger degradation. This shows dependence on the learned context distribution, not successful physical identification: zero may be outside that distribution and may remove a shared decoder offset. The latent codes are not exactly collapsed. At K=100 their centered RMS variation is 0.113/0.129/0.137 across the three seeds, while shuffled-delta changes have RMS 0.042/0.041/0.060. These are descriptive latent diagnostics with arbitrary coordinate scales. A source-centroid control on validation data would be needed to distinguish a shared offset from task-specific conditioning more directly; it was not added post hoc to the sealed test comparison.

![Context diagnostic controls](../../results/cartpole_context_v1/context_controls.png)

## Cost and checks

- Both new training streams match the original MAML source-sampling digest for every seed. Each sees 984,000 source draws, including 384,000 query loss terms. No-context discards support information by design. Historical pooled training used 576,000 direct training examples. Equal sampling is not equal compute or equal effective supervision.
- Each context training run took 7.63-8.83 seconds and each no-context run 7.72-7.81 seconds on CPU, including checkpoint evaluation. Historical MAML loops took 65.45-66.48 seconds and pooled loops 2.88-3.09 seconds; their smaller validation protocol differs, so these are accounting figures rather than a controlled speed benchmark. Full new training/validation including collection took 63.0 seconds; independent collection/evaluation took 145.641 seconds.
- Selected context iterations are 1450/1500/1400; no-context iterations are 1400/1400/1400. Selection was validation-only, with no test-based hyperparameter adjustment.
- All 45 project correctness tests passed. Seven new checks cover encoder gradients, support permutations, disabled-context behavior, source normalization, disjoint pools, nested budgets, validation balancing, and open-loop prediction. The validation-only smoke exercised both models and all eight evaluation methods. Upstream dm-control/NumPy deprecation warnings did not fail tests.
- Audited 6,048 test rows and 48,384 endpoint records, recomputed all H100 means from episode values, and checked uniqueness. For all 252 applicable seed/task/method cases, no-context and frozen predictions are exactly unchanged across support pools and budgets. Source checkpoints and package code match their seals before and after execution.

## Interpretation and next step

The main research question remains when an exact-MAML initialization gives useful few-shot world-model adaptation. The sine positive control already establishes the shared implementation's few-shot capability. This Cartpole study adds conditional application evidence and sharper failure cases; it does not establish a new world-model algorithm or universal extrapolation.

Preserve the simple context baseline and all failures. Do not enlarge or tune it on these test outcomes to manufacture an advantage. The next primary intervention should isolate source-task diversity while retaining exact MAML, the architecture, loss, adaptation rules, and three training seeds. First specify a source-data allocation that controls total collected transitions and training update/draw budgets; changing the number of tasks also changes per-task density and must be reported. Separate diversity from whether joint factor changes appear in source training. Use validation to make choices and reserve new final tasks afterward. A source-only centroid context can be a small validation diagnosis, separate from the main diversity experiment.

A second robot task remains conditional on this protocol distinguishing support variability, task extrapolation, and update instability. Neither the current negative context result nor the positive MAML results justify choosing the next benchmark for a predicted win. All 28 test pairs in this round now become development evidence for any choices informed by this report.

## Artifacts and reproduction

- Training source commit: `246ed4557f4dc4ade69f712584047708540cabb2`.
- Selection committed before test collection: `a2e31f9539810d8bc042d011579bcd8e4dd83df0`.
- [Selection archive](../../results/cartpole_context_selection_v1): checkpoint metadata, logs, validation CSV compressed without loss, manifest, protocol, hashes, and seal.
- [Result archive](../../results/cartpole_context_v1): per-seed/group/budget summaries, support-pool summaries, paired comparisons, latent diagnostics, complete compressed test CSV, manifests, provenance, and figures.
- Raw weights and trajectories remain in ignored local `outputs/cartpole_context_v1` and `data/cartpole_context_v1` directories. They are required to rerun sealed integrity checks. Text manifests are archived with LF line endings; the original byte hash is also recorded. Gzip CSV payloads preserve their exact original bytes.

```powershell
.\.venv\Scripts\python.exe scripts/analyze_context.py --run outputs/cartpole_context_v1 --output results/cartpole_context_reanalysis
```

Use a new output path; analysis refuses overwrites. Full collection/training commands are in the fixed plan. Historical audits reject duplicate collection streams in the same workspace.

## Method references

The set encoder is inspired by [Garnelo et al., Conditional Neural Processes (2018)](https://proceedings.mlr.press/v80/garnelo18a.html); context-conditioned dynamics is motivated by [Lee et al., Context-aware Dynamics Model for Generalization in Model-Based Reinforcement Learning (2020)](https://proceedings.mlr.press/v119/lee20g.html). Our deterministic squared-error residual baseline does not reproduce the probabilistic CNP system or CaDM's complete training/control method.
