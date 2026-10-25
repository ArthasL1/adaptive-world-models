# Frozen-Model Replication: Local Accuracy and Recursive Error

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded experiment and descriptive error decomposition
- Date: 2026-10-24
- Status: three fresh collections completed; no model or adaptation changes
- Evidence: new trajectories on previously inspected physical task configurations
- Execution source: `d25cb64e77790124eec67f002054275ec7b3ba3b`
- Historical reference: `4f6bba9bc354aef751cdd1aca655d4bed48c271b`

## Finding and decision

The previous roughly 20% out-of-range K=20 MAML advantage over ordinary fine-tuning
does not survive this trajectory replication at comparable magnitude. With nine
source tasks, its new H100 mean is only 2.37% lower. With 17 and 25 tasks it is
1.81% and 17.68% higher, respectively. All three allocations have worse MAML p95
and maximum than ordinary fine-tuning in the aggregate. Rankings change across
collections. The earlier result remains valid for its original data; it is not a
robust extrapolation claim.

MAML still improves aggregate true-state one-step accuracy over fine-tuning, and
its in-range single-factor and combination H100 advantages persist in every
trained seed at K=20 and K=100. The failure boundary is conditional: good local
adaptation and in-range gains do not establish stable extrapolative rollouts.

Complete this round as the agreed decision gate. Keep nine tasks as the reference
and stop adding source-task-count variants. The recommended next experiment is
one bounded control on adaptation strength, using existing checkpoints and a
separately specified validation protocol. Compare an unmodified model with a
conservative displacement toward the adapted parameters, for both MAML and
fine-tuning. Select its strength on validation one-step and H100/tail outcomes,
not these test trajectories. This would test whether limiting the update can
retain useful local adaptation while avoiding some long-horizon damage; it is a
hypothesis, not a new method claim. Earlier learning-rate/update and multi-step-loss
studies remain negative or conditional evidence and must be reported alongside it.
If that bounded control has no consistent benefit, close the Cartpole method loop
and move to a predeclared Reacher protocol for external validation. Neither that
control nor Reacher was implemented or evaluated in this round.

## Frozen design and independent collection

The [committed plan](cartpole_replication_plan.md) fixes all 18 selected learned
checkpoints: three source allocations, three trained seeds, MAML and pooled
pretraining. Source data, normalization, model architecture, training losses,
checkpoint choices, and adaptation (learning rate 0.1, 20 updates) are unchanged.
Frozen MAML and frozen pooled models provide the two zero-update controls.

Each of three new collections contains the same 28 physical tasks: eight
single-factor, twelve combinations, and eight out-of-range configurations. Each
task has four support-pool and eight disjoint query episodes of 100 transitions.
All three batches and all historical episode streams are disjoint. Collection
seeds are 410100101, 420100101, and 430100101. Identical nested K=20/100 supports
and identical queries are supplied to every method, source allocation, and model
seed. There is no training, checkpoint selection, or adaptation tuning here.

The total new interaction cost is **100,800 transitions**, including 33,600
candidate support transitions and 67,200 query transitions. A K-shot update sees
only K selected transitions from a 400-transition candidate pool. This is a
K-label adaptation budget, not a claim that the whole collection costs K steps;
the reset access and candidate-pool cost are explicit.

Primary results pair support batch b with query batch b. All nine support/query
crossings are also evaluated to separate observed support sensitivity from query
variation. They share data and are not nine independent replications. There are
6,048 primary and 18,144 total case records. A case is one allocation, model seed,
task, K, method, and support/query pairing, averaged over eight query episodes.

## Metrics and aggregation

All horizons start from the same eight query initial states. Recursive prediction
uses recorded actions and its own previous state; only the separate one-step
diagnostic receives the actual preceding state. No intermediate query label
enters adaptation or recursive rollout.

- State NMSE is squared prediction error divided componentwise by the original
  source state variance, then averaged across five components.
- Teacher NMSE averages true-state one-step errors over all 100 query times.
- H100 is the normalized error at step 100, not a sum of errors.
- AUC/100 averages recursive endpoint error over all 100 steps.
- p95/max pool episode H100 errors within a seed, collection, and task group.
  For the out-of-range group, each tail cell contains 8 tasks x 8 episodes = 64
  outcomes. First average the three collection cells within a trained seed,
  then report the mean and sample SD across three trained seeds.

Thus the maximum column below is an average of cell maxima, not the largest
individual outcome. SD is model-seed dispersion conditional on these collections,
not a confidence interval. The old study pooled three support sets against one
query pool before calculating tails (192 outcomes per seed). Its tail values and
the new 64-outcome cell tails do not have identical aggregation. An auxiliary
`pooled_seed_summary.csv` preserves the alternative all-collection pooling; the
primary definition was fixed before collection.

## Primary out-of-range K=20 results

Teacher values are multiplied by 1,000 for readability. H100 and both tails are
mean +/- sample SD across three trained seeds, after averaging collections.

| Source tasks | Method | Teacher NMSE x 1,000 | H100 | p95 | Mean cell maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| 9 | Frozen MAML | 0.8954 | 1.6049 +/- 0.5800 | 5.7126 +/- 2.1797 | 9.3340 +/- 2.4927 |
| 9 | Adapted MAML | 0.5270 | 1.2055 +/- 0.1179 | 5.1601 +/- 0.6526 | 13.0443 +/- 1.9781 |
| 9 | Frozen pooled | 0.8737 | 1.1662 +/- 0.0355 | 3.5731 +/- 0.0626 | 7.2780 +/- 0.3204 |
| 9 | Ordinary fine-tuning | 0.6010 | 1.2348 +/- 0.0477 | 4.4464 +/- 0.2818 | 9.8096 +/- 0.4554 |
| 17 | Frozen MAML | 0.9095 | 1.4445 +/- 0.5392 | 4.0673 +/- 0.9763 | 7.1384 +/- 2.5624 |
| 17 | Adapted MAML | 0.5520 | 1.2869 +/- 0.1956 | 5.0161 +/- 1.0880 | 14.5943 +/- 1.2086 |
| 17 | Frozen pooled | 0.8734 | 1.1711 +/- 0.0318 | 3.6254 +/- 0.0611 | 7.1874 +/- 0.2372 |
| 17 | Ordinary fine-tuning | 0.6074 | 1.2640 +/- 0.0501 | 4.7584 +/- 0.2974 | 9.7853 +/- 0.5925 |
| 25 | Frozen MAML | 0.9529 | 1.6585 +/- 0.3733 | 4.4853 +/- 0.7619 | 7.0746 +/- 0.7588 |
| 25 | Adapted MAML | 0.5759 | 1.4558 +/- 0.2844 | 5.7212 +/- 1.3110 | 16.6475 +/- 1.4840 |
| 25 | Frozen pooled | 0.8623 | 1.1077 +/- 0.0643 | 3.3911 +/- 0.1236 | 7.0783 +/- 0.8956 |
| 25 | Ordinary fine-tuning | 0.6295 | 1.2371 +/- 0.0715 | 4.6235 +/- 0.4097 | 10.1903 +/- 0.2022 |

MAML beats fine-tuning on the seed-averaged H100 mean in 2/3, 2/3, and 0/3 seeds
for 9/17/25 tasks. The 17-task aggregate can be worse despite winning in two seeds
because the loss in the remaining seed is larger. These counts are descriptive.

Relative to its own frozen initialization, MAML improves the aggregate H100 mean
in each allocation while increasing the maximum. Ordinary fine-tuning improves
teacher error but worsens aggregate H100 compared with frozen pooled models in
all three allocations. Adapted MAML also has a higher out-of-range H100 mean than
the corresponding frozen pooled baseline in every allocation. A comparison only
against adapted fine-tuning would therefore miss a competitive zero-update control.

## Collection dependence

Each cell below is the mean across three trained seeds on one fresh paired
support/query collection. Collections are independent trajectory batches, not
new physical task draws.

| Collection | MAML 9 | MAML 17 | MAML 25 | Fine-tuning 9 | Fine-tuning 17 | Fine-tuning 25 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.3686 | 1.1371 | 1.2893 | 1.1665 | 1.2001 | 1.2058 |
| 2 | 1.1146 | 1.3765 | 1.5303 | 1.2810 | 1.3338 | 1.2693 |
| 3 | 1.1333 | 1.3472 | 1.5479 | 1.2569 | 1.2582 | 1.2362 |

The 17-task MAML model has the lowest allocation mean in collection 1, whereas
nine tasks have the lowest mean in collections 2 and 3. Nine-task MAML beats
fine-tuning in collections 2 and 3 but loses in collection 1. The corresponding
17-task comparison reverses direction. Twenty-five-task MAML loses to its
fine-tuning comparator in every collection mean. This supports retaining the
nine-task reference, but not a universal claim that nine tasks dominate seventeen.

![Collection replication](../../results/cartpole_replication_v1/collection_replication.png)

## K=100 and in-range boundaries

| Source tasks | MAML H100 | Fine-tuning H100 | MAML p95 | Fine-tuning p95 | MAML mean maximum | Fine-tuning mean maximum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | 0.7399 | 0.7515 | 3.4992 | 2.8173 | 9.0023 | 7.0212 |
| 17 | 0.7511 | 0.7688 | 2.9765 | 2.9194 | 9.2594 | 6.9435 |
| 25 | 0.9591 | 0.7410 | 3.9581 | 2.7682 | 14.9654 | 6.9865 |

Increasing K improves these out-of-range aggregate means for both methods in all
allocations. It does not remove MAML's worse aggregate tails. MAML mean advantages
are only 1.54% and 2.30% for nine and seventeen tasks, while twenty-five tasks are
29.43% worse. Two of three seed means favor MAML for the first two allocations;
none favor it for twenty-five.

| Source tasks | Single-factor K=20 MAML / FT | Combination K=20 MAML / FT | Single-factor K=100 MAML / FT | Combination K=100 MAML / FT |
| --- | ---: | ---: | ---: | ---: |
| 9 | 0.3549 / 0.4603 | 0.3126 / 0.3534 | 0.2590 / 0.3647 | 0.1966 / 0.3136 |
| 17 | 0.3524 / 0.4734 | 0.2396 / 0.3581 | 0.2540 / 0.3706 | 0.1768 / 0.3166 |
| 25 | 0.3417 / 0.4586 | 0.2644 / 0.3514 | 0.2426 / 0.3584 | 0.2107 / 0.3025 |

Every in-range comparison in this table favors MAML in every trained seed after
averaging collections. This is a useful application boundary alongside the sine
positive control; it does not establish performance on a new robot or a control policy.

## Error accumulation and adaptation tradeoffs

For the source-normalized state error at time t, let L be the one-step prediction
error with the true preceding state and P be the difference between predictions
from recursive and true inputs. The identity is:

```
total = L + P
mean(total^2) = mean(L^2) + mean(P^2) + 2 * mean(L * P)
```

The signed interaction is retained; it can be negative. P measures the model's
response to its own state deviation. It is not an independently identified cause
or a causal fraction of the final error. Large P is partly inherent in this
identity when recursive error is much larger than teacher error.

| Source tasks | Adapted method | H10 | AUC/100 | H100 local term | H100 propagated-input term | H100 signed interaction | H100 total |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9 | MAML | 0.01492 | 0.35603 | 0.002067 | 1.187224 | 0.016191 | 1.205482 |
| 9 | Fine-tuning | 0.01634 | 0.38552 | 0.002105 | 1.219927 | 0.012776 | 1.234808 |
| 17 | MAML | 0.01457 | 0.36811 | 0.002128 | 1.267267 | 0.017539 | 1.286934 |
| 17 | Fine-tuning | 0.01662 | 0.39473 | 0.002118 | 1.248995 | 0.012932 | 1.264044 |
| 25 | MAML | 0.01490 | 0.41232 | 0.002191 | 1.433200 | 0.020415 | 1.455806 |
| 25 | Fine-tuning | 0.01616 | 0.38237 | 0.002163 | 1.221924 | 0.013025 | 1.237113 |

The table concerns out-of-range K=20. MAML has lower H10 in all allocations, yet
the 17/25-task H100 means are worse than fine-tuning. The 17-task trajectory-average
error still favors MAML, so its H100 loss should not be described as worse accuracy
at every horizon. Likewise, average teacher error over the whole trajectory differs
from the local term at the final time.

For each method/allocation, teacher error improves after adaptation in 69 of 72
seed/collection/out-of-range-task cases. Among those locally improved cases,
H100 worsens or ties in 15/16/16 cases for MAML and 27/25/26 for fine-tuning
(9/17/25 tasks). These are dependent case counts, each averaged over eight query
episodes, not independent trials or a significance test. They show that the
local-versus-recursive discrepancy also occurs within matched cases, rather
than existing only in group averages.

![One-step and recursive curves](../../results/cartpole_replication_v1/error_accumulation.png)

State-component error curves and predicted cosine/sine circle defects are archived
without changing the representation. The endpoint circle defect for adapted MAML
is about 0.20 in all three allocations despite different H100 errors. These
observations do not identify a geometric constraint violation as the cause or
justify projecting predictions without a controlled experiment.

## Crossed support/query sensitivity

For each fixed task/model/K, form its 3 x 3 matrix of H100 errors. Decompose the
centered matrix into row (support), column (query), and residual interaction
effects. Their mean squares sum to the total finite-matrix mean square. Average
those components over tasks and trained seeds before computing the percentages
below. No extra trajectories or model updates beyond the fixed adaptation are used.

| Source tasks | Method | Support share | Query share | Interaction share |
| --- | --- | ---: | ---: | ---: |
| 9 | MAML | 61.98% | 24.81% | 13.22% |
| 9 | Fine-tuning | 38.76% | 43.75% | 17.49% |
| 17 | MAML | 74.87% | 16.62% | 8.51% |
| 17 | Fine-tuning | 41.27% | 41.61% | 17.12% |
| 25 | MAML | 82.71% | 11.53% | 5.76% |
| 25 | Fine-tuning | 40.34% | 41.95% | 17.70% |

These out-of-range K=20 values indicate stronger support-conditioned sensitivity
for MAML on the observed grid. They are not estimates of population variance,
causal attribution percentages, or evidence that support coverage alone explains
the behavior. The support effect includes the newly collected pool and its sampled
K-transition subset. Three observed batches are too few to characterize rare tails.
Frozen models have exactly zero support effects, confirming the intended negative
control. All matrices and unnormalized mean squares are archived.

An illustrative adverse case was selected after inspecting the outcomes: the
25-task MAML model, training seed 1, K=20, `dt_ood_02` (gain 1.8875, damping 0.05),
query collection 2. Holding those queries fixed, its H100 mean is 4.2652, 12.7522,
or 1.0087 under support collections 1, 2, or 3. With support collection 2, teacher
NMSE improves from 0.0016162 before adaptation to 0.0015249, while H100 increases
from 2.7473 to 12.7522. The largest individual primary MAML K=20 episode error is
29.5128 in this case. It illustrates the measured discrepancy, but is an extreme
selected example rather than an estimate of typical performance or a new causal test.

## Verification, costs, and artifacts

- The full scientific suite passed 66 tests before execution; all five replication
  tests were rerun on the final runner and passed. Ruff passed.
- A bounded two-collection smoke exercised crossed evaluation, both budgets, and
  both frozen controls before committing the execution source.
- The full run took 310.313 seconds on CPU with one PyTorch thread; collection
  accounted for 54.719 seconds. Analysis and publication time are additional.
- Checkpoint files, state dictionaries, source normalization, execution code, and
  data hashes are unchanged. The historical seals were not weakened or replaced.
- All 18,144 cases and 14,515,200 episode-step outputs were verified against raw
  traces; no nonfinite trace entry occurred. The maximum scaled decomposition
  residual is 3.453e-7. At step one, local and recursive errors match exactly.
- All 1,512 frozen-control groups are invariant to support collection and K.
- Every archived checksum, nine lossless compressed case files, and nine curve
  partitions were independently checked. All 1,008 aggregate means and sample
  SDs were independently recomputed from case/episode records.
- Both figures were visually inspected. Local raw datasets and nine full-trace
  NPZ files remain outside Git; their hashes and compact results are versioned.

The [result directory](../../results/cartpole_replication_v1) includes protocol and
provenance, dependency versions, all case summaries, per-episode H100/teacher/AUC
outcomes, all aggregate time/component curves, seed and collection tables, paired
contrasts, tradeoff categories, crossed sensitivities, figures, and integrity hashes.
`summary.csv` is the primary mean/SD table; `seed_collection_summary.csv` exposes
all nine seed/collection cells. `pooled_seed_summary.csv` is an auxiliary tail
aggregation and must not silently replace the primary table.

Reanalyze existing local outputs into a new directory:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_replication.py --run outputs/cartpole_replication_v1 --output results/cartpole_replication_reanalysis_v2
```

Full deterministic recollection should use the recorded execution commit and
original local source checkpoints/data in a separate checkout. The historical
seed audit intentionally rejects streams already present in the populated
workspace. Merely changing an output path is not a fresh independent collection;
a new experiment needs a new protocol and disjoint seeds.

## Interpretation audit

| Risk | Treatment and remaining limitation |
| --- | --- |
| Simpson's paradox | Report task groups, individual seed/collection cells, and local/recursive outcomes separately; aggregate and majority-seed signs can differ. |
| Ecological inference | Matched-case tradeoffs complement group means; no claim that every task or episode follows the mean. |
| Berkson/selection bias | All planned tasks, methods, batches, and adverse finite outcomes are retained; the inspected task grid is a limited selection. |
| Collider conditioning | The primary table does not filter on adaptation success; locally improved subsets are labeled descriptive diagnostics. |
| Base-rate neglect | State denominators and tail population sizes; zero nonfinite values does not imply absence of severe finite failures. |
| Regression to the mean | Fresh collections follow a favorable prior dataset; the changed ranking is not attributed to model improvement. |
| Survivorship bias | No bad seed, batch, or episode was dropped. |
| Look-elsewhere effects | K=20 out-of-range H100/tails remain primary; in-range/K=100 successes do not replace it. |
| Forking paths | Freeze checkpoints and adaptation before collection; later decisions require a new protocol and independent final evaluation. |
| Correlation versus causation | Algebraic decomposition and finite-grid support effects are descriptive; no uniquely identified neural failure mechanism. |
| Reverse causality | No causal direction is inferred from associations among state drift, circle defect, and error. |

This is a fixed-task trajectory replication, not a new untouched-task benchmark,
a significance result, a control-performance test, or proof of a novel algorithm.
The course project can report conditional few-shot benefits and their failure
boundary while preserving the earlier positive and negative evidence.
