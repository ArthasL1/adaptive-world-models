# Fixed-Data Task Diversity: Independent Test Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded controlled experiment and descriptive analysis
- Origin Date: 2026-10-21
- Verification Status: all training and test stages complete; 54 tests passed; selection committed before independent test collection; two figures inspected
- Version Label: cartpole_diversity_v1

## Main conclusion

Increasing the source allocation from nine to 25 physical tasks at a fixed 10,800-transition budget did not improve the primary outcome: exact MAML on out-of-range tasks with K=20 support transitions. H100 mean increases 7.19% and p95 increases 11.92%; every training seed agrees on both directions. The seed-wise maximum decreases 3.12%, also in every seed. This is a mixed tail result with worse typical and upper-tail error, not a general stability improvement.

MAML itself retains a useful adaptation advantage in this test. In both allocations, its K=20 out-of-range H100 is lower than corresponding ordinary fine-tuning in every seed. The negative diversity result does not negate the sine positive control or establish that MAML cannot learn from small supports.

## Controls and scope

The [fixed plan](cartpole_diversity_plan.md) and [configuration](../../configs/cartpole_diversity.json) were committed before full training. Both conditions use the same 4,933-parameter residual 64-64 Tanh MLP, normalized single-step delta objective, 1,500 Adam updates, meta-batch four, and exact second-order MAML with 100 source support points, 64 query points, and 20 inner steps at 0.1. Target MAML/fine-tuning retain 20 steps at 0.1 for K=20/100/200. No test-driven retuning was performed.

Both source datasets have 10,800 transitions, split equally between source support and query, with 216 fifty-step episodes. Source mass is fixed at 1/9 nominal, 4/9 gain changes, and 4/9 damping changes. Dense tasks stay on the original single-factor axes and keep the same parameter ranges and means; no joint-factor source task or wider range is added. The nominal task retains 1,200 transitions. Each other original anchor has 1,200 transitions in tasks9; in tasks25 each parent stratum is split among three tasks with 400 transitions each.

All 10,800 source action transitions and corresponding episode initial states are exactly paired by slot. Normalization is fitted once to 4,400 common source transitions already included in both budgets. All twelve checkpoints have matching initialization hashes within training seed, the same normalization hash, and matching parent/child task-schedule digests. Actual transition digests differ as intended. MAML draws 984,000 transitions / 384,000 outer query terms per arm and seed; pooled training draws 576,000 direct loss examples. Budgets match across allocations within each method, not between MAML and pooled training.

This is a newly trained matched nine-task baseline. Compared with historical experiments, both current arms use shorter source episodes, an equal source support/query partition, and common-subset normalization. Target episodes still have 100 transitions. Absolute errors from earlier reports cannot be treated as directly comparable improvements or regressions under an otherwise unchanged protocol.

Fourteen fresh validation and 28 fresh test parameter pairs were used. Each target has three independent four-episode support pools and eight fixed query episodes. Nested support sets and queries are identical across arms, methods, and training seeds. Checkpoints are selected using balanced in-range H10 at K=100, every 50 iterations, with the same 40 rollout starts as the earlier protocol. The selected models and all source/validation inputs were sealed and committed before collecting test data.

## Primary result: out-of-range MAML, K=20

Values are means +/- sample SD across three training seeds. A seed-wise H100 mean/p95/maximum pools eight tasks, three support pools, and eight query episodes. Shared queries and supports are not independent trained replications. H100 is endpoint error, not mean error across the full trajectory. Lower is better.

| Metric | 9 tasks | 25 tasks | Relative change | Seeds improved |
| --- | ---: | ---: | ---: | ---: |
| H100 mean | 1.082735 +/- 0.103883 | 1.160571 +/- 0.088643 | +7.19% | 0/3 |
| Episode p95 | 4.971388 +/- 0.020677 | 5.564196 +/- 0.221934 | +11.92% | 0/3 |
| Episode maximum | 10.957445 +/- 1.609634 | 10.615980 +/- 1.463041 | -3.12% | 3/3 |

The fraction of endpoint errors above one rises from 27.95% to 28.99% on average, although that direction differs across seeds. No H100 outcome is nonfinite. The primary failure is not simply one huge divergent result: the p95 increase is consistent in all three seeds while each seed's maximum decreases.

![Primary paired seed results](../../results/cartpole_diversity_v1/primary_paired_seeds.png)

## Other support budgets and shift types

The following table summarizes MAML's 25-task versus nine-task relative changes. Negative is better. These are secondary descriptive comparisons, not a search for an alternative primary endpoint.

| Shift | K | H100 mean change | p95 change | Maximum change | Mean-improving seeds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single factor | 20 | -8.13% | +0.72% | -15.08% | 2/3 |
| Single factor | 100 | +4.21% | +22.24% | -0.32% | 1/3 |
| Single factor | 200 | +1.28% | +0.19% | +7.91% | 1/3 |
| Combination | 20 | +2.15% | +0.02% | +6.51% | 1/3 |
| Combination | 100 | +13.76% | +1.19% | +12.41% | 0/3 |
| Combination | 200 | +13.85% | +8.35% | +5.95% | 0/3 |
| Out of range | 20 | +7.19% | +11.92% | -3.12% | 0/3 |
| Out of range | 100 | +6.32% | -12.20% | +26.63% | 1/3 |
| Out of range | 200 | +10.07% | -0.31% | +8.18% | 0/3 |

At K=100 out of range, p95 improves by 12.2% but the maximum grows by 26.6% and the mean grows by 6.3%. At K=200, p95 is nearly unchanged while the mean grows 10.1%. Single-factor K=20 mean improves by 8.1%, but only two seeds agree and p95 does not improve in the aggregate. The study therefore does not support either a universal benefit or a universal harm from denser task allocation.

For combination K=20, H10 improves 8.0% in every seed while H100 mean worsens 2.1%. This is another example of short-rollout gains failing to establish long-rollout gains. At K=100/200, combination H100 worsens by about 13.8% in all seeds.

![Full budget and tail comparison](../../results/cartpole_diversity_v1/diversity_comparison.png)

## Ordinary fine-tuning and frozen controls

K=20 out-of-range H100, using identical supports and queries:

| Method | 9 tasks | 25 tasks |
| --- | ---: | ---: |
| MAML adapted | 1.082735 +/- 0.103883 | 1.160571 +/- 0.088643 |
| MAML frozen | 1.536102 +/- 0.518940 | 1.649143 +/- 0.380254 |
| Ordinary fine-tuning | 1.366268 +/- 0.109994 | 1.380482 +/- 0.070754 |
| Pooled frozen | 1.286474 +/- 0.029726 | 1.236415 +/- 0.033053 |

Adapted MAML is 20.75% below ordinary fine-tuning in tasks9 and 15.93% below it in tasks25; all three seeds agree in each arm. Adaptation lowers the MAML mean relative to its own frozen checkpoint in both arms. Ordinary fine-tuning increases its model's mean relative to the frozen pooled predictor at this small support budget. These findings are specific to the fixed rate/update settings; they do not establish optimality over all possible tuning choices.

The 25-task MAML deficit is already visible in its frozen mean (1.6491 versus 1.5361). This does not prove that poor frozen prediction causes poor adaptation: MAML optimizes post-update performance, and the initialization and update path interact. Ordinary fine-tuning changes comparatively little between source allocations on out-of-range means (approximately +1.04%, +0.80%, -0.04% at K=20/100/200), but its maximum errors also remain substantial.

The largest H100 outcome anywhere in the experiment is 23.4920 for 25-task ordinary fine-tuning, seed 2, K=100, pool 2, query episode 0, at gain 1.5875 / damping 0.05. It is retained in the full records.

## Matched support pools and task-level failures

The primary MAML mean worsens in each independent support pool when averaged over seeds and tasks: pool 0, 1.42735 to 1.53785; pool 1, 0.98612 to 1.06203; pool 2, 0.83473 to 0.88184. The pools still vary substantially, and they share the same query episodes.

Task-level mean changes below average all matched seeds, support pools, and query episodes. Physical parameters are used only for post-hoc description, never learner inputs.

| Gain | Added damping | H100 difference, 25 minus 9 |
| ---: | ---: | ---: |
| 0.4375 | 0.0500 | +0.017407 |
| 1.5875 | 0.0500 | +0.119796 |
| 1.8875 | 0.0500 | +0.005122 |
| 1.0000 | 0.2875 | +0.054756 |
| 1.0000 | 0.4375 | +0.095207 |
| 0.4375 | 0.2875 | -0.155010 |
| 1.5875 | 0.2875 | +0.036574 |
| 1.8875 | 0.4375 | +0.448836 |

Seven of eight task means worsen. The largest deterioration is the joint high-gain/high-damping shift; the joint low-gain/high-damping task improves. Support dependence remains visible even for a fixed query: for seed 0 at gain 1.5875 / damping 0.05, query episode 0, the change is -3.2872 with support pool 0 but +5.4263 with pool 2. These are descriptive paired examples, not causal evidence of a particular coverage mechanism. All 576 primary paired episode records are archived.

## What this experiment isolates, and what it does not

The result rejects the practical prediction that this particular denser source allocation would improve small-support extrapolation at the fixed data/update budget. It does not establish that more source tasks are inherently harmful. Increasing task count also reduces data per non-nominal task from 1,200 to 400 and redistributes mass from anchor values to nearby values.

Ranges and first moments match, but gain variance decreases from 0.044444 to 0.039081 and damping variance from 0.002978 to 0.002719. Each exact non-nominal boundary anchor receives one third of its previous source mass. The mixture is denser yet more concentrated. Boundary exposure, within-task data density, and optimization difficulty therefore remain plausible explanations, not proven causes.

The dense MAML checkpoints were selected later (1350/1450/1500 iterations versus 1050/1200/1150 for nine tasks), and all have worse in-range validation H10. This is compatible with a different learning trajectory, but does not demonstrate that extra optimization would fix the problem. The training budget was deliberately not increased after seeing results.

Three training seeds share one paired source collection and one target task grid. They do not quantify source-data collection uncertainty or arbitrary environment generalization. The experiment uses stationary, fully observed simulator changes and a custom reset distribution; it does not establish abrupt-change adaptation, visual modeling, or better control performance. K counts support transitions supplied to the learner, not the total interactions used to collect the evaluation pools.

## Next controlled question

Keep the nine-task arm as the stronger primary reference under this budget. A useful next diagnostic is a 17-task allocation that preserves all data at the nominal task and four boundary anchors, while splitting only the four interior anchor strata into three tasks each. It can reuse the existing paired episode bank, the same 10,800-transition total, normalization, source update budget, and unchanged model/adaptation settings. This would test interior densification while preserving boundary mass and would be reported as a new predeclared diagnostic, not retroactively as part of this sealed comparison.

The 17-task arm has not been trained. If it informs method selection, an additional untouched final evaluation is needed; the present test tasks now become development evidence. A source-collection replication would further test whether the current effects survive another paired episode bank. Neither proposal should be presented as an established explanation or guaranteed improvement.

## Verification, cost, and artifacts

- All 54 tests passed, including nine new diversity checks. Ruff passes. The validation-only smoke exercised both allocations, both training methods, and all evaluation paths; upstream dm-control/NumPy deprecation warnings did not fail tests.
- Source action/initial-state pairing, shared normalization, initial weights, parent/child schedules, 10,800 unique transitions per arm, and equal method-specific loss/draw counts were verified. Selected checkpoints and source/validation file hashes remain sealed.
- Audited 15,120 validation records, 6,048 test records, and 48,384 endpoint outcomes; recomputed all H100 means. All 336 frozen seed/task/arm/method cases are exactly invariant across support pools and budgets. No nonfinite H100 outcomes; every unfavorable outcome is preserved. Both figures were visually inspected.
- Full source collection/training/validation took 600.422 seconds on CPU. Test collection/evaluation took 90.891 seconds. MAML training/selection loops took 83.03-88.42 seconds per nine-task seed and 81.00-81.78 seconds per 25-task seed; pooled loops took 11.75-13.34 and 11.16-11.20 seconds. Matched updates do not guarantee identical wall-clock costs.
- Training source commit: `37042521c7702935faf7d436af882dd253715b05`.
- Selection committed before test collection: `7b1546f531d628f437b8477c4d5c2ab043ba1bc9`.
- [Selection archive](../../results/cartpole_diversity_selection_v1) contains all checkpoint metadata/logs, source distributions, task exposure counts, compressed validation records, manifests, hashes, and seal.
- [Result archive](../../results/cartpole_diversity_v1) contains complete compressed test records, seed/shift/budget summaries, paired contrasts, support-pool summaries, primary task/episode comparisons, manifests, provenance, hashes, and figures. JSON text uses LF line endings; original byte hashes are retained separately. Gzip CSV payloads preserve the exact original bytes.
- Raw trajectories and weights remain local under ignored `data/cartpole_diversity_v1` and `outputs/cartpole_diversity_v1`. Historical model weights were verified unchanged.

```powershell
.\.venv\Scripts\python.exe scripts/analyze_diversity.py test --output results/cartpole_diversity_reanalysis
```

Use a new output path. Reanalysis verifies the retained checkpoint/input/code seal. Full execution commands and source allocation details are in the fixed plan. No significance or universal stability claim is made from three training seeds.
