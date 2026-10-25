# Support Identifiability and Independent Collections: Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded execution with descriptive analysis
- Origin Date: 2026-10-21
- Verification Status: completed; selections, data separation, model hashes, historical frozen predictions, and figures verified
- Version Label: cartpole_identification_v1

## Main finding

The support transitions contain enough information to identify gain and damping **when the exact simulator structure is known**. On all 252 development task/pool/budget cases, support-only physical identification converges and recovers the parameters to approximately float32 data precision, including at K=20. The learned predictors remain much less accurate. This weakens a blanket explanation that these particular supports contain no usable dynamics information; it does not establish identifiability for an unrestricted neural model, noisy sensors, unknown physics, or partially observed systems.

With three newly collected support pools, unchanged MAML has lower group-mean H100 error than ordinary fine-tuning and a new ridge residual-head baseline in every trained seed, at all three budgets and in all three development groups. Support-pool effects remain large. A final-layer-only correction does not solve long-horizon instability and has a severe small-support extrapolation failure. The evidence motivates a learned low-dimensional context model, while preserving MAML as the primary comparator.

## Design and information available to each method

The [fixed plan](cartpole_identification_plan.md) and [configuration](../../configs/cartpole_identification.json) were committed before full execution in `3791fda6e1a38ee1121a619775894d1627491a87`. The run took 149.703 seconds on CPU with one PyTorch thread. The existing three MAML and pooled checkpoints, normalization buffers, source training configuration, and 0.1 / 20-update adaptation settings are unchanged. No source training occurred.

This is a development diagnosis using all 14 validation and 28 previously inspected test parameter pairs. It is not a new blind test. We collected 504 new episodes, or 50,400 transitions. Each task has three disjoint pools of four 100-transition episodes, with all four reset strata represented in each pool. Each pool supplies one nested K=20/100/200 support sample, shared by all methods and model seeds. The original eight query episodes per task remain fixed. The generic collection manifest explicitly identifies all 12 new episodes as support data, overriding its generic coverage-query label for the last eight episodes.

The learned comparison contains exact MAML, ordinary fine-tuning, ridge residual-head adaptation, and both frozen initializations. The ridge model retains the pooled network's hidden features and fits a regularized correction to its final affine layer from support transitions only. It uses no physical parameter labels and is not a reproduction of a published context encoder. Across all nine seed/budget cases, validation selects ridge penalty 0.1 from [0.001, 0.01, 0.1, 1, 10]. Selection uses 1,890 candidate measurements, equal weights for the single-factor and combination validation groups, and the existing H10 objective. All settings are stored before development evaluation.

The physical identification comparator knows the exact MuJoCo structure and that only two parameters vary. It receives the same support transitions but no true target parameter values during estimation. The separate oracle additionally receives the true parameters. Both are privileged diagnostic references, not source-compute-matched learned competitors. Parameter estimation is deterministic and is not replicated as three fictitious training seeds. SciPy 1.18.1 performs the fixed bounded least-squares optimization; no development error chooses its settings.

## Learned-model comparison

The table shows H100 **endpoint** state NMSE, averaged over eight query episodes, three support pools, and tasks within each seed, then summarized as mean +/- sample SD across three trained seeds. SD is not a confidence interval and does not include uncertainty over an unobserved task population.

| Development group | K | MAML | Ordinary fine-tuning | Ridge residual head |
| --- | ---: | ---: | ---: | ---: |
| Single factor | 20 | 0.186392 +/- 0.009240 | 0.239234 +/- 0.014655 | 0.264057 +/- 0.023804 |
| Single factor | 100 | 0.170654 +/- 0.027238 | 0.262670 +/- 0.018860 | 0.280038 +/- 0.024563 |
| Single factor | 200 | 0.139766 +/- 0.019489 | 0.223020 +/- 0.019178 | 0.255073 +/- 0.016931 |
| In-range combinations | 20 | 0.290005 +/- 0.012005 | 0.371749 +/- 0.008200 | 0.378617 +/- 0.015171 |
| In-range combinations | 100 | 0.279130 +/- 0.006955 | 0.350631 +/- 0.013949 | 0.358128 +/- 0.011602 |
| In-range combinations | 200 | 0.271809 +/- 0.008047 | 0.328662 +/- 0.003845 | 0.343235 +/- 0.011185 |
| Out of range | 20 | 0.755405 +/- 0.026913 | 0.781353 +/- 0.039285 | 3.616194 +/- 1.789932 |
| Out of range | 100 | 0.364641 +/- 0.013971 | 0.449583 +/- 0.019559 | 0.432789 +/- 0.023548 |
| Out of range | 200 | 0.335315 +/- 0.016938 | 0.424237 +/- 0.023475 | 0.404204 +/- 0.040910 |

At K=100, MAML reduces H100 means relative to fine-tuning by 35.0%, 20.4%, and 18.9% across the three groups. All three seeds support each group-level comparison, and each independently collected pool's group mean also favors MAML at this budget. These are conditional observations on the same inspected parameter grid, not evidence of universal extrapolation superiority. The previous independent test's out-of-range near-tie remains preserved. This round changes both the underlying support trajectories and their sample permutations; the difference between rounds cannot be assigned exclusively to one of those changes.

H10 uses the earlier 40-window-start cohort, not the eight H100 episode starts. At K=100 its means are 0.003470/0.005426/0.025583 for MAML, 0.003946/0.006001/0.027375 for fine-tuning, and 0.004041/0.006176/0.026846 for the ridge head. Despite monotone improvements in MAML group-mean H100 as K increases here, its in-range H10 means worsen from K=20 to K=100. More labels and better endpoint performance do not imply improvement at every horizon or every support sample. The raw tables retain common-episode-start H10 as well.

![Learned model comparison](../../results/cartpole_identification_v1/learned_comparison.png)

## How much information is in the supports?

All 252 physical fits terminate successfully. Across all tasks, pools, and budgets, the largest absolute gain estimation error is 3.41e-7 and the largest damping error is 1.20e-7. The smallest normalized sensitivity singular value is 0.176 and the largest scaled condition number is 3.61. These are local numerical sensitivity diagnostics using the fixed parameter scales, not universal identifiability guarantees.

Even at K=20, maximum parameter errors are below those bounds, and mean H100 errors are approximately 1e-13. At K=100:

| Development group | Support-estimated simulator H100 | True-parameter simulator H100 |
| --- | ---: | ---: |
| Single factor | 2.75e-14 | 3.46e-15 |
| In-range combinations | 4.38e-14 | 3.99e-15 |
| Out of range | 1.50e-14 | 2.28e-15 |

These tiny values are expected for noiseless data generated by the same known simulator. They establish a diagnostic reference, not a deployable learning result or a claim that physical modeling is always this accurate. The estimator recovers two unknowns while the neural methods must learn and adapt a transition mapping. That difference in prior knowledge matters more than the numerical ranking in this table. A separate correctness test deliberately supplies a stationary, unexcited state/action set and verifies zero parameter sensitivity, showing that solver success alone is not sufficient evidence of information.

![Privileged reference](../../results/cartpole_identification_v1/privileged_reference.png)

## Matched probes, coverage, and independent-pool variation

We sample 128 state/action inputs from source training transitions and apply exactly those inputs to every physical configuration. The next-state labels come from the explicitly labeled physical oracle and are used for evaluation only. The normalized change from nominal dynamics ranges from 1.95e-6 to 2.59e-3 across the 42 configurations on these common inputs. Thus the changed parameters alter the actual one-step mapping even after removing task-dependent occupancy from the input comparison.

At K=100, learned-model probe state NMSE is:

| Development group | MAML | Fine-tuning | Ridge head |
| --- | ---: | ---: | ---: |
| Single factor | 2.82e-5 | 6.07e-5 | 5.42e-5 |
| In-range combinations | 3.93e-5 | 9.05e-5 | 8.15e-5 |
| Out of range | 4.06e-4 | 7.11e-4 | 6.59e-4 |

MAML's average advantage persists on the matched inputs, so it is not confined to different natural query occupancy between tasks. However, the probes are familiar source inputs, support pools still differ, and the physical reference supplies their labels. This does not identify the causal reason for a particular task failure. Natural one-step query errors use delta normalization, whereas the probe metric uses state normalization; their absolute magnitudes should not be compared directly.

Support-pool variability can be larger than training-seed variability. At K=100, averaging trained seeds and tasks but keeping the three independently collected support pools separate gives:

| Development group | MAML pool 0 / 1 / 2 H100 | Fine-tuning pool 0 / 1 / 2 H100 |
| --- | ---: | ---: |
| Single factor | 0.1357 / 0.2736 / 0.1027 | 0.1836 / 0.3961 / 0.2084 |
| In-range combinations | 0.2436 / 0.3723 / 0.2214 | 0.3221 / 0.4394 / 0.2904 |
| Out of range | 0.4663 / 0.3023 / 0.3254 | 0.5059 / 0.4319 / 0.4110 |

Each pool uses a different sample permutation, so this table measures combined collection-and-subsampling variation. Three pools do not precisely estimate its population distribution. Ten subsamples from one fixed pool, as in the previous round, cannot substitute for this collection-level check.

An exploratory K=100 analysis relates nearest-support-input distance to H100 error, after averaging trained seeds per task/pool. MAML's Spearman correlations are 0.387, 0.440, and 0.784 across the three groups (24, 36, and 24 task/pool cases). The [association table](../../results/cartpole_identification_v1/coverage_associations.csv) includes all three learned methods. These positive associations are consistent with coverage mattering, but task parameters and trajectory difficulty remain confounded and task-level repeats are dependent. No p-values, causal attribution, or independence-based confidence claims are made.

## Stability failures remain

At K=100, MAML's mean seed p95 H100 values are 0.832/1.280/1.721, below fine-tuning's 1.287/1.790/2.008. Its mean seed maxima are 4.099/7.225/6.654 versus 5.581/6.965/6.602. Average and p95 advantages therefore coexist with worse maxima in the combination and out-of-range groups.

The largest learned-model endpoint error across all budgets is 219.134 for the ridge head at K=20, gain=1.85/damping=0.4, pool 0, training seed 2, query episode index 5. Ridge regularization and fitting fewer parameters do not enforce stability under repeated prediction. No H100 outcome is nonfinite, and this extreme finite error is retained rather than filtered. Tail statistics pool repeated predictions of fixed query episodes within each trained seed; they are not counts of independent physical episodes.

## What this changes in the research direction

The current controlled environment is identifiable under a strong physical prior. The open question is how to learn and use that shared structure efficiently from source tasks. The results justify a learned low-dimensional support-context comparison alongside exact MAML and ordinary fine-tuning; the unsuccessful residual-head baseline alone does not rule out richer context models. A separate controlled source-task-diversity intervention is also justified by the gap between nine source configurations and a continuous physical family. Neither mechanism has been proved by this diagnosis, and neither intervention was run here.

For the next bounded stage, fix the model/data budgets and add a support-conditioned latent dynamics model without true parameter labels. Preserve the current models and negative results, and reserve fresh validation/final tasks if architecture or training choices are revised. Keep source-task-diversity changes separate from context architecture changes. Continue considering a second robot through the existing task suitability gate; selecting a dataset for a desired MAML win would not answer the research question.

## Verification and reproduction

Six new checks passed: independent physical replay, hidden-parameter recovery, ridge normal equations and immutability, support-pool/query partitioning, validation type weighting and rejection of development scores, and unexcited-support sensitivity. The first five passed together; the sixth was added as a degeneracy check and passed separately. Ruff passes. The project has 38 distinct correctness checks across its recorded runs, not a claim that the full suite was rerun in this stage.

The analysis recomputes all nine selected ridge penalties and verifies all 1,890 validation, 3,780 learned-model, 252 physical, and 252 coverage records. All 1,512 comparable frozen-model rows exactly reproduce historical H10/H100 and individual H100 endpoint errors, confirming the unchanged query cohort and source models. All 504 new episode seeds are unique and disjoint from historical fixed-query episode streams. Dataset, probe, package-code, and checkpoint hashes were checked; the source checkout was clean at launch. Both figures were visually inspected. [verification.json](../../results/cartpole_identification_v1/verification.json) records source and analysis hashes, raw archive hashes, counts, and nonfinite outcomes.

Source training cost is inherited, not included in the 149.703-second runtime. Mean measured adaptation-only times at K=100 are approximately 8.41 ms for MAML, 8.13 ms for fine-tuning, 0.70 ms for the ridge head, and 116.47 ms for privileged physical estimation on this CPU run. These are serial, small-problem timings without an isolated performance benchmark; they exclude evaluation and do not imply matched prior information or source compute.

```powershell
.\.venv\Scripts\python.exe scripts/analyze_identification.py --run outputs/cartpole_identification_v1 --output results/cartpole_identification_reanalysis
```

Full execution uses the commands in the fixed plan and requires the retained single-step checkpoints, coverage-v2 source data, revalidation-v1 fixed-query data, and pinned dependencies. Use a clean separate workspace without this round's generated support datasets, because the historical audit rejects reused streams even when a new output path is chosen. Existing raw outputs can be reanalyzed into a new result directory; historical frozen CSV archives must remain available. Raw simulator data and weights stay local, while all metric records, metadata, selections, figures, and reports are versioned in the private repository.
