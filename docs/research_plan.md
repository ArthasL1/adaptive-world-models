# Research Plan

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-10-24
- Verification Status: conservative-update gate completed; Cartpole method iteration closed; Reacher validation-only pilot completed
- Version Label: research_plan_v9

## Objective

Determine when few-shot adaptation of world models benefits from a meta-learned initialization. Keep MAML as the primary method and compare it with strong ordinary fine-tuning under matched target interaction budgets. Treat compositional dynamics changes as one important regime, alongside in-distribution task adaptation and extrapolation. Task and dataset choices remain revisable according to the [task suitability criteria](task_suitability.md).

## Hypotheses

- H1: Meta-training can improve adaptation with small target support sets relative to pooled pretraining.
- H2: Benefits may weaken for combinations or magnitudes poorly represented in source training.
- H3: Lower one-step error does not necessarily imply lower long-horizon error.

H1 has a positive control in the [sine regression reproduction](sinusoid_reproduction_results.md) and conditional support from the [independent Cartpole test](cartpole_revalidation_results.md): in-range combination H100 favors MAML in all three seeds at every evaluated budget, while out-of-range mean advantages disappear. Expanded validation selected the same settings as before, so it did not cause a performance improvement. The fixed-data nine-versus-25-task contrast does not improve the primary small-support extrapolation result. H2 still requires separating boundary exposure, task density, and joint-factor source coverage for causal interpretation. The Cartpole diagnostics supply examples consistent with H3; they do not identify a unique cause. These are not claims of novelty or guaranteed positive results.

## Deliverables

1. Reproducible data collection and environment configuration manifests.
2. Full second-order MAML and matched-architecture baselines.
3. Leakage-safe validation and open-loop evaluation.
4. At least two control environments and multiple training seeds in the main study.
5. An English report and presentation aligned with CSCI5150 requirements.

## Course constraints

The application track requires an ML-based solution and comparison with existing solutions. The report includes Abstract, Introduction, Related Work, Proposed Methodology/Solution, Experiment, and Conclusion. Use NeurIPS 2025 style, at most nine pages including references, with no appendix. Final submission is due 2026-12-06. Presentations take approximately ten minutes including questions, during course weeks 12 and 13. Team size is at most three.

The group/topic email deadline was 2026-10-04. Submission status and instructor feedback have not been verified in this repository.

## Milestones

- 2026-10-18 to 2026-10-25: setup, pipeline pilots, sine positive control, repeated-support diagnostic, expanded validation, sealed independent test, independent-support identification diagnosis, learned-context comparison, fixed-data source-diversity contrast, and boundary-preserving follow-up completed; preserve all prior negative findings.
- 2026-10-24: three independent support/query collections completed with frozen 9/17/25-task models; local-versus-recursive discrepancy and support sensitivity measured without modifying methods.
- 2026-10-26 to 2026-11-08: complete the Reacher feasibility assessment and freeze a formal second-domain protocol with matched validation tuning. Do not reopen Cartpole method sweeps.
- 2026-11-09 to 2026-11-22: composition experiments, independent seeds, ablations, first report draft.
- 2026-11-23 to 2026-12-05: finalize experiments, presentation, and report.
- 2026-12-06: submit the final report.

## Resource plan

The local GPU is an NVIDIA GeForce RTX 3050 with 6 GB VRAM. Start with a small residual MLP. Profile CPU and CUDA before allocating larger experiments. Visual modeling remains optional until runtime and memory are measured. No training-time estimate is asserted before measurement.

## Decision criteria

The first milestone succeeds when the pipeline produces finite, reproducible measurements and passes scientific correctness tests. Success does not require MAML to win. Interpret failures and negative results before changing the hypothesis or test distribution. Any later protocol revision receives a new version and a documented reason.

The [identification diagnosis](cartpole_identification_results.md) finds usable parameter information under an exact known physical model, a persistent learned-model gap, large support-pool variation, and no general stability benefit from a ridge residual head. MAML's aggregate H100 advantage persists across the three new support pools, but this is development evidence and does not prove a mechanism.

The [fixed-data source-diversity comparison](cartpole_diversity_results.md) is now complete. Nine and 25 tasks share 10,800 source transitions, paired actions/initial states, normalization, initialization, training budgets, and unchanged model/loss/adaptation settings. At out-of-range K=20, every seed has worse H100 mean and p95 under 25 tasks, despite a slightly lower maximum; MAML remains better than corresponding fine-tuning. The allocation changes per-task density and boundary mass, so task count alone is not identified as the cause. The [17-task boundary-preserving diagnostic](cartpole_boundary_results.md) is also complete. It partially recovers out-of-range K=20 mean/p95 relative to 25 tasks, but remains worse than nine in mean (+3.08%), p95 (+7.87%), and mean seed-wise maximum (+8.24%). Both tail measures worsen in all seeds versus nine; maxima worsen in all seeds versus 25. Restored boundary data are insufficient for general stability. Single-factor K=100/200 gains remain local benefits. Next freeze the existing settings and test collection robustness and support-conditioned adaptation failures, rather than treating task count as an established remedy. Preserve the nine-task arm and record any later experiment as a new diagnostic; another untouched final test is required after decisions based on these results. Retain MAML as the primary method and the same suitability gate before adding another robot or visual domain.

That proposed collection check is now complete in the [frozen-model replication](cartpole_replication_results.md). Three fresh support/query batches retain all checkpoints, normalization, and .1/20 adaptation, with K=20 primary and K=100 secondary. The original roughly 20% out-of-range MAML advantage does not replicate at comparable magnitude: K=20 H100 relative to fine-tuning changes by -2.37%/+1.81%/+17.68% for 9/17/25 tasks. All allocations have worse MAML aggregate p95/max, and rankings change across collections. In-range H100 advantages persist in every seed at both budgets. Adaptation often improves true-state one-step error while worsening recursive prediction; crossed collections reveal support sensitivity without proving a unique failure mechanism.

The final [conservative-update control](cartpole_conservative_results.md) is complete. Validation-sealed fractions improve MAML out-of-range K=20 aggregates but fail consistency and in-range harm guards; ordinary fine-tuning passes the identical gate. The source checkpoints remain unchanged. The primary scientific conclusion is conditional few-shot adaptation, not universal extrapolation robustness. Cartpole method iteration is now closed; retain the positive sine control, conditional Cartpole gains, and stronger conservative fine-tuning baseline in the course report.

The [bounded Reacher transfer pilot](reacher_pilot_plan.md) has completed with three seeds, 300 training iterations, hidden shoulder/wrist actuator gains, and validation-only evaluation. It checks implementation, dynamics variation, coverage, and resources before a formal study. Current next step: freeze a bounded adaptation-validation protocol for both methods, including zero updates. No Cartpole-derived fraction is assumed to transfer, and no Reacher final test is used. The subsequent formal experiment must predeclare training budgets, matched validation tuning, and fresh final tasks with independent support/query collections. Do not choose tasks or protocols to force a favorable MAML result.

The [completed Reacher pilot](reacher_pilot_results.md) confirms a finite, reproducible pipeline under three trained seeds and three validation collections. Frozen pooled prediction is the strongest aggregate H100 comparator at both budgets; the inherited full update is not yet a useful deployment choice. The next step is bounded matched validation of adaptation settings, explicitly retaining zero updates, before any formal independent test. No Reacher superiority or final-test claim follows from this pilot.
