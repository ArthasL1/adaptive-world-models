# Research Plan

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-10-19
- Verification Status: updated from completed pilots and sine positive control; future interventions remain untested
- Version Label: research_plan_v2

## Objective

Determine when few-shot adaptation of world models benefits from a meta-learned initialization. Keep MAML as the primary method and compare it with strong ordinary fine-tuning under matched target interaction budgets. Treat compositional dynamics changes as one important regime, alongside in-distribution task adaptation and extrapolation. Task and dataset choices remain revisable according to the [task suitability criteria](task_suitability.md).

## Hypotheses

- H1: Meta-training can improve adaptation with small target support sets relative to pooled pretraining.
- H2: Benefits may weaken for combinations or magnitudes poorly represented in source training.
- H3: Lower one-step error does not necessarily imply lower long-horizon error.

H1 now has a positive control in the [sine regression reproduction](sinusoid_reproduction_results.md), but no consistent Cartpole advantage has been established. H2 remains a hypothesis requiring a controlled source-task-distribution intervention. The Cartpole diagnostics supply examples consistent with H3; they do not identify a unique cause. These are not claims of novelty or guaranteed positive results.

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

- 2026-10-18 to 2026-10-25: setup, pipeline pilots, sine positive control, and repeated-support diagnostic completed; broaden validation shift types and support sampling before another method change.
- 2026-10-26 to 2026-11-08: test one controlled task/support intervention, evaluate identifiability and a context baseline, and assess a second domain using the same suitability gate.
- 2026-11-09 to 2026-11-22: composition experiments, independent seeds, ablations, first report draft.
- 2026-11-23 to 2026-12-05: finalize experiments, presentation, and report.
- 2026-12-06: submit the final report.

## Resource plan

The local GPU is an NVIDIA GeForce RTX 3050 with 6 GB VRAM. Start with a small residual MLP. Profile CPU and CUDA before allocating larger experiments. Visual modeling remains optional until runtime and memory are measured. No training-time estimate is asserted before measurement.

## Decision criteria

The first milestone succeeds when the pipeline produces finite, reproducible measurements and passes scientific correctness tests. Success does not require MAML to win. Interpret failures and negative results before changing the hypothesis or test distribution. Any later protocol revision receives a new version and a documented reason.

