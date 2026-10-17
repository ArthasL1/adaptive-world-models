# Research Plan

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: plan
- Origin Date: 2026-10-18
- Verification Status: UNVERIFIED
- Version Label: code_plan_v1

## Objective

Evaluate few-shot adaptation of world models to compositional dynamics changes. Keep MAML as the primary method and compare it with strong ordinary fine-tuning under matched target interaction budgets.

## Hypotheses

- H1: Meta-training can improve adaptation with small target support sets relative to pooled pretraining.
- H2: Benefits may weaken for combinations or magnitudes poorly represented in source training.
- H3: Lower one-step error does not necessarily imply lower long-horizon error.

These hypotheses are untested. They are not claims of novelty or expected positive results.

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

- 2026-10-18 to 2026-10-25: environment setup, tests, first complete pilot.
- 2026-10-26 to 2026-11-08: improve collection coverage, tune validation settings, add a second domain.
- 2026-11-09 to 2026-11-22: composition experiments, independent seeds, ablations, first report draft.
- 2026-11-23 to 2026-12-05: finalize experiments, presentation, and report.
- 2026-12-06: submit the final report.

## Resource plan

The local GPU is an NVIDIA GeForce RTX 3050 with 6 GB VRAM. Start with a small residual MLP. Profile CPU and CUDA before allocating larger experiments. Visual modeling remains optional until runtime and memory are measured. No training-time estimate is asserted before measurement.

## Decision criteria

The first milestone succeeds when the pipeline produces finite, reproducible measurements and passes scientific correctness tests. Success does not require MAML to win. Interpret failures and negative results before changing the hypothesis or test distribution. Any later protocol revision receives a new version and a documented reason.

