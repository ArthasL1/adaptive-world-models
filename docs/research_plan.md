# Research Plan and Course Completion

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: evidence handoff and course scope control
- Date: 2026-10-24
- Status: bounded experiments and Reacher training-budget control complete; course writing remains
- Version: research_plan_v12

## Objective and current decision

Determine when a meta-learned initialization helps few-shot dynamics prediction
relative to ordinary pretraining and fine-tuning. Evaluate both one-step accuracy
and long-horizon error after hidden physical changes, with independent target
data and strong frozen baselines. MAML remains the primary method.

The experimental scope remains **sine regression, Cartpole, and Reacher**. The
authorized [training-budget control](reacher_budget_results.md) is complete and
shows that the 300-update Reacher budget materially limited MAML. Retain its
conditional K=100 out-of-range gain alongside the primary K=20 gap. Defer
state-structure experiments and prioritize writing. Use the [course completion map](course_project_completion.md)
to prepare the required report and presentation. Completing the experiments does
not mean the course submission is finished.

## Completed evidence

1. [Sine positive control](sinusoid_reproduction_results.md): the shared exact
   MAML implementation shows few-shot gains over matched-label, validation-tuned
   pooled fine-tuning at K=5/10/20 in all three trained seeds. This is a qualitative
   paper-informed reproduction, not an exact published-number replication.
2. [Cartpole independent test](cartpole_revalidation_results.md): conditional
   in-range composition gains, without a general extrapolation advantage.
   [Collection replication](cartpole_replication_results.md) shows that a previous
   large out-of-range advantage is not robust to new support/query collections.
3. [Source-diversity](cartpole_diversity_results.md),
   [boundary-preserving](cartpole_boundary_results.md), and
   [multi-step-loss](multistep_loss_results.md) diagnostics do not provide a
   general fix. Their negative outcomes remain part of the evidence record.
4. [Conservative Cartpole adaptation](cartpole_conservative_results.md) improves
   some MAML aggregates but fails its consistency gate. Ordinary fine-tuning
   passes the same gate. Cartpole method iteration is closed.
5. [Reacher independent test](reacher_revalidation_results.md): frozen pilot
   checkpoints, seeds 0/1/2, 12 fresh validation and 24 fresh test tasks, and three
   independent trajectory collections. Matched validation selects rates and
   update counts with zero updates eligible. MAML improves over its own frozen
   initialization, but selected ordinary fine-tuning has lower H100 mean and p95
   in every group at both K=20/100 in all seeds. Frozen pooled prediction is nearly
   tied with selected fine-tuning at K=20. The retained 300-update training budget
   limits generalization of this negative comparison.
6. [Reacher 300-versus-1,500 budget control](reacher_budget_results.md): source
   data, architecture, loss, initialization, and initial training paths are fixed.
   A fresh 24-task test with three collections shows MAML H100 mean reductions
   of 47.41-66.20% across groups/K; mean, p95, and mean cell maximum improve in
   every seed/collection cell versus its 300-budget arm. At out-of-range K=20,
   ordinary fine-tuning still wins. At K=100, MAML wins H100 by 10.68% in all
   seed and collection averages, but p95 and extreme-episode advantages are
   inconsistent. Holding adaptation fixed preserves most of the primary gain.
   The best selected MAML checkpoints occur at 500/650/750 updates, not 1,500;
   no further budget increase or structure intervention follows automatically.

The resulting hypotheses are conditional: meta-learning can support fast learning
on suitable tasks; task distribution and adaptation settings matter; one-step
improvements do not imply stable long rollouts. These studies do not prove a
unique neural failure mechanism or guarantee improved control performance.

## Course requirements

Verified directly from `D:/CUHK/Research/CSCI5150/csci5150_courseProj.pdf` on
2026-10-24. We use the ML application option: develop an ML-based solution to an
application and compare existing ML and/or non-ML solutions. The course assesses
motivation, interesting and/or novel work, convincing experiments, related work,
and writing. Two robot domains are our project design, not a stated course rule.

Required report sections: Abstract, Introduction, Related Work, Proposed
Methodology/Solution, Experiment, and Conclusion. Use NeurIPS 2025 style, at most
nine pages including references, with no appendix. Final PDF deadline:
2026-12-06. Presentations are approximately ten minutes including Q&A in course
weeks 12/13. Team size is at most three; our members are Zeqi Li, Shengnan Cai,
and Zhaotan Lin. Student IDs and assigned presentation date remain unprovided.

The group/topic email deadline was 2026-10-04. Email submission, instructor
feedback, and Blackboard submission status have not been verified. No submission
or acceptance claim is made.

## Remaining milestones

- 2026-10-26 to 2026-11-08: complete the focused primary-source literature review
  and first English report draft from existing evidence. Keep the distinction
  between positive control, development diagnostics, and sealed independent tests.
- 2026-11-09 to 2026-11-22: verify claims and citations, compile the nine-page
  report, prepare slides, and conduct team review. Respect the actual presentation
  date when the course announces it.
- 2026-11-23 to 2026-12-05: polish figures/writing, rehearse the presentation,
  check the final PDF and team information, and prepare the approved submission.
- By 2026-12-06: submit through the course channel. Submission remains a separate
  action on the final approved artifact.

## Resource and evidence policy

The existing local environment and models are sufficient for the writing stage.
Preserve all checkpoints, raw data, negative results, selection seals, and source
commits. Compact outcomes and scientific figures are versioned on GitHub; large
raw data and checkpoints remain local. Three trained seeds support descriptive
means and sample SDs, not broad significance claims. Do not pool absolute NMSE
across environments with different normalization.

Only a specific missing control that materially affects a central report claim
can justify reopening experiments. A desire to make MAML win is not such a
reason. See [task suitability](task_suitability.md) for retained methodological
criteria and [the experiment log](experiment_log.md) for the full chronology.
