# CSCI5150 Course Project Completion Map

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: evidence handoff and course scope control
- Date: 2026-10-25
- Version: course_completion_v5
- Experimental status: the sealed Reacher studies and the final authorized Cartpole source-exposure control are complete; method exploration is closed.
- Source of requirements: `D:/CUHK/Research/CSCI5150/csci5150_courseProj.pdf`,
  text checked directly on this date.
- Team: Zeqi Li, Shengnan Cai, Zhaotan Lin. Student IDs remain unprovided.
- A complete English draft is now in `../paper/main.tex`; this map is not a submission record.

## Fixed course question

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Application: predict a robot's next states and longer action-conditioned
trajectories after its physical dynamics change, using a small labeled target
support set. MAML is the central learning method. Ordinary pretraining with
fine-tuning and both unadapted initializations are essential comparisons.

The world-model scope is its action-conditioned dynamics component, using
observed low-dimensional states. The study evaluates few-shot adaptation and
recursive prediction, without learning perception, rewards, termination, or
policies. This framing makes the original application motivation explicit while
preserving every experiment and the boundary on downstream control claims.

The project follows the ML application option. The course asks for an ML-based
solution to an application and comparison with existing ML and/or non-ML
solutions. It also assesses clear motivation, interesting and/or novel work,
convincing experiments, comprehensive related work, and good presentation.
It does not say that MAML must beat every baseline or that the project must
invent a new general-purpose algorithm. A defensible application study can
include negative results; grades and instructor acceptance are not guaranteed.

Our contribution claim is the controlled application protocol and evidence about
the conditions and limits of adaptation. Do not claim algorithmic novelty for
MAML, a full reproduction of GrBAL, an official DMC few-shot leaderboard score,
visual world modeling, or improved closed-loop robot control.

## Evidence map

| Report claim or question | Existing material | How to use it |
| --- | --- | --- |
| Does the shared MAML implementation actually support few-shot learning? | [Sine positive control](sinusoid_reproduction_results.md): three seeds, matched-label baseline, held-out functions | One compact table; qualify as a qualitative paper-informed reproduction |
| Does the application have meaningful changing dynamics? | Cartpole and Reacher physical intervention and no-query-leakage tests | Explain hidden dynamics parameters and disjoint support/query episodes |
| Does MAML help on unseen combinations? | [Cartpole independent test](cartpole_revalidation_results.md) and [collection replication](cartpole_replication_results.md) | Present conditional in-range gains together with failure to sustain extrapolation advantages |
| Do better one-step predictions guarantee useful world-model rollouts? | Cartpole error decomposition; Reacher teacher-versus-open-loop curves | Show a concrete counterexample, without claiming the unique cause is identified |
| Can less aggressive adaptation help? | [Conservative Cartpole control](cartpole_conservative_results.md) | Include the stronger ordinary fine-tuning result and the failed MAML consistency gate |
| Does the conclusion transfer to a second robot? | [Reacher independent test](reacher_revalidation_results.md) | Main second-domain table: both selected methods, both frozen controls, legacy updates, K=20/100, mean and tails |
| Did the short pilot budget limit MAML? | [Paired Reacher budget control](reacher_budget_results.md) | Main Reacher result: large consistent MAML gains from longer training, a conditional K=100 out-of-range advantage, and the retained K=20/tail limitations |
| Does Cartpole's comparison survive matched source-draw budgets? | [Completed exposure control](cartpole_fairness_results.md) | Main Cartpole table: retain the K=100 combination benefit and the K=20, collection, and extreme-tail boundaries |
| Are comparisons reproducible and leakage-safe? | Committed protocols, selection seals, raw-array hashes, manifests, matched supports, three trained seeds | One clear split diagram and a concise implementation paragraph |

Do not treat development and final-test studies as interchangeable. The long
Cartpole sequence contains adaptive exploration; explain that history briefly
and prioritize the later sealed controls. No single pooled score across all
studies is meaningful. Source budgets, normalizations, and collection designs
differ between domains; compare methods within each protocol only.

The manuscript audit identified unequal source draws in the historical Cartpole
reference. The completed control adds pooled-164 (984,000 draws) while retaining
pooled-96 (576,000) and fixed MAML (984,000), with all source data/model/loss and
1,500 updates unchanged. All nine checkpoint counters are checked. The matching
concerns full available budgets; selected iterations and computation can differ.
The inherited H10 checkpoint rule for H100 testing remains disclosed. Sine and
the latest Reacher comparison also match full source-draw budgets.

## Nine-page report budget

Use the required NeurIPS 2025 style, maximum nine pages **including references**,
with **no appendix**. The following budget is a writing target, not a formatting
guarantee; count pages after actual compilation.

| Required section | Target pages | Content |
| --- | ---: | --- |
| Abstract | 0.25 | Application, controlled comparison, conditional outcome, practical implication |
| Introduction | 0.85 | Why few-shot dynamics adaptation is useful; why long-horizon validation matters; explicit contribution limits |
| Related Work | 1.00 | MAML, meta-learned dynamics adaptation, pooled fine-tuning and context/system-identification alternatives, DMC |
| Proposed Methodology/Solution | 1.60 | State-based residual predictor, exact MAML objective, ordinary baseline, support/query task design, validation-only adaptation choice |
| Experiment | 3.55 | Sine check, Cartpole core evidence, paired Reacher training-budget test, one compact stability diagnostic, costs and limitations |
| Conclusion | 0.35 | Where the method helps, where it does not, which conclusions remain unresolved |
| References | 1.40 | Verified primary sources only; no padding |
| Total | 9.00 | Figures and tables must fit inside these allocations |

Recommended main visuals: (1) task/split and adaptation diagram; (2) a compact
positive-control table; (3) Cartpole conditional-gain table or plot; (4) Reacher
K=20 mean/p95 comparison with K=100 in a compact companion table; (5) one
long-horizon error curve that illustrates the local/recursive discrepancy.

Do not recount every experimental iteration in the paper. Summarize the
9/17/25-task and multi-step-loss failures in a compact diagnostic table, including
unfavorable outcomes. The repository preserves full detail; there is no report
appendix. Avoid selecting only favorable groups, seeds, or error metrics.

## Presentation and submission

The course requires an in-person presentation of approximately ten minutes
including Q&A, scheduled in weeks 12 and 13. Aim for eight minutes of content and
two minutes for questions: application (1 min), method/protocol (2 min), positive
control and Cartpole (2 min), Reacher and failure boundary (2 min), conclusion
(1 min). Use about eight slides rather than squeezing the experiment log into
the talk. The actual assigned date is not yet verified.

The final PDF is due **6 December 2026**, through the Blackboard link announced
by the course. The group/topic email was due **4 October 2026**. Neither email
submission, instructor approval, nor Blackboard submission status is verified
by this repository. Do not claim they have been completed.

## Remaining work and stopping rule

The Reacher budget control changes the earlier 300-budget interpretation.
Longer training improves MAML H100 by 47.41-66.20% across groups/K. At out-of-range
K=100, MAML now beats equally trained ordinary fine-tuning by 10.68% in mean,
with all seed and collection averages agreeing; tail advantages are inconsistent.
Ordinary fine-tuning remains stronger at the primary K=20 endpoint. Report this
conditional positive result together with the boundary, rather than presenting
Reacher as uniformly negative or MAML as uniformly superior. The scope remains
sine, Cartpole, and Reacher. State-structure experiments were not performed.

The final Cartpole exposure control retains a K=100 combination benefit: MAML
mean/p95 are 24.85%/8.79% lower than matched fine-tuning in all seed averages,
but collection agreement is mixed and maxima worsen. K=20 still favors ordinary
fine-tuning. Additional pooled exposure does not consistently improve H100 or
tails. This control is complete and closes the last authorized experiment.

1. Review the completed English draft and its ten-source focused related-work
   section. The manuscript distinguishes the small context diagnostic from the
   published system and clearly separates adaptation gains from competitive gains.
2. Check the final Cartpole table and its limitations against the sealed archive.
   Retain all groups, both support budgets, frozen controls, and tail evidence.
   No further method or environment experiment is planned.
3. Build the presentation, rehearse its timing, add actual team IDs and the
   course-assigned presentation date, and have the team review final claims.
4. Submit through the course channel after the team approves the finished PDF.

Existing code and results satisfy substantial experimental prerequisites. They
do **not** by themselves complete the course: the polished paper, presentation,
team review, and submission still require completion. Additional
method exploration is closed. The remaining deliverables should explain the
evidence clearly, not expand the study until every comparison favors MAML.
