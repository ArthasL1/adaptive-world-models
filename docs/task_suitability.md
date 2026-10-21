# Choosing Tasks That Can Test Useful MAML Adaptation

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: evidence synthesis and research planning
- Origin Date: 2026-10-21
- Verification Status: fixed-data and boundary-preserving diversity contrasts completed; collection robustness and second-domain proposals remain hypotheses
- Version Label: task_suitability_v6

## Research question

Under what task-distribution and support-data conditions does a meta-learned initialization improve few-shot adaptation over ordinary pretraining and fine-tuning, and do those gains survive recursive world-model prediction?

MAML remains the primary method. Cartpole is a useful diagnostic, not a mandatory final application. A paper, simulator, or dataset earns its place by supporting a meaningful task definition and a fair test. We should not search across benchmarks until a favorable MAML result appears, nor keep changing a method only to force a win on one environment. Preserve negative results and fix selection criteria before evaluating fresh final tasks.

## What the current evidence does and does not establish

The [sine positive control](sinusoid_reproduction_results.md) establishes that the shared exact-MAML core can learn an initialization with a strong few-shot advantage in a known task family. Before adaptation, its prediction error is similar to pooled pretraining; after adaptation, it is lower in all three seeds at the predeclared validation-tuned endpoint. The fixed-rate failures also show that a successful one-update meta-objective need not support arbitrary repeated updates.

The earlier [Cartpole outer-loss study](multistep_loss_results.md) does not establish consistent MAML superiority or improved H100 stability. Sine success does not explain this gap by itself: the two experiments change the task distribution, architecture, loss scale, training budget, source-task count, and support/query structure simultaneously. In particular, drawing 1.75 million sine functions is different from repeatedly sampling transitions from nine physical configurations. This motivates a controlled task-diversity test; it does not prove diversity is the cause.

The [new independent Cartpole test](cartpole_revalidation_results.md) provides conditional application evidence with the same checkpoints: MAML lowers combination H100 means in every seed at K=20/100/200. All 54 validation selections remain at the legacy rate/update setting, so the new result is not a tuning improvement. Out-of-range aggregate gains disappear; isolated near-nominal failures and worse extremes remain. Ten repeated support subsets reveal substantial extrapolation sensitivity. These observations favor investigating support information and query coverage, without asserting that either is already the proven cause.

The subsequent [independent-support diagnosis](cartpole_identification_results.md) estimates physical parameters accurately even at K=20 when simulator structure is known. MAML also outperforms fine-tuning and a ridge residual head in group-mean H100 on the new support collections, including the out-of-range group. The change from the previous near-tie reflects new supports, not new source models. This strengthens the need to treat support collection as part of the task definition and to separate information available under a strong prior from information a learned model actually extracts. The ridge-head failure does not rule out richer context models.

The [sealed context comparison](cartpole_context_results.md) adds 28 further fresh task pairs and three independent support pools. The small support encoder has mixed benefits relative to a matched no-context model, and its K=100 errors barely change when input/delta pairing is broken. This corruption preserves marginals, so it does not rule out all environment information. MAML retains conditional few-shot gains, but all three seeds lose to fine-tuning out of range at K=20. Out-of-range p95 also rises from K=100 to K=200. These results favor an explicit source-diversity study, not an assumption that every task can be rescued by adding context.

The [fixed-data diversity study](cartpole_diversity_results.md) does not rescue the primary small-support extrapolation endpoint. At 10,800 source transitions per arm, increasing from nine to 25 task values raises MAML K=20 out-of-range H100 mean by 7.19% and p95 by 11.92%, with all seeds agreeing, while reducing maxima slightly. This shows the value of evaluating mean, tail, and support sensitivity together. More distinct parameter values can coincide with less data at each task and lower mass at the parameter boundaries. The completed [boundary-preserving contrast](cartpole_boundary_results.md) partially recovers mean error versus 25 tasks but remains worse than nine on the primary mean, p95, and maximum. Restored boundary mass is insufficient; collection robustness and support-conditioned adaptation remain open questions.

## Suitability checks before naming a dataset

| Requirement | Practical diagnostic | Consequence if absent |
| --- | --- | --- |
| The correct mapping actually varies across tasks | Hold state/action fixed and compare transition targets under different hidden environment parameters | Randomly partitioning one unchanged mapping is not a convincing dynamics adaptation task |
| Tasks share reusable structure | Compare pooled, adapted, and simple structured models on validation tasks | Completely unrelated mappings may give little useful common initialization |
| A small support set identifies relevant variation | Fit a simple context or parameter estimator from support only; compare with a clearly labeled true-parameter oracle | If supports contain little identifying information, changing the meta-optimizer cannot recover missing information |
| Support information transfers to query trajectories | Use disjoint episodes, repeated supports, and controlled excitation/coverage | Correlated or unrepresentative transitions can make nominal sample counts misleading |
| Source tasks represent the claimed test regime | Separate in-distribution tasks, held-out factor combinations, and out-of-range factors | Extrapolation failure should not be mistaken for failure of in-distribution few-shot learning |
| Prediction objectives match the claimed benefit | Measure independent one-step error, recursive H10/H100, and tails separately | A one-step benefit does not establish stable rollouts or better control |
| The comparison is competitive | Tune pooled fine-tuning on validation data and add a suitable context/system-identification baseline | Beating an under-tuned baseline is not evidence for the proposed application |

Gradient alignment is useful for diagnosing the first local update, but cannot alone explain a long nonlinear update path. More support transitions improve neither coverage nor query prediction automatically, especially when all supports originate from the same few episodes.

## Candidate application families

**First priority: robot dynamics calibration with hidden physical variation.** Actuator gain, damping, or inertial variation can change the transition mapping while preserving the robot's structure. Recent labeled transitions are naturally available as state/action/next-state observations. A continuously sampled family of such parameters would test in-distribution adaptation before imposing unseen compositions or extrapolation. A support-only context estimator is a relevant competitor to gradient adaptation. This is a project proposal, not a claim of novelty: [Nagabandi et al.](https://arxiv.org/abs/1803.11347) already study rapid dynamics adaptation for control, and [Lee et al.](https://proceedings.mlr.press/v119/lee20g.html) provide a context-conditioned alternative.

Start the controlled protocol revision on the existing simulator because its costs and failure cases are measurable. A second candidate is the official DMC two-link **Reacher**, whose installed `dm_control` 1.0.49 model exposes separate shoulder/wrist actuators and damping. It offers a small state-based calibration problem within current resources. Parameter interventions and the few-shot split would be our extension of [DMC](https://github.com/google-deepmind/dm_control), not an official benchmark score. A different target location or easy/hard reward tolerance alone does not define a new physical-dynamics task; it is insufficient as the proposed dynamics variation.

**Second priority: observation or sensor calibration tied to a physical task.** A fixed unknown sensor scale, offset, or camera transform may define an identifiable adaptation problem. Establish that a short context reveals the transform and that the prediction target remains well defined. For visual world models, first isolate perception adaptation using a fixed representation, then test dynamics adaptation. Changing color or background alone is not evidence that the physical transition law changes. This option needs its own verified public data/protocol and resource pilot before adoption.

**Defer abrupt within-episode change and contact-rich visual robotics.** These may be meaningful later, but a single stationary support set can become stale when the latent environment changes during the query. Contact, partial observability, and visual representation error introduce additional failure mechanisms. A static sine reproduction does not validate online change detection or continual adaptation. Define time-local support/query windows and suitable baselines before making those claims.

These priorities reflect identifiability, experimental control, and cost, not predicted leaderboard wins. No new environment was trained as part of the current sine/Cartpole diagnostic.

## Next experiment decision gate

1. The [Cartpole support-resampling diagnostic](cartpole_budget_diagnostic_results.md) is complete, including exact reproduction of 336 original metrics. It demonstrates strong support variability, persistent out-of-range failures, and shift-dependent update sensitivity.
2. Expanded validation and the fresh independent test are complete: 14 validation tasks, 28 test tasks, ten support draws, and unchanged source models. The selection seal was committed before test collection. No adapted strategy changed settings, so the selection ladder has zero performance differences. Preserve this negative selection result alongside the positive in-range MAML result. Separate later support-coverage and task-diversity interventions rather than changing all factors together.
3. Matched state/action probes, three independent support pools, support-only privileged identification, a true-parameter oracle, and a ridge residual-head comparison are complete. Exact simulator structure makes the parameters identifiable in these noiseless complete-state tasks. Coverage/error associations remain descriptive and confounded; no neural failure mechanism is proved.
4. Learned-context, fixed-data nine-versus-25-task, and [boundary-preserving 17-task](cartpole_boundary_results.md) comparisons are complete. Preserve mixed/negative intervention results and conditional MAML advantages. Restoring boundary data partially recovers out-of-range K=20 mean/p95 versus 25 tasks, but remains worse than nine on all three primary aggregate metrics; p95 and maxima worsen in all seeds versus nine. Single-factor K=100/200 mean gains do not replace the primary outcome. Keep nine tasks as the reference, freeze adaptation, and next assess source/target collection robustness and support-conditioned extreme outcomes. A validation-only centroid context remains a separate question.
5. Once future choices are frozen, collect another new final task grid and new episodes. The earlier nine-versus-25 test was independent at its original selection stage; the boundary-preserving follow-up explicitly reused it as development evidence. Add a second environment only after the protocol can distinguish the intended adaptation effect from support sampling variability.

If MAML remains weaker under these controls, report that boundary and prioritize the stronger method for the application. The course project can still contribute a defensible comparison and explanation; a research contribution requires evidence beyond transferring an existing algorithm to an arbitrary partition of a known dataset.
