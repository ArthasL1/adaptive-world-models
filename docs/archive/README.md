# Research Archive

These records preserve the protocols, decisions, and interpretations at each
experiment stage. Read the [consolidated results](../results.md) or the
[report](../../paper/report_draft.pdf) for the current scientific account.
Use the [reproduction guide](../reproduction.md) for current entry points and
artifact requirements.

## Studies used for the final comparisons

| Study | Protocol | Detailed findings |
| --- | --- | --- |
| Sine positive control | [Plan](sinusoid_reproduction_plan.md) | [Results](sinusoid_reproduction_results.md) |
| Cartpole source-exposure control | [Plan](cartpole_fairness_plan.md) | [Results](cartpole_fairness_results.md) |
| Reacher training-budget control | [Plan](reacher_budget_plan.md) | [Results](reacher_budget_results.md) |

## Development experiments

| Question | Protocol | Findings |
| --- | --- | --- |
| Initial Cartpole pipeline | [Pilot protocol](pilot_protocol.md) | [Pilot results](pilot_results.md) |
| Data coverage and frozen MAML | [Coverage](coverage_diagnostic_plan.md) | [Results](coverage_diagnostic_results.md) |
| Checkpoint and adaptation alignment | [Alignment](alignment_plan.md) | [Results](alignment_results.md) |
| Multi-step outer losses | [Loss contrast](multistep_loss_plan.md) | [Results](multistep_loss_results.md) |
| Support budget and adaptation | [Budget diagnostic](cartpole_budget_diagnostic_plan.md) | [Results](cartpole_budget_diagnostic_results.md) |
| Expanded validation and independent targets | [Revalidation](cartpole_revalidation_plan.md) | [Results](cartpole_revalidation_results.md) |
| Support information and physical identification | [Identification](cartpole_identification_plan.md) | [Results](cartpole_identification_results.md) |
| Learned context | [Context comparison](cartpole_context_plan.md) | [Results](cartpole_context_results.md) |
| Nine versus 25 source tasks | [Diversity](cartpole_diversity_plan.md) | [Results](cartpole_diversity_results.md) |
| Boundary-preserving 17-task allocation | [Boundary control](cartpole_boundary_plan.md) | [Results](cartpole_boundary_results.md) |
| Independent trajectory collections | [Replication](cartpole_replication_plan.md) | [Results](cartpole_replication_results.md) |
| Conservative parameter adaptation | [Conservative updates](cartpole_conservative_plan.md) | [Results](cartpole_conservative_results.md) |
| Initial Reacher transfer | [Pilot](reacher_pilot_plan.md) | [Results](reacher_pilot_results.md) |
| Reacher adaptation selection | [Revalidation](reacher_revalidation_plan.md) | [Results](reacher_revalidation_results.md) |

The [experiment log](experiment_log.md) gives the full chronology. Historical
next-step statements describe decisions at that time. Unsuccessful controls and
superseded comparisons remain available for tracing the final study.

The original [sine reference manifest](../sinusoid_reference_manifest.json)
records the pinned upstream implementation. Dataset hashes, selection seals,
and result archives retain their paths under `configs/` and `results/`.

The sharing cleanup removed the superseded research plan, task-selection memo,
and course-administration checklist from the current tree. They remain accessible
at [the pre-cleanup revision](https://github.com/ArthasL1/adaptive-world-models/tree/ca8b8356664d08222244d95f8056490eb3a23c2d/docs).
