# Experiment Evidence

These directories contain versioned tables, validation selections, provenance,
audits, and figures. Start with the [results guide](../docs/results.md) for
interpretation or the [report](../paper/report_draft.pdf) for the full study.

## Final comparisons

| Directory | Role | Main entry point |
| --- | --- | --- |
| [sinusoid_reproduction_v1](sinusoid_reproduction_v1) | Few-shot regression positive control | [summary.csv](sinusoid_reproduction_v1/summary.csv) |
| [cartpole_fairness_v1](cartpole_fairness_v1) | Cartpole with matched full source-draw budgets | [test/summary.csv](cartpole_fairness_v1/test/summary.csv) |
| [reacher_budget_v1](reacher_budget_v1) | Reacher 300-versus-1,500 update budgets | [test/summary.csv](reacher_budget_v1/test/summary.csv) |

Validation subdirectories contain setting choices sealed before fresh testing.
Analysis subdirectories contain paired comparisons and reconstruction checks.
The [paper evidence manifest](../paper/evidence_manifest.json) binds the report's
inputs by hash.

## Historical evidence

Other directories document pilot, coverage, loss, support, context, diversity,
replication, and conservative-adaptation studies. Their protocols and detailed
interpretations are indexed in the [research archive](../docs/archive/README.md).
They preserve both favorable and unfavorable outcomes and dependencies used by
the final comparisons.

Raw simulator trajectories and model checkpoints live in ignored `data/` and
`outputs/` directories in the research workspace. They are not included here.
See [reproduction](../docs/reproduction.md) for the distinction between inspecting
these compact records, rerunning self-contained checks, and replaying the full
historical dynamics experiments.
