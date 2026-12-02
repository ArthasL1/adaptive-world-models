# Reacher angular projection: completed validation intervention

## Material Passport

- Origin: academic-research-suite / experiment-agent
- Date: 2026-12-01
- Status: completed, audited validation experiment
- Version: reacher_geometry_v1
- Source protocol: `docs/reacher_geometry_plan.md`
- At experiment completion: manuscript and presentation unchanged, verified by file hashes
- Current reporting status: included in the [course report](../paper/report_draft.pdf)

## Question and result

Preserving angle geometry during recursive feedback improves the existing adapted dynamics predictors on the independent validation tasks. Both support budgets passed the predetermined gate for the subsequent angular-model experiment.

The experiment uses the existing 1,500-update checkpoints, seeds 0/1/2, 12 validation tasks, three trajectory collections, and frozen historical adaptation choices. No source training or projection tuning is performed. At K=20 on out-of-range tasks, MAML's H100 mean falls from 0.57235 to 0.43473 (24.04%) and p95 from 1.50229 to 1.09976 (26.79%). H100 mean improves in all three seed averages and all three collection averages. The corresponding K=100 reductions are 16.27% and 7.58%.

## Out-of-range validation results

Values are means over training seeds after averaging the three collections. p95 is computed across task/episode endpoints within each seed/collection/group before averaging; it is not a confidence bound. Complete descriptive SDs and every shift group are in `results/reacher_geometry_v1/summary.csv`.

| K | Learner | Prediction mode | H100 mean | H100 p95 |
|---|---|---|---:|---:|
| 20 | MAML | Raw | 0.57235 | 1.50229 |
| 20 | MAML | Output-only projection | 0.49211 | 1.23142 |
| 20 | MAML | Recursive projection | 0.43473 | 1.09976 |
| 20 | Pretraining + fine-tuning | Raw | 0.37451 | 0.94927 |
| 20 | Pretraining + fine-tuning | Output-only projection | 0.36670 | 0.94762 |
| 20 | Pretraining + fine-tuning | Recursive projection | 0.35100 | 0.89555 |
| 100 | MAML | Raw | 0.29467 | 0.71080 |
| 100 | MAML | Output-only projection | 0.27308 | 0.72433 |
| 100 | MAML | Recursive projection | 0.24672 | 0.65694 |
| 100 | Pretraining + fine-tuning | Raw | 0.34801 | 0.93144 |
| 100 | Pretraining + fine-tuning | Output-only projection | 0.33763 | 0.90331 |
| 100 | Pretraining + fine-tuning | Recursive projection | 0.32562 | 0.86958 |

## Mechanism control

Output-only projection corrects the reported angular coordinates while retaining the original recursive trajectory. Recursive projection also changes subsequent network inputs. The latter produces a larger H100 reduction. MAML endpoint velocity NMSE decreases by 3.42% at K=20 and 3.00% at K=100 relative to output-only projection, which leaves velocities exactly unchanged. This shows a feedback effect extending beyond correction of the scored angular coordinates; it does not identify the sole source of long-horizon error.

Fine-tuning also improves with recursive projection, by 6.28%/5.66% in H100 mean/p95 at K=20 and 6.43%/6.64% at K=100. The representation intervention therefore benefits both learners. At K=20, fine-tuning retains lower absolute mean and p95 under the matched projection; at K=100, MAML retains lower values. Improvement over a learner's own raw prediction and superiority to another learner are separate comparisons.

## Verification and subsequent study

- All 864 unmodified per-task records exactly reproduce archived validation metrics, including every query episode's H100 value.
- All 2,592 intervention records were reconstructed from saved trace arrays by `scripts/audit_reacher_geometry.py`; pooled cell p95 values were independently verified.
- No near-zero angle-pair fallback was used. Support hashes, raw arrays, dependencies, configuration, source revision, and model/data/report hashes are recorded.
- Unit tests verify valid geometry, unchanged velocities under output-only correction, equal H1 projections, and independence of recursive predictions from future query labels.
- Both declared K gates passed. The subsequent angular-model experiment is complete; see its [protocol](reacher_structured_plan.md) and [results](reacher_structured_results.md). These validation findings are not final-test results and do not justify a new-algorithm novelty claim.

Reproduce with `.venv/Scripts/python.exe -m adaptive_world_models.reacher_geometry` in a fresh output workspace, then `.venv/Scripts/python.exe scripts/audit_reacher_geometry.py`. Existing run directories are never overwritten.
