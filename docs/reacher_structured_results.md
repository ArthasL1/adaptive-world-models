# Angular-increment dynamics: completed Reacher experiment

## Material Passport

- Origin: academic-research-suite / experiment-agent
- Date: 2026-12-01
- Status: completed three-seed training, sealed validation selection, independent test, and numerical audit
- Version: reacher_structured_v1
- Protocol: `docs/reacher_structured_plan.md`
- Test decisions published before collection: commit `45b9daa093ee26739b2980b4e3cbba3adad60c4c`
- Manuscript, presentation and speaker script: unchanged; any integration remains a separate discussion

## Main finding

An angular-increment predictor improves adapted MAML dynamics on fresh out-of-range Reacher tasks beyond the original unconstrained predictor and the fixed-model recursive-projection control. At the primary K=20 endpoint, H100 mean decreases by 28.28% and within-cell p95 by 19.25% relative to original MAML. At K=100, the reductions are 28.96% and 11.97%. Each reduction has the same direction in all three training-seed averages.

Relative to recursively projected MAML, the corresponding mean/p95 reductions are 12.04%/8.33% at K=20 and 16.52%/2.56% at K=100, again with agreement across the three seed averages. These are paired descriptive results on a prespecified test, not significance claims.

## Technical change and controlled factors

The predictor receives the same six state coordinates and two actions. Its 64-64 tanh backbone predicts two angular increments and two velocity increments. Angular increments rotate the current unit-circle pairs; velocity increments are added normally. Source-only normalization scales the four increments. The supervised inner and outer losses remain the original six-coordinate, delta-normalized single-step MSE. No true actuator gains, rewards, policies, or future query labels enter the predictor.

This makes valid angular geometry part of the model during training, adaptation, and rollout. It is a concrete representation change combined with exact second-order MAML, rather than a new meta-optimization algorithm. Structure-preserving dynamics is established prior work; the contribution here is its implementation and controlled evaluation within the project's few-shot world-model setting. The geometry diagnosis and related-work scope are recorded in `docs/reacher_geometry_plan.md`.

Both MAML and ordinary pretraining use the same new representation. Both retain 1,500 optimizer updates, the nine source tasks and 10,800 unique transitions, and 984,000 source-transition draws per training seed. Historical sample-stream digests match exactly for each learner and seed. Checkpoint policy, optimizer, clipping, MAML training adaptation, and physical-state loss are unchanged. The output head reduces trainable parameters from 5,126 to 4,996; this is not an exactly parameter-matched architecture contrast.

## Validation and fresh test

Checkpoint selection uses the original six checkpoint-validation tasks. Adaptation selection uses the same independent 12 validation tasks, three collections, 17 candidates, and mean/p95 objective with the original group harm guard. Final choices are shared across training seeds and shift groups:

| Learner | K | Original learning rate / steps | Structured learning rate / steps |
|---|---:|---:|---:|
| MAML | 20 | 0.01 / 20 | 0.05 / 10 |
| MAML | 100 | 0.05 / 20 | 0.05 / 20 |
| Pretraining + fine-tuning | 20 | 0.001 / 10 | 0.001 / 20 |
| Pretraining + fine-tuning | 100 | 0.01 / 5 | 0.05 / 10 |

The final test contains 24 previously unused physical configurations, eight in each shift group, and three independent collections: 864 episodes, of which 288 supply support pools and 576 supply query trajectories. All methods see identical supports and queries; K=20 supports are nested within K=100. All test episode seeds are disjoint from historical Reacher collections. Test specifications and selection hashes were committed before collection, and no choices were revised after test outcomes.

## Complete group comparison

Each cell reports **H100 mean / H100 p95**, lower is better. p95 is calculated over task/episode endpoints within each seed/collection/group, then collections are averaged within training seeds. The table averages the three seed results. Per-seed values, descriptive SDs, output-only projection, frozen models, and all additional metrics are retained in `results/reacher_structured_v1/test_diagnostics/summary.csv`.

| Shift group | K | Learner | Original | Recursive projection | Angular increments |
|---|---:|---|---:|---:|---:|
| Single-axis in-range | 20 | MAML | 0.25095 / 0.66683 | 0.17813 / 0.50027 | 0.15730 / 0.57146 |
| Single-axis in-range | 20 | Fine-tuning | 0.12659 / 0.42237 | 0.10931 / 0.38582 | 0.10442 / 0.39990 |
| Single-axis in-range | 100 | MAML | 0.15110 / 0.50618 | 0.11258 / 0.44702 | 0.10247 / 0.42398 |
| Single-axis in-range | 100 | Fine-tuning | 0.12500 / 0.42789 | 0.10755 / 0.38252 | 0.08692 / 0.36553 |
| Compositional in-range | 20 | MAML | 0.32380 / 1.04428 | 0.23950 / 0.77735 | 0.25954 / 0.91288 |
| Compositional in-range | 20 | Fine-tuning | 0.15720 / 0.50271 | 0.14268 / 0.52084 | 0.12998 / 0.53675 |
| Compositional in-range | 100 | MAML | 0.21864 / 0.83841 | 0.16707 / 0.64321 | 0.15735 / 0.62040 |
| Compositional in-range | 100 | Fine-tuning | 0.16413 / 0.54934 | 0.14512 / 0.54695 | 0.15074 / 0.74366 |
| Out-of-range | 20 | MAML | 0.59112 / 1.48839 | 0.48198 / 1.31101 | 0.42394 / 1.20186 |
| Out-of-range | 20 | Fine-tuning | 0.36002 / 0.89529 | 0.34575 / 0.91726 | 0.33006 / 0.91286 |
| Out-of-range | 100 | MAML | 0.33037 / 1.07459 | 0.28115 / 0.97087 | 0.23471 / 0.94598 |
| Out-of-range | 100 | Fine-tuning | 0.35431 / 0.92625 | 0.33635 / 0.88875 | 0.25379 / 1.03493 |

The rollout figure is `results/reacher_structured_v1/test_diagnostics/figures/rollouts.png` (also PDF). It is generated directly from saved experiment arrays, outside the manuscript directory.

## What the controls establish

**Geometry and feedback.** Output-only projection leaves predicted velocities exactly unchanged and preserves the raw recursion. Recursive projection changes future inputs. The validation intervention established an additional feedback benefit; structured prediction then improves angle and velocity errors on the fresh out-of-range test. Relative to raw MAML, H100 velocity NMSE changes from 0.30416 to 0.20922 at K=20 and from 0.16302 to 0.13706 at K=100. Wrapped angle MSE changes from 0.77865 to 0.66943 and from 0.47410 to 0.36321. Maximum structured unit-circle defect over every saved test prediction is 3.58e-7, consistent with floating-point rounding.

**Adaptation versus initialization.** Structured MAML's frozen out-of-range H100 mean is 0.69090. Adaptation lowers it to 0.42394 at K=20 and 0.23471 at K=100, reductions of 38.64% and 66.03%; all three seeds improve. Frozen and adapted predictors must both be retained because a large adaptation gain alone does not establish a better final predictor.

**Representation versus re-selection.** With the historical adaptation settings held fixed, structured MAML still reduces out-of-range H100 mean/p95 by 20.42%/11.64% at K=20. At K=100 the selected settings are identical for the old and new representations, so the 28.96%/11.97% gain does not depend on re-selecting target adaptation. At K=20, the larger selected-setting improvement includes both the representation and validation re-selection; holding adaptation fixed does not uniformly outperform recursive projection on both metrics.

**MAML versus ordinary fine-tuning.** With the same structured architecture at K=100 on out-of-range tasks, MAML lowers H100 mean by 7.52% and p95 by 8.60%. Mean improves in two of three paired seed averages and p95 in all three. At K=20, fine-tuning has the lower final mean and p95. Fine-tuning also benefits from the representation, so its benefits are not uniquely attributable to meta-learning.

## Supported scope and decision

The completed evidence supports a course-project contribution consisting of a geometry-preserving dynamics parameterization, a diagnostic intervention distinguishing output correction from recursive feedback, and a controlled analysis of how that representation interacts with few-shot adaptation. It supplies a concrete technical addition beyond applying MAML unchanged to a benchmark.

The results support improvement over original MAML and a conditional MAML advantage, not dominance across all controls. Recursive projection retains lower K=20 compositional mean/p95 and single-axis p95 than structured MAML. At K=100 out-of-range, projected fine-tuning retains lower p95 than structured MAML despite a higher mean. Three training seeds provide descriptive evidence only. The experiment measures state prediction under action sequences, not learned-control return or visual world modeling.

The next useful action is to discuss integrating this completed experiment into the report within the page limit. No additional model search is planned from these test outcomes, and no report or slide has been edited.

## Verification and reproduction

- Six targeted tests pass, including a finite-difference check of the second-order meta-gradient, source-normalization consistency, unit-circle preservation after adaptation and 100 recursive steps, and query-label independence.
- All six trained models match historical sample-stream digests and draw counts. Training logs verify 1,500 updates and the minimum-validation-score checkpoint.
- All 3,888 validation diagnostic records exactly replay corresponding archived candidate/intervention records.
- All 7,776 test records were audited against saved predicted states and original query targets. Within-cell p95 values, data hashes, checkpoint hashes, and support identities were checked.
- Historical report, slides, source datasets, and checkpoints remain unchanged.

Commands use the project `.venv` and run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_structured --smoke
.\.venv\Scripts\python.exe -m adaptive_world_models.reacher_structured
.\.venv\Scripts\python.exe scripts/evaluate_reacher_structure.py --seal
# Commit the selection seal before proceeding to the fresh test.
.\.venv\Scripts\python.exe scripts/evaluate_reacher_structure.py --role validation
.\.venv\Scripts\python.exe scripts/evaluate_reacher_structure.py --role test
.\.venv\Scripts\python.exe scripts/analyze_reacher_structure.py --role test
```

Training and evaluation refuse to overwrite their run directories. Reproduction requires the archived original checkpoints and data or their reproduction from the historical protocols, plus fresh output directories. Re-running the figure/audit script uses existing arrays without collecting data or changing trained models. The smoke output is developmental and is not included among the three trained replications.
