# Conservative Adaptation: Fresh-Test Results and Cartpole Closure

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Mode: bounded experiment and descriptive validation
- Date: 2026-10-24
- Status: validation and fresh-task testing completed; Cartpole method iteration closed
- Execution source: `e1a6b574258841885c8c0fc013d73563ed9c193d`
- Selection sealed before testing: `7f79da61c8fde669d3f8da0a617a3195ab60ed33`

## Decision

Conservative endpoint updates improve MAML's aggregate out-of-range K=20 H100
mean and tails, but **fail the predeclared consistency and transfer gate**. One
training seed and one collection have worse means, and in-range single-factor
and combination means deteriorate substantially. Ordinary fine-tuning passes
the same gate. Preserve that positive baseline result; the intervention is not
a demonstrated MAML-specific contribution.

Following the [fixed stopping rule](cartpole_conservative_plan.md), close Cartpole
method iteration and begin a bounded Reacher transfer pilot. Do not expand the
fraction grid or tune another Cartpole variant on these test results. The shared
MAML implementation retains its sine positive control and conditional Cartpole
few-shot benefits; this result limits the claim of robust recursive extrapolation.

## Intervention and selection

All six nine-task MAML/pooled checkpoints for trained seeds 0/1/2, normalization,
and source training remain fixed. First compute the original .1/20 update, then
retain a fraction lambda of its parameter displacement. Fractions are
0, .1, .25, .5, .75, and 1, with exact zero/full endpoints. This is an endpoint
restriction relative to each model's full update, not an absolute shared norm cap,
gradient clipping, or a smaller inner learning rate. The source model is not mutated.

Collect 18 new validation configurations (six per shift type) and 28 new test
configurations (8 single, 12 combination, 8 out-of-range), with three independent
support/query collections each. Task pairs and trajectory streams are disjoint
from historical data and between splits. These are fresh pairs in the existing
parameter family, not a novel shift family. Validation includes out-of-range
examples; selection is not blind to the existence of extrapolation.

Each task/collection has four support-pool and eight query episodes of 100 steps.
K=20/100 are nested, matched across models. Total collection is 165,600 transitions:
64,800 validation and 100,800 test. The K-shot label budget excludes the cost of
collecting the 400-transition candidate support pool and query trajectories.

The validation score equally weights three groups and their H100 mean/p95 ratios
to full adaptation. A candidate must not increase the mean cell maximum in any
group. One fraction is selected per method/K, shared across all seeds and tasks.
All candidates and the selection seal were committed before test collection.
The test evaluates only frozen, full, and selected variants, with no test sweep.

| Method | K=20 selected fraction | K=100 selected fraction |
| --- | ---: | ---: |
| MAML | 0.50 | 1.00 |
| Ordinary fine-tuning | 0.25 | 0.50 |

For MAML K=100, fractions .5 and .75 improve out-of-range validation scores but
increase the single-factor mean maximum by 56.1% and 21.4%, respectively. The
maximum guard therefore retains the full update, despite a favorable partial
score elsewhere. This is a selection-rule consequence, not a test-based override.

![Validation choices](../../results/cartpole_conservative_selection_v1/validation_selection.png)

## Primary result: out-of-range K=20

State NMSE uses the original source state scale. H100 is endpoint error, not a
time sum. Tails pool 64 query episodes within each seed/collection, then average
collections within a seed. Values below are mean +/- sample SD across three
trained seeds. The maximum is an average of cell maxima, not the largest episode.
The nine seed/collection cells are not nine independently trained models.

| Method | Variant | H100 mean | Episode p95 | Mean cell maximum |
| --- | --- | ---: | ---: | ---: |
| MAML | Frozen | 1.7611 +/- 0.5924 | 5.8131 +/- 2.4126 | 11.5549 +/- 2.6596 |
| MAML | Full | 1.3096 +/- 0.0475 | 5.5181 +/- 0.4840 | 19.1158 +/- 2.1189 |
| MAML | Selected 0.50 | 1.1669 +/- 0.2225 | 3.8584 +/- 0.7218 | 13.5747 +/- 1.8906 |
| Fine-tuning | Frozen | 1.2916 +/- 0.0294 | 3.3641 +/- 0.1356 | 7.7260 +/- 1.2373 |
| Fine-tuning | Full | 1.5627 +/- 0.1678 | 6.3316 +/- 0.4483 | 19.9839 +/- 2.9013 |
| Fine-tuning | Selected 0.25 | 1.1265 +/- 0.0354 | 3.1347 +/- 0.1876 | 9.2113 +/- 1.6123 |

MAML's selected fraction lowers mean by 10.90%, p95 by 30.08%, and mean maximum
by 28.99% relative to its full update. These positive aggregates do not satisfy
the predeclared condition that both mean and p95 improve in every seed and every
collection average. Fine-tuning lowers the three corresponding metrics by
27.91%, 50.49%, and 53.91%, passing those consistency checks and the other guards.

The selected fine-tuning baseline has lower aggregate H100 mean and both tails
than selected MAML at K=20. Its mean and p95 also improve over its frozen control,
although its maximum remains higher. Passing the gate does not establish that
every metric, environment, or individual episode improves.

## Why the MAML gate fails

Exactly five of the 26 predeclared checks fail:

| Check | Full update | Selected update | Consequence |
| --- | ---: | ---: | --- |
| Seed 1, out-of-range K=20 H100 mean | 1.35694 | 1.37276 | Mean increases in one trained seed |
| Collection 3, out-of-range K=20 H100 mean | 0.92171 | 0.95853 | Mean increases in one fresh collection |
| Single-factor K=20 H100 mean | 0.42308 | 0.65101 | 53.87% increase, exceeding the 5% harm guard |
| Single-factor K=20 p95 | 1.73633 | 2.37647 | 36.87% increase, exceeding the 5% harm guard |
| Combination K=20 H100 mean | 0.56095 | 0.65571 | 16.89% increase, exceeding the 5% harm guard |

All seed and collection p95 comparisons in the primary group improve; the
aggregate maximum and frozen mean/p95 guards also pass. Thus this is a partial
benefit with substantial transfer costs, not an entirely ineffective intervention.
The thresholds are practical stopping rules, not significance tests. No exception
was added after observing these failures.

## K=100 and local-versus-recursive behavior

| Method | Variant | H100 mean | p95 | Mean cell maximum |
| --- | --- | ---: | ---: | ---: |
| MAML | Frozen | 1.7611 | 5.8131 | 11.5549 |
| MAML | Full = selected 1.00 | 1.0476 | 7.1120 | 14.8534 |
| Fine-tuning | Frozen | 1.2916 | 3.3641 | 7.7260 |
| Fine-tuning | Full | 1.3470 | 8.4736 | 16.1147 |
| Fine-tuning | Selected 0.50 | 1.0431 | 3.4486 | 10.6169 |

The MAML K=100 selected rows exactly equal full adaptation; no improvement can
be attributed to shrinkage at this budget. The lower H100 mean at K=100 coexists
with a higher p95 than at K=20, so more support does not uniformly improve tails.

At out-of-range K=20, teacher-forced mean NMSE rises from 0.0005860 to 0.0007571
under MAML shrinkage and from 0.0006442 to 0.0009235 under fine-tuning shrinkage.
Both remain below their frozen controls, but sacrifice some local accuracy for
better final-horizon behavior. MAML AUC/100 changes from 0.36655 to 0.36971,
slightly worsening despite lower H100; fine-tuning AUC/100 improves from 0.45152
to 0.40511. This is not an improvement at every prediction horizon.

![Fresh-test mean and tails](../../results/cartpole_conservative_v1/test_mean_and_tails.png)

![Recursive curves](../../results/cartpole_conservative_v1/test_error_curves.png)

The retained signed error decomposition remains a diagnostic identity, not a
causal attribution. Endpoint interpolation is a controlled intervention on the
deployed parameter vector, but it does not uniquely identify why training learned
an unstable update or whether geometry, source coverage, and support information
contribute. Those questions are not grounds for another unbounded Cartpole sweep.

## Integrity, cost, and reproduction

- Full execution began only after 73 tests passed and a two-collection, validation-only
  smoke completed. Three additional stopping-gate tests passed before independent
  testing, including a case where a good grand mean hides a bad collection.
- Validation: 3,888 case records, 3,110,400 episode-step outputs, 127.000 seconds.
- Test: 3,024 case records, 2,419,200 episode-step outputs, 125.594 seconds.
- CPU, one PyTorch thread, deterministic algorithms. Source training is reused;
  these times exclude analysis, publication, and the original source training.
- Checkpoint, model-state, normalization, execution-code, and dataset hashes remain
  unchanged. All validation choices were recomputed when checking the test seal.
- All raw trace values are finite. Maximum scaled decomposition residuals are
  2.543e-7 in validation and 2.906e-7 in test. Step-one errors coincide exactly.
- All 324 validation and 504 test frozen-control groups are invariant to K.
  Equal-strength variants coincide exactly. Actual parameter displacement norms
  match the specified fraction of the full norm within float32 tolerance.
- Both test figures and the validation figure were inspected. Compact artifacts
  preserve all case/episode summaries, complete aggregate time/component curves,
  selections, paired contrasts, seed/collection tables, gate checks, and hashes.
  Raw datasets, checkpoints, and full traces remain local.
- Independent reaggregation from archived episode/case records reproduces all
  1,008 validation and 504 test means and sample SDs. Every archive checksum passes.

The [selection archive](../../results/cartpole_conservative_selection_v1) was published
before test collection. The [test archive](../../results/cartpole_conservative_v1)
contains the complete `decision_gate.json`; all failed checks remain visible.
Reanalyze existing local runs into new directories with:

```powershell
.\.venv\Scripts\python.exe scripts/analyze_conservative.py validation --output results/cartpole_conservative_selection_reanalysis_v2
.\.venv\Scripts\python.exe scripts/analyze_conservative.py test --output results/cartpole_conservative_reanalysis_v2
```

Full deterministic recollection requires the recorded source revision, retained
source models/data, and a separate checkout. Historical-stream audits reject
reuse in this populated workspace. Later work may add modules without changing
the sealed execution files; the original full test entry point retains its strict
selection contract.

## Interpretation audit and handoff

All 11 statistical fallacy categories were checked: group/seed/collection reporting
addresses Simpson's and ecological inference; retaining all planned outcomes
addresses selection/Berkson and survivorship; no conditioning on successful cases
enters primary analysis (collider risk); denominators and tail populations are
explicit (base-rate risk); new tasks are not credited as model improvement
(regression to the mean); the predeclared K=20 gate and fixed candidate grid limit
look-elsewhere and forking-path effects; neither the algebraic decomposition nor
error associations are interpreted as causal mechanisms or reverse causality.
There are no p-value, population-variance, novelty, or control-performance claims.

Cartpole now supports a defensible application comparison: few-shot benefits are
conditional, local accuracy and recursive robustness differ, and a simple baseline
can benefit more from conservative adaptation than MAML. Reacher is the next
environment because it offers controlled hidden actuator variation and modest
resource demands, not because it is expected to make MAML win. Its initial pilot
will use validation data only; later final claims require a frozen protocol and
independent test tasks and collections.
