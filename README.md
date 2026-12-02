# Few-Shot Dynamics Adaptation for State-Based World Models with MAML

**Zeqi Li · Shengnan Cai · Zhaotan Lin**

The Chinese University of Hong Kong · CSCI5150 Course Project

[Report](paper/report_draft.pdf) · [Presentation](presentation/README.md) · [Results](docs/results.md) · [Reproduction](docs/reproduction.md) · [Research archive](docs/archive/README.md)

How quickly can a learned world model adapt when the physical environment changes?
We study exact second-order MAML for action-conditioned state prediction, using
sine regression as a few-shot learning positive control and DeepMind Control
Suite Cartpole and Reacher as dynamics tasks. The central comparison is pooled
pretraining followed by ordinary fine-tuning, with unadapted models retained as
controls.

The world model predicts observed state transitions and generates open-loop
trajectories under recorded actions. We develop a geometry-preserving angular
predictor for Reacher and examine how state representation, source training,
support-set size, and prediction horizon affect adaptation.

## Main findings

| Study | Controlled comparison | Finding |
| --- | --- | --- |
| Sine regression | Equal source-label counts; K=5/10/20 | MAML reduces test MSE by 74.8-93.1% after five validation-tuned updates. |
| Cartpole | Matched full source-draw budgets; K=100, combination shifts | MAML reduces 100-step mean error by 24.85% and p95 by 8.79% relative to fine-tuning. |
| Reacher training budget | 300 versus 1,500 available updates; fixed data, model, and loss | MAML's 100-step mean error improves by 47.41-66.20% across groups and support budgets. |
| Reacher adaptation | Matched full source-draw budgets; K=100, out-of-range shifts | MAML reduces 100-step mean error by 10.68% relative to fine-tuning. |
| Reacher angular model | Matched training streams; fresh out-of-range tasks | Relative to residual MAML, H100 mean/p95 fall by 28.28%/19.25% at K=20 and 28.96%/11.97% at K=100. With the same angular architecture, MAML improves on fine-tuning at K=100. |

All studies use three training seeds. The final dynamics comparisons also use
three independent support/query collections. Ordinary fine-tuning performs better
at K=20; tail-error advantages vary across settings. The [results guide](docs/results.md)
reports the paired numbers, variability, and interpretation of each comparison.

![Fresh Reacher test: angular geometry and recursive prediction](paper/figures/reacher_structure.png)

*Reacher: adaptation improves MAML over its frozen initialization at both support
budgets; its competitive 100-step advantage emerges at K=100.*

## Get started

Clone this repository with Git, including its history; the tests verify some
protocols against pinned commits. Python 3.12 is the tested environment.
From the repository root on Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m adaptive_world_models.sinusoid --config configs/sinusoid_reproduction.json --output outputs/sine_smoke --smoke
```

The smoke run checks the sine training path with one seed and 100 updates. It
uses source/validation data and does not evaluate test predictions. Choose a new
output directory for each run. CPU execution is sufficient for these checks.
See [installation and full reproduction](docs/reproduction.md) for other platforms,
the recorded dependency lock, and the complete sine experiment.

## What is included

| Location | Contents |
| --- | --- |
| [paper/](paper/README.md) | English report, LaTeX source, bibliography, figures, and evidence manifest |
| [presentation/](presentation/README.md) | Course presentation materials, English speaker script, Q&A notes, and editable slide source |
| [src/adaptive_world_models/](src/adaptive_world_models) | Shared MAML, training, evaluation, simulation, and experiment runners |
| [configs/](configs) | Experiment protocols, task splits, seeds, and budgets |
| [scripts/](scripts) | Result analysis and manuscript asset generation |
| [tests/](tests) | Meta-gradient, data separation, physical replay, and training-consistency checks |
| [results/](results/README.md) | Versioned result tables, selection records, audits, and figures |
| [docs/](docs/README.md) | Results, reproduction instructions, literature, and historical experiment records |

The report and archived results can be inspected directly from a clone. The sine
experiment generates its own data. Full historical Cartpole/Reacher replay and
manuscript asset regeneration additionally require the recorded raw trajectories
and model checkpoints, which are not bundled in Git. The reproduction guide
lists these dependencies and the preserved execution revisions.

## Evaluation design

Source, validation, and test configurations are separated. Support and query
transitions come from disjoint episodes, and each method receives the same
support samples and query trajectories. Normalization is fitted on source data;
checkpoints and adaptation settings are selected on validation tasks. We measure
one-step prediction, 100-step endpoint error, and error tails. Full source-draw
budgets and computational costs are reported separately.

## References and attribution

The project implements the MAML formulation of
[Finn, Abbeel, and Levine (2017)](https://proceedings.mlr.press/v70/finn17a.html)
and builds on the [DeepMind Control Suite](https://github.com/google-deepmind/dm_control).
[Meta-learned dynamics adaptation](https://arxiv.org/abs/1803.11347) motivates the
application. See the [literature matrix](docs/literature_matrix.md) and
[report bibliography](paper/references.bib) for the full related-work context.

The completed course-project study is documented in the report, which includes
its preparation disclosure.
