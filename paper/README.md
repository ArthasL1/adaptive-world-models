# Course Report

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Zeqi Li, Shengnan Cai, and Zhaotan Lin · CUHK CSCI5150

[Read the PDF](report_draft.pdf) · [LaTeX source](main.tex) · [Bibliography](references.bib)

The nine-page English report connects a sine-regression positive control,
Cartpole source-exposure matching, and a Reacher training-budget comparison.
It studies the adaptation of observed-state dynamics and recursive world-model
prediction. General limitations are collected in the Discussion; measured
advantages and adverse results remain in their corresponding experiments.

## Build the report

All figures, tables, and bibliography files needed for compilation are included.
With Tectonic installed, run from the repository root:

```powershell
New-Item -ItemType Directory -Force build/paper | Out-Null
tectonic paper/main.tex --outdir build/paper
```

The output is `build/paper/main.pdf`. Compilation requires no simulation data or
model checkpoints. A standard LaTeX/BibTeX installation can also build `main.tex`
from this directory. The included style is the unmodified
[official NeurIPS 2025 template](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip),
used in preprint mode. The course format allows nine pages including references
and no appendix.

To regenerate the numerical assets, use `scripts/build_course_report_assets.py`
only after restoring the raw artifacts listed in the
[reproduction guide](../docs/reproduction.md#regenerate-manuscript-assets).
The current figures and tables are already versioned.

## Evidence map

| Report component | Detailed record | Compact results |
| --- | --- | --- |
| Sine few-shot adaptation | [Protocol and findings](../docs/archive/sinusoid_reproduction_results.md) | [Summary](../results/sinusoid_reproduction_v1/summary.csv) |
| Cartpole source-exposure control | [Protocol and findings](../docs/archive/cartpole_fairness_results.md) | [Test summary](../results/cartpole_fairness_v1/test/summary.csv) |
| Reacher training-budget control | [Protocol and findings](../docs/archive/reacher_budget_results.md) | [Test summary](../results/reacher_budget_v1/test/summary.csv) |
| Development diagnostics | [Archive index](../docs/archive/README.md) | [Results index](../results/README.md) |
| Related work | [Literature matrix](../docs/literature_matrix.md) | [Bibliography](references.bib) |

[evidence_manifest.json](evidence_manifest.json) records 19 input hashes and
checkpoint-exposure checks used in preparing the report.
[quality_checks.json](quality_checks.json) records compilation, numerical
consistency, and visual review of the current PDF. The historical Cartpole table
`tables/cartpole.tex` is retained by the asset generator; the report uses
`tables/cartpole_fairness.tex` for the final comparison.

The manuscript is an AI-assisted course draft awaiting final author review.
The PDF contains its preparation disclosure. Repository organization changes do
not alter the report or its experimental conclusions.
