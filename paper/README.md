# Course Report

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Zeqi Li, Shengnan Cai, and Zhaotan Lin · CUHK CSCI5150

[Read the PDF](report_draft.pdf) · [LaTeX source](main.tex) · [Bibliography](references.bib)

The nine-page English report connects a sine-regression positive control,
Cartpole source-exposure matching, Reacher training-budget controls, and a
geometry-preserving dynamics model trained with exact second-order MAML.
The main technical addition predicts angular increments and is evaluated
against residual models, output-only projection, recursive projection, and
ordinary fine-tuning. General limitations are collected in the Discussion;
measured advantages and their conditions remain in the corresponding results.

The 1 December 2026 revision integrates the completed three-seed structure
experiment, including 24 fresh test tasks and three independent collections.
The earlier Reacher budget test and the newer structure test remain distinct.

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

To regenerate the historical numerical assets, use `scripts/build_course_report_assets.py`
only after restoring the raw artifacts listed in the
[reproduction guide](../docs/reproduction.md#regenerate-manuscript-assets).
Then run `scripts/build_structured_report_assets.py` with the project `.venv`
to generate the compact Cartpole table, structure-comparison table, and fresh-test
rollout figure and update the evidence manifest. The latter script requires the
preserved structured-test trace arrays and verifies their hashes before plotting.
It does not train or evaluate a model. The current figures and tables are already versioned.

## Evidence map

| Report component | Detailed record | Compact results |
| --- | --- | --- |
| Sine few-shot adaptation | [Protocol and findings](../docs/archive/sinusoid_reproduction_results.md) | [Summary](../results/sinusoid_reproduction_v1/summary.csv) |
| Cartpole source-exposure control | [Protocol and findings](../docs/archive/cartpole_fairness_results.md) | [Test summary](../results/cartpole_fairness_v1/test/summary.csv) |
| Reacher training-budget control | [Protocol and findings](../docs/archive/reacher_budget_results.md) | [Test summary](../results/reacher_budget_v1/test/summary.csv) |
| Reacher geometry intervention | [Protocol and findings](../docs/reacher_geometry_results.md) | [Validation summary](../results/reacher_geometry_v1/summary.csv) |
| Reacher angular-increment model | [Protocol and findings](../docs/reacher_structured_results.md) | [Fresh-test summary](../results/reacher_structured_v1/test_diagnostics/summary.csv) |
| Development diagnostics | [Archive index](../docs/archive/README.md) | [Results index](../results/README.md) |
| Related work | [Literature matrix](../docs/literature_matrix.md) | [Bibliography](references.bib) |

[evidence_manifest.json](evidence_manifest.json) records 32 evidence-source hashes,
six structured-test trace/index hashes, and historical checkpoint-exposure checks.
[quality_checks.json](quality_checks.json) records compilation, numerical
consistency, and visual review of the current PDF.
[claim_checks.json](claim_checks.json) records the recomputed percentage claims
and evidence-preservation checks. Historical tables and figures
remain versioned. The current report uses `tables/cartpole_summary.tex`,
`tables/reacher_structure.tex`, and `figures/reacher_structure.pdf` alongside
the unchanged sine table.

The manuscript is an AI-assisted course draft awaiting final author review.
The PDF contains its preparation disclosure. Repository organization changes do
not alter the report or its experimental conclusions.
