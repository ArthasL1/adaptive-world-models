# Course Report Draft

## Scope and decision

The canonical English manuscript is `main.tex`, with bibliography
`references.bib` and compiled deliverable `report_draft.pdf`. It follows the
course's ML application route and the required Abstract, Introduction, Related
Work, Proposed Methodology/Solution, Experiment, and Conclusion structure.

Close broad method and environment exploration. The evidence supports a useful
application story: a sine positive control, conditional Cartpole observations,
and a source-draw-matched Reacher budget experiment. State-structure experiments
have not been run. No new training or test collection was performed for this draft.

One targeted control would strengthen the final Cartpole comparison. MAML and
pooled pretraining used equal unique data and optimizer updates but unequal
source draws (984,000 versus 576,000 per seed). All six checkpoint counters were
verified. A future pooled exposure control should keep the same source arrays,
architecture, loss, 1,500 update budget, and seeds, and increase its per-task batch
from 96 to 164 transitions. Both old and new arms should use validation-only
checkpoint/adaptation selection under a recorded policy and a sealed fresh paired
test. This is a proposed control, not a completed experiment. Equal draws still
do not equalize compute or the roles of inner/outer targets.

The draft already discloses this limitation and uses Reacher for its strongest
controlled application claim. A favorable result is not a prerequisite for
retaining an experiment. Course acceptance and grading remain the instructor's
decision; presentation and submission are separate remaining deliverables.

## Evidence map

| Manuscript claim | Preserved evidence |
| --- | --- |
| Sine few-shot gains and fixed-rate instability | `../docs/sinusoid_reproduction_results.md`, `../results/sinusoid_reproduction_v1/summary.csv` |
| Nine-task Cartpole adaptation and frozen baselines | `../results/cartpole_replication_v1/summary.csv`; fresh collections on an inspected physical grid |
| Conservative adaptation fails the MAML consistency gate | `../docs/cartpole_conservative_results.md`, `../results/cartpole_conservative_v1` |
| Unequal Cartpole source exposure | `evidence_manifest.json`, checkpoint counters, `../configs/cartpole_diversity.json`, source training loop |
| Paired Reacher budgets, conditional gains, and tails | `../docs/reacher_budget_results.md`, `../results/reacher_budget_v1/analysis/paired_comparisons.csv`, test summaries |
| Primary-source comparisons | `../docs/literature_matrix.md`, `references.bib` |

`../scripts/build_course_report_assets.py` produces all three numerical table
bodies, two scientific figures, and the source hash manifest from preserved
archives. The source-budget table is checked against the configs/checkpoint
counters. Rounding in manuscript tables does not replace the full-precision
archives. No uncertainty or significance claim is inferred from three seeds.

## Format and build

The unmodified style comes from the [official NeurIPS 2025 style archive](https://media.neurips.cc/Conferences/NeurIPS2025/Styles.zip).
Its SHA-256 is
`67a960f35da6fecb5a0ce0202fa400459f4c8bb6c294f1a3fdd82fbbd39244c2`.
Preprint mode shows the actual team names and does not claim conference acceptance.
The course PDF requires at most nine pages including references and no appendix.

The project-local Tectonic 0.17.0 executable is an ignored build helper, not a
system installation or experiment dependency. From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/build_course_report_assets.py
New-Item -ItemType Directory -Force .local/paper-build | Out-Null
.\.local\tex-tools\tectonic.exe paper/main.tex --outdir .local/paper-build --keep-logs --keep-intermediates
Copy-Item -LiteralPath .local/paper-build/main.pdf -Destination paper/report_draft.pdf
```

Other standard LaTeX/BibTeX installations can compile the same sources. The
built-in editor can open the `paper` folder and preview the remembered main file.
Rendering and draft-quality checks are recorded in `quality_checks.json`.

## Review status and remaining work

This is an AI-assisted draft, not an independently peer-reviewed manuscript.
Source checks cover the claims and sections documented in the literature matrix;
human full-paper reading is not attested. The draft states the assistance used.
Team members must verify the scientific claims, references, actual contributions,
and any applicable course disclosure policy before submission. Student IDs and
the assigned presentation date have not been provided.

The group/topic email and instructor approval have not been verified. The course
document gives a final PDF deadline of 6 December 2026 and a roughly ten-minute
in-person presentation including questions in weeks 12/13. No email or final
submission was sent during manuscript preparation.
