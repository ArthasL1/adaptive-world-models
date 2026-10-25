# Course Report Draft

**Title:** Few-Shot Dynamics Adaptation for State-Based World Models with MAML

## Scope and decision

The canonical English manuscript is `main.tex`, with bibliography
`references.bib` and compiled deliverable `report_draft.pdf`. It follows the
course's ML application route and the required Abstract, Introduction, Related
Work, Proposed Methodology/Solution, Experiment, and Conclusion structure.

The paper studies the dynamics component of state-based world models: a learned,
action-conditioned predictor of observed states, adapted from a small support
set and evaluated through open-loop rollouts. The abstract, introduction, and
discussion connect physical changes, model adaptation, and recursive error.
Perception learning, reward/termination prediction, planning, and policy learning
are outside the implementation. Prediction gains do not establish control gains.
The title, framing, and editorial revisions change no experiments or numerical conclusions.

Close broad method and environment exploration. The evidence supports a useful
application story: a sine positive control, a completed Cartpole source-exposure
control, and a Reacher budget experiment. State-structure experiments have not
been run. The last authorized experiment and its fresh test are complete.

Cartpole pooled-164 matches MAML's full source-draw budget (984,000 per seed),
retaining pooled-96 (576,000 draws), fixed data/model/loss, and 1,500 updates.
All old pooled replays are exact. Selection was committed before 28 new test
pairs and three independent collections. The inherited H10 checkpoint rule and
different selected iterations remain explicit limitations; equal full draws do
not equalize compute or inner/outer target roles.

At K=100, Cartpole MAML improves combination mean/p95 by 24.85%/8.79% against
matched fine-tuning, with all seed averages agreeing but mixed collections and
worse maximum error. Reacher retains its 10.68% out-of-range mean advantage.
Ordinary fine-tuning wins the primary K=20 comparisons. The report presents
conditional benefits with their boundaries. Presentation and submission remain.

## Editorial revision

The whole manuscript was reviewed for repetitive scope disclaimers and hesitant
framing. The abstract and introduction now state the application and empirical
contribution directly. Related work explains relationships to prior approaches;
results report measured comparisons and their interpretation. A separate
Discussion explains the implications for world-model prediction, followed by a
dedicated Limitations subsection for general scope and selection constraints.

The revision retains adverse evidence where it affects interpretation: the
K=20 fine-tuning advantage, variable tail comparisons, sine update instability,
and unsuccessful development controls. All numerical results, equations,
tables, figures, bibliography entries, and experimental artifacts are preserved.
The conclusion emphasizes the study's findings and evaluation lessons. The
revised PDF remains nine pages including references, using the unchanged course
format. This was an editorial revision; no new experiments were run.

## Evidence map

| Manuscript claim | Preserved evidence |
| --- | --- |
| Sine few-shot gains and fixed-rate instability | `../docs/sinusoid_reproduction_results.md`, `../results/sinusoid_reproduction_v1/summary.csv` |
| Final Cartpole mean/p95, frozen controls, exposure and retuning contrasts | `../docs/cartpole_fairness_results.md`, `../results/cartpole_fairness_v1/test/summary.csv`, `test_analysis/paired_comparisons.csv` |
| Conservative adaptation fails the MAML consistency gate | `../docs/cartpole_conservative_results.md`, `../results/cartpole_conservative_v1` |
| Historical mismatch and completed source-exposure control | `evidence_manifest.json`, nine checkpoint counters, `../configs/cartpole_fairness.json`, `../results/cartpole_fairness_v1/validation/training_audit.json` |
| Paired Reacher budgets, conditional gains, and tails | `../docs/reacher_budget_results.md`, `../results/reacher_budget_v1/analysis/paired_comparisons.csv`, test summaries |
| Primary-source comparisons | `../docs/literature_matrix.md`, `references.bib` |

`../scripts/build_course_report_assets.py` produces four numerical table bodies
(three used in the manuscript, with the old Cartpole table retained), two
scientific figures, and a manifest of 19 source-file hashes. The source-budget
table is checked against configs and checkpoint counters. Full-precision results
remain archived. Seed SD is descriptive; no significance is inferred from three
seeds. The separate Cartpole comparison figure is in its result archive.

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
