# Course presentation

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Zeqi Li, Shengnan Cai, and Zhaotan Lin

This 19-slide explanatory draft prioritizes a clear introduction to MAML and a complete research narrative. It has no fixed delivery time. Compression for the course presentation will be considered after content review. Thank you / Questions remains the final slide.

- [English speaker script](speaker_script.md): complete narration and figure-reading cues.
- [Question preparation](qa_notes.md): short answers to likely questions and precise metric definitions.
- [Narration source](talk.json): slide keys, notes, evidence references, and the explicit untimed status.
- [Chart and table data](data.json): values extracted from the final archived result summaries, including seed standard deviations and source hashes.
- [Slide builder](build_slides.mjs): editable slide content for the connected Artifact Session.
- [Scientific figure export](export_figures.py): reproducible plots from the archived experiment summaries.
- [Figure provenance](figure_manifest.json): source hashes, plotted records, and template asset hashes.

The editable deck is saved in the author's ChatGPT Spaces account with Page ID `page_6c0a2a1ff6c481919d7add860161a0f7`. The viewer can export a PowerPoint `.pptx`, including speaker notes. Access to the personal deck is separate from access to this repository. The repository includes the English narration and source material rather than a public deck-sharing link.

## Talk structure

| Slides | Purpose |
| --- | --- |
| 1-3 | Research question, world-model dynamics, tasks, and labeled transitions |
| 4-6 | MAML intuition, meta-training, target adaptation, and baseline comparisons |
| 7-9 | Paired evaluation, prediction metrics, and the evidence sequence |
| 10 | Sine-regression positive control |
| 11-12 | Cartpole source-exposure control and complete results |
| 13-15 | Reacher training budget, adaptation, and complete results |
| 16 | The ranking reversal between local and recursive prediction |
| 17-18 | Research foundations, empirical contribution, and conclusions |
| 19 | Thank you / Questions |

The introduction defines a task, a labeled transition, support/query roles, and the distinction between source, validation, and test data. Editable diagrams show world-model prediction, MAML training, adaptation of both methods, and one-step versus recursive evaluation. Adaptation gains relative to a model's frozen initialization are distinguished from competitive gains over fine-tuning.

The training-budget figure shows validation curves and selected checkpoints for both methods. Its fresh-test statistic compares extended MAML training with short-budget MAML. The complete result tables follow their respective domains and retain every final group and both support budgets. A light row highlight locates each principal positive result without hiding the other comparisons. The report, experiment summaries, and scientific conclusions are unchanged.

## Template and scientific figures

The deck follows the user-supplied `D:/CUHK/Template/ppt-template/2025-cuda-ppt.pptx`: a 960 × 600 (16:10) canvas, Palatino Linotype typography, purple and gold title bands, and the original CUHK cover artwork and crest. The two original image assets are stored in `template_assets/`. The slide builder recreates the measured layout with editable text and tables. It does not copy the template author's sample research content or personal details.

Result figures are embedded scientific images with their original axes, legends, and uncertainty conventions. Their underlying data and generating code remain in the repository.

| Slide | Figure | Provenance |
| --- | --- | --- |
| 10 | Sine adaptation at K=5, 10, and 20 | `figures/sine_adaptation.png`, exported from `results/sinusoid_reproduction_v1/summary.csv` |
| 11 | Cartpole K=100 mean and p95 for every task group | `figures/cartpole_fairness.png`, exported from `results/cartpole_fairness_v1/test/summary.csv` |
| 13 | Reacher training and checkpoint selection | Unmodified manuscript Figure 1, `paper/figures/training_budget.png` |
| 14 | Reacher frozen and adapted rollout curves | Unmodified manuscript Figure 2, `paper/figures/reacher_rollouts.png` |

The sine and Cartpole exports select panels for projection using the same archived summaries and plotting conventions as the existing experiment analysis scripts. Their PDF versions are included in `figures/`. The original experiment figures and manuscript figures remain unchanged. Slides 12, 15, and 16 use editable tables of the archived metrics.

## Refresh the source materials

From the repository root:

```powershell
.\.venv\Scripts\python.exe presentation/prepare_deck.py
.\.venv\Scripts\python.exe presentation/export_figures.py
```

The first command reads existing result CSVs and regenerates `data.json` and `speaker_script.md`. The second regenerates the two presentation figures, extracts the original template images, and records their provenance. It requires the template at the path above. The checked-in figures and template assets are sufficient to build the slides without that external file. Neither command runs an experiment. Edit narration in `talk.json` before regenerating the script. The current spoken script contains approximately 1,908 words; no slide durations are assigned.

For an Artifact Session, import `build_slides.mjs`, read `talk.json` and `data.json`, and call the exported `buildSlides` callback with input `{ talk, data, root, from, to, qaText }`, where `root` is the absolute repository path and `qaText` is the content of `qa_notes.md`. Indexes are zero-based and inclusive. The 18 narrative records have stable content keys, followed by the closing slide. Process slides in small batches. The builder uses scientific image files, native tables, and editable method diagrams. It updates existing slides in place, retaining their IDs. Connect to the saved Page for revisions. For a local export, the optional `assetBytes` map embeds the same image bytes by repository-relative source path.

Review the full explanation first, then rehearse and choose what to compress for the course time limit. Confirm team speaking roles and repository/deck access before the class session.
