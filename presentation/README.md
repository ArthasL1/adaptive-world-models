# Course presentation

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Zeqi Li, Shengnan Cai, and Zhaotan Lin

The presentation uses nine minutes for the research talk and one minute for questions. Slides 1-10 cover the main narrative. Slides 11-13 briefly display the complete results and research context, with ten seconds allocated to each. Slide 14 is the final Thank you / Questions screen.

- [English speaker script](speaker_script.md): complete narration, slide timings, and delivery cues.
- [Question preparation](qa_notes.md): short answers to likely questions and precise metric definitions.
- [Narration source](talk.json): structured timing, notes, and evidence references.
- [Chart and table data](data.json): values extracted from the final archived result summaries, including seed standard deviations and source hashes.
- [Slide builder](build_slides.mjs): editable slide content for the connected Artifact Session.
- [Scientific figure export](export_figures.py): reproducible plots from the archived experiment summaries.
- [Figure provenance](figure_manifest.json): source hashes, plotted records, and template asset hashes.

The editable deck is saved in the author's ChatGPT Spaces account with Page ID `page_6c0a2a1ff6c481919d7add860161a0f7`. The viewer can export a PowerPoint `.pptx`, including speaker notes. Access to the personal deck is separate from access to this repository. The repository includes the English narration and source material rather than a public deck-sharing link.

## Talk structure

| Slides | Purpose | Time |
| --- | --- | --- |
| 1-2 | Research question and world-model application | 0:00-1:10 |
| 3-4 | MAML, baseline, and paired evaluation | 1:10-3:00 |
| 5 | Sine-regression positive control | 3:00-3:50 |
| 6 | Cartpole under matched source exposure | 3:50-4:55 |
| 7-8 | Reacher training budget and extrapolation | 4:55-7:00 |
| 9-10 | Recursive prediction and conclusions | 7:00-8:30 |
| 11-13 | Complete comparisons and research context | 8:30-9:00 |
| 14 | Thank you / Questions | 9:00-10:00 |

The talk emphasizes supported gains while keeping the conditions attached to each comparison. The training-budget figure shows validation curves and selected checkpoints for both methods. Its accompanying fresh-test statistic compares extended MAML training with short-budget MAML. The Cartpole and Reacher adaptation figures compare MAML with ordinary fine-tuning. The complete tables include every final task group and both support budgets. Show each overview briefly and state its main point without reading every number.

## Template and scientific figures

The deck follows the user-supplied `D:/CUHK/Template/ppt-template/2025-cuda-ppt.pptx`: a 960 × 600 (16:10) canvas, Palatino Linotype typography, purple and gold title bands, and the original CUHK cover artwork and crest. The two original image assets are stored in `template_assets/`. The slide builder recreates the measured layout with editable text and tables. It does not copy the template author's sample research content or personal details.

Result figures are embedded scientific images with their original axes, legends, and uncertainty conventions. Their underlying data and generating code remain in the repository.

| Slide | Figure | Provenance |
| --- | --- | --- |
| 5 | Sine adaptation at K=5, 10, and 20 | `figures/sine_adaptation.png`, exported from `results/sinusoid_reproduction_v1/summary.csv` |
| 6 | Cartpole K=100 mean and p95 for every task group | `figures/cartpole_fairness.png`, exported from `results/cartpole_fairness_v1/test/summary.csv` |
| 7 | Reacher training and checkpoint selection | Unmodified manuscript Figure 1, `paper/figures/training_budget.png` |
| 8 | Reacher frozen and adapted rollout curves | Unmodified manuscript Figure 2, `paper/figures/reacher_rollouts.png` |

The sine and Cartpole exports select panels for projection using the same archived summaries and plotting conventions as the existing experiment analysis scripts. Their PDF versions are included in `figures/`. The original experiment figures and manuscript figures remain unchanged. Slides 9, 11, and 12 use editable tables of the archived metrics.

## Refresh the source materials

From the repository root:

```powershell
.\.venv\Scripts\python.exe presentation/prepare_deck.py
.\.venv\Scripts\python.exe presentation/export_figures.py
```

The first command reads existing result CSVs and regenerates `data.json` and `speaker_script.md`. The second regenerates the two presentation figures, extracts the original template images, and records their provenance. It requires the template at the path above. The checked-in figures and template assets are sufficient to build the slides without that external file. Neither command runs an experiment. Edit narration in `talk.json` before regenerating the script. The declared content-slide durations must total 540 seconds. The current spoken script contains approximately 1,086 words.

For an Artifact Session, import `build_slides.mjs`, read `talk.json` and `data.json`, and call the exported `buildSlides` callback with input `{ talk, data, root, from, to, qaText }`, where `root` is the absolute repository path and `qaText` is the content of `qa_notes.md`. Indexes are zero-based and inclusive. Start with `{ from: 0, to: 0 }` for the cover, then process remaining slides in small batches. The builder uses scientific image files and native tables. It updates existing slides in place, retaining their IDs. Connect to the saved Page for any revision of the existing deck rather than creating another copy.

Rehearse the talk aloud and adjust pacing before presenting. The planned durations are not measured speaking times. Confirm team speaking roles and repository/deck access before the class session.
