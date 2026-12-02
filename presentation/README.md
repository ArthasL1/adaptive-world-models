# Course presentation

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Zeqi Li, Shengnan Cai, and Zhaotan Lin

The course presentation is complete. These materials document the presentation stage; the [report](../paper/report_draft.pdf) also includes the subsequent angular-increment study.

The latest preserved local deck is `CSCI5150_Few_Shot_Dynamics_Adaptation_v21.pptx`, with 14 slides. Slide 2 introduces the Cartpole and Reacher control goals and challenges alongside the original simulator images, then presents world models as one established approach to planning and control. Slide 3 connects that approach to the project's dynamics prediction component and adaptation under physical change. The compact conclusion table reports 24.85% and 10.68% lower mean error in the specified Cartpole and Reacher settings with 100 support transitions. The teammate's shorter narration on slides 5-8 is preserved.

Use the [version-21 English script](speaker_script_v21.md) and [complete speaker notes](speaker_notes_v21.json). The [conclusion source](conclusion_v20.json) records the displayed claims, narration, and evidence. The [revised opening source](opening_v21.json) records the benchmark captions, world-model transition, narration, and attribution for slides 2-3. The [original world-model narration](world_model_slide_v17.json) retains the figure background. Slide 2 uses direct simulator renders; slide 3 uses the original forward-dynamics network detail from Figure 5 of Byravan et al. (2021); slide 4 uses original Figure 1 from Finn et al. The third slide illustrates physical-state and action inputs producing a next-state prediction. Its label identifies the architecture as a published example, while the notes distinguish it from our shared residual MLP. See the [figure provenance](forward_dynamics_figure_manifest.json) and [direct PDF extraction script](extract_forward_dynamics_figure.py).

The reproducible [V20 revision script](revise_v20.mjs) imports the saved V20 deck, checks its source hash, and updates slides 2-3 and their speaker notes. It preserves the original images, their aspect ratios, and the remaining slides. Set `RUNTIME_NODE_MODULES` to the bundled Node packages before running it. It writes a private draft and previews; exporting a rebuilt deck also requires the presentation finalizer. The English script contains approximately 1,545 spoken words.

| V21 slides | Purpose |
| --- | --- |
| 1 | Title and research question |
| 2-4 | Control goals and challenges, world-model dynamics adaptation, and MAML |
| 5-6 | Paired sine example and aggregate few-shot results |
| 7-8 | Cartpole source-exposure control and complete results |
| 9-11 | Reacher training budget, rollouts, and complete results |
| 12-13 | Prediction-horizon comparison and conclusion |
| 14 | Thank you / Questions |

V20 removed the repeated K=20 comparison from the conclusion and its spoken narration using the [V19 revision script](revise_v19.mjs); complete results remain on slides 8 and 11. V19 refocused the conclusion using the [V18 revision script](revise_v18.mjs) and [conclusion source](conclusion_v19.json). V18 merged the teammate's shorter narration on slides 5-8 using the [merge script](merge_v17_teammate.mjs); its [manifest](merge_v18_manifest.json) records the source hashes. V16 introduced the three-page opening using [this revision script](revise_v15.mjs) and [narration](opening_v16.json). V17 replaced its visual-world-model/control illustration with a state-dynamics predictor using [this revision script](revise_v16.mjs). V15 restored MAML's full name and removed the repeated overview from the teammate's V14 deck. Its [revision script](revise_v14.mjs), [script](speaker_script_v15.md), and [notes](speaker_notes_v15.json) remain as versioned history.

## Historical V13 builder

The material below documents the version-13 source builder and its 12-slide structure. Running `prepare_deck.py` or `build_slides.mjs` reproduces that historical version, not the teammate's subsequent layout edits. The local PowerPoint and versioned script above are the preserved presentation materials.

- [English speaker script](speaker_script.md): narration and figure-reading cues.
- [Question preparation](qa_notes.md): likely questions and metric definitions.
- [Independent-reading review](slide_review.md): completed page-by-page revisions and the complete-deck review.
- [Narration source](talk.json): slide keys, notes, and evidence references.
- [Chart and table data](data.json): archived results and source hashes.
- [Slide builder](build_slides.mjs): content for the connected Artifact Session and local export.
- [Scientific figure export](export_figures.py) and [provenance](figure_manifest.json): archived result plots and template assets.
- [Simulator-view export](export_environment_views.py) and [provenance](environment_view_manifest.json): direct simulator images.
- [Paired example provenance](example_view_manifest.json): original scientific image and native crop bounds.
- [MAML figure extraction](extract_maml_figure.py) and [provenance](method_figure_manifest.json): source PDF hash and crop coordinates.

The earlier editable deck is saved in the author's ChatGPT Spaces account with Page ID `page_6c0a2a1ff6c481919d7add860161a0f7`. That online version predates the teammate's changes. Personal deck access is separate from repository access. Versioned PowerPoint binaries are local deliverables rather than tracked source files.

## Talk structure

| Slides | Purpose |
| --- | --- |
| 1-2 | Research question and actual Cartpole/Reacher simulator views |
| 3 | MAML with original Figure 1, inner loop, and outer loop |
| 4 | Original paired sine-regression example: five points and five updates |
| 5 | Sine-regression positive control |
| 6-7 | Cartpole source-exposure control and complete results |
| 8-10 | Reacher training budget, adaptation, and complete results |
| 11 | Local accuracy versus recursive prediction and closing implication |
| 12 | Thank you / Questions |

The original MAML figure explains a shared initialization, task-specific adaptation, and meta-learning. A symbol key and two short annotations explain the original figure and the inner and outer loops. Slide 2 uses direct simulator views to introduce the physical tasks. Slide 4 displays a paired task from the original sine-regression experiment, making support points and adaptation visible. The physical evaluation setup and metric definitions appear with the Cartpole results; the complete tables state validation selection and disjoint support/query episodes. Frozen prediction is defined alongside the Reacher rollout curves. No custom explanatory flowcharts are used.

Slide 5 defines the sine tasks and maps each reduction to its support size. Slide 6 defines the physical-shift groups and matched source-exposure comparison. Slide 7 provides a table-reading key and distinguishes p95 from seed variability. Slide 8 explains the checkpoint markers and the within-MAML training-budget comparison. Slide 9 separates within-method adaptation gains from the comparison with fine-tuning and states both support-size outcomes. Slide 10 supplies the complete Reacher metric key, seed-variability convention, and the smaller, less consistent p95 difference. Slide 11 identifies the setting, input protocols, and baseline for the horizon-dependent ranking reversal. The narration closes on slide 11, followed directly by Thank you / Questions on slide 12. Research context and contribution details are available in the Q&A preparation and report. Full Cartpole and Reacher tables follow their respective result figures. Row highlights locate the principal positive results while retaining every task group and both support budgets. The report, experiments, and scientific conclusions are unchanged.

## Template and figures

The deck follows `D:/CUHK/Template/ppt-template/2025-cuda-ppt.pptx`: a 960 x 600 canvas, Palatino Linotype, purple and gold title bands, and the original CUHK cover and crest. Original assets are stored in `template_assets/`. The builder recreates the measured layout with editable text and tables.

| Slide | Figure | Provenance |
| --- | --- | --- |
| 2 | Cartpole and Reacher environment views | Direct RGB renders from the project simulators; [provenance](environment_view_manifest.json) |
| 3 | MAML conceptual illustration | Original Figure 1, PDF page 2 of [Finn et al. (2017)](https://proceedings.mlr.press/v70/finn17a/finn17a.pdf), directly rasterized at 600 dpi |
| 4 | Paired sine-regression fit | Native crops of original task-2 panels in `results/sinusoid_reproduction_v1/example_functions.png`; [provenance](example_view_manifest.json) |
| 5 | Sine adaptation at K=5, 10, and 20 | `figures/sine_adaptation.png`, exported from `results/sinusoid_reproduction_v1/summary.csv` |
| 6 | Cartpole K=100 mean and p95 | `figures/cartpole_fairness.png`, exported from `results/cartpole_fairness_v1/test/summary.csv` |
| 8 | Reacher training and checkpoint selection | Unmodified manuscript Figure 1, `paper/figures/training_budget.png` |
| 9 | Reacher frozen and adapted rollouts | Unmodified manuscript Figure 2, `paper/figures/reacher_rollouts.png` |

The MAML diagram retains the original labels, paths, and legend without redrawing or recoloring. The article caption and surrounding text are excluded; attribution appears on the slide and in the notes. Result images retain their axes, legends, and uncertainty conventions. Slides 7, 10, and 11 use editable result tables.

## Refresh source materials

From the repository root:

```powershell
.\.venv\Scripts\python.exe presentation/prepare_deck.py
.\.venv\Scripts\python.exe presentation/export_figures.py
.\.venv\Scripts\python.exe presentation/extract_maml_figure.py
.\.venv\Scripts\python.exe presentation/export_environment_views.py
```

The first command regenerates data and narration from existing summaries and `talk.json`. The second regenerates scientific plot exports and template assets, requiring the template at the path above. The third downloads the official MAML PDF if absent and extracts Figure 1 using Poppler `pdftoppm` on PATH. The fourth renders illustrative reset states from the project simulators without training or evaluating a model. No command runs a new quantitative experiment. Checked-in images are sufficient to build the deck without extracting them again.

The historical V13 script contains approximately 1,336 spoken words, with no assigned durations. For an Artifact Session, import `build_slides.mjs` and pass `{ talk, data, root, from, to, qaText }` to `buildSlides`, using the connected Page. Indexes are zero-based and inclusive. Eleven narrative records are followed by a separate closing script and cue in `talk.closing`. Process changes in small batches. The optional `assetBytes` map embeds the same original image bytes for a local PowerPoint export.
