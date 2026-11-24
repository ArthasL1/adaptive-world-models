# Course presentation

**Few-Shot Dynamics Adaptation for State-Based World Models with MAML**

Zeqi Li, Shengnan Cai, and Zhaotan Lin

The presentation uses nine minutes for the research talk and one minute for questions. Slides 1-10 cover the main narrative, slide 11 is the question screen, and slides 12-14 provide backup results and research context.

- [English speaker script](speaker_script.md): complete narration, slide timings, and delivery cues.
- [Question preparation](qa_notes.md): short answers to likely questions and precise metric definitions.
- [Narration source](talk.json): structured timing, notes, and evidence references.
- [Chart and table data](data.json): values extracted from the final archived result summaries, including seed standard deviations and source hashes.
- [Slide builder](build_slides.mjs): editable slide content for the connected Artifact Session.

The editable deck is saved in the author's ChatGPT Spaces account with Page ID `page_6c0a2a1ff6c481919d7add860161a0f7`. The viewer can export a PowerPoint `.pptx`, including speaker notes. Access to the personal deck is separate from access to this repository. The repository includes the English narration and source material rather than a public deck-sharing link.

## Talk structure

| Slides | Purpose | Time |
| --- | --- | --- |
| 1-2 | Research question and world-model application | 0:00-1:20 |
| 3-4 | MAML, baseline, and paired evaluation | 1:20-3:20 |
| 5 | Sine-regression positive control | 3:20-4:15 |
| 6 | Cartpole under matched source exposure | 4:15-5:20 |
| 7-8 | Reacher training budget and extrapolation | 5:20-7:25 |
| 9-10 | Recursive prediction and conclusions | 7:25-9:00 |
| 11 | Questions | 9:00-10:00 |

The talk emphasizes supported gains while keeping the conditions attached to each comparison. The budget chart compares extended MAML training with short-budget MAML. The Cartpole and Reacher adaptation charts compare MAML with ordinary fine-tuning. The full backup tables include every final task group and both support budgets.

## Refresh the source materials

From the repository root:

```powershell
.\.venv\Scripts\python.exe presentation/prepare_deck.py
```

This reads existing result CSVs and regenerates `data.json` and `speaker_script.md`. It runs no experiment. Edit narration in `talk.json` before regenerating the script. The declared main-slide durations must total 540 seconds.

For an Artifact Session connected to a new blank presentation, import `build_slides.mjs`, read `talk.json` and `data.json`, and call the exported `buildSlides` callback with input `{ talk, data, from, to, qaText }`, where `qaText` is the content of `qa_notes.md`. Indexes are zero-based and inclusive. Start with `{ from: 0, to: 0 }` for the cover, then append remaining slides in small batches. The builder uses native charts and tables. Connect to the saved Page for any revision of the existing deck rather than creating another copy.

Rehearse the talk aloud and adjust pacing before presenting. The planned durations are not measured speaking times. Confirm team speaking roles and repository/deck access before the class session.
