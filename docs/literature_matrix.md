# Literature Matrix

| Work | Role in this project | Difference from our current implementation | Reading status |
| --- | --- | --- | --- |
| Finn et al., ICML 2017, MAML | Initialization optimized for post-update performance | We implement supervised transition regression | Sine setting and pinned official code reviewed in the positive-control study; broader project review remains |
| Nagabandi et al., ICLR 2019, Learning to Adapt | Closest prior work on meta-learned dynamics adaptation | We initially evaluate prediction under explicit factor splits, without the full control loop | Primary paper identified; detailed comparison pending |
| Lee et al., ICML 2020, Context-aware Dynamics Model | Context inference as an alternative to gradient adaptation | Small learned-context diagnostic implemented; not a reproduction of the published system | Primary paper identified; detailed review pending |
| DeepMind Control Suite | Official simulation foundation | Physical interventions and few-shot splits are custom | Official source inspected |

Do not interpret this initial reading list as a comprehensive literature review or proof of a research gap. Add exact claims and paper sections as the review progresses.


Course completion priority: finish the focused primary-source review before claiming a comprehensive related-work section. See `course_project_completion.md`; no new method sweep is required to fill this writing gap.
