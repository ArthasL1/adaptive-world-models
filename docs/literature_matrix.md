# Focused Literature Matrix

Updated 25 October 2026 for the course report. Primary sources and the specified
sections were checked with AI assistance. This is a focused review, not a
systematic search or an attestation that every team member has read each paper.
Human reading and final author approval remain unverified. Bibliographic entries
are maintained in `../paper/references.bib`.

| Primary work | Supported claim and checked scope | Relationship to this project |
| --- | --- | --- |
| [Finn, Abbeel, and Levine, ICML 2017](https://proceedings.mlr.press/v70/finn17a.html), Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks | Metadata, method, and sine setting; the prior positive-control study also examined pinned official code. An initialization is optimized through support updates for query performance. | Exact second-order MAML is our primary method. Sine is a qualitative positive control with explicit reproduction differences. |
| [Antoniou, Edwards, and Storkey, ICLR 2019](https://arxiv.org/abs/1810.09502), How to Train Your MAML | Primary abstract and accepted-paper metadata; MAML++ addresses practical training instability. | Supports attention to optimization and adaptation settings. We do not implement or compare MAML++. |
| [Raghu et al., ICLR 2020](https://iclr.cc/virtual_2020/poster_rkgMkCEtPB.html), Rapid Learning or Feature Reuse? | Official abstract and sections 3.1-3.2 distinguish feature reuse and representation changes on their benchmarks. | Motivates restrained interpretation. Our prediction metrics do not establish a feature-reuse mechanism or reproduce their final-layer adaptation experiment. |
| [Nagabandi et al., ICLR 2019](https://arxiv.org/abs/1803.11347), Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning | Primary PDF, section 4, describes gradient-based and recurrent online adaptation from recent trajectory segments and subsequent prediction/control. | Closest prior application. Our fixed-task supervised support/query evaluation omits online planning, policy data collection, and real hardware; no GrBAL system reproduction is claimed. |
| [Lee et al., ICML 2020](https://proceedings.mlr.press/v119/lee20g.html), Context-aware Dynamics Model for Generalization in Model-Based Reinforcement Learning | Primary abstract and sections 1-3 describe context-conditioned dynamics with forward, backward, and temporal-consistency objectives. | Our small context diagnostic omits that full training/control system; it cannot adjudicate the published method. |
| [Ha and Schmidhuber, 2018](https://arxiv.org/abs/1803.10122), World Models | Primary abstract and model overview connect compressed world representations with behavior learning. | We study low-dimensional dynamics prediction, not visual latent representation or learned control. |
| [Hafner et al., Nature 2025](https://www.nature.com/articles/s41586-025-08744-2), Mastering Diverse Control Tasks Through World Models | Official learning-algorithm description; journal metadata and DOI independently checked through Crossref. World-model learning is integrated with behavior training. | Establishes the broader world-model setting, not a direct competitor or a claim that our system matches Dreamer. |
| [Chua et al., NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html), Deep Reinforcement Learning in a Handful of Trials Using Probabilistic Dynamics Models | Official abstract and introduction describe probabilistic ensembles and trajectory sampling for planning. | Context for uncertainty and recursive error; no PETS baseline is implemented. |
| [Janner et al., NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html), When to Trust Your Model: Model-Based Policy Optimization | Official abstract describes short model rollouts branched from real data. | Motivation for distinguishing local prediction from long recursive use. Our work evaluates prediction without policy optimization. |
| [Tassa et al., 2018](https://arxiv.org/abs/1801.00690), DeepMind Control Suite | Primary metadata and [official environment source](https://github.com/google-deepmind/dm_control/tree/main/dm_control/suite) checked. | Established simulator foundation. Hidden-parameter interventions, splits, behavior policies, and prediction scores are custom, not an official few-shot benchmark. |

The report cites all ten works for the bounded claims above. No source is used
as evidence that MAML must win on our tasks. External papers motivate methods
and interpretation; all numerical project claims come from the local archives.
