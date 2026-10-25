# Project Instructions

- Communicate with the user in Chinese. Write every repository artifact in English, including code, comments, documentation, logs, figures, reports, and commit messages.
- Research question: When does MAML improve few-shot adaptation of state-based world-model dynamics relative to ordinary pretraining and fine-tuning?
- The completed study covers sine regression, Cartpole, and Reacher. Use `paper/main.tex`, `docs/results.md`, and `docs/reproduction.md` as the current scientific and usage entry points. Plans and next-step statements under `docs/archive/` describe historical stages.
- Preserve MAML as the primary method. Label first-order approximations explicitly.
- Task families and datasets are revisable. Select them for identifiable task variation, meaningful support/query transfer, and fair baselines; do not choose final benchmarks based on observed test wins.
- Use the project-local `.venv`. Do not modify other projects or their environments.
- Keep source environments, validation environments, and test environments separate. Keep support and query trajectories disjoint.
- Fit normalization on source training data only. Select checkpoints and adaptation settings on validation data only.
- Never feed true dynamics parameters to a learner unless explicitly labeled as an oracle experiment.
- Compare methods using the same target support data and query trajectories. Record source training costs separately.
- Save configuration, seeds, dependency versions, data hashes, and Git revision for every experiment.
- Keep credentials, raw datasets, virtual environments, and large checkpoints out of Git.
- A pilot validates the pipeline; it does not establish superiority, novelty, or statistical significance.
- Cite external methods and benchmark code. Do not claim to reproduce a full published system when only a component is implemented.
- Test meta-gradient correctness, data separation, normalization, and open-loop prediction before interpreting results.
- Use small, bounded pilot runs before expensive experiments. Do not stop long runs silently.

