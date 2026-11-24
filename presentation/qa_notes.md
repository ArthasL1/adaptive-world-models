# Questions and short answers

Use these to prepare focused answers. The current 12-slide draft has no fixed delivery time. Slides 7 and 10 contain the complete comparisons. Slide 11 closes the scientific discussion, and slide 12 is the final question screen. Research context and the contribution statement remain available here for questions.

## 1. What makes this a world-model project?

We study the dynamics component of a state-based world model. It predicts the next observed state from the current state and action, then recursively predicts a trajectory. The application is adapting that predictor after physical parameters change. We evaluate prediction quality. Planning, learned perception, and control returns would require additional experiments.

## 2. What is the main contribution beyond applying MAML?

Our contribution is a controlled empirical account of when adaptation helps. The study connects a sine-regression positive control with two physical domains, pairs target data across methods, and separates adaptation gains from competitive gains. Source-exposure and training-budget controls clarify the roles of support size and training resources. Joint one-step and rollout evaluation exposes a ranking reversal that a local score alone misses.

## 3. Why does MAML lose with 20 transitions?

Our results establish that ordinary fine-tuning is stronger at that support budget, but they do not identify a unique cause. Limited support coverage and sensitivity of recursive predictions are plausible contributors. We tested task diversity, multi-step losses, and conservative updates without finding consistent improvements. We therefore report the observed boundary and avoid treating a plausible explanation as a proven mechanism.

## 4. Is 100 transitions still few-shot learning?

Here K refers to the transition labels used for target adaptation. One hundred is small relative to the 10,800 unique source training transitions, although its meaning depends on task complexity and temporal dependence. We report both K=20 and K=100 explicitly. Collecting the candidate support pool costs 400 transitions, so K is not the complete environment-interaction cost.

## 5. Is the comparison fair?

The methods share architecture, source data, support samples, and query trajectories. Final comparisons match full available source-draw budgets, and validation alone selects adaptation settings. MAML uses more computation because it differentiates through inner updates. Selected checkpoints can also come from different iterations. We match and report these resource dimensions separately rather than equating sample draws with compute.

## 6. Why did you train for 1,500 updates if the selected checkpoints are earlier?

The experiment expands the available training budget while preserving checkpoint selection. The longer run reveals better validation checkpoints after the old 300-update limit. MAML selects updates 500, 650, and 750 across seeds. We evaluate those selected models. All terminal 1,500-update checkpoints score worse on the selection criterion, so more available training is useful without assuming that the final weights are best.

## 7. Are the improvements statistically significant?

We report descriptive evidence from three trained seeds and repeated trajectory collections, including seed standard deviations and agreement counts. For Reacher's K=100 out-of-range mean, all seed averages, all collection averages, and eight of nine paired cells favor MAML. We do not claim a significance test or count the nine cells as nine independently trained models.

## 8. Does the best mean error imply the most reliable model?

No. In Reacher at K=100, MAML's mean improves by 10.68%, but its p95 advantage is only 2.49% with mixed agreement, and the globally worst episode remains larger. Cartpole also shows settings where mean gains coexist with larger extremes. That is why we report mean, p95, and extreme errors separately.

## 9. Why not use Dreamer or a visual world model?

Observed states let us measure dynamics adaptation directly and keep the experiment feasible for a course project. Adding an image encoder, reward prediction, and policy learning would introduce additional sources of error and training cost. Our results establish prediction-level findings for the dynamics component. They can motivate a later study of latent or visual world models.

## 10. What would be the most useful next experiment?

A focused follow-up would test whether the observed prediction gains improve a fixed downstream controller. It would need a separate protocol and budget. For this course project, we completed the planned prediction studies and focus the presentation on the evidence already collected.

## 11. Did you reproduce the original MAML paper exactly?

We reproduce its qualitative sine-regression behavior using the same differentiable adaptation core as our dynamics experiments. The framework and some query details differ from the original implementation. The result is an implementation positive control: MAML's useful adaptation appears at all tested support sizes and all three training seeds under matched source-label counts.

## 12. How did you avoid target-data leakage?

Source, validation, and test configurations are separate. Normalization uses source data only. Support and query data come from disjoint episodes. We select settings on independent validation tasks and freeze them before collecting the final test data. Both methods then receive identical target support samples and query trajectories.

## Precise definitions for follow-up questions

### What does MAML learn?

It learns a shared set of initial parameters. During source training, each task adapts a copy of those parameters using support examples. The outer objective evaluates query error after that adaptation and updates the common starting point. At test time, a new task adapts a fresh copy using its own support data.

### Are meta-training queries the same as final test queries?

No. Source-task queries contribute to the meta-training objective. Independent validation tasks select checkpoints and adaptation settings. Final test queries only evaluate fixed choices on new tasks and episodes. Support and query name the roles within a task, while source, validation, and test describe the experimental split.

### What does model-agnostic mean?

The method uses gradients of a task loss and can be applied to different differentiable model architectures. It does not remove the need for related source tasks, a suitable loss, or validation. Our dynamics comparison uses the same residual multilayer perceptron for MAML and pooled pretraining.

### How do the inner and outer objectives differ mathematically?

For one illustrative inner step, `theta_task = theta - alpha * gradient(L_support(theta))`. The outer objective minimizes the average `L_query(theta_task)` over source tasks. Exact second-order MAML differentiates through the inner update when changing `theta`. Our dynamics runs use multiple inner steps, with the same distinction between adapting a task copy and improving the shared initialization.

### Metric and protocol glossary

- **H100:** state-normalized squared error at step 100, averaged over state dimensions. It is an endpoint metric.
- **p95:** the 95th percentile of episode endpoint errors within each group/seed/collection, then averaged across collections and seeds.
- **Single-factor:** one physical parameter changes within its source range.
- **Combination:** both physical parameters change within their source ranges, including intermediate values.
- **Out of range:** at least one parameter lies outside its source range. Validation includes this shift family, while final tests use new configurations and trajectories.
- **MAML adaptation gain:** comparison with MAML's own zero-update initialization.
- **Competitive gain:** comparison with validation-tuned ordinary pretraining and fine-tuning.

## Sources

The numerical answers follow [the report](../paper/main.tex), [the final results](../docs/results.md), and the archived summaries referenced in [data.json](data.json). For the full bibliography, see [the report references](../paper/references.bib).

## Research foundations

- [MAML, Finn et al. (2017)](https://proceedings.mlr.press/v70/finn17a.html): an initialization optimized for fast adaptation and the sine-regression positive control.
- [Learning to Adapt in Dynamic, Real-World Environments Through Meta-Reinforcement Learning, Nagabandi et al. (2019)](https://arxiv.org/abs/1803.11347): the closest connection between meta-learning and dynamics adaptation.
- [World Models, Ha and Schmidhuber (2018)](https://arxiv.org/abs/1803.10122): learned dynamics for future trajectories.
- [DeepMind Control Suite, Tassa et al. (2018)](https://arxiv.org/abs/1801.00690): the physical benchmark environments.

## Preparation disclosure

AI assistance supported code, experiments, literature retrieval, and manuscript/presentation preparation. The authors should review scientific claims and the course disclosure requirements before submission.
