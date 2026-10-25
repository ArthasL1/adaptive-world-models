# Cartpole Pilot Results

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: run and reproducibility check
- Origin Date: 2026-10-18
- Verification Status: VERIFIED for pipeline execution and same-seed metric reproduction only
- Version Label: pilot_result_v1

## What was run

Source commit: `95abab4ee30fdfed96daa01064bf419a9b0e27c9`.

The project trained pooled and MAML models on nine source configurations and used two validation configurations for checkpoint and adaptation selection. It evaluated eight held-out configurations. Each configuration contains six independent episodes of 200 transitions, with two support episodes and four query episodes. The full collection contains 22,800 transitions.

The models use a 64-unit, two-hidden-layer residual MLP. Each source method received 300 outer iterations. MAML differentiates through three inner SGD updates. The initial experiment ran on CPU, with one training seed. The training and evaluation section took approximately 5.6 seconds in the first run; this excludes dependency installation, collection, tests, and process startup, and is not an estimate for the main study.

## Observed results

Mean normalized state MSE at horizon 10 and support budget 100; lower is better:

| Method | Held-out single-factor | Unseen combination | Out-of-range |
| --- | ---: | ---: | ---: |
| Persistence | 0.21494 | 0.28730 | 0.26953 |
| Frozen pooled model | 0.03718 | 0.08832 | 0.06328 |
| Pooled pretraining + fine-tuning | 0.03706 | 0.08038 | 0.05496 |
| MAML + adaptation | 0.04125 | 0.10568 | 0.06208 |
| Random initialization + adaptation | 0.19246 | 0.27668 | 0.25356 |

These means average two, four, and two test configurations respectively. They are not confidence intervals or evidence of statistical significance. Ordinary fine-tuning outperformed MAML on this particular single-seed summary. Neither superiority nor failure of MAML in general follows from this pilot.

![Pilot adaptation curves](../../results/cartpole_pilot_v1/adaptation_curve.png)

## Verification

- Eight tests passed, including an analytical second-order meta-gradient check, no initialization mutation at adaptation time, disjoint environment parameters, nested support data, separate query episodes, normalization, no teacher forcing, and effective physical interventions.
- Ruff and dependency consistency checks passed.
- CUDA was detected on the RTX 3050; the pilot itself used CPU.
- A second execution reproduced all 480 metric rows and adaptation settings byte-for-byte.
- The upstream dm_control indexing implementation emits NumPy 2.5 deprecation warnings in tests. No failing assertion or runtime error resulted; track compatibility before upgrading dependencies.

## Limits and immediate next steps

The data policy provides incomplete state coverage. For example, the nominal configuration's pole cosine ranged from -1.0 to approximately -0.354 and did not reach the upright state. This restricts the current predictive claim to the sampled behavior distribution.

All three adapted methods selected the largest offered learning rate and step count on validation data. Expand the validation search before claiming either method is well tuned. Also compare MAML before and after target updates, inspect longer source training, and repeat across independent seeds. Preserve the current result; do not redefine the test set to manufacture a favorable outcome.

The next substantive milestone is a stable, better-covered Cartpole protocol with three or more training seeds, followed by a second domain. Visual modeling remains optional.
