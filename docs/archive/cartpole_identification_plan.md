# Support Identifiability and Independent Collection Diagnostic

> Research archive: this record preserves the protocol and interpretation at its
> experiment stage. See the [consolidated results](../results.md) and
> [reproduction guide](../reproduction.md) for the current project overview.

## Material Passport

- Origin Skill: academic-research-suite / experiment-agent
- Origin Mode: bounded development experiment
- Origin Date: 2026-10-21
- Verification Status: design fixed before full execution; smoke and correctness checks precede execution
- Version Label: cartpole_identification_v1

## Question

Can limited support identify the hidden dynamics, and do prediction errors depend on the particular support trajectories? Preserve the three existing MAML and pooled model seeds and their rate 0.1 / 20-update adaptation settings. Do not retrain or reselect checkpoints. Separate identifiable physical information from what the current learned model can exploit.

This is a development diagnosis on all 14 validation and 28 previously inspected test parameter pairs from revalidation_v1. It is not another untouched final test. No task is selected for its observed win or failure. Fresh support data are collected, while the existing eight query episodes per task are fixed. Future method selection requires another independent final test.

## Independent support pools

Collect 12 new 100-transition episodes per task with the existing stratified reset and uniform held-action policy. Treat episodes 0:4, 4:8, and 8:12 as three separate support pools. Each pool contains all four reset strata and uses independent trajectory streams. All 12 new episodes are support data; the generic collector's coverage_query field describes the latter eight support episodes and is explicitly overridden by diagnostic usage metadata. Queries come only from the earlier dataset.

Use K=20/100/200 nested samples from each pool, shared across every method and model seed. Audit collection seeds against every prior data manifest, including smoke runs. There are three trained seeds and three independently collected pools, not nine independent trained replications. Within a task, all pools reuse the same query episodes.

## Comparators and their information

| Method | Target information | Source information and changes |
| --- | --- | --- |
| Exact MAML + adaptation | Shared support transitions | Existing frozen source checkpoint; 20 full-network gradient updates at 0.1 |
| Ordinary pretraining + fine-tuning | Same support transitions | Existing pooled checkpoint; identical update setting |
| Ridge residual head | Same support transitions | Existing pooled hidden features; closed-form regularized update to the final affine layer only |
| Frozen MAML / pooled | No target labels used | Existing source weights |
| Privileged simulator identification | Same support transitions; no true target parameter values | Knows the exact simulator structure and that only gain/damping vary; estimates those two unknowns |
| True-parameter simulator oracle | True target gain/damping | Exact simulator and privileged physical parameters; diagnostic reference only |

The ridge residual head is a simple support-inferred linear correction, not a reproduction of a published context encoder. It uses no physical parameter labels. It minimizes mean normalized delta residual squared plus lambda times the squared correction coefficients, including the bias. Select lambda from [0.001, 0.01, 0.1, 1, 10] independently per trained seed and K using H10 on all validation tasks/pools, with equal weights for the two validation types. Keep the same 40-start cohort as earlier selection. Archive every candidate and the resulting settings before development evaluation.

The physical identification comparator is deliberately privileged and is not a fair substitute for a learned world-model benchmark. It estimates gain/damping with bounded nonlinear least squares, initial guess (1, 0.05), bounds [0.2, 2.2] x [0, 0.6], parameter scales (0.8, 0.2), and at most 12 objective evaluations requested from SciPy (finite-difference calls are counted separately). True parameters are used only in the labeled oracle and post-fit error diagnostics. No target query labels enter estimation. Report optimization termination and parameter sensitivity, not only prediction error. Its deterministic outputs are not copied into three fake training seeds.

## Shared state/action probes and evaluation

Sample 128 input state/action pairs from the historical source training transitions only. Keep the same probe inputs for all physical tasks. Obtain their next states with the labeled simulator oracle at each task's parameters. These are diagnostic labels only, never fitting labels. The probe bank contains familiar source states and therefore does not estimate arbitrary-state generalization.

Compare both natural query trajectories and these matched probes. Report normalized independent-query one-step delta error, H10 on the earlier 40-start cohort, and H10/H100 endpoint errors on the same eight query episode starts. Preserve all eight H100 outcomes. Compute support-to-query nearest-input distances using source normalization and report associations descriptively. Fixed state/action probes isolate the effect of parameter changes on the true one-step mapping; correlations between model error and support coverage do not establish causality.

## Integrity and execution

Verify the physical reference against independently generated one-step and open-loop data; verify hidden-parameter recovery on a controlled probe set; verify the ridge normal equations and source-weight immutability; verify independent support partitioning and validation-only selection. Run a validation/development smoke with separate collection streams before the full run. The full run requires a clean committed checkout, hashes all source checkpoints and package code before/after, records raw data hashes, and stops at the declared 2,400-second boundary if exceeded. Preserve failures and unsuccessful optimizer exits.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_identification.py
.\.venv\Scripts\python.exe -m adaptive_world_models.identification_run --output outputs/cartpole_identification_smoke_v1 --data data/cartpole_identification_smoke_v1 --smoke
.\.venv\Scripts\python.exe -m adaptive_world_models.identification_run --output outputs/cartpole_identification_v1 --data data/cartpole_identification_v1
```

Raw data, probe arrays, and source weights remain local. Save English analysis, all compact metrics, selections, provenance, and figures in the private GitHub repository. Full deterministic reruns require a separate clean workspace because the historical audit rejects reused collection streams. A reanalysis of retained outputs needs no collection.
