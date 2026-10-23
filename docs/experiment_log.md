# Experiment Log

## 2026-10-18: Project initialization

- Established the project direction with the user: MAML adaptation to held-out combinations of dynamics changes.
- Created a dedicated local workspace and virtual environment.
- Selected the state-based cartpole pilot before optional visual experiments.
- Identified negligible native cartpole damping as a protocol concern; selected an explicit additive intervention and a matched-trajectory effectiveness test.
- Created a private GitHub repository under `ArthasL1/adaptive-world-models`.
- Environment installation, correctness tests, and initial experiment results are recorded below when verified.

## 2026-10-18: Verified Cartpole pipeline pilot

- Installed the project into its isolated Python 3.12.14 virtual environment.
- Verified PyTorch 2.7.1+cu126, CUDA visibility, dm-control 1.0.49, and MuJoCo 3.16.0.
- Eight scientific correctness tests passed; Ruff and `pip check` passed.
- Collected 22,800 transitions across 19 configurations and 114 episodes.
- Ran pooled training and exact MAML for 300 outer iterations each with training seed 0.
- Evaluated five methods on eight held-out environments, three support budgets, and four horizons, producing 480 metric rows.
- Repeated the run without changing code, configuration, or data. Metrics and adaptation selection matched byte-for-byte.
- Source commit: `95abab4ee30fdfed96daa01064bf419a9b0e27c9`.
- At a target budget of 100 transitions, ordinary fine-tuning had lower mean 10-step test error than MAML in all three test groups. This is a descriptive single-seed observation.
- Nominal random-action trajectories remained below the upright configuration; improve coverage before interpreting broader robot-control implications.
- Saved compact result artifacts under `results/cartpole_pilot_v1`; raw data and checkpoints remain in ignored local directories.

## Historical next experiment decisions after the initial pilot

1. Add MAML without target updates as a control to separate initialization quality from adaptation benefit.
2. Review collection coverage and define a broader, shared behavior policy.
3. Extend validation-only learning-rate and step searches: the pilot selected the largest offered rate and step count for all adapted methods.
4. Check longer training on validation environments, then run at least three independent training seeds.
5. Freeze a new final test grid before the main study, because the current test grid is now a development diagnostic.
6. Add the second DMC environment after the Cartpole protocol is stable.

## 2026-10-18: Three-seed coverage and adaptation diagnostic

- Completed the coverage/control/training-length/search matrix in `coverage_diagnostic_plan.md` using clean source commit `fd17118a8788f7c88ac58aeb750436e23cef11b7`.
- Improved source upright occupancy from 0% to 14.89% in support pools and 15.51% in query pools, with the same total transition count. Resets and episode lengths differ, so this is not a causal comparison of training coverage alone.
- Added and verified frozen MAML; ran seeds 0/1/2 with fixed target support samples, six baselines, three budgets, and four horizons. Archived 6,912 primary metrics and 864 adaptation-path diagnostics.
- On unseen combinations at budget 100/horizon 10, MAML's broad-data gap changes from +5.63% after 300 iterations to -1.00% after 1500 with the original adaptation grid. Validation-only expanded retuning changes the gap to +15.92%, favoring fine-tuning; both methods' absolute composition errors improve.
- Frozen-model controls show that short-run initialization quality accounts for much of the gap. Retrospective losses also reveal support/query generalization failure in one single-factor shift and worsening long rollouts despite better one-step error in the high-gain out-of-range shift.
- Eleven correctness tests and Ruff pass. All 480 original seed-zero metric rows reproduce exactly. See `coverage_diagnostic_results.md` for variability, limitations, costs, and reproduction commands.
- Next: isolate checkpoint horizon, align meta-training/deployment adaptation settings, and test multi-step losses with matched target-data budgets. Retain these environments as development diagnostics and freeze a fresh final test before method selection.

## 2026-10-18: Controlled checkpoint and adaptation alignment

- Completed four predeclared conditions with seeds 0/1/2: matched H1 selector, H10 selector, 100-sample source support, and full learning-rate/step-count alignment. Source commit: `475c283a08e4597eb18a22e806db0912584b849e`.
- Sixteen correctness tests passed, including 20-step exact meta-gradients and 100-step open-loop diagnostics. Model-state hashes prove that changing checkpoint horizon did not change optimizer trajectories; pooled training stayed fixed across all conditions.
- Archived 6,912 primary and 3,456 long-rollout metrics, with episode details and no nonfinite episode predictions.
- Checkpoint horizon and source support size alone had little effect. Full update alignment reduced primary H10 mean errors by 13.0%, 2.35%, and 2.00% relative to support-size alignment, but only two of three seeds improved per split.
- At H100, full alignment improved single-factor and out-of-range means but worsened unseen-combination error by 9.0%. The adaptation-harm count fell from 11/24 to 3/24 while the frozen model became much worse; absolute tail exceedances did not improve.
- Full MAML training took about 5.5 times the support-aligned MAML loop time. No consistent stability or superiority claim is supported. See `alignment_results.md` for tables, caveats, costs, and reproduction.
- Next hypothesis: an open-loop multi-step outer query loss, with a comparable pooled-training baseline and unchanged target-data evaluation.

## 2026-10-18: Multi-step outer-loss ablation

- Completed three predeclared source objectives with seeds 0/1/2 for exact MAML and pooled training: original one-step, teacher-forced losses on matched ten-step fragments, and differentiable open-loop losses on those same fragments. Source commit: `c47ff3a2a1db613ac6833ac6fb9e6b6cf3eaa158`.
- Kept every original task/support/anchor sample, source normalization, 1500-iteration budget, checkpoint selector, and one-step inner/deployment update unchanged. Sample-stream hashes match, and teacher/open-loop target counts match. Extra target-term exposure is about 9.55 times the one-step outer loss; it is not equal source compute.
- All three new one-step seeds exactly reproduce the previous fully aligned states, losses, metrics, and episode errors. Twenty-two tests and Ruff pass. All runs completed; 5,184 primary and 2,592 long-rollout rows were archived with zero nonfinite episode predictions.
- Open-loop MAML increases aggregate H100 mean error by 1.14% despite reducing seed SD. Mean seed p95 rises from 2.7603 to 2.8795 and the maximum episode error from 4.7619 to 5.1284. Ordinary fine-tuning improves single-factor H100 but worsens combinations and out-of-range shifts; its aggregate error rises 4.41%.
- The matched teacher-forcing control also fails to improve overall H100 error. The isolated teacher-to-open-loop contrast is mixed. Neither extra supervision nor recursive ten-step training establishes better overall adapted-model stability.
- Frozen pooled H100 improves while adapted pooled H100 worsens, motivating a future validation-only diagnosis of how deployment updates affect multistep error. This is a hypothesis, not an established explanation of MAML's result. Keep the single-step adapted baseline and preserve all negative results; see `multistep_loss_results.md`.

## 2026-10-19: Sine regression positive control

- Audited the MAML paper and pinned official source; documented the paper/code inner-rate difference, source-label accounting, and larger independent query set. Reused the existing exact-MAML adaptation/loss functions with tested independent-task batching.
- Completed seeds 0/1/2, 70,000 iterations each for MAML, matched-label pooled pretraining, and official-support-style pooled pretraining. Clean training source: `3aba754ec96c47ed42de234936ee24d83964284e`. Total run time: 907.8 seconds on CPU.
- On 600 held-out functions with validation-selected rates and five updates, MAML MSE is 0.5443/0.2300/0.0910 at K=5/10/20, versus pooled-all 2.1631/1.7413/1.3135. Every seed supports the advantage; zero-update MAML and pooled errors are similar. A shared fixed rate of 0.01 also gives a clear one-update advantage.
- Retained a negative result: fixed-rate K=5 MAML has very large five-update mean error and one seed/task becomes nonfinite at updates 7-10; fixed-rate K=10 also has extreme finite errors at ten updates. Validation-tuned test curves are finite. This is a conditional positive control, not unrestricted adaptation stability.
- Four new sine checks passed with the previous 22 checks. Archived 792 per-seed metric rows, all function/update errors in 24 losslessly verified float32 CSV tables, source/evaluation hashes, selections, and inspected plots. See `sinusoid_reproduction_results.md`.

## 2026-10-19: Repeated-support Cartpole diagnosis

- After the positive control, reused three existing single-step model seeds without retraining. Compared two methods, ten nested supports, three budgets, two fixed rates, and six update snapshots across validation and development environments. Clean diagnostic source: `62aabb534714da22f1387c7bd3fb5e026576e9b8`.
- Two diagnostic checks passed, bringing the tested scientific checks to 28. All 336 comparable original metrics reproduce exactly. Archived 21,600 unique diagnostic rows; run time 310.9 seconds; no nonfinite H100 episodes.
- The original MAML combination H10 curve (0.003672/0.006450/0.023507 at K=20/100/200) becomes 0.033325/0.017000/0.019407 after averaging ten support draws. The mean reversal reflects reduction of bad small-support outcomes, not uniform improvement: 18/30 paired seed/draw comparisons still worsen from 20 to 100.
- Out-of-range nonmonotonicity persists in 27/30 paired comparisons for both methods and is concentrated in the high-gain environment. Later adaptation can keep lowering support loss while query one-step and rollout errors rise. Initial gradient alignment generally improves with more samples on combination tasks, so a universally corrupted first gradient is unsupported.
- A smaller rate improves combination rollouts but worsens the existing single-factor validation results. No new deployment setting was selected from the development tests. See `cartpole_budget_diagnostic_results.md` for controls, variation, and limitations.
- Next: broaden validation shift types and repeated-support selection with fresh tasks/episodes while fixing the existing source models; reserve a new final test grid. Examine support identifiability and a context baseline, then isolate task diversity in a separate intervention. Keep dataset and application choices open under `task_suitability.md`.

## 2026-10-19: Expanded validation and sealed independent evaluation

- Reused all three single-step MAML/pooled checkpoint seeds without training, checkpoint reselection, or normalization changes. Collected 14 new validation and 28 new test tasks, with 50,400 transitions, ten nested supports per task, and K=20/100/200. New parameter pairs and episode streams are disjoint from historical data; a preflight smoke-stream overlap was corrected before full execution and added to the audit checks.
- Validation ran from clean source `f1b2918cc9ca7280f8cc8332a5e18d0c57dd3a94` in 201.406 seconds. All 54 choices across three selection strategies remain rate 0.1 / 20 updates. The selection seal was published in `4b15ac030be53d1f4482945b94ddbf8ae9651116` before collecting final-test trajectories. Independent testing ran from that clean commit in 195.750 seconds.
- At K=100, MAML H10 means are 0.002743/0.004066/0.034159 for single-factor/combination/out-of-range tasks, versus fine-tuning 0.003294/0.004564/0.034171. H100 means are 0.152153/0.190712/0.611637 versus 0.173442/0.225672/0.612351. Combination H100 favors MAML in all three seeds at every budget; extrapolation has no consistent aggregate gain.
- Retuning produces no improvement because all adapted strategies retain the legacy setting. Changes from earlier test outcomes reflect a new task/trajectory sample, not changed models or a demonstrated causal benefit of validation expansion. All earlier negative results remain preserved.
- Lower in-range p95 and fewer threshold exceedances coexist with higher mean seed maxima for MAML. The largest K=100 out-of-range H100 error is 19.178410 versus 15.943530 for fine-tuning. No primary H100 predictions are nonfinite. More support improves every group mean here, but individual support-draw comparisons can worsen, particularly from K=100 to 200.
- Four new correctness checks and two existing targeted checks pass, giving 32 distinct project checks across recorded runs. Ruff passes. Recomputed 65,520 validation scores and audited 25,200 independent-test rows; losslessly archived all metric rows and verified 15,120 same-setting strategy comparisons. Inspected all three figures; see `cartpole_revalidation_results.md` for tails, task associations, sampling variability, provenance, and reproduction constraints.
- Next proposed diagnostic: matched state/action probes, independent support collections, support-only context/identification, and an explicit parameter oracle. Keep source-task-diversity changes separate and reserve another independent test after using this round's findings to choose future settings.

## 2026-10-21: Independent support collections and privileged identification

- Fixed the development protocol and code in clean source commit `3791fda6e1a38ee1121a619775894d1627491a87`. Reused the three existing MAML/pooled source seeds and their 0.1/20 adaptation settings without retraining. Collected three independent four-episode support pools for each of the 14 validation and 28 inspected development tasks, totaling 50,400 fresh transitions; kept the original eight query episodes per task.
- Added a support-only ridge residual-head correction on existing pooled features. All nine seed/budget validation choices select penalty 0.1. Added explicitly privileged known-simulator parameter identification and a separate true-parameter oracle, plus 128 common state/action probes from source training inputs. Neither physical reference is a matched learned baseline.
- Full runtime was 149.703 seconds. All 252 physical fits converge; maximum gain/damping errors are 3.41e-7 / 1.20e-7, including accurate recovery at K=20. This demonstrates usable information under an exact physical prior, not general identifiability under unknown or noisy dynamics.
- At K=100, MAML H100 is 0.170654/0.279130/0.364641 across single-factor/combination/out-of-range groups, versus fine-tuning 0.262670/0.350631/0.449583 and ridge head 0.280038/0.358128/0.432789. All seed/group/budget H100 aggregate comparisons favor MAML over both learned adapted baselines. The earlier out-of-range near-tie remains valid for its previous support pool.
- Support-pool variation remains substantial: combination MAML K=100 H100 ranges from 0.2214 to 0.3723 across collection pools. The largest learned H100 outcome is 219.134 for the ridge head at K=20 on the high-gain/high-damping joint shift. All outcomes are retained; no H100 value is nonfinite. Coverage/error associations are exploratory and do not isolate causes.
- Six new scientific checks passed across the two targeted test invocations, bringing recorded distinct checks to 38. Ruff passes. Recomputed 1,890 validation candidates; archived 3,780 learned predictions, 252 physical fits/predictions, and 252 support coverage cases. All 1,512 comparable frozen rows exactly match historical H10/H100 and per-episode H100 errors. Source weights, code, raw data hashes, probe hashes, and episode separation were verified; both figures inspected.
- See `cartpole_identification_results.md`. Next bounded proposal: a learned low-dimensional support-context model without true parameter labels, keeping source-task diversity as a separate intervention. Fresh final tasks are required after these development findings inform new choices.


## 2026-10-21: Sealed learned-context comparison

- Implemented a deterministic two-dimensional support encoder and conditioned residual model, plus an independently trained no-context control. No physical parameter labels enter learning. Exact MAML/pooled source weights remain unchanged. Context draws match original MAML streams for all three seeds; both new models retain the nine-task source distribution and 1,500-iteration budget.
- All 45 project tests passed, including seven new scientific checks. A validation-only smoke exercised training and all eight evaluation methods. Clean training source: `246ed4557f4dc4ade69f712584047708540cabb2`. Selection archive committed as `a2e31f9539810d8bc042d011579bcd8e4dd83df0` before independent test collection.
- Used 14 fresh validation and 28 fresh test parameter pairs, each with three disjoint support pools and eight fixed queries. Archived 7,560 checkpoint-validation records, 6,048 test records, and 48,384 episode outcomes. Stage runtimes were 63.0 seconds for training/validation and 145.641 seconds for test collection/evaluation. No nonfinite H100 outcomes; 252 frozen/no-context invariance checks passed.
- At K=100, MAML H100 is 0.096749/0.235604/0.531086 for single-factor/combination/out-of-range tasks, versus fine-tuning 0.176284/0.273084/0.624966. All seeds agree. At out-of-range K=20 the result reverses: MAML is 19.3% worse, with all seeds favoring fine-tuning. Out-of-range MAML p95 rises from 2.2421 at K=100 to 3.2406 at K=200. The worst individual H100 error is 23.7598 for K=20 MAML, retained in full.
- The context model has K=100 H100 0.291265/0.318457/0.708933, versus no-context 0.259208/0.325147/0.777066. It helps out-of-range means but harms single-factor means. Shuffling support deltas relative to inputs changes K=100 group H100 means by less than 0.5%; zero context at inference causes large degradation. Marginal information and shared decoder offsets remain possible explanations, not established mechanisms.
- Three figures were inspected; all metrics, episode errors, manifests, selections, hashes, cost metadata, and English analysis are archived. See `cartpole_context_results.md`. Next: pre-register a source-diversity contrast with controlled collection and optimizer budgets, keeping joint-factor source coverage distinct. This round's test tasks become development evidence for subsequent decisions.

## 2026-10-21: Fixed-data source-task diversity

- Completed a predeclared nine-versus-25-task contrast, each with 10,800 source transitions, 5,400 source support/query transitions, paired reset/action streams, shared source normalization, and matched initial weights/task schedules. Source ranges, means, and factor-type mass are fixed; denser tasks remain axis-only. Both arms retrain exact MAML and pooled models with unchanged architecture, single-step loss, 1,500 updates, and 20-step rate-0.1 adaptation. The per-task density and boundary mass tradeoff is explicit.
- All 54 tests passed, including nine diversity checks; Ruff passes and the bounded validation-only smoke completes. Training source: `37042521c7702935faf7d436af882dd253715b05`. Selection seal published before test collection: `7b1546f531d628f437b8477c4d5c2ab043ba1bc9`.
- Fresh 14-task validation and 28-task test, three training seeds, three independent support pools, and nested K=20/100/200. Archived 15,120 validation rows, 6,048 test rows, and 48,384 episode outcomes. Full training stage took 600.422 seconds, independent test collection/evaluation 90.891 seconds on CPU. Checkpoint/input/code seals and 336 frozen invariance cases pass; no nonfinite H100 outcomes.
- Primary out-of-range K=20 MAML mean rises from 1.082735 to 1.160571 (+7.19%) and p95 from 4.971388 to 5.564196 (+11.92%); every seed worsens. Mean seed-wise maximum falls from 10.957445 to 10.615980 (-3.12%) in all seeds. Every support pool's aggregate mean and seven of eight task means worsen. This allocation does not improve the primary endpoint or establish general stability.
- MAML still beats corresponding ordinary fine-tuning at out-of-range K=20 in all seeds, by 20.75% in the nine-task arm and 15.93% in the 25-task arm. Secondary results remain mixed: out-of-range K=100 p95 improves 12.2% while maxima grow 26.6%; single-factor K=20 mean improves 8.1% while p95 does not improve overall.
- Parameter variance and boundary mass change under densification, and dense MAML selects later checkpoints. These are hypotheses for the negative result, not established mechanisms. Absolute scores cannot be directly compared to historical checkpoints because both matched arms use fifty-step source episodes, equal source partitions, and common-subset normalization.
- Both figures inspected; English report, complete compressed metrics, matched seed/task/episode contrasts, manifests, source distribution/exposure counts, costs, and hashes are archived. See `cartpole_diversity_results.md`. Proposed next diagnostic: 17 tasks that preserve nominal/boundary source data while splitting interior strata; not yet trained. Current test pairs become development evidence for any subsequent choices.


## 2026-10-21: Boundary-preserving 17-task development diagnostic

- Preserved nominal and four boundary tasks at 1,200 transitions each; split four interior strata into twelve 400-transition tasks. Reused exact source arrays, normalization, initialization, parent schedules, 10,800-transition budget, 1,500 updates, architecture/loss, and .1/20 adaptation. No new source or target data were collected.
- All 61 tests and Ruff passed; bounded validation-only smoke completed. Training source: `3a15aba14b60494a7c5514aebc58969e54e548f1`. Selected six new checkpoints using the same validation objective; selection published as `1cda222d4d7f049907b639f7a4ab3debebc7560d` before diagnostic evaluation. All eighteen old/new checkpoints match initialization, normalization, schedule, and budget checks. Another 168 sampled batches match their retained source counterparts.
- Training took 420.266 seconds; three-arm evaluation took 165.640 seconds on CPU. Archived 7,560 new validation rows, 9,072 target rows, and 72,576 episode outcomes. All 6,048 historical target records reproduce exactly. All 504 frozen invariance cases pass; no nonfinite H100 outcomes. Historical seals and outputs remain unchanged.
- Primary out-of-range K=20 MAML H100 means for 9/17/25 tasks are 1.082735/1.116068/1.160571; p95 values 4.971388/5.362467/5.564196; mean seed-wise maxima 10.957445/11.859907/10.615980. Seventeen versus nine worsens mean 3.08%, p95 7.87%, and maximum 8.24%; both tails worsen in all seeds. Versus 25, mean/p95 partially recover 3.83%/3.63% but maximum worsens 11.72% in all seeds.
- Six of eight primary task means worsen versus nine; six improve versus 25. Support pools and individual query outcomes remain heterogeneous. The largest new primary MAML outcome is 14.565005 on the high-gain-only task. MAML's 17-task primary mean still beats matching ordinary fine-tuning by 19.95% in all seeds; adapted tails can exceed frozen-model tails.
- Local benefits include single-factor K=100/200 mean improvement over both baselines in every seed. Composition K=200 mean/p95/maximum all worsen versus nine in every seed. Boundary mass alone is insufficient to explain the original failure. This inspected target grid is development evidence; no new independent-test or significance claim is made.
- Both figures inspected. English report and complete compact artifacts are in `cartpole_boundary_results.md` and `results/cartpole_boundary_v1`. Next proposed step: preserve the nine-task reference, freeze settings, and diagnose collection robustness and support-conditioned adaptation tails before making a broader claim or choosing a final second domain.

## 2026-10-24: Frozen-model collection replication and error decomposition

- Fixed all 18 learned checkpoints across 9/17/25 source tasks and seeds 0/1/2, source normalization, and .1/20 adaptation. No training, checkpoint selection, or tuning. Protocol and runner were committed as `d25cb64e77790124eec67f002054275ec7b3ba3b` before full collection, after 66 passing tests and a crossed two-collection smoke. Five replication checks were rerun on the final runner and passed; Ruff passed.
- Collected three independent support/query batches on the retained 28-task grid: 100,800 transitions, with four support-pool and eight query episodes per task/batch. K=20/100 supports are nested and shared across models. Candidate collection cost exceeds the K labels consumed by adaptation. All episode streams are disjoint from prior data and each other.
- Evaluated 6,048 paired and 18,144 total crossed case records; preserved full 100-step recursive, true-state one-step, signed decomposition, and state-component curves. Full runtime was 310.313 seconds, including 54.719 seconds of collection. All 14,515,200 episode-step outputs are finite; maximum scaled decomposition residual is 3.453e-7. All 1,512 frozen invariance groups pass. Checkpoints, normalization, code, and data seals remain unchanged.
- Primary out-of-range K=20 MAML H100 is 1.205482/1.286934/1.455806 for 9/17/25 tasks, versus fine-tuning 1.234808/1.264044/1.237113. Relative changes are -2.37%/+1.81%/+17.68%; only 2/3, 2/3, and 0/3 seed averages favor MAML. All three allocations have worse MAML p95/max. Seventeen tasks have the lowest MAML mean in collection 1, nine tasks in collections 2/3. The old roughly 20% advantage does not replicate at comparable magnitude.
- In-range single-factor and combination H100 gains persist in every trained seed at K=20/100. Increasing K improves new out-of-range means but does not remove MAML's worse aggregate tails. Before/after comparison exposes local-versus-recursive tradeoffs: teacher error improves but H100 worsens/ties in 15/16/16 of 72 MAML cases and 27/25/26 fine-tuning cases. These dependent case counts are descriptive.
- Crossed finite-grid sensitivity assigns 61.98%/74.87%/82.71% of observed MAML H100 mean-square variation to support-batch effects, versus 38.76%/41.27%/40.34% for fine-tuning. These are not population variance or causal shares. The worst primary MAML K=20 episode error is 29.5128; its fixed-query case varies from 1.0087 to 12.7522 mean H100 across support batches.
- Independently checked all archive hashes, nine lossless case files, nine curve partitions, and all 1,008 aggregate means/SDs. Both figures inspected. Raw traces stay local; compact records, provenance, figures, and English report are in `results/cartpole_replication_v1` and `cartpole_replication_results.md`. Primary tails average per-collection 64-episode out-of-range tails and differ in aggregation from historical pooled-support tails.
- Decision proposal: end task-count variants, retain nine tasks as reference, and consider one bounded validation-only conservative-update control before external validation on Reacher. Neither method changes nor Reacher were started. The inspected grid remains development evidence; later final claims require fresh tasks and episodes.

## 2026-10-24: Sealed conservative-update control and Cartpole closure

- Kept all six nine-task MAML/pooled models, three seeds, normalization, and .1/20 full updates fixed. Tested endpoint displacement fractions 0/.1/.25/.5/.75/1 with exact frozen/full controls. Protocol and stopping gate committed as `e1a6b574258841885c8c0fc013d73563ed9c193d` after 73 passing tests and a successful two-collection smoke.
- Collected 18 new validation and 28 new test parameter pairs, each with three independent support/query batches, totaling 165,600 transitions. Validation selects one fraction per method/K shared across seeds: MAML .5/1 and fine-tuning .25/.5 for K=20/100. The complete selection was committed as `7f79da61c8fde669d3f8da0a617a3195ab60ed33` before test collection. Three gate tests also passed, including detection of a bad collection hidden by a good grand mean.
- Validation/test took 127.000/125.594 seconds and produced 3,888/3,024 case records. Source/checkpoint/data/code hashes are unchanged; all traces are finite. Independently recomputed all 1,008 validation and 504 test means/SDs; all archive checksums, frozen invariances, exact equal-strength controls, and displacement-norm checks pass. Three figures inspected.
- At out-of-range K=20, MAML selected/full H100 is 1.166896/1.309604, p95 3.858380/5.518099, mean maximum 13.574650/19.115833. Mean/p95/max improve 10.90%/30.08%/28.99%, but one seed and one collection worsen in mean. Single-factor K=20 mean/p95 rise 53.87%/36.87%; combination mean rises 16.89%. MAML fails five of 26 predeclared checks.
- Fine-tuning selected/full H100 is 1.126521/1.562749, p95 3.134697/6.331636, maximum 9.211291/19.983910, and passes the identical gate. Its maximum still exceeds the frozen baseline. Preserve this generic baseline improvement rather than claiming a MAML-specific contribution.
- MAML K=100 selects the full update: no shrinkage gain is possible there. Lower K=100 mean coexists with higher p95. Local accuracy worsens under shrinkage at K=20 even as endpoint aggregates improve; MAML AUC/100 slightly worsens. No unique causal mechanism is established.
- Cartpole method iteration is closed according to the rule. See `cartpole_conservative_results.md` and the archived gate. Begin bounded Reacher transfer without further Cartpole fraction searches or task-count variants.

## 2026-10-24: Reacher validation-only transfer pilot

- Introduced hidden shoulder/wrist actuator gains in official DMC Reacher, preserving native damping/masses/limits and official resets. State is two joint cosine/sine pairs and two velocities; goal geometry is excluded from joint dynamics prediction. Tests verify actuator selectivity, same-state transition variation, deterministic replay, target independence, and no intermediate query leakage.
- All 81 project tests passed. A separate two-update one-seed smoke completed in 15.532 seconds. Published source/protocol and the Cartpole closure as `fcfd645e88a6e18252b8c20cb057ab403e55f59e` before the full pilot.
- Collected 10,800 source and 21,600 validation transitions: nine source tasks, six validation tasks, and three independent validation collections. Trained MAML and pooled models for 300 iterations under seeds 0/1/2, matching 196,800 source transition draws per method/seed. Width-64 model has 5,126 parameters. All final-test data remain uncollected.
- Checkpoints use K=20 H100 on validation collection 1; selected MAML iterations are 250/300/300 and pooled iterations 300/300/300. Evaluated both methods before/after fixed .1/20 adaptation at K=20/100 on all three validation collections. Full runtime 101.485 seconds, including 17.157 seconds of collection; all 432 cases and 345,600 episode-step outputs are finite.
- At K=20, MAML H100 single/composition/out-of-range is .66668/.94114/1.13405, versus fine-tuning .39339/.61004/.98613 and frozen pooled .19845/.23870/.33135. Frozen pooled has the lowest aggregate H100 in every group at both budgets. Pipeline completion does not establish an adaptation or MAML advantage.
- All source-only normalization buffers, matched supports, 108 frozen invariance groups, raw traces, file hashes, and unchanged Cartpole weights were checked; figure inspected. See `reacher_pilot_results.md`. Next: bounded matched adaptation validation and a frozen formal protocol before untouched test collection; retain zero-update baselines and negative evidence.
