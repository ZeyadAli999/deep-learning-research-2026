# Research decisions

**TASK 04, December 4, 2026.** Final submission is December 20, 2026, with a December 18 internal target and IEEEtran conference format. Private Kaggle is required for heavy computation. The user reports instructor approval for the academic project, CIFAR-10/CIFAR-10-C and Kaggle training. Keep both CIFAR datasets and suspend the Fashion-MNIST fallback. The source/platform basis and explicit pilot authorization still matter. [Data route](CIFAR_DATA_ROUTE.md) · [Manuscript](../../paper/README.md)

**4 December 2026.** The [PR #3 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/3#pullrequestreview-6179582622) conditionally accepted the scientific design. TASK 01R resolves the documentation requests below and leaves final approval pending.

| Decision | Rationale and consequence |
|---|---|
| Retain Direction A and separate the experiments | The task asks whether frozen cutoff spend transfers and whether confidence-based ranking adds value at equal realized spend. TASK 00's threshold-plus-quota proposal would make the equal-cost effect depend on a quota correction rule. The final design uses clean/noise cutoffs only for RQ1 and entropy rank/random only for RQ2. |
| Use CIFAR ResNet-20 | Replaces TASK 00's tentative CIFAR-stem ResNet-18 with a smaller, published CIFAR-native model. MobileNetV2 was considered. One model family keeps the study feasible and bounds conclusions. |
| Use one budget and five deterministic views | Rank and random isolate allocation. Fixed-three has the same average cost with a different view distribution. Fixed-five is above budget. The SA-TTS-style proxy, threshold quota correction and tentative ResNet-18 in TASK 00 are superseded, with no reproduction or head-to-head claim for SA-TTS or Son–Kang. |
| Pair the random masks | Their average equals the uniform-allocation expectation for additive metrics. Each mask is separately cost-valid. The three independent model runs supply the training replicates. |
| Exclude independently listed duplicate IDs before sampling | The authors document train–test and within-test duplicates. Use published indices with a fixed hash-based draw and do not use test pixels, labels or scores to draw the subset. |
| Keep inferences bounded | Three trainings, two primary contrasts, eight conditions and a shared view cache for each seed and condition. Bootstrap intervals are conditional on these trained models and conditions. Report logical pass costs separately from cache generation. Wall-clock speedup requires end-to-end measurement. |
| Use private Kaggle for substantial execution | Binding decision covers the timed pilot, full training, heavy experiments and final inference. Use one GPU at a time for three sequential independent fits. Use local CPU for development and tests and the local RTX 3050 4 GB only for lightweight checks. Actual account access and resource measurements are pending. |
| Commit-pinned source and durable checkpoints | A private versioned input carries the reviewed source and dependency lock. Bounded saved runs retain best and resumable last checkpoints and logs. Validate retrieval and continuation in a new session before authorizing full runs. [Compute plan](COMPUTE_PLAN.md) |

## Open decisions and owners

| Human owner | Pending decision or input |
|---|---|
| Research team | Assign attributable roles including a Kaggle operator and test steward. Decide on the measured pilot after corrected recovery and data-route clearance. |
| Instructor or course contact | Confirm submission hour, route, any customized IEEEtran overlay, proposal/mock-review timing, late policy and grade cutoff. |
| Data steward or designated team member | Document source and platform clearance before acquisition. Confirm archive integrity and duplicate metadata revisions when authorized. |
| Literature owner | Seek legitimate access to Son–Kang full methods before claiming a reproduction. Verify a suitable workshop author call and window only if a venue plan is pursued. |
| Compute owner | After authorization, verify actual Kaggle access, settings, quota, disk and session limits, then measure the training/validation pilot and verify durable resume. Request a separate full-run decision. |

**Gate.** Keep the approved protocol fixed. Corrected synthetic recovery and a cleared data route precede the request for explicit measured-pilot approval.
