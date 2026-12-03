# TASK 01 decisions

**4 December 2026.** Status is documentation for scientific review. This record does not authorize implementation, dataset acquisition, or training.

| Decision | Rationale and consequence |
|---|---|
| Retain Direction A and separate the experiments | The task asks whether frozen cutoff spend transfers and whether confidence-based ranking adds value at equal realized spend. TASK 00's threshold-plus-quota proposal would make the equal-cost effect depend on a quota correction rule. The final design uses clean/noise cutoffs only for RQ1 and entropy rank/random only for RQ2. |
| Use CIFAR ResNet-20 | Replaces TASK 00's tentative CIFAR-stem ResNet-18 with a smaller, published CIFAR-native model. MobileNetV2 was considered. One model family keeps the study feasible and bounds conclusions. |
| Use one budget and five deterministic views | Exactly three average passes make the rank and random allocations directly comparable to fixed three-view TTA. Report fixed-five as an above-budget reference. A two-view SA-TTS-style proxy is outside the minimum matrix. The study does not compare against the complete SA-TTS or Son–Kang methods. |
| Pair the random masks | A mask and its complement each spend the same passes as ranking. Their average removes arbitrary random-mask advantage from the primary additive accuracy estimate while retaining two auditable, cost-valid allocations. |
| Exclude independently listed duplicate IDs before sampling | The authors document train–test and within-test duplicates. Use published indices with a fixed hash-based draw and do not use test pixels, labels or scores to draw the subset. |
| Keep the result size small and interpretations bounded | Three trainings, two primary contrasts, eight conditions and one shared view cache. The bootstrap measures test-sampling variation conditional on three models. Small or negative effects remain reportable. |

## Open decisions and owners

| Human owner | Pending decision or input |
|---|---|
| Research team | Approve the two contrasts, architecture change, duplicate-screened subset, and exact budget, or request changes on the draft PR. Assign attributable responsibilities including a test steward. Explicitly authorize implementation separately if the scientific review passes. |
| Instructor or course contact | Resolve timeline, course template and route conflicts. Supply the editable template and deadline, proposal/mock-review and late-policy status. Confirm grade cutoff and course-use expectations for CIFAR. |
| Data steward or designated team member | Verify permitted use and upstream terms for CIFAR before acquisition. Confirm archive integrity and duplicate metadata revisions when authorized. Document how any shared assets are licensed. |
| Literature owner | Seek legitimate access to Son–Kang full methods before claiming a reproduction. Verify a suitable workshop author call and window only if a venue plan is pursued. |
| Compute owner | Measure the pilot after authorization, record actual throughput, memory and checks, and request a full-run decision from the team. Any scope reduction must precede official test inference. |

**Gate.** Review and approve the protocol or return it for revision. Scientific acceptance leaves implementation and training pending explicit approval.
