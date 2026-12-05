# Implementation milestones and publication readiness

## Stage gates

| Stage | Work and evidence to retain | Advance when |
| --- | --- | --- |
| Protocol review | Verify prior-art positioning, approve the primary population and inferential scope, inspect fixed comparators and ablations, and decide whether V2 remains a separate publication extension. | Scientific reviewer accepts the document and explicitly authorizes implementation. |
| Synthetic CPU implementation | Extend the V1 design with a versioned V2 config, MobileNet definition, development predictor, label-free replay and steward score entry points. Keep V1 behavior and CLI intact. Add synthetic fixtures only. | New synthetic correctness checks and relevant V1 regression checks pass. Pin the reviewed code and config. |
| Measured Kaggle pilot | Independently approved short MobileNet seed-17 workload and dev-only benches on both backbones. Measure rates, memory, shard persistence, resume and account constraints. Review event prevalence in authorized development data only. | Reviewer accepts measured feasibility, chosen runtime and explicit training budget. No target output has been seen. |
| Full MobileNet fits and predictor lock | Three sequential MobileNet jobs from scratch. Verify V1 ResNet identities, checkpoint selection, target-table reconstruction and development-only selection of both predictor variants. Freeze fit code, scaler, coefficients and diagnostics. | All six approved model identities and predictor fits are complete and verified. Steward establishes unused IDs and signs the separate data/evaluation lock. |
| Locked target run and scoring | Run only after explicit target-stage authorization. Build 450 immutable cache/replay shards with no labels mounted. Independently verify every seal and budget before steward scoring. | Aggregate outputs reproduce the preregistered calculations, report any deviations and retain all cells. |
| Scientific review | Audit numbers, protocol deviations, privacy and novelty against primary work. Decide how strongly to frame a paper and whether a separate replication is warranted. | Written scientific review before any manuscript submission or venue commitment. |

## Synthetic acceptance checks

- Exercise the four identity/five-view correctness combinations, changed-class ties with unchanged correctness, and the five-view probability aggregation and order. Check signed-label counts and that selected `Y` sums reproduce the difference from identity for each policy.
- Verify deterministic stratification and split hashes. Clean/noisy copies of one ID must remain together. Perturb validation values and show that fitted scalers and fit labels stay unchanged. Perturb extra views and target metadata and show that allocation does not change when identity predictions are held fixed. Reject official test access from fit and pilot commands.
- For each budget verify exactly `120b` passes with expected endpoint agreement, stable ID tie breaks, deterministic quotas under processing-order changes, and rejection of duplicated or incomplete chunks. Check random quarter-unit counts against the mean of the four exact-size masks. Check signed ranking and help-only can disagree on a fabricated example.
- Validate MobileNet tensor widths and spatial shapes, parameter/MAC accounting, finite FP32 gradients, frozen BatchNorm in eval, source/digest mismatch rejection, checkpoint recovery and the pilot/full-run isolation. Prove one five-view cache per checkpoint/condition replays all policies without additional backbone calls.
- Check archive traversal and link rejection, accepted-but-skipped auxiliary members, severity indexing, corrupted shards, foreign locks and invalid pass counts. Use label access instrumentation to prove verification completes before the label file opens. Compare paired analysis and frozen analysis settings with a hand-computable synthetic fixture and independently implemented aggregates. Keep validation timing and failed tests in the review record.

## Publication readiness

**Current status.** Scientifically promising as a controlled empirical extension, with no V2 performance evidence. The study broadens V1 to 75 conditions and two architectures, each with three seeds. The same small-image dataset, one bundle, pass-count proxy for compute, supervised predictor development, and offline chunking still limit scope. A larger matrix by itself gives neither a new algorithm nor a main-track case. [Prior art](RELATED_WORK.md)

**A persuasive workshop or empirical paper** would have credible paired effects, visible breakdowns of harm and correction, a clear treatment of fixed TTA and the strongest uncertainty comparator, and an aggregate reproduction path with the exact lock. A mixed or null result can support a useful failure-analysis paper if the headroom and calibration analyses explain where the hypothesis fails. Report all outcomes and retain the primary decision rules.

**A competitive main-track case** would ordinarily need an insight that generalizes beyond CIFAR-10-C, a cost-accounted comparison with a close learned reference or a stronger causal attribution of the gain, and ideally end-to-end measurement if making a practical compute claim. Strong support on both architectures with practically meaningful gains would justify considering that next stage. This plan includes no second benchmark or deployment latency experiment. Any future test inspired by V2 results needs a new protocol and independent evaluation evidence. Course submission and external-venue sign-off remain separate.
