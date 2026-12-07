# Task 17A review draft

The draft unifies the accepted V1 evidence and registered V2 evaluation under one question. What should receive extra views when model evaluations are limited? The document is preliminary until the complete Task 15 steward release and independent scientific and editorial review. The accepted V1 release, commit `65a9cbd48322aab3edf0a50d41a2d05ddf8028cd`, remains the archival baseline.

## V1 manuscript audit and unified contribution

| Existing V1 strength or issue | Unified manuscript treatment |
|---|---|
| Accepted results and two separate prespecified questions | Retains the original calibrated-threshold transfer and entropy-versus-random estimands and both adjusted intervals. Reuses the frozen generated V1 numeric macros and policy/primary tables directly. |
| Negative evidence carries the next question | Reports mean noise underspending, both adverse drift conditions, both directions of flips and the descriptive fixed-three lead. Makes explicit that fixed-three changes view composition and allocation pattern, so its descriptive lead does not isolate ranking. |
| Single backbone and eight target conditions | Contains a separate V2 population and 75-condition matrix with the two registered architecture-specific primary comparisons. The 45 new-type conditions define primary inference, with weather the only wholly new family. |
| Risk of treating the expanded study as an accuracy improvement over V1 | Makes the connection through motivation and controlled design. V2 uses unused official IDs, new conditions and two backbones. Cross-study raw macro differences are not treatment effects. |
| Scope of uncertainty | Preserves the paired chunk bootstrap and separate seed sample SD. Shared training seed labels do not justify inference over an architecture population. |
| No timing benchmark for a deployed selector | Reports logical costs and actual shared-cache work distinctly. The V2 cache count is a planned 16.2 million image-view passes before retries, and no interim completion count appears as a paper result. |

The central contribution is a controlled test of **which images receive the same four-view upgrade at the same logical cost** after seeing identity only. V1 provides empirical motivation. V2 tests a two-backbone transfer question using an unseen test slice, fixed quotas and a help-only contrast using the same fitted model. The manuscript currently claims a design and a pending test, rather than evidence for an improved V2 method.

## Closest-work boundary

- **ARoute** already defines an identical signed difference of two correctness indicators and the same expected help-minus-harm decomposition. Its implemented batch policy predicts the only-strong-correct event from the query, divides by a predicted incremental cost, and chooses retrospective matched-spend cutoffs using realized costs. Our action is a same-backbone augmentation bundle after identity, with constant extra cost and an integer quota. We fit both event probabilities, then compare their signed difference with help-only. This is an empirical distinction in a different modality and action, not priority for signed benefit or evidence of superiority over ARoute. [Author preprint, §§2.1 and 3.2–3.4](https://arxiv.org/html/2611.13209v1)
- **Learning Loss for TTA** predicts transform-specific losses with an auxiliary module. The locked study asks whether a fixed upgrade is allocated better by changing the recipient score with identity-view feature parity. [NeurIPS primary paper](https://proceedings.neurips.cc/paper_files/paper/2020/file/2ba596643cbbbc20318224181fa46b28-Paper.pdf)
- **Better Aggregation in TTA** established that TTA creates harmful and helpful reversals even if mean accuracy improves. The signed flip target and reporting both rates build on that observation. [Author paper](https://arxiv.org/abs/2011.11156)
- **Content-sensitive budgeted classification** studies choosing among resolutions or computation stages and therefore limits claims of novelty for batch resource allocation. [Author preprint](https://arxiv.org/html/2607.23997v1)
- **MobileNetV2** supplies the original inverted residual and linear bottleneck design. Our width, stride and training adaptations are specified in the registered V2 implementation. [Author paper](https://arxiv.org/abs/1801.04381)
- V1 citations are reused from its [primary-source audit](../BUILD_EVIDENCE.md#primary-source-citation-audit). Keep Son and Kang at the level supported by the available abstract and do not claim to have reproduced the originals. The [V2 comparison matrix](../../docs/v2/RELATED_WORK.md) covers additional related designs. None is a registered head-to-head comparator.

## Main-text page budget

Allocations are planning limits in physical IEEEtran page equivalents. The final PDF must satisfy the eight-page bound from Introduction through Conclusion, including pages carrying main-text floats. Placing the conclusion ahead of the unnumbered Limitations and other back matter follows the course notes.

| Material | Pages reserved | Completion state |
|---|---:|---|
| Introduction and contribution claims | 0.75 | Narrative complete for review. Update only the outcome sentences after V2 scoring. |
| Related work and novelty boundary | 0.75 | Draft complete. Recheck citation metadata before release. |
| Methodology and vector decision diagram | 1.25 | Draft complete from the locked design. |
| Experimental setup, architecture and statistics | 1.25 | Draft complete. Add verified execution totals after scoring. |
| V1 and V2 results, including figures | 2.75 | V1 and V2 development evidence available. V2 target table, figures and descriptive diagnostics await steward aggregates. |
| Discussion and conclusion | 1.00 | V1 synthesis complete. V2 interpretation and abstract update await verified effects. |
| **Planned main text** | **7.75** | A quarter-page reserve remains. Use the aggregate supplement for full condition and calibration grids. |

## Final-result integration

1. Require the independently verified full-matrix receipt and the reviewed Task 15 aggregate release. Verify the frozen lock, 450 shards, 27,000 chunks, 9,900 policy aggregate rows, 594,000 policy-chunk cells, exact budgets and execution accounting. Separate completed cache forwards from repeats and GPU charges. Keep the steward workflow and official labels outside manuscript authoring.
2. Fill the six V2 result rows for both architectures from reviewed `primary.json`. Verify the 45-condition scope, each seed effect, mean, sample SD, ordinary 95% interval and adjusted 97.5% interval against the steward and the independent count-to-bootstrap audit. Use both architecture rows even when their signs disagree.
3. Use the registered `budget-accuracy.pdf` and `condition-policies.csv` for budget curves and the fixed-three, entropy, signed-benefit and expected-random references. Show shared endpoints and separate architecture scales only when labeled. Report all registered baselines at their matched cost in the supplement. Retain `primary-intervals.pdf` as the supplement or in the main text if space allows.
4. Use `condition-contrasts.csv`, `secondary.json` and `corruption-and-flips.pdf` to report attribution and family/severity failures using the registered splits. Show help, harm and net accuracy with stated denominators. Report both ablations, including null or adverse findings.
5. Use `calibration-bins.csv`, `calibration-events.csv`, `oracle-headroom.csv`, and `calibration-and-headroom.pdf` to interpret calibration and the label-only upper bound. Treat these as descriptive and keep the full vector figures and tables in the supplement. Check `execution.json` before stating actual work.
6. Update the abstract, results, contribution evidence and conclusion together. An adjusted lower endpoint above zero supports that backbone; both lower endpoints above zero support the two-backbone claim. If an interval includes zero, report unresolved improvement and the range compatible with it. If an upper endpoint is below zero, report adverse accuracy. In mixed outcomes give each architecture its own sentence. Preserve the registered hypotheses, comparisons, condition weights and cutoffs. Do not replace a missed primary with a favorable secondary.
7. Cross-check every table, figure and claim against the independently reviewed release, count the final main pages, verify authorship and disclosures, and obtain the final scientific and editorial review. Integration into ShiftLab is a separate reviewed action.

## Course compliance and open editorial risks

| Requirement | Status |
|---|---|
| Official IEEEtran LaTeX conference layout and up to eight main pages | Draft uses the IEEEtran conference class. The build record counts physical main-text pages. Recheck after final-result floats. |
| Required scientific sections | Abstract, Introduction and contributions, Related Work, Methodology, Experimental Setup, Results, Discussion, Conclusion, standalone Limitations, References and Reproducibility Checklist are included. |
| Fair comparisons and statistical reporting | Three seeds per backbone, locked test isolation, exact costs, paired uncertainty, two separate primary effects and ablations are specified. Target evidence remains a release dependency. |
| CRediT-style Author Contributions and LLM-Use Statement | Included using the author order, affiliation and roles previously confirmed for the project. The team should verify and update the description against each person's actual V2 manuscript contribution. |
| Reproducible artifacts | The source, two original vector methodology diagrams, accepted aggregate references and compiled preliminary PDF are in this branch. Final source packaging and repository tag follow acceptance. |
| Course logistics | Confirm the official submission hour, route and any instructor overlay. The user-confirmed deadline is December 20, with December 18 as the internal target. Verify instructor access, individual Git attribution, mock-review receipt and confidential peer evaluations. The joint presentation still needs the reviewed V2 evidence. |

The paper's main weaknesses are external validity of synthetic corruptions on small images, three training seeds, transfer from two development noise processes, a single five-view action, approximate duplicate screening, and the lack of an online latency or energy benchmark. The novelty case is empirical and may remain modest if the signed predictor gives small, mixed or adverse results. The private processing and evidence route is documented by the prior studies; this draft requires no new data access.

## Build

From `paper/unified/` with Tectonic and Poppler available:

```powershell
New-Item -ItemType Directory -Force build | Out-Null
$env:SOURCE_DATE_EPOCH = '1796688000'
tectonic --only-cached --keep-logs --keep-intermediates --outdir build main.tex
pdfinfo build/main.pdf
pdftoppm -png -scale-to 1100 build/main.pdf build/page
```

The first build on an empty cache may need the normal Tectonic fetch of public TeX resources. The PDF is compiled from the repository paths because the unified draft references the archival V1 bibliography and generated numeric macros without copying or overwriting them. See [build evidence](BUILD.md) for the render and checks.
