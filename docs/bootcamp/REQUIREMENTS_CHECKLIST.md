# Course and scientific requirements

Source schedule and page numbers refer to the instructor [Student Guide](../course/Deep_Learning_Project_Student_Guide_extracted.md), [Guidelines](../course/project_guidelines_extracted.md), [template preview](../course/main_extracted.md) and [review form](../course/review_form_extracted.md). The [research gate](research_gate_report.md) maps the extracts in more detail. Original PDFs remain unavailable in the checkout for exact layout verification.

**Current course inputs.** Final submission is December 20, 2026. The internal target is December 18. Use the LaTeX IEEEtran conference format. The user reports instructor approval for this project, CIFAR-10/CIFAR-10-C and Kaggle cloud training.

## TASK 01 and 01R documentation

- [x] RQ1 tests frozen cutoff transfer and RQ2 tests equal-cost allocation, each with a primary hypothesis and explicit scope of claims. [Final protocol](FINAL_PROTOCOL.md)
- [x] Single-pass, fixed-TTA and same-budget random controls, per-view accounting, protected test protocol, three independent seeds, ablations and paired uncertainty. [Experiment matrix](EXPERIMENT_MATRIX.md)
- [x] Official data endpoints reachable by HEAD. Upstream image-use terms, complete Son–Kang methods and full transfers are unverified. [Source status](FINAL_PROTOCOL.md)
- [x] Proposal and compute plan specify private Kaggle for pilot training, full training, heavy experiments and final inference, local CPU for development and tests, and the RTX 3050 4 GB for lightweight checks. [Proposal draft](PROPOSAL_DRAFT.md) · [Compute plan](COMPUTE_PLAN.md)
- [x] Scientific core conditionally accepted. Review revisions document cache versus logical cost, the fixed-three comparison, complementary random masks, bounded bootstrap inference and superseded TASK 00 options. [PR #3 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/3#pullrequestreview-6179582622) · [Decision log](DECISION_LOG.md)
- [x] TASK 02 repository, synthetic pipeline, model and recovery checks specified. [Implementation plan](TASK_02_IMPLEMENTATION_PLAN.md)
- [x] Synthetic-only implementation and private Kaggle execution verified at their documented scope. [Synthetic preflight](KAGGLE_PREFLIGHT.md)
- [x] IEEEtran manuscript skeleton with planned tables and figures and pending results. [Manuscript](../../paper/README.md)
- [ ] Clear source/platform terms for the Kaggle input route and separately authorize acquisition. Verify official archive digests and safe extraction for approved data. Verify duplicate metadata and label alignment before locked scoring. [Data route](CIFAR_DATA_ROUTE.md)
- [ ] Finish corrected synthetic recovery. Request explicit approval for the measured train/validation-only Kaggle pilot after recovery and data-route clearance. Measure the pilot before any full-run approval.

## Instructor deliverables

| Evidence still needed | Requirement and source |
|---|---|
| Team registration and ownership | 3–4 humans, each with attributable substantive work and Git commits. Register via the official route. Keep peer evaluations confidential. Guide pp. 1–3, 5, 8 and Guidelines §§3, 5. |
| Actual proposal PDF | One page with hypothesis, literature positioning, data, baselines, metrics, compute and intended venue plus fallback. Confirm whether the instructor supplies a course-specific IEEEtran overlay and verify page fit. Guide pp. 3–4 and Guidelines §§2–4. |
| Mock review | Full draft PDF with main results for feedback. Confirm the current feedback route and timing. Guide p. 4 and Guidelines §§3, 7. |
| Locked real results | Fixed splits, fair validation-only tuning, at least three seeds and sample SD, ablations, uncertainty and error analysis. Record hardware and actual runtime, then execute the approved test protocol once. Guide pp. 3, 7–8 and Guidelines §6. |
| Final manuscript | Named PDF plus LaTeX source. At most eight pages of main text from Introduction through Conclusion. Include Abstract, Introduction with contributions, Related Work, Method, Experimental Setup, Results and Analysis, Conclusion, Limitations, Author Contributions, LLM-Use Statement, References and Appendix A reproducibility checklist. Use verified BibTeX and remove template TODOs. Guide pp. 4–5, 10 and Guidelines §§4, 11. |
| Final reproducibility package | Tagged submitted commit, readable PyTorch, fixed configs and seeds, split and hardware details, environment file, and one README command for each table and figure. Guide pp. 4–5, 8, 10 and Guidelines §§3–4, 6. |
| Individual and team assessment | Every member presents and answers directed Q&A in a 12-minute talk plus five-minute Q&A. Submit each confidential evaluation through the official route. Review form shows 11 shared marks and one individual mark. Guide pp. 4–8 and review form pp. 1–2. |
| Optional venue bonus | Separate instructor approval and author consent. Verify current author call, anonymity, concurrent submission, AI policy, proof route and grade cutoff. No external submission is part of TASK 01. Guide pp. 9–10 and Guidelines §§8–11. |

**Remaining course logistics.** Confirm the exact submission hour and route, course-specific overlay if any, proposal and mock-review status, late policy and separate grade cutoff. The published source extracts retain their differing historical schedules. The user-confirmed deadline and IEEEtran format govern current work. The human authors review the evidence and disclose AI assistance.
