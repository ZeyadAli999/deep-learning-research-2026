# Preliminary IEEEtran build evidence

Built on December 8, 2026 in the separate manuscript worktree with Tectonic 0.17.0+20260731, IEEEtran conference class and IEEEtran BibTeX style. The final build used the cached public TeX resources after retrieving the missing font from the standard Tectonic bundle. Times New Roman is selected through the same XeTeX path as the accepted V1 build. No training or evaluation computation entered this build.

| Check | Observed result |
|---|---|
| PDF format | US Letter, 612 × 792 pt, five physical pages. Introduction starts on page 1 and Conclusion ends on page 4, so four pages count as main text. |
| References and floats | 14 resolved references, two original vector methodology diagrams and three tables. The two architecture columns contain 12 explicit Pending entries. |
| Rendering | Poppler rendered all five pages at a 1,100-pixel long edge. The first visual pass caught overlapping diagram labels. The revised diagram anchors and all five final pages were visually inspected. Both diagrams are vector and the PDF has zero raster image objects. All extracted text blocks are within the page boundaries. |
| Compiler diagnostics | No overfull boxes, undefined citations or undefined references in the final log. The log retains underfull line notices and a font-shape fallback diagnostic, plus host font discovery warnings. The rendered pages and captions remained legible. |
| V1 numbers | Ran the existing aggregate-table generator with its single write intercepted in memory. Its output matched the frozen V1 numeric source. It checked 90 epoch records, 24 seed-condition caches, matched budgets, flip identities and both paired point effects. |
| V2 factual scope | Checked the 7,200 IDs, 7,271 eligible IDs, 329 duplicate exclusions, 2,400 V1 exposed IDs and zero overlaps against committed Phase A evidence. Confirmed 75 label-free condition identities, 6 frozen backbones, 12 coefficient digests and 48 development candidates. Clean-validation results and support claims come from the accepted Task 14 aggregates. |

PDF SHA-256 `69f4a2e9a53937be083e84400536811c08db8a1b8b0e960930ac050673372fc8`.

The V1 artifacts referenced by this draft come from the accepted frozen release. The V2 target tables and plots require the signed-off steward aggregates. See [the integration checklist](README.md#final-result-integration) before replacing the pending fields.
