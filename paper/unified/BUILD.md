# Unified IEEEtran build evidence

Task 19 compiled the named paper and supplement with Tectonic 0.17.0, the IEEEtran conference class, IEEEtran BibTeX style and Poppler. The first cache-only build stopped on a missing CM Type 1 font. A normal build cached the standard resources, and the final cache-only builds succeeded. The revised XeTeX font declaration removed the previous font-shape fallback. The final TeX logs contain no underfull/overfull boxes, missing characters, unresolved references, or unresolved citations. The host font loader reported a Fontconfig configuration notice during compilation.

| Artifact | Pages | SHA-256 |
|---|---:|---|
| `unified-manuscript.pdf` | 6 | `22901af2b12316f39c90fb881f247067aeb4d959cf470430209a639ffbc59c32` |
| `unified-supplement.pdf` | 3 | `dc11c859f48c9a4ea2a6900459c40d628a439657da3f5ab4a8c05b329d9cf91b` |

Poppler rendered every page at a 1,280-pixel long edge. The paper was visually checked for table alignment, two-column layout, plotted seed markers, legends, mathematics and diagram labels. The supplemental plots and linked tables were visually checked. Figure objects are vector. The paper ends its Conclusion on page 5, with the conservative main-section page count at six, below eight.

The original V1 figure and table scope comes from the archival V1 build and accepted estimands. The CPU cross-check verified all 15 frozen V2 Git blob identities, 9,900 scoped rows and 450 groups, the six primary seed effects, both interval pairs and sample SDs, stratum summaries, flip and oracle claims, and the V1 effect macros. It also checked the four exact vector figure copies and all 27 PDF pages across the paper, supplement and talk. See the [claim-to-evidence matrix](CLAIM_TO_EVIDENCE.md) for the scopes and the [build commands](README.md#reproduce).
