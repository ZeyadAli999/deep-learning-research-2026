# Mock review and presentation

## Release review response

The scientific and editorial review accepted the locked claims and requested release corrections. This response records the changes for final review. The formal course mock-review receipt remains a separate item for the team to confirm with the TA. [Anchored PR #8 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/8#pullrequestreview-6198046752)

| Review request | Release response |
| --- | --- |
| Current repository and simple aggregate reproduction | The root README leads with the accepted results and provides commands for all manuscript tables and figures. Training curves now regenerate from the committed epoch and summary records. Verification used a new reporting environment. |
| Course naming, contributor roles and anonymity | The named manuscript uses “LLM-Use Statement” and maps the team-confirmed contributions to CRediT roles. The anonymous PDF suppresses identifying manuscript details. The source archive is for private course review. |
| Controlled ablations and closest related work | The manuscript identifies its two controlled ablations. It cites Yang's zero-shot CLIP study of path redundancy and entropy-based stopping and explains the narrower questions under locked corruption shift. No new results enter the manuscript. |
| Rebuild, consolidate and prepare hand-in | Build evidence, verified PDFs, complete source archive, checklist and proposed tag are in the [release manifest](RELEASE.md). The team still verifies actual contributions, instructor access, course overlay and hand-in logistics. |
| Bonus eligibility and realism | The [venue shortlist](PUBLICATION_OPTIONS.md) gives current official dates, tier, author requirements, costs and limitations for each option. External submission remains subject to the instructor's approval. |

## 12-minute presentation

| Time | Proposed speaker | What to show |
| --- | --- | --- |
| 0:00–3:30 | Rewan Mosaad | Research question and contributions, related work, and the distinction between threshold transfer and allocating a fixed number of views. Explain why parity in pass counts matters. |
| 3:30–7:30 | Zeyad Said | Locked split, validation-only calibration, two ablations, 360 passes per matched chunk, sealed-label workflow, and separation of logical passes from cache computation. |
| 7:30–12:00 | Khaled Mohamed | Both adjusted intervals, seed variation, two adverse drift conditions, matched-cost accuracy, helpful and harmful flips, and the descriptive fixed-three lead. Close with the one-backbone and offline-allocation limits. |

## Five-minute directed Q&A

- **Rewan.** What differs from Yang's two workshop papers? Why does rank versus random isolate a narrower question than comparing rank versus fixed three?
- **Zeyad.** How did the protocol prevent test leakage? Explain what got sealed before labels were joined and why the identity pass counts toward every policy.
- **Khaled.** What variability does the paired bootstrap capture? Explain why a reduction in absolute drift can coexist with systematic underspending and why the fixed-three comparison is descriptive.

Set aside roughly 90 seconds per author and 30 seconds for a follow-up. Each author should verify their answers and the evidence supporting their stated contribution before the rehearsal.
