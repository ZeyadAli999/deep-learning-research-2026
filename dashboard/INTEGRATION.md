# Official ShiftLab integration evidence

The project owner authorized ingestion after independent verification of the manifest at commit `0ada5c2d14ad0813ea61f92aa0d7788be605ffe0`. The confirmed SHA-256 was `948be7d4de9ea9858fe29f0a3eace05d0249eef9437063cfae3b7848eef6af15`. All 15 release files matched on the reviewer side and in the importer. The files come from the frozen Task 15 commit `2c05159d33b3ab3e145774f029dff78375c5b394`. The original verifier remains `CANCEL_ACKNOWLEDGED`. The independent human-steward exception and genuine scorer `COMPLETE` are retained in the evidence. [Pinned manifest](https://github.com/ZeyadAli999/deep-learning-research-2026/blob/0ada5c2d14ad0813ea61f92aa0d7788be605ffe0/docs/v2/evidence/task15/reviewed-aggregate-manifest.json) · [Frozen Task 15 release](https://github.com/ZeyadAli999/deep-learning-research-2026/tree/2c05159d33b3ab3e145774f029dff78375c5b394/docs/v2/evidence/task15/results)

## Quantitative cross-check

The audit matched every one of the 9,900 browser policy rows across 450 condition groups against the steward CSV, including budget, deviations, helpful flips and harmful flips. It checked both complete primary effects, six seed effects, sample SDs and both confidence interval pairs against the reviewed primary JSON. It recomputed 880 secondary summaries, 20 pooled calibration bins, four event summaries and ten oracle points from the official aggregates.

| Backbone | Signed benefit minus entropy, pp | Paired 95% CI | Adjusted 97.5% CI | Oracle headroom at b=3, pp |
|---|---:|---:|---:|---:|
| ResNet-20 | −0.154218 | [−0.196299, −0.112858] | [−0.202572, −0.106377] | 1.9461 |
| MobileNetV2-0.5 | −0.104835 | [−0.132716, −0.077263] | [−0.136934, −0.073456] | 1.7897 |

The primary estimands use three logical passes per image, 45 new conditions and three seeds per backbone. Calibration pools full-upgrade event outcomes on the same new-type scope. The oracle uses the same quota with scored outcomes. The dashboard displays these fixed-scope diagnostics independently of exploration filters for seed, family and budget. Both primary estimates are adverse. The source-noise gains remain descriptive.

The dashboard claims were compared to the [unified manuscript and supplement](https://github.com/ZeyadAli999/deep-learning-research-2026/tree/ba14dc4bc26c9e29ce9709210b6ffa81dd58366e/paper/unified) and the [presentation, notes and defense bank](https://github.com/ZeyadAli999/deep-learning-research-2026/tree/05c69bce09409babbf4f106131330a06fbecc1b8/paper/unified-talk). The cross-check covered four exact vector copies and all 27 PDF pages. Scientific sources and scoring code were outside the dashboard diff.

## Build, browser and privacy

- `npm run build` verified all 15 files, built the official snapshot, passed TypeScript compilation and bundled the site with Vite. The browser payload SHA-256 was `ff73ff19e763a8e87c55438b450861cbf16e8b22fa60723e87178c441bd7b1f1`.
- `npm test` passed 10 tests with zero skips. `python -m unittest discover -s tools -v` passed eight importer tests, including rejection of changed diagnostic bytes, a wrong trusted digest, and a non-complete scorer.
- `node tools/browser_qa.mjs --reviewed` passed at 1440×1000, 820×1050 and 390×960. It exercised all five budgets, model and seed settings, both interval displays, both ablations, calibration, oracle headroom, and completed execution. It checked keyboard skip navigation, accessible controls and data-region names, viewport overflow, and console errors. These are targeted accessibility checks. The first run exposed an ASCII-versus-Unicode minus-sign expectation in the browser test. The corrected assertion passed against the same numeric output.
- The browser JSON has an allowlisted aggregate schema. The production files passed checks for unexpected artifact types and credential-like content. Private predictions, label arrays, checkpoint weights, and credentials remain in controlled storage. The matched input files are read locally from Git, and the generated snapshot and bundle stay out of Git.

The dashboard is ready for its review on Draft PR #16. Manuscript, presentation, and whole-project release acceptance are separate. The team still owns final author attribution, presentation rehearsal, and course submission and tag decisions.
