
# ShiftLab

ShiftLab presents *From Uncertainty to Predicted Benefit: Budgeted Test-Time Augmentation under Corruption Shift*. The overview links the accepted V1 experiment to the registered V2 question. Each study keeps its own evaluation population, so a difference in raw macro accuracy cannot identify the effect of changing the policy.

## Run locally

From this directory, use Node.js 22.13 or newer and Python 3.11 or newer.

```powershell
npm ci
python tools/build_data.py
npm run dev -- --port 4188
```

Open [ShiftLab](http://127.0.0.1:4188/). Without a trusted V2 import, the default snapshot shows the 168 accepted V1 policy cells and the archived Task 15 Phase A and seed-17 receipts with their evidence timestamp. The dashboard has no connection to Kaggle. The separate completed Task 15 release is available for review.

## Audit and corrections

| Initial finding | Task 16R correction |
|---|---|
| All-budget policy means pooled policies measured at different budget sets. Model scopes could also pool architectures. | Comparisons default to three passes. Policy tables and drill-downs share the selected architecture, seed, family and budget. All-model views render separate panels. CSV rows include the actual architecture and budget. Curves compare each budget independently and render a single observed point at each coincident endpoint. |
| Overview chose the first V2 effect, or reused the V1 effect when V2 was pending. | Separate architecture rows and a fixed registered scope for the 45 new-type conditions. Display seed effects, sample SD and paired 95% or Bonferroni-adjusted 97.5% intervals. The plots share a scale for effects in the same unit. V1 estimates bear their own archival scope label. |
| A self-reported 450-shard count could admit untrusted aggregates. | Require an independently pinned reviewed manifest and exact file digests. Check replay pins, score receipt, all six segment identities and 9,900 policy cells, exact pass counts, flip identities, primary seed effects and interval validity. Invalid input stops the build before writing a snapshot. |
| Dated queue events resembled live telemetry, and one cache receipt appeared under runtime benchmarks. | Dated evidence labels and a standalone execution-evidence view separate queue observation, worker seconds, account-meter GPU minutes, actual cache forwards and logical passes. A policy latency or energy benchmark is unavailable. |

V1's accepted entropy-minus-random contrast is +0.639 pp, with adjusted interval [0.550, 0.729] pp. The matched table retains fixed-three's 72.264% versus entropy's 72.059%. The variable-spend threshold comparison has its own archival panel, including signed and absolute drift, and describes the two conditions where noise calibration worsened drift. All displayed metrics and intervals come from Task 07 or are scoped reductions of its values.

The interactive allocation demo uses 12 illustrative rows and separately shows the registered 120-image quota and pass count. At budgets 1–5, respectively, 0, 30, 60, 90 or 120 images receive the four extra views. The synthetic examples are displayed only in the demo.

## Reviewed steward release import

1. Export the exact Git blobs from the accepted Task 15 source commit `2c05159d33b3ab3e145774f029dff78375c5b394`. The dashboard uses only `execution.json`, `primary.json` and `condition-policies.csv`. Use a Git archive so checkout line-ending conversion cannot alter the reviewed byte hashes.
2. Obtain the SHA-256 of the [manifest at 0ada5c2](https://github.com/ZeyadAli999/deep-learning-research-2026/blob/0ada5c2d14ad0813ea61f92aa0d7788be605ffe0/docs/v2/evidence/task15/reviewed-aggregate-manifest.json) through the separate reviewer check. The manifest binds the three import files, all 15 release artifacts and the scorer's completed receipt. A locally generated checksum provides a comparison value for review.
3. Run the importer using the separately confirmed digest. Set `$aggregateDirectory` to the exported results directory, `$reviewedManifestPath` to the exact reviewed manifest file, and `$trustedSha256` to the independently confirmed digest.

```powershell
python tools/build_data.py --v2-aggregates $aggregateDirectory --reviewed-manifest $reviewedManifestPath --trusted-manifest-sha256 $trustedSha256
npm run build
```

The builder checks the condition/policy grid, exact costs, complete scorer receipt binding, and primary seed means and sample SDs. Confidence intervals come from the reviewed steward release. The completed view displays two separate architecture effects, zero references and numerical axes, paired transfer summaries, and verified per-segment execution. Transfer summaries use the complete source, new-type and V1-type scopes at budget three. The policy table and heatmap use the active model, seed, corruption family and budget selection.

The complete evaluation passed scientific review at the pinned Task 15 release. Official dashboard ingestion awaits the separately trusted manifest digest. The importer fixtures run in tests only. Private predictions, labels, checkpoints and credentials stay outside the dashboard distribution.

## Files and flow

- `tools/build_data.py` is the offline trust boundary. It emits the ignored `public/research.json` from tracked V1 inputs and optional reviewed V2 aggregates.
- `src/data.ts` checks the snapshot shape and provides filtering, exact-budget demonstration logic and architecture–budget–policy grouping.
- `src/main.tsx` owns research navigation and comparison scope. `src/panels.tsx` and `src/charts.tsx` render the timeline, drill-downs, heatmap, method demo and uncertainty plots. `src/styles.css` keeps the desktop three-column evidence view, moves evidence below the main view on tablet, and collapses navigation on mobile. `index.html` and `public/shiftlab.svg` provide the local tab icon.
- `tests/research.test.ts` and `tools/test_build_data.py` cover scientific regressions and release rejection. `tools/browser_qa.mjs` exercises the production build without downloading dependencies.

## Verification

```powershell
python tools/build_data.py
npm run build
npm test
python -m unittest discover -s tools -v
npm run preview -- --port 43215 --strictPort
# In another shell at the dashboard directory
node tools/browser_qa.mjs
# After the reviewed import and production rebuild:
node tools/browser_qa.mjs --reviewed
```

The production build, nine TypeScript tests and seven Python importer tests passed. Browser checks passed at 1440×1000, 820×1050 and 390×960 before the trusted import. They covered keyboard skip navigation, accessible names, viewport overflow, the closed V2 gate, exact-budget demo, V1 policy and condition drill-downs, and the interval toggle. The production browser logged zero warnings or errors. The official V2 browser checks and captures require the independently reviewed digest.

- [Updated V1 interval view](screenshots/task19-preimport-v1-effects.jpg)
- [Mobile pre-import QA](screenshots/task19-preimport-mobile.jpg)
