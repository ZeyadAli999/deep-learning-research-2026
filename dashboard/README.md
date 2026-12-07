
# ShiftLab

ShiftLab presents *From Uncertainty to Predicted Benefit: Budgeted Test-Time Augmentation under Corruption Shift*. The overview links the accepted V1 experiment to the registered V2 question. Each study keeps its own evaluation population, so a difference in raw macro accuracy cannot identify the effect of changing the policy.

## Run locally

From this directory, use Node.js 22.13 or newer and Python 3.11 or newer.

```powershell
npm ci
python tools/build_data.py
npm run dev -- --port 4188
```

Open [ShiftLab](http://127.0.0.1:4188/). The default snapshot is generated from the 168 accepted V1 policy cells, V1 paired effects, and the tracked Task 15 Phase A and ResNet-20 seed-17 receipts. Its timestamp is the recorded evidence cutoff. The dashboard has no connection to Kaggle. A newer operational snapshot may show more progress.

## Audit and corrections

| Initial finding | Task 16R correction |
|---|---|
| All-budget policy means pooled policies measured at different budget sets. Model scopes could also pool architectures. | Comparisons default to three passes. Policy tables and drill-downs share the selected architecture, seed, family and budget. All-model views render separate panels. CSV rows include the actual architecture and budget. Curves compare each budget independently and render a single observed point at each coincident endpoint. |
| Overview chose the first V2 effect, or reused the V1 effect when V2 was pending. | Separate architecture rows and a fixed registered scope for the 45 new-type conditions. Display seed effects, sample SD and paired 95% or Bonferroni-adjusted 97.5% intervals. The plots share a scale for effects in the same unit. V1 estimates bear their own archival scope label. |
| A self-reported 450-shard count could admit untrusted aggregates. | Require an independently pinned reviewed manifest and exact file digests. Check replay pins, score receipt, all six segment identities and 9,900 policy cells, exact pass counts, flip identities, primary seed effects and interval validity. Invalid input stops the build before writing a snapshot. |
| Dated queue events resembled live telemetry, and one cache receipt appeared under runtime benchmarks. | Dated evidence labels and a standalone execution-evidence view separate queue observation, worker seconds, account-meter GPU minutes, actual cache forwards and logical passes. A policy latency or energy benchmark is unavailable. |

V1's accepted entropy-minus-random contrast is +0.639 pp, with adjusted interval [0.550, 0.729] pp. The matched table retains fixed-three's 72.264% versus entropy's 72.059%. The variable-spend threshold comparison has its own archival panel, including signed and absolute drift, and describes the two conditions where noise calibration worsened drift. All displayed metrics and intervals come from Task 07 or are scoped reductions of its values.

The interactive allocation demo uses 12 illustrative rows and separately shows the registered 120-image quota and pass count. At budgets 1–5, respectively, 0, 30, 60, 90 or 120 images receive the four extra views. The synthetic examples are displayed only in the demo.

## Future steward release import

1. Obtain the reviewed Task 15 aggregate export. The dashboard uses only `execution.json`, `primary.json` and `condition-policies.csv`. The steward or scientific reviewer should confirm these are the reviewed exported bytes against the actual release and source receipts.
2. Have the reviewer produce a JSON manifest with `schema: 1`, `scope: "task15-reviewed-official-steward-aggregates"`, the approved `lock_sha256`, a timezone-qualified ISO `reviewed_at`, and a `files` object mapping exactly the three filenames above to their lowercase SHA-256 digests. Obtain the manifest SHA-256 through a separately trusted channel, such as the accepted scientific PR review. A checksum bundled alongside untrusted files cannot authenticate those files.
3. Run the importer with that independently obtained digest.

```powershell
python tools/build_data.py --v2-aggregates $aggregateDirectory --reviewed-manifest $reviewedManifestPath --trusted-manifest-sha256 $trustedSha256
npm run build
```

The builder pins the registered Phase A lock, release and receipt bindings. It checks the condition/policy grid and independently derives the primary seed means and sample SDs from reviewed condition rows. Confidence intervals remain steward-derived. The browser consumes the generated snapshot and displays its review time and manifest identity in the exported V2 report. A trusted build and serving origin are part of this boundary. No official V2 export is available for this revision, so integration and review on real steward output remain pending. The checked-in synthetic tests never build a production snapshot. Keep raw predictions, labels, per-example outputs, private artifacts and receipts containing private material out of the dashboard distribution.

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
```

The TypeScript and production build passed, with eight TypeScript tests and six Python tests passing. The browser audit exercised the 1440×1000, 820×1050 and 390×960 layouts, keyboard skip navigation, accessible names on the statistics view, the pending V2 state, exact-budget demo, V1 policy and condition drill-downs, and interval toggles. It checked for viewport overflow, console warnings and errors. The project has no configured standalone linter or full accessibility conformance audit.

- [Desktop overview](screenshots/task16r-desktop.jpg)
- [Tablet overview](screenshots/task16r-tablet.jpg)
- [Mobile overview](screenshots/task16r-mobile.jpg)
- [V1 paired effects](screenshots/task16r-v1-effects.jpg)
- [Synthetic method demo](screenshots/task16r-method.jpg)
