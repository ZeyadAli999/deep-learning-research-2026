# ShiftLab Research Console

A local, read-only dashboard for the selective test-time augmentation studies. The layout uses three desktop columns, a compact metric grid, scoped scientific charts and a separate recorded activity feed. The interface has its own identity and stage-based timeline.

## Run locally

From this directory, use Node.js 22.13 or newer and Python 3.11 or newer.

```powershell
npm ci
python tools/build_data.py --v2-observed-queue
npm run dev -- --port 4188
```

Open [the local dashboard](http://127.0.0.1:4188/). The queue option includes the two December 7 Task 15 submissions directly observed for this delivery. Omitting it builds a snapshot solely from the tracked verification receipts. The app does not poll Kaggle.

## Data and scope

- V1 scored values come from the tracked Task 07 policy and paired-effect CSVs in `paper/results/task07`. V1 charts and effects remain labeled when displayed for context in the V2 overview.
- V2 coverage and runtime come from the Task 15 lock and seed-17 receipt. Pending official accuracy, intervals, and flip metrics stay unavailable until the full matrix passes the steward gate.
- Import a completed Task 15 aggregate directory with `python tools/build_data.py --v2-aggregates <aggregate-directory>`. The adapter checks the frozen lock, independent verification of 450 conditions, all registered policy cells and exact logical costs. The app reads only the allowlisted aggregate fields. Regenerate the dev snapshot or rebuild the static bundle after importing new results.
- The allocation demo uses 12 explicitly synthetic rows. Each budget gives both policies exactly the same logical pass count. There are no sample images, test labels, private predictions, model artifacts or authentication material in the dashboard.
- Filter by study, architecture, seed, logical budget and corruption family. The paired-effect intervals keep their registered estimand. Policy and heatmap exploration use the visible scope. The compute curve preserves all budgets for that scope.

## Verification

```powershell
npm run build
npm test
python -m unittest discover -s tools -v
```

The production build and all eight automated tests passed. The V2 import test used synthetic aggregates in the production schema and verified rejection of an incomplete grid. The browser audit exercised filters and reset, activity categories, checkpoint navigation, table sorting, policy and severity drill-downs, interval toggles, legend controls, the exact-budget demo, and JSON and CSV downloads. Desktop layouts were inspected at 1440px and 1920px and mobile navigation at 390px. The inspected browser reported no warnings or errors.

## Browser captures

- [1440px overview](screenshots/overview-1440.jpg)
- [1920px overview](screenshots/overview-1920.jpg)
- [Synthetic allocation demo](screenshots/allocation-demo.jpg)

These are captures of the running app. The visible browser capture for the 1440px viewport excludes the native scrollbars. The isolated Task 16 worktree added only dashboard files. Both Task 15 runner processes stayed active and the V1 release was preserved.
