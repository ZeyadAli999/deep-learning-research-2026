# ShiftLab

ShiftLab presents the locked V1 and V2 studies in *From Uncertainty to Predicted Benefit: Budgeted Test-Time Augmentation under Corruption Shift*. The completed dashboard uses the independently reviewed Task 15 aggregates. It serves a versioned snapshot and requires no Kaggle connection.

## Run locally

From the `dashboard` directory, use Node.js 22.13 or newer and Python 3.11 or newer.

```powershell
git fetch origin codex/task15-v2-locked-evaluation
npm ci
npm run build
npm run preview -- --port 43215 --strictPort
```

Open [ShiftLab](http://127.0.0.1:43215/). The build first runs `tools/import_official.py`, which retrieves the pinned Git blobs, checks the independently confirmed manifest digest and all 15 release digests, then runs the validated importer. This preserves byte identity across Windows line-ending settings. The generated `public/research.json` and production bundle are build outputs. For Vite development, run `python tools/import_official.py` before `npm run dev -- --port 4188`.

## Results and scope

- **Statistical Analysis** shows the two registered V2 contrasts and their ordinary 95% and adjusted 97.5% intervals. Seed markers and the zero reference share a scale. The matched three-pass primary analysis uses 45 new corruption conditions. The source-noise and V1-type differences are descriptive.
- **Model Comparison**, **Compute Budgets**, and **Corruption Analysis** apply the selected model, seed, family and matched logical budget. V2 endpoints use the shared fixed-view prediction.
- **Ablation Studies** exposes help-only and entropy-only at budget three. Its fixed-scope diagnostics show prevalence, Brier scores, reliability bins and oracle headroom on the 45 new conditions across three seeds per backbone.
- **Execution Evidence** reports the completed six-checkpoint release with 450 sealed shards, 16.2 million actual cached image-view forwards and 67.2 GPU account-meter minutes. Logical passes, cache forwards and worker seconds are distinct measures.
- **Interactive Demo** uses labeled illustrative inputs. The V1 archival workspace keeps its original estimands and 168 policy cells.

## Verification

```powershell
npm run build
npm test
python -m unittest discover -s tools -v
# With the production preview running
node tools/browser_qa.mjs --reviewed
```

The production build, 10 TypeScript tests, eight importer tests and official browser QA passed. [Integration evidence](INTEGRATION.md) records the cross-artifact comparison, privacy checks and remaining review gates.

- [Desktop](screenshots/task19-official-desktop.jpg) · [Tablet](screenshots/task19-official-tablet.jpg) · [Mobile](screenshots/task19-official-mobile.jpg) · [Mobile results](screenshots/task19-official-mobile-results.jpg)
- [Paired effects](screenshots/task19-official-v2-effects.jpg) · [Calibration and oracle](screenshots/task19-official-v2-diagnostics.jpg) · [Execution evidence](screenshots/task19-official-v2-execution.jpg)
