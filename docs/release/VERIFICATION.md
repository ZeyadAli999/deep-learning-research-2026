# Fresh-clone verification

The candidate combines the accepted paper, talk, official dashboard, and manifest histories through Git merges. A separate single-branch clone using Git transport (`--no-local`) initially exposed a missing Task 15 ancestor. Integrating the exact reviewed manifest commit carried both the manifest and scorer release into the candidate history. The pinned blobs can be read from this branch without separately fetching a historical PR.

| Check | Evidence |
|---|---|
| Python dependencies and synthetic science regressions | Fresh Python 3.12 virtual environment, CPU PyTorch, repository requirements. 66 tests passed in 24.85 seconds. |
| V1 aggregate reproduction | Regenerated V1 tables and training/evaluation reports from the clone. Checked 90 epoch records, 24 caches, exact budgets, flip identities and both paired effects. The generated table source matched the committed file. |
| ShiftLab | Fresh `npm ci`, verified 15 exact blobs, production TypeScript and Vite build passed. 10 TypeScript tests and 8 Python importer tests passed. Browser checks passed at 1440×1000, 820×1050 and 390×960, with accessible controls and no console warnings. A private loopback port was used for this clone. |
| Paper, supplement and presentation | Tectonic rebuilt the 6-page IEEEtran paper, 3-page supplement and 18-slide deck. All three PDFs matched the reviewed hashes byte for byte. The presentation verifier also checked vector content, text bounds, the 720-second rehearsal plan and 52 defense questions. |
| Consistency and privacy | The course verifier checks the six ancestors, reviewed manifest, all 15 files, source identity, 9,900 dashboard rows, six seed effects, logical budget and flip arithmetic, scoped display values, documentation links and aggregate-only distribution. The fuller dashboard audit checked 880 secondary summaries, calibration, oracle and the manuscript/presentation/defense evidence. [Task 19 audit](../../dashboard/INTEGRATION.md) |

## Reproduce from the branch

After the root README setup and ShiftLab build, run from the repository root. Use the pinned reporting environment from the README. Use Tectonic and Poppler to compile the documents. A first Tectonic build may fetch standard TeX resources. Cached verification used source date epoch 1796860800.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
.\.venv\Scripts\python.exe scripts/build_paper_tables.py
.\.venv\Scripts\python.exe scripts/report_training.py --aggregate-dir paper/results/task06 --output run-artifacts/task20-training
.\.venv\Scripts\python.exe scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output run-artifacts/task20-v1
python scripts/verify_course_release.py
```

[Paper and supplement build](../../paper/unified/README.md#reproduce) · [Talk build](../../paper/unified-talk/README.md#build-and-verification) · [Browser checks](../../dashboard/README.md#verification)

These steps use the aggregates and synthetic fixtures. Raw predictions, checkpoints, labels, and the qualified steward environment are required for private target replay. The authorized steward's independent bootstrap check is documented at the accepted release. [Verifier status, steward exception and scorer completion](../v2/TASK15_STEWARD_RECOVERY.md) · [Claim-to-evidence matrix](../../paper/unified/CLAIM_TO_EVIDENCE.md)

## Task 21 editorial regression

| Check | Result |
|---|---|
| Scientific regressions | 66 CPU tests passed across V1 and V2. |
| Dashboard | Production build passed. 10 TypeScript tests and 8 importer tests passed. Production browser checks passed at desktop, tablet and mobile sizes, including filter interactions, accessible control names and console checks. |
| Git and aggregate integrity | The course verifier confirmed six pinned ancestors, all 15 reviewed release blobs, 9,900 scoped rows, six primary seed effects, PDF source values, links and aggregate privacy checks. The accepted aggregate files, figure sources and experiment code have identical Git contents. |
| PDF and presenter checks | The 6-page paper, 3-page supplement and 18-page talk rebuilt. The unchanged supplement and talk match their reviewed hashes. The presentation check verified speaker order, three 240-second slots and the 52-question bank. [PDF evidence](../../paper/unified/BUILD.md) |
| Dependency audit | The existing dashboard development dependency tree reported a low advisory on esbuild and a high advisory on Vite. The production-only npm audit reported zero findings. The reviewed lockfile was retained. |

The editorial scope covers current submission material. Historical snapshots and review records retain their original wording.
