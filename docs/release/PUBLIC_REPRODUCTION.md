# Public reproduction and course artifact verification

## Set up the CPU environment

Use Python 3.12. Run these PowerShell commands from a fresh clone of the public repository.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
& $python -m pip install -r requirements-v2.txt -r requirements-report.txt
& $python -m pip check
$env:CUDA_VISIBLE_DEVICES = '-1'
& $python -m pytest -q
```

## Replay the public aggregate reports

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:MPLBACKEND = 'Agg'
& $python scripts/build_paper_tables.py
& $python scripts/report_training.py --aggregate-dir paper/results/task06 --output run-artifacts/v1-training
& $python scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output run-artifacts/v1-evaluation
```

The V1 table builder checks both paired effects against the frozen scored aggregates. The reports regenerate aggregate tables and figures. The V2 manifest pins 15 reviewed files, including all 9,900 policy-condition rows and six registered seed effects. The V2 intervals are archived results from the independently verified scorer. A fresh V2 bootstrap requires private paired chunks.

To run the integrated release verifier, generate its aggregate JSON input locally and point the verifier at that generated snapshot. This uses the existing Git-blob importer and needs no browser build.

```powershell
& $python dashboard/tools/import_official.py
New-Item -ItemType Directory -Force dashboard/dist | Out-Null
Copy-Item -LiteralPath dashboard/public/research.json -Destination dashboard/dist/research.json
& $python scripts/verify_course_release.py
```

The private LMS notebook runs its default cells on CPU and contains verified source and aggregate inputs. It recomputes the V1 paired bootstrap and checks the archived V2 intervals, rank-band and transfer analyses, and notebook figures.

## Verify the course artifacts

Download the three approved files from the private AIE332 LMS assignments. Use the same private academic channel for the named paper's LaTeX source. Compare each file's full SHA-256 against [LMS_SHA256SUMS](LMS_SHA256SUMS) at the submitted Git tag. The tag binds the selected public source and results to this checksum record. It verifies the link between versions when each private file matches its published checksum.

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath @(
    './AIE332_Project_Paper.pdf',
    './AIE332_Project_Presentation.pdf',
    './AIE332_Project_Notebook.ipynb'
)
```

The course Student Guide lists the named paper and LaTeX source, the repository link with the submitted commit tagged, and confidential peer evaluations as separate hand-in items. The private LMS submission and public code tag follow that division.

## Scientific lineage

| Evidence | Commit |
|---|---|
| Original source and course notebook code | [ee1e4ef](https://github.com/ZeyadAli999/deep-learning-research-2026/commit/ee1e4efa71507506587464df9353c2a44bf0554c) |
| V1 authorized training source | [d6f2bb4](https://github.com/ZeyadAli999/deep-learning-research-2026/commit/d6f2bb4fd8e320f87d859acc5e639bb64cf44be9) |
| V1 locked inference source | [b70fd69](https://github.com/ZeyadAli999/deep-learning-research-2026/commit/b70fd69a04e21dcf14c3a818de691059dbf0aa36) |
| V2 training and prediction source | [676d2bb](https://github.com/ZeyadAli999/deep-learning-research-2026/commit/676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7) |
| Reviewed V2 aggregate manifest | [0ada5c2](https://github.com/ZeyadAli999/deep-learning-research-2026/commit/0ada5c2d14ad0813ea61f92aa0d7788be605ffe0) |
