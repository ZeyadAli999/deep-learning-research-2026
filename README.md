# Budget Transfer and Matched-Cost Allocation in Selective Test-Time Augmentation

AIE332 course research project. The three training runs and locked CIFAR-10-C evaluation are complete and scientifically accepted. The named IEEEtran release candidate is ready for course review. The final course deadline is **December 20, 2026**, with a **December 18** internal target.

## Start here

- [Named course PDF](paper/final-manuscript.pdf), [LaTeX source](paper/main.tex), and [course compliance and release checklist](paper/COURSE_COMPLIANCE.md)
- [Release candidate manifest and tag plan](paper/RELEASE.md) and [paper rebuild guide](paper/README.md)
- [Frozen protocol](docs/bootcamp/FINAL_PROTOCOL.md), [training evidence](docs/bootcamp/FULL_TRAINING.md), and [locked evaluation evidence](docs/bootcamp/LOCKED_EVALUATION.md)
- [Course requirements](docs/course/requirements_summary.md), [mock-review response and presentation plan](paper/REVIEW_AND_PRESENTATION.md), and [publication bonus options](paper/PUBLICATION_OPTIONS.md)

## Reproduce the tables and figures

From the repository root, an isolated reporting environment on Windows PowerShell needs Python 3.12 and uses the following commands. The last command generates both evaluation figures and their companion tables. The training command draws the checked-in epoch records. The manuscript table command also cross-checks the paired effects and writes `paper/results-tables.tex`.

```powershell
python -m venv .venv-report
.\.venv-report\Scripts\python.exe -m pip install -r requirements-report.txt
.\.venv-report\Scripts\python.exe scripts/build_paper_tables.py
.\.venv-report\Scripts\python.exe scripts/report_training.py --aggregate-dir paper/results/task06 --output run-artifacts/release-reproduction
.\.venv-report\Scripts\python.exe scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output run-artifacts/release-reproduction
```

This entry point regenerates manuscript output from committed aggregate evidence. Recreating the underlying runs requires the controlled data and checkpoints, frozen runtime and provenance manifests, and corresponding authorization. The repository remains private. The [study protocol](docs/bootcamp/FINAL_PROTOCOL.md) and run evidence document those boundaries.

## Optional software checks

Use the existing research environment specified in [requirements.txt](requirements.txt) and run `python -m pytest -q` for synthetic CPU checks. These tests use generated fixtures. See the [synthetic validation record](docs/bootcamp/SYNTHETIC_VALIDATION.md) and [compute plan](docs/bootcamp/COMPUTE_PLAN.md) for the historical test and Kaggle setup.
