# Deep Learning Research Project (AIE332)

**Status:** Synthetic-only core implementation is available for review. Real data acquisition, Kaggle execution, timed pilot, full training and final scoring require separate approval.

This is a NEW research-paper project, **not** a resubmission of our ModernTCN Lab 4 assignment. The objective is a focused, original, reproducible deep-learning research question supported by rigorous experiments and a LaTeX paper.

## Where to start
1. Read [AGENTS.md](AGENTS.md) and [START_HERE.md](START_HERE.md).
2. Read the four **instructor PDF text extracts** in `docs/course/` now, along with the [requirements summary](docs/course/requirements_summary.md). The original PDF binaries are not yet uploaded.
3. Read the [reviewed protocol](docs/bootcamp/FINAL_PROTOCOL.md), [experiment matrix](docs/bootcamp/EXPERIMENT_MATRIX.md), and [TASK 02 plan](docs/bootcamp/TASK_02_IMPLEMENTATION_PLAN.md).
4. Use the [Kaggle plan](docs/bootcamp/COMPUTE_PLAN.md), [CLI handoff](docs/bootcamp/KAGGLE_CLI_SETUP.md), and [pilot readiness notes](docs/bootcamp/PILOT_READINESS.md) for future approved cloud work.

## Important
- **Verified PRIVATE repository.** Four full text extracts of the uploaded instructor PDFs are available under `docs/course/`; original PDF binaries remain to be uploaded for exact layout.
- The actual editable `report_template.zip` (LaTeX source) is still needed from the course page.
- Official calendar submission dates remain unconfirmed due to conflicts between course handouts.
- Every student should contribute independently and understand the code, results and publication claims.

## Run the CPU synthetic checks

The verified research environment uses Python 3.12.7, NumPy 2.4.4, PyTorch 2.11.0+cu128 in CPU mode, and pytest 8.4.2. The research requirements are in [requirements.txt](requirements.txt). If a compatible environment is missing, ask for approval before creating an isolated research environment or installing its packages. The Kaggle CLI environment is separate.

```powershell
python -m pytest -q
$env:PYTHONPATH = 'src'
$source = git rev-parse HEAD
$run = 'run-artifacts/synthetic-demo'
python -m aie332 --directory $run --source-sha $source synthetic-train --until-epoch 1
python -m aie332 --directory $run --source-sha $source synthetic-train --resume
$digest = python -m aie332 --directory $run --source-sha $source synthetic-infer
python -m aie332 --directory $run --source-sha $source synthetic-score --predictions-sha $digest
```

Choose a fresh run directory for a new smoke test. The CLI generates its own fixtures and accepts no external dataset path. The tiny fit verifies continuation, and the label-free inference stage seals predictions before the steward-style score step joins separately generated labels. `synthetic-metrics.json` is a software check and is excluded from research reporting. See the [validation record](docs/bootcamp/SYNTHETIC_VALIDATION.md).
