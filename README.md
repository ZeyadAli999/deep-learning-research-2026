# Deep Learning Research Project (AIE332)

**Status:** The synthetic implementation and IEEEtran paper draft are available for review. Final submission is **December 20, 2026**. The internal target is **December 18**. Private Kaggle is required for heavy computation.

This is a NEW research-paper project, **not** a resubmission of our ModernTCN Lab 4 assignment. The objective is a focused, original, reproducible deep-learning research question supported by rigorous experiments and a LaTeX paper.

## Where to start
1. Read [AGENTS.md](AGENTS.md) and [START_HERE.md](START_HERE.md).
2. Read the four **instructor PDF text extracts** in `docs/course/` now, along with the [requirements summary](docs/course/requirements_summary.md). The original PDF binaries are not yet uploaded.
3. Read the [reviewed protocol](docs/bootcamp/FINAL_PROTOCOL.md), [experiment matrix](docs/bootcamp/EXPERIMENT_MATRIX.md), and [TASK 02 plan](docs/bootcamp/TASK_02_IMPLEMENTATION_PLAN.md).
4. See the [IEEEtran manuscript](paper/README.md), [CIFAR data route](docs/bootcamp/CIFAR_DATA_ROUTE.md), [Kaggle preflight](docs/bootcamp/KAGGLE_PREFLIGHT.md), and [pilot readiness notes](docs/bootcamp/PILOT_READINESS.md).

## Important
- **Verified PRIVATE repository.** Four full text extracts of the uploaded instructor PDFs are available under `docs/course/`; original PDF binaries remain to be uploaded for exact layout.
- Use the official IEEEtran conference class. Confirm the submission hour and route and whether an instructor-specific overlay applies.
- The user reports instructor approval for the project, CIFAR-10/CIFAR-10-C and Kaggle training. Corrected synthetic recovery, the documented source/platform data route and explicit measured-pilot approval are still required.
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

## Gated study entry points

Use `python -m aie332.study train --help` for the training arguments, and use `infer --help` or `score --help` for the other stages. After the corresponding approvals, execute the pinned source in a private Kaggle notebook with internet disabled and the verified source tree on `PYTHONPATH`. Set `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launching Python. Every stage uses an independently approved JSON digest and the pinned commit. Each approval includes `scope`, `approval_reference`, `source_sha` and `protocol_sha256`.

- `train` uses a `full-training` approval with `train_manifest_sha256`, `split_sha256`, `runtime_profile_sha256` and a `training_profile` containing pilot-approved `physical_batch` and `amp`. Mount the [train-only input](docs/bootcamp/PILOT_READINESS.md). Run one seed per session under a fresh output directory in `/kaggle/working`. Set `--until-epoch` to the segment's inclusive completed-epoch count. Persist `last.ckpt` and its verified digest for recovery into a fresh output directory. At epoch 30 retain `best.ckpt` and `frozen.json`.
- `infer` uses a `locked-inference` approval with `training_source_sha`, `training_split_sha256`, `training_config_sha256`, `study_approval_sha256`, `runtime_profile_sha256`, `ordered_ids_sha256`, `frozen_sha256` keyed by seed, and `target_sha256` keyed by filename. The steward supplies the digest of the exact duplicate-screened ID order and releases `ids.npy` and eight `<corruption>-<severity>.npy` image arrays. Mount only the image bundle and corresponding frozen artifacts. Run one seed and preserve its predictions and `seal.json` in a private directory named for the seed.
- `score` uses a steward-held `locked-scoring` approval with `eval_lock_sha256`, `seals_sha256` keyed by seed and `labels_sha256`. Pass the inference approval as `--eval-lock`, the parent of the three seed directories as `--seals` and the private `ids` and `labels` NPZ as `--labels`. The scorer checks all 24 seals and their pass counts before opening labels. `results.json` includes per-chunk aggregate counts for reproducing the paired analysis. Keep `private-flip-ids.json` with the steward.

The [TASK 06 training report](docs/bootcamp/FULL_TRAINING.md) records the verified runtime and artifacts. To regenerate the epoch table, validation aggregates and vector figure with Matplotlib 3.10.9, pass the directory of verified `seed-*-verified.json` and `seed-*-epochs.jsonl` files to `python scripts/report_training.py --verified-dir PRIVATE_VERIFIED_DIR --output paper/results/task06`.

The [TASK 07 evaluation report](docs/bootcamp/LOCKED_EVALUATION.md#prespecified-contrasts) records the frozen evaluation and paired analysis. To regenerate its tables and vector figures from the published aggregates, run `python scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output PATH` with Matplotlib 3.10.9.
