# V2 full training and predictor development

The run series follows the [accepted TASK 13 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/13#pullrequestreview-6204484739). The three MobileNetV2-0.5 backbones start independently from scratch. Each uses the locked 45,000-image training and 5,000-image clean-validation split, 30 epochs, batch 128, FP32, SGD with momentum and the registered cosine schedule. Selection takes the earliest epoch with maximum clean validation accuracy. Predictor fitting begins after all six backbones are frozen, including the three selected V1 ResNet-20 checkpoints.

Task 14 uses private, offline Kaggle T4 sessions, with computation on `cuda:0` only. The production source is `676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7`. The launcher verifies the archived source and offline wheel hashes before execution. The worker verifies the training-only manifest, split, seed and recipe, plus the full numerical fingerprint and the exact synthetic Linux replay. Checkpoints and coefficient files stay in private storage. This stage uses training-derived inputs only.

## Verified training

| Seed | Selected epoch | Selected accuracy | Selected loss | Final accuracy | Final loss | Training wall time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 29 | 90.60% | 0.286799 | 90.30% | 0.286717 | 1,222.847 s |
| 41 | 30 | 90.16% | 0.291090 | 90.16% | 0.291090 | 1,243.834 s |
| 83 | 29 | 90.60% | 0.287034 | 90.52% | 0.287571 | 1,253.550 s |
| Mean ± sample SD | | **90.45% ± 0.25 pp** | **0.288308 ± 0.002412** | **90.33% ± 0.18 pp** | **0.288459 ± 0.002318** | |

All accuracies and cross-entropy values in the table come from single-view clean validation. Selected epochs are numbered from one. All three runs started from scratch, and the 90 epoch records and six best and last checkpoints passed provenance, hash, shape and optimizer checks. Seed 17’s first two epoch records matched the independent pilot reference exactly after dropping timing fields. [Verified aggregate records](evidence/task14/summary.json)

The [training and clean-validation curves](evidence/task14/mobilenetv2-learning-curves.pdf) mark the registered checkpoint selection for each seed. The [interim TASK 14 scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/14#pullrequestreview-6207205993) accepted all three training runs.

## Predictor input verification

An independent CPU audit rebuilt the held-out set by ranking the approved training labels within class with the registered SHA-256 keys. It recovered the locked 45,000/5,000 backbone split and the development split of 350 fit and 150 validation IDs per class. The 3,500 fit and 1,500 validation IDs cover the 5,000 held-out IDs with zero overlap. The audit hashed each of the six frozen checkpoint files and compared its identity, hash, and approval hash with its exact command in the submitted private offline T4 notebook. Its seven mounts contain the training bundle, source, offline wheels and frozen checkpoints. [Aggregate input audit](evidence/task14/development-input-audit.json)

Development version 2 remained queued for two hours with no output or measured GPU charge. At 03:22 Cairo time on December 6, Kaggle’s Active Events showed version 2 as **Cancelled** and the CLI confirmed `CANCEL_ACKNOWLEDGED`. One replacement, version 3, was submitted after that confirmation with an eight-minute cap. Pulling version 3 confirmed the identical code cell, seven input mounts and private offline T4 settings. Kaggle stamped the seven outputs at approximately 05:34 Cairo time on December 6. The CLI confirmed `COMPLETE` and the artifacts were retrieved and verified on December 7.

## Verified predictor development

All six private output files passed SHA-256 and provenance checks. Each supplies a full and entropy-only predictor and reports the pinned numerical fingerprint and the exact Linux replay digest. Verification recomputed all 12 individual predictor hashes, all six paired predictor hashes and each selected penalty from the full four-value validation NLL grid. All 48 candidate solver statuses were zero. Iteration counts ranged from 12 to 120 and the largest reported gradient infinity norm was `5.915e-7`. The solver allows convergence by its registered relative objective tolerance as well as its gradient tolerance. The independent audit checked the recorded diagnostics and penalty selection. The production run persists coefficients for the 12 selected fits and aggregate diagnostics for all 48 candidates.

| Frozen checkpoint | Help fit IDs | Harm fit IDs | Neutral fit IDs | Full λ / validation NLL | Entropy-only λ / validation NLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| MobileNetV2 seed 17 | 135 | 82 | 3,499 | 0.0001 / 0.109166 | 0.0001 / 0.144076 |
| MobileNetV2 seed 41 | 188 | 91 | 3,493 | 0.0001 / 0.109853 | 0.001 / 0.137694 |
| MobileNetV2 seed 83 | 146 | 81 | 3,496 | 0.001 / 0.111366 | 0.0001 / 0.135754 |
| ResNet-20 seed 17 | 188 | 123 | 3,493 | 0.0001 / 0.142889 | 0.0001 / 0.184010 |
| ResNet-20 seed 41 | 151 | 125 | 3,496 | 0.0001 / 0.131872 | 0.001 / 0.159272 |
| ResNet-20 seed 83 | 179 | 103 | 3,496 | 0.0001 / 0.156865 | 0.001 / 0.190125 |

Support counts unique fitting IDs for each event across the clean and noisy views. One ID can contribute to more than one event count. The full and entropy-only fits agree on support and validation event totals for each checkpoint. The smallest help and harm counts were 135 and 81, both above the registered threshold of 20. Validation NLL and Brier scores describe the training-derived validation partition. The JSON records per-bin reliability diagnostics and the CSV records each candidate’s selection and convergence evidence. [Verified summary](evidence/task14/summary.json) · [48-candidate CSV](evidence/task14/predictor-candidates.csv)

### Queue recovery

Seed-41 version 2 queued on December 5 at 19:26 Cairo time. After more than five hours, the same version still had no outputs or failure message. Kaggle's **Active Events** identified the queued entry as version 2. Its **Stop Session** action changed that entry to **Cancelled**, and the CLI returned `CANCEL_ACKNOWLEDGED` at 00:33 Cairo time on December 6. The GPU meter stood at 0.45 hours before and after cancellation. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) · [Kaggle CLI maintainer on session IDs](https://github.com/Kaggle/kaggle-cli/pull/1170)

The single authorized replacement, version 3, entered `RUNNING` after submission at 00:34 and reported `COMPLETE` at 00:56. The retrieved notebook cell and private, offline T4 input allowlist matched version 2. Seed 83 version 2 was submitted at 00:57 after seed 41 passed artifact verification, and it reported `COMPLETE` at 01:19. After training, the account meter was 1.18 hours against the 0.10-hour Task 14 baseline, or 64.8 GPU minutes charged.

## Compute and storage

The three training processes took 62.00 minutes in total. The timed epoch segments processed 4,050,000 training images at an aggregate rate of 1,116 images/s and 450,000 clean-validation images at 6,746 images/s. Peak reserved VRAM was 1,553,989,632 bytes per seed, or 9.94% of the reported device capacity. The six MobileNet checkpoints total 35,351,260 bytes, and the smallest free scratch measurement was 20,928,720,896 bytes. The task used the pinned numerical profile for Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.1.3, SciPy 1.17.1 and one-thread BLAS. [Pinned runtime and replay evidence](KAGGLE_PILOT.md)

Development measured 300,000 image-view forwards in 42.80 seconds, in addition to 3,840 warm-up forwards. The full notebook took 143.24 seconds, including runtime qualification, loading, inference, and fitting. Peak reserved device memory was 327,155,712 bytes. The six private predictor files total 19,211 bytes. The account meter increased from 1.18 to 1.22 hours for development, about **2.4 GPU minutes**. The Task 14 total was **67.2 of 120 minutes**, leaving 52.8 minutes.

Measured development rates were 7,701 image-view forwards/s for ResNet-20 and 6,433 for MobileNetV2. If those rates transfer to the 16.2-million-forward target matrix, the forward workload projects to about 38.5 minutes before target I/O, seal verification, and platform overhead. This is a projection for the separate locked stage. [Locked evaluation readiness](LOCKED_EVALUATION_READINESS.md)

## Verification

The synthetic regression suite passed **66 tests** on CPU, comprising 37 V1 regression tests and 29 V2 tests. New checks exercise the registered 450-combination matrix using generated counts, compare its paired intervals against an independent integer-count calculation, and prove that a corrupted final shard prevents the first label-file access. A separate synthetic artifact round trip checked the 30-record acceptance gate and the best and last checkpoint formats, including optimizer momentum buffers. The reporting tests reject incomplete candidate grids and prevent a partial training figure from being presented as the full study.

```powershell
$env:PYTHONPATH = 'src'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:BLIS_NUM_THREADS = '1'
python -m pytest -q --tb=short
```

For authorized private artifacts, use `scripts/stage_v2_full.py` to reproduce the source bundle, hash-pinned records and private notebooks. Each notebook was initially staged with `kaggle kernels push --no-run`. Its pulled metadata was checked for privacy, disabled internet, the approved GPU and the input allowlist before execution. Use the exact version in `kaggle kernels status`, `kaggle kernels logs` and `kaggle kernels output --file-pattern`. The verifier checks checkpoint provenance, epoch history, clean-validation selection, the recovery state, the two predictor variants per checkpoint and the fit diagnostics. The Linux pilot separately exercised fresh-session recovery. [Pilot recovery evidence](KAGGLE_PILOT.md)

The [V2 rehearsal notes](PRESENTATION_NOTES.md) use the three-seed curves and mark the locked comparison as pending.

```powershell
$work = Join-Path $env:LOCALAPPDATA 'AIE332\task14-v2-training'
python scripts/verify_v2_full.py --work $work --commit 676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7 --output (Join-Path $work 'task14-recheck.json')
python scripts/plot_v2_training.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14
python scripts/report_v2_fits.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14/predictor-candidates.csv
```
