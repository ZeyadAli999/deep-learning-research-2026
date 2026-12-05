# V2 full training and predictor development

The run series follows the [accepted TASK 13 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/13#pullrequestreview-6204484739). The three MobileNetV2-0.5 backbones start independently from scratch. Each uses the locked 45,000-image training and 5,000-image clean-validation split, 30 epochs, batch 128, FP32, SGD with momentum and the registered cosine schedule. Selection takes the earliest epoch with maximum clean validation accuracy. Predictor fitting begins after all six backbones are frozen, including the three selected V1 ResNet-20 checkpoints.

Task 14 uses private, offline Kaggle T4 sessions, with computation on `cuda:0` only. The production source is `676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7`. The launcher verifies the archived source and offline wheel hashes before execution. The worker verifies the training-only manifest, split, seed and recipe, plus the full numerical fingerprint and the exact synthetic Linux replay. Checkpoints and coefficient files stay in private storage. This stage uses training-derived inputs only.

## Verified progress

| Seed | Verified epochs | Selected epoch | Clean validation accuracy | Clean validation cross-entropy | Training wall time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | 30 | 29 | 90.60% | 0.286799 | 1,222.847 s |
| 41 | 30 | 30 | 90.16% | 0.291090 | 1,243.834 s |

Selected epochs are numbered from one. Both runs started from scratch and their retrieved best and last states passed provenance, hash, shape and optimizer checks. Each recorded peak reserved memory of 1,553,989,632 bytes. Seed 17’s first two epoch records matched the independent pilot reference exactly after dropping timing fields. Seed 83 and all predictor fits are pending. [Verified aggregate records](evidence/task14/summary.json)

### Queue recovery

Seed-41 version 2 queued on December 5 at 19:26 Cairo time. After more than five hours, the same version still had no outputs or failure message. Kaggle's **Active Events** identified the queued entry as version 2. Its **Stop Session** action changed that entry to **Cancelled**, and the CLI returned `CANCEL_ACKNOWLEDGED` at 00:33 Cairo time on December 6. The GPU meter stood at 0.45 hours before and after cancellation. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks) · [Kaggle CLI maintainer on session IDs](https://github.com/Kaggle/kaggle-cli/pull/1170)

The single authorized replacement, version 3, entered `RUNNING` after submission at 00:34 and reported `COMPLETE` at 00:56. The retrieved notebook cell and private, offline T4 input allowlist matched version 2. Seed 83 version 2 was submitted at 00:57 after seed 41 passed artifact verification. The account meter was 0.81 hours, up from the 0.10-hour Task 14 baseline. This corresponds to **42.6 of 120 approved GPU minutes**, with 29.19 account GPU-hours available.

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

For authorized private artifacts, use `scripts/stage_v2_full.py` to reproduce the source bundle, hash-pinned records and private notebooks. Each version was first saved with `kaggle kernels push --no-run`. Its pulled metadata was checked for privacy, disabled internet, the approved GPU and the input allowlist before the next version executed. Use the exact version in `kaggle kernels status`, `kaggle kernels logs` and `kaggle kernels output --file-pattern`. The verifier checks the retrieved best and last checkpoints, the complete epoch journal, clean-validation selection, cosine learning-rate history, optimizer recovery state and per-file digests. The Linux pilot separately exercised actual fresh-session recovery. [Pilot recovery evidence](KAGGLE_PILOT.md)

The [two-seed progress figure](evidence/task14/mobilenetv2-training-progress.pdf) uses the verified aggregate epoch records and identifies the clean-validation curves. The [V2 rehearsal notes](PRESENTATION_NOTES.md) use that figure and mark the locked comparison as pending.

```powershell
python scripts/plot_v2_training.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14 --progress
# Once the complete training and fitting evidence has been verified
python scripts/plot_v2_training.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14
python scripts/report_v2_fits.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14/predictor-candidates.csv
```
