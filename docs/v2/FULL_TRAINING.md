# V2 full training and predictor development

The run series follows the [accepted TASK 13 review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/13#pullrequestreview-6204484739). The three MobileNetV2-0.5 backbones start independently from scratch. Each uses the locked 45,000-image training and 5,000-image clean-validation split, 30 epochs, batch 128, FP32, SGD with momentum and the registered cosine schedule. Selection takes the earliest epoch with maximum clean validation accuracy. Predictor fitting begins after all six backbones are frozen, including the three selected V1 ResNet-20 checkpoints.

Task 14 uses private, offline Kaggle T4 sessions, with computation on `cuda:0` only. The production source is `676d2bbe981c13d0fb08aa7c86e0d03f1f9c4df7`. The launcher verifies the archived source and offline wheel hashes before execution. The worker verifies the training-only manifest, split, seed and recipe, plus the full numerical fingerprint and the exact synthetic Linux replay. Checkpoints and coefficient files stay in private storage. This stage uses training-derived inputs only.

## Verified progress

Seed 17 completed all 30 epochs. Epoch 29, counted from one, had the highest clean-validation accuracy at **90.60%**, with cross-entropy **0.286799**. The final epoch reached 90.30% and cross-entropy 0.286717. Training wall time was 1,222.847 s and peak reserved device memory was 1,553,989,632 bytes. The retrieved best and last states passed provenance, hash, shape and optimizer checks. The first two epoch records matched the independent pilot reference exactly after dropping the two timing fields. The full run started from scratch. [Verified aggregate records](evidence/task14/summary.json)

Kaggle's displayed meter increased from 0.10 to 0.45 hours, approximately 21.0 GPU minutes. Seed 41 was submitted after seed 17 passed verification. At 23:06 Cairo time on December 5, the existing seed-41 version 2 remained `QUEUED`, about 3 hours 40 minutes after admission to the queue, with no logs or output files. The account still showed 29.55 GPU-hours available. The status API returned no failure message or queue position. Seed 83 has only a saved `--no-run` version, and all predictor fits remain pending. Kaggle documents queuing for free accelerators during busy periods. [Kaggle notebook documentation](https://www.kaggle.com/docs/notebooks)

The existing seed-41 version is the recovery point. Once that version completes, verify its output before submitting seed 83, then verify all three selected checkpoints before fitting predictors. The first seed used about 21.0 of the approved 120 GPU minutes. A three-seed total near 63 GPU minutes would require similar charging for the other two seeds and excludes the development session.

At 00:12 Cairo time on December 6, the queue had lasted about 4 hours 46 minutes and the meter still showed 29.55 GPU-hours available. The exact submitted version was pulled and compared with the staged code cell. The cell matched byte for byte and its metadata showed a private, offline T4 notebook with the expected three training, source and wheel inputs. Kaggle has not given a cause or an ETA for this run.

The CLI shows terminal status but offers no session cancellation by notebook version. The SDK's cancel request requires a session ID, which the public status response does not expose. The Kaggle notebook editor's **Active Events** is the route to attempt cancellation if needed. Keep the current submission while it is queued and use a single same-pin requeue only after the CLI confirms cancellation or a terminal failure. A missing version or empty output is insufficient evidence of cancellation. [Kaggle CLI maintainer on session IDs](https://github.com/Kaggle/kaggle-cli/pull/1170) · [Kaggle backend workflow](https://github.com/Kaggle/kaggle-cli/blob/main/tests/backend/backend_tests.py)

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

The [seed-17 progress figure](evidence/task14/mobilenetv2-training-progress.pdf) covers one of three seeds and uses the verified aggregate epoch records. Both vector exports reproduced byte for byte with Matplotlib 3.10.9. The [V2 rehearsal notes](PRESENTATION_NOTES.md) use that figure and mark the locked comparison as pending.

```powershell
python scripts/plot_v2_training.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14 --progress
# Once the complete training and fitting evidence has been verified
python scripts/plot_v2_training.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14
python scripts/report_v2_fits.py docs/v2/evidence/task14/summary.json docs/v2/evidence/task14/predictor-candidates.csv
```
