# TASK 02 validation record

The CPU checks used installed Python 3.12.7, PyTorch 2.11.0+cu128, NumPy 2.4.4 and pytest 8.4.2. No research dependencies were installed. The research code and setup notebook have no dataset downloader or real-data command-line entry point. Checkpoints and generated files remained in local ignored or temporary directories.

| Command | Observed result |
|---|---|
| `python -m pytest -q tests/test_data.py` | 11 passed. This checked deterministic disjoint splits, train-only statistics, source noise, duplicate metadata, severity row indexing, label alignment, archive rejection and the pinned reader with generated fixtures. |
| `python -m pytest -q tests/test_training.py` | 5 passed. This checked ResNet-20 shape, **269,722 trainable parameters**, parameter-free option-A transitions, finite gradients, partial accumulation, frozen evaluation BatchNorm, earliest checkpoint selection, exact CPU continuation and corrupted or mismatched checkpoints. |
| `python -m pytest -q tests/test_inference.py` | 4 passed. This checked fixed view order, strict cutoff ties, label-free artifacts, actual versus logical forwards, flip identities, complement expectation and paired bootstrap arithmetic. |
| `python -m pytest -q` | **20 passed in 9.74 s** on implementation commit `4b1200d311a24107d3314eb27b05a6f03d61632d`. No research-test failures were observed. |
| CPU staged CLI smoke | Both short synthetic epochs completed across separate invocations. The recovered epoch log had two rows. Inference performed 600 image-forwards for 120 inputs and replayed the ranked policy at exactly 3 passes per image. Scoring succeeded with the expected sealed digest. |
| `python scripts/prepare_kaggle.py --commit $source --output $stage --kernel synthetic-owner/private-notebook --source-dataset synthetic-owner/private-source` | Passed twice with fresh local staging folders and matching archive hashes. The metadata was private with GPU and internet disabled. This only verifies local preparation. |

The staged CLI smoke used the following commands with `$run` set to a fresh local temporary directory:

```powershell
$env:PYTHONPATH = 'src'
$source = git rev-parse HEAD
python -m aie332 --directory $run --source-sha $source synthetic-train --until-epoch 1
python -m aie332 --directory $run --source-sha $source synthetic-train --resume
$digest = python -m aie332 --directory $run --source-sha $source synthetic-infer
python -m aie332 --directory $run --source-sha $source synthetic-score --predictions-sha $digest
```

The initial Kaggle CLI launch failed because the installed release could not import `six`. Installing the missing compatibility dependency in the authorized CLI-only environment fixed startup. Browser OAuth and the subsequent read-only account calls passed. See the [Kaggle CLI handoff](KAGGLE_CLI_SETUP.md) for verified commands, quota and limits.

Synthetic CPU recovery does not establish CUDA determinism, Kaggle output persistence, real archive compatibility, dataset usage rights, official test accuracy or wall-clock performance. Final code review precedes an authorized synthetic Kaggle preflight. Real data access and a measured pilot need additional approval and a cleared data route.
