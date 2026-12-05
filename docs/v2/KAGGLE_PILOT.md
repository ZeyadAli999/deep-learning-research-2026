# TASK 13 · V2 train-only Kaggle pilot

The [scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/12#pullrequestreview-6204335619) accepted the core design and required bounded launcher corrections before Kaggle execution. The team then authorized the 45-minute cumulative pilot. The training image route and seed-17 ResNet-20 best checkpoint reuse the approved private inputs. V1 artifacts and the locked target protocol remain unchanged.

## Isolation and resource limits

- Source commit `d374f14025012b3d45bda6911d5cbfecbf2f0c5c`. Source ZIP SHA-256 `c51b8d52c42c8faaaa4fa61cebed097197bbaea8ea44739fe01e1f7a7cbe20cb`. Pilot approval digest `68503883c5cec52a9a536dcc55d7b5ce55b0a3abd4348f791e12b88f64cac2b8`.
- The existing private training-only manifest is `36118fb7fc80ae2a2a5ca7477c9bfbe2736d4287ab44214165357bf822cc4c36` and the 45,000/5,000 split digest is `90ef922bbb469c50dcf3d4c1f3abc42673aad53f494630e6fb3d0b12f89ede2d`. The seed-17 ResNet-20 best checkpoint is `b234e67453715627d43a6bb656990c8ec18973890f0945b52fc983433e23feab`, selected at epoch 29 with clean validation accuracy 90.58%. The native loader verified the pinned V1 seed, source, split and approval. [V1 evidence](../bootcamp/FULL_TRAINING.md)
- Each stage saved a setup-only version and read back private/offline T4 metadata before launching with a CLI timeout. Start and independent reference receive only source, training-only data and the frozen ResNet weights. Resume adds only the verified MobileNet `last.ckpt`. The three timeout reservations are 480, 540 and 840 seconds, a total ceiling of 31 minutes for the original submissions. The notebook installs only checked offline wheels in a temporary package directory and verifies all mounted inputs. Target data and labels were outside all mounts.
- The regression command was `python -m pytest -q --tb=short` with `PYTHONPATH=src`, GPU hidden and `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `BLIS_NUM_THREADS` set to one. **57 tests passed in 13.35 seconds** (37 original V1 tests and 20 V2 tests).

## Observed numerical environment

The verified runtime uses one of two visible Tesla T4s with 15,360 MiB, NVIDIA driver 580.178.04, Python 3.13.16, PyTorch 2.11.0+cu130, cuDNN 92700, NumPy 2.1.3, SciPy 1.17.1 and `threadpoolctl` 3.6.0. The runtime verified deterministic PyTorch operations, disabled cuDNN benchmarking and TF32, and used `CUBLAS_WORKSPACE_CONFIG=:4096:8`. OpenBLAS 0.3.27 and 0.3.30 reported SkylakeX with pthreads. Both OpenBLAS libraries and libgomp reported one thread. The numerical fingerprint is `6b025fd7bfa0b7d4f78e2b94e6d4e47eecb5bc597f582fb8ea2e1d4ee88d4faa`. [Source and offline wheel digests](evidence/task13/source-receipt.json)

## Development-only benchmark

Each backbone processed 50,000 timed image-view forwards on the common held-out training split, after 640 separate warm-up forwards. The timed range includes view preprocessing, device transfers, model calls and copying probabilities to the cache. Both fit variants scanned the same approved four-candidate regularization grid and all fits converged.

| Checkpoint | Seconds / measured forwards | Image-view forwards/s | Unique fit support, help / harm / neutral | Full fit / entropy-only fit |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 seed 17, pilot epoch 2 | 7.707 / 50,000 | 6,488 | 242 / 203 / 3,419 | 0.419 s / 0.143 s |
| V1 ResNet-20 seed 17, selected epoch 29 | 6.896 / 50,000 | 7,251 | 188 / 123 / 3,493 | 0.469 s / 0.157 s |

Support counts unique development fitting IDs for each event. A single ID can contribute to multiple event counts through its clean and noisy versions. Event support and convergence must be checked again for every final selected checkpoint. These pilot diagnostics do not estimate target accuracy or ranking benefit. The MobileNet pilot checkpoint and predictor fits are confined to pilot evidence.

The representative 7,200-row condition used generated probabilities. Resume-session write plus seal took 0.240 s and verification plus deterministic replay took 0.232 s. The shard occupied 2,146,237 bytes, including 1,440,000 probability bytes, 172,800 float64 event bytes, 223,200 mask bytes and 223,200 prediction bytes. One resumed `last.ckpt` was 8,807,232 bytes and the measured checkpoint write step took 0.254 s.

## GPU execution and recovery result

| Private Kaggle job | New epochs | Training seconds per new epoch | Validation seconds per new epoch | Application wall seconds |
| --- | ---: | --- | --- | ---: |
| `aie332-t13-v2-start/2` | 1 | 45.123 | 0.788 | 49.031 |
| `aie332-t13-v2-resume/2` | 1 | 44.699 | 0.787 | 67.821 |
| `aie332-t13-v2-reference/2` | 2 | 46.917, 41.476 | 0.788, 0.749 | 93.559 |

All three sequential jobs completed with no retries. Displayed account GPU usage increased from `0.00h` to `0.03h`, `0.06h` and `0.10h`, about **6.0 minutes total**, leaving `29.90h`. Application wall time summed to 210.411 s, excluding notebook startup, offline dependency staging, persistence and queues. Peak CUDA reserved memory was 1,608,515,584 bytes (1,534 MiB, 10.3% of visible VRAM), peak allocated memory was 1,464,766,976 bytes and peak process RSS was 1,757,528 KiB. The smallest end-of-job free writable scratch was 20,928,729,088 bytes. Both epoch snapshots passed the 80% VRAM gate. Pilot clean-validation accuracy was 44.4% at the first epoch and 48.6% at the second, with cross-entropy 1.50176 and 1.41776. Both values are early training diagnostics.

The resume receipt pins the exact start checkpoint `4f103e7ded297a57c0f247724804d0329b77bf9feba5a7797dee8b7f1e550407`. Verified copies of `best.ckpt`, `last.ckpt` and `epochs.jsonl` were retrieved for all three jobs. The separate two-epoch reference started with no recovery input. CPU-normalized comparison passed at `atol=1e-7`, `rtol=1e-6`, with **maximum absolute difference 0.0** in model weights, best weights, optimizer and scheduler, RNG state and all non-timing history. Integer and RNG states matched exactly. The independently persisted best checkpoint matched its corresponding best-model tensor state. Notebook conversion emitted nonblocking Python syntax warnings in bundled `mistune` and `nbconvert`. [Verified aggregate GPU evidence, hashes and projected work](evidence/task13/verified-evidence.json)

All three Kaggle sessions reproduced the same synthetic sealed-array digest, `a6839b537c880034937e8c5625b74d1cd0f8ac025a43287e6e907111854a4823`. A separate Windows CPU fixture with NumPy 2.4.4 and a different BLAS profile also passed its own integrity check and produced a different digest. For target scoring, pin a steward host to the measured Linux numerical profile and require the representative replay to match before sealing official work. The local checkpoint comparison is distinct from exact float64 probability replay. [Windows comparison](evidence/task13/local-replay.json)

## Revised full-study forecast

The training estimate uses the median of the four timed epoch segments (approximately 1,002 training and 6,352 validation images/s). The inference estimate uses the measured per-backbone development forwards/s. Each is a projection from one seed and runtime, and the target pipeline's actual I/O, longer sessions and Kaggle metering can differ.

| Work | Projected minutes |
| --- | ---: |
| Three fresh MobileNetV2 fits, 30 epochs each with clean validation | 68.55 |
| Six development caches | 0.73 |
| 16.2 million target cache forwards | 39.43 |
| Total model work | 108.70 |
| Planning allowance including 25% headroom | **135.88** |

Allow about **87 GPU minutes** for full MobileNet training and development with headroom, with the remainder of the projected **2.27 GPU hours** reserved for the independently approved evaluation stage. Representative condition replay adds about 1.80 minutes of shard writing and 1.74 minutes for a steward verification pass across 450 conditions, plus platform retrieval and scoring. Retain roughly **0.966 GB** of raw sealed condition files in aggregate, including 648 MB probabilities, 77.76 MB events, 100.44 MB masks and 100.44 MB predictions. The label-free target input would use 1.659 GB and development probabilities 12 MB. An example synthetic chunk-count JSONL row projected about 142 MB for all conditions before compression. Prefer private per-seed outputs, preserve at least 3 GB job scratch and 10 GB steward staging, and check actual storage/quotas before either full stage.

## Readiness and reproducibility

**Pilot passed.** The measured train-only workflow supports recommending three independent MobileNetV2 fits from scratch under a separate approval, pinned full-training launcher and explicit budget. The predictor implementation is ready for fitting against the final frozen checkpoints after the new full fits. Require the fit support and convergence gates per checkpoint. Before final target inference, add the registered production shape guards and aggregate-only reporting checks, establish the exact steward replay runtime and retain the independent target lock. No full run, target inference, official label access or V1 retraining occurred.

`scripts/stage_v2_pilot.py` builds each stage's private notebook from a pinned commit, the two hash-checked offline wheels and the previous stage digest where needed. The actual commands used `kaggle kernels push --no-run`, `kaggle kernels pull ... -m`, `kaggle quota`, `kaggle kernels push --accelerator NvidiaTeslaT4 --timeout <480|540|840>`, `kaggle kernels status` and `kaggle kernels output --file-pattern '^pilot/.*'`. For a local integrity and aggregation check after authorized output retrieval, use `PYTHONPATH=src` with:

```text
python scripts/verify_v2_pilot.py --start PRIVATE_START --resume PRIVATE_RESUME --reference PRIVATE_REFERENCE --output VERIFIED_JSON
```

Checkpoints, private approvals, input arrays and raw platform logs remain outside Git.
