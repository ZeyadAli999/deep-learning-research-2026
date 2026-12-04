# TASK 06 full-training evidence

The [anchored scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/5#pullrequestreview-6195967863) accepted the pilot. The team authorized three independent, sequential 30-epoch CIFAR ResNet-20 fits, with seeds 17, 41 and 83, FP32, batch 128 and a Tesla T4. Each planned job is capped at 30 minutes within the 120-minute stage budget. The private Kaggle source and training input are the only notebook mounts. Full runs start from initialization. Checkpoints are stored privately.

| Pin | Identity |
|---|---|
| Launcher source | `d6f2bb4fd8e320f87d859acc5e639bb64cf44be9` |
| Source bundle SHA-256 | `0dd051c8dedac807e5b2e8bc39dcc382f1be19c643fa6911ef1e9742e9a8403a` |
| Full-training approval SHA-256 | `dfdb1bc7bf33fbcfa6614675ea28ea7c2c987f53a479ae5ad4b467382d3031b2` |
| Train manifest SHA-256 | `36118fb7fc80ae2a2a5ca7477c9bfbe2736d4287ab44214165357bf822cc4c36` |
| Split SHA-256 | `90ef922bbb469c50dcf3d4c1f3abc42673aad53f494630e6fb3d0b12f89ede2d` |
| T4 pilot runtime profile SHA-256 | `514524e2341a661d35cb9ca299c8bd8049f781dbc9f4a41a124e6c91b4b6337f` |

The runtime check reproduced the pilot digest from the saved evidence. The first Windows CPU test run hit CUDA initialization and serialization memory errors. With CUDA hidden and CPU thread counts set to one, `python -m pytest -q --tb=short` passed 37 tests in 31.67 seconds. The figure generator also passed a synthetic-input smoke test using Matplotlib 3.10.9.

Each private job invokes `python -m aie332.study train` with `--until-epoch 30`, its assigned seed and the verified approval, source and train manifest. The Kaggle CLI submitted each execution with `--accelerator NvidiaTeslaT4 --timeout 1800` after an offline, private `--no-run` version checked the mounts. See the [data-use record](CIFAR_DATA_ROUTE.md#cifar-10-c-deposit-and-evaluation-scope) for the separate CIFAR-10-C deposit review.

## Completed runs

All three exact Kaggle versions finished on December 4 Cairo time. The verifier retrieved and matched the SHA-256 of each run's complete epoch log, last checkpoint, best checkpoint and frozen manifest. It checked all 30 epochs, the learning-rate history, the shared source, split and runtime pins, the checkpoint states, and the earliest epoch attaining maximum validation accuracy. The three fits ran in sequence with no GPU retries. Checkpoints and frozen manifests remain in private Kaggle outputs and the private local verification directory.

| Seed | Private job version | App wall time (s) | Peak VRAM allocated / reserved (MiB) | Validation-selected epoch | Selected accuracy | Selected loss | Epoch-30 accuracy | Epoch-30 loss |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | `aie332-t06-seed17/2` | 871.54 | 345.8 / 472.0 | 29 | 90.58% | 0.28108 | 90.52% | 0.28038 |
| 41 | `aie332-t06-seed41/2` | 903.98 | 345.8 / 472.0 | 30 | 90.52% | 0.29914 | 90.52% | 0.29914 |
| 83 | `aie332-t06-seed83/2` | 839.25 | 345.8 / 472.0 | 30 | 90.76% | 0.28849 | 90.76% | 0.28849 |
| **Mean ± sample SD** | | | | | **90.62% ± 0.12 pp** | **0.28957 ± 0.00908** | **90.60% ± 0.14 pp** | **0.28934 ± 0.00941** |

Epochs in the table start at one. Loss is the cross-entropy at the accuracy-selected checkpoint or at epoch 30 as indicated. The three launcher wall times total **43.58 minutes**. Rounded Kaggle account usage rose from 0.12 to 0.88 GPU hours during TASK 06, a difference of approximately **45.6 GPU minutes**. All three jobs respected the individual 30-minute cap and the 120-minute stage budget.

| Seed | Frozen clean threshold (nats) | Frozen noisy threshold (nats) | Clean trigger | Noisy trigger |
|---:|---:|---:|---:|---:|
| 17 | 0.0152276200 | 0.7478363216 | 50.00% | 50.00% |
| 41 | 0.0217393702 | 0.7386879921 | 50.00% | 50.00% |
| 83 | 0.0144448793 | 0.5851107240 | 50.00% | 50.00% |

Both thresholds were fitted with training-derived held-out images after checkpoint selection. The trigger rates describe their corresponding validation sets. The [epoch table](../../paper/results/task06/epochs.csv) contains all 90 records and phase timings. The [summary](../../paper/results/task06/summary.json) stores full-precision values, checkpoint and freeze-manifest hashes, and runtime metadata. The [vector figure](../../paper/results/task06/training-curves.pdf) marks the accuracy-selected epoch on each validation curve with an open circle. It was rendered and visually checked.

TASK 06 stopped before official test access, CIFAR-10-C acquisition, test inference or scoring. Locked final evaluation requires separate approval and confirmation of the upstream CIFAR-10-C usage scope in the data-use record.
