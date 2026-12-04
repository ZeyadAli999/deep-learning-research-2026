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
