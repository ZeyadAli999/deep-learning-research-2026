# TASK 12 implementation and measured-pilot readiness

The [anchored scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/11#pullrequestreview-6204199142) approved synthetic implementation. The new package lives under `src/aie332/v2`. Its only calls into the original package reuse V1's verified training-input reader, data transforms, file integrity, checkpoint IO and training primitives. It does not modify V1 or consume its test outputs.

## Reproduce the local checks

The isolated V2 requirements are in `requirements-v2.txt`, which adds the pinned SciPy 1.17.1 solver to V1 requirements. The tests used Python 3.12.7, NumPy 2.4.4, SciPy 1.17.1, PyTorch 2.11.0+cu128 with CUDA hidden, and pytest 8.4.2. They require neither Kaggle credentials nor dataset files. From the repository root in PowerShell:

```powershell
$env:PYTHONPATH = 'src'
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -m pytest -q --tb=short
python -m aie332.v2.pilot --help
python -m aie332.v2.development --help
python -m aie332.v2.workflow --help
```

Actual CPU results:

| Check | Outcome |
| --- | --- |
| Original V1 suite before V2 tests were added | 37 passed in 21.71 s |
| First focused V2 run | 17 passed, 1 failed in 11.78 s. The hand-entered MAC expectation was wrong. A read-only memory-map warning also exposed an unnecessary NumPy-to-PyTorch alias. |
| Corrections | Re-derived the per-layer MAC count independently from stage geometry and confirmed agreement with model hooks. Streamed bounded, writable copies of mapped batches through the existing view engine. |
| Final combined suite | **56 passed in 12.82 s** (37 V1 and 19 V2), with no warnings reported. |
| CLI and MAC arithmetic | All three `--help` commands exited successfully. Independent stage arithmetic produced 27,969,024 MACs. |

The CPU recovery check compared model weights, best weights, optimizer state, scheduler state, RNG state and the full non-timing epoch history exactly against an uninterrupted synthetic reference. The condition recovery check recorded 600 fresh image-view forwards for one 120-image condition and zero additional forwards on verified recovery. A modified pass count remained invalid after rehashing, and a missing seal prevented label access.

## Exact numerical choices

MobileNetV2-0.5 uses zero-padded bias-free convolutions, BatchNorm with epsilon `1e-5` and momentum `0.1`, ReLU6 after the stem, expansion, depthwise and 1,280-channel tail, and no activation in bottleneck projections. Residuals apply only at equal width and stride one. Kaiming normal fan-in initializes convolution and linear weights. Biases use zero, and BatchNorm affine weights use one and biases zero. Synthetic hooks confirmed **700,490 trainable parameters** and **27,969,024 convolution/linear MACs** for one 32×32 input. Count one multiply–accumulate as one MAC and omit bias, pooling, BatchNorm, activations and residual adds. The stage widths are 8/16/16/32/48/80/160 and the spatial sides are 32/32/16/8/8/4/4.

Cache probabilities are FP32. V2 converts to FP64 for entropy, the other identity features, and prefix probability sums used for top-class selection. This avoids cumulative FP32 rounding across views and gives one pinned computation shared by all policy and predictor paths. The V1 entropy and prefix path retains its original FP32 arithmetic. Near ties may consequently order differently across releases. V2 ties use ascending official input ID for rank and lowest class index for prediction. Predictions are replayed from the saved FP32 values in the same pinned NumPy/SciPy runtime. The solver uses deterministic analytic L-BFGS-B, weight-only L2, and fit-only standardization. The declared support check counts unique fit IDs even when both clean and noisy copies flip.

## Pilot runbook for the next approval

1. Separately approve the train-only pilot and verify private Kaggle access, accelerator/VRAM, actual remaining quota, notebook timeout and writable scratch. Verify the installed SciPy/NumPy/Torch versions and the runtime profile before training. Use the accepted train-only bundle and a single verified V1 best checkpoint. The V2 pilot parser has no target input. Package a pinned repository checkout as a private offline mount. Record source bundle SHA-256 and provide `AIE332_SOURCE_SHA` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` before launching Python. Reuse existing rights evidence within the same private noncommercial study. Record changed scope only if actual staging changes it.
2. Prepare a separate private approval record with `version`, `scope` (`v2-kaggle-train-only-pilot`), `approval_reference`, `max_epochs`, `source_sha`, `runtime_profile_sha256`, `train_manifest_sha256`, `resnet_checkpoint_sha256` and `resnet_identity`. Validate its hash separately. Launch seed 17 for one epoch, then attach only the independently verified `last.ckpt` to a fresh private session and resume into epoch two under the same approval, runtime and inputs. Record progress and check the reattached digest. Pilot checkpoints carry purpose `pilot` and the development and target runners reject that purpose.

```text
python -m aie332.v2.pilot --approval APPROVAL_JSON --approval-sha SHA256 --bundle TRAIN_ONLY_DIR --resnet-start RESNET_BEST --output PRIVATE_OUTPUT --until 1
```

For recovery use `--until 2 --resume-sha CHECKPOINT_SHA256` with the verified `last.ckpt` in the new output directory. Inspect epoch time, clean-validation time, forward counts and rates for the clean/noisy development views, fit time and event support/convergence, allocated/reserved memory, checkpoint bytes/write times, host memory and disk capacity, retained output and account metering. The launcher records model-side timings, checkpoint hash and bytes, CUDA memory and fit diagnostics. The operator records account quota, host RSS and free storage from the actual active runtime. A same-runtime CPU synthetic continuation is already tested. Independent fresh-session CUDA parity with an uninterrupted reference remains a measured-pilot check.

3. Review the two benchmarks and recovery before any approval for full MobileNet fits. Recompute the provisional envelope in [COMPUTE.md](COMPUTE.md) using actual throughputs and account readings. Require the 80% VRAM ceiling and fit support from review. No changed scientific parameters, test loading or GPU execution are part of TASK 12. The bounded pilot launcher is ready for review. A separate approved full-training launcher or promotion of the shared training loop beyond its current one-/two-epoch pilot gate remains future stage work.

## Development, inference and scoring interfaces

- `python -m aie332.v2.development` requires its own hash-approved `v2-train-only-development` record for a selected checkpoint and approved training split/runtime. It writes both coefficient sets, split identity, fit and validation diagnostics and the exact checkpoint digest. This step is intended for the six frozen full models.
- Run `python -m aie332.v2.workflow --lock LOCK --lock-sha SHA infer --help` for the bounded condition worker options. The evaluation lock specifies all six checkpoint and predictor identities, the 75 label-free `.npy` hashes, ordered ID hash and source/runtime. Restrict an invocation to one seed/architecture and an explicitly enumerated condition segment. The condition shard atomically stores its five-view FP32 cache, predictions, selections and exact pass counts. Retain the segment seal manifest independently. Reattaching a verified condition performs zero backbone forwards. If a job died after committing a shard and before publishing its seal, isolate that orphan and reproduce its whole condition under the same lock before scoring. Use a single writer per segment. No raw outputs belong in Git.
- `steward-score` additionally requires a separate approved digest for the scoring record, independently retained seals for all 450 shards and the labels digest. It verifies every shard and deterministic replay before reading labels. It writes per-chunk sufficient statistics, registered primary inference and descriptive summaries. Incomplete scoring output carries a start marker and needs explicit disposition by the steward. CUDA execution, real-platform I/O and the final steward workflow remain unverified with real data. The official evaluation and label lock are still pending.
