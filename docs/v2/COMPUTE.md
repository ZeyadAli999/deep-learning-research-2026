# Kaggle compute and storage estimate

The following figures are the pre-pilot assumptions. Use the [measured TASK 13 forecast](KAGGLE_PILOT.md#revised-full-study-forecast) for full-stage planning.

All backbone training, timed GPU pilots, and target cache generation run sequentially in private Kaggle sessions. Reuse authorized inputs and the measured V1 workflow for checkpoints and retrieval. Local CPU is for synthetic fixtures, protocol verification and scoring of approved sealed outputs. No runtime, quota, accelerator, or session entitlement is asserted for V2 until checked in the actual account.

## Workload and app-wall planning

| Work unit | Exact workload | Planning assumption and estimate |
| --- | --- | --- |
| V1 ResNet-20 backbones | Three verified best checkpoints | Reuse. No new ResNet training. |
| CIFAR MobileNetV2-0.5 | 3 × 30 × 45,000 training inputs and 3 × 30 × 5,000 single-view validation inputs. There are 352 updates per epoch at batch 128, 31,680 total. | Assume 400–1,200 training images/s including forward, backward and update, and 700–2,500 validation images/s. Roughly 20–60 min per seed for image work, 59–180 min total, before overhead. |
| Predictor development | 150,000 image-view forwards per architecture. 48 small CPU candidate fits on at most 7,000 rows each. | Roughly 1.4–4.4 min of forward work under the rates below. Solver and CPU replay times are pilot outputs. |
| ResNet target inference | 8.1 million image-view forwards across three models | Assume 3,000–6,000 effective forwards/s including cache append. About 23–45 min total, or 7.5–15 min per seed. |
| MobileNet target inference | 8.1 million image-view forwards across three models | Assume 700–2,500 effective forwards/s including cache append. About 54–193 min total, or 18–64 min per seed. |

Rounded total is **about 137–422 app-wall GPU minutes** for scheduled model work, with approximately **3–9 GPU hours** as an account-planning envelope after 25% headroom for saving, transfers, restarts and notebook overhead. GPU-host CPU work can also consume session time while the GPU is idle. Queue time, account metering and actual overhead must be measured separately. No V2 spend limit is authorized by this estimate. The ResNet rate bracket uses V1's 288,000 / 50.338 s ≈ 5,721 realized image-view forwards/s only as an anchor. V1's ~45.6 GPU minutes for three ResNet training jobs and ~2.4 GPU minutes for short evaluation sessions are real account readings for those jobs. They cannot predict MobileNet speed or V2 quota. [V1 training evidence](../bootcamp/FULL_TRAINING.md#completed-runs) · [V1 inference evidence](../bootcamp/LOCKED_EVALUATION.md#execution-and-verification)

## Byte estimates and memory

Figures are raw decimal sizes for planning. Validate real sizes and quotas during the proper preflight.

| Artifact | Formula or envelope | Storage strategy |
| --- | --- | --- |
| Label-free V2 images | 75 × 7,200 × 32 × 32 × 3 uint8 = **1.659 GB** | Single steward-approved private input, addressable by condition and chunk. Reuse an authorized original archive if available. Validate known auxiliary members and skip their extraction. Original archive is about 2.9 GB in V1 documentation. |
| Target probabilities | 450 × 7,200 × 5 × 10 float32 = **648 MB**. Per condition/checkpoint 1.44 MB and per checkpoint 108 MB. | Immutable ordered, chunk-addressable shards, hashed separately. Use memory maps or stream shards, and preserve FP32 probability data used to derive rankings. No FP16 quantization. |
| Development probabilities | 6 × 10,000 × 5 × 10 float32 = **12 MB** | Private with fit provenance and labels restricted to development. |
| Sealed outputs and scoring | Reserve up to 250 MB for compact uint8 predictions, masks and hashes. Twenty 32-bit counts across 594,000 chunk-policy rows would occupy 47.5 MB as a sizing example. | Preserve seals and aggregates. Prefer derived compact policy arrays or deterministic replay references over copying full views per arm. Test volume before committing to notebook output layouts. |
| Backbone state | Reserve **1 GB** for private checkpoint states and resumable generations. Exact parameter count, optimizer size and persistence overhead are pilot outputs. | Per training seed retain best, last and a verified previous generation as needed. Mount one checkpoint for each GPU inference job. |

Reserve at least **10 GB free for steward staging** (original archive, temporary member, selected slice, hashing and copies) and **3 GB writable scratch per single-seed GPU job**, apart from read-only inputs and runtime requirements. Prefer scanning and releasing one canonical image bundle, with no persisted augmented-pixel copies. Batch 128 of 32×32 RGB FP32 contributes only 1.5 MiB for the input tensor itself. Live activations, backward workspaces, pinned host memory and loader copies dominate unknown peak usage. Measure allocated and reserved CUDA memory, device capacity and RSS. Proposed pass gate is peak reserved CUDA memory ≤80% of the available device and sufficient system/storage headroom, verified in the actual Kaggle runtime. Tesla T4 was verified in V1 only. If physical batch 128 FP32 is infeasible, review any change because a smaller physical batch can change training BatchNorm even with gradient accumulation.

## Efficient offline execution and recovery

1. During separately approved **training-only pilots**, use one short MobileNet seed-17 run and dev-only forward benches on both architectures. Measure warmed-up train/validation rates, peak input/host/device memory, shard write/read and digest timings, projected worst-case seed duration, private output size, and checkpoint recovery. Record actual accelerator, visible VRAM, platform-enforced quota and session timeout, package/driver versions, access and runtime details. Pilot runs supply sizing, not scientific performance claims. Later full MobileNet fits start from scratch. Training remains paused if capacity, permissions or reliable recovery are unverified.
2. At final inference, read each 120-ID chunk in locked order, in physical batches whose boundaries never change the quota. Evaluate each of the five views once per image and checkpoint, with `eval`/frozen BatchNorm, FP32 softmax and pinned deterministic operation. Stream probabilities and hashes, deriving prefix classes and identity features once, then replay all policies with no additional backbone passes. Supply the allocator only the identity estimate before deciding masks. Persist valid shards atomically per condition. Seal constituent chunk arrays, masks, budgets and the source identity, and verify after retrieval. Keep label inputs solely with the steward.
3. Run bounded private jobs, one checkpoint at a time. If measured session or output caps are too small, split only at prespecified condition boundaries and bind every segment to the same source/checkpoint/runtime and lock. Resume missing conditions from previously verified shards. Meter only actual re-executed forward calls as retries and preserve the intended 16.2-million-forward plan separately. Score only a complete verified matrix. Keep aggregates outside the GPU work when possible. Any per-policy deployment measurement needs its own authorized measurement protocol.
