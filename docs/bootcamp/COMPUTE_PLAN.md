# Compute plan and pilot gate

## Verified environment

On 4 December, `nvidia-smi` reported an NVIDIA GeForce RTX 3050 Laptop GPU, 4,096 MiB total and driver 610.91. TASK 00 reported Python 3.12.7 and about 81.4 GiB free on C:. Actual PyTorch/CUDA execution, present free GPU memory, sustained throughput and thermal behavior remain unverified. Scope is one local GPU. December 6 is an unconfirmed planning date.

## Workload and estimate

| Work | Planned workload |
|---|---:|
| Training | 3 × 30 × 45,000 = 4,050,000 image presentations with forward and backward |
| Checkpoint validation | 3 × 30 × 5,000 = 450,000 identity image-forwards |
| Cutoff fitting | 3 × 5,000 = 15,000 source image-forwards. Retain clean identity predictions for each seed's selected checkpoint. If unavailable, allow up to 15,000 extra clean forwards. |
| Final evaluation cache | 3 × 8 × 2,400 × 5 = 288,000 image-forwards |
| Total inference work | 753,000 image-forwards with clean-cache reuse, up to 768,000 without |

Planning sensitivity only: assume 500–1,500 training images/s including transfer and training steps, and 1,000–4,000 inference images/s including transforms, loader and writes. These are hypothetical rates, not measurements or guarantees. They give roughly **48–148 minutes** of training plus cached forwards, or **60–185 minutes** with 25% headroom on those modeled stages. Account separately for pilot, acquisition/extraction, preprocessing, analysis, mechanical recovery, and writing and rehearsal. Replace these ranges with measured projections before any full runs.

The float32 probability cache contains about 11.0 MiB of probabilities before IDs, logs or metadata (288,000 × 10 × 4 bytes). Retain the original archives, selectively extract the four required corruption arrays and labels, and use lazy access or memory mapping for them. Allow **10 GiB free** as a practical workspace reservation for archives, selected extraction, checkpoints, manifests and logs. Actual space use remains unmeasured. Keep checkpoints per completed epoch so interrupted runs can resume from optimizer, scheduler and RNG state. Retain the selected checkpoint independently of the last checkpoint.

## Pilot and approval

Once scientific approval, data-use confirmation and implementation authorization are in place, run a separately approved pilot with a fresh provisional seed 17. Use 45,000 training images for one timed training epoch, run clean validation at 5,000 images, then time five views for two full validation chunks in source-validation conditions. Run again for a second timed pass over the same validation chunks after CUDA warm-up. The pilot only estimates sustained time and verifies mechanics. Run full experiments from fresh seed initialization after the configuration is frozen.

1. Record versions, hardware and CUDA device health, peak allocated and reserved CUDA memory, process or device GPU usage including other processes, elapsed wall times, actual images/s, and free disk. Include data loading, transfers and cache writes in the timers. Synchronize the device at measurement boundaries.
2. Start at physical batch 128 in FP32 if feasible. If memory fails or headroom is insufficient, try 64, 32 and then 16, with accumulated gradients and the same effective batch of 128. Normalize by actual sample count for the last group and step once per effective batch. BatchNorm can differ with physical batch size. Lock one physical size for all seeds and policies. Use automatic mixed precision only if selected during the pilot, outputs and loss are finite, and inference scoring and aggregation remain FP32.
3. Verify train/validation ID disjointness, deterministic source assignments, frozen evaluation BatchNorm, finite scores, cutoff replay, exact pass accounting and reproducible outputs under a documented backend configuration. Require at least 512 MiB of observed device headroom during both training and inference. Use no CIFAR-10-C target data in the pilot.
4. Recompute time as 90 measured training epochs, 90 clean validation passes, source fitting and 288,000 test forwards scaled by conservative measured throughput. Add data staging, cache replay and analysis, plus 25% contingency. **GO** only if checks pass, permissions and access are confirmed, and this projection fits within half of the confirmed remaining schedule. Reserve the final quarter for writing and defense. If it fails, request a pretest scope revision with the three seeds and fair controls retained. Freeze the revised version before any test output. If it still cannot fit, stop the experiment. A negative scientific result is compatible with a technically successful pilot.
