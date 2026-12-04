# Train/validation pilot readiness

The [pilot launcher](../../src/aie332/pilot.py) is ready for code review. Running it on actual CIFAR-10 requires a separate approval and a cleared data route. The Kaggle preflight uses generated fixtures and cannot verify the original CIFAR archive format or real-data throughput.

## Steward inputs for a later approved pilot

Prepare a private input containing exactly `train-images.npy`, `train-labels.npy`, and `pilot-input.json`. The image array is uint8 NHWC (50,000 × 32 × 32 × 3) in the original order of the five official training batches. The label vector must contain 5,000 examples of each of the ten classes. Keep the official test batch, corruption arrays and test labels with the steward. Do not attach an original archive containing a test batch to the pilot. If a source archive contains other known files, inventory them separately with byte bounds, then extract only the selected training files. Pin the archive and reviewed file digests before authorizing any parsing. The original Python pickle compatibility remains unverified.

The JSON manifest requires `scope` set to `official-cifar10-training-partition-only`, a documented `approval_reference`, a `sha256` mapping for the two arrays, and `split_sha256` computed by the full-size training manifest function. Pass the independently approved digest of this manifest to the launcher. The launcher rejects extra members, symlinks, bad hashes, a different split, invalid label counts, and attempts to write outside Kaggle's working directory.

Use the commit-pinned bundle for the approved pilot version. Review the observed Kaggle Python, NumPy, PyTorch and CUDA build as a separate runtime profile. The Windows development requirements are a record for local checks. Do not install them over the Kaggle runtime. Configure the deterministic cuBLAS workspace before Python starts. After approval, the command shape is:

```text
python -m aie332.pilot --train-bundle PRIVATE_TRAIN_INPUT --approved-manifest-sha256 APPROVED_DIGEST --source-sha REVIEWED_COMMIT --output /kaggle/working/pilot --physical-batch 128
```

It times a single epoch of the approved 30-epoch schedule, clean validation, and two five-view passes over the same training-derived source-validation chunks. It saves a pilot checkpoint, raw epoch log and timing evidence. Training accuracy is computed on the augmented mini-batches during optimization. Validation loss and accuracy use the original held-out training images. These metrics reuse existing logits. FP32 is the default. Review memory headroom and numeric behavior before enabling AMP or freezing a physical batch size.

The preflight result cannot replace a real train/validation pilot. Verify source archive provenance and loader compatibility once separately authorized, then verify recoverability of the real pilot generation and replace workload estimates with measured timings. Keep the pilot artifacts separate from the three final study seeds. The official course deadline, editable template, data-use terms and team ownership remain open. Confirm the active course schedule with the instructor because the Student Guide gives Day 26 for the final submission and the Guidelines give Week 12. [Student Guide](../course/Deep_Learning_Project_Student_Guide_extracted.md) · [Guidelines](../course/project_guidelines_extracted.md)
