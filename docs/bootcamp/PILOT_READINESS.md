# Train/validation pilot readiness

The [pilot launcher](../../src/aie332/pilot.py) has a bounded start stage and a separate fresh-session continuation check. The user reports instructor approval for this academic project, CIFAR-10 and CIFAR-10-C, and Kaggle cloud training. The pilot stays gated on corrected synthetic recovery, documented source and platform clearance for the data route, and explicit execution approval. [Synthetic preflight](KAGGLE_PREFLIGHT.md) · [Data route](CIFAR_DATA_ROUTE.md)

TASK 05 supplies conditional authorization for acquisition, private staging and the measured pilot. This authorization takes effect when the synthetic recovery passes and the team confirms the basis for the necessary private Kaggle copies. Full training remains a separate approval.

The original correspondence verifying the scoped CIFAR-10 permission was checked on December 4. The corrected fresh-session synthetic recovery passed the same day. Both pre-acquisition gates for the train-only pilot are cleared. [Verified permission scope](CIFAR_DATA_ROUTE.md#scoped-cifar-10-permission-received) · [Recovery evidence](KAGGLE_PREFLIGHT.md#corrected-start-and-recovery)

## CIFAR-10 terms and conditional private route

- **Original release.** The University of Toronto page identifies the authors, describes the official splits, gives downloadable archives and checksums, and requests citation of Alex Krizhevsky's 2009 technical report. It does not state a comprehensive image license or an express grant for uploading the pixels to a third-party cloud. Record the terms as **unspecified at the original source**. [Toronto release](https://www.cs.toronto.edu/~kriz/cifar.html)
- **Provenance and usage basis.** The CIFAR-10 Zenodo mirror declares CC BY 4.0 and matches Toronto's published archive MD5. The mirror supports archive provenance. The depositor's authority over the underlying images remains unverified. Use Toronto's Python release after the basis for restricted cloud processing is documented and acquisition is approved. [Data-route evidence](CIFAR_DATA_ROUTE.md)
- **Kaggle.** Private inputs can restrict access to specified accounts. Kaggle's service terms still apply. The reported instructor approval covers the course decision. The steward should document the applicable basis for cloud processing, necessary service copies, access and retention, and seek rights-holder clarification if needed. See the [route comparison](CIFAR_DATA_ROUTE.md) for the direct official route and screened Kaggle inputs. [Kaggle Terms, section 9](https://www.kaggle.com/terms) · [Kaggle Acceptable Use Policy](https://www.kaggle.com/aup)

Once cleared and separately authorized, the steward acquires the official archive in an approved staging environment, checks the published archive checksum, records a SHA-256 and the archive inventory, and safely extracts only the five training batches. The steward creates a private versioned, owner-only or explicitly restricted Kaggle input containing just the two training-derived arrays and manifest below. Verify visibility and access after upload and prove that the training notebook has only the approved source and training input mounted, with internet disabled. Keep the original archive and test files out of the notebook. Keep raw images, rendered image examples and data assets out of Git and published materials. Record the approval and cite the authors. If clearance covers course use but excludes third-party processing or uploads, pause for an approved alternative. No approval was requested externally and no CIFAR files were acquired in TASK 03R.

## Steward inputs for a later approved pilot

Prepare a private input containing exactly `train-images.npy`, `train-labels.npy`, and `pilot-input.json`. The image array is uint8 NHWC (50,000 × 32 × 32 × 3) in the original order of the five official training batches. The label vector must contain 5,000 examples of each of the ten classes. Keep the official test batch, corruption arrays and test labels with the steward. Do not attach an original archive containing a test batch to the pilot. If a source archive contains other known files, inventory them separately with byte bounds, then extract only the selected training files. Pin the archive and reviewed file digests before authorizing any parsing. The original Python pickle compatibility remains unverified.

The JSON manifest requires `scope` set to `official-cifar10-training-partition-only`, a documented `approval_reference`, a `sha256` mapping for the two arrays, and `split_sha256` computed by the full-size training manifest function. Pass the independently approved digest of this manifest to the launcher. The launcher rejects extra members, symlinks, bad hashes, a different split, invalid label counts, and attempts to write outside Kaggle's working directory.

Use the commit-pinned bundle for the approved pilot version. Review the observed Kaggle Python, NumPy, PyTorch and CUDA build as a separate runtime profile. The Windows development requirements are a record for local checks. Do not install them over the Kaggle runtime. Configure the deterministic cuBLAS workspace before Python starts. After approval, the command shape is:

```text
python -m aie332.pilot --train-bundle PRIVATE_TRAIN_INPUT --approved-manifest-sha256 APPROVED_DIGEST --source-sha REVIEWED_COMMIT --output /kaggle/working/pilot --physical-batch 128
```

The start command times one epoch of the approved 30-epoch schedule and clean validation separately, then measures source-view preparation and two five-view passes over the same training-derived chunks. It records checkpoint-write and hashing times, free memory snapshots, peak allocated and reserved VRAM, and available working disk. Training accuracy is computed on augmented mini-batches during optimization. Validation uses the original held-out training images. Both metrics reuse existing logits. FP32 is the default. Check memory headroom and numeric behavior before enabling AMP or changing the physical batch size. Notebook output publication and authenticated retrieval happen outside the launcher. Measure them separately.

For a fresh, separately approved continuation, mount the verified epoch-one checkpoint and its start evidence as a private input. Run the same command from the same source and training-input versions with a fresh output directory and add `--recovery-input PRIVATE_START_OUTPUT --recovery-proof-sha256 VERIFIED_EVIDENCE_DIGEST`. The launcher checks the evidence and checkpoint digests, seed, config, source, split, input manifest and runtime profile before continuing. It resumes only epoch two and compares against an uninterrupted two-epoch reference in that fresh session at the existing `atol=1e-7` and `rtol=1e-6`. The continued run skips repeated view timing. The whole verification is bounded to four epoch-equivalents across both sessions, including the first measured epoch. Project the remaining three from the measured start and include publication, retrieval, restart and queue time before authorizing continuation. This path was exercised with small generated CPU fixtures only.

After authorization, verify source archive provenance and loader compatibility, then replace workload estimates with measured timings and verify recovery of the pilot generation. Keep pilot artifacts separate from the final study seeds. The [IEEEtran manuscript](../../paper/README.md) has a December 18 internal target and December 20, 2026 final deadline. Exact submission hour, route, any custom overlay and team ownership remain open.

## Measured pilot execution

On December 4, the official Toronto archive matched the published MD5 and SHA-256 `6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce`. The initial transfer stalled and resumed from the same Toronto endpoint. The steward extracted only the five training files and checked their published Torchvision MD5s before decoding. The 45,000/5,000 stratified split digest is `90ef922bbb469c50dcf3d4c1f3abc42673aad53f494630e6fb3d0b12f89ede2d`. The official test member was never extracted or decoded. The original archive and correspondence stayed outside Git and outside the Kaggle notebook.

The private train input `aie332-t05-pilot-train/1` (approved manifest SHA-256 `36118fb7fc80ae2a2a5ca7477c9bfbe2736d4287ab44214165357bf822cc4c36`) contains only the two training-derived arrays and the manifest. The private, offline notebook `aie332-t05-pilot-start/2` was submitted at 21:27:08 Cairo time, requesting T4 with a 900 s cap. Its source input is pinned to reviewed commit `04728e3aa62f5ce2fadc5b3a5768e632b66a65c3`, with bundle SHA-256 `d36d9faa82d60ef34584b290d51051fecb9a43a5f0a05bc5d7365c394e25b0ed`.

At the 21:48 Cairo check, the pilot start reported complete. The seed-17 FP32 run used physical and effective batch 128 on one Tesla T4 (15,360 MiB). Python 3.13.16, NumPy 2.1.3, PyTorch 2.11.0+cu130, CUDA 13.0 and cuDNN 92700 were recorded. The stable runtime profile digest is `514524e2341a661d35cb9ca299c8bd8049f781dbc9f4a41a124e6c91b4b6337f`.

| Phase or measurement | Observed value |
|---|---:|
| Training, 45,000 images | 35.803 s, 1,257 images/s |
| Clean validation, 5,000 images | 0.700 s, 7,142 images/s |
| Augmented training accuracy / loss | 42.33% / 1.5738 |
| Held-out validation accuracy / loss | 55.68% / 1.2212 |
| Checkpoint write | 0.087 s |
| Source-view preparation, 240 validation images | 0.088 s |
| Two five-view cache repeats, 1,200 forwards each | 0.156 s and 0.155 s |
| Runtime and input staging / training workflow | 12.070 s / 39.226 s |
| Peak allocated / reserved VRAM | 345.8 MiB / 472.0 MiB |
| Artifact retrieval | 7.137 s, all declared hashes matched |

The pilot start evidence hash is `4fb17819b8ecf1d4829ba54be062e6fe3fcbc45e52298dd597da8d6ccc7ba2cc`. The resumable checkpoint hash is `be893afbe6afb59315b56a624ab20139a2d5da30830309cb5e43d83d8578df6d`. The verified checkpoint and evidence were uploaded privately in 13.008 s. Continuation version `aie332-t05-pilot-resume/2` was submitted at 21:49:23 Cairo time using the same source, training manifest and runtime-profile check, with a 600 s cap.

At the 21:54 Cairo check, continuation reported complete. The fresh session verified the same input, source, split, seed, configuration and runtime profile. It resumed at epoch two and compared the result with the uninterrupted two-epoch reference. Maximum absolute tensor difference was **0.0** at the original `atol=1e-7` and `rtol=1e-6`. The model, best model, optimizer, scheduler, scaler and RNG passed. The loss and accuracy history agreed within tolerance, excluding wall-clock durations, and epoch order digests matched exactly. The resumed epoch took 30.369 s of training and 0.658 s of validation, with 59.80% clean validation accuracy and 1.1601 validation loss. The uninterrupted training epochs took 27.169 s and 27.338 s. Peak reserved VRAM was again 472.0 MiB. Reattachment took 0.210 s, and retrieval took 7.605 s with all declared hashes verified.

The recovery evidence SHA-256 is `3ce66852ba00484d017cf6da47382b4b15275ea4fb61933b435806f7ca75a666`. The resumed last checkpoint SHA-256 is `ea18b385fafc1455ccb243511206e7d8643524f7823a76b87865458ef27ed91d`. The two pilot sessions used about 0.07 GPU hours based on the rounded account readings of 0.05 hours before and 0.12 after, leaving 29.88 hours available.

### Three-seed projection

At the slower measured epoch rate, 30 epochs including validation and per-epoch checkpoint writes take approximately **18.3 minutes per seed**, or **54.9 minutes for the three sequential fits**. Allow 44 s for first-run staging across three sessions, about 9 s for cutoff fitting and about 37 s for the final five-view cache, using the slower observed validation-cache rate. The projected accelerator-session workload is **70.5 minutes with 25% contingency**, compared with 29.88 GPU hours available after the pilot. These are projections for the measured runtime profile. Held-out validation timing is the proxy for unseen-corruption inference timing. Kaggle queue delay and output publication are additional wall time. The start was observed complete within 21 minutes of submission and the continuation within 4 minutes 37 seconds. Neither sets a queue guarantee. Full training remains subject to separate approval. Final evaluation also requires a verified CIFAR-10-C usage basis.
