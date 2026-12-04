# TASK 07 pre-acquisition checks

The team authorized final evaluation conditional on documenting the usage scope for both CIFAR-10-C and official test material. The [anchored scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/6#pullrequestreview-6197312516) requires both the permission and the steward's independently verified lock before acquisition and release.

## Usage scope

The [CIFAR-10-C author deposit](https://zenodo.org/records/2535967) declares CC BY 4.0 for rights the depositor can grant. Cite the deposit and Hendrycks and Dietterich. The authenticated source correspondence names CIFAR-10 and authorizes the described private research workflow. The initial review deferred target acquisition until the two records could be assessed together for private copying and processing of the corrupted release and steward handling of official test material. The December 5 decision below documents that joint assessment. [Data-use record](CIFAR_DATA_ROUTE.md#cifar-10-c-deposit-and-evaluation-scope)

## Verified pins

- Rechecked the on-disk SHA-256 of all three best and last checkpoints, frozen manifests and epoch logs against TASK 06 evidence. Model weights and thresholds stay bound to training source `d6f2bb4fd8e320f87d859acc5e639bb64cf44be9` with the shared training approval, configuration and split. The inference code has its own reviewed source pin. [Training evidence](FULL_TRAINING.md#completed-runs) · [Full artifact digests](../../paper/results/task06/summary.json)
- Retrieved only the two public ciFAIR metadata blobs pinned in the protocol. The cross-split list excludes 286 IDs and the within-test list excludes 73 endpoints, for 329 distinct exclusions in the union. The production helper and an independent CSV and hash-order calculation agreed on all 2,400 selected IDs in 20 chunks. The SHA-256 of the compact JSON array of ordered integer IDs is `ae2dcd679ef58b1b178fbca37efad61bd5becb1170867fdae30331cfc5e3fb37`. The steward must independently confirm the order and complete the file-level lock before releasing targets. [ciFAIR metadata](https://github.com/cvjena/cifair/tree/master/meta)
- The inference gate checks the approved runtime and exact ID order. Before opening the steward's labels, scoring validates all 24 seal payloads, their matching allocation masks, 360 logical passes per matched policy per chunk and 12,000 cache forwards per seed-condition. The scoring output preserves aggregate per-chunk counts for reproducing the prespecified paired bootstrap. No policy, hypothesis, threshold or test selection rule changed.

The CPU suite passed 37 tests (`python -m pytest -q --tb=short`). Synthetic checks rejected a mismatched ID manifest, a tampered prediction artifact and a rehashed prediction payload with the wrong cache count before accessing the label path.

## Scoped decision on December 5

The team lead asked for a joint assessment of the authenticated CIFAR-10 reply, the CIFAR-10-C author deposit, instructor approval and explicit TASK 07 authorization. The original request expressly describes private Kaggle copies and processing for noncommercial selective test-time augmentation research under image corruption, and the reply authorizes that described use. It names the CIFAR-10 dataset without a training-partition limitation. In this same project, the original test material is used privately for the prespecified alignment check and steward label join. The independently published CC BY 4.0 grant supplies the basis for using the CIFAR-10-C author release, within the rights the authors can license. Together these records provide the working basis for this limited, attributed evaluation. This assessment preserves the original permission and the license terms without extending either to unrelated uses or public sharing of images. [CIFAR-10-C author deposit](https://zenodo.org/records/2535967) · [CC BY 4.0 legal code](https://creativecommons.org/licenses/by/4.0/legalcode.en) · [Kaggle Terms](https://www.kaggle.com/terms)

The steward retains official labels separately. Only the prespecified image subset, its ID order and the relevant frozen model are released to each private inference job. Keep permissions correspondence, target archives, labels, model artifacts and individual predictions outside Git. Publish only reviewed aggregates and figures.

## Target release

The downloaded author archive matched its published MD5 and computed SHA-256 `c72763e101c723b7c507b96205f7e938912a5d587376173b825850cf3cb876a7`. The isolated steward check verified the official test batch against its published digest and compared all five CIFAR-10-C severity label blocks against the official order. All eight released image arrays use the same independently reproduced 2,400-ID order. The file-level evaluation lock SHA-256 is `47a0f7957f2b13f7d2ebfacaa9b3976e0ed995a39c61fd4a8621ed80ff2ea92a`. It pins inference source `b70fd69a04e21dcf14c3a818de691059dbf0aa36`, the exact frozen manifest and training identities, the pilot runtime, and each released array digest. Labels were retained in a separate local steward bundle.

## Execution and verification

The three Kaggle notebooks ran sequentially on one Tesla T4 each. Each was checked as private and offline. Its mounts contained pinned source and the immutable lock, the label-free target input, and that seed's frozen model and cutoffs. No training jobs or GPU retries ran.

| Seed | Private job version | Actual image-view forwards | App wall seconds | Prediction seal SHA-256 |
|---:|---|---:|---:|---|
| 17 | `aie332-t07-seed17/2` | 96,000 | 17.518 | `662d5c238c712882118bd9f3d8cf2da609b3ce88b32654fc56951611f11509bc` |
| 41 | `aie332-t07-seed41/2` | 96,000 | 15.727 | `8a780c075845500b036c3cf5894b511a1c18acc612cbe82b91e7f3b878c15e88` |
| 83 | `aie332-t07-seed83/2` | 96,000 | 17.093 | `bca2567fa69fc88c2534bcc7e78553611ccb0618d035871aec8eaf4c516ecc92` |

Across the 24 sealed seed-condition outputs, the actual cache cost was **288,000 image-view forwards**. Fixed-three, entropy rank, random and its complement each cost exactly **360 logical forwards per 120-image chunk**. App wall time summed to **50.338 s** and the rounded account usage rose from 0.88 to 0.92 GPU hours, approximately **2.4 GPU minutes**, within the 30-minute cap. Queue and retrieval times are outside app wall time. Peak reserved VRAM was 180 MiB per job.

The steward ran `python -m aie332.study score` once after verifying all 24 seals and their cache and logical budgets. A separate recalculation from the published aggregate chunk counts reproduced the 95% and adjusted 97.5% paired bootstrap intervals and checked the flip identities. This release contains 168 main policy cells, 48 complementary-mask sensitivity cells and 768 entropy-quartile rows. No individual prediction, ID, test image or label is in Git.

## Prespecified contrasts

Values in the seed columns use the units shown. The intervals are 10,000-draw paired-chunk percentile bootstrap intervals, conditional on these three models and eight conditions. The 97.5% intervals apply the Bonferroni adjustment for the two prespecified contrasts.

| Contrast | Seed 17 | Seed 41 | Seed 83 | Mean ± sample SD | 95% CI | Adjusted 97.5% CI |
|---|---:|---:|---:|---:|---:|---:|
| H1: clean minus noise absolute budget drift (passes/image) | 0.3044 | 0.2196 | 0.6294 | 0.3844 ± 0.2163 | [0.3060, 0.4709] | [0.2952, 0.4847] |
| H2: entropy rank minus expected random accuracy (pp) | 0.6016 | 0.5885 | 0.7266 | 0.6389 ± 0.0762 | [0.5616, 0.7188] | [0.5503, 0.7292] |

Both adjusted intervals exclude zero in the prespecified direction. Clean calibration averaged 4.165 passes/image, with signed drift +1.165. Noise calibration averaged 2.220, with signed drift −0.780. The source-noise threshold reduced mean absolute drift and still underspent the target on average. Transfer worsened for defocus blur at severity 2 (absolute drift 0.403 to 1.374) and pixelation at severity 2 (0.834 to 0.908).

At exactly three logical passes/image, entropy rank reached **72.059% ± 0.125 pp**, expected random **71.420% ± 0.066 pp**, and fixed-three **72.264% ± 0.114 pp**. The latter comparison is descriptive. Entropy rank corrected 2.920% of images and harmed 1.639%, relative to identity. Expected random corrected 1.465% and harmed 0.823%. The rank-minus-random gain ranged from 0.361 to 0.875 pp across conditions. Both helpful and harmful directions had two privately selected severity-4 examples per corruption under the prespecified selection rule.

For unselected entropy-rank images, pooled errors were 3.65%, 16.69% and 29.62% across quartiles 1–3. Quartile 4 had zero unselected images. A missing rate in this quartile indicates zero denominator. Figures show descriptive between-seed sample SD on condition panels and paired bootstrap intervals only on the contrast figure. End-to-end latency remains unmeasured.

[Policy cells](../../paper/results/task07/policy-cells.csv) · [Corruption summaries](../../paper/results/task07/condition-summary.csv) · [Family effects](../../paper/results/task07/family-effects.csv) · [Entropy-quartile diagnostics](../../paper/results/task07/entropy-quartiles.csv) · [Reproducible aggregate analysis](../../paper/results/task07/analysis.json) · [Policy diagnostics figure](../../paper/results/task07/policy-diagnostics.pdf) · [Paired-effects figure](../../paper/results/task07/paired-effects.pdf)

Regenerate the tables and figures without private data using `python scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output PATH` with Matplotlib 3.10.9. Manuscript finalization awaits scientific review.
