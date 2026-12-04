# TASK 07 pre-acquisition checks

The team authorized final evaluation conditional on documenting the usage scope for both CIFAR-10-C and official test material. The [anchored scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/6#pullrequestreview-6197312516) requires both the permission and the steward's independently verified lock before acquisition and release.

## Usage scope

The [CIFAR-10-C author deposit](https://zenodo.org/records/2535967) declares CC BY 4.0 for rights the depositor can grant. Cite the deposit and Hendrycks and Dietterich. The authenticated source correspondence was rechecked for this stage. The original exchange names CIFAR-10 and authorizes the described private research workflow. It leaves CIFAR-10-C derivatives and steward handling of official test images and labels unaddressed. The narrow outstanding scope is private copying and processing of the original CIFAR-10-C archive on Kaggle, including necessary service copies, and steward access to official CIFAR-10 test material for alignment and the sealed label join. A clarification in the existing permission thread or another documented basis for the same use is needed. [Data-use record](CIFAR_DATA_ROUTE.md#cifar-10-c-deposit-and-evaluation-scope)

## Verified pins

- Rechecked the on-disk SHA-256 of all three best and last checkpoints, frozen manifests and epoch logs against TASK 06 evidence. Model weights and thresholds stay bound to training source `d6f2bb4fd8e320f87d859acc5e639bb64cf44be9` with the shared training approval, configuration and split. The inference code has its own reviewed source pin. [Training evidence](FULL_TRAINING.md#completed-runs) · [Full artifact digests](../../paper/results/task06/summary.json)
- Retrieved only the two public ciFAIR metadata blobs pinned in the protocol. The cross-split list excludes 286 IDs and the within-test list excludes 73 endpoints, for 329 distinct exclusions in the union. The production helper and an independent CSV and hash-order calculation agreed on all 2,400 selected IDs in 20 chunks. The SHA-256 of the compact JSON array of ordered integer IDs is `ae2dcd679ef58b1b178fbca37efad61bd5becb1170867fdae30331cfc5e3fb37`. The steward must independently confirm the order and complete the file-level lock before releasing targets. [ciFAIR metadata](https://github.com/cvjena/cifair/tree/master/meta)
- The inference gate checks the approved runtime and exact ID order. Before opening the steward's labels, scoring validates all 24 seal payloads, their matching allocation masks, 360 logical passes per matched policy per chunk and 12,000 cache forwards per seed-condition. The scoring output preserves aggregate per-chunk counts for reproducing the prespecified paired bootstrap. No policy, hypothesis, threshold or test selection rule changed.

The CPU suite passed 37 tests (`python -m pytest -q --tb=short`). Synthetic checks rejected a mismatched ID manifest, a tampered prediction artifact and a rehashed prediction payload with the wrong cache count before accessing the label path.

No official test material or CIFAR-10-C archive was acquired. No inference job ran, no label join occurred and no test metrics were produced. Final evaluation and manuscript claims remain pending the usage clarification and completed lock.
