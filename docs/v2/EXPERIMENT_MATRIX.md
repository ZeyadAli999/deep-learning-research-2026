# Prespecified experiment matrix

Status groups, counts, comparisons and tie rules below are fixed in this proposal for scientific review. The executable lock will carry the approved commit and private digests before target release. [Protocol and strata](PROTOCOL.md)

## Models, conditions and budgets

- Six model identities. ResNet-20 and CIFAR MobileNetV2-0.5, three independent backbone fits per architecture, seeds 17, 41 and 83. Reuse the three V1 ResNet-20 checkpoints. Six full predictors and six entropy-only predictors, with four regularization candidates each (48 fit attempts). Continuous inference uses the selected candidate only.
- 15 corruptions × 5 severities, 7,200 V2 IDs per condition, 60 ordered chunks per condition. Repeat V1 types on unused IDs for secondary comparability. Include source-type and new-type strata separately.
- All policies evaluate or reuse the same identity prediction. Fixed-`b` uses the first `b` entries of the common ordered view pool on every image. For all selective arms, allocate the same full five-view bundle to `K=120*(b−1)/4` images per chunk and identity alone to the others. Probability averaging and ties are shared. Each row costs exactly `120b` logical passes.

| Budget `b` | Five-view upgrades per chunk | Logical passes per chunk | Outputs counted |
| ---: | ---: | ---: | --- |
| 1 | 0 | 120 | Identity. All policies coincide. |
| 2 | 30 | 240 | Fixed 2, expected random, entropy, confidence, margin, signed benefit |
| 3 | 60 | 360 | Fixed 3, expected random, entropy, confidence, margin, signed benefit, signed-model help-only replay, entropy-only signed predictor |
| 4 | 90 | 480 | Fixed 4, expected random, entropy, confidence, margin, signed benefit |
| 5 | 120 | 600 | Fixed 5. All policies coincide. |

Take top `K` for entropy and signed benefit, bottom `K` for maximum softmax probability and top-two margin, and top `K` for help-only and entropy-only scores. Rank ties use ascending official ID. The quota is determined from the locked chunk size and budget, independently of physical prediction batch size. Fixed TTA is the uniform-spend comparison. Its view allocation differs from all selective arms at intermediate budgets. Comparing the benefit ranker with random and the three uncertainty scores isolates the recipient rule with both spending and the view bundle held fixed.

## Random expectation, seals and counts

For a uniform subset of size `K` in a chunk, each image is upgraded with marginal `q=K/120`. Evaluate expected accuracy, flips and other additive counts by `(1−q) * identity count + q * five-view count`. Store expected counts in quarter units so no random Monte Carlo or floating rounding enters the primary tables. A frozen label-free check also hashes IDs by `SHA-256(ASCII("aie332-v2-random-mask-v1:" + five-digit zero-padded test ID))`, ties by ID, and constructs four circular masks starting at positions 0, 30, 60 and 90 in the hash-sorted 120 IDs, each of length `K`. Each mask itself satisfies the quota and each ID appears in `b−1` masks across the four. Their exact mean must agree with the analytic expectation for additive outputs. Use the same masks across model and target conditions. Score no extra random replicate as an independent seed. Random expectation gives no nonlinear metric expectation.

| Unit | Count | Meaning |
| --- | ---: | --- |
| New backbone fits | 3 | MobileNetV2 trained once per seed with V1 ResNet reuse |
| Checkpoint × condition cache shards | 450 | Six checkpoints × 75 conditions, with one label-free seal per shard |
| Seed-condition-policy-budget rows | 9,900 | 450 × (1 + 6 + 8 + 6 + 1), with common endpoints counted once |
| Per-chunk policy cells | 594,000 | 9,900 × 60, sufficient for paired statistics after label join |
| Primary evaluations | 270 paired cells | Two backbones × three seeds × 45 new-type conditions at `b=3` |
| Primary hypothesis tests | 2 | One pooled new-type contrast per backbone |
| Actual target model image-view forwards | 16,200,000 | Six checkpoints × 75 × 7,200 × five, shared across policies and budgets |
| Actual development model image-view forwards | 300,000 | Six checkpoints × 5,000 held-out IDs × two image versions × five |

Rows for each ablation come from the same locked cache and are included in the counts. Training/validation checks, pilot forward calls and any technical retries are logged separately. Device batches only change scheduling. Logical passes and actual cache work are distinct. Predictor, feature transform, sorting, transfers, and probability aggregation add work with zero extra backbone forwards. Equal pass count compares policies **within** a backbone. It does not imply matched FLOPs, wall time or energy across the two architectures. No online claim follows from condition-homogeneous offline chunks.
