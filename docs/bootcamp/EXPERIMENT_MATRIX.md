# Experiment matrix

Every row uses the same three frozen checkpoints (17, 41, 83) and the same eight held-out CIFAR-10-C conditions and 2,400 base IDs. See [FINAL_PROTOCOL.md](FINAL_PROTOCOL.md) for views, pairing, leakage controls and the two primary contrasts.

| Question | Policy | Allocation | Logical passes per 120 images | Role |
|---|---|---|---:|---|
| RQ1 and RQ2 | Identity | Identity for each image | 120 | Baseline and flip reference |
| RQ1 and RQ2 | Fixed-three | Identity, flip and left shift for each image | 360 | Uniform per-image spending at the RQ2 budget |
| RQ1 and RQ2 | Fixed-five | All five views for each image | 600 | Extra-view diagnostic reference, above budget |
| RQ1 | Clean cutoff | Identity plus four views for each image above the frozen clean-validation median entropy | 120 + 4K, K observed | Reference for paired budget drift |
| RQ1 | Noise cutoff | Same gate, with the median fitted on paired, corrupted validation copies | 120 + 4K, K observed | Test whether the gate stays closer to three passes |
| RQ2 | Entropy rank | Identity for all and four extra views for the 60 highest-entropy images | 360 | Primary confidence-based allocation |
| RQ2 | Uniform random | Identity for all and four extra views for 60 pseudorandom images. Replay both a fixed mask and its complement and average their rates. | 360 per mask | Allocation ablation and primary equal-cost control |

**Minimum viable experiment.** Two experiments, **three independent full training runs** and six cutoff fits. Each seed is scored on eight conditions across seven policy summaries, giving **168 seed × condition × policy result cells**. The two random masks give **192 underlying policy × seed × condition evaluations** since the other six rows each use a single mask or policy. Every condition uses twenty chunks. The single final scoring event may use one jointly generated five-view cache per seed and condition, for 24 caches and **288,000 test image-forwards**. Policy evaluations replay caches and require no additional training. The pilot is separate, uses only training and validation data, and contributes no result cells.

**Reporting.** Produce a budget and accuracy summary with per-seed values, paired effects and intervals. Provide one per-condition table with signed deviation, mean passes, error and both flip directions. Record actual validation trigger fractions and both random-mask results. Show how often the ranked gate corrects an error and how often it damages a correct prediction. A figure can show signed budget drift by condition, with the target marked at three. The final paper should report the results even if neither hypothesis holds.
