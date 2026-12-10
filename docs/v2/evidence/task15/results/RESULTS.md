# V2 locked evaluation results

The primary contrasts compare signed-benefit and entropy ranking at exactly three logical passes per image on the 45 registered new-corruption conditions. The study used 7,200 duplicate-screened IDs outside the V1 exposure set and three frozen seeds per backbone. All effects and intervals are in percentage points (pp).

| Backbone | Seed 17 | Seed 41 | Seed 83 | Mean | Sample SD | Paired 95% CI | Adjusted 97.5% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-20 | -0.1392 | -0.1762 | -0.1472 | -0.1542 | 0.0195 | [-0.1963, -0.1129] | [-0.2026, -0.1064] |
| MobileNetV2-0.5 | -0.0978 | +0.0071 | -0.2238 | -0.1048 | 0.1156 | [-0.1327, -0.0773] | [-0.1369, -0.0735] |

**ResNet-20.** The adjusted interval indicates lower accuracy than entropy rank.

**MobileNetV2-0.5.** The adjusted interval indicates lower accuracy than entropy rank.

Neither prespecified improvement hypothesis was supported, so the registered two-backbone claim is unsupported. MobileNetV2-0.5 seed 41 showed a gain of 0.0071 pp, while its other two seed effects were negative.

The paired percentile intervals use 10,000 draws of 60 shared chunk positions with replacement. The 97.5% intervals use the Bonferroni adjustment for the two registered contrasts. These intervals describe ID-chunk variation conditional on the trained models, predictors, frozen chunk rule and registered corruption conditions. Sample standard deviations describe the three observed seeds.

The mean losses correspond to about 11.1 fewer correct predictions per 7,200 condition images for ResNet-20 and 7.5 for MobileNetV2-0.5. Both absolute point estimates fall below the prespecified 0.20 pp scale for practical interpretation. The ResNet-20 adjusted interval includes losses just beyond that scale. The scale informed interpretation only. The evidence supports an empirical account of transfer failure and remaining allocation headroom under this protocol. The two-backbone method-improvement claim would be unsuitable for a publication submission.

## Descriptive accuracy and matched comparators

The table reports new-type cross-seed mean accuracies at budget three. The full set of paired secondary and ablation effects, their per-seed effects and sample standard deviations are in [the secondary results](secondary.json). This includes all budgets, the four standard families, the source-noise stratum, the previously evaluated types and the two severity subsets of those types.

| Backbone | Signed | Entropy | Fixed-three | Expected random | Confidence | Margin | Help only | Entropy features only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResNet-20 | 69.6970% | 69.8512% | 70.0207% | 69.3233% | 69.8682% | 69.8753% | 69.8747% | 69.8512% |
| MobileNetV2-0.5 | 69.2678% | 69.3726% | 69.3571% | 68.8234% | 69.3746% | 69.3743% | 69.3736% | 69.3726% |

Signed benefit trailed fixed-three descriptively by 0.3237 pp on ResNet-20 and 0.0893 pp on MobileNetV2-0.5. It exceeded expected random by 0.3737 and 0.4444 pp, respectively. Both comparisons use the same logical cost. On the 10 source-noise conditions, signed benefit exceeded entropy by 0.6352 and 0.3468 pp, respectively. Those descriptive gains occurred on corruption types used for development calibration.

| Backbone | Signed minus help-only (pp) | Signed minus entropy-only features (pp) |
| --- | ---: | ---: |
| ResNet-20 | -0.1777 | -0.1542 |
| MobileNetV2-0.5 | -0.1058 | -0.1048 |

The entropy-only predictor and entropy rank made identical predictions in all 450 budget-three shards. Their allocation masks differed in four positions in one condition (ResNet-20 seed 17, contrast severity 5), leaving the predicted classes unchanged. The ablation differences describe the frozen fitted rules under this split and budget.

## Flips, calibration and oracle headroom

Across each backbone’s new-type conditions, percentages below weight every seed, condition and ID equally. The selected denominator for each ranked policy is exactly half the matched evaluations. The [policy table](condition-policies.csv) reports counts in quarter units so the analytic random expectation is exact and shows the selected denominator for every policy. [Calibration bins](calibration-bins.csv) include their sample counts. [Event diagnostics](calibration-events.csv) record prevalence and Brier scores. The [oracle](oracle-headroom.csv) uses labels to rank signed outcomes inside the same chunks and is only a ceiling diagnostic.

| Backbone | Signed helpful / harmful | Entropy helpful / harmful | Help / harm Brier scores | Oracle minus signed (pp) |
| --- | ---: | ---: | ---: | ---: |
| ResNet-20 | 1.8895% / 0.9543% | 2.7597% / 1.6703% | 0.025595 / 0.016470 | 1.9461 |
| MobileNetV2-0.5 | 2.2029% / 1.2053% | 2.7528% / 1.6504% | 0.024641 / 0.015581 | 1.7897 |

On both backbones, the reduction in harmful flips was smaller than the reduction in helpful flips. On the new types, mean predicted signed benefit was 0.00537 for ResNet-20 and 0.01018 for MobileNetV2-0.5. The respective observed signed means for the full five-view action were 0.01123 and 0.01106. At budget three, the quota assigned the five-view action to some negative-score IDs. These accounted for 2.95% of selected ResNet-20 IDs and 0.16% of selected MobileNetV2-0.5 IDs. The reliability and event tables show the bin counts and prevalence behind these diagnostics.

### Corruption and severity extremes

Each range uses the 75 corruption-by-severity estimates averaged across the three seeds at budget three. All cells, including negative and null estimates and separate helpful and harmful differences, appear in [the condition contrasts](condition-contrasts.csv).

- ResNet-20 ranged from -0.8611 pp (impulse noise, severity 2) to +1.0231 pp (gaussian noise, severity 4).
- MobileNetV2-0.5 ranged from -0.5139 pp (impulse noise, severity 2) to +0.5741 pp (shot noise, severity 4).

Across the new conditions, the seed-averaged gain was negative in 33 of 45 for ResNet-20, with 12 positive. MobileNetV2-0.5 had 32 negative, 12 positive and one tied.

## Compute and integrity

Every recorded policy budget had zero signed and absolute deviation in each of the 27,000 scored chunks. At budget three, each policy uses 360 logical passes per chunk and 9,720,000 logical passes across the 450 condition shards. Endpoint policies share a single estimate. All policies were replayed from a common five-view cache. The logical policy costs do not measure latency or repeated physical computation.

The 450 verified condition seals and notebook forward hooks each account for 16,200,000 actual cached image-view forwards. Kaggle account meters recorded 67.2 GPU minutes against the 90-minute ceiling. This includes 9.6 rounded account-meter minutes for the scorer. With the collaborator reservation and rounding allowance, the total is bounded at 76.0 minutes. [Execution and integrity evidence](execution.json) · [Authenticated scoring record](authenticated-score-execution.json)

The original scorer reached genuine `COMPLETE`. The score receipt and three output digests matched the authenticated artifacts. The independent audit checked 594,000 policy-chunk cells against sealed predictions, 9,900 policy-condition rows, 7,650 paired condition rows, 880 secondary summary rows and all calibration and oracle tables. It reproduced both sets of paired intervals. [Independent audit](independent-score-audit.json) · [Human authorization and timeout record](../../../TASK15_STEWARD_RECOVERY.md)

## Vector figures

- [Registered primary intervals](primary-intervals.pdf)
- [Accuracy versus matched budget](budget-accuracy.pdf)
- [Corruption-specific accuracy and flips](corruption-and-flips.pdf)
- [Calibration and oracle headroom](calibration-and-headroom.pdf)

## Reproduction and scope

From the repository root, the steward can regenerate the tables and figures from the retained private run. Set `$privateWork` to the Task 15 run directory and `$newAggregate` to a new output path.

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python scripts/report_v2_evaluation.py --scoring (Join-Path $privateWork 'out-aie332-t15-locked-steward') --work $privateWork --output $newAggregate
```

The 7,200 IDs come from one benchmark and the intervals condition on the observed models and corruption set. The offline cache experiment measures logical model cost. Generalization to other datasets and online latency require separate evidence.
