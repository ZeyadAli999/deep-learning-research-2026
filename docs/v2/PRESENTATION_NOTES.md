# V2 extension rehearsal

Use this optional three-minute appendix when discussing work beyond the accepted V1 course presentation. The V2 target comparison is pending. The training figure covers one completed seed and describes clean validation.

| Time | Visual | Speaker notes |
| --- | --- | --- |
| 0:00–0:35 | Draw two uncertain predictions and ask which deserves four more views. | Entropy describes how dispersed a model's first prediction is. We want to estimate the expected change in correctness if we replace that decision with a fixed five-view average. An extra view bundle can correct a mistake or undo a correct prediction. |
| 0:35–1:20 | Use the allocation diagram below and point to the two routes. | The identity pass supplies entropy, top confidence, top-two margin, and predicted-class indicators. A multinomial model fitted on training-derived development IDs estimates the probabilities of a helpful, harmful or neutral outcome. At three passes per image on average, 60 of 120 images get four extra views. Both benefit and entropy ranking spend exactly 360 logical image-forward passes. |
| 1:20–2:05 | Show the registered matrix and shared-chunk resampling. | The primary contrast is signed benefit versus entropy at three passes on 45 conditions formed by nine prespecified corruption types and five severities. Estimate the contrast separately for each backbone with three training seeds. Resample the same 60 ID-chunk positions across methods and conditions and report Bonferroni-adjusted 97.5% confidence intervals for the two primary contrasts. The steward verifies seals before opening labels. |
| 2:05–3:00 | Show the [seed-17 clean-validation figure](evidence/task14/mobilenetv2-training-progress.pdf). | In the first verified MobileNetV2 run, epoch 29 gave 90.60% clean-validation accuracy and 0.286799 cross-entropy. The circle marks the selected epoch. Seeds 41 and 83 and development-only fitting must finish before a separate locked evaluation can estimate the effect of benefit ranking under corruption. |

```mermaid
flowchart LR
    ID["120 images, one identity pass each"] --> P["Identity probabilities"]
    P --> S["Rank by P(help) − P(harm)"]
    S --> K["Select top 60"]
    K --> A["60 selected: four extra views and five-view mean"]
    K --> B["60 other images: identity prediction"]
    A --> C["120 + 4 × 60 = 360 logical passes"]
    B --> C
```

## Defense prompts

- **What can the predictor see at allocation time?** Only features derived from the first softmax vector. The labels and five-view predictions define development targets. They are unavailable to the allocation decision.
- **Why subtract harm?** For the fixed upgrade action, correctness changes by +1, 0 or −1. Its conditional mean is the help probability minus the harm probability. The fitted score can still misrank under shift.
- **How does cached work relate to the three-pass claim?** The comparison assigns exactly 360 logical passes per 120-image chunk to each three-pass method. The offline cache evaluates all five views once for every image before policy replay and reports that work separately. Neither count measures deployment latency.
- **Why keep the chunk intact in the bootstrap?** An image receiving one of the 60 upgrade slots changes what is available to other images. Resampling the same chunk positions preserves the pairing and this competition for slots.
- **What does the current figure establish?** It records one independently trained MobileNetV2 and the registered clean-validation selection rule. It provides no estimate of robustness or the ranking advantage.

For terminology and denominators, use the [V2 protocol](PROTOCOL.md), [predictor specification](PREDICTOR.md), and [statistical plan](STATISTICAL_ANALYSIS.md).
