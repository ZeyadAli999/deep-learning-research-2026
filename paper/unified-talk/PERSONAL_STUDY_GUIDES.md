# Personal study guides and mock defense

The questions below are starting points for a directed defense. All three also study [the full 52-question bank](DEFENSE_QUESTION_BANK.md), both studies, the custody boundary, and the limitations. Each prepares two evidence-backed examples from their own actual work.

## Zeyad Said · Methodology and allocation

Study the two V1 estimands, the identity-only multinomial model, exact quotas, matched baselines, attribution ablations and the limits of transfer. Practice slides 5–8 and use Backups A, C and D.

1. **Why are threshold transfer and recipient allocation separate?** A cutoff changes realized spend. An exact quota holds spend constant while the score changes recipient selection.
2. **Derive the three-pass quota.** Identity costs 120 passes. Each upgrade adds four. The remaining 240 passes buy 60 upgrades, for 360 total.
3. **What is signed benefit?** Predict the probability of a wrong-to-right flip minus that of a right-to-wrong flip from the identity features. The true target is +1, 0 or −1 on development data.
4. **What do the two ablations isolate?** Help-only uses the help term from the same full model. Entropy-only fits the same ternary target with entropy as its only feature.
5. **Why did the V2 rule underperform?** On new types it sacrificed more helpful corrections than it avoided harmful flips. Source-noise gains and adverse new-type effects are consistent with limited transfer. The evaluation cannot determine its cause.
6. **How does this relate to ARoute?** ARoute already derives the signed utility. Explain the fixed vision upgrade, constant cost, direct comparison with help-only and empirical contribution.

## Khaled Mohamed · Models and data

Study both architectures, selection on clean validation, model and predictor splits, shift families, fixed TTA and duplicate exclusions. Practice slides 1–4 and use the backbone figure and Backups A and E.

1. **Why use both backbones?** ResNet-20 preserves continuity with V1. The CIFAR-adapted MobileNetV2-0.5 tests the same allocation question in a distinct convolutional family.
2. **Which checkpoints are reused and how are they selected?** V2 reuses the three frozen V1 ResNet checkpoints and adds independently trained MobileNet checkpoints. The registered choice is the earliest epoch with best clean-validation accuracy.
3. **How are the populations isolated?** The original 50,000 CIFAR-10 training images were split into 45,000 training IDs and 5,000 held-out IDs. Predictor fit and validation use disjoint held-out IDs, with copies kept together. V2 target IDs exclude all V1 exposed IDs and registered duplicates.
4. **How do the TTA policies use views?** A selective upgrade gives four extra views to a subset. Fixed-three gives the first three views to everyone at the same logical cost. Test inference keeps BatchNorm frozen.
5. **What does ‘new’ mean?** The registered 45 conditions combine nine new types with five severities. Source-noise, familiar types and new types have separate reporting scopes.
6. **What can generalize?** Explain what two backbones and three seeds support within CIFAR-10-C. Broader datasets, deployment workloads and alternate augmentation bundles need separate evidence.

## Rewan Mosaad · Evaluation and statistics

Study the locked scoring workflow, paired chunk bootstrap, all budget comparators, confidence intervals, flip identities, oracle, dashboard provenance and GPU accounting. Practice slides 9–12 and use Backups B, C, E and F.

1. **Why resample chunks?** Ranking shares a quota within a chunk. Resample matched chunk positions together across registered comparisons and condition on the observed trained models.
2. **What do sample SD and the intervals mean?** SD describes the three observed seed effects. The 10,000-draw bootstrap estimates conditional chunk variation. Bonferroni adjusts the two registered intervals to 97.5%.
3. **What were the V2 primary results?** At three logical passes/image across 45 new conditions, effects were −0.154218 pp for ResNet-20 and −0.104835 pp for MobileNetV2-0.5. Both adjusted intervals are below zero, despite one small positive MobileNet seed effect.
4. **What does the oracle establish?** Labels rank feasible upgrades after scoring. Under the same quota, new-type headroom at budget three was 1.9461 and 1.7897 pp, respectively.
5. **Distinguish the compute units.** A three-pass policy uses 360 logical passes per 120-image chunk. The actual shared cache used 16.2 million image-view forwards across 450 shards. The combined GPU account meter recorded 67.2 minutes.
6. **What was verified before labels?** All shards and the label-free replay receipt were audited. The steward approved one timeout-receipt exception before staging labels. The original scorer later reached genuine COMPLETE. ShiftLab imports the reviewed aggregates via the pinned manifest.

## Equal preparation and rehearsal

Each member completes the evidence checklist, prepares answers to their six directed questions, and brings two cross-role questions for the next person in the review rotation. Everyone reads the complete bank and gives a one-minute project summary covering both supported V1 findings, both adverse V2 findings, one practical limitation and one integrity safeguard.
