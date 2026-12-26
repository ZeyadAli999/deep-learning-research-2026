# Budgeted Test-Time Augmentation under Corruption Shift

This is the public scientific release of the completed AIE332 Deep Learning course project. The locked experiments, analysis and review of the final course artifacts are complete.

When inference has a fixed budget, which images should receive extra views? Prior work established that test-time augmentation (TTA) can correct errors and overturn correct predictions. This project tests how accurately a policy meets its spending target and whether a learned score can improve which inputs receive the same fixed upgrade under corruption shift. The contribution is the controlled comparison at equal logical cost, including the transfer test and its negative result.

## Methods and findings

The project trains CIFAR backbones on CIFAR-10 and evaluates frozen models on disjoint, duplicate-screened CIFAR-10-C slices. Both backbones use seeds 17, 41 and 83. The selective policies choose between the identity view and a five-view average.

- **V1** uses CIFAR ResNet-20, 2,400 test IDs and eight corruption conditions. Source-noise threshold calibration reduced mean absolute budget drift by **0.3844 logical passes per image**. Entropy ranking exceeded expected random allocation by **0.6389 percentage points** at three logical passes per image. Uniform three-view averaging had the highest observed accuracy among those three policies. [Protocol](docs/bootcamp/FINAL_PROTOCOL.md) · [Locked evaluation](docs/bootcamp/LOCKED_EVALUATION.md) · [Aggregates](paper/results/task07)
- **V2** adds CIFAR MobileNetV2-0.5 and uses 7,200 test IDs and 75 conditions, including 45 registered new-corruption conditions. The signed score estimates the probability of correcting an error minus the probability of harming a correct prediction. At the same three-pass quota, signed benefit trailed entropy by **0.154218 percentage points** on ResNet-20 and **0.104835 percentage points** on MobileNetV2-0.5. The archived adjusted intervals exclude zero on both backbones. Signed benefit avoided harmful reversals and lost more corrections. [Protocol](docs/v2/PROTOCOL.md) · [Reviewed results](docs/v2/evidence/task15/results/RESULTS.md)

## Course submission

Instructors obtain the exact named paper, presentation and notebook through the private AIE332 course LMS assignments. The team can provide the matching LaTeX source through the same authorized academic channel. Compare the SHA-256 of each LMS file with the [submission checksum record](docs/release/LMS_SHA256SUMS), which is included in the public code release designated by the course tag. The tag identifies the public scientific code and aggregates. The checksums identify the exact privately delivered files. [Artifact and tag verification](docs/release/PUBLIC_REPRODUCTION.md#verify-the-course-artifacts)

The documents under [paper/](paper) and the [earlier course checklist](docs/release/COURSE_RELEASE.md) record prior research and review milestones. The LMS checksum record identifies the final course artifacts. A separate IJCNN 2027 manuscript was prepared. Its submission and review status are tracked separately from the course release.

## Source and reproduction

| Path | Contents |
|---|---|
| [src/aie332/](src/aie332) | Data and preprocessing, both backbones, training, TTA, V1 allocation, V2 prediction and evaluation |
| [configs/](configs), [tests/](tests), [scripts/](scripts) | Locked settings, regression suite, execution entry points and reporting |
| [V1 training evidence](paper/results/task06), [V1 evaluation evidence](paper/results/task07) | Epoch records and locked results |
| [V2 training evidence](docs/v2/evidence/task14), [V2 evaluation evidence](docs/v2/evidence/task15) | Fit diagnostics, aggregate manifest and independent scoring evidence |
| [Public CPU reproduction](docs/release/PUBLIC_REPRODUCTION.md), [final course bibliography](docs/release/COURSE_REFERENCES.bib) | Environment, commands, provenance and citation records |

The [scientific source snapshot](https://github.com/ZeyadAli999/deep-learning-research-2026/tree/ee1e4efa71507506587464df9353c2a44bf0554c) pins the implementation used for the course notebook. The public bundle supports CPU regressions and aggregate replay. A fresh V2 bootstrap or official inference requires authorized private inputs. Rank-band and transfer analyses are retrospective. The estimates condition on the evaluated fits, test slices and synthetic corruptions. Logical passes measure policy cost. Deployment latency, throughput and energy were outside the evaluation.

**AI use.** ChatGPT and OpenAI Codex assisted with protocol and literature review, coding, orchestration, checks, figures, drafting and editing. The human authors are responsible for the methods, results, references and final artifacts.
