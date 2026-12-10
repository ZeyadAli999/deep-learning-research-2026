# From Uncertainty to Predicted Benefit
## Budgeted Test-Time Augmentation under Corruption Shift

**AIE332 Deep Learning Research Project** · Technical release complete · Course submission pending

[Live ShiftLab dashboard](https://shiftlab-research.shiftlab-public-deploy.workers.dev/) · [Research paper (PDF)](paper/unified/unified-manuscript.pdf) · [Presentation (PDF)](paper/unified-talk/presentation.pdf) · [Team responsibilities](docs/release/TEAM_RESPONSIBILITIES.md)

The reviewed course candidate is frozen at [`ee1e4ef`](https://github.com/ZeyadAli999/deep-learning-research-2026/tree/ee1e4efa71507506587464df9353c2a44bf0554c). Final author approval, tagging and university submission remain separate steps. The live dashboard serves an audited deployment copy of the research results. External publication has not yet been submitted.

Which images should receive extra test-time views when inference has a fixed budget? An extra view can correct a prediction or introduce an error. We study the spending and allocation decisions separately, using frozen backbones and locked CIFAR-10-C evaluations.

| Study | Finding |
|---|---|
| V1 · Can an entropy threshold transfer? | Calibration on source noise reduced mean absolute drift by **0.3844 passes/image** (adjusted 97.5% CI [0.2952, 0.4847]). The noise threshold averaged 2.220 passes/image and increased drift in two target conditions. |
| V1 · Does uncertainty allocate a fixed quota well? | Entropy exceeded expected random by **0.6389 pp** at three logical passes/image (adjusted 97.5% CI [0.5503, 0.7292]). Uniform fixed-three led entropy descriptively. |
| V2 · Does predicted net benefit improve allocation? | On 45 registered new-corruption conditions at the same three-pass cost, signed benefit trailed entropy by **0.154218 pp** on ResNet-20 (adjusted CI [−0.202572, −0.106377]) and **0.104835 pp** on MobileNetV2-0.5 ([−0.136934, −0.073456]). It avoided harmful flips and lost more helpful corrections. Favorable source-noise effects did not carry over. |

The two studies use distinct test populations. V1 uses 2,400 screened IDs and eight conditions. V2 uses 7,200 previously unused screened IDs, 75 conditions, and three frozen seeds per backbone. V2's 450 verified shards account for 16.2 million actual cache forwards. Logical passes define the fair comparison within each backbone. [Claim-to-evidence matrix](paper/unified/CLAIM_TO_EVIDENCE.md) · [V2 scientific results](docs/v2/evidence/task15/results/RESULTS.md)

![Original decision and steward verification diagram](docs/release/decision-flow.png)

![Original CIFAR backbone diagram](docs/release/backbones.png)

## University submission

- [Named IEEEtran paper](paper/unified/unified-manuscript.pdf) · [LaTeX source](paper/unified/main.tex)
- [Supplement](paper/unified/unified-supplement.pdf) · [Supplement source](paper/unified/supplement.tex)
- [Presentation](paper/unified-talk/presentation.pdf) · [Beamer source](paper/unified-talk/talk.tex) · [Speaker notes](paper/unified-talk/PRESENTER_NOTES.md) · [Defense bank](paper/unified-talk/DEFENSE_QUESTION_BANK.md) · [Personal study guides](paper/unified-talk/PERSONAL_STUDY_GUIDES.md)
- [Submission checklist and rubric](docs/release/COURSE_RELEASE.md) · [Fresh-clone verification](docs/release/VERIFICATION.md) · [Separate publication strategy](docs/release/PUBLICATION.md)

## Quick start

Clone `main` for the team-facing release. The exact reviewed course candidate and its evidence commits are preserved in the repository history.

```powershell
git clone https://github.com/ZeyadAli999/deep-learning-research-2026.git
cd deep-learning-research-2026
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-v2.txt -r requirements-report.txt --extra-index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pytest -q
```

Use Python 3.12 for these checks. Run the following from the repository root to launch ShiftLab with Node 22.13 or newer and Python on PATH. Its build verifies the independently approved manifest and all 15 reviewed Git blobs.

```powershell
cd dashboard
npm ci
npm run build
npm run preview -- --port 43215 --strictPort
```

[Live ShiftLab](https://shiftlab-research.shiftlab-public-deploy.workers.dev/) · [Local ShiftLab](http://127.0.0.1:43215/) · [Desktop](dashboard/screenshots/task19-official-desktop.jpg) · [Mobile results](dashboard/screenshots/task19-official-mobile-results.jpg) · [Dashboard verification](dashboard/INTEGRATION.md)

## Repository and reproduction

| Path | Contents |
|---|---|
| `src/aie332/`, `configs/`, `tests/` | Research implementation, locked settings, synthetic CPU regressions |
| `docs/bootcamp/`, `paper/results/task06/`, `paper/results/task07/` | V1 protocol and historical training/evaluation evidence |
| `docs/v2/` | V2 protocol, registered statistics, training evidence and steward aggregate release |
| `paper/unified/`, `paper/unified-talk/` | Primary submission sources, rendered documents and figure assets |
| `dashboard/` | ShiftLab source, build, validation and screenshots |
| `paper/final-manuscript.pdf`, `paper/RELEASE.md` | Archival V1 course release and audit history |

The [verification guide](docs/release/VERIFICATION.md) gives the aggregate and PDF build commands. Repository access permits aggregate reproduction and synthetic testing. Rerunning locked target inference or the private per-chunk bootstrap requires authorized data, labels, predictions, frozen checkpoints and the qualified steward environment. Those artifacts stay in controlled storage.

The two studies use synthetic corruptions, screened CIFAR IDs, a single upgrade action and three observed seeds per backbone. The paired intervals condition on those models and conditions. The evaluation measures logical passes and offline cache work. Generalization to other datasets and online latency require separate evidence.

**Authors and AI use.** The manuscript preserves the author order of Zeyad Said, Rewan Mosaad and Khaled Mohamed and uses the confirmed responsibility allocation. Each author should retain evidence of their own work. See the [team responsibility matrix](docs/release/TEAM_RESPONSIBILITIES.md). ChatGPT assisted with scientific review and Codex assisted with implementation, orchestration, checks, figures and drafting. The human authors verify the claims, citations, artifacts and final disclosures.
