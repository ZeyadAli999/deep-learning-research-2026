# Codex Task 01 — Research audit and initial proposal

**Historical prompt.** For current decisions use the [master plan](docs/bootcamp/MASTER_PLAN.md). The active deadline is December 20, 2026, the paper uses IEEEtran conference format, and private Kaggle is the required environment for heavy computation.

You are working on the **Deep Learning (AIE332) course research-paper project**, NOT the older Lab 4 ModernTCN submission. Read `AGENTS.md`, `README.md`, `docs/course/requirements_summary.md` and all four `docs/course/*_extracted.md` source-text files NOW. They are extracted from the original uploaded instructor PDFs; ask for the PDF itself if any visual detail matters. This is a 3–4-student project. Do NOT train yet.

## Goal
Research and critically assess THREE small, meaningful Deep Learning research ideas that can be investigated on the available Kaggle resources in the project's available time. The main goal is a defensible, tightly scoped original contribution, not copying an existing tutorial.

**Candidate for literature audit only** (do not select without verification): "When Does Confidence-Gated Test-Time Augmentation Help? Accuracy, Calibration, and Compute Tradeoffs under Image Corruptions." Possible study: small CNN/ResNet, CIFAR-10 with a licensed corruption benchmark, compare regular inference, fixed test-time augmentation, and a confidence-gated decision at matched inference budget. Research prior work carefully: this idea may already be known, and 'novelty' must never be claimed without evidence.

Find two different viable alternatives. Avoid resubmitting any earlier ModernTCN lab code/data/results or graduation-project work as new course work.

## Create
- `docs/requirements_audit.md`: source-specific course requirements, deadlines disagreement and missing inputs; clearly note that exact PDF images/layout have not been reviewed; source text has been extracted.
- `docs/topic_shortlist.md`: 3 candidates ranked; RQ, testable hypothesis, verified closest 3–5 papers or marked *unverified*, datasets/licenses, baselines, metrics, ablations, failure cases, compute/novelty risk.
- `docs/recommended_topic.md`: best topic, strong skeptic objections, and how to test a meaningful contribution.
- `docs/proposal_draft.md`: one-page proposal content (problem, hypothesis, closest papers/gap, dataset, baselines/metrics, compute, target venue + fallback workshop); do not invent venue deadlines.
- `docs/experiment_plan.md`: exact planned splits/validation, test once, 3 seeds, compute estimates clearly labeled, one-variable ablations, failure testing, reproducibility.
- `docs/team_work_plan.md`: real role split for 3–4 members, Git contribution records, 12-minute talk + 5-minute Q&A.
- Update `README.md` with current Phase 0 status and blockers.

## Rules
- NO training, fabricated results, made-up research citations, paid resources, external venue submission or claims of acceptance.
- Read verified publisher/arXiv papers; if internet access unavailable, mark unverified instead of guessing.
- Do not infer absolute deadlines from the PDFs because the schedules conflict.
- The PDF `main.pdf` is a preview. Use the official IEEEtran conference starter and check for any course-specific overlay.
- Finish by reporting what changed, what evidence was checked, remaining blockers and ONE human research decision. **STOP for approval.**
