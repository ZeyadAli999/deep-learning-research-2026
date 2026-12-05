# Deep Learning Research Project — instructions for Codex

You are an implementation assistant, not an author, working on the AIU AIE332 Deep Learning **course research paper project**. This project is separate from the previous Lab 4 ModernTCN assignment.

## Authority and honesty
- Read all four **extracted source-text files** in `docs/course/` NOW, plus `requirements_summary.md`. Each extracted file comes from the instructor PDF; extraction does not preserve every figure or table layout. Request the original PDFs where figures or exact page formatting matter. The originals are not yet in this repository.
- Never fabricate research citations, novel contributions, evaluations, runtime benchmarks, publication dates, or successful training runs.
- The final submission date is December 20, 2026. The internal target is December 18. Exact submission hour and route remain unconfirmed. Preserve the older handout schedules as historical source evidence.
- Keep confidential student identities, datasets, model checkpoints, credentials, tokens and copyrighted professor PDFs out of Git. Keep research notebooks, data inputs and run artifacts private. Confirm permission before data acquisition or redistribution.
- Team has 3–4 human members; each must do substantive attributable work and Git commits. Git authorship and peer evaluations must reflect actual contributions.

## Course constraints
- Explicit hypothesis and original defensible research contribution, not a routine tutorial run or repeated coursework.
- Prepare the one-page proposal and use the IEEEtran LaTeX conference format for the course paper. Preserve the course section and page-limit requirements. Check for an instructor-specific overlay if one is supplied.
- Use fair baselines, fixed train/validation/test splits, validation-only tuning and test-once reporting.
- Minimum three random seeds, mean ± standard deviation, controlled ablations, failure/limitation analysis.
- Reproducible PyTorch implementation, fixed configs/seeds, documented hardware/time and setup.
- Final paper: LaTeX; maximum eight pages of main text; Abstract, Intro/contributions, Related Work, Method, Experiments, Results/Analysis, Conclusion, Limitations, Author Contributions, LLM-Use Statement, References and Reproducibility Checklist.
- Required Git repository README, environment file, commands to reproduce tables and figures, tagged submitted commit.
- Presentation: 12-minute talk followed by five-minute directed Q&A.
- External venue submission/bonus requires instructor's approval and is OPTIONAL.
- Acknowledge AI assistance transparently, with human authors checking every claim.

## Compute and approvals

- Use private Kaggle notebooks for timed pilot training, full training, heavy experiments and final inference. Run the three seeds sequentially on one verified GPU. Local CPU is for development and unit tests. The local RTX 3050 4 GB is reserved for lightweight smoke and sanity checks.
- Follow the current [protocol](docs/bootcamp/FINAL_PROTOCOL.md) and [compute plan](docs/bootcamp/COMPUTE_PLAN.md). Pin the source bundle to a Git commit and verify dependencies, input permissions, accelerator access, quota, session limits, and checkpoint persistence and recovery in the actual Kaggle account. Treat platform specifications and estimated runtimes as unverified until measured for the approved runs.
- The user reports instructor approval for the project, CIFAR-10/CIFAR-10-C and Kaggle cloud training. See the [training evidence](docs/bootcamp/FULL_TRAINING.md) and [locked evaluation evidence](docs/bootcamp/LOCKED_EVALUATION.md) for the completed gates and accepted runs. Preserve the frozen results. Keep review PRs in draft and main unchanged unless the user authorizes a change.

## Engineering process
0. Topic audit, research question, literature and proposal draft. **Do not begin training.**
1. Data pipeline, strong baseline and smoke tests; seek human approval.
2. Proposed method and correctness tests; seek human approval.
3. Lock protocol, run multi-seed experiments, ablations, failures.
4. Validate statistics, citations and manuscript.
5. Reproducibility check, slides and author Q&A.

Make changes in small reviewable commits and PRs. At every phase report changed files, actual commands and results, unverified items and decisions needed. The current stage is course-release review. Tagging and external submission require separate authorization.
