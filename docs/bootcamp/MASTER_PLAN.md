# AIE332 research bootcamp — Phase 0 (2026-12-03)
Status: research design only; no implementation or training approved. This plan supersedes the old Phase 0 task for this bootcamp; preserve prior work. The team's approval and real contributions are required. Aim for rigorous, feasible course work, not a guaranteed grade/publication.

**Current direction after TASK 01R.** The [final protocol](FINAL_PROTOCOL.md) and [Kaggle compute plan](COMPUTE_PLAN.md) govern this project after review approval. The original topic shortlist is historical. [TASK 02](TASK_02_IMPLEMENTATION_PLAN.md) is ready for an explicit implementation decision.

## Source audit (original PDFs inspected in ChatGPT)
- Student Guide pp.1–3: 3–4 students; accepted deep-learning research types; meaningful extension/empirical study is allowed; one-page proposal, 3–5 closest papers, venue + workshop fallback, compute; no tutorial reruns or repeated coursework.
- Student Guide pp.3–5: predefined research questions, fair baselines and equal tuning effort, at least three seeds mean ± sample SD, validation-only tuning, ablations, Git contributions; mock full draft; final named PDF + LaTeX source + tagged repo + confidential peer evaluation per member; 12-minute talk + 5-minute Q&A, everyone presents; instructor's course template only, <=8 main-text pages (Introduction through Conclusion); BibTeX and explicit AI disclosure.
- Student Guide pp.5–8: R1 structure 1, R2 writing 1, T1 novelty 1, T2 technical soundness 2, T3 design 1, I1 reproducibility 1, I2 rigor 2, I3 analysis 1, P1 presentation 1, P2 individual 1. Levels 0–4; marks=weight*level/4. Two graders. Significance checked when differences are small, appropriate uncertainty, no unsupported claims.
- Student Guide pp.9–10: bonus optional, eligible main track max 10 / official workshop max 7; instructor approval first, instructor coauthor with consent, proof to TA, venue policies; fabricated results zero all T/I, invented references zero R2/T1, plagiarism forbidden.
- Guidelines pp.1–9 largely same rubric but generic timeline Weeks 2/4/8/12/13 vs Guide Days 3/7/19/26/28–30. Guidelines allow official target template; Guide requires course template, so use stricter course template unless instructor confirms. Main.pdf is example with TODOs and mock metrics, not source or evidence. Review form is grader form, not student form.
- LMS screenshot says Posted Nov 11. If 2026-11-11 was Day 1, Day 26 = Dec 6; this is a conditional calculation, NOT confirmed date. Ask instructor for official final/late policy, submission route, actual template, and grade deadline.
- Lecture 5 GANs; 7 Transformers; 8 ViT/Swin/detection; 9 YOLO. Lectures 1–5 available in prior course files. Lecture 6 not available here. Course allows any DL topic. Avoid reusing ModernTCN Lab 4 or graduation-project results for credit.

## Current blockers
1. Confirm actual deadline and submission route, proposal/mock-review status, team names/roles (3–4).
2. Obtain actual report_template.zip. Do not use Word, fabricate source or copy main.pdf sample results.
3. Direction A is conditionally accepted. Final approval, CIFAR-10 usage terms, actual Kaggle account preflight and a measured Kaggle pilot remain open.
4. Original PDF text extracts are already on main under docs/course; check against originals for formatting and figures.

## Historical research shortlist

The following records Phase 0A alternatives. The current Direction A protocol separates cutoff transfer from rank-versus-random allocation and uses CIFAR ResNet-20. Follow the final protocol for experimental arms, train/test custody and pass accounting.
A. Conditional recommendation: budget-matched selective test-time augmentation (TTA, not test-time weight adaptation) under unseen image corruptions. Specifically compare clean-validation vs source-corruption-validation threshold transfer, at matched inference budgets on prespecified held-out corruption families. The basic selective idea is already published (https://doi.org/10.1016/j.ins.2023.119148); do NOT claim to invent confidence gating. Related: https://arxiv.org/abs/2011.11156, https://proceedings.neurips.cc/paper/2019/hash/8558cb408c1d76621371888657d2eb1d-Abstract.html, https://danhendrycks.com/robustness/, https://www.nature.com/articles/s41598-026-62059-4. Need recent closest-work search and a real distinct question. CIFAR-10-C is 2.9 GB as full archive https://zenodo.org/records/2535967; verify licenses, storage, network and possible officially available subsets. Use disjoint TRAIN-derived validation images, never tune on official test corruption results or reuse the same underlying images across val/test. Thresholds fixed before held-out evaluation. Comparators: single view, fixed views, random gate matched budget, uncertainty-based selective prior comparator, proposed variant only if meaningful. Report accuracy/error, average forward passes, actual timed latency (if reliable), calibration only if needed, flips and severity; use 3 independent training seeds, same underlying model per paired policy. No claims until measured.
B. Low-label transfer-learning study: frozen head vs last-block fine-tuning with matched budget under prespecified shift; investigate an actual gap, not ordinary fine-tuning comparison. Needs 3–5 verified close sources and meaningful contribution.
C. Calibration transfer between disjoint corruption families: compare pre-specified calibration protocols, confidence reliability and failure modes. Lower compute but substantial existing work, e.g. https://arxiv.org/abs/2507.07780; investigate genuine extension or reject.
Choose one only. A narrow, honest negative result can qualify if it addresses a meaningful question and has evidence. If no candidate clears novelty/feasibility, stop and flag.

## Phase gates
0A: source audit + topic shortlist/closest papers + one recommendation; no code/installs/training. Human approval.
0B: finalize proposal and protocol, document pending rights and venue evidence, and plan actual Kaggle account preflight. Human approval.
1: data pipeline + baseline + small smoke/overfit sanity checks, leakage audit. Human review.
2: method/ablation implementation and tests, separately authorized timed Kaggle pilot and resume check, and measured resource lock before full-run review.
3: actual 3-seed runs, resumable checkpoints, raw result logs; no test-set decisions. Review raw evidence.
4: frozen final evaluation, tables/figures from logs, analysis, LaTeX paper, audit citations and checklist.
5: clean-environment reproduction, tagged commit, team review + rehearsal and mock defense.

December 6 remains an unconfirmed planning date. Use the measured pilot and confirmed course schedule for the full-run decision. Reserve the final quarter for writing and defense. Any protocol revision requires review before official test inference.

## Tool strategy
ChatGPT review + GitHub connector verified private/read/write on Dec 3. Codex local desktop/CLI preferred to inspect RTX 3050 4GB and run smoke tests; user must open/connect repo and approve access. Codex cloud GPU availability NOT assumed. Check actual model picker and usage; recommended GPT-6.2 Sol Medium for routine engineering, High for difficult audit; GPT-6.2 Astra only for unresolved high-risk issues if available; lighter GPT-6 Luna/Terra if available for routine tasks. Sources: https://help.openai.com/en/articles/20001275-chatgpt-work-and-codex and https://help.openai.com/en/articles/20001625-understanding-chatgpt-and-codex-usage-limits. Standard speed, avoid redundant context, no paid upgrades/credits without explicit consent.
Use private Kaggle for timed pilot training, three sequential single-GPU fits, heavy experiments and final inference. Use local CPU for development and unit tests and the RTX 3050 4 GB only for lightweight smoke and sanity checks. Check the actual account, runtime, data route and checkpoint recovery according to the current [compute plan](COMPUTE_PLAN.md).
GitHub + official docs sufficient now. Context7 optional if actual API/version uncertainty arises (https://context7.com/guides/codex-mcp-setup); do not install unnecessary MCPs or ask for tokens in chat. CSV/JSONL experiment logs + Matplotlib; no W&B/DVC/MLflow required. Use notebook/cloud as launcher only, not source of truth.

## Shared project convention (only create after approval)
AGENTS.md, README.md, docs/{requirements,decisions,protocol,progress,team_contributions}.md, configs/, src/, tests/, scripts/, results/ (small verified tables/logs), paper/, local ignored data/raw/, runs/, checkpoints/, .env. Keep existing .gitignore; check secret/large-file exclusions before data work. Main stable, branch task/<id>, small truthful commits, review diff/test evidence, merge after approval. Do not invent teammate commits. Raw logs and metrics provenance required; avoid confidential evaluations in repo. Every task ends with commands actually run, changed files, test outcomes, risks, decisions, and a short defense note. No fabricated results or citations.
