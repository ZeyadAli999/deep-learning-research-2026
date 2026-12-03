# TASK 00 — Research decision gate (NO IMPLEMENTATION)
Recommended: GPT-6.2 Sol, High (if available), Standard speed. Escalate to GPT-6.2 Astra only if a critical ambiguity/novelty conflict cannot be resolved. If access differs, use available Sol model High. Do not purchase credits.

## Objective
Independently verify the course requirements and choose the most defensible, compute-feasible research question for the team's approval. No software implementation yet.

## Context
Read AGENTS.md, docs/bootcamp/MASTER_PLAN.md (current Phase 0), README.md, and all four docs/course/*_extracted.md. If original PDFs are accessible locally, cross-check exact page formatting. Course is AIE332; research-paper project separate from ModernTCN lab. RTX 3050 4GB. Conditional deadline Dec 6 (NOT official); scope for short time until confirmed.

## Scope
- Verify mandatory deliverables and scoring against actual course extracts, citing document + page/section; flag conflicts rather than resolve by invention.
- Audit the candidate A in MASTER_PLAN: confidence-gated augmentation already exists. Seek precise closest prior work (3–5 primary publications, including 2023 selective TTA and relevant recent work); verify what differs and whether a cross-corruption threshold transfer or budget-matched evaluation is a defensible extension. Consider B and C only as alternatives; give each a fair, brief assessment with checked sources.
- Recommend ONE topic or reject all. Define a narrow RQ/hypothesis, independent proposed contribution, strongest relevant baselines, candidate data/license/split plan, metrics, validation-only tuning and matched budgets, 3 seeds, minimum ablations and error analysis, and compute risk. No novelty assertion without evidence. Distinguish facts from proposals.
- Identify venue type and possible target/fallback only if their current official call, deadline and policies can be verified. Actual submission is optional; no submission actions.
- Specify the smallest viable experiment and stop/go condition for a pilot, not runtime claims. Treat all estimates as estimates.

## Constraints
No code, no model training, no installs, no dataset downloads, no paid services, no new MCP, no external submission. Do not modify/delete existing project files or main. No test-set tuning, no invented references/results. If web access unavailable, mark literature as unverified and stop before approving novelty. Keep scope narrow enough for the possible Dec 6 deadline; no UI or optional heavy features. Use no coursework previously submitted for credit.

## Acceptance criteria / definition of done
A concise evidence-based report mapping mandatory requirements to deliverables; verified closest sources with URLs and specific differences; decision matrix comparing three research options with originality/compute/time risks; one proposed design with preplanned leakage prevention and 3-seed fair comparison; list missing inputs and exactly one explicit approval decision. If evidence insufficient, state NO-GO and why.

## Expected output
Create only docs/bootcamp/research_gate_report.md on a feature branch based on the bootcamp planning branch. Include citations/links and a source verification status. Return summary, path, diff/commit (if committed), assumptions, blockers, and a short plain-language scientific defense explanation. Do not merge. STOP for human review before Task 01.
