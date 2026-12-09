# Unified research talk and defense

This rehearsal package follows the conditionally accepted [unified manuscript](../unified/main.tex) at commit `9ef4e2a3e67e93f483c6ab10ce1850346ef02d6b`. It retains the 12-minute talk and five-minute directed defense format from Task 10, with new figures and a three-part narrative built around the shared budget question. The ShiftLab teal and violet palette distinguishes uncertainty and signed-benefit examples. Inference results stay within their own test populations.

- [Projection and offline preview](presentation.pdf), 12 main slides plus six technical backups.
- [Editable Beamer/TikZ source](talk.tex) and [V1 evidence generator](build_evidence.py).
- [Speaker notes, slide rationales, rehearsal timing, and ShiftLab fallback](PRESENTER_NOTES.md).
- [50 directed defense questions and answers](DEFENSE_QUESTION_BANK.md).
- [Rendered contact sheet](review-contact-sheet.jpg) and [read-only Task 15 snapshot](TASK15_SNAPSHOT.md).

## Course compliance

| Requirement | Status |
|---|---|
| 12-minute research presentation | Twelve contiguous time slots total 720 seconds, split evenly across the three proposed presenters. The split is a rehearsal allocation. |
| Five-minute directed Q&A | The rehearsal script totals five minutes and includes questions for each presenter. Six untimed backup slides cover quotas, inference, prior work, reproducibility and interpretation. |
| Every member presents | Proposed ownership is Rewan Mosaad for problem and V1 design, Zeyad Said for evidence and predictor, Khaled Mohamed for evaluation and conclusions. Actual owners and personal-contribution examples require human confirmation. |
| Accurate evidence and reproducibility | The numeric exhibit values regenerate from accepted aggregate CSVs. The slides carry source labels. Both V2 effect rows remain pending. |
| AI disclosure and author contributions | Backup E points to the manuscript's disclosure. The accepted course author order is retained. The team verifies actual V2 contributions before final delivery. |
| Readability and practical delivery | The 16:9 PDF can be used offline, and the notes include a 25-second local ShiftLab demo and an equal-time fallback. The team still needs to rehearse with the actual projector. |

The course guide recommends Beamer and permits other slide tools. Sources are the [course summary](../../docs/course/requirements_summary.md) and [instructor guidelines](../../docs/course/project_guidelines_extracted.md). Task 10's V1 source remains on its original branch.

## Build and visual verification

From the repository root, regenerate evidence from the tracked Task 07 aggregate CSVs. Tectonic and Poppler are used for the PDF, with PyMuPDF used by the read-only verifier.

```powershell
python paper/unified-talk/build_evidence.py
Set-Location paper/unified-talk
New-Item -ItemType Directory -Force build | Out-Null
$env:SOURCE_DATE_EPOCH = '1796860800'
tectonic --only-cached --keep-logs --outdir build talk.tex
pdftoppm -png -scale-to 1250 build/talk.pdf build/slide
python verify_build.py
```

On a fresh cache, run Tectonic once without `--only-cached` to retrieve standard TeX resources. The final cached build passed, with no logged overflow, undefined references, underfull boxes or missing characters. All 18 slides were rendered and inspected at a 1,250-pixel long edge. The first pass showed a crowded source line on slide 9, and the revised slide and backup budget table were reviewed after shortening the callouts. The verifier checked text bounds, aspect ratio, vector-only graphics, V1 chart labels, both pending V2 rows, the 720-second schedule and all 50 sequential questions. The delivered projection PDF SHA-256 is `53897cb32b4e6ff0268bd7c23a225ad1a00fa52c67d21b91621a86f48d46a99d`.

## Result integration and limitations

After the reviewed steward release, replace the pending architecture rows on slide 11 with the separate registered point effects, seed SDs, and both intervals. Keep the per-seed estimates on a technical backup if needed. Reconcile main slide 12 and the associated notes with both outcomes, including negative and mixed findings. Verify the scope of all 45 conditions and the three-pass budget before copying any value from Task 15. The deck is prepared for rehearsal and review. Its time allocations remain untested in a live team run.

For the **next manuscript revision**, record these five items:

1. Disclose V1's FP32 view aggregation versus V2's FP32 stored probabilities and FP64 identity-feature and prefix replay. Compare within each study and avoid treatment claims from cross-study macro averages.
2. Discuss effect magnitude and compatible values separately from adjusted interval decisions. The proposed 0.20 pp practical threshold serves publication triage only.
3. Confirm each human contribution from actual work and Git records. Speaking assignments do not determine authorship or roles.
4. Preserve room for adverse corruption conditions, matched fixed-prefix results, helpful and harmful flips, and both ablations. Put full tables and diagnostic figures in the supplement.
5. Resolve remaining typography warnings and visually inspect all final PDF pages after inserting the official figures. Recount the main-text limit and obtain independent scientific and editorial review.
