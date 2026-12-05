# AIE332 presentation and defense

Prepared from the accepted technical release at `65a9cbd48322aab3edf0a50d41a2d05ddf8028cd`. The presentation uses Beamer, the format recommended in the course guide. It uses original editable TikZ diagrams, slide-scale plots generated from locked aggregate results, and the accepted vector figures on backup slides.

- [Projection PDF](presentation.pdf) has 12 timed slides and four untimed backup slides.
- [Presenter PDF](presenter-notes.pdf) pairs each slide with its speaker cues, source and exact time slot. Use this copy for rehearsal and the projection PDF during the talk.
- [Defense question bank](DEFENSE_QUESTION_BANK.md) has 45 questions with model answers and a five-minute directed rehearsal.

## Run of show

| Time | Presenter | Slides |
| --- | --- | --- |
| 0:00–3:30 | Rewan Mosaad | 1–4. Research question, selective TTA, two hypotheses, and relevant prior work. |
| 3:30–7:30 | Zeyad Said | 5–8. Train/validation/test isolation, threshold transfer, matched-cost accounting, and the sealed evaluation. |
| 7:30–12:00 | Khaled Mohamed | 9–12. Both adjusted intervals, fixed-three comparison, prediction flips and limitations. |
| After 12:00 | All three | Directed Q&A. Use backup slides 13–16 as needed. |

The time slots allocate the full 12 minutes. Rehearse the transitions and pauses aloud. The source has the three contributions as confirmed in the accepted manuscript. Each presenter should confirm their personal defense examples against actual work records.

## Rebuild and verify

From the repository root, regenerate the editable plot values from the frozen TASK 07 CSVs. Then build both variants from `paper/talk`. The existing Tectonic 0.17 installation was used for verification. The first Beamer build may fetch standard TeX resources.

```powershell
python paper/talk/build_figures.py
Set-Location paper/talk
$env:SOURCE_DATE_EPOCH = '1796428800'
tectonic --only-cached --outdir . talk.tex
tectonic --only-cached --outdir . presenter.tex
```

Drop `--only-cached` if the TeX packages are missing locally. The build outputs are `talk.pdf` and `presenter.pdf`. The checked-in copies are named for projection and rehearsal. The primary plots read `condition-summary.csv`, `policy-macro.csv` and `paired-effects.csv`. The appendix uses the accepted TASK 06 and TASK 07 vector figures directly. No study outcomes were recomputed from private images, labels, or predictions. [Training evidence](../../docs/bootcamp/FULL_TRAINING.md) · [Locked evaluation](../../docs/bootcamp/LOCKED_EVALUATION.md) · [Accepted manuscript](../final-manuscript.pdf)

## Verification

Both PDF builds succeeded without overfull or underfull boxes. The projection slides were rendered and inspected, and the same 16 slides render identically in the presenter copy. All 16 note pages, the contiguous 720-second timing allocation, the three presenter names, the plotted result labels, and the 45 sequential defense questions were checked. The timing is an allocation for rehearsal and has yet to be measured in a live team run.
