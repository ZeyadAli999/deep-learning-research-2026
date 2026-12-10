# Unified IEEE manuscript

The named course manuscript joins two prespecified studies through the same question of who receives extra test-time views at a fixed cost. V1 found lower average budget drift with noise calibration, persistent underspending, and two conditions with worse drift. Entropy beat expected random at equal cost and trailed fixed-three descriptively. V2 found that signed-benefit ranking prevented harmful flips and lost more useful corrections. Both adjusted intervals on the 45 new conditions favor entropy. Favorable source-noise effects were descriptive and did not transfer to the new-type stratum.

- [IEEEtran manuscript](unified-manuscript.pdf) and [editable LaTeX](main.tex)
- [Supplement with registered secondary analyses](unified-supplement.pdf) and [editable LaTeX](supplement.tex)
- [Claim-to-evidence matrix](CLAIM_TO_EVIDENCE.md), [build evidence](BUILD.md), and [publication assessment](PUBLICATION_READINESS.md)

## Reproduce

From `paper/unified/`, use Tectonic and Poppler. A fresh cache requires a normal Tectonic build to obtain the standard TeX resources. The artifact uses the existing V1 bibliography and numeric macros through their repository-relative paths.

```powershell
New-Item -ItemType Directory -Force build | Out-Null
$env:SOURCE_DATE_EPOCH = '1796860800'
tectonic --only-cached --keep-logs --keep-intermediates --outdir build main.tex
tectonic --only-cached --keep-logs --keep-intermediates --outdir build supplement.tex
pdfinfo build/main.pdf
pdftoppm -png -scale-to 1280 build/main.pdf build/main-page
pdftoppm -png -scale-to 1280 build/supplement.pdf build/supplement-page
```

The four V2 figures are exact copies of the vector PDFs from the reviewed Task 15 release. Their source names and SHA-256 digests are in the aggregate manifest at `0ada5c2d14ad0813ea61f92aa0d7788be605ffe0`. Use the corresponding `git show <release>:<path>` blob bytes or a `git archive` export to verify the release. The approved V1 release remains available at `65a9cbd48322aab3edf0a50d41a2d05ddf8028cd`. [Task 15 release](https://github.com/ZeyadAli999/deep-learning-research-2026/tree/2c05159d33b3ab3e145774f029dff78375c5b394/docs/v2/evidence/task15/results)

## Course review

| Requirement | Status |
|---|---|
| IEEEtran conference manuscript and length | Six US Letter pages total. Introduction starts on page 1 and conclusion ends on page 5. Counting Limitations, Author Contributions and the AI disclosure conservatively gives six pages, below the eight-page main-text cap. |
| Prespecified hypotheses, statistics and limitations | Four primary estimates with seed effects, sample SDs and both intervals. V1 budget drift and fixed-three result remain visible. V2 adverse effects, corruption shift, ablations, oracle and limits appear in the paper and supplement. |
| Author Contributions and AI use | The named statement uses the team lead's previously confirmed author order, affiliation and roles. Verify additional V2 attribution, final authorship consent and each member's personal evidence before submission. |
| Reproducibility | Includes source, vector assets, PDF builds, figures from pinned aggregate blobs and a claim-to-evidence cross-check. Review the final presentation and dashboard separately. |
| Course logistics | Final due December 20, 2026, internal target December 18. Exact submission hour, route, individual peer evaluations, instructor access and final tag remain human release checks. External venue submission is a separate approval. |
