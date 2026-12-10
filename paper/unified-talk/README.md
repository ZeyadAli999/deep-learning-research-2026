# Unified research talk and directed defense

This presentation follows the unified budget-allocation question and the scientifically accepted Task 15 results. V1 distinguishes threshold drift from exact-quota assignment. V2 shows on both backbones that signed benefit loses more useful corrections than it avoids harmful flips on new types. The two studies keep their evaluation populations separate.

- [Projection PDF](presentation.pdf), 12 timed slides and six technical backups
- [Editable Beamer source](talk.tex) and [evidence generator](build_evidence.py)
- [Speaker notes, timing and optional ShiftLab demo](PRESENTER_NOTES.md)
- [52 directed defense questions](DEFENSE_QUESTION_BANK.md)
- [Rendered contact sheet](review-contact-sheet.jpg) and [reviewed Task 15 evidence](TASK15_SNAPSHOT.md)

## Build and verification

From the repository root, ensure the accepted Task 15 commit is available locally. The generator reads pinned primary and secondary Git blobs. It verifies both digests before generating the V2 chart and table macros. The short illustrative allocation demo is explicitly synthetic.

```powershell
git fetch origin codex/task15-v2-locked-evaluation
python paper/unified-talk/build_evidence.py
Set-Location paper/unified-talk
New-Item -ItemType Directory -Force build | Out-Null
$env:SOURCE_DATE_EPOCH = '1796860800'
tectonic --only-cached --keep-logs --keep-intermediates --outdir build talk.tex
pdftoppm -png -scale-to 1280 build/talk.pdf build/talk-page
python verify_build.py
```

The PDF contains 18 widescreen vector pages. All renders were generated. Slides 10–12 and Backup F were visually inspected at 1,280 pixels and the other fourteen slides matched their accepted rendered pixels. The verifier checked all text bounds, plotting, the reviewed result labels, 720 seconds of speaking slots and 52 sequential questions. The Beamer appendix bookmark emitted a harmless translation-token notice. PDF SHA-256 is `110360dcc61c0e68a62f318c5ccbd50da8cb24f50057e5f305e702aaf55b6bb8`.

The proposed rehearsal order is Rewan Mosaad, Zeyad Said and Khaled Mohamed, four minutes each, followed by five minutes of directed defense. The team should confirm speaking roles, personal contribution examples and projector readability through a live rehearsal. When the independently verified official ShiftLab build is available, the statistics view is an optional demonstration. The PDF supplies the complete projection fallback.
