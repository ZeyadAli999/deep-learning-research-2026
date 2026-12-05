# Course release candidate

The named IEEEtran PDF and source are the course hand-in artifacts. The paired-effects and policy-diagnostics vector PDFs are included in the source archive. The [training vector figure](results/task06/training-curves.pdf), numerical evidence and checked reproduction commands remain in the repository. [Reproduction entry point](../README.md) · [Course checklist](COURSE_COMPLIANCE.md)

| Artifact | Purpose |
| --- | --- |
| [Named PDF](final-manuscript.pdf) | Course grading copy with confirmed author order, affiliation and CRediT-mapped contributions |
| [LaTeX source ZIP](ieee-source.zip) | Standalone named course source, bibliography, generated tables, vector assets and build instructions. The archive also includes the anonymous build switch, so it is confidential. |
| [Anonymous PDF](anonymous-manuscript.pdf) | Instructor's private bonus review copy. Apply the selected venue's template, disclosures and anonymity rules before any authorized external submission. |
| [Build evidence](BUILD_EVIDENCE.md) | Numerical and bibliography checks, aggregate reproduction and PDF verification |

## Repository and tag plan

The private course code is in [ZeyadAli999/deep-learning-research-2026](https://github.com/ZeyadAli999/deep-learning-research-2026). The immutable science base is `63395981696a6de6d32be57885be682186642e1f`. Use the reviewed release PR head SHA as the candidate commit reference. After final approval, copy the exact SHA from the approved PR into the hand-in record and tag that commit. Proposed tag `aie332-final-2026`. No tag has been created or pushed.

```powershell
$commit = 'REVIEWED_FULL_SHA'
git show --no-patch $commit
git tag -a aie332-final-2026 $commit -m 'AIE332 final course submission'
git rev-parse 'aie332-final-2026^{}'
git push origin refs/tags/aie332-final-2026
```

For sign-off, verify the tag resolves to the approved full SHA and the instructor can open the corresponding private GitHub commit from their account. Check the instructor account's repository permission once its handle is confirmed. Visibility was verified as private. Instructor access, any course-specific IEEEtran overlay, exact submission hour and route, and the bonus cutoff need course or team confirmation. Hand in the named PDF, source ZIP, private repository link and exact tagged commit by the confirmed deadline. Peer evaluations go separately through the course route.
