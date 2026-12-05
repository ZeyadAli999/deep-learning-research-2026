# IEEEtran research manuscript

The named manuscript uses the official IEEEtran conference class on US Letter paper. The confirmed author order is Zeyad Said, Rewan Mosaad, and Khaled Mohamed. The course submission date is December 20, 2026, and the internal target is December 18. See the [release manifest](RELEASE.md) and [course checklist](COURSE_COMPLIANCE.md) for the hand-in package and open items. [IEEE Author Center](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/)

## Rebuild

The [repository reproduction entry point](../README.md#reproduce-the-tables-and-figures) has the isolated reporting setup and commands for the tables, training figure and both evaluation figures. The named course PDF and the anonymous preview build directly from the committed LaTeX and figure assets. From `paper/`, set `PATH` to an existing output directory.

```text
tectonic --only-cached --keep-logs --keep-intermediates --outdir PATH main.tex
tectonic --only-cached --keep-logs --keep-intermediates --outdir PATH anonymous.tex
```

Tectonic 0.17.0 was used for the release. On a fresh setup, omit `--only-cached` to let Tectonic fetch TeX resources. The XeTeX build uses TeX Gyre Termes if installed and Times New Roman otherwise. The anonymous switch suppresses the author and affiliation block, contributions and identifying source pins. The source archive includes author names and is limited to the private course channel. Use only the anonymous PDF for private bonus review until a venue-specific version is approved.

- [Compiled manuscript](final-manuscript.pdf)
- [LaTeX source ZIP](ieee-source.zip) and [anonymous preview](anonymous-manuscript.pdf)
- [Build evidence and citation audit](BUILD_EVIDENCE.md)
- [Training evidence](../docs/bootcamp/FULL_TRAINING.md) and [locked evaluation evidence](../docs/bootcamp/LOCKED_EVALUATION.md)
- [Course compliance checklist](COURSE_COMPLIANCE.md)

The frozen aggregate evidence remains the source of the numerical claims. Private data, weights, individual predictions, labels and permission correspondence stay outside Git.
