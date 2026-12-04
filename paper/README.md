# IEEEtran research manuscript

The named manuscript uses the official IEEEtran conference class on US Letter paper. The confirmed author order is Zeyad Said, Rewan Mosaad, and Khaled Mohamed. The applicable course submission date is December 20, 2026, and the internal target is December 18. See the [course checklist](COURSE_COMPLIANCE.md) for the remaining submission items. [IEEE Author Center](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/)

## Rebuild

From the repository root, regenerate the printed numbers and tables:

```text
python scripts/build_paper_tables.py
python scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output paper/results/task07
```

The plot command uses Matplotlib 3.10.9 and reads aggregate counts only. From `paper/`, run `tectonic --only-cached --keep-logs --keep-intermediates --outdir PATH main.tex` with an existing output directory. Tectonic 0.17.0 was used for the release. On a fresh setup, omit `--only-cached` to let Tectonic fetch its TeX resources. The XeTeX build uses TeX Gyre Termes if installed and Times New Roman otherwise. The course archive contains `main.tex`, `results-tables.tex`, `references.bib`, and the two vector figures under `results/task07/`. The manuscript can build directly from the committed generated table and figures. The generator and aggregate files let reviewers verify and regenerate them.

- [Compiled manuscript](final-manuscript.pdf)
- [Build evidence and citation audit](BUILD_EVIDENCE.md)
- [Training evidence](../docs/bootcamp/FULL_TRAINING.md) and [locked evaluation evidence](../docs/bootcamp/LOCKED_EVALUATION.md)
- [Course compliance checklist](COURSE_COMPLIANCE.md)

The frozen aggregate evidence remains the source of the numerical claims. Private data, weights, individual predictions, labels and permission correspondence stay outside Git.
