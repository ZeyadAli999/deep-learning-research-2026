# IEEEtran manuscript

The final course submission is due **December 20, 2026**. The team's internal target is **December 18**. Build the named course paper with the official IEEEtran conference class. The course rules still apply, including eight pages of main text from Introduction through Conclusion, author contributions, AI-use disclosure and the reproducibility checklist. Exact submission hour, route and any instructor-specific overlay remain to be confirmed. [IEEE Author Center](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/) · [IEEE conference starter](https://www.overleaf.com/latex/templates/ieee-conference-template/grfzhhncsfqn)

From this directory, build with `latexmk -pdf main.tex` or use the installed Tectonic compiler with `tectonic main.tex`. The source and bibliography are self-contained given the IEEEtran class and bibliography style. On Overleaf, use the IEEE conference starter as the base and copy in these two files if the team chooses that editor. Do not upload private data or artifacts.

TASK 04 compiled the draft locally with `tectonic --only-cached --keep-logs --outdir <temporary-directory> main.tex`. The draft rendered as three letter-sized pages. BibTeX completed with all cited entries resolved. The PDF was checked locally and is generated from the committed source.

## Evidence to insert

- Table I needs per-seed paired effects, their mean and sample SD, and the adjusted confidence intervals. Keep the per-seed and unadjusted intervals in the supporting analysis.
- Table II needs logical cost, accuracy and both flip directions by condition, plus macro summaries. Calculated fixed policy budgets are already labeled.
- Figures 1 and 2 need locked-run results for signed drift and the exact-cost comparison. Generate them from scored outputs after approval and record the commands. Keep example imagery outside shared outputs unless redistribution terms clear it.
- Complete the runtime, data and code digests, team author and contribution fields, and LLM-use statement with actual evidence. Use the source links below to check the final claims.

## Citation verification

Metadata was checked against primary proceedings, institutional author records, the publisher-hosted accepted manuscript, the original technical report listing and the benchmark deposit. The Son--Kang entry supports first-pass selective TTA from the public abstract. Its full methods remain unverified.

- Shanmugam et al. uses IEEE's registered pages 1194–1203. The CVF open-access proceedings use 1214–1223. [IEEE metadata via Crossref](https://api.crossref.org/works/10.1109/ICCV48922.2021.00125) · [CVF proceedings](https://openaccess.thecvf.com/content/ICCV2021/html/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.html)
- [Son and Kang institutional record](https://scholarx.skku.edu/item/737084bf-b365-4bf4-9669-0f1744614a5f) · [AdapTTA author record](https://iris.polito.it/handle/11583/2947632) · [SA-TTS, CVPR Workshops 2026](https://openaccess.thecvf.com/content/CVPR2026W/Viscale/html/Yang_SA-TTS_Stress-Aware_Test-Time_Scaling_for_Vision_Models_CVPRW_2026_paper.html) · [Mittal et al., publisher metadata via Crossref](https://api.crossref.org/works/10.1038/s41598-026-62059-4)
- [Corruption benchmark, ICLR 2019](https://arxiv.org/abs/1903.12261), [CIFAR-10-C deposit](https://zenodo.org/records/2535967), [CIFAR-10 release and technical report](https://www.cs.toronto.edu/~kriz/cifar.html), [Duplicate audit](https://www.mdpi.com/2313-433X/6/6/41), [ResNet, CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html)
