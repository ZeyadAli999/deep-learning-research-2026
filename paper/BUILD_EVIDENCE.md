# Course release build and verification

The manuscript uses the accepted locked evaluation at `63395981696a6de6d32be57885be682186642e1f`. The checks below use committed aggregate artifacts. [Scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/7#pullrequestreview-6197871939) · [Release review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/8#pullrequestreview-6198046752)

## Numerical checks

- `python scripts/build_paper_tables.py` checked all 90 training-epoch records, validated the earliest maximum-accuracy checkpoint for each seed, and reconciled the 24 seed-by-condition cache records, 360-pass matched chunks, policy accuracies, flip identities and both paired point effects. It generated the manuscript's macros and four tables from the frozen evidence. [Training evidence](../docs/bootcamp/FULL_TRAINING.md) · [Evaluation evidence](../docs/bootcamp/LOCKED_EVALUATION.md)
- The regenerated values reproduce the mean absolute drift reduction of 0.3844 passes per image and the matched-cost gain of 0.6389 percentage points. The printed adjusted intervals come from the frozen bootstrap result and are [0.2952, 0.4847] and [0.5503, 0.7292], respectively. The audit also checked that noise calibration worsened absolute drift for defocus blur at severity 2 and pixelation at severity 2, and that fixed three had higher descriptive accuracy than entropy ranking at the same logical cost. [Locked statistical output](results/task07/analysis.json)
- The three [repository reproduction commands](../README.md#reproduce-the-tables-and-figures) passed on Windows using Python 3.12.7 in a new virtual environment with NumPy 2.4.4, Matplotlib 3.10.9 and a fresh Matplotlib config directory. `pip check` passed. Isolated Python (`-I`) reproduced the committed manuscript table macros and nine evaluation CSVs byte-for-byte. All three vector PDFs matched the rendered pixels of the committed assets. Training curves used only `epochs.csv` and `summary.json`. [Training curves](results/task06/training-curves.pdf) · [Paired effects](results/task07/paired-effects.pdf) · [Policy diagnostics](results/task07/policy-diagnostics.pdf)

## Release build

From `paper/`, the release used Tectonic `0.17.0+20260731` and the IEEEtran conference class `2015/08/26 V1.8b` with the IEEEtran BibTeX style. `PATH` below is an existing output directory. [IEEE template and authoring tools](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/)

```powershell
$env:SOURCE_DATE_EPOCH = '1796428800'
tectonic --only-cached --keep-logs --keep-intermediates --outdir PATH main.tex
tectonic --only-cached --keep-logs --keep-intermediates --outdir PATH anonymous.tex
pdftoppm -png -scale-to 900 PATH/main.pdf PATH/main
pdftoppm -png -scale-to 900 PATH/anonymous.pdf PATH/anonymous
```

- Each compiled PDF has five US Letter pages at 612 × 792 points. The Introduction starts on page 1 and the Conclusion ends on page 4. The vector figures appear on pages 3 and 4. All ten pages were visually checked for text and equation layout, table alignment, figure labels and overflow. The named version retains the confirmed affiliation and contribution descriptions. The anonymous version omits names, affiliation, author contributions and identifying commit pins from its body, and has blank author metadata.
- Both TeX runs resolved eleven bibliography entries and had no overfull boxes. The anonymous build recorded one underfull vertical-box notice. The Windows build reported a Fontconfig diagnostic and absolute font-path notices. PDF inspection confirmed embedded fonts, Times New Roman body text, text blocks within page bounds and vector graphics with zero raster image objects. The build can use a different Times-compatible font on other hosts.
- Extracting the source ZIP into a separate directory and compiling both variants reproduced the corresponding PDF bytes on the same host. The ZIP passed an integrity check and contained only the two TeX entry points, generated tables, bibliography, two vector graphics and build instructions.

| Release file | SHA-256 |
| --- | --- |
| [Named PDF](final-manuscript.pdf) | `cc60346f402baedc0077cecfeda2b064afe2a88f1940b69e9f5ab548774112f1` |
| [Anonymous PDF](anonymous-manuscript.pdf) | `1ff4d1b33c9407c738ca57bbcca7475f8c259bee231c8cbd598b11c0479502bb` |
| [Source ZIP](ieee-source.zip) | `878c3cd65656ba6c1f4f2407862b501bfd8d82460176b72a4d3cda2c224af457` |

## Primary-source citation audit

| Item | Verification |
|---|---|
| Shanmugam et al., ICCV 2021 | The accepted paper supports aggregation and prediction reversals. The bibliography uses the IEEE-registered pagination, which differs from the CVF PDF pagination. [CVF paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf) · [Publisher-deposited metadata](https://api.crossref.org/works/10.1109/ICCV48922.2021.00125) |
| Son and Kang, 2023 | Uncertainty gating is supported by the accessible publication abstract. The manuscript makes no claim about details beyond that abstract. [Institutional record](https://scholarx.skku.edu/item/737084bf-b365-4bf4-9669-0f1744614a5f) · [Publisher DOI](https://doi.org/10.1016/j.ins.2023.119148) |
| Mocerino et al., 2021 | The accepted manuscript supports input-dependent pass counts. [Author repository](https://iris.polito.it/handle/11583/2947632) · [Publisher DOI](https://doi.org/10.1109/VLSI-SoC53125.2021.9606980) |
| Yang, CVPR Workshops 2026 | The proceedings record verifies the cited paper. Table 2 documents different realized pass counts for SA-TTS and fixed TTA on CIFAR-100-C with DeiT-S/16. [CVF proceedings](https://openaccess.thecvf.com/content/CVPR2026W/Viscale/html/Yang_SA-TTS_Stress-Aware_Test-Time_Scaling_for_Vision_Models_CVPRW_2026_paper.html) · [Table 2](https://openaccess.thecvf.com/content/CVPR2026W/Viscale/papers/Yang_SA-TTS_Stress-Aware_Test-Time_Scaling_for_Vision_Models_CVPRW_2026_paper.pdf#page=7) |
| Yang, Understanding the Limits, 2026 | The CVF proceedings verify authorship and pages 11450–11456. The method and experiments describe zero-shot CLIP on CIFAR-10, prompt and augmentation paths, and entropy-based adaptive stopping. The manuscript cites the overlap and limits its claim to locked calibration transfer and exactly matched rank-versus-random allocation under corruption. [CVF proceedings](https://openaccess.thecvf.com/content/CVPR2026W/Viscale/html/Yang_Understanding_the_Limits_of_Vision_Test-Time_Scaling_Path_Redundancy_Instance_CVPRW_2026_paper.html) · [Author manuscript](https://openreview.net/pdf/4a94ca15b682f07692ea881e3036be2a142ead5c.pdf) |
| Mittal et al., 2026 | The publisher article supports the description of sequential augmentation decisions learned by reinforcement learning. [Scientific Reports article](https://www.nature.com/articles/s41598-026-62059-4) |
| Hendrycks and Dietterich, ICLR 2019 | The author preprint describes the corruption benchmark. [Author preprint](https://arxiv.org/abs/1903.12261) |
| Hendrycks, CIFAR-10-C and CIFAR-10-P | The author deposit verifies the dataset identifier, version and declared CC BY 4.0 license. [Zenodo record](https://zenodo.org/records/2535967) |
| Krizhevsky, 2009 | The Toronto sources verify the reference title, corpus provenance and original train/test partition. [Technical report](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf#page=1) · [Dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Barz and Denzler, 2020 | The paper describes the near-duplicate analysis and the authors provide the metadata used for screening. [Journal article](https://www.mdpi.com/2313-433X/6/6/41) · [Author metadata](https://github.com/cvjena/cifair/tree/master/meta) |
| He et al., CVPR 2016 | The author preprint specifies the CIFAR architecture and option-A shortcuts. [Author preprint](https://arxiv.org/pdf/1512.03385) · [Publisher DOI](https://doi.org/10.1109/CVPR.2016.90) |
