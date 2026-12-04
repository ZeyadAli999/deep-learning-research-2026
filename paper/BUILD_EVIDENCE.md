# TASK 08 build and verification

The manuscript uses the accepted locked evaluation at `63395981696a6de6d32be57885be682186642e1f`. The checks below use committed aggregate artifacts. [Anchored scientific review](https://github.com/ZeyadAli999/deep-learning-research-2026/pull/7#pullrequestreview-6197871939)

## Numerical checks

- `python scripts/build_paper_tables.py` checked all 90 training-epoch records, validated the earliest maximum-accuracy checkpoint for each seed, and reconciled the 24 seed-by-condition cache records, 360-pass matched chunks, policy accuracies, flip identities and both paired point effects. It generated the manuscript's macros and four tables from the frozen evidence. [Training evidence](../docs/bootcamp/FULL_TRAINING.md) · [Evaluation evidence](../docs/bootcamp/LOCKED_EVALUATION.md)
- The regenerated values reproduce the mean absolute drift reduction of 0.3844 passes per image and the matched-cost gain of 0.6389 percentage points. The printed adjusted intervals come from the frozen bootstrap result and are [0.2952, 0.4847] and [0.5503, 0.7292], respectively. The audit also checked that noise calibration worsened absolute drift for defocus blur at severity 2 and pixelation at severity 2, and that fixed three had higher descriptive accuracy than entropy ranking at the same logical cost. [Locked statistical output](results/task07/analysis.json)
- `python scripts/report_evaluation.py --scored paper/results/task07/analysis.json --output PATH` regenerated nine CSVs byte-for-byte in a temporary directory. The two regenerated vector PDFs matched the rendered pixels of the committed figure assets. [Paired effects](results/task07/paired-effects.pdf) · [Policy diagnostics](results/task07/policy-diagnostics.pdf)

## Release build

From `paper/`, the release used Tectonic `0.17.0+20260731` and the IEEEtran conference class `2015/08/26 V1.8b` with the IEEEtran BibTeX style. `PATH` below is an existing output directory. [IEEE template and authoring tools](https://conferences.ieeeauthorcenter.ieee.org/write-your-paper/authoring-tools-and-templates/)

```powershell
$env:SOURCE_DATE_EPOCH = '1796428800'
tectonic --only-cached --keep-logs --keep-intermediates --outdir PATH main.tex
pdftoppm -png -scale-to 980 PATH/main.pdf PATH/review
```

- The compiled PDF has five US Letter pages at 612 × 792 points. The Introduction starts on page 1 and the Conclusion ends on page 4. Page 5 contains the Limitations, Author Contributions, AI-Use Disclosure, References and Reproducibility Checklist. All five pages were visually checked for text and equation layout, table alignment, figure labels and overflow. The vector figures appear on pages 3 and 4.
- The TeX run exited successfully with ten bibliography entries, resolved references, no overfull boxes and one underfull vertical-box notice. The Windows build reported a Fontconfig diagnostic and absolute font-path notices. PDF inspection confirmed embedded fonts, Times New Roman body text, text blocks within the page bounds and vector figures with zero raster image objects. The build can use a different Times-compatible font on other hosts.
- A second build reproduced the PDF byte-for-byte on the same host. SHA-256 of [the released PDF](final-manuscript.pdf) is `d1a71e70946c106b92b49e81e93860487adb1bc77368b62227ebe0250c8f114b`.

## Primary-source citation audit

| Item | Verification |
|---|---|
| Shanmugam et al., ICCV 2021 | The accepted paper supports aggregation and prediction reversals. The bibliography uses the IEEE-registered pagination, which differs from the CVF PDF pagination. [CVF paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Shanmugam_Better_Aggregation_in_Test-Time_Augmentation_ICCV_2021_paper.pdf) · [Publisher-deposited metadata](https://api.crossref.org/works/10.1109/ICCV48922.2021.00125) |
| Son and Kang, 2023 | Uncertainty gating is supported by the accessible publication abstract. The manuscript makes no claim about details beyond that abstract. [Institutional record](https://scholarx.skku.edu/item/737084bf-b365-4bf4-9669-0f1744614a5f) · [Publisher DOI](https://doi.org/10.1016/j.ins.2023.119148) |
| Mocerino et al., 2021 | The accepted manuscript supports input-dependent pass counts. [Author repository](https://iris.polito.it/handle/11583/2947632) · [Publisher DOI](https://doi.org/10.1109/VLSI-SoC53125.2021.9606980) |
| Yang, CVPR Workshops 2026 | The proceedings record verifies the cited paper. Table 2 documents different realized pass counts for SA-TTS and fixed TTA on CIFAR-100-C with DeiT-S/16. [CVF proceedings](https://openaccess.thecvf.com/content/CVPR2026W/Viscale/html/Yang_SA-TTS_Stress-Aware_Test-Time_Scaling_for_Vision_Models_CVPRW_2026_paper.html) · [Table 2](https://openaccess.thecvf.com/content/CVPR2026W/Viscale/papers/Yang_SA-TTS_Stress-Aware_Test-Time_Scaling_for_Vision_Models_CVPRW_2026_paper.pdf#page=7) |
| Mittal et al., 2026 | The publisher article supports the description of sequential augmentation decisions learned by reinforcement learning. [Scientific Reports article](https://www.nature.com/articles/s41598-026-62059-4) |
| Hendrycks and Dietterich, ICLR 2019 | The author preprint describes the corruption benchmark. [Author preprint](https://arxiv.org/abs/1903.12261) |
| Hendrycks, CIFAR-10-C and CIFAR-10-P | The author deposit verifies the dataset identifier, version and declared CC BY 4.0 license. [Zenodo record](https://zenodo.org/records/2535967) |
| Krizhevsky, 2009 | The Toronto sources verify the reference title, corpus provenance and original train/test partition. [Technical report](https://cave.cs.toronto.edu/kriz/learning-features-2009-TR.pdf#page=1) · [Dataset page](https://www.cs.toronto.edu/~kriz/cifar.html) |
| Barz and Denzler, 2020 | The paper describes the near-duplicate analysis and the authors provide the metadata used for screening. [Journal article](https://www.mdpi.com/2313-433X/6/6/41) · [Author metadata](https://github.com/cvjena/cifair/tree/master/meta) |
| He et al., CVPR 2016 | The author preprint specifies the CIFAR architecture and option-A shortcuts. [Author preprint](https://arxiv.org/pdf/1512.03385) · [Publisher DOI](https://doi.org/10.1109/CVPR.2016.90) |
