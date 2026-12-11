# PhysioDiff-Stroke: code, out-of-fold predictions, results and figures

Reproducibility package for the manuscript *PhysioDiff-Stroke: Physiology-Guided Diffusion Augmentation with Dual-View Fusion for Stroke-Status Classification under Cross-Validation with Training-Only Augmentation* (Ibrahim and El-Ghaish; submitted to Frontiers in Medicine).

* GitHub: [GITHUB_URL]
* Zenodo archive (DOI): [ZENODO_DOI]

## What is in this package

| Folder | Content |
|---|---|
| `code/` | Every script used for the experiments, tables and figures reported in the manuscript and the Supplementary Material |
| `results/` | Raw outputs of the experiments: out-of-fold predictions of all methods (DF-1, NHANES, DF-2), the tuned reference ensemble, saved diffusion/fusion arrays, JSON result files, logs |
| `tables/` | `All_classification_metrics.csv` (every method on every dataset) and `net_benefit_all_methods.csv` (decision-curve net benefit) |
| `figures/` | Every figure produced by the code (PNG, 300 dpi) for the three datasets |
| `data/` | `NHANES.csv` (analysis file), checksums of all three data files and where to obtain them |

## Datasets

| Name | Records | Strokes | Source |
|---|---|---|---|
| DF-1 | 43,400 | 783 (1.80%) | Kaggle stroke-prediction data; Mendeley Data DOI 10.17632/x8ygrw87jw.1 |
| NHANES 2021-2023 | 6,053 adults | 280 (4.63%) | National Center for Health Statistics (August 2021-August 2023 cycle) |
| DF-2 | 4,981 | 248 (4.98%) | Public Kaggle stroke dataset (provenance not documented; reported only in the Supplementary Material) |

`data/checksums.md5` lists the MD5 sums of the exact files analysed, so that anybody can confirm that the files they download are identical. DF-1 and DF-2 are not redistributed here because their licence terms are not stated by the original sources; put `DF1.csv` and `DF2.csv` in `data/` to run the scripts.

## Environment

Python 3.13, CPU only (the reported runs used two CPU cores and no GPU). Versions are pinned in `requirements.txt`.

```
pip install -r requirements.txt
```

## Protocol (identical for every method)

Stratified 10-fold outer cross-validation (seed 42). Resampling, diffusion training, feature scaling, hyperparameter selection, decision thresholds and recalibration use only the outer training fold (an 80/20 stratified inner split inside it). The outer test folds keep the original class prevalence. Details are in Section 4 and Table 3 of the manuscript. The only exceptions, which are listed as limitations in the manuscript, are the 80%-sensitivity screening thresholds and the post-hoc recalibration, which are cross-fitted on the out-of-fold predictions of the other nine folds.

## Reproducing the results

Run everything from `results/` with the data in `../data/`. Every script takes the data file, an output name, a comma-separated fold list and the number of epochs (1000 in all reported runs).

```
cd results
F=1,2,3,4,5,6,7,8,9,10

# 1. main experiment: 15 methods, out-of-fold predictions (PhysioDiff-Stroke and 14 comparators)
python ../code/run_df1.py     ../data/DF1.csv     oof_predictions_df1.csv $F 1000
python ../code/run_generic.py ../data/NHANES.csv  oof_nhanes.csv          $F 1000 NHANES
python ../code/run_generic.py ../data/DF2.csv     oof_df2.csv             $F 1000 DF-2

# 2. tuned reference ensemble (inner five-fold tuning only)
python ../code/best_effort.py ../data/DF1.csv     DF-1   be_df1.csv
python ../code/best_effort.py ../data/NHANES.csv  NHANES be_nh.csv
python ../code/best_effort.py ../data/DF2.csv     DF-2   be_df2.csv

# 3. saved diffusion / fusion arrays (uncertainty, synthetic quality, ablation, training curves)
python ../code/run_physio_save.py ../data/DF1.csv    sv_df1 $F 1000 DF-1
python ../code/run_physio_save.py ../data/NHANES.csv sv_nh  $F 1000 NHANES
python ../code/run_physio_save.py ../data/DF2.csv    sv_df2 $F 1000 DF-2

# 4. likelihood-ratio generative score and generation-ratio experiments (DF-1 and NHANES)
python ../code/run_lr.py    ../data/DF1.csv    lr_df1 $F 1000 DF-1
python ../code/run_lr.py    ../data/NHANES.csv lr_nh  $F 1000 NHANES
python ../code/run_ratio.py ../data/DF1.csv    rt_df1 $F 1000 DF-1
python ../code/run_ratio.py ../data/NHANES.csv rt_nh  $F 1000 NHANES

# 5. tables and statistics from the saved predictions (a few seconds)
python ../code/compute_tables.py          # results.json (all tables, paired tests, decision curves)
python ../code/analysis2.py               # results2.json (uncertainty, ablation, synthetic quality)
python ../code/lr_analysis.py             # lr_results.json
python ../code/ratio_analysis.py          # ratio_results.json
python ../code/recal.py                   # recal_results.json (Platt / isotonic)
python ../code/net_benefit.py             # net_benefit_all_methods.csv
python ../code/export_metrics_table.py    # All_classification_metrics.csv
PHYSIO_DATA=../data python ../code/shap_global.py   # shap.json

# 6. figures
mkdir -p figs
python ../code/make_figs.py  figs DF-1,NHANES
python ../code/make_figs.py  figs DF-2 _df2
python ../code/make_figs2.py figs DF-1,NHANES
python ../code/make_figs2.py figs DF-2 _df2
```

Step 5 and 6 need only the files already in `results/` and take about one minute. The runs in steps 1-4 take roughly 7 minutes per fold for PhysioDiff-Stroke on DF-1 (see `results/logs/`).

## Verification performed on this package

* Re-running step 5 on the stored predictions reproduces `results.json`, `results2.json`, `lr_results.json`, `ratio_results.json` and `recal_results.json` byte for byte.
* Re-running step 6 reproduces all 18 figures pixel for pixel.
* `All_classification_metrics.csv` reproduces the values reported in the manuscript tables.
* A one-fold, 20-epoch run of `run_generic.py` on NHANES completed and wrote predictions for all 16 method variants.
* Stochastic training (diffusion, XGBoost threads) can change results in the last decimal when step 1-4 are re-run on different hardware; the stored predictions are the reference.

## Notes

* `run_df1.py` produced the DF-1 predictions and `run_generic.py` is its dataset-generic version used for NHANES and DF-2. `run_physio_save.py`, `run_lr.py` and `run_ratio.py` share the same code base and differ only in what they save.
* The schematic of the framework (Figure 1 of the manuscript) is a drawing and is not produced by this code.
* The script that converted the raw NHANES files into `data/NHANES.csv` is not part of this package.

## Licence and citation

Code: MIT licence (see `LICENSE`). Please cite the manuscript and the Zenodo archive (see `CITATION.cff`).

## Note for the GitHub copy

To keep the repository small, the large prediction files in `results/` are stored gzip-compressed (`*.csv.gz`). Run `gunzip results/*.csv.gz` before executing steps 5-6 above. The complete, uncompressed package is archived on Zenodo ([ZENODO_DOI]).
