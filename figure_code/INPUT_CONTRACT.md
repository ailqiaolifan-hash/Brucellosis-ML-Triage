# Updated manuscript figure contract

The renderers create all six main and eight supplementary figures in R grid/Cairo. They keep the previous submitted-template panel geometry, figure dimensions, colors and labels, replacing the data with this run. They add no title, caption, watermark or in-figure audit text.

## Source files

The project directory is an explicit argument. The current adapter uses:

- `ten_model_verified/audit.json`, `ranking.csv`, `fold_metrics.csv`, `ten_model_oof.csv`.
- `formal/analysis/selection/full/locked_primary.json` and `greedy_incremental_auc.csv`.
- `formal/analysis/final/row_level_predictions.csv` and `primary_metrics.csv`.
- `formal/analysis/final/cross_fitted_shap_long.csv`, `cross_fitted_shap_ranking.csv`, `cross_fitted_shap_metadata.json`.
- `formal/analysis/final/validation_shap_long.csv`, `validation_shap_ranking.csv`, `shap_metadata.json`.
- `formal/analysis/final/calibration_points.csv`, `calibration_summary.csv`, `dca_coordinates.csv`.
- `formal/analysis/final/bootstrap_development_oof.csv`, `bootstrap_validation.csv`, `bootstrap_calibration_development_oof.csv`, `bootstrap_calibration_validation.csv`.
- `formal/analysis/final/baseline_metrics.csv`, `baseline_validation_predictions.csv`.
- `formal/analysis/final/subgroup_metrics.csv`, `prevalence_scenarios.csv`.
- `formal/analysis/final/feature_correlations_spearman_validation.csv`.
- `formal/analysis/descriptive/missingness_before_imputation.csv`.
- `formal/analysis/final/ablation_metrics.csv`, `ablation_validation_predictions.csv`, and the paired summary described below.
- The complete-case summary and predictions described below.

## Required supplementary analysis outputs

These files are required before the all-figure build. The plotting scripts do not fit or resample a model to replace absent results.

### `formal/analysis/final/complete_case_metrics.csv`

One row each for the locked primary on the complete-case validation subset and the complete-case refit. Required columns are `model,threshold,n,cases,controls,tn,fp,fn,tp,roc_auc,pr_auc,sensitivity` and the existing `*_lo,*_hi` columns for the displayed metrics. All rows must correspond to exactly the records in the prediction table.

Recognized display identifiers include `same_locked_model_complete_subset` → “Locked primary” and `complete_case_retrain` → “Complete-case refit”. The complete-case refit keeps its independently selected development threshold.

### `formal/analysis/final/complete_case_predictions.csv`

Required columns: `model,patient_id,y,probability`. Each model must have one record per included validation row, with the exact frozen probability. Other identifiers or descriptive columns may be retained.

### `formal/analysis/final/ablation_paired_auc.csv`

Required columns: `feature,auc_difference,ci_lower,ci_upper,difference_direction`. `removed` is accepted as a field-name alias for `feature`. One row is required per feature in the locked primary list. The original figure displays `primary validation AUC - ablated validation AUC`. The canonical upstream file uses `difference_direction=comparator_or_ablation_minus_primary_on_identical_records`; the adapter explicitly negates this point difference and swaps/negates the interval endpoints in the display copy, retains the untransformed values in `source_*` columns, and records the conversion in the manifest. It does not change the source table. A source explicitly marked `primary_minus_ablated_on_identical_records` requires no sign conversion. Unknown or unlabelled sign conventions are rejected. The interval must be from the upstream paired resampling analysis using matched validation records; it is not a subtraction of independently calculated confidence-interval endpoints.

## Build

```bash
BVI_RSCRIPT=/path/to/Rscript bash figure_code/run_figures.sh /path/to/project /path/to/project/figures 600
```

For the standalone figure archive, the existing `inputs/` and `assets/` directories are sufficient; the full `formal/` analysis directory is not required:

```bash
BVI_RSCRIPT=/path/to/Rscript bash figure_code/render_from_saved_inputs.sh /path/to/new_figures 600
```

This command writes 14 PDFs, 14 PNGs and 14 TIFFs, plus numerical QA and previews in `/path/to/new_figures/qa`. It checks the archived plotting-input hashes, recalculates plotting statistics, and preserves frozen probabilities and SHAP values. The original analysis-source hashes remain in the manifest but cannot be rechecked without the full analysis project; the standalone QA records this scope explicitly. Python is used only for input/statistical validation, PDF page geometry and previews. All figure drawing is performed by R.

Runtime requirements: R with base `grid`, Cairo PDF and PNG/TIFF devices; Python with `numpy`, `pandas`, `scipy`, `scikit-learn`, `Pillow`, `PyMuPDF` and `pypdf`. Set `BVI_RSCRIPT` or make `Rscript` available on `PATH`. `CODEX_PRIMARY_RUNTIME_PYTHON`, when present, selects the Python interpreter; otherwise the scripts use `python3`. Install a compatible system font and set BVI_FIGURE_FONT if desired. Font binaries are not distributed.

Each output format is rendered in a fresh R process. This prevents Cairo font-metric carry-over when alternating vector output and high-resolution raster devices; it does not move any template coordinate, add labels or change the plotted data.

The input adapter checks the current 1,522-record lock, copies and renames fields only, and verifies numeric round trips. It records SHA-256 source hashes. R independently verifies ROC-AUC, AP, confusion matrices, selected One-SE count, fold means/SD/SE, calibration bins, observed and prevalence-scenario DCA, SHAP reconstruction and raw plotted values. Existing bootstrap percentile intervals are recalculated from the stored replicates for agreement; no new bootstrap is performed by plotting.

`finalize_and_check_figures.py` preserves the R vector contents, restores the exact original fractional PDF page dimensions, and makes small PDF previews. Actual manual visual review is recorded only after the previews are inspected.

The public source release uses a system-installed font. Minor typography differences from the archived figures are possible.

## Interpretation retained

Figure 2 bars use five-fold Mean AUC ± SD. Its ROC curves use pooled outer OOF predictions. Figure 3 A is a feature-selection curve; its development OOF panels use the current locked postselection repeated-CV prediction set and must be described with that scope in the external manuscript caption. Figure 6 uses exact locked validation SHAP values and post-imputation raw-unit feature values. Cohort-level calibration and hypothetical prevalence scenarios remain separate. Figures do not claim that numerical superiority proves statistical significance.
