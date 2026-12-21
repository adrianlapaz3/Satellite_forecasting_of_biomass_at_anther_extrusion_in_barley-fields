# 7. Results

[Repository overview](../README.md)

This module consolidates the Test results of the NDVI forecasting models, the
APAR–RUE estimation of aboveground dry biomass at Zadoks 65, phenological and
radiation sensitivity, and weekly cumulative biomass maps. It reads evaluation
artifacts and does not acquire data, fit forecasts, calibrate RUE or repeat the
bootstrap.

## Run

Execute `7_Results.ipynb` from VS Code or Jupyter using the same environment as the
preceding modules. The repository root is detected automatically; set
`ARTICLE_ROOT` if necessary. Run the following notebooks first:

1. `3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/3_6_Model_comparison.ipynb`
2. `5_Biomass_estimation/5_Biomass_estimation.ipynb` with all benchmark models,
   both observed-NDVI diagnostic references and endpoint sensitivity enabled
   (±3, ±7 and ±14 days).
3. `6_Weekly_cumulative_biomass/6_Weekly_cumulative_biomass.ipynb` for the
   selected field, experiment, seed and number of weeks. The default selection
   is field 17999, E3, the primary seed and 20 weeks; it is illustrative rather
   than selected from Test accuracy.

Dependencies: NumPy, pandas, Matplotlib, Pillow, IPython and a pandas-compatible
Parquet engine (e.g. pyarrow). No additional training or acquisition dependencies
are required.

## Evaluation and outputs

- NDVI aggregate and decoder-bin metrics on valid observed pixel-week positions;
  equal-field RRMSE and paired field-season contrasts; seed variability,
  reference-screening and available agronomic/spatial recurrence diagnostics.
- Biomass metrics for both Test seasons pooled and separately; Seq2Seq, LightGBM,
  NDVI benchmarks and cross-season direct regressions, including the
  endpoint-informed regression. Retrospective NDVI/radiation references are
  not ranked as operational forecasts.
- Observed-versus-estimated scatter plots with shared limits, season-specific
  symbols, 1:1 lines and panel statistics; field-cluster bootstrap comparisons
  of point-pooled biomass RRMSE. These are distinct from NDVI equal-field scores.
- Effective RUE distributions as a diagnostic (no calibration), biomass strata,
  paired endpoint sensitivity on available and fixed common support, and
  radiation sensitivity.
- Weekly field maps and trajectories from the selected completed Module 6
  execution. Pixel percentiles are spatial variability, not confidence
  intervals, and the weekly maps are not independently validated by destructive
  measurements.

`tables/` contains numeric CSV tables and formatted LaTeX tabular fragments
(including paired-comparison and grouped endpoint tables); `figures/` contains PNG
and PDF files. The spatial maps are copied from their completed upstream analyses
rather than recomputed. Embedded notebook previews are resized only for display.
`data/resultsManifest.json` records source/output SHA-256 hashes, configuration
identity and optional diagnostics not available. Module 3 tables and copied
figures must agree with the completed upstream manifest; Modules 3 and 5 must
refer to the same compact dataset and seed; Module 6 must match the exact Module
5 configuration. Biomass descriptive metrics are checked against saved
point-level predictions; no new bootstrap is run. Missing core artifacts stop
execution instead of substituting other results. Optional analyses are identified
explicitly. The notebook writes its outputs only and leaves upstream artifacts
untouched. The completion manifest lists files created by the current run; files
from earlier runs may remain on disk but are not part of that manifest.

No training data, model files, private point-level measurements or results from
other configurations are bundled with this module. Run the notebook locally to
generate its figures and tables.

## Validation

`python 7_Results/src/testResults.py` runs a synthetic end-to-end integration
test without requiring access to research data or Earth Engine. Its fixture is
created in a temporary directory and is never part of the research outputs.
