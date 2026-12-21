# 3.6. Model comparison

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Scope

Read the frozen Test artifacts of 3.4 (Seq2Seq E1–E4, six seeds each) and 3.5 (LightGBM E1–E4, parametric curve, persistence, climatological mean, anchored climatology), verify them against their manifests and compare the twelve models without fitting or selecting anything (`src/modelComparison.py`, figures in `src/visualization.py`). Test is 2024 and 2025 (4,339,664 forecast pixels; 32,851,485 primary observed decoder pixel-bins). Three distinct quantities are kept apart: pooled pixel-bin metrics, equal-weight field-level RRMSE with field-cluster bootstrap uncertainty, and training-seed variability of the Seq2Seq replicates.

The notebook [`3_6_Model_comparison.ipynb`](3_6_Model_comparison.ipynb) is included with its saved outputs. It verifies the temporal partition protocol of the compact dataset, loads the 24 Seq2Seq runs (E1–E4 × seeds 42, 11, 22, 33, 44, 55) and the eight benchmark configurations, checks every evaluation protocol against the training protocol and `result.json` of each seed, and exports 72 tables and 34 figure files (PNG and PDF) to `data/tables` and `figures/`, fingerprinted in `data/comparisonManifest.json` next to `data/comparisonProtocol.json`. Of those exports only `figures/lossCurve.{png,pdf}` is bundled here; the tables and the remaining figures are the ones consolidated in `7_Results/tables` and `7_Results/figures`, from which every number below is taken. The notebook also records that, because development (Train 2019–2023 and Validation 2026) includes a season later than Test (2024–2025), the Test evaluation is retrospective rather than strictly forward in time.

## Procedure

1. `loadTest` memory-maps the compact Test arrays and recounts primary and complementary references per field and bin; `loadEvaluations` reads every model's `aggregateMetrics`, `horizonMetrics`, `fieldMetrics` and `fieldHorizonMetrics`, checks SHA-256 fingerprints and reconciles counts (`verifyCounts`).
2. `fieldMatrix` builds the common field-season × model matrix of field RRMSE (primary references, seed 42 for Seq2Seq); a field-season needs at least 5 observed references. Coverage (`ndvi_field_coverage.csv`): 2,909 field-seasons, 2,908 eligible, 1 excluded (2025); 1,686 in 2024 and 1,222 in 2025.
3. `bootstrapMeans`/`compareFields` resample field-seasons with replacement, stratified by season, 2,000 resamples, seed 42, equal field weights; percentile 95 % intervals for each model mean and for every pairwise difference (`ndvi_field_*_estimates.csv`, `ndvi_field_*_contrasts.csv` for Seq2Seq; `ndvi_all_field_estimates_*.csv`, `ndvi_all_field_contrasts_*.csv` for all twelve models).
4. `seedSummary` gives mean ± SD over replicate seeds 11, 22, 33, 44, 55 (`ndvi_seed_variability.csv`); `screeningSensitivity` contrasts primary and complementary masks (`ndvi_reference_screening.csv`); `reproducibilityTables` recovers the settings and histories actually used.
5. `strataAnalysis` averages field RRMSE by sowing window and cultivar from the original field inventory (`ndvi_strata.csv`, `sowingDateCorrelations.csv`); `overlapAnalysis` splits Test fields by their maximum polygon overlap with any development field (thresholds 0.10 and 0.50; 10,000 resamples per group) and bootstraps high-minus-low differences (`spatial_overlap.csv`, `spatialOverlapContrasts.csv`). Both diagnostics ran to completion in the saved run.
6. Figures (`src/visualization.py`, 1300 dpi): loss curves of the primary seed from the 3.3 `history.csv` files, horizon metrics by season for the Seq2Seq and LightGBM families, benchmark horizon metrics, observed-versus-predicted hexbin densities, a single-pixel example chosen by observed support (row 3271, field 13912, pixel 1, 2024, 9 valid decoder references), seed variability, field-level performance, the overlap contrasts and the pixel-level maps of field 17999 (coordinates joined from `1_Satellite_data_acquisition/data/dailyNdvi/17999_dailyNdviPolygon.parquet`, EPSG:32721).

## Main results, 2024 + 2025 pooled, primary references

Pooled metrics from `ndvi_metrics_Both.csv`; equal-weight field means and 95 % bootstrap intervals from `ndvi_all_field_estimates_Both.csv` (2,908 field-seasons).

| Model | RRMSE (%) | R² | KGE | PBIAS (%) | Mean field RRMSE (%) [95 % CI] |
| --- | --- | --- | --- | --- | --- |
| Seq2Seq E1 | 19.09 | 0.433 | 0.470 | +5.50 | 18.93 [18.47, 19.40] |
| Seq2Seq E2 | 13.70 | 0.708 | 0.695 | +1.66 | 13.64 [13.31, 13.99] |
| Seq2Seq E3 | 15.20 | 0.640 | 0.679 | +3.35 | 14.80 [14.46, 15.18] |
| Seq2Seq E4 | 13.74 | 0.706 | 0.797 | −0.75 | 13.40 [13.10, 13.73] |
| LightGBM E1 | 18.53 | 0.465 | 0.408 | +2.74 | 18.57 [18.20, 18.94] |
| LightGBM E2 | 13.77 | 0.705 | 0.622 | −0.23 | 13.86 [13.59, 14.14] |
| LightGBM E3 | 13.85 | 0.702 | 0.624 | −0.52 | 13.95 [13.67, 14.25] |
| LightGBM E4 | 14.14 | 0.689 | 0.606 | −0.38 | 14.27 [13.99, 14.57] |
| Parametric curve | 24.57 | 0.061 | 0.416 | −5.32 | 23.85 [23.52, 24.18] |
| Persistence | 33.87 | −0.785 | 0.062 | −12.49 | 33.29 [32.91, 33.68] |
| Climatological mean | 19.18 | 0.427 | 0.430 | +4.92 | 19.49 [19.11, 19.86] |
| Anchored climatology (supplementary) | 26.89 | −0.126 | 0.442 | −4.79 | 25.71 [25.32, 26.11] |

Selected paired field-level contrasts (difference in mean field RRMSE, percentage points, 95 % bootstrap interval; `ndvi_all_field_contrasts_Both.csv`): E1 − E2 = 5.30 [5.00, 5.61]; E2 − E4 = 0.24 [0.10, 0.37]; E2 − E3 = −1.17 [−1.31, −1.02]; E2 − LightGBM E2 = −0.22 [−0.37, −0.07]; E4 − LightGBM E2 = −0.46 [−0.62, −0.30]; E1 − climatological mean = −0.55 [−0.76, −0.35]; E2 − climatological mean = −5.85 [−6.13, −5.59]; LightGBM E1 − climatological mean = −0.92 [−1.05, −0.78]. All 66 pairwise intervals exclude zero in the pooled analysis. Seasonal tables (`*_2024`, `*_2025`) are provided separately; in 2025 the Seq2Seq field means are E1 16.77, E2 11.65, E3 11.29, E4 11.45 %.

Training-seed variability (replicates, pooled RRMSE mean ± SD): E1 18.90 ± 0.50, E2 13.72 ± 0.32, E3 15.50 ± 0.85, E4 14.94 ± 0.90 % ([`trainingSeedVariability.png`](../../7_Results/figures/trainingSeedVariability.png)). Seed SDs of E3 and E4 exceed the width of several field-bootstrap intervals, so contrasts involving E3/E4 should be read together with that spread.

Spatial recurrence (`spatialOverlapContrasts.csv`, threshold 0.10: 1,716 low-overlap and 1,192 high-overlap field-seasons): high-minus-low differences in mean field RRMSE are E1 +0.83 [−0.10, 1.75], E2 −0.25 [−0.92, 0.42], E3 +0.08 [−0.63, 0.80], E4 −0.05 [−0.68, 0.58] pp; the paired gains E2 − E1 (−1.08 [−1.68, −0.48]) and E4 − E1 (−0.88 [−1.58, −0.16]) are larger in the high-overlap group, whereas E4 − E3 does not differ (−0.13 [−0.39, 0.14]). At threshold 0.50 the pattern is the same (E2 − E1: −1.44 [−2.07, −0.78]).

## Figures

<p align="center"><img src="../../7_Results/figures/contrastes_pareados_overlap.png" width="640" alt="Paired contrasts by spatial overlap"></p>

Figure. Paired field-level RRMSE differences E2 − E1, E4 − E3 and E4 − E1 (percentage points, 2024 and 2025 pooled) for Test field-seasons with low (≤ 0.10) and high (> 0.10) maximum polygon overlap with development fields. Boxes: interquartile range and median; triangles: mean; whiskers without outliers. RRMSE, relative root mean square error.

<p align="center"><img src="../../7_Results/figures/pixelLevelRrmseMap_field_17999.png" width="640" alt="Pixel-level RRMSE map, field 17999"></p>

Figure. Pixel-level RRMSE (%) over the twelve decoder bins for Seq2Seq E1–E4 (seed 42) in the illustrative field 17999 (Sentinel-2, 20 m, EPSG:32721), from `pixelMetrics.npy`; the field was fixed before inspecting errors. RRMSE, relative root mean square error.

<p align="center"><img src="figures/lossCurve.png" width="560" alt="Training and validation loss curves"></p>

Figure. Huber loss (delta 0.05) per epoch of the primary seed (42) of E1–E4 on teacher-forced Train (2019–2023, green) and Validation (2026, red), from the `history.csv` files saved in 3.3 and verified against each `result.json`; curves end at the last epoch run before early stopping.

<p align="center"><img src="figures/singlePixelNdviTimeSeries.png" width="640" alt="NDVI trajectory of one test pixel"></p>

Figure. NDVI trajectory of one test pixel (field 17999, 2025, pixel 1507) for Seq2Seq E1–E4 (seed 42): encoder input (blue, bins 0–8), observed decoder values (green, bins 9–20, absent where no screened observation exists), autoregressive forecast (red) and the encoder bin reconstructed by M3 (grey). Dotted line, forecast issue at 62 DAS; upper axis, bin boundaries in DAS. Selection rule: maximum observed decoder bins, minimum reconstructed encoder bins, middle sorted pixel ID within the field, fixed before inspecting errors. NDVI, normalized difference vegetation index; DAS, days after sowing; M3, gap-filling method of module 2.

All 17 figures written by the notebook are in `figures/` (PNG and PDF): `lossCurve`, `temporalEvolutionOfMetricsByExperiment_conSesgo{,_2024,_2025}`, `temporalEvolutionOfMetricsByLightGBM{,_2024,_2025}`, `benchmarkHorizonMetrics`, `observedPredictedNdvi`, `singlePixelNdviTimeSeries`, `trainingSeedVariability`, `fieldMeanRrmseBootstrap`, `contrastes_pareados_overlap`, `pixelLevelRrmseMap_field_17999` and `predictedAndObservedNdviMaps_field_17999_bins{09_12,13_16,17_20}`. The copies consolidated in `7_Results/figures` (`ndviHorizon_Seq2Seq_{Both,2024,2025}.png`, `ndviHorizon_LightGBM_{Both,2024,2025}.png`, `benchmarkHorizonMetrics.png`, `trainingSeedVariability.png`, `contrastes_pareados_overlap.png`, `pixelLevelRrmseMap_field_17999.png`) are the ones used by the manuscript.

## Outputs and validation

The notebook writes CSV and LaTeX tabular fragments (`exportTable`) that 7_Results copies after manifest verification; it refuses to rerun if `comparisonProtocol.json` changed and removes the manifest until every output is complete. Its recorded limitations: field-season bootstrap intervals are conditional on the evaluated Test population and ignore training variability and cross-season spatial dependence; the primary/complementary sensitivity does not rerun the crop-domain filter; no capacity-matched Seq2Seq retraining is included. Individual observed and predicted arrays, trained weights and `data/` directories are not bundled. `python 3_NDVI_Seq2Seq_modelling/src/testModelComparison.py` runs a synthetic end-to-end `unittest` suite (artifact loading, bootstrap statistics, plotting) without any ML runtime.

## References

- Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and Their Application. Cambridge University Press. doi:10.1017/CBO9780511802843
- Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall. doi:10.1201/9780429246593
- Cameron, A. C., Gelbach, J. B., Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. The Review of Economics and Statistics, 90, 414–427. doi:10.1162/rest.90.3.414
- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology, 377, 80–91. doi:10.1016/j.jhydrol.2009.08.003
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22, 679–688. doi:10.1016/j.ijforecast.2006.03.001
- Moriasi, D. N., Arnold, J. G., Van Liew, M. W., Bingner, R. L., Harmel, R. D., Veith, T. L. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE, 50, 885–900. doi:10.13031/2013.23153
- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P. (2019). Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture, 161, 305–311. doi:10.1016/j.compag.2018.04.028
- Hurtado, S. I., Quiroga, F., Maddio, R. A., Bucher, F., Easdale, M. H. (2026). Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence, 6, 398. doi:10.1007/s44163-026-01160-z
