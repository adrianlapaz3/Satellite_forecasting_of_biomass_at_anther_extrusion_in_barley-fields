# 3.6. Model comparison

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Scope

Read the frozen Test artifacts of 3.4 (Seq2Seq E1–E4, six seeds each) and 3.5 (LightGBM E1–E4, parametric curve, persistence, climatological mean, anchored climatology), verify them against their manifests and compare the twelve models without fitting or selecting anything (`src/modelComparison.py`, figures in `src/visualization.py`). Test is 2024 and 2025 (4,339,664 forecast pixels; 32,851,485 primary observed decoder pixel-bins). Three distinct quantities are kept apart: pooled pixel-bin metrics, equal-weight field-level RRMSE with field-cluster bootstrap uncertainty, and training-seed variability of the Seq2Seq replicates.

The notebook `3_6_Model_comparison.ipynb` is not bundled in this copy (authors' working copy only). Its exported tables and figures are the ones consolidated in `7_Results/tables` and `7_Results/figures`, from which every number below is taken.

## Procedure

1. `loadTest` memory-maps the compact Test arrays and recounts primary and complementary references per field and bin; `loadEvaluations` reads every model's `aggregateMetrics`, `horizonMetrics`, `fieldMetrics` and `fieldHorizonMetrics`, checks SHA-256 fingerprints and reconciles counts (`verifyCounts`).
2. `fieldMatrix` builds the common field-season × model matrix of field RRMSE (primary references, seed 42 for Seq2Seq); a field-season needs at least 5 observed references. Coverage (`ndvi_field_coverage.csv`): 2,909 field-seasons, 2,908 eligible, 1 excluded (2025); 1,686 in 2024 and 1,222 in 2025.
3. `bootstrapMeans`/`compareFields` resample field-seasons with replacement, stratified by season, 2,000 resamples, seed 42, equal field weights; percentile 95 % intervals for each model mean and for every pairwise difference (`ndvi_field_*_estimates.csv`, `ndvi_field_*_contrasts.csv` for Seq2Seq; `ndvi_all_field_estimates_*.csv`, `ndvi_all_field_contrasts_*.csv` for all twelve models).
4. `seedSummary` gives mean ± SD over replicate seeds 11, 22, 33, 44, 55 (`ndvi_seed_variability.csv`); `screeningSensitivity` contrasts primary and complementary masks (`ndvi_reference_screening.csv`); `reproducibilityTables` recovers the settings and histories actually used.
5. `strataAnalysis` averages field RRMSE by sowing window and cultivar from the original field inventory (`ndvi_strata.csv`, `sowingDateCorrelations.csv`); `overlapAnalysis` splits Test fields by their maximum polygon overlap with any development field (thresholds 0.10 and 0.50; 10,000 resamples per group) and bootstraps high-minus-low differences (`spatial_overlap.csv`, `spatialOverlapContrasts.csv`).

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

![Paired contrasts by spatial overlap](../../7_Results/figures/contrastes_pareados_overlap.png)

*Paired field-level RRMSE differences E2 − E1, E4 − E3 and E4 − E1 (percentage points, 2024 and 2025 pooled) for Test field-seasons with low (≤ 0.10) and high (> 0.10) maximum polygon overlap with development fields. Boxes: interquartile range and median; triangles: mean; whiskers without outliers. RRMSE, relative root mean square error.*

![Pixel-level RRMSE map, field 17999](../../7_Results/figures/pixelLevelRrmseMap_field_17999.png)

*Pixel-level RRMSE (%) over the twelve decoder bins for Seq2Seq E1–E4 (seed 42) in the illustrative field 17999 (Sentinel-2, 20 m), from `pixelMetrics.npy`; the field was chosen for display, not by Test accuracy. RRMSE, relative root mean square error.*

![Training and validation loss curves](figures/lossCurve.png)

*Huber loss (delta 0.05) per epoch for the primary seed of E1–E4, training (teacher-forced) and Validation 2026, recovered from the saved `history.csv` files. The stopping epoch is chosen on autoregressive Validation RRMSE, not on this loss.*

Further figures used by the manuscript are in `7_Results/figures`: `ndviHorizon_Seq2Seq_{Both,2024,2025}.png`, `ndviHorizon_LightGBM_{Both,2024,2025}.png`, `benchmarkHorizonMetrics.png`. Observed-versus-predicted NDVI scatter plots and the per-bin NDVI maps of field 17999 are produced by the unbundled notebook and are not included in this copy.

## Outputs and validation

The notebook writes CSV and LaTeX tabular fragments (`exportTable`) that 7_Results copies after manifest verification. Individual observed and predicted arrays, trained weights and `data/` directories are not bundled. `python 3_NDVI_Seq2Seq_modelling/src/testModelComparison.py` runs a synthetic end-to-end `unittest` suite (artifact loading, bootstrap statistics, plotting) without any ML runtime.

## References

- Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and Their Application. Cambridge University Press. doi:10.1017/CBO9780511802843
- Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall. doi:10.1201/9780429246593
- Cameron, A. C., Gelbach, J. B., Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. The Review of Economics and Statistics, 90, 414–427. doi:10.1162/rest.90.3.414
- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology, 377, 80–91. doi:10.1016/j.jhydrol.2009.08.003
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22, 679–688. doi:10.1016/j.ijforecast.2006.03.001
- Moriasi, D. N., Arnold, J. G., Van Liew, M. W., Bingner, R. L., Harmel, R. D., Veith, T. L. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE, 50, 885–900. doi:10.13031/2013.23153
- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P. (2019). Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture, 161, 305–311. doi:10.1016/j.compag.2018.04.028
- Hurtado, S. I., Quiroga, F., Maddio, R. A., Bucher, F., Easdale, M. H. (2026). Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence, 6, 398. doi:10.1007/s44163-026-01160-z
