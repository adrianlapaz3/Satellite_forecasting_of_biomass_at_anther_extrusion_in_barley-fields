# 7. Results

[Back to the repository overview](../README.md)

This module consolidates the test results of the NDVI forecasting models, the APAR–RUE estimation of aboveground dry biomass at Zadoks 65 (Z65), the phenological and radiation sensitivity analyses, and the weekly cumulative biomass maps. It reads the evaluation artifacts of Modules 3, 5 and 6; it does not acquire data, fit forecasts, calibrate RUE or repeat the bootstrap. Every number below comes from `tables/*.csv` written by `7_Results.ipynb`.

Partition in force (executed 18 Dec 2026; Modules 4–7 rerun 20 Dec 2026): Seq2Seq training 2019–2023 (4,575 field-seasons), validation 2026 entire (1,033 field-seasons; Optuna and early stopping), test 2024 and 2025 (2,953 field-seasons). Biomass is evaluated at 119 sampling points in 80 commercial fields, 64 points (34 fields) in 2024 and 55 points (46 fields) in 2025, all in test seasons.

## Run

Execute `7_Results.ipynb` from VS Code or Jupyter with the environment of the preceding modules. The repository root is detected automatically; set `ARTICLE_ROOT` otherwise. Run first:

1. `3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/3_6_Model_comparison.ipynb`
2. `5_Biomass_estimation/5_Biomass_estimation.ipynb` with all benchmark models, both observed-NDVI diagnostic references and endpoint sensitivity enabled (±3, ±7 and ±14 days).
3. `6_Weekly_cumulative_biomass/6_Weekly_cumulative_biomass.ipynb` for the selected field, experiment, seed and number of weeks (default field 17999, E3, seed 42, 20 weeks; illustrative, not selected by test accuracy).

Dependencies: NumPy, pandas, Matplotlib, Pillow, IPython and a pandas-compatible Parquet engine (e.g. pyarrow). Source files: `src/results.py` (artifact loading, hash checks, summaries), `src/tables.py` (CSV and LaTeX export), `src/visualization.py` (figures).

## Evaluation and outputs

- NDVI: aggregate and decoder-bin metrics on valid observed pixel-week positions (63–146 DAS); equal-field mean RRMSE with paired field-season bootstrap contrasts stratified by season; seed variability from five training replicates; reference-screening, sowing-window, cultivar and spatial-overlap diagnostics; an illustrative single-pixel trajectory and the pixel-level RRMSE map of the illustrative field, both copied from Module 3.6 (section 3.4 of the notebook).
- Biomass at Z65: metrics for both test seasons pooled and separately for Seq2Seq E1–E4, LightGBM E1–E4, simple NDVI benchmarks passed through the same chain, and cross-season direct regressions (fit on one season, evaluated on the other). The regression on NDVI at 62 DAS plus days to observed Z65 ("REG NDVI62 + DAS Z65") shares the endpoint information used by the chain and is the fair comparator. NDVI_obs references (reconstructed observed NDVI) are retrospective diagnostics, excluded from the predictive ranking.
- Point-pooled biomass RRMSE with field-cluster bootstrap intervals (2,000 resamples) and paired contrasts on common support; these differ from the NDVI equal-field scores.
- Effective RUE (measured biomass / retrospective accumulated APAR) as a diagnostic ratio, biomass strata, endpoint sensitivity on available points and on fixed common support, radiation sensitivity and radiation validation.
- Weekly maps and trajectory from the completed Module 6 run. Pixel percentiles are spatial variability, not confidence intervals; weekly maps are not validated by destructive sampling.

`tables/` holds 58 CSV tables and their LaTeX fragments; `figures/` holds 22 PNG files with PDF copies. Spatial maps and the Module 3.6 diagnostic figures are copied from their upstream analyses, not recomputed. `data/resultsManifest.json` records source and output SHA-256 hashes and the optional diagnostics that were unavailable. Module 3 tables and copied figures must agree with the upstream manifest; Modules 3 and 5 must refer to the same compact dataset and seed; Module 6 must match the Module 5 configuration. Missing core artifacts stop execution. The notebook writes only its own outputs. No training data, model files or point-level measurements are bundled.

## Main results

### NDVI forecasts

![Seq2Seq metrics along the forecast horizon](figures/ndviHorizon_Seq2Seq_Both.png)

Temporal evolution of metrics by experiment, pooled test seasons: R², KGE, RRMSE, SMAPE, MBE and PBIAS for E1–E4 at each decoder bin (bins 9–20, 63–146 DAS). KGE, Kling–Gupta efficiency; RRMSE, relative root mean square error; SMAPE, symmetric mean absolute percentage error; MBE, mean bias error; PBIAS, percent bias.

![NDVI trajectory of one test pixel, Seq2Seq E1–E4](figures/singlePixelNdviTimeSeries.png)

NDVI trajectory of one test pixel (field 17999, 2025, pixel 1507) for Seq2Seq E1–E4 (seed 42): encoder input (blue, bins 0–8), observed decoder values (green, bins 9–20, absent where no screened observation exists), autoregressive forecast (red) and the encoder bin reconstructed by M3 (grey). Dotted line, forecast issue at 62 DAS; upper axis, bin boundaries in DAS. The pixel identity is read from the Module 3.6 manifest (selection rule: most observed decoder bins, fewest reconstructed encoder bins, fixed before inspecting errors). NDVI, normalized difference vegetation index; DAS, days after sowing; M3, gap-filling method of Module 2.

Pooled pixel-week metrics (`ndvi_metrics_Both.csv`, n = 32,851,485):

| Model | R² | KGE | RRMSE (%) | PBIAS (%) |
|---|---|---|---|---|
| E1 | 0.43 | 0.47 | 19.09 | 5.50 |
| E2 | 0.71 | 0.70 | 13.70 | 1.66 |
| E3 | 0.64 | 0.68 | 15.20 | 3.35 |
| E4 | 0.71 | 0.80 | 13.74 | −0.75 |
| LightGBM E1 / E2 / E3 / E4 | 0.47 / 0.70 / 0.70 / 0.69 | 0.41 / 0.62 / 0.62 / 0.61 | 18.53 / 13.77 / 13.85 / 14.14 | 2.74 / −0.23 / −0.52 / −0.38 |
| Persistence | −0.78 | 0.06 | 33.87 | −12.49 |
| Climatological mean | 0.43 | 0.43 | 19.18 | 4.92 |
| Anchored climatology | −0.13 | 0.44 | 26.89 | −4.79 |
| Parametric curve | 0.06 | 0.42 | 24.57 | −5.32 |

Seasonal RRMSE (`ndvi_metrics_2024.csv`, `ndvi_metrics_2025.csv`): E1 20.61 / 17.42, E2 15.32 / 11.83, E3 18.15 / 11.45, E4 15.53 / 11.65 % for 2024 / 2025. Field-level mean RRMSE on 2,908 eligible field-seasons (`ndvi_field_Both_estimates.csv`): E4 13.40 [13.10, 13.73], E2 13.64 [13.31, 13.99], E3 14.80 [14.46, 15.18], E1 18.93 [18.47, 19.40] %; all six pairwise Seq2Seq contrasts exclude zero (`ndvi_field_Both_contrasts.csv`). Between-seed RRMSE SD over five replicates ranges from 0.32 (E2) to 0.90 (E4) percentage points pooled (`ndvi_seed_variability.csv`).

![Benchmark horizon metrics](figures/benchmarkHorizonMetrics.png)

Metrics by decoder bin for the simple benchmarks and LightGBM (copied from Module 3.6). Same abbreviations as above.

![Training seed variability](figures/trainingSeedVariability.png)

Seed-to-seed variability of the Seq2Seq configurations across five training replicates (copied from Module 3.6).

### Biomass at Z65

![Observed versus estimated biomass, Seq2Seq](figures/biomassObservedEstimated_Seq2Seq.png)

Observed versus estimated dry biomass at Z65 for E1–E4, hybrid radiation, both test seasons (symbols by season), 1:1 line and panel statistics (n, KGE, RMSE, RRMSE, MAE, MAPE). Companion panels: `biomassObservedEstimated_LightGBM.png`, `_NDVI_benchmarks.png`, `_direct.png`, `_retrospective.png`.

Pooled point metrics, n = 119 (`biomass_metrics_Both.csv`; RMSE in kg ha^-1, RRMSE and PBIAS in %):

| Configuration | R² | KGE | RMSE | RRMSE | PBIAS |
|---|---|---|---|---|---|
| E1 | 0.44 | 0.62 | 1,405 | 18.54 | −7.62 |
| E2 | 0.38 | 0.66 | 1,479 | 19.52 | −5.98 |
| E3 | 0.32 | 0.65 | 1,548 | 20.43 | −4.14 |
| E4 | 0.37 | 0.70 | 1,489 | 19.65 | −3.98 |
| LightGBM E1 / E2 / E3 / E4 | 0.12 / 0.19 / 0.18 / 0.18 | 0.49 / 0.56 / 0.55 / 0.55 | 1,765 / 1,690 / 1,700 / 1,702 | 23.29 / 22.31 / 22.44 / 22.46 | −15.00 / −13.33 / −13.19 / −13.40 |
| Climatological mean | −0.03 | 0.16 | 1,905 | 25.15 | −11.85 |
| Persistence | −2.24 | 0.39 | 3,378 | 44.58 | −36.19 |
| REG NDVI62 | 0.06 | 0.25 | 1,815 | 23.95 | 4.11 |
| REG NDVI62 + DAS Z65 | 0.20 | 0.39 | 1,683 | 22.21 | 3.29 |
| NDVI_obs (retrospective) | 0.57 | 0.80 | 1,236 | 16.31 | 4.87 |

Seasonal RRMSE (`biomass_metrics_2024.csv`, `biomass_metrics_2025.csv`): E1 18.28 / 18.64, E2 17.43 / 20.99, E3 18.06 / 22.09, E4 17.98 / 20.84 % for 2024 / 2025; REG NDVI62 + DAS Z65 23.61 / 20.82 %.

![Predictive comparison of biomass RRMSE](figures/biomassPredictiveComparison.png)

Pooled point RRMSE of every predictive configuration (Seq2Seq, LightGBM, direct regressions, NDVI benchmarks), sorted; retrospective NDVI_obs references excluded.

Paired field-cluster contrasts (`biomass_predictive_contrasts_Both.csv`, `biomass_endpoint_matched_*.csv`): every Seq2Seq configuration is resolved lower than persistence, climatological mean, anchored climatology, parametric curve, all four LightGBM models and the direct regressions without endpoint information. Pooled over both seasons, no Seq2Seq configuration resolves an advantage over the endpoint-informed regression REG NDVI62 + DAS Z65: differences of −3.67 (E1), −2.69 (E2), −1.78 (E3) and −2.56 (E4) percentage points, all 95 % intervals including zero. By season, none is resolved in 2024; in 2025 only E1 is resolved lower (−2.18, [−4.68, −0.21]). Contrasts among E1–E4 are not resolved pooled or in 2024; in 2025 E1 is lower than E2 and E3. In biomass, the Seq2Seq chain therefore does not demonstrate an advantage over a regression that uses the same endpoint information.

Diagnostics: observed radiation instead of hybrid changes pooled Seq2Seq RRMSE by −0.71 to −1.25 points (`biomass_radiation_sensitivity.csv`); accumulated radiation PBIAS of the climatology is 0.53 % in 2024 and −6.75 % in 2025 (`radiation_validation.csv`). Effective RUE has median 2.30 g MJ^-1 in both seasons (means 2.30 and 2.36, SD 0.33 and 0.34; `effective_rue.csv`) against the fixed 2.50. Displacing the endpoint by +3 days lowers E2 RRMSE from 19.52 to 18.55 %, and ±14 days raises it to 26–38 % (`z65_sensitivity_E2.csv`); this is a sensitivity, not a calibrated endpoint.

![Effective RUE](figures/effectiveRUE.png)

Distribution of effective RUE by season (box, mean marker) and the fixed RUE of 2.50 g MJ^-1 APAR. RUE, radiation use efficiency.

### Weekly cumulative biomass

![Weekly cumulative biomass maps](figures/weeklyCumulativeBiomass_17999_E3_seed42_w20.png)

Weekly cumulative biomass maps across field 17999 (2025), E3, seed 42, hybrid radiation; weeks 0–19, common colour scale, highlighted panel at the median sampled Z65 (128.5 DAS). Weeks 0–8 use the encoder NDVI, weeks 9–19 the Seq2Seq forecast. Spatial mean at 139 DAS is 8,920 kg ha^-1 with pixel P10–P90 of 7,308–10,241 kg ha^-1 (`weekly_biomass_17999_E3_seed42_w20.csv`; full table in the Module 6 README).

## Table index (`tables/`, CSV with matching `.tex`)

NDVI pooled
- `ndvi_metrics_{Both,2024,2025}.csv`: pixel-week metrics for E1–E4, LightGBM E1–E4 and four simple benchmarks.
- `ndvi_seed_variability.csv`: mean and SD of RRMSE and KGE over five seeds.
- `ndvi_reference_screening.csv`: metrics under primary versus complementary reference screening.

NDVI field-level
- `ndvi_field_coverage.csv`: eligible field-seasons (minimum five references).
- `ndvi_field_{Both,2024,2025}_estimates.csv`, `_contrasts.csv`: equal-field mean RRMSE of E1–E4 with paired bootstrap intervals; `ndvi_field_*.tex` is the combined LaTeX table.
- `ndvi_all_field_estimates_*.csv`, `ndvi_all_field_contrasts_*.csv`: same estimand for all twelve models.

NDVI diagnostics
- `ndvi_strata.csv`: field RRMSE by sowing window and cultivar.
- `spatial_overlap.csv`, `spatialOverlapContrasts.csv`: RRMSE by low/high spatial recurrence group and their contrasts.
- `sowingDateCorrelations.csv`: Spearman correlation between field RRMSE and sowing date.

Biomass metrics
- `biomass_metrics_{Both,2024,2025}.csv`: point metrics for all predictive and retrospective configurations.
- `biomass_apar_rue.csv`: chain configurations only (E1–E4, NDVI_obs, NDVI_obs + Rs_obs).
- `biomass_strata.csv`: metrics by measured-biomass class and productivity zone.
- `effective_rue.csv`: effective RUE summary by season.

Biomass bootstrap
- `biomass_comparison_coverage.csv`: expected, available and common points and fields per configuration.
- `biomass_predictive_estimates_*.csv`, `biomass_predictive_contrasts_*.csv`: point-pooled RRMSE with field-cluster intervals and all paired predictive contrasts.
- `biomass_endpoint_matched_*.csv`: E1–E4 versus REG NDVI62 + DAS Z65.
- `biomass_field_*_estimates.csv`, `_contrasts.csv`: Seq2Seq-only subset; `biomass_field_*.tex` combined table.
- `biomass_diagnostic_estimates.csv`, `biomass_diagnostic_contrasts.csv`: retrospective comparisons (NDVI_obs, observed radiation).

Sensitivity
- `z65_sensitivity_E{1..4}.csv`, `_common.csv`, `z65_sensitivity_coverage.csv`: RRMSE and PBIAS for endpoint shifts of −14 to +14 days, on available points and on the 113-point common support.
- `biomass_radiation_sensitivity.csv`: hybrid, observed and climatological radiation per configuration.
- `radiation_validation.csv`: daily and accumulated climatology error against observed radiation at the sampling points.

Weekly
- `weekly_biomass_17999_E3_seed42_w20.csv`: weekly field summary of Module 6.

## Figure index (`figures/`, PNG and PDF)

- `ndviHorizon_Seq2Seq_{Both,2024,2025}.png`, `ndviHorizon_LightGBM_{Both,2024,2025}.png`: six metrics by decoder bin for E1–E4 and LightGBM E1–E4.
- `benchmarkHorizonMetrics.png`, `trainingSeedVariability.png`, `contrastes_pareados_overlap.png`, `singlePixelNdviTimeSeries.png`, `pixelLevelRrmseMap_field_17999.png`: copied Module 3.6 diagnostics (benchmark horizon, seed variability, paired contrasts by spatial overlap, single-pixel trajectory and pixel-level RRMSE map of the illustrative field).
- `biomassObservedEstimated_{Seq2Seq,LightGBM,NDVI_benchmarks,direct,retrospective}.png`: observed versus estimated biomass by model family.
- `biomassPredictiveComparison.png`: sorted pooled RRMSE bars.
- `effectiveRUE.png`: effective RUE distribution by season.
- `biomassEndpointSensitivity.png`, `biomassEndpointSensitivity_common.png`: RRMSE and PBIAS versus endpoint displacement, E1–E4, by season.
- `weeklyCumulativeBiomass_17999_E3_seed42_w20.png` (copied from Module 6), `weeklyBiomassTrajectory.png`: weekly maps and field trajectory.

## Validation

The synthetic end-to-end test of this module is `../6_Weekly_cumulative_biomass/src/testResults.py` (it imports `7_Results.src.results`; there is no copy under `7_Results/src/`). From the project root:

```bash
python 6_Weekly_cumulative_biomass/src/testResults.py
```

It builds its fixture in a temporary directory, needs no research data or Earth Engine access, and produces no research outputs.

## References

- Cameron, A. C., Gelbach, J. B., Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. The Review of Economics and Statistics 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414
- Chai, T., Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? Arguments against avoiding RMSE in the literature. Geoscientific Model Development 7(3), 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014
- Davison, A. C., Hinkley, D. V. (1997). Bootstrap Methods and Their Application. Cambridge University Press. https://doi.org/10.1017/CBO9780511802843
- Efron, B., Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall. https://doi.org/10.1201/9780429246593
- Goodwin, P., Lawton, R. (1999). On the asymmetry of the symmetric MAPE. International Journal of Forecasting 15(4), 405–408. https://doi.org/10.1016/S0169-2070(99)00007-2
- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: implications for improving hydrological modelling. Journal of Hydrology 377(1–2), 80–91. https://doi.org/10.1016/j.jhydrol.2009.08.003
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Monteith, J. L. (1977). Climate and the efficiency of crop production in Britain. Philosophical Transactions of the Royal Society of London B 281(980), 277–294. https://doi.org/10.1098/rstb.1977.0140
- Moriasi, D. N., Arnold, J. G., Van Liew, M. W., Bingner, R. L., Harmel, R. D., Veith, T. L. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE 50(3), 885–900. https://doi.org/10.13031/2013.23153
- Pellegrini, P., Cossani, C. M., Di Bella, C. M., Piñeiro, G., Sadras, V. O., Oesterheld, M. (2020). Simple regression models to estimate light interception in wheat crops with Sentinel-2 and a handheld sensor. Crop Science 60(3), 1607–1616. https://doi.org/10.1002/csc2.20129
