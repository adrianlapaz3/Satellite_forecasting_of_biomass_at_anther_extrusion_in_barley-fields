# 3.5. Benchmark models

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Purpose

Provide the comparison set for the Seq2Seq experiments on the same Test partition (2024 and 2025; 4,339,664 forecast pixels; 32,851,485 primary observed decoder pixel-bins), with the same causal M3 encoder (bins 0–8), the same twelve decoder bins (9–20), the same metrics (`src/metrics.py`) and the same two reference masks. Every benchmark is fitted or parameterised on Train (2019–2023), with any selection done on Validation (2026), and frozen in a protocol JSON with SHA-256 fingerprints before Test is opened. None of them clips predictions (`predictionClipping=False`). Outputs per model follow the 3.4 layout: `predictions.npy`, `aggregateMetrics.csv`, `horizonMetrics.csv`, `fieldMetrics.csv`, `fieldHorizonMetrics.csv`, `pixelMetrics.npy`, `result.json` (with `belowZero`/`aboveOne` counts). The `data/` directories are not bundled.

## Models

### 3.5.1 Reference models (`src/referenceModels.py`, [`3_5_1_Reference_models.ipynb`](3_5_1_Reference_models.ipynb))

- Persistence: the last encoder value (bin 8) repeated over bins 9–20.
- Climatological mean (main): per-bin mean of observed NDVI in supervised Train rows, equal weight per valid pixel position, bins 8–20 (`trainClimatology.csv`). Validation and Test never enter the climatology.
- Anchored climatology (supplementary): last encoder value plus the Train climatology increment from bin 8 to bin j.

The notebook (saved outputs included) estimates the Train climatology with `fitClimatology` (13 bins, 3.1–4.4 million observed pixel values per bin), verifies the three forecast functions on two illustrative encoders, freezes `referenceProtocol.json` (SHA-256 `4a20e080…`) and `trainClimatology.csv` before Test is opened, binds the Test fingerprints in `referenceEvaluationProtocol.json` and scores the three models on the 4,339,664 Test rows. Predictions outside [0, 1], retained unclipped: 0 for persistence and the climatological mean, 2,558,768 for anchored climatology. Exports: `evaluatedReferenceModels.json`, `referenceSummary.csv`, `referenceHorizonSummary.csv` and three figures (climatology, illustrative forecasts, metrics by decoder bin). Persistence and the climatological mean are the main references; anchored climatology is supplementary regardless of its Test score. The notebook states that, because development includes the 2026 season, the Test evaluation is retrospective rather than strictly forward in time; `testReferenceModels.py` covers the same functions synthetically.

### 3.5.2 Parametric curve (`src/parametricCurve.py`, [`3_5_2_Parametric_curve.ipynb`](3_5_2_Parametric_curve.ipynb))

A population double-logistic curve is fitted to the Train observed per-bin profile (bins 0–20). For each Test pixel the curve is adapted from the nine encoder values only, with a ridge penalty towards the population parameters. Six candidates (adaptation of amplitude only or basal level plus amplitude; penalty 0.001, 0.01, 0.1) are compared on pooled observed Validation RRMSE; the selected candidate is frozen in `parametricProtocol.json`.

The notebook (saved outputs included) fits the population curve by count-weighted nonlinear least squares to the 21 Train bin means from nine deterministic starts (all converged): basal 0.189, amplitude 0.699, rise midpoint 5.33, decline midpoint 20.12, rise scale 2.22 and decline scale 1.41 weekly bins, weighted RMSE to the means 0.0059. The shape stays fixed; only the coefficients are adapted per pixel by a vectorised constrained quadratic solve (b ≥ 0, A ≥ 0, b + A ≤ 1), so the curve need not pass through the last encoder value and no timing or senescence parameter is adjusted. Selection on the 1,582,263 supervised Validation pixels (8,162,832 primary references): amplitude only with penalty 0.1 wins (RRMSE 21.121 %), ahead of basal plus amplitude 0.1 (21.124 %), basal plus amplitude 0.01 (24.73 %), amplitude 0.01 (25.64 %), basal plus amplitude 0.001 (25.86 %) and amplitude 0.001 (26.36 %). The frozen protocol (SHA-256 `48ff0a32…`) is written with `trainProfile.csv` and `validationCandidates.csv`; the Test run (`parametricEvaluationProtocol.json`) produced 0 predictions outside [0, 1] and exports `evaluatedParametricModel.json`, `parametricSummary.csv`, `parametricHorizonSummary.csv` and four figures. The notebook also reports the complementary-reference RRMSE (26.80 % pooled, 27.00 % in 2024, 26.60 % in 2025).

### 3.5.3 LightGBM direct multi-horizon regressors (`src/lightgbmBenchmark.py`, [`3_5_3_LightGBM.ipynb`](3_5_3_LightGBM.ipynb))

One booster per decoder bin (12 per experiment, 48 in total) on flattened inputs: nine NDVI bins; plus UTM easting, northing and sowing day of year for E2 and E4; plus seven agroclimatic variables per encoder bin (63 columns) for E3 and E4. Fixed settings: `objective=regression`, `learning_rate=0.05`, `min_data_in_leaf=100`, `lambda_l2=1.0`, `max_bin=255`, up to 1,000 rounds, early stopping after 50 rounds on primary observed Validation references of that bin. Tree capacity (`num_leaves` 31, 63 or 127) is selected on the within-field optimisation subsamples used for Seq2Seq by pooled Validation RRMSE, then the winner is refitted on the full supervised Train population (reconstructed targets) with early stopping repeated on full Validation. Selected and full-Validation RRMSE printed by the notebook: E1 31 leaves, 14.22 %; E2 127, 12.26 %; E3 63, 12.23 %; E4 127, 12.19 %. The notebook reported 0 predictions outside [0, 1] for all four experiments. This is a predefined benchmark search, not the Optuna budget used for Seq2Seq.

## Test results, primary references, 2024 + 2025 pooled

`7_Results/tables/ndvi_metrics_Both.csv`; Seq2Seq rows (seed 42) repeated for context.

| Model | R² | KGE | MAE | RMSE | RRMSE (%) | PBIAS (%) |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM E1 | 0.465 | 0.408 | 0.0961 | 0.1385 | 18.53 | +2.74 |
| LightGBM E2 | 0.705 | 0.622 | 0.0765 | 0.1029 | 13.77 | −0.23 |
| LightGBM E3 | 0.702 | 0.624 | 0.0767 | 0.1034 | 13.85 | −0.52 |
| LightGBM E4 | 0.689 | 0.606 | 0.0782 | 0.1056 | 14.14 | −0.38 |
| Parametric curve | 0.061 | 0.416 | 0.1450 | 0.1835 | 24.57 | −5.32 |
| Persistence | −0.785 | 0.062 | 0.2036 | 0.2530 | 33.87 | −12.49 |
| Climatological mean | 0.427 | 0.430 | 0.1050 | 0.1433 | 19.18 | +4.92 |
| Anchored climatology (supplementary) | −0.126 | 0.442 | 0.1513 | 0.2009 | 26.89 | −4.79 |
| Seq2Seq E1 / E2 / E3 / E4 | 0.433 / 0.708 / 0.640 / 0.706 | 0.470 / 0.695 / 0.679 / 0.797 | | | 19.09 / 13.70 / 15.20 / 13.74 | +5.50 / +1.66 / +3.35 / −0.75 |

By season, RRMSE (%) (`ndvi_metrics_2024.csv`, `ndvi_metrics_2025.csv`): LightGBM E1–E4 19.79 / 15.19 / 15.49 / 15.86 in 2024 and 17.17 / 12.17 / 11.95 / 12.14 in 2025; persistence 33.76 and 33.97; climatological mean 20.15 and 18.15; anchored climatology 27.04 and 26.74; parametric curve 24.09 and 25.03.

Equal-weight field-level means and paired field-cluster bootstrap contrasts between benchmarks and Seq2Seq are computed in 3.6 (`ndvi_all_field_estimates_Both.csv`, `ndvi_all_field_contrasts_Both.csv`).

![Benchmark metrics by decoder bin](../../7_Results/figures/benchmarkHorizonMetrics.png)

*RRMSE (upper) and KGE (lower) by decoder bin, 2024 and 2025 pooled, primary references: Seq2Seq E1–E4 (solid), LightGBM E1–E4 (dashed), parametric curve, persistence, climatological mean and anchored climatology (supplementary). Lower axis weekly bin 9–20, upper axis DAS. RRMSE, relative root mean square error; KGE, Kling–Gupta efficiency; DAS, days after sowing. LightGBM-only panels: [pooled](../../7_Results/figures/ndviHorizon_LightGBM_Both.png), [2024](../../7_Results/figures/ndviHorizon_LightGBM_2024.png), [2025](../../7_Results/figures/ndviHorizon_LightGBM_2025.png).*

## Run

Execute `3_5_3_LightGBM.ipynb` from the repository root with `ARTICLE_ROOT` set; it reads the compact dataset and sampling indices from 3.1, trains the four experiments in independent CPU processes (32 LightGBM threads each), evaluates on Test and exports `evaluatedLightGBMModels.json`, `lightgbmSummary.csv` and `lightgbmHorizonSummary.csv`. Completed experiments are reused after fingerprint verification. `3_5_1_Reference_models.ipynb` and `3_5_2_Parametric_curve.ipynb` run the same way on CPU only (no GPU), reuse the compact dataset after `verifyTemporalCompact`, and follow the same freeze-then-evaluate sequence through `freezeReferenceProtocol`/`evaluateReference` and `freezeParametricProtocol`/`evaluateParametric`, writing to `data/Reference_models` and `data/Parametric_curve` (about 1.20 GB and 0.40 GB of NumPy arrays). This folder's `figures/` directory is empty in this copy; the three notebooks save their figures there when executed, and the consolidated figures live in `7_Results/figures`.

## Validation

`python 3_NDVI_Seq2Seq_modelling/src/testReferenceModels.py`, `testParametricCurve.py` and `testLightGBMBenchmark.py` run synthetic `unittest` suites (the LightGBM one trains real small boosters) covering Train-only climatology, constrained curve adaptation, candidate selection and Test export integrity.

## References

- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P. (2019). Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture, 161, 305–311. doi:10.1016/j.compag.2018.04.028
- Hurtado, S. I., Quiroga, F., Maddio, R. A., Bucher, F., Easdale, M. H. (2026). Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence, 6, 398. doi:10.1007/s44163-026-01160-z
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E. (2024). Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing, 211, 244–261. doi:10.1016/j.isprsjprs.2024.04.011
- Benson, V., Robin, C., Requena-Mesa, C., Alonso, L., Carvalhais, N., Cortés, J., Gao, Z., Linscheid, N., Weynants, M., Reichstein, M. (2024). Multi-modal learning for geospatial vegetation forecasting. Proceedings of the IEEE/CVF CVPR, 27788–27799. doi:10.1109/CVPR52733.2024.02625
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22, 679–688. doi:10.1016/j.ijforecast.2006.03.001
- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology, 377, 80–91. doi:10.1016/j.jhydrol.2009.08.003
