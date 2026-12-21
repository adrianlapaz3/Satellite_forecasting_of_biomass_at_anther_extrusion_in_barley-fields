# 3.4. Experiment evaluation

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Protocol

The six frozen Seq2Seq networks of each experiment (primary seed 42; replicate seeds 11, 22, 33, 44, 55, trained in 3.3) are evaluated once on the Test partition. The temporal partition is: Train 2019–2023; Validation 2026 (Optuna search and stopping epoch; 357 of its 1,033 field-seasons share a polygon with a Train field, so it is a development set, not an independent hold-out); Test 2024 and 2025 entire. Because development includes 2026, the Test evaluation is retrospective rather than strictly forward in time. No model is fitted, selected or recalibrated on Test, and Test is not used to choose a seed.

Inputs are the nine causal encoder bins (0–62 DAS, M3 view). Forecasts are autoregressive over the twelve decoder bins (63–146 DAS) with no future covariates: E1 uses NDVI only; E2 adds UTM easting, northing and sowing day of year; E3 adds seven agroclimatic variables per encoder bin; E4 uses all of them. Forecasts are written for every Test row (4,339,664 pixels; 2,909 field-seasons: 1,686 in 2024 and 1,223 in 2025), including pixels without observed decoder references.

Metrics are pooled over valid observed pixel-bin positions (`src/metrics.py`): R², KGE, MAE, SMAPE, RMSE, RRMSE (denominator = mean observed NDVI), MBE and PBIAS (positive = overestimation). Imputed bins never enter the score. The primary reference mask (32,851,485 pixel-bins: 17,010,739 in 2024, 15,840,746 in 2025) defines the main results; the complementary (unfiltered) mask (34,703,554) is scored with the same predictions for the reference-screening sensitivity. Predictions are not clipped (`predictionClipping=False` in `evaluationProtocol.json`); the counts of predictions below 0 and above 1 (`belowZero`, `aboveOne`) are recorded in each seed's `result.json`, which is not bundled in this copy.

## Notebooks

- [`3_4_E1.ipynb`](3_4_E1.ipynb) · [`3_4_E2.ipynb`](3_4_E2.ipynb) · [`3_4_E3.ipynb`](3_4_E3.ipynb) · [`3_4_E4.ipynb`](3_4_E4.ipynb)

Each notebook verifies the training handoff (study protocol, selected configuration, training protocol, six seed artifacts) and the Test arrays before opening them, freezes `evaluationProtocol.json` (SHA-256 of Test files, model results and source code), evaluates every seed through `src/experimentEvaluation.py` and exports `evaluatedModels.json`. Per seed it writes `predictions.npy` (float32, compact Test row order), `aggregateMetrics.csv`, `horizonMetrics.csv`, `fieldMetrics.csv`, `fieldHorizonMetrics.csv` and `result.json`; seed 42 also writes `pixelMetrics.npy`. Execution mode is `load` (display saved artifacts) or `run` (`ARTICLE_EXECUTION_MODE`); set `ARTICLE_ROOT` to the repository root. The GPU launcher runs the four experiments as independent coordinators: `python 3_NDVI_Seq2Seq_modelling/src/runExperiments.py --stage evaluate --gpus 0,1,2,3`. The `data/` outputs are not bundled.

Primary-seed training summary recovered by the notebooks (best epoch, autoregressive Validation RRMSE): E1 34, 14.21 %; E2 10, 12.35 %; E3 8, 12.21 %; E4 5, 12.27 %.

## Test results, primary seed 42, primary references

Pooled 2024 + 2025 (`7_Results/tables/ndvi_metrics_Both.csv`):

| Experiment | R² | KGE | MAE | SMAPE (%) | RMSE | RRMSE (%) | MBE | PBIAS (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 0.433 | 0.470 | 0.0920 | 15.03 | 0.1426 | 19.09 | +0.041 | +5.50 |
| E2 | 0.708 | 0.695 | 0.0716 | 11.85 | 0.1024 | 13.70 | +0.012 | +1.66 |
| E3 | 0.640 | 0.679 | 0.0751 | 12.27 | 0.1135 | 15.20 | +0.025 | +3.35 |
| E4 | 0.706 | 0.797 | 0.0707 | 11.48 | 0.1027 | 13.74 | −0.006 | −0.75 |

By season (`ndvi_metrics_2024.csv`, `ndvi_metrics_2025.csv`):

| Experiment | 2024 RRMSE (%) | 2024 KGE | 2025 RRMSE (%) | 2025 KGE |
| --- | --- | --- | --- | --- |
| E1 | 20.61 | 0.456 | 17.42 | 0.486 |
| E2 | 15.32 | 0.656 | 11.83 | 0.746 |
| E3 | 18.15 | 0.598 | 11.45 | 0.782 |
| E4 | 15.53 | 0.731 | 11.65 | 0.875 |

Equal-weight field-level RRMSE of the primary seed (mean over eligible field-seasons, 95 % field-cluster bootstrap interval from 3.6; `ndvi_field_*_estimates.csv`): pooled, 2,908 fields: E1 18.93 [18.47, 19.40], E2 13.64 [13.31, 13.99], E3 14.80 [14.46, 15.18], E4 13.40 [13.10, 13.73]. 2024 (1,686 fields): 20.50, 15.07, 17.35, 14.81. 2025 (1,222 fields): 16.77, 11.65, 11.29, 11.45.

Reference screening (`ndvi_reference_screening.csv`): scoring the same predictions on the complementary mask raises pooled RRMSE for every experiment (E1 19.09 → 21.77; E2 13.70 → 16.05; E3 15.20 → 17.65; E4 13.74 → 15.63 %).

![Seq2Seq metrics by decoder bin](../../7_Results/figures/ndviHorizon_Seq2Seq_Both.png)

*Test metrics of the primary Seq2Seq models by decoder bin, 2024 and 2025 pooled. Panels: R², KGE, RRMSE, SMAPE, MBE, PBIAS; lines E1–E4; lower axis weekly bin 9–20, upper axis DAS. KGE, Kling–Gupta efficiency; RRMSE, relative root mean square error; SMAPE, symmetric mean absolute percentage error; MBE, mean bias error; PBIAS, percent bias; DAS, days after sowing. Seasonal versions: [2024](../../7_Results/figures/ndviHorizon_Seq2Seq_2024.png), [2025](../../7_Results/figures/ndviHorizon_Seq2Seq_2025.png).*

## Training-seed variability (replicates 11, 22, 33, 44, 55; descriptive)

`ndvi_seed_variability.csv`, primary references, mean ± SD over the five replicates:

| Experiment | Pooled RRMSE (%) | Pooled KGE | 2024 RRMSE (%) | 2025 RRMSE (%) |
| --- | --- | --- | --- | --- |
| E1 | 18.90 ± 0.50 | 0.482 ± 0.027 | 20.46 ± 0.57 | 17.18 ± 0.45 |
| E2 | 13.72 ± 0.32 | 0.704 ± 0.009 | 15.52 ± 0.43 | 11.61 ± 0.20 |
| E3 | 15.50 ± 0.85 | 0.678 ± 0.038 | 18.67 ± 1.25 | 11.42 ± 0.28 |
| E4 | 14.94 ± 0.90 | 0.737 ± 0.036 | 17.82 ± 1.45 | 11.27 ± 0.37 |

The primary seed 42 is prespecified, not selected on Test; see [`trainingSeedVariability.png`](../../7_Results/figures/trainingSeedVariability.png) in 7_Results for the replicate scatter. Seed spread is a training-variability measure and is distinct from the field-bootstrap uncertainty reported in 3.6.

## Validation

`python 3_NDVI_Seq2Seq_modelling/src/testExperimentEvaluation.py` runs synthetic `unittest` cases (no TensorFlow) for Test row alignment, reference masks and metric aggregation. Note that `src/testTargetReconstruction.py` is a byte-identical copy of `targetReconstruction.py`, not a test suite.

## References

- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology, 377, 80–91. doi:10.1016/j.jhydrol.2009.08.003
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22, 679–688. doi:10.1016/j.ijforecast.2006.03.001
- Goodwin, P., Lawton, R. (1999). On the asymmetry of the symmetric MAPE. International Journal of Forecasting, 15, 405–408. doi:10.1016/S0169-2070(99)00007-2
- Chai, T., Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? Arguments against avoiding RMSE in the literature. Geoscientific Model Development, 7, 1247–1250. doi:10.5194/gmd-7-1247-2014
- Moriasi, D. N., Arnold, J. G., Van Liew, M. W., Bingner, R. L., Harmel, R. D., Veith, T. L. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE, 50, 885–900. doi:10.13031/2013.23153
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E. (2024). Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing, 211, 244–261. doi:10.1016/j.isprsjprs.2024.04.011
- Katari, S., Bhowmik, T. K., Nair, S. S., Aravind, S., Nayak, A. R., Pankajakshan, P. (2022). Crop phenology stage forecasting and detection using NDVI time-series and LSTM. IGARSS 2022, 6264–6267. doi:10.1109/IGARSS46834.2022.9883407
