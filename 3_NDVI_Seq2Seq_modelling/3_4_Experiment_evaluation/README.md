# Experiment evaluation

## Revised NDVI evaluation

A post hoc sowing-date review identified one field dated 9 December 2024. All 402 trajectories from this field were excluded from every configuration. The original record is preserved separately. The 2019–2023 training seasons and 2026 validation season are unchanged. The retrospective Test seasons are 2024 and 2025. The retained Test population contains 4,339,262 forecast trajectories and 4,335,474 supervised trajectories across 2,908 and 2,907 field-seasons, respectively.

The tables use primary observed references. Count denotes valid pixel-bin positions. Seq2Seq uses prespecified seed 42. Equal-field bootstrap contrasts and five-seed summaries are separate analyses.

### Both seasons

| model | count | R2 | KGE | MAE | SMAPE | RMSE | RRMSE | MBE | PBIAS |
|---|---|---|---|---|---|---|---|---|---|
| E1 | 32847465 | 0.43283 | 0.47045 | 0.092 | 15.02638 | 0.14262 | 19.09069 | 0.04106 | 5.49581 |
| E2 | 32847465 | 0.70873 | 0.69507 | 0.07157 | 11.83776 | 0.10221 | 13.68088 | 0.01249 | 1.67242 |
| E3 | 32847465 | 0.64135 | 0.6794 | 0.07508 | 12.2655 | 0.11341 | 15.18093 | 0.02511 | 3.36138 |
| E4 | 32847465 | 0.70719 | 0.79756 | 0.07066 | 11.47077 | 0.10248 | 13.71695 | -0.00553 | -0.74018 |

### 2024

| model | count | R2 | KGE | MAE | SMAPE | RMSE | RRMSE | MBE | PBIAS |
|---|---|---|---|---|---|---|---|---|---|
| E1 | 17006719 | 0.40359 | 0.4559 | 0.10005 | 16.56669 | 0.15178 | 20.60877 | 0.04482 | 6.08557 |
| E2 | 17006719 | 0.67178 | 0.65559 | 0.07797 | 13.23457 | 0.1126 | 15.28839 | 0.02074 | 2.81663 |
| E3 | 17006719 | 0.53866 | 0.59797 | 0.08711 | 14.48762 | 0.13349 | 18.12548 | 0.04894 | 6.64433 |
| E4 | 17006719 | 0.66317 | 0.73083 | 0.07622 | 12.64972 | 0.11407 | 15.48765 | 0.01978 | 2.68577 |

### 2025

| model | count | R2 | KGE | MAE | SMAPE | RMSE | RRMSE | MBE | PBIAS |
|---|---|---|---|---|---|---|---|---|---|
| E1 | 15840746 | 0.46563 | 0.48606 | 0.08337 | 13.3727 | 0.13208 | 17.41502 | 0.03702 | 4.88096 |
| E2 | 15840746 | 0.75343 | 0.74564 | 0.0647 | 10.33814 | 0.08972 | 11.82964 | 0.00364 | 0.47954 |
| E3 | 15840746 | 0.76906 | 0.78176 | 0.06217 | 9.87983 | 0.08683 | 11.44873 | -0.00046 | -0.06126 |
| E4 | 15840746 | 0.76087 | 0.87544 | 0.06471 | 10.20504 | 0.08836 | 11.64989 | -0.0327 | -4.3119 |

## Verified tables

- [ndvi_field](../3_6_Model_comparison/data/tables/ndvi_field.csv)
- [pairedFieldContrasts](../3_6_Model_comparison/data/tables/pairedFieldContrasts.csv)
- [fieldComparisonCoverage](../3_6_Model_comparison/data/tables/fieldComparisonCoverage.csv)
- [seedStatistics](../3_6_Model_comparison/data/tables/seedStatistics.csv)
- [referenceScreeningSensitivity](../3_6_Model_comparison/data/tables/referenceScreeningSensitivity.csv)

## Notebooks

- [3_4_E1.ipynb](3_4_E1.ipynb)
- [3_4_E2.ipynb](3_4_E2.ipynb)
- [3_4_E3.ipynb](3_4_E3.ipynb)
- [3_4_E4.ipynb](3_4_E4.ipynb)

## References

- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology, 377, 80–91. doi:10.1016/j.jhydrol.2009.08.003
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22, 679–688. doi:10.1016/j.ijforecast.2006.03.001
- Goodwin, P., Lawton, R. (1999). On the asymmetry of the symmetric MAPE. International Journal of Forecasting, 15, 405–408. doi:10.1016/S0169-2070(99)00007-2
- Chai, T., Draxler, R. R. (2014). Root mean square error (RMSE) or mean absolute error (MAE)? Arguments against avoiding RMSE in the literature. Geoscientific Model Development, 7, 1247–1250. doi:10.5194/gmd-7-1247-2014
- Moriasi, D. N., Arnold, J. G., Van Liew, M. W., Bingner, R. L., Harmel, R. D., Veith, T. L. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE, 50, 885–900. doi:10.13031/2013.23153
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E. (2024). Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing, 211, 244–261. doi:10.1016/j.isprsjprs.2024.04.011
- Katari, S., Bhowmik, T. K., Nair, S. S., Aravind, S., Nayak, A. R., Pankajakshan, P. (2022). Crop phenology stage forecasting and detection using NDVI time-series and LSTM. IGARSS 2022, 6264–6267. doi:10.1109/IGARSS46834.2022.9883407
