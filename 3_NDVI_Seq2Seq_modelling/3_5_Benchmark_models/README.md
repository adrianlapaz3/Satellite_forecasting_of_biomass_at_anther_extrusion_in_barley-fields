# Benchmark models

## Revised NDVI evaluation

A post hoc sowing-date review identified one field dated 9 December 2024. All 402 trajectories from this field were excluded from every configuration. The original record is preserved separately. The 2019–2023 training seasons and 2026 validation season are unchanged. The retrospective Test seasons are 2024 and 2025. The retained Test population contains 4,339,262 forecast trajectories and 4,335,474 supervised trajectories across 2,908 and 2,907 field-seasons, respectively.

The tables use primary observed references. Count denotes valid pixel-bin positions. Seq2Seq uses prespecified seed 42. Equal-field bootstrap contrasts and five-seed summaries are separate analyses.

### Both seasons

| model | count | R2 | KGE | MAE | SMAPE | RMSE | RRMSE | MBE | PBIAS |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 32847465 | -0.78494 | 0.06199 | 0.20365 | 31.92646 | 0.25301 | 33.86692 | -0.0933 | -12.48906 |
| Climatological_mean | 32847465 | 0.4274 | 0.43005 | 0.10499 | 16.76893 | 0.1433 | 19.18185 | 0.03673 | 4.91623 |
| Anchored_climatology | 32847465 | -0.12566 | 0.44153 | 0.15129 | 24.01618 | 0.20092 | 26.89473 | -0.0358 | -4.7925 |
| Parametric_curve | 32847465 | 0.06071 | 0.41552 | 0.14504 | 22.55831 | 0.18354 | 24.56759 | -0.03975 | -5.32089 |
| LightGBM_E1 | 32847465 | 0.46545 | 0.40834 | 0.09612 | 15.6262 | 0.13846 | 18.53349 | 0.02046 | 2.73838 |
| LightGBM_E2 | 32847465 | 0.70477 | 0.62229 | 0.07654 | 12.57352 | 0.1029 | 13.77344 | -0.00171 | -0.22907 |
| LightGBM_E3 | 32847465 | 0.70169 | 0.6239 | 0.07671 | 12.59466 | 0.10343 | 13.84512 | -0.00384 | -0.51435 |
| LightGBM_E4 | 32847465 | 0.689 | 0.60556 | 0.07822 | 12.85434 | 0.10561 | 14.13663 | -0.00283 | -0.37845 |

### 2024

| model | count | R2 | KGE | MAE | SMAPE | RMSE | RRMSE | MBE | PBIAS |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 17006719 | -0.60051 | 0.06361 | 0.19662 | 31.06983 | 0.24864 | 33.76048 | -0.06835 | -9.28002 |
| Climatological_mean | 17006719 | 0.42994 | 0.43043 | 0.10805 | 17.68541 | 0.14839 | 20.14832 | 0.04123 | 5.59758 |
| Anchored_climatology | 17006719 | -0.0267 | 0.45976 | 0.15 | 24.09019 | 0.19915 | 27.03962 | -0.01693 | -2.29882 |
| Parametric_curve | 17006719 | 0.18491 | 0.45648 | 0.13772 | 21.90991 | 0.17744 | 24.09258 | -0.0127 | -1.72394 |
| LightGBM_E1 | 17006719 | 0.45015 | 0.40082 | 0.10191 | 16.91668 | 0.14574 | 19.78793 | 0.02483 | 3.37069 |
| LightGBM_E2 | 17006719 | 0.67609 | 0.58739 | 0.08187 | 13.87477 | 0.11186 | 15.18758 | 0.00716 | 0.97257 |
| LightGBM_E3 | 17006719 | 0.6631 | 0.57339 | 0.08225 | 13.97981 | 0.11408 | 15.48921 | 0.00914 | 1.24151 |
| LightGBM_E4 | 17006719 | 0.64688 | 0.55483 | 0.08409 | 14.28915 | 0.11679 | 15.85765 | 0.00964 | 1.30851 |

### 2025

| model | count | R2 | KGE | MAE | SMAPE | RMSE | RRMSE | MBE | PBIAS |
|---|---|---|---|---|---|---|---|---|---|
| Persistence | 15840746 | -1.03286 | 0.07007 | 0.21119 | 32.84615 | 0.25762 | 33.96702 | -0.1201 | -15.83464 |
| Climatological_mean | 15840746 | 0.41979 | 0.4274 | 0.1017 | 15.78499 | 0.13763 | 18.14667 | 0.0319 | 4.20589 |
| Anchored_climatology | 15840746 | -0.25997 | 0.42568 | 0.15267 | 23.93671 | 0.20282 | 26.74139 | -0.05607 | -7.39227 |
| Parametric_curve | 15840746 | -0.10422 | 0.38078 | 0.15291 | 23.25442 | 0.18987 | 25.03408 | -0.0688 | -9.07089 |
| LightGBM_E1 | 15840746 | 0.4808 | 0.41566 | 0.08991 | 14.24074 | 0.13019 | 17.16606 | 0.01577 | 2.07916 |
| LightGBM_E2 | 15840746 | 0.73895 | 0.66714 | 0.07082 | 11.1765 | 0.09232 | 12.17223 | -0.01124 | -1.48184 |
| LightGBM_E3 | 15840746 | 0.74843 | 0.68771 | 0.07077 | 11.10755 | 0.09063 | 11.949 | -0.01778 | -2.34492 |
| LightGBM_E4 | 15840746 | 0.74012 | 0.66944 | 0.07191 | 11.31392 | 0.09211 | 12.14485 | -0.01621 | -2.1372 |

## Verified tables

- [ndvi_field](../3_6_Model_comparison/data/tables/ndvi_field.csv)
- [pairedFieldContrasts](../3_6_Model_comparison/data/tables/pairedFieldContrasts.csv)
- [fieldComparisonCoverage](../3_6_Model_comparison/data/tables/fieldComparisonCoverage.csv)
- [seedStatistics](../3_6_Model_comparison/data/tables/seedStatistics.csv)
- [referenceScreeningSensitivity](../3_6_Model_comparison/data/tables/referenceScreeningSensitivity.csv)

## Notebooks

- [3_5_1_Reference_models.ipynb](3_5_1_Reference_models.ipynb)
- [3_5_2_Parametric_curve.ipynb](3_5_2_Parametric_curve.ipynb)
- [3_5_3_LightGBM.ipynb](3_5_3_LightGBM.ipynb)

## References

- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P. (2019). Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture, 161, 305–311. doi:10.1016/j.compag.2018.04.028
- Hurtado, S. I., Quiroga, F., Maddio, R. A., Bucher, F., Easdale, M. H. (2026). Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence, 6, 398. doi:10.1007/s44163-026-01160-z
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E. (2024). Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing, 211, 244–261. doi:10.1016/j.isprsjprs.2024.04.011
- Benson, V., Robin, C., Requena-Mesa, C., Alonso, L., Carvalhais, N., Cortés, J., Gao, Z., Linscheid, N., Weynants, M., Reichstein, M. (2024). Multi-modal learning for geospatial vegetation forecasting. Proceedings of the IEEE/CVF CVPR, 27788–27799. doi:10.1109/CVPR52733.2024.02625
- Hyndman, R. J., Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22, 679–688. doi:10.1016/j.ijforecast.2006.03.001
- Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology, 377, 80–91. doi:10.1016/j.jhydrol.2009.08.003
