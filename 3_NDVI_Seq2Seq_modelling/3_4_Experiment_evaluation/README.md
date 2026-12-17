# 3.4. Experiment evaluation

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Protocol

Evaluate the frozen recurrent models on Test 2024 and 2025 using the common primary observed reference mask. Report pooled pixel-week metrics and season-specific results; preserve predictions for further analysis. Do not use Test to choose a seed or tune hyperparameters.

## Primary seed 42

| Experiment | RRMSE (%) | RMSE | MAE | R² | KGE | PBIAS (%) |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 19.91 | 0.1484 | 0.0966 | 0.390 | 0.434 | +4.93 |
| E2 | 14.10 | 0.1051 | 0.0716 | 0.695 | 0.734 | +0.47 |
| E3 | 17.51 | 0.1305 | 0.0909 | 0.529 | 0.700 | -0.55 |
| E4 | 16.78 | 0.1251 | 0.0900 | 0.567 | 0.773 | -5.34 |

## Training-seed sensitivity (Test, descriptive)

| Experiment | Seeds | Mean RRMSE (%) | SD (pp) | Range (%) |
| --- | --- | --- | --- | --- |
| E1 | 6 | 19.40 | 0.37 | 18.88–19.91 |
| E2 | 6 | 14.01 | 0.48 | 13.23–14.58 |
| E3 | 6 | 16.68 | 0.78 | 15.87–17.60 |
| E4 | 6 | 16.15 | 1.44 | 14.96–18.79 |

## Notebooks

- [`3_4_E1.ipynb`](3_4_E1.ipynb)
- [`3_4_E2.ipynb`](3_4_E2.ipynb)
- [`3_4_E3.ipynb`](3_4_E3.ipynb)
- [`3_4_E4.ipynb`](3_4_E4.ipynb)

## Horizon figures

![E1 primary horizon metrics](figures/E1_primaryHorizonMetrics.png)

*Weekly prediction metrics for seed 42.*

[Replicate horizon RRMSE](figures/E1_replicateHorizonRRMSE.png)

![E2 primary horizon metrics](figures/E2_primaryHorizonMetrics.png)

*Weekly prediction metrics for seed 42.*

[Replicate horizon RRMSE](figures/E2_replicateHorizonRRMSE.png)

![E3 primary horizon metrics](figures/E3_primaryHorizonMetrics.png)

*Weekly prediction metrics for seed 42.*

[Replicate horizon RRMSE](figures/E3_replicateHorizonRRMSE.png)

![E4 primary horizon metrics](figures/E4_primaryHorizonMetrics.png)

*Weekly prediction metrics for seed 42.*

[Replicate horizon RRMSE](figures/E4_replicateHorizonRRMSE.png)

The outputs were recovered from actual saved evaluation artifacts. Individual observed and predicted values remain local; the displayed statistics do not replace those arrays.
