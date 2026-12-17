# 3.5. Benchmark models

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Purpose

Compare Seq2Seq with simple reference forecasts, a parametric seasonal trajectory and direct multi-horizon LightGBM regressors. The LightGBM alternatives use the same four encoder feature sets and twelve horizon-specific regressors per experiment (48 fitted regressors). The eight benchmark prediction sets share the Test reference population. Anchored climatology is supplementary.

## Test results

| Benchmark | RRMSE (%) | R² | KGE |
| --- | --- | --- | --- |
| LightGBM E1 | 19.43 | 0.420 | 0.403 |
| LightGBM E2 | 13.56 | 0.717 | 0.715 |
| LightGBM E3 | 13.85 | 0.705 | 0.701 |
| LightGBM E4 | 13.74 | 0.710 | 0.713 |
| Parametric curve | 24.45 | 0.081 | 0.414 |
| Persistence | 34.02 | -0.779 | 0.066 |
| Climatological mean | 19.49 | 0.416 | 0.419 |
| Anchored climatology (supplementary) | 26.96 | -0.117 | 0.437 |

## Notebooks

- [`3_5_1_Reference_models.ipynb`](3_5_1_Reference_models.ipynb)
- [`3_5_2_Parametric_curve.ipynb`](3_5_2_Parametric_curve.ipynb)
- [`3_5_3_LightGBM.ipynb`](3_5_3_LightGBM.ipynb)

## Figures

### Reference models

![Reference model diagnostic](figures/3_5_1_Reference_models_figure_03.png)

*Figure exported by the reference-model notebook.*

[Figure 1](figures/3_5_1_Reference_models_figure_01.png) · [Figure 2](figures/3_5_1_Reference_models_figure_02.png)

### Parametric curve

![Parametric curve diagnostic](figures/3_5_2_Parametric_curve_figure_04.png)

*Figure exported by the parametric-curve notebook.*

[Figure 1](figures/3_5_2_Parametric_curve_figure_01.png) · [Figure 2](figures/3_5_2_Parametric_curve_figure_02.png) · [Figure 3](figures/3_5_2_Parametric_curve_figure_03.png)

### LightGBM

![LightGBM diagnostic](figures/3_5_3_LightGBM_figure_01.png)

*Figure exported by the LightGBM notebook.*

Benchmark predictions, trained regressors and numerical artifacts are retained locally. The figure labels are descriptive of the source notebooks; exact panel interpretations should be checked before publication.
