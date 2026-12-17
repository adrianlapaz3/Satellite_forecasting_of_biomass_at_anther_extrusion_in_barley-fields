# 3.1. Horizon and dataset construction

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Purpose

Construct the compact, aligned dataset and reproducible development sampling shared by all experiments. Use nine encoder bins (0–62 DAS) and twelve decoder bins (63–146 DAS). Maintain separate observed targets, masks and reconstructed training targets. Test encoder reconstruction must not use observations after 62 DAS.

## Notebooks

- [`3_1_Horizon_construction.ipynb`](3_1_Horizon_construction.ipynb)
- [`3_1_2_Modeling_dataset_construction.ipynb`](3_1_2_Modeling_dataset_construction.ipynb)
## Modelling population

| Partition | Forecast field records | Supervised field records | Forecast pixel rows | Supervised pixel rows |
| --- | --- | --- | --- | --- |
| Train | 4,337 | 4,335 | 5,852,291 | 5,838,689 |
| Validation | 1,073 | 1,071 | 1,839,392 | 1,833,388 |
| Test | 2,909 | 2,908 | 4,339,558 | 4,335,867 |

Test contains 52,074,696 possible pixel-week forecasts (12 per forecast row). The primary observed reference mask retains 33,080,770 pairs. The optimization stage uses a fixed 10% development sample; full supervised rows are used for final training. Figures and diagnostics specific to dataset construction are embedded in the notebooks. No binary dataset is included in this repository.
