# 2. Satellite data preparation

[Repository overview](../README.md)

## Purpose

Build the common forecasting population, partition field-season records, screen satellite observations, reconstruct incomplete encoder sequences and prepare auxiliary inputs. Fit learned preprocessing parameters using development data as defined by each notebook; keep Test out of model fitting and model selection.

## Notebooks

- [`2_1_Data_splitting.ipynb`](2_1_Data_splitting.ipynb)
- [`2_2_Data_cleaning.ipynb`](2_2_Data_cleaning.ipynb)
- [`2_3_NDVI_gap_filling.ipynb`](2_3_NDVI_gap_filling.ipynb)
- [`2_4_Auxiliary_input_preparation.ipynb`](2_4_Auxiliary_input_preparation.ipynb)
- [`2_5_Forecasting_dataset_construction.ipynb`](2_5_Forecasting_dataset_construction.ipynb)
## Main results

The saved 2.5 notebook reports 8,319 forecast-eligible field records, 8,314 supervised field records and 4,335 fields used to fit final normalization parameters. The four experiments share a common modelling population. The historical 2.3 notebook documents a comparison of six reconstruction methods and selection of M3 (the simpler method within the protected LSD group); its numerical results represent that documented run, not a newly rerun comparison.

## Diagnostic figures

![Partition field counts](figures/partitionFieldCounts.png)

*Partition composition.*

![NDVI distributions before and after cleaning](figures/dataCleaning/retrospective_run03/ndviDistributionsBeforeAfterCleaning.png)

*Archived cleaning diagnostic; confirm current run before manuscript use.*

![Gap-filling method comparison](figures/gapFilling/retrospective/gapFillingMethodComparison.png)

*Archived reconstruction comparison.*

![Selected predictor correlations](figures/forecastingDatasets/retrospective/selectedPredictorCorrelation_combinedWeekly.png)

*Relationships among auxiliary inputs.*

## Interpretation and audit

Crop-domain flags, missing observations and reconstructed values must remain distinguishable. A new audit of suspicious early NDVI trajectories and out-of-range predictions is planned; no Test observations should be removed merely because models predict them poorly.

Continue to [NDVI modelling](../3_NDVI_Seq2Seq_modelling/README.md).
