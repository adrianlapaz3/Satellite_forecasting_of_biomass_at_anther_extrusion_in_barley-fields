## Revised analytical population

After a post hoc review of sowing dates, the revised inventory contains 8,560 field-seasons. Of these, 8,318 support forecasts and 8,313 have observed decoder references. Forecast and supervised counts are 12,046,896 and 12,021,644 trajectories, respectively. The original study archive retains the excluded 2024 record. Training and validation arrays were verified against the original versions.

[Revised NDVI evaluation](../3_NDVI_Seq2Seq_modelling/3_4_Experiment_evaluation/README.md)

---

> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 2. Satellite data preparation

[Repository overview](../README.md)

## Purpose

Turn the weekly NDVI, weather and static descriptors of [module 1](../1_Satellite_data_acquisition/README.md) into the inputs of the forecasting experiments: freeze the temporal partition, screen the NDVI observations, reconstruct incomplete encoder trajectories (bins 0-8, 0-62 DAS), normalize the auxiliary inputs and assemble the model-ready datasets of experiments E1-E4. Every data-dependent parameter (crop-domain thresholds, IQR fences, missing-data pattern frequencies, climatologies, reconstruction bounds, normalization statistics) is estimated from the 2019-2023 training seasons only and then applied unchanged to validation and test.

![Workflow](../figures/SystemArchitecture_APAR_RUE.png)

*System architecture (manuscript Fig. 1). Flow from Sentinel-2 NDVI and auxiliary inputs through the LSTM Seq2Seq forecast to fAPARg, APAR and biomass at Z65. The diagram groups the work into six stages; the repository splits the same flow into seven modules, with this module corresponding to the data-preparation stage.*

## Notebooks

| Notebook | Output | Content |
| --- | --- | --- |
| [`2_1_Data_splitting.ipynb`](2_1_Data_splitting.ipynb) | `data/fieldPartitions.parquet`, manifest with assignment digest | Season-based partition and spatial-overlap diagnostics |
| [`2_2_Data_cleaning.ipynb`](2_2_Data_cleaning.ipynb) | `data/cleaningReports/` | Recovery of observed bins, crop-domain screen, IQR outlier treatment, eligibility |
| [`2_3_NDVI_gap_filling.ipynb`](2_3_NDVI_gap_filling.ipynb) | `data/gapFillingReports/`, `data/reconstructedNdvi/retrospective/` | Leave-one-year-out comparison of six reconstruction methods, final encoder reconstruction |
| [`2_4_Auxiliary_input_preparation.ipynb`](2_4_Auxiliary_input_preparation.ipynb) | `data/auxiliaryInputs/preliminary/` | Availability, correlation structure and normalization of weather and static inputs |
| [`2_5_Forecasting_dataset_construction.ipynb`](2_5_Forecasting_dataset_construction.ipynb) | `data/forecastingDatasets/retrospective/`, configuration manifest | Common E1-E4 population, final auxiliary normalization, field-sharded model-ready export |

Run from this directory with the project environment. Each notebook verifies the partition digest written by 2.1 before using any data; the export routines never overwrite an existing frozen output. Unit tests for the preprocessing functions live in [`src/test*.py`](src/).

## Partition (notebook 2.1)

Fields are assigned by growing season only: training 2019-2023 (4,575 field-seasons), validation 2026 (1,033), test 2024-2025 (2,953); 8,561 in total. Validation is used for hyperparameter search and early stopping in module 3. Assignment does not depend on data availability: 5 fields (3 training, 2 test) lack daily NDVI and are carried as missing.

![Partition field counts](figures/partitionFieldCounts.png)

*Partition field counts (notebook 2.1). Number of field-seasons per growing season and dataset subset (training 2019-2023, validation 2026, testing 2024-2025).*

Spatial recurrence across seasons is permitted and quantified without changing assignments. Two polygons are spatially identical when their intersection covers at least 50 % of the smaller one (equal-area CRS EPSG:6933). Of the 1,033 validation fields, 357 share an identical polygon with a training field; of the test fields, 542 of 1,717 (2024) and 473 of 1,236 (2025) share an identical polygon with a training field, and 669 and 491 with any training or validation field. Within training plus validation, 4,440 spatial components were found, most of them single fields (`figures/spatialGroupSizes.png`).

![Test spatial overlap](figures/testSpatialOverlap.png)

*Test spatial overlap (notebook 2.1). Cumulative share of test fields of 2024 and 2025 as a function of the percentage of their area covered by the union of training and validation polygons.*

## Cleaning and eligibility (notebook 2.2)

1. Observed weekly means are recovered by masking the bins interpolated in module 1 (`isInterpolated = 1`); bin 21 is dropped, leaving 21 bins (encoder 0-8, decoder 9-20).
2. Crop-domain screen on observed values: F1 excludes trajectories whose three early values (bins 0-2) all exceed 0.40; F2 excludes trajectories whose three late values (bins 13-15) are all below 0.40. The retrospective population is defined by F1 and F2 in all partitions. An early-only alternative F3 (low NDVI in bins 6-8) was calibrated against F2 on training, but no threshold met the target (80 % of F2 positives captured with at most 5 % extra exclusions; best capture 20 %), so F3 is disabled. Crop-domain retention is 96.2-99.6 % of pixels per season.
3. Admissible NDVI range 0.05-1.00. Bin-specific IQR fences (1.5 x IQR moderate, 3.0 x IQR severe) are estimated from the training crop-domain population and applied to all partitions; flagged values become missing, never clipped.
4. Forecast eligibility: at least two valid encoder observations. Development trajectories are also dropped when more than 30 % of encoder bins or more than three consecutive encoder bins are flagged; test trajectories are not subject to these two rules. Supervised eligibility adds at least one valid observed decoder target.

The before/after cleaning boxplots (`ndviDistributionsBeforeAfterCleaning.png`, the manuscript figure) and the other run diagnostics (threshold evaluation, IQR fences, outlier flags, retained trajectories, cleaned missing patterns) are saved by this notebook in `figures/dataCleaning/retrospective_run03/`; the pre-cleaning availability plots are in `figures/dataCleaning/`.

<p align="center"><img src="figures/dataCleaning/retrospective_run03/ndviDistributionsBeforeAfterCleaning.png" width="640" alt="NDVI distributions before and after cleaning"></p>

*NDVI distributions before and after cleaning (notebook 2.2, manuscript figure). Box plots of observed NDVI per weekly bin for the training, validation and test partitions, before (left) and after (right) the crop-domain screen and the IQR outlier treatment; blue, encoder bins 0-8; orange, decoder bins 9-20. NDVI, normalized difference vegetation index; IQR, interquartile range.*

## Gap filling (notebook 2.3)

Six methods reconstruct missing encoder bins; decoder observations are never used.

| Method | Leading / trailing gaps | Interior gaps |
| --- | --- | --- |
| M1 | constant extrapolation | linear interpolation |
| M2 | linear extrapolation | linear interpolation |
| M3 | pooled anchored climatology | linear interpolation |
| M4 | monthly anchored climatology | linear interpolation |
| M5 | constant pooled anomaly | pooled anomaly interpolation |
| M6 | constant monthly anomaly | monthly anomaly interpolation |

Evaluation is leave-one-year-out within the training seasons, with artificial gaps drawn from the empirical missing-data patterns of each fold and all parameters refitted per fold. A randomized complete block ANOVA on log annual weighted RMSE gave a significant method effect (F(5,20) = 81.33, p < 0.001). Fisher's protected LSD (0.041874 on the log scale) separated three groups: M3-M6 (geometric mean RMSE 0.0713-0.0728), M2 (0.0898) and M1 (0.0947). M5 was numerically best; M3 differs from it by 0.0179 on the log scale, below the LSD, and was selected by the prespecified parsimony rule (simplest method within the protected LSD of the best). M3 was then refitted on all five training seasons: the pooled climatology rises from 0.2576 (bin 0) to 0.7263 (bin 8), and bin-specific empirical bounds constrain reconstructed values only.

Final reconstructed population (read by notebook 2.5):

| Partition | Forecast-eligible pixels | Supervised pixels | Reconstructed values |
| --- | --- | --- | --- |
| Training 2019-2023 | 6,117,844 | 6,103,907 | 24,542,587 |
| Validation 2026 | 1,589,790 | 1,582,263 | 7,673,473 |
| Test 2024-2025 | 4,339,664 | 4,335,876 | 15,090,054 |

## Auxiliary inputs (notebook 2.4)

Weather inputs are restricted to bins 0-8; cumulative variables keep their accumulation from -10 DAS. All 8,561 field-seasons have weekly weather; the 5 fields without daily NDVI also lack static descriptors. Normalization is a z-score with training-only statistics (population standard deviation), after the transformation below. The notebook labels these parameters provisional: notebook 2.5 refits them on the common supervised training fields, and the provisional values are not used downstream.

| Input | Symbol | Transformation before z-score |
| --- | --- | --- |
| UTM easting, UTM northing | E, N | none |
| Sowing day of year | DOY | none |
| Mean temperature | T | none |
| Precipitation | PP | log(1 + x) |
| Solar radiation | Rs | none |
| Photoperiod | P | none |
| Cumulative precipitation | PPac | log(1 + x) |
| Cumulative growing degree days | GDDac | none |
| Photothermal quotient | Q | clip to training percentiles 1 and 99 |
| Photoperiod-thermal product | Qp | none (prepared here, excluded in 2.5) |

Training correlations are reported in the notebook (daily, weekly, bin-centred and combined). T and Qp are almost collinear (r = 0.99); coordinates correlate weakly with weather (|r| <= 0.16); DOY correlates with P (0.59) and Rs (0.42). All eleven inputs are retained at this preparation stage; notebook 2.5 drops Qp for its redundancy with T, so E3 and E4 carry seven agroclimatic variables (8 and 11 encoder features in total, see below). The preliminary correlation matrices are saved in `figures/auxiliaryInputs/preliminary/`.

## Forecasting datasets (notebook 2.5)

Notebook 2.5 joins the reconstructed NDVI of 2.3 with the raw weekly weather and static descriptors of 2.4 under the frozen partition of 2.1 and exports the model-ready dataset read by module 3. Encoder bins 0-8 (0-62 DAS) are the only predictive inputs; decoder bins 9-20 (63-146 DAS) provide the observed reference targets and their masks and are never reconstructed. Qp is excluded because its correlation with T is about +0.99 in the daily, weekly and bin-centred training diagnostics of 2.4 (a parsimony decision; Q is a distinct predictor and is kept). The feature order of each experiment is fixed before model development:

| Experiment | Encoder features (in order) | Sequential input | Flat input |
| --- | --- | --- | --- |
| E1 | NDVI | 9 x 1 | 9 |
| E2 | NDVI, E, N, DOY | 9 x 4 | 12 |
| E3 | NDVI, T, PP, Rs, P, PPac, GDDac, Q | 9 x 8 | 72 |
| E4 | NDVI, E, N, DOY, T, PP, Rs, P, PPac, GDDac, Q | 9 x 11 | 75 |

Forecast eligibility combines the definitive NDVI encoder eligibility of 2.3 with the availability of all selected auxiliary inputs; supervised eligibility adds at least one screened decoder target. Weekly weather is available for all 8,561 fields and static descriptors for 8,556, so the common population equals the NDVI-only population: 8,319 forecast-eligible fields and 8,314 supervised fields (97.11 % of the inventory), 12,047,298 forecast-eligible and 12,022,046 supervised pixel trajectories, identical for E1-E4 in every season. The supervised counts per partition are those of the gap-filling table above: 6,103,907 training trajectories from 4,396 fields, 1,582,263 validation trajectories from 1,010 fields, 2,527,893 (2024, 1,686 fields) and 1,807,983 (2025, 1,222 fields) test trajectories. Seasons 2020 and 2023 hold 69.67 % of the supervised training trajectories.

<p align="center"><img src="figures/forecastingDatasets/retrospective/commonSupervisedPopulation.png" width="720" alt="Common supervised population"></p>

*Common supervised population (notebook 2.5). Supervised pixel trajectories per growing season and partition for the NDVI-only population (grey) and the common E1-E4 population after the auxiliary availability requirement (blue). NDVI, normalized difference vegetation index.*

Final normalization parameters are fitted on the 4,396 common supervised training fields (96.09 % of the training inventory; nine weekly weather records and one static record per field, equal weight per field) and applied without re-estimation to validation and test. The transformations are those of the auxiliary-input table; the Q clip bounds are 0.380466 and 1.968709, and no predictor required the unit-scale fallback for near-constant inputs. Correlations of the selected predictors on this population (pooled weekly, bin-centred, combined and static) are saved in `figures/forecastingDatasets/retrospective/`: the strongest pooled pairs are Rs-P (0.743), Rs-Q (0.711) and T-Q (-0.669); the pooled associations of GDDac with P, Rs and PPac (0.548, 0.393, 0.404) disappear after centring within bin (-0.103, -0.136, -0.112), whereas T-GDDac rises from 0.185 to 0.425.

<p align="center"><img src="figures/forecastingDatasets/retrospective/selectedPredictorCorrelation_combinedWeekly.png" width="560" alt="Selected predictor correlation, combined weekly"></p>

*Selected predictor correlation, combined weekly (notebook 2.5). Pearson correlation among the seven agroclimatic predictors on their pooled weekly scale (bins 0-8) and the three static descriptors, computed on the common supervised training fields. T, mean temperature; PP, precipitation; Rs, solar radiation; P, photoperiod; PP_ac, cumulative precipitation; GDD_ac, cumulative growing degree days; Q, photothermal quotient; E, UTM easting; N, UTM northing; DOY, sowing day of year.*

The export is factorized and field-sharded: each pixel shard stores the nine reconstructed NDVI inputs, the retained cleaned observations, the reconstruction flags and the twelve-bin primary and complementary reference targets with Boolean masks (missing references stay NaN), while the 9 x 7 weather matrix and the static vector are stored once per field and expanded only when a batch is built. Before publication every readable NDVI field is validated (retained observations equal to their reconstructed inputs, finite values within the admissible range, unique pixel-bin keys, masks consistent with the observed values); the configuration manifest records the frozen assignment digest (`cc8ffcbd...1bcef`) and SHA-256 fingerprints of the upstream manifests, partition table, reconstruction summary and raw auxiliary tables. An existing destination is never overwritten.

## Output

Frozen partitions, cleaning and gap-filling reports, reconstructed encoder inputs, provisional normalization parameters and the model-ready forecasting datasets stay in local `data/` directories (not versioned). Crop-domain flags, missing observations and reconstructed values remain distinguishable in every export. Continue to [3. NDVI Seq2Seq modelling](../3_NDVI_Seq2Seq_modelling/README.md).

## References

- Chen, J., Jonsson, P., Tamura, M., Gu, Z., Matsushita, B., Eklundh, L., 2004. A simple method for reconstructing a high-quality NDVI time-series data set based on the Savitzky-Golay filter. Remote Sensing of Environment 91, 332-344. https://doi.org/10.1016/j.rse.2004.03.014 (cloud-induced NDVI valleys and time-series reconstruction)
- Google Earth Engine Developers, 2024. Harmonized Sentinel-2 MSI: MultiSpectral Instrument, Level-2A. https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- Rouse, J.W., Haas, R.H., Schell, J.A., Deering, D.W., Harlan, J.C., 1974. Monitoring the vernal advancement and retrogradation (green wave effect) of natural vegetation. NASA/GSFC Type III Final Report 371.
