## Revised analytical population

After a post hoc review of sowing dates, the revised inventory contains 8,560 field-seasons. Of these, 8,318 support forecasts and 8,313 have observed decoder references. Forecast and supervised counts are 12,046,896 and 12,021,644 trajectories, respectively. The original study archive retains the excluded 2024 record. Training and validation arrays were verified against the original versions.

[Revised NDVI evaluation](3_NDVI_Seq2Seq_modelling/3_4_Experiment_evaluation/README.md)

---

> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# Satellite forecasting of biomass at anther extrusion in barley fields

Research workflow behind the manuscript of the same title (Lapaz Olveira, Paruelo and Berger). Weekly Sentinel-2 NDVI of commercial malting barley fields in Uruguay is forecast from the first 62 days after sowing (DAS) with an LSTM sequence-to-sequence (Seq2Seq) model, and the forecast trajectory is propagated through an APAR–RUE chain (absorbed photosynthetically active radiation times radiation use efficiency) to estimate aboveground dry biomass at Zadoks 65 (Z65, anther extrusion).

Status, 20 December 2026. All seven modules have been executed under the temporal hold-out design described below (NDVI models retrained 18 December 2026; biomass, weekly maps and consolidated results rerun 20 December 2026). Every number in this file is read from the CSV tables written by module 7 (`7_Results/tables/`) and the figures are the PNG files written by modules 4 to 7 or the two static diagrams of the manuscript kept in `figures/`. The manuscript is being revised for resubmission; the numbers here supersede any earlier draft.

## Workflow

| Module | Scope | Main outputs |
| --- | --- | --- |
| [1. Satellite data acquisition](1_Satellite_data_acquisition/README.md) | Field inventory, Sentinel-2 NDVI at 20 m, NASA POWER weather, static descriptors | Daily NDVI per pixel, daily weather per field, field metadata |
| [2. Satellite data preparation](2_Satellite_data_preparation/README.md) | Temporal partition, quality control, gap filling, weekly encoder/decoder datasets | Normalized tensors and masks per partition |
| [3. NDVI Seq2Seq modelling](3_NDVI_Seq2Seq_modelling/README.md) | Hyperparameter search, training, evaluation, benchmark models, comparison | Trained models, decoder-bin and field-level metrics |
| [4. Biomass data acquisition](4_Biomass_data_acquisition/README.md) | Destructive sampling at Z65, point-level NDVI and weather series | 119 sampling points with observed biomass and encoder inputs |
| [5. Biomass estimation](5_Biomass_estimation/README.md) | fAPARg, PAR, APAR, RUE chain; forecast, benchmark and regression comparisons; sensitivity | Biomass metrics, bootstrap contrasts, endpoint and radiation sensitivity |
| [6. Weekly cumulative biomass](6_Weekly_cumulative_biomass/README.md) | Weekly cumulative biomass maps for one illustrative field | Pixel maps and trajectory for field 17999 |
| [7. Results](7_Results/README.md) | Consolidated tables and figures | `tables/*.csv`, `tables/*.tex`, `figures/*.png` |

![Workflow of the study](figures/SystemArchitecture_APAR_RUE.png)

*Workflow diagram of the manuscript, from data acquisition to Seq2Seq NDVI forecasting and APAR–RUE biomass estimation. The six modules and their numbered steps correspond to the folders and notebooks 1 to 6 listed above; module 7 only consolidates their tables and figures. NDVI, normalized difference vegetation index; Val., validation; Z65, Zadoks growth stage 65 (anther extrusion); Rs, global solar radiation; PAR, photosynthetically active radiation; fAPARg, fraction of PAR absorbed by green canopy tissue; APAR, absorbed PAR; AAPAR, accumulated APAR; RUE, radiation use efficiency; DAS, days after sowing.*

## Study design and temporal partition

Commercial malting barley fields monitored by Maltería Uruguay S.A. over the 2019 to 2026 growing seasons, each with polygon, sowing date and cultivar. Sentinel-2 Level-2A NDVI at 20 m is averaged into 7-day bins from sowing; the encoder covers bins 0–8 (0–62 DAS) and the decoder bins 9–20 (63–146 DAS). Destructive biomass at Z65 was measured at 119 Elementary Sampling Units in 2024 and 2025.

The partition is by growing season, so that no field-season of a test season contributes to any fitted quantity.

| Partition | Seasons | Field-seasons assigned (retained) | Pixel series | Role |
| --- | --- | ---: | ---: | --- |
| Training | 2019–2023 | 4,575 (4,399) | 6,117,844 | Model fitting; all preprocessing statistics (outlier limits, z-scores, climatologies, gap-filling selection) |
| Validation | 2026 | 1,033 (1,011) | 1,589,790 | Optuna hyperparameter search and early stopping |
| Test | 2024, 2025 | 2,953 (2,909) | 4,339,664 | NDVI evaluation; the 119 biomass points fall in these two seasons |

Assigned counts come from the partition report of notebook 2_1; retained counts are the fields that keep at least one forecast-eligible pixel series after the quality filters of module 2 (population table of notebook 2_5), and the pixel series are counted over them. The 2026 validation season is not spatially independent of training: 357 of its 1,033 field-seasons share an identical polygon with a 2019–2023 field. It is a validation set for selection, not a second test. An earlier design (random 80:20 split of 2020–2024 fields, 2025 as sole test season) was abandoned because a within-season validation did not control the generalization to unseen seasons; nothing from that design remains in the tables of this repository.

![Study area](4_Biomass_data_acquisition/figures/StudyArea.png)

*Study area with the commercial barley fields of the inventory and the destructive biomass sampling points of 2024 and 2025 in Uruguay.*

### Data sources

| Source | Data type | Variables |
| --- | --- | --- |
| Sentinel-2 (harmonized Level-2A, Google Earth Engine) | Multispectral imagery | B4, B8, QA60, NDVI |
| NASA POWER (daily point API, community AG) | Agroclimatic | T, PP, Rs, P, PPac, GDDac, Q (Qp is computed in module 1 but excluded from the encoder inputs in notebook 2_5); PAR = 0.48 Rs for the biomass chain only |
| Maltería Uruguay S.A. | Agronomic | Field polygons, sowing date, cultivar, UTM E and N, sowing DOY |
| Field sampling (INIA) | Biophysical | Fresh biomass, dry-matter fraction, dry aboveground biomass at Z65 |

T, mean temperature; PP, precipitation; Rs, global solar radiation; P, photoperiod; PPac, accumulated precipitation; GDDac, accumulated growing degree days (base 0 °C); Q, photothermal quotient Rs/T; Qp, photoperiod times daily GDD; DOY, day of year.

### Preprocessing and input normalization

Valley filter for cloud-induced drops, per-bin interquartile outlier limits from the training partition, exclusion of series above 0.4 NDVI in bins 0–2 (non-crop cover) and below 0.4 in bins 13–15 (failed crop, tracks, water). Missing encoder bins are filled by linear interpolation inside the series and by the pooled training climatology anchored to the series at the edges (method M3, selected by leave-one-year-out within training). Only observed decoder bins enter the evaluation. NDVI stays on its native scale; the auxiliary inputs are transformed and standardized with training statistics only.

| Variable | Transformation | Standardization |
| --- | --- | --- |
| E, N, DOY | none | z-score |
| T, Rs, P, GDDac | none | z-score |
| PP, PPac | log(1 + x) | z-score |
| Q | clip to [p1, p99] | z-score |

Qp was dropped from the encoder inputs in notebook 2_5 because its correlation with T is 0.99 at every aggregation level; the executed E3 and E4 therefore carry seven agroclimatic variables (the module-3 notebooks assert 8 and 11 encoder features). The figure below, produced by notebook 2_2, shows the NDVI distributions per bin before and after the observation-level cleaning.

![NDVI distributions before and after cleaning](2_Satellite_data_preparation/figures/dataCleaning/retrospective_run03/ndviDistributionsBeforeAfterCleaning.png)

*Distributions of observed weekly NDVI per bin before (left) and after (right) cleaning, for the training (2019–2023), validation (2026) and test (2024–2025) partitions. Boxes, interquartile range and median; whiskers, 1.5 interquartile ranges; points, values beyond the whiskers. Blue, encoder bins 0–8; orange, decoder bins 9–20; the dashed line marks the forecast issue at 62 DAS.*

## Seq2Seq NDVI forecasting

![LSTM Seq2Seq architecture](figures/seq2seqModel.png)

*LSTM-based Seq2Seq architecture in training (teacher forcing) and inference (autoregressive) modes. x_t, encoder NDVI input; h_t and s_t, encoder and decoder hidden states; c_t, cell state; y_t, reference decoder target; ŷ_t, predicted NDVI; T_in = 9 and T_out = 12 encoder and decoder lengths. LSTM, long short-term memory.*

| Configuration | Encoder inputs | Features per bin |
| --- | --- | ---: |
| E1 | NDVI | 1 |
| E2 | NDVI + static descriptors (E, N, DOY) | 4 |
| E3 | NDVI + agroclimatic variables (T, PP, Rs, P, PPac, GDDac, Q) | 8 |
| E4 | NDVI + static descriptors + agroclimatic variables | 11 |

Training: Huber loss (δ = 0.05), Adam, batch 2048, selection on the validation autoregressive RRMSE, no clipping of predictions. Hyperparameters were searched with Optuna (TPE sampler, seed 42, 25 trials on a 10 % subsample) over hidden size {32, 48, 64, 84, 128}, learning rate [1e-4, 2e-2] and L2 [1e-6, 1e-3], and the selected configuration was retrained on the full training partition with seed 42 and five replicate seeds (11, 22, 33, 44, 55). Selected values and best epochs are reported in the module-3 READMEs from the notebook outputs; a caveat worth reading there is that several replicates stopped after very few epochs under the 2026 validation.

Benchmarks trained or defined on the same partition and inputs: persistence of the last encoder value, climatological mean per bin, anchored climatology, a parametric curve fitted per series, and LightGBM with one booster per decoder bin for each of E1–E4.

## NDVI forecast results (test seasons 2024 and 2025)

Pooled metrics over the 32,851,485 observed decoder pixel-bins of the two test seasons (17,010,739 in 2024 and 15,840,746 in 2025). Seq2Seq rows are the seed-42 models. Source: `7_Results/tables/ndvi_metrics_Both.csv`.

| Model | R² | KGE | MAE | SMAPE (%) | RMSE | RRMSE (%) | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seq2Seq E1 | 0.43 | 0.47 | 0.092 | 15.0 | 0.143 | 19.09 | +5.5 |
| Seq2Seq E2 | 0.71 | 0.70 | 0.072 | 11.8 | 0.102 | 13.70 | +1.7 |
| Seq2Seq E3 | 0.64 | 0.68 | 0.075 | 12.3 | 0.114 | 15.20 | +3.4 |
| Seq2Seq E4 | 0.71 | 0.80 | 0.071 | 11.5 | 0.103 | 13.74 | -0.7 |
| LightGBM E1 | 0.47 | 0.41 | 0.096 | 15.6 | 0.138 | 18.53 | +2.7 |
| LightGBM E2 | 0.70 | 0.62 | 0.077 | 12.6 | 0.103 | 13.77 | -0.2 |
| LightGBM E3 | 0.70 | 0.62 | 0.077 | 12.6 | 0.103 | 13.85 | -0.5 |
| LightGBM E4 | 0.69 | 0.61 | 0.078 | 12.9 | 0.106 | 14.14 | -0.4 |
| Persistence | -0.78 | 0.06 | 0.204 | 31.9 | 0.253 | 33.87 | -12.5 |
| Climatological mean | 0.43 | 0.43 | 0.105 | 16.8 | 0.143 | 19.18 | +4.9 |
| Anchored climatology | -0.13 | 0.44 | 0.151 | 24.0 | 0.201 | 26.89 | -4.8 |
| Parametric curve | 0.06 | 0.42 | 0.145 | 22.6 | 0.184 | 24.57 | -5.3 |

RRMSE and KGE by test season (`ndvi_metrics_2024.csv`, `ndvi_metrics_2025.csv`):

| Model | RRMSE 2024 (%) | RRMSE 2025 (%) | RRMSE pooled (%) | KGE 2024 | KGE 2025 | KGE pooled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seq2Seq E1 | 20.61 | 17.42 | 19.09 | 0.46 | 0.49 | 0.47 |
| Seq2Seq E2 | 15.32 | 11.83 | 13.70 | 0.66 | 0.75 | 0.70 |
| Seq2Seq E3 | 18.15 | 11.45 | 15.20 | 0.60 | 0.78 | 0.68 |
| Seq2Seq E4 | 15.53 | 11.65 | 13.74 | 0.73 | 0.88 | 0.80 |
| LightGBM E1 | 19.79 | 17.17 | 18.53 | 0.40 | 0.42 | 0.41 |
| LightGBM E2 | 15.19 | 12.17 | 13.77 | 0.59 | 0.67 | 0.62 |
| LightGBM E3 | 15.49 | 11.95 | 13.85 | 0.57 | 0.69 | 0.62 |
| LightGBM E4 | 15.86 | 12.14 | 14.14 | 0.55 | 0.67 | 0.61 |
| Persistence | 33.76 | 33.97 | 33.87 | 0.06 | 0.07 | 0.06 |
| Climatological mean | 20.15 | 18.15 | 19.18 | 0.43 | 0.43 | 0.43 |
| Anchored climatology | 27.04 | 26.74 | 26.89 | 0.46 | 0.43 | 0.44 |
| Parametric curve | 24.09 | 25.03 | 24.57 | 0.46 | 0.38 | 0.42 |

![Metrics by decoder bin, Seq2Seq E1–E4](7_Results/figures/ndviHorizon_Seq2Seq_Both.png)

*Forecast metrics (R², KGE, RRMSE, SMAPE, MBE, PBIAS) per decoder bin and DAS for Seq2Seq E1–E4, pooled test seasons. A positive MBE or PBIAS means the forecast overestimates NDVI in that bin.*

![NDVI trajectory of one test pixel, Seq2Seq E1–E4](3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/figures/singlePixelNdviTimeSeries.png)

*NDVI trajectory of one test pixel (field 17999, 2025, pixel 1507) for Seq2Seq E1–E4 (seed 42): encoder input (blue, bins 0–8), observed decoder values (green, bins 9–20, absent where no screened observation exists), autoregressive forecast (red) and the encoder bin reconstructed by M3 (grey). Dotted line, forecast issue at 62 DAS; upper axis, bin boundaries in DAS. The pixel was selected before inspecting errors as the one of the field with the most observed decoder bins and the fewest reconstructed encoder bins (notebook 3.6).*

![Benchmark metrics by decoder bin](7_Results/figures/benchmarkHorizonMetrics.png)

*RRMSE and KGE per decoder bin and DAS for Seq2Seq E1–E4 (solid), LightGBM E1–E4 (dashed) and the parametric, persistence and climatological references, pooled test seasons, same observed pixel-bins.*

Replicate training with 5 seeds (mean ± SD; `ndvi_seed_variability.csv`):

| Configuration | RRMSE 2024 (%) | RRMSE 2025 (%) | RRMSE pooled (%) | KGE pooled |
| --- | --- | --- | --- | --- |
| E1 | 20.46 ± 0.57 | 17.18 ± 0.45 | 18.90 ± 0.50 | 0.48 ± 0.03 |
| E2 | 15.52 ± 0.43 | 11.61 ± 0.20 | 13.72 ± 0.32 | 0.70 ± 0.01 |
| E3 | 18.67 ± 1.25 | 11.42 ± 0.28 | 15.50 ± 0.85 | 0.68 ± 0.04 |
| E4 | 17.82 ± 1.45 | 11.27 ± 0.37 | 14.94 ± 0.90 | 0.74 ± 0.04 |

Field-level summary with equal field weights over the 2,908 test field-seasons with at least five observed decoder bins (of 2,909 field-seasons that survive the quality filters of module 2, out of the 2,953 in the partition) (`ndvi_all_field_estimates_Both.csv`, field-cluster bootstrap percentile intervals):

| Model | Fields | Mean field RRMSE (%) | Median (%) | 95 % CI |
| --- | ---: | ---: | ---: | --- |
| Seq2Seq E1 | 2,908 | 18.93 | 16.47 | [18.47, 19.40] |
| Seq2Seq E2 | 2,908 | 13.64 | 12.18 | [13.31, 13.99] |
| Seq2Seq E3 | 2,908 | 14.80 | 12.67 | [14.46, 15.18] |
| Seq2Seq E4 | 2,908 | 13.40 | 12.00 | [13.10, 13.73] |
| LightGBM E1 | 2,908 | 18.57 | 15.98 | [18.20, 18.94] |
| LightGBM E2 | 2,908 | 13.86 | 12.47 | [13.59, 14.14] |
| LightGBM E3 | 2,908 | 13.95 | 12.46 | [13.67, 14.25] |
| LightGBM E4 | 2,908 | 14.27 | 12.80 | [13.99, 14.57] |
| Persistence | 2,908 | 33.29 | 32.34 | [32.91, 33.68] |
| Climatological mean | 2,908 | 19.49 | 17.06 | [19.11, 19.86] |
| Anchored climatology | 2,908 | 25.71 | 23.40 | [25.32, 26.11] |
| Parametric curve | 2,908 | 23.85 | 22.51 | [23.52, 24.18] |

Paired field-level contrasts among the Seq2Seq configurations (`ndvi_field_Both_contrasts.csv`):

| Contrast | Difference (pp) | 95 % CI | Outcome |
| --- | ---: | --- | --- |
| E1 − E2 | +5.30 | [5.00, 5.61] | E2 lower |
| E1 − E3 | +4.13 | [3.80, 4.50] | E3 lower |
| E1 − E4 | +5.53 | [5.19, 5.90] | E4 lower |
| E2 − E3 | -1.17 | [-1.31, -1.02] | E2 lower |
| E2 − E4 | +0.24 | [0.10, 0.37] | E4 lower |
| E3 − E4 | +1.40 | [1.27, 1.53] | E4 lower |

Reading. Under the season-based partition the configurations with auxiliary inputs (E2, E4) match LightGBM on RRMSE and exceed it on KGE; E1 does not improve on the climatological mean. The 2024 season is harder than 2025 for every model. Field-level and pixel-level rankings agree.

## Biomass at Z65 through the APAR–RUE chain

Chain, identical for every NDVI source: weekly NDVI to daily by linear interpolation; fAPARg = min(1, 0.013·exp(4.48·NDVI)); PAR = 0.48·Rs; APAR = fAPARg·PAR; biomass = 10·RUE·ΣAPAR from sowing to the observed Z65 date, with RUE fixed at 2.50 g MJ⁻¹ and never fitted. Operational radiation is hybrid: NASA POWER observations through 62 DAS and the daily climatological mean (1984–2023, first valid year 1984) thereafter. Evaluation at 119 sampling points (64 in 2024, 55 in 2025; 80 fields), all in test seasons.

Comparison set: Seq2Seq E1–E4 and LightGBM E1–E4 through the chain; persistence, climatological mean, anchored climatology and parametric curve through the chain; the observed reconstructed NDVI trajectory with hybrid radiation (NDVI_obs) and with observed radiation (NDVI_obs + Rs_obs) as diagnostic ceilings; and direct cross-season regressions of biomass on early-season predictors (NDVI at 62 DAS, mean or sum of NDVI over 0–62 DAS, cumulative APAR to 62 DAS, and NDVI at 62 DAS plus the observed DAS of Z65). The regressions are fitted on one season and applied to the other; the last one is the endpoint-informed baseline that uses the same Z65 date the chain uses.

Pooled metrics (`biomass_metrics_Both.csv`; MAE, RMSE and MBE in kg ha⁻¹):

| Configuration | n | R² | KGE | MAE | MAPE (%) | RMSE | RRMSE (%) | PBIAS (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seq2Seq E1 | 119 | 0.44 | 0.62 | 1,129 | 15.3 | 1,405 | 18.54 | -7.6 |
| Seq2Seq E2 | 119 | 0.38 | 0.66 | 1,139 | 15.6 | 1,479 | 19.52 | -6.0 |
| Seq2Seq E3 | 119 | 0.32 | 0.65 | 1,203 | 16.5 | 1,548 | 20.43 | -4.1 |
| Seq2Seq E4 | 119 | 0.37 | 0.70 | 1,158 | 15.8 | 1,489 | 19.65 | -4.0 |
| LightGBM E1 | 119 | 0.12 | 0.49 | 1,433 | 18.4 | 1,765 | 23.29 | -15.0 |
| LightGBM E2 | 119 | 0.19 | 0.56 | 1,305 | 16.8 | 1,690 | 22.31 | -13.3 |
| LightGBM E3 | 119 | 0.18 | 0.55 | 1,313 | 16.9 | 1,700 | 22.44 | -13.2 |
| LightGBM E4 | 119 | 0.18 | 0.55 | 1,319 | 17.0 | 1,702 | 22.46 | -13.4 |
| Persistence | 119 | -2.24 | 0.39 | 2,908 | 39.5 | 3,378 | 44.58 | -36.2 |
| Climatological mean | 119 | -0.03 | 0.16 | 1,565 | 22.0 | 1,905 | 25.15 | -11.9 |
| Anchored climatology | 119 | -0.76 | 0.25 | 2,010 | 27.2 | 2,487 | 32.83 | -8.4 |
| Parametric curve | 119 | -1.45 | 0.20 | 2,372 | 30.6 | 2,938 | 38.77 | -16.2 |
| REG NDVI62 | 119 | 0.06 | 0.25 | 1,421 | 23.1 | 1,815 | 23.95 | +4.1 |
| REG mean NDVI | 119 | -0.56 | -0.35 | 1,866 | 29.8 | 2,342 | 30.91 | +1.3 |
| REG sum NDVI | 119 | -0.56 | -0.35 | 1,866 | 29.8 | 2,342 | 30.91 | +1.3 |
| REG cumulative APAR | 119 | -0.41 | -0.10 | 1,777 | 29.0 | 2,228 | 29.40 | +6.2 |
| REG NDVI62 + DAS Z65 | 119 | 0.20 | 0.39 | 1,289 | 20.6 | 1,683 | 22.21 | +3.3 |
| NDVI_obs | 119 | 0.57 | 0.80 | 969 | 13.6 | 1,236 | 16.31 | +4.9 |
| NDVI_obs + Rs_obs | 119 | 0.55 | 0.81 | 1,010 | 14.5 | 1,257 | 16.58 | +7.9 |

By season (`biomass_metrics_2024.csv`, `biomass_metrics_2025.csv`):

| Configuration | RRMSE 2024 (%) | RRMSE 2025 (%) | RRMSE pooled (%) | PBIAS 2024 (%) | PBIAS 2025 (%) | PBIAS pooled (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seq2Seq E1 | 18.28 | 18.64 | 18.54 | -6.8 | -8.4 | -7.6 |
| Seq2Seq E2 | 17.43 | 20.99 | 19.52 | -3.1 | -8.8 | -6.0 |
| Seq2Seq E3 | 18.06 | 22.09 | 20.43 | +0.7 | -8.9 | -4.1 |
| Seq2Seq E4 | 17.98 | 20.84 | 19.65 | +0.4 | -8.3 | -4.0 |
| LightGBM E1 | 21.75 | 24.37 | 23.29 | -13.0 | -17.0 | -15.0 |
| LightGBM E2 | 19.45 | 24.32 | 22.31 | -10.2 | -16.5 | -13.3 |
| LightGBM E3 | 19.17 | 24.72 | 22.44 | -9.7 | -16.7 | -13.2 |
| LightGBM E4 | 19.21 | 24.73 | 22.46 | -9.8 | -16.9 | -13.4 |
| Persistence | 45.12 | 43.84 | 44.58 | -39.5 | -32.9 | -36.2 |
| Climatological mean | 23.21 | 26.51 | 25.15 | -5.6 | -18.1 | -11.9 |
| Anchored climatology | 31.35 | 33.81 | 32.83 | -11.1 | -5.8 | -8.4 |
| Parametric curve | 34.79 | 41.58 | 38.77 | -11.7 | -20.7 | -16.2 |
| REG NDVI62 | 25.30 | 22.60 | 23.95 | +13.4 | -5.1 | +4.1 |
| REG mean NDVI | 32.76 | 29.07 | 30.91 | +18.0 | -15.2 | +1.3 |
| REG sum NDVI | 32.76 | 29.07 | 30.91 | +18.0 | -15.2 | +1.3 |
| REG cumulative APAR | 31.38 | 27.44 | 29.40 | +17.4 | -4.9 | +6.2 |
| REG NDVI62 + DAS Z65 | 23.61 | 20.82 | 22.21 | +15.9 | -9.2 | +3.3 |
| NDVI_obs | 17.49 | 15.15 | 16.31 | +9.3 | +0.5 | +4.9 |
| NDVI_obs + Rs_obs | 16.90 | 16.21 | 16.58 | +9.3 | +6.5 | +7.9 |

![Observed versus estimated biomass, Seq2Seq E1–E4](7_Results/figures/biomassObservedEstimated_Seq2Seq.png)

*Observed versus estimated dry aboveground biomass at Z65 for Seq2Seq E1–E4 under hybrid radiation, 2024 and 2025 points, 1:1 line and shared axis limits.*

Field-cluster bootstrap (2,000 resamples stratified by season, 80 fields pooled and 46 in 2025; `biomass_predictive_estimates_Both.csv`, `_2025.csv`):

| Configuration | RRMSE pooled (%) | 95 % CI | RRMSE 2025 (%) | 95 % CI 2025 |
| --- | ---: | --- | ---: | --- |
| Seq2Seq E1 | 18.54 | [16.36, 20.69] | 18.64 | [15.28, 21.87] |
| Seq2Seq E2 | 19.52 | [16.78, 22.32] | 20.99 | [16.96, 24.98] |
| Seq2Seq E3 | 20.43 | [17.42, 23.84] | 22.09 | [17.34, 27.10] |
| Seq2Seq E4 | 19.65 | [16.94, 22.60] | 20.84 | [16.58, 25.29] |
| LightGBM E1 | 23.29 | [20.88, 25.73] | 24.37 | [20.83, 27.75] |
| LightGBM E2 | 22.31 | [19.54, 25.12] | 24.32 | [20.31, 28.18] |
| LightGBM E3 | 22.44 | [19.60, 25.27] | 24.72 | [20.69, 28.65] |
| LightGBM E4 | 22.46 | [19.73, 25.28] | 24.73 | [20.77, 28.63] |
| Persistence | 44.58 | [40.12, 49.07] | 43.84 | [37.24, 49.86] |
| Climatological mean | 25.15 | [22.71, 27.64] | 26.51 | [23.41, 29.66] |
| Anchored climatology | 32.83 | [28.85, 36.80] | 33.81 | [28.29, 39.05] |
| Parametric curve | 38.77 | [34.22, 43.30] | 41.58 | [35.04, 47.93] |
| REG NDVI62 | 23.95 | [19.33, 29.67] | 22.60 | [18.58, 26.65] |
| REG mean NDVI | 30.91 | [24.61, 37.96] | 29.07 | [23.80, 34.70] |
| REG sum NDVI | 30.91 | [24.61, 37.96] | 29.07 | [23.80, 34.70] |
| REG cumulative APAR | 29.40 | [23.30, 37.46] | 27.44 | [22.19, 37.83] |
| REG NDVI62 + DAS Z65 | 22.21 | [17.64, 28.08] | 20.82 | [16.84, 25.28] |

Paired contrasts against the endpoint-informed regression, the fair simple baseline (`biomass_endpoint_matched_Both.csv`, `_2024.csv`, `_2025.csv`; Δ = RRMSE of the configuration minus RRMSE of the baseline, negative favours the Seq2Seq):

| Contrast | Pooled Δ (pp) | 95 % CI | Outcome | 2024 Δ | 95 % CI | Outcome | 2025 Δ | 95 % CI | Outcome |
| --- | ---: | --- | --- | ---: | --- | --- | ---: | --- | --- |
| E1 − REG NDVI62 + DAS Z65 | -3.67 | [-8.68, 0.10] | Not resolved | -5.33 | [-14.73, 1.17] | Not resolved | -2.18 | [-4.68, -0.21] | E1 lower |
| E2 − REG NDVI62 + DAS Z65 | -2.69 | [-7.24, 0.65] | Not resolved | -6.18 | [-15.33, 0.10] | Not resolved | +0.17 | [-2.18, 2.02] | Not resolved |
| E3 − REG NDVI62 + DAS Z65 | -1.78 | [-6.32, 1.30] | Not resolved | -5.55 | [-14.60, 0.22] | Not resolved | +1.27 | [-1.80, 3.83] | Not resolved |
| E4 − REG NDVI62 + DAS Z65 | -2.56 | [-7.22, 0.51] | Not resolved | -5.63 | [-14.56, 0.37] | Not resolved | +0.02 | [-2.76, 2.03] | Not resolved |

Selected paired contrasts against the other baselines (`biomass_predictive_contrasts_Both.csv`, `_2025.csv`):

| Contrast | Pooled Δ RRMSE (pp) | 95 % CI | Outcome | 2025 Δ (pp) | 95 % CI | Outcome |
| --- | ---: | --- | --- | ---: | --- | --- |
| E1 − Persistence | -26.04 | [-29.52, -22.57] | E1 lower | -25.20 | [-29.78, -20.45] | E1 lower |
| E1 − Climatological mean | -6.61 | [-8.75, -4.41] | E1 lower | -7.87 | [-10.61, -4.73] | E1 lower |
| E1 − LightGBM E2 | -3.77 | [-5.20, -2.26] | E1 lower | -5.68 | [-7.46, -3.80] | E1 lower |
| E1 − LightGBM E4 | -3.92 | [-5.41, -2.33] | E1 lower | -6.09 | [-7.97, -4.17] | E1 lower |
| E1 − REG NDVI62 | -5.41 | [-10.36, -1.58] | E1 lower | -3.96 | [-7.28, -1.20] | E1 lower |
| E2 − Persistence | -25.06 | [-28.23, -21.92] | E2 lower | -22.85 | [-27.17, -18.68] | E2 lower |
| E2 − Climatological mean | -5.63 | [-8.08, -3.08] | E2 lower | -5.51 | [-9.20, -1.71] | E2 lower |
| E2 − LightGBM E2 | -2.79 | [-3.86, -1.72] | E2 lower | -3.33 | [-4.81, -1.79] | E2 lower |
| E2 − LightGBM E4 | -2.95 | [-4.03, -1.85] | E2 lower | -3.74 | [-5.24, -2.17] | E2 lower |
| E2 − REG NDVI62 | -4.43 | [-9.16, -0.91] | E2 lower | -1.61 | [-4.98, 1.34] | Not resolved |
| E3 − Persistence | -24.15 | [-27.99, -20.48] | E3 lower | -21.75 | [-26.63, -17.01] | E3 lower |
| E3 − Climatological mean | -4.72 | [-7.66, -1.56] | E3 lower | -4.42 | [-9.09, 0.51] | Not resolved |
| E3 − LightGBM E2 | -1.88 | [-3.59, -0.13] | E3 lower | -2.23 | [-4.61, 0.34] | Not resolved |
| E3 − LightGBM E4 | -2.04 | [-3.73, -0.28] | E3 lower | -2.64 | [-5.08, -0.05] | E3 lower |
| E3 − REG NDVI62 | -3.52 | [-8.32, 0.34] | Not resolved | -0.51 | [-4.57, 3.42] | Not resolved |
| E4 − Persistence | -24.92 | [-28.39, -21.55] | E4 lower | -23.00 | [-27.32, -18.80] | E4 lower |
| E4 − Climatological mean | -5.49 | [-8.42, -2.38] | E4 lower | -5.67 | [-10.32, -0.92] | E4 lower |
| E4 − LightGBM E2 | -2.66 | [-4.44, -0.90] | E4 lower | -3.48 | [-5.89, -0.92] | E4 lower |
| E4 − LightGBM E4 | -2.81 | [-4.60, -1.02] | E4 lower | -3.89 | [-6.40, -1.30] | E4 lower |
| E4 − REG NDVI62 | -4.29 | [-9.17, -0.63] | E4 lower | -1.76 | [-5.44, 1.54] | Not resolved |

![Biomass predictive comparison](7_Results/figures/biomassPredictiveComparison.png)

*Point-pooled biomass RRMSE at Z65 under hybrid radiation for every configuration of the comparison set, both test seasons together: Seq2Seq (blue), LightGBM (orange), direct regressions (green) and reference models through the chain (grey). Intervals are in the bootstrap table above.*

Reading. Every Seq2Seq configuration resolves an advantage over persistence, the climatological mean and LightGBM through the chain, and E1, E2 and E4 over the regression on NDVI at 62 DAS alone. No configuration resolves an advantage over the regression that also uses the observed DAS of Z65, pooled or in 2024; in 2025 only E1 does. The chain with observed NDVI overestimates (positive PBIAS) while every forecast underestimates, and E1 has the lowest biomass RRMSE despite the worst NDVI forecast; this is consistent with variance shrinkage and compensating biases rather than with a better forecast, and biomass should not be used to select among configurations. With 119 points the intervals are wide.

Effective RUE diagnosed at each point from observed NDVI and observed radiation (g MJ⁻¹ APAR; `effective_rue.csv`), against the fixed 2.50:

| Season | n | Mean | Median | SD | Min | Max |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024 | 64 | 2.30 | 2.30 | 0.33 | 1.58 | 3.30 |
| 2025 | 55 | 2.36 | 2.30 | 0.34 | 1.66 | 3.11 |

Validation of the climatological radiation against observed NASA POWER radiation between 63 DAS and Z65 (daily values in MJ m⁻² d⁻¹, accumulated values in MJ m⁻²; `radiation_validation.csv`):

| Season | n | Daily RMSE | Daily MAE | Daily MBE | Accum. RMSE | Accum. MAE | Accum. MBE | Accum. PBIAS (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2024 | 64 | 5.53 | 4.85 | +0.06 | 35.1 | 29.1 | +4.4 | +0.53 |
| 2025 | 55 | 5.49 | 4.82 | -1.19 | 60.7 | 56.5 | -56.5 | -6.75 |

Sensitivity to the Z65 integration endpoint, pooled points, hybrid radiation (`z65_sensitivity_E1.csv` to `_E4.csv`; n falls at +14 d where the series ends before the shifted endpoint):

| Shift (d) | n | E1 RRMSE (%) | E2 RRMSE (%) | E3 RRMSE (%) | E4 RRMSE (%) | E1 PBIAS (%) | E2 PBIAS (%) | E3 PBIAS (%) | E4 PBIAS (%) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| -14 | 119 | 36.0 | 37.5 | 36.9 | 35.6 | -31.6 | -32.3 | -31.3 | -30.2 |
| -7 | 119 | 25.8 | 26.9 | 26.6 | 25.5 | -19.5 | -19.3 | -17.8 | -17.1 |
| -3 | 119 | 21.1 | 22.0 | 22.3 | 21.4 | -12.7 | -11.7 | -10.0 | -9.6 |
| 0 | 119 | 18.5 | 19.5 | 20.4 | 19.7 | -7.6 | -6.0 | -4.1 | -4.0 |
| +3 | 119 | 17.3 | 18.5 | 20.2 | 19.5 | -2.7 | -0.3 | +1.7 | +1.5 |
| +7 | 119 | 18.0 | 19.8 | 22.5 | 21.7 | +3.6 | +7.0 | +9.2 | +8.7 |
| +14 | 113 | 24.0 | 26.2 | 29.3 | 28.0 | +15.2 | +18.0 | +20.2 | +18.7 |

![Endpoint sensitivity](7_Results/figures/biomassEndpointSensitivity.png)

*Biomass RRMSE and PBIAS against displacement of the Z65 endpoint, by configuration and season.*

## Weekly cumulative biomass

![Weekly cumulative biomass maps, field 17999](7_Results/figures/weeklyCumulativeBiomass_17999_E3_seed42_w20.png)

*Weekly cumulative biomass across field 17999 for Seq2Seq E3 (seed 42) under hybrid radiation, weeks 0 to 19 on a common colour scale. Weeks 0–7 use the observed encoder NDVI, week 8 includes the transition to the first forecast anchor, weeks 9–19 use the forecast issued at 62 DAS, and week 18 contains the Z65 date of this 2025 field. The field, configuration and seed are illustrative, not selected by accuracy.*

Weekly summary over the 2,943 pixels of the field (`weekly_biomass_17999_E3_seed42_w20.csv`; P10 and P90 are spatial percentiles, not confidence limits; no destructive observation exists before Z65):

| Week | DAS | NDVI source | Mean AAPAR (MJ m⁻²) | Mean biomass (kg ha⁻¹) | P10 | P90 |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | 0–6 | observed encoder | 1.1 | 28 | 25 | 30 |
| 1 | 7–13 | observed encoder | 2.4 | 59 | 53 | 61 |
| 2 | 14–20 | observed encoder | 4.5 | 113 | 98 | 121 |
| 3 | 21–27 | observed encoder | 7.4 | 185 | 152 | 216 |
| 4 | 28–34 | observed encoder | 10.4 | 259 | 202 | 319 |
| 5 | 35–41 | observed encoder | 16.7 | 418 | 294 | 551 |
| 6 | 42–48 | observed encoder | 23.6 | 590 | 382 | 808 |
| 7 | 49–55 | observed encoder | 31.4 | 784 | 480 | 1,103 |
| 8 | 56–62 | encoder → forecast | 40.3 | 1,008 | 607 | 1,423 |
| 9 | 63–69 | Seq2Seq forecast | 53.4 | 1,335 | 833 | 1,841 |
| 10 | 70–76 | Seq2Seq forecast | 69.9 | 1,748 | 1,116 | 2,365 |
| 11 | 77–83 | Seq2Seq forecast | 88.9 | 2,222 | 1,454 | 2,960 |
| 12 | 84–90 | Seq2Seq forecast | 112.5 | 2,812 | 1,892 | 3,668 |
| 13 | 91–97 | Seq2Seq forecast | 139.6 | 3,491 | 2,413 | 4,467 |
| 14 | 98–104 | Seq2Seq forecast | 171.5 | 4,288 | 3,058 | 5,373 |
| 15 | 105–111 | Seq2Seq forecast | 204.8 | 5,121 | 3,762 | 6,295 |
| 16 | 112–118 | Seq2Seq forecast | 241.4 | 6,036 | 4,570 | 7,289 |
| 17 | 119–125 | Seq2Seq forecast | 281.0 | 7,025 | 5,461 | 8,335 |
| 18 | 126–132 | Seq2Seq forecast | 319.5 | 7,988 | 6,378 | 9,323 |
| 19 | 133–139 | Seq2Seq forecast | 356.8 | 8,920 | 7,308 | 10,241 |

## Supplementary figures in the repository

- `7_Results/figures/trainingSeedVariability.png`: test RRMSE of the five replicate seeds per configuration.
- `7_Results/figures/ndviHorizon_Seq2Seq_2024.png`, `ndviHorizon_Seq2Seq_2025.png`, `ndviHorizon_LightGBM_*.png`: metrics per decoder bin by season and for LightGBM.
- `7_Results/figures/pixelLevelRrmseMap_field_17999.png`: per-pixel RRMSE of the forecast trajectory over one field, E1–E4.
- `7_Results/figures/contrastes_pareados_overlap.png`: paired field-level RRMSE differences by overlap with training polygons.
- `7_Results/figures/effectiveRUE.png`: distribution of the effective RUE at the 119 points.
- `7_Results/figures/biomassObservedEstimated_LightGBM.png`, `biomassObservedEstimated_direct.png`, `biomassObservedEstimated_NDVI_benchmarks.png`, `biomassObservedEstimated_retrospective.png`: observed versus estimated biomass for the other NDVI sources.
- `7_Results/figures/weeklyBiomassTrajectory.png`: field-mean weekly trajectory with spatial percentiles.
- `4_Biomass_data_acquisition/figures/biomassDasDistribution.png`: distributions of observed biomass and DAS at Z65 by season.

## Caveats carried into the manuscript

- The 2026 validation season shares polygons with training fields (357 of 1,033) and its late bins may be incomplete at the download date; hyperparameters and stopping epochs depend on it.
- Several replicate trainings stopped after very few epochs; seed variability of E3 and E4 is larger than that of E2.
- The point-level encoder series of module 4 do not pass the field-median filter of module 1 and their valley filter runs after truncation at 62 DAS, unlike the training encoders.
- The radiation climatology is 1984–2023 (not 1981–2023) and underestimates accumulated radiation after 62 DAS in 2025.
- RUE 2.50 is a literature value; the effective RUE at the points averages 2.30–2.36.
- In biomass, no forecast configuration resolves an advantage over the endpoint-informed regression.
- The manuscript text still lists eight agroclimatic variables (including Qp) and 9 and 12 features for E3 and E4; the executed pipeline uses seven, 8 and 11, and clips Q at the 1st and 99th percentiles (the manuscript table says 2nd and 98th). The manuscript also describes point-level NDVI as the nearest valid pixel within a 60 m buffer, whereas the module-4 code samples the pixel containing the ESU centre.

## Reproducibility and data availability

The repository holds notebooks, source modules, derived tables and figures. Field polygons, management records, pixel series, trained weights, Optuna databases and point-level measurements are not included (`.gitignore` excludes every `data/` folder and model artifact); reproducing the numbers requires the confidential field database of Maltería Uruguay S.A. and the saved model artifacts. All notebooks of the seven modules are included (added on 21 December 2026: 2_5, 3_1_1, 3_1_2, 3_5_1, 3_5_2, 3_6 and 4_3); their manifests and `data/` outputs are not.

Before public release, check that embedded notebook outputs and spatial figures contain no restricted field information.

## References

### Problem and agronomic context

- Berger et al. (2024). OPTIFERT-N: Nueva herramienta para optimizar la fertilización nitrogenada en trigo. Revista INIA Uruguay, 42–46.
- Reussi Calvo et al. (2020). Canopy indices: a model to Estimate the Nitrogen Rate for Barley and Wheat. Journal of Soil Science and Plant Nutrition 20(4), 2419–2430. https://doi.org/10.1007/s42729-020-00307-w
- Reussi Calvo et al. (2022). Economic optimum nitrogen rate analysis for feed and malting barley. Crop Science 62(5), 1997-2010. https://doi.org/10.1002/csc2.20808
- Baethgen et al. (1995). Nitrogen fertilizer effects on growth, grain yield, and yield components of malting barley. Field Crops Research 43, 87–99. https://doi.org/10.1016/0378-4290(95)00034-N
- Cammarano et al. (2024). Impact of Nitrogen and Water on Barley Grain Yield and Malting Quality. Journal of Soil Science and Plant Nutrition. https://doi.org/10.1007/s42729-024-01999-0
- Alqudah and Schnurbusch (2017). Heading Date Is Not Flowering Time in Spring Barley. Frontiers in Plant Science 8, 896. https://doi.org/10.3389/fpls.2017.00896
- Zadoks et al. (1974). A decimal code for the growth stages of cereals. Weed Research 14(6), 415–421. https://doi.org/10.1111/j.1365-3180.1974.tb01084.x
- Fettell et al. (2010). Barley growth & development. Industry & Investment NSW.
- Locatelli et al. (2022). Genetic control of barley phenology in South American environments. Euphytica 218(5), 53. https://doi.org/10.1007/s10681-022-02993-2
- Miralles et al. (2021). Barley. Crop Physiology: Case Histories for Major Crops, 164–195. https://doi.org/10.1016/B978-0-12-819194-1.00004-9

### Satellite and meteorological data

- ESA (2019). Sentinel Online - ESA. https://sentinel.esa.int/web/sentinel/home
- Google Earth Engine Developers (2024). Harmonized Sentinel-2 MSI: MultiSpectral Instrument, Level-2A. https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- Rouse et al. (1974). Monitoring the vernal advancement and retrogradation (green wave effect) of natural vegetation. NASA Goddard Space Flight Center.
- NASA Langley Research Center (2026). POWER Daily Point Application Programming Interface, Agroclimatology Community. https://power.larc.nasa.gov/api/temporal/daily/point
- White et al. (2011). Evaluation of Satellite-Based, Modeled-Derived Daily Solar Radiation Data for the Continental United States. Agronomy Journal 103(4), 1242–1251. https://doi.org/10.2134/agronj2011.0038
- Allen et al. (1998). Meteorological Data. Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements, 29–64.
- Nalley et al. (2009). Photothermal quotient specifications to improve wheat cultivar yield component models. Agronomy Journal 101(3), 556–563. https://doi.org/10.2134/agronj2008.0137x
- Chen et al. (2004). A simple method for reconstructing a high-quality NDVI time-series data set based on the Savitzky–Golay filter. Remote Sensing of Environment 91(3--4), 332–344. https://doi.org/10.1016/j.rse.2004.03.014

### Sequence forecasting

- Sutskever et al. (2014). Sequence to sequence learning with neural networks. Advances in Neural Information Processing Systems 27, 3104–3112.
- Mu et al. (2023). An improved LSTM-Seq2Seq-based forecasting method for electricity load. Frontiers in Energy Research 10, 1093667. https://doi.org/10.3389/fenrg.2022.1093667
- Huber (1992). Robust estimation of a location parameter. Breakthroughs in statistics: Methodology and distribution, 492–518. https://doi.org/10.1007/978-1-4612-4380-9_35
- Kingma and Ba (2015). Adam: A Method for Stochastic Optimization. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980
- Akiba et al. (2019). Optuna: A next-generation hyperparameter optimization framework. Proceedings of the 25th ACM SIGKDD international conference on knowledge discovery & data mining, 2623–2631. https://doi.org/10.1145/3292500.3330701
- Berger et al. (2019). Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture 161, 305–311. https://doi.org/10.1016/j.compag.2018.04.028
- Ahmad et al. (2023). A machine-learning based ConvLSTM architecture for NDVI forecasting. International Transactions in Operational Research 30(4), 2025–2048. https://doi.org/10.1111/itor.12887
- Farbo et al. (2024). Forecasting corn NDVI through AI-based approaches using sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing 211, 244–261. https://doi.org/10.1016/j.isprsjprs.2024.04.011
- Hurtado et al. (2026). Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence 6(1), 398. https://doi.org/10.1007/s44163-026-01160-z
- Zhang et al. (2025). Multihorizon KPI forecasting in complex industrial processes: An adaptive encoder–decoder framework with partial teacher forcing. IEEE Transactions on Cybernetics 55(6), 2705–2718. https://doi.org/10.1109/TCYB.2025.3554475
- Li et al. (2024). Short-term ship roll motion prediction using the encoder–decoder Bi-LSTM with teacher forcing. Ocean Engineering 295, 116917. https://doi.org/10.1016/j.oceaneng.2024.116917
- Benson et al. (2024). Multi-modal Learning for Geospatial Vegetation Forecasting. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 27788-27799. https://doi.org/10.1109/CVPR52733.2024.02625
- Katari et al. (2022). Crop Phenology Stage Forecasting and Detection Using NDVI Time-Series and LSTM. IGARSS 2022 - 2022 IEEE International Geoscience and Remote Sensing Symposium, 6264–6267. https://doi.org/10.1109/IGARSS46834.2022.9883407

### APAR–RUE biomass estimation

- Monteith (1977). Climate and the efficiency of crop production in Britain. Philosophical Transactions of the Royal Society of London. B, Biological Sciences 281(980), 277–294. https://doi.org/10.1098/rstb.1977.0140
- Calera et al. (2004). Monitoring barley and corn growth from remote sensing data at field scale. International Journal of Remote Sensing 25(1), 97–109. https://doi.org/10.1080/0143116031000115319
- Campoy et al. (2023). Remote Sensing-based crop yield model at field and within-field scales in wheat and barley crops. European Journal of Agronomy 143, 126720. https://doi.org/10.1016/j.eja.2022.126720
- Mokhtari et al. (2021). Comparison of Three Different Satellite-Based Approaches for Aboveground Biomass Estimation. PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science 89, 33–47. https://doi.org/10.1007/s41064-020-00134-9
- Pellegrini et al. (2020). Simple regression models to estimate light interception in wheat crops with Sentinel-2 and a handheld sensor. Crop Science 60(3), 1607–1616. https://doi.org/10.1002/csc2.20129
- Di Bella et al. (2004). Effect of senescent leaves on NDVI-based estimates of fAPAR: Experimental and modelling evidences. International Journal of Remote Sensing 25(23), 5415–5427. https://doi.org/10.1080/01431160412331269724
- Christensen and Goudriaan (1993). Deriving light interception and biomass from spectral reflectance ratio. Remote Sensing of Environment 43(1), 87–95. https://doi.org/10.1016/0034-4257(93)90066-7
- Goyne et al. (1993). Radiation interception, radiation use efficiency and growth of barley cultivars. Australian Journal of Agricultural Research 44(6), 1351–1366. https://doi.org/10.1071/AR9931351
- Jamieson et al. (1995). Drought effects on biomass production and radiation-use efficiency in barley. Field Crops Research 43(2), 77-86. https://doi.org/10.1016/0378-4290(95)00042-O
- Kemanian et al. (2004). Variability of Barley Radiation-Use Efficiency. Crop Science 44(5), 1662-1672. https://doi.org/10.2135/cropsci2004.1662
- Sadras et al. (2016). Radiation Interception, Radiation Use Efficiency and Crop Productivity. Principles of Agronomy for Sustainable Agriculture, 169–188. https://doi.org/10.1007/978-3-319-46116-8_13
- Dong et al. (2017). Deriving Maximum Light Use Efficiency From Crop Growth Model and Satellite Data to Improve Crop Biomass Estimation. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 10(1), 104–117. https://doi.org/10.1109/JSTARS.2016.2605303
- Perry et al. (2022). Spatial and Temporal Biomass and Growth for Grain Crops Using NDVI Time Series. Remote Sensing 14(13), 3071. https://doi.org/10.3390/rs14133071
- Meng et al. (2013). Generation of high spatial and temporal resolution NDVI and its application in crop biomass estimation. International Journal of Digital Earth 6(3), 203–218. https://doi.org/10.1080/17538947.2011.623189
- Zheng et al. (2016). Mapping Winter Wheat Biomass and Yield Using Time Series Data Blended from PROBA-V 100- and 300-m S1 Products. Remote Sensing 8(10), 824. https://doi.org/10.3390/rs8100824
- Durgun et al. (2016). Testing the Contribution of Stress Factors to Improve Wheat and Maize Yield Estimations Derived from Remotely-Sensed Dry Matter Productivity. Remote Sensing 8(3), 170. https://doi.org/10.3390/rs8030170

### Field sampling

- Baret et al. (2003). VALERI: A Network of Sites and a Methodology for the Validation of Land Satellite Products. http://w3.avignon.inra.fr/valeri/documents/
- Garrigues et al. (2002). Comparing VALERI Sampling Schemes to Better Represent High Spatial Resolution Satellite Pixel from Ground Measurements: How to Characterize an ESU. http://www.avignon.inra.fr/valeri/methodology/samplingschemes.pdf

### Evaluation and inference

- Gupta et al. (2009). Decomposition of the mean squared error and NSE: Implications for improving hydrological modelling. Journal of Hydrology 377(1--2), 80–91. https://doi.org/10.1016/j.jhydrol.2009.08.003
- Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting 22(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Goodwin and Lawton (1999). On the asymmetry of the symmetric MAPE. International Journal of Forecasting 15(4), 405–408. https://doi.org/10.1016/S0169-2070(99)00007-2
- Chai and Draxler (2014). Root mean square error (RMSE) or mean absolute error (MAE)? – Arguments against avoiding RMSE in the literature. Geoscientific Model Development 7(3), 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014
- Moriasi et al. (2007). Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE 50(3), 885–900. https://doi.org/10.13031/2013.23153
- Davison and Hinkley (1997). Bootstrap Methods and Their Application. Cambridge University Press. https://doi.org/10.1017/CBO9780511802843
- Efron and Tibshirani (1993). An Introduction to the Bootstrap. Chapman and Hall. https://doi.org/10.1201/9780429246593
- Cameron et al. (2008). Bootstrap-based improvements for inference with clustered errors. The Review of Economics and Statistics 90(3), 414–427. https://doi.org/10.1162/rest.90.3.414
