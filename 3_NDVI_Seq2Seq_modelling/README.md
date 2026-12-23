## Revised analytical population

After a post hoc review of sowing dates, the revised inventory contains 8,560 field-seasons. Of these, 8,318 support forecasts and 8,313 have observed decoder references. Forecast and supervised counts are 12,046,896 and 12,021,644 trajectories, respectively. The original study archive retains the excluded 2024 record. Training and validation arrays were verified against the original versions.

[Revised NDVI evaluation](3_4_Experiment_evaluation/README.md)

---

> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 3. NDVI Seq2Seq modelling

[Repository overview](../README.md)

## Scope

This module forecasts the Sentinel-2 NDVI trajectory of every 20 m pixel in a barley field from the first nine weekly bins after sowing (bins 0–8, 0–62 DAS) to the following twelve bins (bins 9–20, 63–146 DAS). The forecaster is an LSTM encoder–decoder (Seq2Seq). The encoder reads the input sequence and passes its final cell and hidden states as a context vector to the decoder, which emits one NDVI value per bin. Training uses teacher forcing on jointly reconstructed development trajectories; inference is autoregressive, each predicted bin feeding the next step, with no future covariates in the decoder. The loss is Huber (delta 0.05) with L2 weight regularization, optimized with Adam at batch size 2,048, for at most 100 epochs, with learning-rate halving on plateau (factor 0.5, patience 10, at most 5 reductions) and early stopping (patience 5, minimum improvement 0.01 RRMSE points). Hyperparameters and the stopping epoch are selected on the autoregressive RRMSE of the Validation partition.

![Seq2Seq model](../figures/seq2seqModel.png)

*Figure: LSTM Seq2Seq model. Upper panel, training model with teacher forcing (observed y fed to the decoder); lower panel, inference model with autoregressive feedback of the predictions. LSTM, long short-term memory; z = (c_n, h_n), context vector.*

## Experiments

| Experiment | Encoder inputs | Features |
| --- | --- | --- |
| E1 | NDVI | 1 |
| E2 | NDVI + UTM easting, UTM northing, sowing day of year | 4 |
| E3 | NDVI + weekly agroclimatic variables (mean temperature, precipitation, solar radiation, photoperiod, cumulative precipitation, cumulative growing degree days, photothermal quotient) | 8 |
| E4 | NDVI + static descriptors + agroclimatic variables | 11 |

Feature lists are read from `datasetConfiguration.json` (`experimentFeatures`), as printed in notebooks 3.3 and 3.4. The decoder input is always the previous NDVI value (one feature).

## Data partition (temporal protocol, run of 18 December 2026)

| Partition | Seasons | Field-seasons assigned (retained) | Pixels | Supervised trajectories |
| --- | --- | --- | --- | --- |
| Train | 2019–2023 | 4,575 (4,399) | 6,117,844 | 6,103,907 |
| Validation | 2026 | 1,033 (1,011) | 1,589,790 | 1,582,263 |
| Test | 2024–2025 | 2,953 (2,909) | 4,339,664 | observed decoder pixel-bins: 32,851,485 |

Retained field-seasons are those with at least one forecast-eligible pixel series after the module-2 filters (population table of notebook 2.5). Train fits weights; Validation (2026) selects hyperparameters (3.2) and the stopping epoch (3.3) and is therefore part of development, not an independent set. Spatial overlap between seasons is allowed and reported: 490 of the 1,033 validation fields overlap a training field and 357 share an identical polygon (notebook 2.1). Because 2026 is used in development, the evaluation on 2024–2025 is retrospective rather than a strictly forward-in-time forecast. Earlier results from the random 80:20 field split (2025 as sole test season) are superseded and must not be mixed with the numbers below.

## Stages

| Stage | Role | Notebooks bundled here |
| --- | --- | --- |
| [3.1 Horizon and dataset construction](3_1_Horizon_construction/README.md) | Horizons, compact arrays, reconstructed targets, 10 % development sample | `3_1_1_Horizon_construction`, `3_1_2_Modeling_dataset_construction` |
| [3.2 Hyperparameter optimization](3_2_Hyperparameter_optimization/README.md) | Optuna TPE, 25 trials per experiment on the 10 % sample | `3_2_E1`–`3_2_E4` |
| [3.3 Model training](3_3_Model_training/README.md) | Final fit per experiment, seed 42 plus five replicates | `3_3_E1`–`3_3_E4` |
| [3.4 Experiment evaluation](3_4_Experiment_evaluation/README.md) | Autoregressive Test forecasts and metrics | `3_4_E1`–`3_4_E4` |
| [3.5 Benchmark models](3_5_Benchmark_models/README.md) | Persistence, climatologies, parametric curve, LightGBM | `3_5_1_Reference_models`, `3_5_2_Parametric_curve`, `3_5_3_LightGBM` |
| [3.6 Model comparison](3_6_Model_comparison/README.md) | Paired field contrasts, seed and overlap diagnostics | `3_6_Model_comparison` |

## Test results, pooled 2024–2025 (primary seed 42)

Pixel-bin metrics on the 32,851,485 observed decoder references, from `7_Results/tables/ndvi_metrics_Both.csv`. Per-season tables (`ndvi_metrics_2024.csv`, `ndvi_metrics_2025.csv`), seed variability and field-level contrasts are documented in [module 7](../7_Results/README.md).

| Model | RRMSE (%) | KGE | Model | RRMSE (%) | KGE |
| --- | --- | --- | --- | --- | --- |
| Seq2Seq E1 | 19.09 | 0.47 | LightGBM E1 | 18.53 | 0.41 |
| Seq2Seq E2 | 13.70 | 0.70 | LightGBM E2 | 13.77 | 0.62 |
| Seq2Seq E3 | 15.20 | 0.68 | LightGBM E3 | 13.85 | 0.62 |
| Seq2Seq E4 | 13.74 | 0.80 | LightGBM E4 | 14.14 | 0.61 |
| Persistence | 33.87 | 0.06 | Climatological mean | 19.18 | 0.43 |
| Anchored climatology | 26.89 | 0.44 | Parametric curve | 24.57 | 0.42 |

Across five replicate seeds the pooled Test RRMSE is 18.90 ± 0.50 (E1), 13.72 ± 0.32 (E2), 15.50 ± 0.85 (E3) and 14.94 ± 0.90 (E4) (`ndvi_seed_variability.csv`). These are NDVI results only; the biomass comparison against regression baselines is handled in modules 5–7 and is not settled here.

![Seq2Seq horizon metrics](../7_Results/figures/ndviHorizon_Seq2Seq_Both.png)

*Figure: Seq2Seq Test metrics by decoder bin (9–20) and DAS, experiments E1–E4, pooled 2024–2025. Panels: R², KGE, RRMSE, SMAPE, MBE, PBIAS. DAS, days after sowing; KGE, Kling–Gupta efficiency; RRMSE, relative root mean square error; SMAPE, symmetric mean absolute percentage error; MBE, mean bias error; PBIAS, percent bias.*

## Source code and reproducibility

`src/` holds the shared code: `prepareData.py` (compact aligned arrays), `targetReconstruction.py` (joint 21-bin development targets), `batchSampling.py` (per-field reproducible sampling), `seq2seq.py` (Keras encoder–decoder, teacher-forcing and autoregressive models, callbacks), `hyperparameterOptimization.py`, `modelTraining.py`, `experimentEvaluation.py`, `metrics.py` (pooled, mergeable statistics), `referenceModels.py`, `parametricCurve.py`, `lightgbmBenchmark.py`, `modelComparison.py`, `visualization.py`, `parallelExecution.py`, `runExperiments.py` and `executeNotebook.py` (atomic notebook journal). Unit tests are the `test*.py` files in the same directory (run with `python -m pytest src`).

Every notebook has `executionMode = "run"` (fit or evaluate) and `"load"` (display saved artifacts). Each stage verifies the SHA-256 fingerprints of its upstream inputs before running. `data/` directories (compact arrays, Optuna studies, weights, predictions) are gitignored and not distributed; the per-notebook figure folders of 3.2–3.4 are empty in this copy. Numbers in this README come from the notebook outputs and from `7_Results/tables/`.

## References

- Sutskever, I., Vinyals, O., Le, Q.V., 2014. Sequence to sequence learning with neural networks. Advances in Neural Information Processing Systems 27, 3104–3112.
- Mu, Y., Wang, M., Zheng, X., Gao, H., 2023. An improved LSTM-Seq2Seq-based forecasting method for electricity load. Frontiers in Energy Research 10, 1093667. https://doi.org/10.3389/fenrg.2022.1093667
- Huber, P.J., 1992. Robust estimation of a location parameter. In: Breakthroughs in Statistics: Methodology and Distribution, Springer, 492–518. https://doi.org/10.1007/978-1-4612-4380-9_35
- Kingma, D.P., Ba, J.L., 2015. Adam: a method for stochastic optimization. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980
- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P., 2019. Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture 161, 305–311. https://doi.org/10.1016/j.compag.2018.04.028
- Ahmad, R., Yang, B., Ettlin, G., Berger, A., Rodríguez-Bocca, P., 2023. A machine-learning based ConvLSTM architecture for NDVI forecasting. International Transactions in Operational Research 30, 2025–2048. https://doi.org/10.1111/itor.12887
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E., 2024. Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing 211, 244–261. https://doi.org/10.1016/j.isprsjprs.2024.04.011
- Hurtado, S.I., Quiroga, F., Maddio, R.A., Bucher, F., Easdale, M.H., 2026. Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence 6, 398. https://doi.org/10.1007/s44163-026-01160-z
- Gupta, H.V., Kling, H., Yilmaz, K.K., Martinez, G.F., 2009. Decomposition of the mean squared error and NSE: implications for improving hydrological modelling. Journal of Hydrology 377, 80–91. https://doi.org/10.1016/j.jhydrol.2009.08.003
- Hyndman, R.J., Koehler, A.B., 2006. Another look at measures of forecast accuracy. International Journal of Forecasting 22, 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
