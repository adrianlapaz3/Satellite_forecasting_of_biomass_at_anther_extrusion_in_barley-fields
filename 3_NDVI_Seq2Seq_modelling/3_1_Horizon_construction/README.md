## Revised analytical population

After a post hoc review of sowing dates, the revised inventory contains 8,560 field-seasons. Of these, 8,318 support forecasts and 8,313 have observed decoder references. Forecast and supervised counts are 12,046,896 and 12,021,644 trajectories, respectively. The original study archive retains the excluded 2024 record. Training and validation arrays were verified against the original versions.

[Revised NDVI evaluation](../3_4_Experiment_evaluation/README.md)

---

> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 3.1. Horizon and dataset construction

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Purpose

Build the compact, aligned arrays and the reproducible development sample shared by every experiment of module 3. The forecast horizon is fixed here: nine encoder bins (bins 0–8, 0–62 DAS) and twelve decoder bins (bins 9–20, 63–146 DAS), each bin a 7-day window counted from sowing. The stage also verifies the temporal partition frozen in module 2 (Train 2019–2023, Validation 2026, Test 2024–2025; policy `temporalHoldout2026`, assignment SHA-256 `cc8ffcbd…`) and writes the fingerprints (`horizonConfiguration.json`, `datasetConfiguration.json`, `samplingConfiguration.json`) that notebooks 3.2–3.4 verify before running. Because development includes a season later than the test seasons, the design is a held-out-season evaluation, not a strictly forward-in-time one.

![Seq2Seq model](../../figures/seq2seqModel.png)

*Figure: LSTM Seq2Seq model whose input and output lengths are defined in this stage (x_0…x_n, nine encoder bins; y_0…y_m, twelve decoder bins). Upper panel, training with teacher forcing; lower panel, autoregressive inference. LSTM, long short-term memory.*

## Notebooks

Both notebooks are included with their saved outputs. Their logic lives in `src/prepareData.py`, `src/targetReconstruction.py` and `src/batchSampling.py`; the notebooks import these modules and the dataset reader of module 2 (`forecastingDatasetExport.py`) by fully qualified name. Both run on CPU only (Python 3.11, NumPy 2.3, pandas 2.3); the figures they draw are displayed inline and not saved to disk.

- `3_1_1_Horizon_construction.ipynb` (horizon construction and reconstruction diagnostics). Input: the model-ready dataset of notebook 2.5 (`2_Satellite_data_preparation/data/forecastingDatasets/retrospective/`, 8,319 field shards) and the frozen partitions of notebook 2.1. Steps: (1) reconcile field and pixel counts by season and partition against `populationSummary.csv`, check that the auxiliary normalization was fitted on the 4,396 supervised training fields only, and hash the source files; (2) assert the horizon (encoder bins 0–8, decoder bins 9–20) and the E1–E4 feature layout (1, 4, 8 and 11 features per step in the sequential view; 9, 12, 72 and 75 in the flat view) on a 32-pixel batch of training field 10001; (3) count screened (primary) and unfiltered decoder references per field, per forecast step and per trajectory for the 5,410 development fields, without touching Test; (4) verify `targetReconstruction.reconstructDevelopmentTrajectory` on a deterministic example (interpolation across the 62-DAS boundary, nearest-value edge filling, refusal of `partition="test"`) and quantify, per field and per weekly bin, how many encoder and decoder positions the joint reconstruction fills and how many encoder positions depend on observations after the cutoff. Output: `data/horizonDiagnosticsV3/` with `fieldReferenceSummary.csv`, `horizonReferenceSummary.csv`, `targetCountSummary.csv`, `reconstructionFieldSummary.csv`, `reconstructionBinSummary.csv` and `horizonConfiguration.json` (protocol version 3; SHA-256 of the partition assignment, the dataset manifest, the six source metadata files, `targetReconstruction.py` and the five CSVs; `reconstructionWindow: jointBins0To20`, `testReconstruction: false`).
- `3_1_2_Modeling_dataset_construction.ipynb` (compact arrays, reconstructed targets, sampling indices). Input: the same dataset plus the handoff of 3.1.1, whose fingerprints are re-checked before anything is written. Steps: (1) estimate storage (3.968 GB) and call `prepareData.constructCompactDataset`, which writes one folder per partition and reconciles its per-field reconstruction counts with `reconstructionFieldSummary.csv`; an existing compatible export is reused, never overwritten; (2) verify array shapes, dtypes and field metadata (`fieldMetadata.csv`, contiguous row ranges per field) with `verifyTemporalCompact`; (3) build the sampling indices with `batchSampling.buildSamplingIndices` and verify, on a 2,048-row mixed-field batch per partition, the E1–E4 inputs in both encoder views and the teacher-forcing decoder inputs `(n, 12, 1)` built from the reconstructed trajectory. Output: `data/compactDatasetJointDevelopmentV3/` (21 `.npy` files for Train and Validation, 12 for Test, plus `weather.npy` `(fields, 9, 7)`, `static.npy` `(fields, 3)`, `developmentFieldSummary.csv`, `developmentHorizonSummary.csv`, `developmentTargetCountSummary.csv` and `datasetConfiguration.json`, which records `partitionCounts`, `arrayFiles`, source and reconstruction fingerprints) and `data/samplingV3/` (`{train,validation}_{full,optimization}Rows.npy`, `inputValidationSummary.csv` and `samplingConfiguration.json` with the seed, fraction, strategy and SHA-256 of each index file).

## What the stage produces

Per partition, the compact directory holds the causal encoder inputs (`ndviEncoder.npy`, gap-filled NDVI, method M3, using no observation after 62 DAS; `encoderObserved.npy` and `isReconstructed.npy` keep the raw observations and the filled positions), the weather and static feature arrays, and three target sets: `targetObserved.npy` with `targetObservedMask.npy` (screened observations, the only reference used for selection and evaluation), `targetUnfiltered.npy` with its mask, and, for Train and Validation only, the jointly reconstructed 21-bin development trajectory (`ndviEncoderJoint.npy`, `targetReconstructed.npy`, with masks for filled, leading, trailing and cross-boundary positions) used for teacher forcing. Two encoder views are therefore available in development, `causalM3` and `jointDevelopment`; Test has only the causal one. Reconstruction (`targetReconstruction.py`) interpolates linearly across interior gaps, including across the encoder–decoder boundary, and fills leading/trailing gaps with the first/last observed value; it refuses the Test partition, and pixels without any screened decoder reference stay excluded from supervision. Observed values are never altered.

| Partition | Seasons | Field-seasons | Pixels | Supervised trajectories | 10 % optimization sample |
| --- | --- | --- | --- | --- | --- |
| Train | 2019–2023 | 4,399 | 6,117,844 | 6,103,907 | 608,406 (9.967 %, 4,396 fields) |
| Validation | 2026 | 1,011 | 1,589,790 | 1,582,263 | 157,766 (9.971 %, 1,010 fields) |
| Test | 2024–2025 | 2,909 | 4,339,664 | 4,335,876 (not reconstructed) | not sampled |

Field-seasons are the fields with forecast pixels in the modeling population (Table 1 of both notebooks; 8,319 in total, of which 8,314 have at least one supervised pixel: 4,396, 1,010 and 2,908 per partition). They are fewer than the 4,575, 1,033 and 2,953 field-seasons assigned by notebook 2.1 because the quality filters and the crop-domain selection of module 2 remove fields before export. Pixel counts are `partitionCounts` in `datasetConfiguration.json`; supervised trajectories and sample sizes are the sampling table of notebook 3.1.2. Train holds 50.77 % of the supervised trajectories, Validation 13.16 % and Test 36.07 %. The Test partition yields 4,339,664 forecast rows and 32,851,485 observed decoder pixel-bins (notebook 3.4).

## Reference availability and reconstruction (notebook 3.1.1)

Screened decoder references cover 61.46 % of the 73,414,128 potential Train pixel-bins (unfiltered 64.74 %) and 42.79 % of the 19,077,480 Validation pixel-bins (45.29 %); on average 7.39 and 5.16 observed references per supervised trajectory. Availability per forecast step ranges 50.4–72.5 % in Train and 34.6–55.2 % in Validation, where it falls below 40 % in bins 12, 16, 17, 18 and 20 (late bins of the 2026 season may be incomplete at the download date). No 2026 trajectory has more than 10 valid references; 36.6 % of its supervised trajectories have at least 6, against 83.3 % in Train. Joint reconstruction fills 38.40 % of the decoder positions in Train (3.56 % by trailing fill) and 57.01 % in Validation (12.98 % trailing); 31.21 % of Train and 58.67 % of Validation supervised trajectories have at least one encoder position supported by an observation after 62 DAS, and the jointly reconstructed encoder differs from the causal M3 encoder in 64.93 % and 83.42 % of the trajectories (RMSE 0.054 and 0.062 NDVI). This is why the M3 view is kept for forecast-consistent validation.

## Development sampling

`batchSampling.buildSamplingIndices` draws a fixed fraction (10 %, seed 42, strategy `proportionalWithinFieldThenGlobalShuffle`) of the supervised rows within each field, with at least one row per field (`minimumPerField = 1`), so that every supervised field contributes to hyperparameter optimization; a 2,048-row batch mixes 1,387 training or 704 validation fields. The function only accepts Train and Validation; batches are drawn with `iterBatchIndices` (seed and epoch define the permutation). The full supervised index (`*_fullRows.npy`) is saved alongside and is what final training (3.3) uses.

## Caveats

- Validation 2026 is part of development: it selects hyperparameters and the stopping epoch, and 357 of the 1,033 fields assigned to it share an identical polygon with a training field (490 overlap at any threshold, notebook 2.1; 1,011 of these fields reach the modeling population). It is not an independent hold-out.
- The compact arrays, diagnostics CSVs and JSON fingerprints are written under `data/`, which is gitignored; no binary dataset is included here.
- Earlier dataset tables based on the random 80:20 field split (e.g. 33,080,770 Test pairs) belong to the superseded protocol.

## References

- Sutskever, I., Vinyals, O., Le, Q.V., 2014. Sequence to sequence learning with neural networks. Advances in Neural Information Processing Systems 27, 3104–3112.
- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P., 2019. Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture 161, 305–311. https://doi.org/10.1016/j.compag.2018.04.028
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E., 2024. Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing 211, 244–261. https://doi.org/10.1016/j.isprsjprs.2024.04.011
- Hurtado, S.I., Quiroga, F., Maddio, R.A., Bucher, F., Easdale, M.H., 2026. Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence 6, 398. https://doi.org/10.1007/s44163-026-01160-z
