# 3.1. Horizon and dataset construction

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Purpose

Build the compact, aligned arrays and the reproducible development sample shared by every experiment of module 3. The forecast horizon is fixed here: nine encoder bins (bins 0–8, 0–62 DAS) and twelve decoder bins (bins 9–20, 63–146 DAS), each bin a 7-day window counted from sowing. The stage also freezes the temporal partition used downstream (Train 2019–2023, Validation 2026, Test 2024–2025) and writes the fingerprints (`datasetConfiguration.json`, `samplingConfiguration.json`) that notebooks 3.2–3.4 verify before running.

![Seq2Seq model](../../figures/seq2seqModel.png)

*Figure: LSTM Seq2Seq model whose input and output lengths are defined in this stage (x_0…x_n, nine encoder bins; y_0…y_m, twelve decoder bins). Upper panel, training with teacher forcing; lower panel, autoregressive inference. LSTM, long short-term memory.*

## Notebooks

- `3_1_Horizon_construction.ipynb` (horizon diagnostics; writes `data/horizonDiagnosticsV3/`, including `validationCoverage2026BySowingMonth.csv`, the per-bin count of observed 2026 references by sowing month that must be non-empty in every decoder bin before training).
- `3_1_2_Modeling_dataset_construction.ipynb` (compact arrays, reconstructed targets, sampling indices).

Neither notebook is bundled in this repository copy; both are in the authors' working copy and are launched by `ejecutar_preparacion_B.py` after stage 2.4. Their logic lives in `src/prepareData.py`, `src/targetReconstruction.py` and `src/batchSampling.py`, which are included.

## What the stage produces

Per partition, the compact directory holds the causal encoder inputs (gap-filled NDVI, method M3, using no observation after 62 DAS), the weather and static feature arrays, and three target sets: `targetObserved.npy` with `targetObservedMask.npy` (screened observations, the only reference used for selection and evaluation), `targetUnfiltered.npy` with its mask, and the jointly reconstructed 21-bin development trajectory used for teacher forcing. Reconstruction (`targetReconstruction.py`) interpolates linearly across interior gaps and fills leading/trailing gaps with the nearest observation; it is applied to Train and Validation only and refuses the Test partition. Observed values are never altered.

| Partition | Seasons | Field-seasons | Pixels | Supervised trajectories | 10 % optimization sample |
| --- | --- | --- | --- | --- | --- |
| Train | 2019–2023 | 4,575 | 6,117,844 | 6,103,907 | 608,406 |
| Validation | 2026 | 1,033 | 1,589,790 | 1,582,263 | 157,766 |
| Test | 2024–2025 | 2,953 | 4,339,664 | not reconstructed | not sampled |

Field-seasons are from notebook 2.1; pixel counts are `partitionCounts` in `datasetConfiguration.json`; trajectories and sample sizes are the row counts printed by notebooks 3.2 and 3.3. The Test partition yields 4,339,664 forecast rows and 32,851,485 observed decoder pixel-bins (notebook 3.4).

## Development sampling

`batchSampling.buildSamplingIndices` draws a fixed fraction (10 %, seed 42) of the supervised rows within each field, with at least one row per field, so that every field contributes to hyperparameter optimization. The function only accepts Train and Validation. Final training (3.3) uses the full supervised rows.

## Caveats

- Validation 2026 is part of development: it selects hyperparameters and the stopping epoch, and 357 of its 1,033 fields share an identical polygon with a training field (490 overlap at any threshold, notebook 2.1). It is not an independent hold-out.
- The compact arrays, diagnostics CSVs and JSON fingerprints are written under `data/`, which is gitignored; no binary dataset is included here.
- Earlier dataset tables based on the random 80:20 field split (e.g. 33,080,770 Test pairs) belong to the superseded protocol.

## References

- Sutskever, I., Vinyals, O., Le, Q.V., 2014. Sequence to sequence learning with neural networks. Advances in Neural Information Processing Systems 27, 3104–3112.
- Berger, A., Ettlin, G., Quincke, C., Rodríguez-Bocca, P., 2019. Predicting the Normalized Difference Vegetation Index (NDVI) by training a crop growth model with historical data. Computers and Electronics in Agriculture 161, 305–311. https://doi.org/10.1016/j.compag.2018.04.028
- Farbo, A., Sarvia, F., De Petris, S., Basile, V., Borgogno-Mondino, E., 2024. Forecasting corn NDVI through AI-based approaches using Sentinel 2 image time series. ISPRS Journal of Photogrammetry and Remote Sensing 211, 244–261. https://doi.org/10.1016/j.isprsjprs.2024.04.011
- Hurtado, S.I., Quiroga, F., Maddio, R.A., Bucher, F., Easdale, M.H., 2026. Forecasting NDVI in Patagonian meadows using statistical and machine learning models. Discover Artificial Intelligence 6, 398. https://doi.org/10.1007/s44163-026-01160-z
