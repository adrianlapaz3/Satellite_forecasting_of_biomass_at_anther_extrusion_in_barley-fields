> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 6. Weekly cumulative biomass

[Back to the repository overview](../README.md)

This module applies the frozen NDVI Seq2Seq models and the Module 5 biophysical conversion to every forecast-eligible Sentinel-2 pixel of one commercial barley field, and accumulates biomass from sowing to the end of each successive week. It produces weekly spatial maps and a cumulative biomass trajectory for the field. The default selection is field 17999, experiment E3, seed 42 and 20 weeks (0–139 DAS). This is the illustrative configuration of the manuscript, chosen for display and not by test accuracy.

Partition in force (executed 18 Dec 2026; Modules 4–7 rerun 20 Dec 2026): Seq2Seq training 2019–2023, validation 2026 (Optuna and early stopping), test 2024 and 2025. Field 17999 belongs to the 2025 test season (sowing 2025-05-15). Any field of the compact 2024–2025 test partition and any of the four configurations E1–E4 can be selected; no biomass data are used to choose or calibrate the model here.

## Run

Open `6_Weekly_cumulative_biomass.ipynb` in VS Code with the project's `seq2seq` environment and run all cells after Modules 1–5. The project root is located automatically (set `ARTICLE_ROOT` otherwise).

Required local inputs:
- `data/fieldPolygonsGeoJson.csv` and the Module 1 field NDVI and weather parquets (`dailyNdvi`, `dailyWeather`).
- Module 3 compact test dataset at `3_1_Horizon_construction/data/compactDatasetJointDevelopmentV3` (or `COMPACT_DATASET_DIRECTORY`).
- Module 3.3 frozen model files, Module 3.4 evaluation protocol and saved primary-seed predictions. Saved predictions avoid repeated inference; set `predictionSource = "inference"` to run the frozen model on the selected field when they are unavailable. Without the evaluation protocol, inference still checks model fingerprints and the compact configuration, but independent compact-array fingerprints are not available.
- Module 5 `data/configuration.json` and, if present, its historical radiation cache. NASA POWER access is needed only for a missing cache. Observed radiation through 62 DAS is read from the field's Module 1.2 weather file.
- Module 4 point metadata and endpoints, only to annotate the sampled Z65 week. They are not required for computing field biomass.

Edit `fieldId`, `experiment`, `numberOfWeeks`, `maximumBiomass` and `figureDPI` in Section 3. If the selected field has no biomass sampling points, the map has no Z65 marker. With several points, the marker uses their median DAS (field 17999: points 82 and 86, sampled at 125 and 132 DAS, median 128.5 DAS). The marker is an annotation, not a phenology forecast or a model input.

## Method

For pixel p and week w (w = 0, ..., 19), daily APAR is accumulated from sowing (0 DAS) through 7w + 6 DAS and converted to dry aboveground biomass with the fixed RUE:

- fAPARg = clip(0.013 · exp(4.48 · NDVI), 0, 1) (Pellegrini et al., 2020)
- APAR = 0.48 · Rs · fAPARg
- AGB (kg ha^-1) = 10 · RUE · ΣAPAR, with RUE = 2.50 g MJ^-1 (Monteith, 1977 framework; parameter provenance in the Module 5 README)

Constants are read from the Module 5 configuration (coefficient 0.013, exponent 4.48, PAR fraction 0.48, RUE 2.5; notebook Section 3 output). Weekly NDVI is interpolated to daily values with the Module 5 anchors. Weeks 0–7 use the observed encoder NDVI (9 weekly bins, 0–62 DAS); week 8 (56–62 DAS) is the encoder–forecast transition, because the daily interpolation connects the encoder anchor at 56 DAS to the first decoder anchor at 63 DAS; weeks 9–19 use the Seq2Seq forecast issued at 62 DAS (12 decoder bins). Radiation is hybrid: observed through 62 DAS and the daily calendar-day climatological mean afterwards (configured period 1981–2023; NASA POWER shortwave radiation is valid from 1984, so the effective years are 1984–2023).

All weekly values, including those before and after Z65, are model outputs. Only biomass at Z65 is validated by destructive sampling (Modules 4–5); the weekly maps are not. The monotonic trajectory reflects a cumulative, positive APAR model, not validated weekly growth or senescence. Pixel percentiles describe spatial variability within the field, not confidence intervals.

Maps draw nominal 20 m squares at the original pixel centres, clipped to the field polygon, without spatial interpolation; blank areas have no forecast-eligible pixel. The equal-pixel mean is descriptive, not an exact area-weighted total. Radiation is uniform within the polygon (Module 1.2 vertex-mean location) and can differ from the ESU-centred radiation of Module 5. The daily NDVI file must be the one from which the compact dataset was generated; the compact manifest does not store the coordinate parquet hash.

## Illustrative output (field 17999, E3, seed 42, 20 weeks)

![Weekly cumulative biomass maps](../7_Results/figures/weeklyCumulativeBiomass_17999_E3_seed42_w20.png)

Weekly cumulative biomass maps for field 17999 (2025), configuration E3, seed 42, hybrid radiation. One panel per week (0–19), common colour scale and spatial extent; the highlighted panel contains the median sampled Z65. AGB, aboveground dry biomass; DAS, days after sowing; Z65, Zadoks 65 (anther extrusion).

![Weekly biomass trajectory](../7_Results/figures/weeklyBiomassTrajectory.png)

Field-mean daily cumulative biomass for the same field: encoder-based segment (solid), interpolation transition 56–62 DAS (dotted), forecast-based segment (dashed), band of pixel P10–P90 at weekly ends, and median sampled Z65. APAR, absorbed photosynthetically active radiation; P10/P90, 10th and 90th pixel percentiles.

Weekly summary over the 2,943 forecast-eligible pixels (from `../7_Results/tables/weekly_biomass_17999_E3_seed42_w20.csv`; AAPAR in MJ m^-2, AGB in kg ha^-1):

| Week | DAS | Input | Mean AAPAR | Mean AGB | Median AGB | P10 AGB | P90 AGB | End date |
|---|---|---|---|---|---|---|---|---|
| 0 | 0–6 | encoder | 1.1 | 28 | 27 | 25 | 30 | 2025-05-21 |
| 2 | 14–20 | encoder | 4.5 | 113 | 109 | 98 | 121 | 2025-06-04 |
| 4 | 28–34 | encoder | 10.4 | 259 | 253 | 202 | 319 | 2025-06-18 |
| 6 | 42–48 | encoder | 23.6 | 590 | 577 | 382 | 808 | 2025-07-02 |
| 8 | 56–62 | transition | 40.3 | 1,008 | 989 | 607 | 1,423 | 2025-07-16 |
| 10 | 70–76 | forecast | 69.9 | 1,748 | 1,742 | 1,116 | 2,365 | 2025-07-30 |
| 12 | 84–90 | forecast | 112.5 | 2,812 | 2,839 | 1,892 | 3,668 | 2025-08-13 |
| 14 | 98–104 | forecast | 171.5 | 4,288 | 4,371 | 3,058 | 5,373 | 2025-08-27 |
| 16 | 112–118 | forecast | 241.4 | 6,036 | 6,165 | 4,570 | 7,289 | 2025-09-10 |
| 18 | 126–132 | forecast | 319.5 | 7,988 | 8,168 | 6,378 | 9,323 | 2025-09-24 |
| 19 | 133–139 | forecast | 356.8 | 8,920 | 9,119 | 7,308 | 10,241 | 2025-10-01 |

Odd weeks are omitted here; the CSV holds all 20 rows. The median sampled Z65 (128.5 DAS) falls in week 18.

## Outputs

Written to `data/` (local, excluded from Git) and `figures/`, with suffix `<field>_<experiment>_seed<seed>_w<weeks>`:
- `weeklyPixelBiomass_*.parquet`: pixel IDs and coordinates, weekly end DAS, AAPAR and estimated AGB.
- `weeklyFieldSummary_*.csv`, `dailyFieldSummary_*.csv`: equal-pixel descriptive summaries.
- `fieldRadiation_*.csv`, `weeklyConfiguration_*.json`, optional `z65Samples_*.csv`: radiation series, provenance (model report, radiation sources, file hashes) and sampling dates.
- `weeklyCumulativeBiomass_*.png/.pdf`, `weeklyBiomassTrajectory_*.png/.pdf`.
- Optional `weeklyPointBiomass.parquet` (`exportPointWeekly = True`): E1–E4 weekly endpoints through the measured Z65 for the 119 sampling points, checked against Module 5.

Module 7 copies the map figure and re-draws the trajectory and the weekly table from these files.

## Source files

`src/fieldData.py` (configuration, field and pixel matching, frozen forecast loading, hybrid radiation, Z65 marker), `src/weeklyBiomass.py` (accumulation and tables), `src/visualization.py` (maps and trajectory), `src/testWeekly.py` (offline test). `src/testResults.py` in this folder is the synthetic integration test of Module 7 (it imports `7_Results.src.results`).

## Offline check

From the project root:

```bash
python 6_Weekly_cumulative_biomass/src/testWeekly.py
```

Tests use temporary synthetic data, including shuffled coordinate rows; they do not measure predictive performance of the real field or network.

## References

- Calera, A., González-Piqueras, J., Meliá, J. (2004). Monitoring barley and corn growth from remote sensing data at field scale. International Journal of Remote Sensing 25(1), 97–109. https://doi.org/10.1080/0143116031000115319
- Campoy, J., Campos, I., Villodre, J., Bodas, V., Osann, A., Calera, A. (2023). Remote sensing-based crop yield model at field and within-field scales in wheat and barley crops. European Journal of Agronomy 143, 126720. https://doi.org/10.1016/j.eja.2022.126720
- Christensen, S., Goudriaan, J. (1993). Deriving light interception and biomass from spectral reflectance ratio. Remote Sensing of Environment 43(1), 87–95. https://doi.org/10.1016/0034-4257(93)90066-7
- Dong, T., Liu, J., Qian, B., Jing, Q., Croft, H., Chen, J., Wang, J., Huffman, T., Shang, J., Chen, P. (2017). Deriving maximum light use efficiency from crop growth model and satellite data to improve crop biomass estimation. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing 10(1), 104–117. https://doi.org/10.1109/JSTARS.2016.2605303
- Goyne, P. J., Milroy, S. P., Lilley, J. M., Hare, J. M. (1993). Radiation interception, radiation use efficiency and growth of barley cultivars. Australian Journal of Agricultural Research 44(6), 1351–1366. https://doi.org/10.1071/AR9931351
- Mokhtari, A., Noory, H., Balkhi, A., Alaghmand, S. (2021). Comparison of three different satellite-based approaches for aboveground biomass estimation. PFG – Journal of Photogrammetry, Remote Sensing and Geoinformation Science 89, 33–47. https://doi.org/10.1007/s41064-020-00134-9
- Monteith, J. L. (1977). Climate and the efficiency of crop production in Britain. Philosophical Transactions of the Royal Society of London B 281(980), 277–294. https://doi.org/10.1098/rstb.1977.0140
- Pellegrini, P., Cossani, C. M., Di Bella, C. M., Piñeiro, G., Sadras, V. O., Oesterheld, M. (2020). Simple regression models to estimate light interception in wheat crops with Sentinel-2 and a handheld sensor. Crop Science 60(3), 1607–1616. https://doi.org/10.1002/csc2.20129
- Perry, E., Sheffield, K., Crawford, D., Akpa, S., Clancy, A., Clark, R. (2022). Spatial and temporal biomass and growth for grain crops using NDVI time series. Remote Sensing 14(13), 3071. https://doi.org/10.3390/rs14133071
