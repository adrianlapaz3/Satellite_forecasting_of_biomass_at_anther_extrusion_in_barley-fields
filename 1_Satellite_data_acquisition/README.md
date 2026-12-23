## Revised analytical population

After a post hoc review of sowing dates, the revised inventory contains 8,560 field-seasons. Of these, 8,318 support forecasts and 8,313 have observed decoder references. Forecast and supervised counts are 12,046,896 and 12,021,644 trajectories, respectively. The original study archive retains the excluded 2024 record. Training and validation arrays were verified against the original versions.

[Revised NDVI evaluation](../3_NDVI_Seq2Seq_modelling/3_4_Experiment_evaluation/README.md)

---

> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 1. Satellite data acquisition

[Repository overview](../README.md)

## Purpose

Acquire the pixel-level Sentinel-2 NDVI observations, the daily NASA POWER weather series and the static field descriptors for every field-season in `../data/fieldPolygonsGeoJson.csv`, and aggregate them to 7-day bins counted from sowing. All field-seasons are processed identically; no experimental partition, normalization or predictor selection is defined here (those belong to [module 2](../2_Satellite_data_preparation/README.md)).

![Study area](../4_Biomass_data_acquisition/figures/StudyArea.png)

*Study area (manuscript figure). Commercial malting barley fields in Uruguay used for NDVI forecasting and the locations of the destructive biomass sampling points at anther extrusion (Z65, Zadoks scale) in the 2024 and 2025 seasons.*

## Notebooks

| Notebook | Input | Output | Content |
| --- | --- | --- | --- |
| [`1_1_Satellite_data_download.ipynb`](1_1_Satellite_data_download.ipynb) | field polygons | `data/dailyNdvi/<fieldId>_dailyNdviPolygon.parquet` | Sentinel-2 L2A NDVI per pixel and acquisition date from Google Earth Engine, with field-level temporal quality control |
| [`1_2_Weather_data_download.ipynb`](1_2_Weather_data_download.ipynb) | field polygons | `data/dailyWeather/<fieldId>_dailyWeatherPolygon.parquet` | NASA POWER daily weather and derived agroclimatic variables |
| [`1_3_Static_descriptors.ipynb`](1_3_Static_descriptors.ipynb) | daily NDVI pixel coordinates, sowing date | `data/staticDescriptors/fieldStaticDescriptors.parquet` | UTM easting, UTM northing and sowing day of year per field |
| [`1_4_Weekly_binning.ipynb`](1_4_Weekly_binning.ipynb) | daily NDVI and weather | `data/weeklyNdvi/`, `data/weeklyWeather/` | Pixel-level temporal valley filter and 7-day aggregation |

Run each notebook from this directory with the project Python environment. Earth Engine authentication is needed only for new NDVI downloads; NASA POWER is queried directly. Existing valid Parquet files are reused (`useCache=True`), orphan files are reported but never deleted, and every run writes a report under `data/*Runs/` or `data/weeklyBinningReports/`. Shared code is in [`src/`](src/).

## Sentinel-2 NDVI (notebook 1.1)

Configuration recorded in the notebook: collection `COPERNICUS/S2_SR_HARMONIZED`, 20 m resolution, scenes with at most 40 % cloud cover, acquisition window from -10 to 160 DAS (end exclusive), legacy QA60 cloud-mask policy, NDVI rounded to four decimals. A scene is kept for a field only if at least 60 % of its pixels are valid. Field-level temporal quality control compares the spatial median NDVI of each acquisition with its temporal neighbours (drop threshold 0.10, neighbours at most 60 days apart) and removes isolated valleys, which are typical of residual cloud or shadow contamination. "Daily NDVI" means values on acquisition dates, not a gap-free daily series.

Status of the acquisition inventory (notebook 1.1, run of 15 December 2026): 8,561 field records, 8,556 with daily NDVI, 5 without valid acquisitions or pixel observations (three fields of 2023, two of 2024). Nineteen cultivars are represented; ARRAYAN (2,719 fields), Olimpia (1,650), GRACE (1,023) and INIA Osiris (1,003) are the most frequent.

| Season | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Field records | 364 | 1,268 | 627 | 813 | 1,503 | 1,717 | 1,236 | 1,033 | 8,561 |
| Daily NDVI available | 364 | 1,268 | 627 | 813 | 1,500 | 1,715 | 1,236 | 1,033 | 8,556 |
| Daily weather available | 364 | 1,268 | 627 | 813 | 1,503 | 1,717 | 1,236 | 1,033 | 8,561 |

![Field-level temporal quality control, field 17736 pixel 0](figures/ndviTemporalFiltering_17736_pixel0.png)

*Field-level temporal quality control (notebook 1.1), field 17736, pixel 0, 2025 season. Grey dashed, pixel NDVI before the control; blue, retained pixel NDVI; red crosses, acquisitions flagged as isolated valleys of the field median NDVI (drop of at least 0.10 against both neighbours, neighbours at most 60 days apart); dotted line, sowing. For this pixel, 41 candidate observations, 38 retained, 3 flagged, 5 masked by QA60. NDVI, normalized difference vegetation index; QC, quality control.*

![Pixel-level temporal quality control, field 17736 pixel 0](figures/ndviPixelFiltering_17736_pixel0_from20Das.png)

*Pixel-level temporal quality control (notebook 1.1), same pixel. Grey dashed, series after the field-level control; blue, series after the pixel-level valley filter; red crosses, observations rejected as pixel valleys (25 and 113 DAS); shaded, protected period before 20 DAS where no valley is flagged; dotted line, sowing. 38 observations, 6 protected, 36 retained, 2 rejected (5.3 %). DAS, days after sowing; QC, quality control.*

## Weather and agroclimatic variables (notebook 1.2)

Daily `T2M`, `PRECTOTCORR` and `ALLSKY_SFC_SW_DWN` are retrieved from the NASA POWER agroclimatology (AG) community for a representative point per field (arithmetic mean of the polygon vertices, `legacyVertexMean`). The configured download window is -10 to 62 DAS (73 days); files from the original acquisition cover a longer window and are reused as stored. Eight agroclimatic predictors are derived with a base temperature of 0 degrees C, so daily GDD equals mean temperature in every record audited (1,385,923 field-days, no day below 0 degrees C):

| Symbol | Variable | Definition |
| --- | --- | --- |
| T | mean air temperature | NASA POWER `T2M` |
| PP | precipitation | NASA POWER `PRECTOTCORR` |
| Rs | solar radiation | NASA POWER `ALLSKY_SFC_SW_DWN` |
| P | photoperiod | daylight hours from latitude and day of year |
| PPac | cumulative precipitation | sum of PP from -10 DAS |
| GDDac | cumulative growing degree days | sum of max(T - 0, 0) from -10 DAS |
| Q | photothermal quotient | Rs / T |
| Qp | photoperiod-thermal product | P x T |

![Weekly meteorological example](figures/weeklyWeatherExample.png)

*Weekly weather example (notebook 1.4). Weekly values of the eight agroclimatic predictors and of daily GDD for one field across the 22 bins (0-150 DAS). Noncumulative variables are bin means; cumulative variables keep the last value of each bin.*

![Daily agroclimatic correlations](figures/dailyAgroclimaticCorrelations.png)

*Daily agroclimatic correlations (notebook 1.2). Pearson correlation among the eight predictors on their daily scale, pooled over all fields and the acquisition window including pre-sowing days. T, mean temperature; PP, precipitation; Rs, solar radiation; P, photoperiod; PPac, cumulative precipitation; GDDac, cumulative growing degree days; Q, photothermal quotient; Qp, photoperiod-thermal product.*

## Static descriptors (notebook 1.3)

One record per field: UTM easting (E) and northing (N) in EPSG:32721 (WGS 84 / UTM 21S), obtained as the mean of the daily-NDVI pixel coordinates, and sowing day of year (DOY, integer). Descriptors were computed for 8,556 fields; the 5 fields without daily NDVI are listed in `data/staticDescriptors/staticDescriptorErrors.csv`. Sowing DOY ranges from 108 to 344 (median 163).

![Static descriptor locations](figures/staticDescriptorLocations.png)

*Static descriptor locations (notebook 1.3). Representative pixel coordinates of each field in EPSG:32721; colour indicates sowing DOY, with the scale clipped at the 10th and 90th percentiles (DOY 145 and 185).*

## Weekly binning (notebook 1.4)

Daily values are aggregated to 22 bins of 7 days from 0 to 150 DAS (bin 21, 147-150 DAS, is partial and is discarded in module 2). Before averaging, a pixel-level temporal valley filter is applied to the daily NDVI retained after field-level control: an observation is flagged when it is at least 0.10 below the previous, the next and the mean of both neighbouring valid observations, the neighbours are at most 60 days apart and the observation is at or after 20 DAS; negative values surrounded by observations above 0.30 are also flagged. Up to three iterations are run. Observations before 20 DAS are protected because low NDVI at establishment can be real. Flagged values become missing. Across seasons the filter rejected between 0.58 % (2021) and 1.90 % (2026) of daily pixel observations. A bin is observed when at least one valid daily value remains; otherwise the original linear interpolation is applied and the bin is marked `isInterpolated = 1`, so module 2 can recover the observed bins by masking that flag. Both the valley filter and the interpolation use later observations, so operational forecasting would need to filter the input trajectory with data available up to 62 DAS only.

![Weekly NDVI binning example, field 17736 pixel 0](figures/weeklyNdviInterpolationExample.png)

*Weekly binning example (notebook 1.4), field 17736, pixel 0. Circles, observed weekly NDVI after quality control (bin mean of the retained daily values); cross, bin without valid observation filled by linear interpolation and flagged `isInterpolated = 1` (bin 4); dashed line, forecast issue at 62 DAS between bins 8 and 9. In this field 1,716 of 26,620 pixel-bins (6.45 %) are interpolated. NDVI, normalized difference vegetation index; DAS, days after sowing.*

## Output

Daily and weekly Parquet files stay in local `data/` directories (not versioned). Continue to [2. Satellite data preparation](../2_Satellite_data_preparation/README.md).

## References

- Allen, R.G., Pereira, L.S., Raes, D., Smith, M., 1998. Meteorological data. In: Crop Evapotranspiration: Guidelines for Computing Crop Water Requirements, FAO Irrigation and Drainage Paper 56, chapter 3, pp. 29-64. FAO, Rome. ISBN 92-5-104219-5. (photoperiod from latitude and day of year)
- ESA, 2019. Sentinel Online - ESA. https://sentinel.esa.int/web/sentinel/home
- Fettell, N., Bowden, P., McNee, T., Border, N., 2010. Barley Growth & Development. PROCROP, Industry & Investment NSW, Orange. ISBN 978-1-74256-025-0.
- Google Earth Engine Developers, 2024. Harmonized Sentinel-2 MSI: MultiSpectral Instrument, Level-2A. https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- Locatelli, A., Bhatta, M., Gutierrez, L., Mastandrea, N., Viega, L., Castro, A.J., 2022. Genetic control of barley phenology in South American environments. Euphytica 218, 53. https://doi.org/10.1007/s10681-022-02993-2
- Miralles, D.J., Abeledo, L.G., Alvarez Prado, S., Chenu, K., Serrago, R.A., Savin, R., 2021. Barley. In: Sadras, V.O., Calderini, D.F. (Eds.), Crop Physiology: Case Histories for Major Crops. Academic Press, chapter 4, pp. 164-195. https://doi.org/10.1016/B978-0-12-819194-1.00004-9 (thermal time)
- Nalley, L.L., Barkley, A.P., Sayre, K., 2009. Photothermal quotient specifications to improve wheat cultivar yield component models. Agronomy Journal 101, 556-563. https://doi.org/10.2134/agronj2008.0137x
- NASA Langley Research Center, POWER Project, 2026. POWER Daily Point Application Programming Interface, Agroclimatology Community. https://power.larc.nasa.gov/api/temporal/daily/point
- Rouse, J.W., Haas, R.H., Schell, J.A., Deering, D.W., Harlan, J.C., 1974. Monitoring the vernal advancement and retrogradation (green wave effect) of natural vegetation. NASA/GSFC Type III Final Report 371.
- White, J.W., Hoogenboom, G., Wilkens, P.W., Stackhouse, P.W., Hoell, J.M., 2011. Evaluation of satellite-based, modeled-derived daily solar radiation data for the continental United States. Agronomy Journal 103, 1242-1251. https://doi.org/10.2134/agronj2011.0038
- Zadoks, J.C., Chang, T.T., Konzak, C.F., 1974. A decimal code for the growth stages of cereals. Weed Research 14, 415-421. https://doi.org/10.1111/j.1365-3180.1974.tb01084.x
