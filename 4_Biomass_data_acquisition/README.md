> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 4. Biomass data acquisition

[Repository overview](../README.md)

## Purpose

Document the destructive aboveground biomass (AGB) measurements at anther extrusion (Zadoks stage 65, Z65) in commercial malting barley fields in Uruguay, and prepare the point-level satellite, weather and static inputs that Module 5 feeds to the Seq2Seq models trained in Module 3. Nothing is fitted on the sampling points: every cleaning threshold, reconstruction parameter and normalization constant is loaded from Module 2 and verified by hash before use. Under the current partition (training 2019–2023, validation 2026, test 2024 and 2025), all 119 sampling points fall in test seasons.

## Sampling design (notebook 4.1)

- 119 composite samples: 64 in 2024 (34 fields) and 55 in 2025 (46 fields), 80 fields in total; no field was sampled in both seasons. Of the 80 fields, 50 contributed one sample, 22 two, and eight three or four.
- Each point is an elementary sampling unit (ESU) of 20 x 20 m following the VALERI A3 layout (Baret et al., 2003; Garrigues et al., 2002): twelve 1-m row sections, row spacing 0.19 m, sampled area 2.28 m2 (0.57 % of the ESU). The ESU centre was georeferenced by GPS. Sowing date and cultivar were provided by the farmers; four cultivars in 2024 and seven in 2025 (Olimpia: 34 and 28 samples).
- Plants were cut at ground level when the crop at each point reached Z65 (cutting procedure of Berger et al., 2024, applied here at Z65). Standing green and attached senescent material and fallen leaves of the current crop were collected; roots, soil and residues of the preceding crop were excluded.
- Sowing windows: 20 May–1 Jul 2024 and 6 May–28 Jul 2025; sampling windows: 20 Sep–16 Oct 2024 and 11 Sep–3 Nov 2025. Z65 occurred between 86 and 138 days after sowing (DAS), mean 115.2 DAS (SD 10.6). With the forecast issued at 62 DAS, lead time ranged 24–76 days (mean 53.2).
- The notebook exports `pointIndex.parquet` (identifiers, season, coordinates, sowing date, cultivar, management zone) and `endpoints.parquet` (sampling date, DAS at Z65, lead days) separately, so that the acquisition step never sees the Z65 dates or the biomass values.

<p align="center"><img src="figures/plantSamplingESU.png" width="720" alt="ESU sampling scheme"></p>

Figure. Plant sampling at Z65. (A) The twelve 1-m row sections (yellow circles) and the GPS-referenced ESU centre (green cross) in the VALERI A3 layout. (B) One metre of crop row after cutting. (C) Anther extrusion in barley at Z65. ESU, elementary sampling unit; Z65, Zadoks growth stage 65.

<p align="center"><img src="figures/StudyArea.png" width="560" alt="Study area"></p>

Figure. Study area and spatial distribution of fields and sampling points. Hexagons show the number of commercial barley field centroids per bin (logarithmic scale, 8,561 fields, 2019–2026, UTM 21S); circles mark the biomass sampling points of 2024 and 2025. UTM, Universal Transverse Mercator.

## Biomass determination (notebook 4.2)

All material from the twelve sections was weighed fresh in the field. A twelve-plant aliquot (one plant per section) was weighed fresh and oven-dried at 60 °C to constant mass; the dry-to-fresh ratio of the aliquot gives the dry-matter fraction, and dry AGB in kg/ha is the fresh mass per sampled area (2.28 m2) times that fraction, scaled by 10^4. The notebook checks the recorded values against the fresh mass and dry-matter columns (`sampling.audit`) and exports `observedBiomass.parquet` (119 records) and `biomassSummary.csv`.

| Season | n | Dry AGB mean (kg/ha) | Dry AGB median | SD | Min | Max | Dry matter mean (%) | DAS at Z65 mean |
|---|---|---|---|---|---|---|---|---|
| 2024 | 64 | 6,996 | 7,298 | 1,876 | 2,435 | 9,960 | 25.1 | 117.6 |
| 2025 | 55 | 8,253 | 8,298 | 1,669 | 4,205 | 12,016 | 23.4 | 112.4 |
| Pooled | 119 | 7,577 | 7,827 | 1,884 | 2,435 | 12,016 | 24.3 | 115.2 |

Values from the saved output of notebook 4.2 (section 4).

<p align="center"><img src="figures/biomassDasDistribution.png" width="640" alt="Distributions of dry biomass and DAS at Z65"></p>

Figure. Distributions of observed dry aboveground biomass (kg/ha) and days after sowing at Z65 for the 2024 and 2025 sampling points. AGB, aboveground biomass; DAS, days after sowing; Z65, Zadoks growth stage 65.

## Point-level acquisition (notebook 4.3)

`4_3_Satellite_data_acquisition.ipynb` drives `src/pointAcquisition.py` and produces `data/esu/{early,reference,weather,dailyWeather,static}.parquet` and `data/esu/manifest.json`. Each ESU is represented by the Sentinel-2 pixel containing its GPS centre; one raw series supplies two independently processed windows (0-62 DAS for the forecast, up to 160 DAS for retrospective analysis). Neither biomass nor the observed Z65 date enters any request. Saved run of 19 December 2026: 119 of 119 points acquired from Earth Engine (cache `gpsDailyV1`, 5 concurrent queries, median 2.0 s per point) and from NASA POWER, no failures; the coverage report is written to `data/acquisitionCoverage.csv`.

- `inventory` reads `pointIndex.parquet` and rejects any inventory that is not exactly 64 + 55 points with unique identifiers and valid coordinates.
- `sentinel` builds, per point, the Module 1 Sentinel-2 L2A collection (same collection id, cloud threshold, QA60 policy and 20 m resolution as in Module 1) from sowing to 160 DAS in Earth Engine, computes NDVI per acquisition and samples the single 20 m pixel containing the ESU centre on the B4 grid. Same-day tile overlaps keep the highest NDVI. No field-level statistic is computed, so the field-median filter of Module 1 does not apply to these series.
- `power` downloads daily NASA POWER weather (temperature, precipitation, solar radiation) for -10 to 160 DAS at the point coordinates with the Module 1 downloader; `climate` derives the agroclimatic variables up to 62 DAS; `descriptors` projects UTM easting and northing and the sowing day of year.
- `splitDaily` separates the daily NDVI at 62 DAS before any filtering or interpolation. `weekly` then applies the Module 1 pixel valley filter and 7-day binning independently to the early series (truncated at 62 DAS, 9 bins) and to the retrospective series (160 DAS, 21 bins used downstream). This is a known asymmetry: training encoders in Modules 1–2 were valley-filtered over the full season, whereas the point encoders are filtered after truncation.
- Results are cached per point under `data/esu/<kind>/` with a SHA-256 key, and `export` writes the five tables plus a manifest with their hashes and the acquisition settings.

Points with an observed (not interpolated) NDVI value per encoder bin in the saved run: 65, 51, 84, 86, 88, 102, 93, 73 and 90 for bins 0 to 8, out of 119.

`src/pointInputs.py` is an older alternative that reused Module 1 field extractions and a legacy POWER cache; no notebook in this copy imports it. `src/sampling.py` holds the inventory checks, the biomass audit and the two figures above.

## Input preparation (notebook 4.4)

`src/pointPreparation.py` loads the five tables, verifies them against the manifest hashes, and verifies the Module 2 configuration (partition `temporalHoldout2026`, train 2019–2023, validation 2026, test 2024–2025; gap filling M3 fitted on 2019–2023; normalization fitted on the training fields). Observed NDVI is recovered from the interpolated weekly tables, screened with physical limits and the training IQR thresholds, and reconstructed within 0–62 DAS with M3 using the pooled training climatology and training bounds. Static descriptors and the seven weekly weather predictors are normalized with the Module 2 training parameters in the Module 2 feature order. Saved outputs of 4.4: 2,618 rows per weekly NDVI table (119 x 22 bins), 20,349 daily weather rows; valid observed encoder bins per point median 5 (min 2, max 7) in 2024 and 8 (4–9) in 2025; 730 of 1,071 encoder values observed (68.2 %) and 341 reconstructed (31.8 %). Exports `pointInputs.npz` (ids, encoder 119 x 9, observed 119 x 9, reference 119 x 21, static 119 x 3, weather 119 x 9 x 7, partition assignment hash) and `pointWeather.parquet` (daily weather, -10 to 160 DAS) for Module 5.

| Experiment | NDVI | Static descriptors | Weekly weather |
|---|:---:|:---:|:---:|
| E1 | yes | no | no |
| E2 | yes | yes | no |
| E3 | yes | no | yes |
| E4 | yes | yes | yes |

## Run

1. `4_1_Plant_sampling_at_Z65.ipynb`: reads `data/samplingPoints.csv` at the project root (or `ARTICLE_ROOT`), writes `pointIndex.parquet`, `endpoints.parquet` and `figures/StudyArea.{png,pdf}`. The map needs internet access (OpenStreetMap HOT basemap via contextily) and the Module 1 field polygon inventory.
2. `4_2_Biomass_determination.ipynb`: same source table; writes `observedBiomass.parquet`, `biomassSummary.csv` and `figures/biomassDasDistribution.{png,pdf}`.
3. `4_3_Satellite_data_acquisition.ipynb`: requires an authenticated Earth Engine project (`EARTH_ENGINE_PROJECT` or the project of notebook 1.1) and access to the NASA POWER daily point API; both are cached, so with `online = False` a complete `data/esu/` cache runs offline.
4. `4_4_Satellite_data_preparation.ipynb`: requires the Module 2 outputs under `2_Satellite_data_preparation/data/` and the `data/esu/` tables; fails if the manifest hashes or the Module 2 protocol do not match.

Local research data (`data/`) are excluded from the repository. The notebooks import the module package (`4_Biomass_data_acquisition.src`) and locate the repository root automatically.

## References

- Alqudah, A. M., & Schnurbusch, T. (2017). Heading date is not flowering time in spring barley. Frontiers in Plant Science, 8, 896. https://doi.org/10.3389/fpls.2017.00896
- Baret, F., Weiss, M., Leroy, M., Allard, D., Garrigues, S., Bohbot, H., et al. (2003). VALERI: A network of sites and a methodology for the validation of land satellite products. http://w3.avignon.inra.fr/valeri/documents/
- Berger, A. G., Baráibar, N., Maltese, N., Lattanzi, F., Núñez, A., Rubio, V., & Mazzilli, S. (2024). OPTIFERT-N: Nueva herramienta para optimizar la fertilización nitrogenada en trigo. Revista INIA Uruguay, 77, 42–46.
- ESA (2019). Sentinel Online. https://sentinel.esa.int/web/sentinel/home
- Garrigues, S., Allard, D., Weiss, M., & Baret, F. (2002). Comparing VALERI sampling schemes to better represent high spatial resolution satellite pixel from ground measurements: How to characterize an ESU. http://www.avignon.inra.fr/valeri/methodology/samplingschemes.pdf
- Google Earth Engine Developers (2024). Harmonized Sentinel-2 MSI: MultiSpectral Instrument, Level-2A. https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED
- NASA Langley Research Center, POWER Project (2026). POWER Daily Point API, Agroclimatology community (T2M, PRECTOTCORR, ALLSKY_SFC_SW_DWN). https://power.larc.nasa.gov/api/temporal/daily/point
- Zadoks, J. C., Chang, T. T., & Konzak, C. F. (1974). A decimal code for the growth stages of cereals. Weed Research, 14(6), 415–421. https://doi.org/10.1111/j.1365-3180.1974.tb01084.x
