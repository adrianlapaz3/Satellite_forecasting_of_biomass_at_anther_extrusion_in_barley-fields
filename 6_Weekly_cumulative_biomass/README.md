# 6. Weekly Cumulative Biomass

This module applies the frozen NDVI Seq2Seq models and the same biophysical conversion as Module 5 to a commercial barley field. It produces weekly spatial maps and cumulative biomass trajectories from sowing to the final day of each week. The default field is **17999**, experiment **E3**, seed **42**, and weeks **0–19** (0–139 DAS), matching the illustrative manuscript configuration, not a model selected on the Test biomass results.

## Run

Open `6_Weekly_cumulative_biomass.ipynb` in VS Code using the project's `seq2seq` environment. Run all cells after Modules 1–5. The notebook locates the project directory automatically.

Required local inputs:
- `data/fieldPolygonsGeoJson.csv` and Module 1 field NDVI/weather parquets (`dailyNdvi`, `dailyWeather`).
- Module 3 compact Test dataset at `3_1_Horizon_construction/data/compactDatasetJointDevelopmentV3` (or `COMPACT_DATASET_DIRECTORY`).
- Module 3.3 frozen model files, Module 3.4 evaluation protocol and primary seed predictions. Saved predictions avoid repeated inference; choose `predictionSource = "inference"` to run the frozen model over the selected field if saved predictions are unavailable. With no evaluation protocol, inference still checks the model fingerprints and compact configuration, but independent compact-array fingerprints are unavailable.
- Module 5 `data/configuration.json` from the completed notebook; historical radiation cache reused from Module 5 if available. NASA POWER internet access is needed only for a missing historical radiation cache. The historical grid and period are inherited from Module 5. Observed radiation through 62 DAS is read from the selected field's Module 1.2 weather file.
- Module 4 point metadata and endpoints, if annotating sampled Z65. They are not required for computing field biomass.

Edit `fieldId`, `experiment`, `numberOfWeeks`, `maximumBiomass` and `figureDPI` in Section 3. All four Seq2Seq models can be selected. The compact fields must belong to 2024 or 2025 Test. If a selected field has no biomass sampling points, the map has no Z65 marker. If there are several sampling points, the marker uses their median DAS, not a phenology forecast or a field-wide observation. If the dates do not match the polygon sowing date, verify field identity or disable the marker.

## Method

For pixel p and week w, the calculation accumulates daily APAR from 0 through 7w+6 DAS, then multiplies it by 10 × RUE. Constants are inherited from Module 5; see its README and notebook for literature citations (Pellegrini et al., 2020; Christensen and Goudriaan, 1993; Mokhtari et al., 2021; Goyne et al., 1993; Monteith, 1977). Radiation is observed through 62 DAS and climatological thereafter. Weekly NDVI is interpolated and clipped using the Module 5 implementation. Week 8 includes the transition to the first forecast anchor; weeks 0–8 are not observed biomass. All weekly cumulative estimates, including those after Z65, are model outputs. Their increasing trajectory reflects a positive cumulative APAR model, not independently validated weekly growth or senescence.

The maps draw nominal 20 m squares using the original pixel centers and clip them to the field geometry. No missing pixels are spatially interpolated. The map is illustrative rather than an independently validated georeferenced raster, and the equal-pixel mean is descriptive, not an exact area-weighted field total. The daily NDVI file must be the one from which the compact dataset was generated; the compact manifest does not contain the original coordinate parquet hash, so keep the acquisition files unchanged. Field-scale radiation is uniform within the polygon, using Module 1.2's legacy vertex-mean location. It can differ from ESU-centered radiation in Module 5.

## Outputs

- `weeklyPixelBiomass_*.parquet`: original pixel IDs and coordinates, weekly end DAS, AAPAR and estimated AGB (kg ha^-1).
- `weeklyFieldSummary_*.csv`, `dailyFieldSummary_*.csv`: chronological summaries of the field.
- `fieldRadiation_*.csv`, `weeklyConfiguration_*.json`: radiation and provenance.
- `weeklyCumulativeBiomass_*.png/.pdf`: panel maps, common color scale.
- `weeklyBiomassTrajectory_*.png/.pdf`: daily field mean and weekly spatial percentiles.
- Optional `weeklyPointBiomass.parquet`: primary E1–E4 weekly endpoints through measured Z65, checked against Module 5. Partial final weeks are flagged.

The data files are local research outputs and should remain excluded from Git. Figures can be versioned according to the repository's publication policy.

## Offline check

From the project root:

```bash
python 6_Weekly_cumulative_biomass/src/testWeekly.py
```

Tests use temporary synthetic data; they do not measure the predictive performance of the real field or the actual network.
