# 1. Satellite data acquisition

[Repository overview](../README.md)

## Purpose

Acquire the daily satellite NDVI and weather series, construct static field descriptors and aggregate observations to weekly bins. The acquisition stage is distinct from the forecasting model and its input eligibility rules.

## Notebooks

- [`1_1_Satellite_data_download.ipynb`](1_1_Satellite_data_download.ipynb)
- [`1_2_Weather_data_download.ipynb`](1_2_Weather_data_download.ipynb)
- [`1_3_Static_descriptors.ipynb`](1_3_Static_descriptors.ipynb)
- [`1_4_Weekly_binning.ipynb`](1_4_Weekly_binning.ipynb)
## Documented acquisition snapshot

The archived acquisition notebooks record 20 m satellite resolution, daily NASA POWER weather inputs and 7-day aggregation across 0–150 DAS (22 bins). In that archived run, 7,523 of 7,528 field records had daily NDVI available and all 7,528 had weather data. These are acquisition-snapshot counts, not the final modelling population; they should be refreshed from the current acquisition outputs when the documentation is finalized.

## Figures

![Temporal NDVI quality control](figures/ndviTemporalFiltering_17736_pixel0.png)

*Illustration of temporal filtering at an example pixel.*

![Weekly meteorological data](figures/weeklyWeatherExample.png)

*Example of weekly agroclimatic input construction.*

![Static descriptor distributions](figures/staticDescriptorDistributions.png)

*Distribution of static inputs.*

## Output

Daily and weekly data remain in local `data/` directories. Continue to [data preparation](../2_Satellite_data_preparation/README.md).
