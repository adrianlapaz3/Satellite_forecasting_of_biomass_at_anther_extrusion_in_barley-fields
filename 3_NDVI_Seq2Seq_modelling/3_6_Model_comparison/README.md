# 3.6. Model comparison

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Scope

Compare the prespecified primary Seq2Seq models and benchmarks on 33,080,770 observed Test pixel-week pairs across 2024–2025, and summarize field-level errors over 2,908 field-season records. Distinguish pooled metrics from equal-field-weighted summaries, and training-seed variability from field-bootstrap uncertainty.

## Main results

| Model | Global RRMSE (%) | R² | KGE | Mean field RRMSE (%) |
| --- | --- | --- | --- | --- |
| Seq2Seq E1 | 19.91 | 0.391 | 0.434 | 19.73 |
| Seq2Seq E2 | 14.10 | 0.695 | 0.734 | 13.68 |
| Seq2Seq E3 | 17.51 | 0.529 | 0.700 | 16.73 |
| Seq2Seq E4 | 16.78 | 0.567 | 0.773 | 15.65 |
| LightGBM E1 | 19.43 | 0.420 | 0.403 | 19.45 |
| LightGBM E2 | 13.56 | 0.717 | 0.715 | 13.33 |
| LightGBM E3 | 13.85 | 0.705 | 0.701 | 13.82 |
| LightGBM E4 | 13.74 | 0.710 | 0.713 | 13.61 |
| Parametric curve | 24.45 | 0.081 | 0.414 | 23.77 |
| Persistence | 34.02 | -0.779 | 0.066 | 33.42 |
| Climatological mean | 19.49 | 0.416 | 0.419 | 19.75 |
| Anchored climatology (supplementary) | 26.96 | -0.117 | 0.437 | 25.79 |

LightGBM E2 minimizes pooled and mean-field RRMSE in this run. Seq2Seq E4 maximizes KGE, while E2 minimizes RRMSE within Seq2Seq. These findings are descriptive; significance requires the paired field contrasts, and biomass performance remains to be evaluated. An audit of suspicious NDVI trajectories and physical prediction bounds is pending.

## Notebook

- [`3_6_Model_comparison.ipynb`](3_6_Model_comparison.ipynb)

## Main figures

![Observed versus predicted NDVI](figures/observedPredictedNdvi.png)

*Pooled primary Seq2Seq evaluation.*

![Seq2Seq horizon metrics](figures/temporalEvolutionOfMetricsByExperiment_conSesgo.png)

*Weekly prediction errors and bias.*

![Benchmark horizon metrics](figures/benchmarkHorizonMetrics.png)

*Comparative weekly performance.*

![Field-level performance](figures/fieldMeanRrmseBootstrap.png)

*Mean field RRMSE and bootstrap intervals.*

![Training seed variability](figures/trainingSeedVariability.png)

*Sensitivity of recurrent models to training seeds.*

## Further diagnostics

- [`figures/lossCurve.png`](figures/lossCurve.png)
- [`figures/temporalEvolutionOfMetricsByExperiment_conSesgo_2024.png`](figures/temporalEvolutionOfMetricsByExperiment_conSesgo_2024.png)
- [`figures/temporalEvolutionOfMetricsByExperiment_conSesgo_2025.png`](figures/temporalEvolutionOfMetricsByExperiment_conSesgo_2025.png)
- [`figures/temporalEvolutionOfMetricsByLightGBM.png`](figures/temporalEvolutionOfMetricsByLightGBM.png)
- [`figures/temporalEvolutionOfMetricsByLightGBM_2024.png`](figures/temporalEvolutionOfMetricsByLightGBM_2024.png)
- [`figures/temporalEvolutionOfMetricsByLightGBM_2025.png`](figures/temporalEvolutionOfMetricsByLightGBM_2025.png)
- [`figures/contrastes_pareados_overlap.png`](figures/contrastes_pareados_overlap.png)
- [`figures/singlePixelNdviTimeSeries.png`](figures/singlePixelNdviTimeSeries.png)
- [`figures/pixelLevelRrmseMap_field_17999.png`](figures/pixelLevelRrmseMap_field_17999.png)
- [`figures/predictedAndObservedNdviMaps_field_17999_bins09_12.png`](figures/predictedAndObservedNdviMaps_field_17999_bins09_12.png)
- [`figures/predictedAndObservedNdviMaps_field_17999_bins13_16.png`](figures/predictedAndObservedNdviMaps_field_17999_bins13_16.png)
- [`figures/predictedAndObservedNdviMaps_field_17999_bins17_20.png`](figures/predictedAndObservedNdviMaps_field_17999_bins17_20.png)
## Local numerical outputs

The local `data/tables/` directory contains complete metrics, season-specific summaries, paired contrasts, screening sensitivity, seed statistics and reproducibility tables. These files are not part of the public code package. Spatial and single-pixel examples require permission before public dissemination.
