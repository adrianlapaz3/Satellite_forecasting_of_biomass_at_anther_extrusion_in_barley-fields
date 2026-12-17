# Satellite forecasting of biomass at anther extrusion in barley fields

Research workflow for forecasting barley NDVI from early-season satellite observations and subsequently estimating aboveground biomass at anther extrusion (Z65) using intercepted radiation and radiation-use efficiency.

**Status — 17 December 2026:** NDVI modelling and benchmark evaluation completed for the current computational run; scientific audit and updated biomass evaluation remain pending. Results below are provisional and are not the final manuscript conclusions.

## Workflow

| Module | Scope | Status |
| --- | --- | --- |
| [1. Satellite data acquisition](1_Satellite_data_acquisition/README.md) | Satellite, weather and static inputs | Completed acquisition stage |
| [2. Satellite data preparation](2_Satellite_data_preparation/README.md) | Partitioning, quality control and forecasting inputs | Completed for current NDVI run |
| [3. NDVI Seq2Seq modelling](3_NDVI_Seq2Seq_modelling/README.md) | LSTM Seq2Seq, benchmarks and evaluation | Computationally complete; audit pending |
| [4. Biomass data acquisition](4_Biomass_data_acquisition/README.md) | Observed biomass and sampling metadata | Updated analysis pending |
| [5. Biomass estimation](5_Biomass_estimation/README.md) | NDVI to fAPAR, APAR and biomass | Updated analysis pending |
| [6. Weekly cumulative biomass](6_Weekly_cumulative_biomass/README.md) | Weekly cumulative biomass | Updated analysis pending |
| [7. Results](7_Results/README.md) | Integrated scientific results | Pending integration |

## Forecast design

Nine weekly encoder bins (0–62 days after sowing, DAS) predict twelve weekly bins (63–146 DAS). The two Test seasons are 2024 and 2025. The four experiments isolate the contribution of early NDVI, static descriptors and meteorological information.

| Experiment | Encoder inputs | Features |
| --- | --- | --- |
| E1 | NDVI | 1 |
| E2 | NDVI + static descriptors | 4 |
| E3 | NDVI + meteorology | 8 |
| E4 | NDVI + static descriptors + meteorology | 11 |

## Current NDVI results

The primary comparison uses the prespecified Seq2Seq seed 42, the same Test reference mask for all models, and 33,080,770 observed pixel-week pairs. The field-level summary covers 2,908 field-season records. Lower RRMSE is preferable; KGE and R² characterize different aspects of agreement.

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

LightGBM E2 has the lowest pooled RRMSE in this run; Seq2Seq E4 has the highest KGE. Seq2Seq E2 has the lowest RRMSE among recurrent models. These are descriptive Test results, not a retrospective model-selection rule. The implications for accumulated APAR and biomass remain to be evaluated.

## Candidate manuscript figures

The following existing figures are candidates, not a final figure numbering or editorial decision.

### Observed versus predicted NDVI

![Observed versus predicted NDVI across E1–E4](3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/figures/observedPredictedNdvi.png)

*Primary Seq2Seq predictions, pooled Test seasons; plot coverage and out-of-range values require review.*

### Forecast accuracy across weekly horizons

![Weekly forecast metrics for E1–E4](3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/figures/temporalEvolutionOfMetricsByExperiment_conSesgo.png)

*Temporal evolution of prediction accuracy and bias.*

### Benchmark comparison

![Benchmark metrics by forecast horizon](3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/figures/benchmarkHorizonMetrics.png)

*Comparison with reference, parametric and machine-learning benchmarks.*

### Field-level performance

![Field-level mean RRMSE and confidence intervals](3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/figures/fieldMeanRrmseBootstrap.png)

*Field-level comparison complements pooled pixel-week metrics; paired contrasts should be used for inference.*

Additional figures, including seasonal metrics, seed variability and spatial examples, are indexed in [model comparison](3_NDVI_Seq2Seq_modelling/3_6_Model_comparison/README.md).

## Reproducibility and data availability

The repository documents the scientific code, notebooks and authorized derived figures. Raw field data, individual prediction arrays, model weights, optimization databases, private credentials, archives and temporary compute infrastructure are not included. Reproduction of numerical results requires access to the corresponding local research datasets and model artifacts. Notebook outputs for stages 3.2–3.4 were recovered from saved computational artifacts, rather than original live notebook execution.

Before public release, check that embedded outputs and spatial figures contain no restricted field information.
