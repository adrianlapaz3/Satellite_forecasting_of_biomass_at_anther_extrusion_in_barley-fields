# 3. NDVI Seq2Seq modelling

[Repository overview](../README.md)

## Workflow

The current run contains 18 scientific notebooks, four feature configurations, 100 completed hyperparameter trials, 24 final recurrent networks and eight benchmark prediction sets. Training uses teacher forcing; selection uses autoregressive Validation RRMSE on observed reference targets. Test prediction is autoregressive with no future decoder covariates.

| Experiment | Encoder inputs | Features |
| --- | --- | --- |
| E1 | NDVI | 1 |
| E2 | NDVI + static descriptors | 4 |
| E3 | NDVI + meteorology | 8 |
| E4 | NDVI + static descriptors + meteorology | 11 |

| Stage | Role |
| --- | --- |
| [3.1 Horizon and dataset construction](3_1_Horizon_construction/README.md) | Define horizons, common arrays and sampling |
| [3.2 Hyperparameter optimization](3_2_Hyperparameter_optimization/README.md) | Select configuration on development data |
| [3.3 Model training](3_3_Model_training/README.md) | Train six seeds per experiment |
| [3.4 Experiment evaluation](3_4_Experiment_evaluation/README.md) | Evaluate fixed models on Test |
| [3.5 Benchmark models](3_5_Benchmark_models/README.md) | Fit and evaluate alternatives |
| [3.6 Model comparison](3_6_Model_comparison/README.md) | Compare models and quantify uncertainty |

## Primary Test results

| Experiment | RRMSE (%) | R² | KGE |
| --- | --- | --- | --- |
| E1 | 19.91 | 0.390 | 0.434 |
| E2 | 14.10 | 0.695 | 0.734 |
| E3 | 17.51 | 0.529 | 0.700 |
| E4 | 16.78 | 0.567 | 0.773 |

![Observed versus predicted NDVI](3_6_Model_comparison/figures/observedPredictedNdvi.png)

*Primary seed 42; current Test seasons 2024–2025.*

## Source code and reproducibility

The `src/` directory holds shared data preparation, model training, evaluation, metrics, benchmarks, visualization and testing utilities. Local data and trained weights are excluded. The recovered notebooks in 3.2–3.4 display results derived from stored artifacts; stages 3.5–3.6 retain the successful notebook executions. See each stage for its figures and results. Scientific review remains open.
