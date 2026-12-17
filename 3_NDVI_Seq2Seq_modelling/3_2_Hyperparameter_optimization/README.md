# 3.2. Hyperparameter optimization

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Protocol

Four Optuna TPE studies, each with 25 completed trials, use a fixed 10% Train/Validation subset. Search hidden size, learning rate and L2 regularization; minimize autoregressive Validation RRMSE. Test is not used for selection.

## Selected configurations

| Experiment | Hidden size | Learning rate | L2 | Best trial | Validation RRMSE (%) | Trials |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | 84 | 0.00316436 | 1.316e-06 | 15 | 14.72 | 25 |
| E2 | 48 | 0.0193114 | 1.091e-06 | 24 | 10.82 | 25 |
| E3 | 48 | 0.0014688 | 1.373e-06 | 15 | 9.95 | 25 |
| E4 | 32 | 0.000850031 | 1.228e-06 | 18 | 9.91 | 25 |

## Notebooks

- [`3_2_E1.ipynb`](3_2_E1.ipynb)
- [`3_2_E2.ipynb`](3_2_E2.ipynb)
- [`3_2_E3.ipynb`](3_2_E3.ipynb)
- [`3_2_E4.ipynb`](3_2_E4.ipynb)

## Optimization figures

### E1

![E1 Optuna trials](figures/E1_optunaTrials.png)

*Trial-level validation performance.*

[Best-trial training history](figures/E1_bestTrialHistory.png)

### E2

![E2 Optuna trials](figures/E2_optunaTrials.png)

*Trial-level validation performance.*

[Best-trial training history](figures/E2_bestTrialHistory.png)

### E3

![E3 Optuna trials](figures/E3_optunaTrials.png)

*Trial-level validation performance.*

[Best-trial training history](figures/E3_bestTrialHistory.png)

### E4

![E4 Optuna trials](figures/E4_optunaTrials.png)

*Trial-level validation performance.*

[Best-trial training history](figures/E4_bestTrialHistory.png)

The displayed notebook outputs and figures were recovered from saved trial and training artifacts. Optimization databases and per-trial weights are not distributed.
