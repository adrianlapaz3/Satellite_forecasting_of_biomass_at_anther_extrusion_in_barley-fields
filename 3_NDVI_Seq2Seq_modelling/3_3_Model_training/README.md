# 3.3. Model training

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Protocol

Train the selected configuration of each experiment with seeds 42, 11, 22, 33, 44 and 55. Use one LSTM layer per encoder/decoder, Adam, Huber loss (delta 0.05), batch size 2,048 and a maximum of 100 epochs. Select weights using autoregressive Validation RRMSE. Seed 42 is the prespecified primary network; other seeds characterize training variability.

## Primary model training summary

| Experiment | Best epoch | Epochs run | Validation RRMSE (%) | Completed seeds |
| --- | --- | --- | --- | --- |
| E1 | 51 | 76 | 14.81 | 6 |
| E2 | 9 | 64 | 11.00 | 6 |
| E3 | 8 | 63 | 9.98 | 6 |
| E4 | 14 | 67 | 9.91 | 6 |

## Notebooks

- [`3_3_E1.ipynb`](3_3_E1.ipynb)
- [`3_3_E2.ipynb`](3_3_E2.ipynb)
- [`3_3_E3.ipynb`](3_3_E3.ipynb)
- [`3_3_E4.ipynb`](3_3_E4.ipynb)

## Training histories

![E1 training history](figures/E1_trainingHistory.png)

*Recovered from saved training histories.*

![E2 training history](figures/E2_trainingHistory.png)

*Recovered from saved training histories.*

![E3 training history](figures/E3_trainingHistory.png)

*Recovered from saved training histories.*

![E4 training history](figures/E4_trainingHistory.png)

*Recovered from saved training histories.*

Weights and serialized models remain local. The notebook displays were reconstructed from the actual saved computational artifacts.
