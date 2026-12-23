> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 3.3. Model training

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Protocol

Each experiment is retrained with the configuration selected in 3.2, unchanged, on the full supervised Train population (6,103,907 trajectories, seasons 2019–2023) and selects its stopping epoch on the full supervised Validation population (1,582,263 trajectories, season 2026). One LSTM layer per encoder and decoder, Adam, Huber loss (delta 0.05), L2 regularization, batch 2,048, up to 100 epochs, learning-rate halving on plateau and early stopping on the autoregressive Validation RRMSE. The best weights are restored and saved. Seed 42 is designated the primary model before any Test evaluation and feeds the APAR–RUE biomass chain; seeds 11, 22, 33, 44 and 55 are replicates that quantify training variability. The seed controls weight initialization and row shuffling; bitwise reproducibility across hardware is not guaranteed.

![Seq2Seq model](../../figures/seq2seqModel.png)

*Figure: LSTM Seq2Seq model. Upper panel, training model: the decoder receives the observed previous value at every step (teacher forcing). Lower panel, inference model: the decoder receives its own previous prediction. LSTM, long short-term memory; z = (c_n, h_n), context vector.*

Training uses the upper configuration on the jointly reconstructed development trajectories; model selection and all later evaluation use the lower, autoregressive configuration on observed references only, so the exposure-bias gap between the two modes is already included in the selection metric.

## Training summary (Validation 2026, autoregressive RRMSE)

| Experiment | Parameters | Seed 42: best epoch / epochs run | Seed 42 RRMSE (%) | Replicates mean ± SD (%) | Replicate best epochs (11, 22, 33, 44, 55) |
| --- | --- | --- | --- | --- | --- |
| E1 | 8,737 | 34 / 84 | 14.21 | 14.21 ± 0.07 | 19, 37, 6, 7, 12 |
| E2 | 19,825 | 10 / 65 | 12.35 | 12.28 ± 0.12 | 18, 26, 27, 23, 4 |
| E3 | 35,649 | 8 / 63 | 12.21 | 12.67 ± 0.32 | 18, 7, 27, 15, 20 |
| E4 | 21,169 | 5 / 60 | 12.27 | 11.98 ± 0.34 | 27, 1, 3, 45, 5 |

Values are the per-seed result tables printed by each notebook (sample SD over the five replicates, primary excluded). Several runs reached their best Validation RRMSE very early: E4 seed 22 at epoch 1, E4 seed 33 at epoch 3, E2 seed 55 at epoch 4, E4 seeds 42 and 55 at epoch 5, E1 seeds 33 and 44 at epochs 6–7. Training continued for 56–84 epochs in all cases because the learning-rate schedule must bottom out before early stopping is armed, but the selected weights for those seeds are those of the first epochs. The primary model is not replaced by the best replicate.

## Notebooks

- [`3_3_E1.ipynb`](3_3_E1.ipynb)
- [`3_3_E2.ipynb`](3_3_E2.ipynb)
- [`3_3_E3.ipynb`](3_3_E3.ipynb)
- [`3_3_E4.ipynb`](3_3_E4.ipynb)

Each notebook verifies the 3.2 handoff (study protocol SHA-256, dataset fingerprints, identical software versions), checks the architecture and the teacher-forced target shift on a small batch, trains the six seeds through `src/modelTraining.py` (one coordinator, at most one worker per seed, several GPUs allowed), and publishes the model manifest. Completed seeds are reused after fingerprint checks; an interrupted run must be restarted explicitly. The training-history figure (`<E>_trainingHistory`) is saved under `figures/<notebook>/`, empty in this copy; weights and `result.json` files stay in `data/`.

## Replicate variability on Test

![Training seed variability](../../7_Results/figures/trainingSeedVariability.png)

*Figure: pooled Test (2024–2025) RRMSE of the primary model (diamond) and of the five replicate seeds (dots, with mean ± SD) for E1–E4, from `7_Results/tables/ndvi_seed_variability.csv`. RRMSE, relative root mean square error.*

Replicate pooled Test RRMSE: E1 18.90 ± 0.50, E2 13.72 ± 0.32, E3 15.50 ± 0.85, E4 14.94 ± 0.90 %. Test metrics are computed in 3.4 and never used to choose a seed or an epoch.

## References

- Sutskever, I., Vinyals, O., Le, Q.V., 2014. Sequence to sequence learning with neural networks. Advances in Neural Information Processing Systems 27, 3104–3112.
- Mu, Y., Wang, M., Zheng, X., Gao, H., 2023. An improved LSTM-Seq2Seq-based forecasting method for electricity load. Frontiers in Energy Research 10, 1093667. https://doi.org/10.3389/fenrg.2022.1093667
- Zhang, H., Tang, Z., Xie, Y., Zheng, Z., Gui, W., 2025. Multihorizon KPI forecasting in complex industrial processes: an adaptive encoder–decoder framework with partial teacher forcing. IEEE Transactions on Cybernetics 55, 2705–2718. https://doi.org/10.1109/TCYB.2025.3554475
- Li, S., Wang, T., Li, G., Skulstad, R., Zhang, H., 2024. Short-term ship roll motion prediction using the encoder–decoder Bi-LSTM with teacher forcing. Ocean Engineering 295, 116917. https://doi.org/10.1016/j.oceaneng.2024.116917
- Huber, P.J., 1992. Robust estimation of a location parameter. In: Breakthroughs in Statistics: Methodology and Distribution, Springer, 492–518. https://doi.org/10.1007/978-1-4612-4380-9_35
- Kingma, D.P., Ba, J.L., 2015. Adam: a method for stochastic optimization. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980
- Moriasi, D.N., Arnold, J.G., Van Liew, M.W., Bingner, R.L., Harmel, R.D., Veith, T.L., 2007. Model evaluation guidelines for systematic quantification of accuracy in watershed simulations. Transactions of the ASABE 50, 885–900. https://doi.org/10.13031/2013.23153
