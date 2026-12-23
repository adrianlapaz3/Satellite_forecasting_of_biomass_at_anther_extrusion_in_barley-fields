> **Historical documentation.** Numerical results below predate the post hoc Test restriction. Use the executed revision and its generated tables for the analytical population.

# 3.2. Hyperparameter optimization

[NDVI modelling overview](../README.md) · [Repository overview](../../README.md)

## Protocol

One Optuna study per experiment (TPE sampler, seed 42, 10 start-up trials, constant-liar policy with a single ask-tell coordinator, 25 trials, no pruning) on the fixed 10 % per-field sample of Train (608,406 trajectories) and Validation (157,766 trajectories) built in stage 3.1. The objective is the autoregressive RRMSE on the observed Validation (2026) references of that sample (814,174 pixel-weeks). All trials share the same development indices and initialization seed; the first trial evaluates the initial candidate (hidden 128, learning rate 1e-3, L2 1e-4). The budget counts attempted trials; in the saved runs all 25 trials of each experiment completed. Test is never read.

| Hyperparameter | Search space |
| --- | --- |
| Hidden size (one LSTM layer per encoder and decoder) | categorical {32, 48, 64, 84, 128} |
| Learning rate (Adam) | log-uniform [1e-4, 2e-2] |
| L2 coefficient (lambdaL2) | log-uniform [1e-6, 1e-3] |

Fixed settings: encoder 9 steps, decoder 12 steps, Huber loss (delta 0.05), gradient clipping (norm 0.5), batch 2,048, up to 100 epochs, learning-rate halving on plateau (patience 10, at most 5 reductions) and early stopping (patience 5, 0.01 RRMSE points). Teacher forcing uses the jointly reconstructed development trajectories.

![Seq2Seq model](../../figures/seq2seqModel.png)

*Figure: LSTM Seq2Seq model whose hidden size, learning rate and L2 coefficient are searched here. Upper panel, training with teacher forcing; lower panel, autoregressive inference. LSTM, long short-term memory.*

## Selected configurations

| Experiment | Encoder features | Best trial | Hidden size | Learning rate | L2 | Best epoch (subset) | Validation RRMSE (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 1 | 23 | 32 | 0.00854 | 1.0e-6 | 28 | 13.93 |
| E2 | 4 | 22 | 48 | 0.00533 | 8.0e-4 | 9 | 11.88 |
| E3 | 8 | 5 | 64 | 0.01526 | 7.9e-4 | 7 | 12.31 |
| E4 | 11 | 13 | 48 | 0.00266 | 3.5e-4 | 23 | 11.62 |

Values are the `bestHyperparameters.json` outputs printed by each notebook. The subset RRMSE and epoch are diagnostic only: the final models (3.3) are retrained on the full supervised Train and select their own stopping epoch on the full Validation partition. The selected L2 values sit at the lower bound for E1 and near the upper bound for E2 and E3, so the L2 range could be revisited; this was not done in the current run.

<p align="center"><img src="figures/3_2_E2/cell_23_output_03.png" width="640" alt="Optuna trials of E2"></p>

Figure. Optuna study of E2: autoregressive Validation RRMSE (%) of each completed trial (points) and best value so far (step line) over the 25 trials; the minimum is trial 22 (11.88 %). RRMSE, relative root mean square error.

## Notebooks

- [`3_2_E1.ipynb`](3_2_E1.ipynb)
- [`3_2_E2.ipynb`](3_2_E2.ipynb)
- [`3_2_E3.ipynb`](3_2_E3.ipynb)
- [`3_2_E4.ipynb`](3_2_E4.ipynb)

Each notebook verifies the 3.1 fingerprints and the temporal protocol (`partitionPolicy: temporalHoldout2026`), runs a development-only smoke fit, executes or resumes the study (`src/hyperparameterOptimization.py`; the coordinator is the sole Optuna database writer, workers may run on several GPUs through `src/parallelExecution.py`), then exports the selected configuration, scheduler policy and software versions for notebook 3.3. In `load` mode the notebook displays the saved trial table and history without refitting. Each notebook saves two figures under [`figures/`](figures/): `<E>_optunaTrials` (objective of each completed trial and best-so-far trajectory) and `<E>_bestTrialHistory` (teacher-forced Train and Validation loss, and autoregressive Validation RRMSE with the selected epoch, for the best trial). The copies that correspond to the saved notebook outputs are `figures/3_2_E*/cell_23_output_03.png` (trials) and `cell_23_output_04.png` (best-trial history); the top-level `E*_optunaTrials.{png,pdf}` and `E*_bestTrialHistory.{png,pdf}` in this copy predate the executed notebooks and show objective values that differ from their trial tables (for example a minimum near 10.8 % for E2 instead of 11.88 %), so they should not be read as the current study. The study databases, `optimizationTrials.csv`, per-trial `history.csv` and trial weights stay in `data/`, which is not bundled.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., Koyama, M., 2019. Optuna: a next-generation hyperparameter optimization framework. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, 2623–2631. https://doi.org/10.1145/3292500.3330701
- Kingma, D.P., Ba, J.L., 2015. Adam: a method for stochastic optimization. International Conference on Learning Representations (ICLR). https://arxiv.org/abs/1412.6980
- Huber, P.J., 1992. Robust estimation of a location parameter. In: Breakthroughs in Statistics: Methodology and Distribution, Springer, 492–518. https://doi.org/10.1007/978-1-4612-4380-9_35
- Sutskever, I., Vinyals, O., Le, Q.V., 2014. Sequence to sequence learning with neural networks. Advances in Neural Information Processing Systems 27, 3104–3112.
- Chai, T., Draxler, R.R., 2014. Root mean square error (RMSE) or mean absolute error (MAE)? Arguments against avoiding RMSE in the literature. Geoscientific Model Development 7, 1247–1250. https://doi.org/10.5194/gmd-7-1247-2014
