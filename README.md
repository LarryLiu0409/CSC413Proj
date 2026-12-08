# Sparse latent dynamics for next-day ETF returns

This CSC413 project compares seven models that predict next-day log returns for SPY, QQQ, TLT and GLD: three GRU transitions (direct, dense MLP, sparse polynomial) plus a Fourier-basis sparse transition, a continuous-time (neural ODE) transition, and two Transformer-encoder variants. The research question is whether imposing a sparse transition on a learned market state improves forecasts, including under market stress.

## Reproducing the experiment

Use Python 3.12. Install the dependencies with `python -m pip install -r requirements.txt`, open `latent_dynamics_gru_sindy.ipynb` with Jupyter from the repository root and run all cells. Keep `quick=False` for the full experiment. The first run needs internet access to download adjusted prices and volumes from Yahoo Finance. A local cache in `data/etf_daily.csv` is reused if present. Yahoo can revise historical observations. Compare the cache checksum to [the reference run](results/data_sha256.txt). The notebook writes figures and CSV tables relative to its working directory.

## Data and preprocessing

The panel contains 4,024 trading dates from January 2010 through December 2025 and 4,023 daily returns. For each ETF the inputs are one-day log return, trailing 20-day annualized volatility, 20-day cumulative log return, and log volume relative to its 20-day mean. Training observations determine feature scaling and clipping. Each forecast uses the preceding 40 trading days. Splits follow the target date. Validation and test windows can use earlier observable history. After warm-up there are 2,456 training windows (2010â€“19), 505 validation windows (2020â€“21) and 1,003 test windows (2022â€“25). Stress is measured at the forecast origin using SPY volatility above its training-period 80th percentile (about 17.4% annualized). [Data statistics](results/summary_stats.txt)

## Models and training

![GRU encoder, sparse residual transition and forecast head](model_architecture_clean.png)

Each model learns its own encoder under the same architecture. A 64-unit GRU maps 40 Ã— 16 inputs to a final hidden state. A linear projection and tanh give four latent coordinates. The direct model passes those coordinates to a four-output linear head. The other models add a learned increment first. The MLP uses a hidden layer of width 32. SINDy evaluates the constant, four linear terms and ten quadratic terms, multiplying the resulting 15 features by a 15 Ã— 4 coefficient matrix. A linear decoder reconstructs the final input features during training.

| Component | Trainable parameters |
|---|---:|
| GRU, three gates with input and recurrent weights and two biases per gate | 15,744 |
| Hidden-to-latent projection | 260 |
| Forecast head | 20 |
| Training decoder | 80 |
| Additional transition (direct / MLP / SINDy) | 0 / 292 / 60 |
| **Total (direct / MLP / SINDy)** | **16,104 / 16,396 / 16,164** |

AdamW uses learning rate 0.001, weight decay 0.01, batch size 64 and gradient clipping at 1. The best validation-MSE epoch is restored, with patience 12 and at most 80 epochs. The decoder loss weight is 0.0001. Seed 0 selects transition-consistency and sparsity weights by validation MSE over 0.0001, 0.001 and 0.01. The winning settings are frozen for seeds 0, 1 and 2. [Grid search](results/val_grid_search.csv) Â· [Selected settings and epochs](results/runs.csv)

![Training objective and validation return MSE for the selected SINDy run](figs/results_learning_curves.png)

![Validation learning curves (seed 0) and split-specific forecast errors](figs/fig5_training_and_mse.png)

## Forecast evaluation

Test metrics pool observations across the four ETFs. Uncertainty below is the population standard deviation across the three training seeds. It describes optimization variability. Directional accuracy counts zero as an up forecast, so the zero benchmark's accuracy equals the fraction of nonnegative targets.

| Model | MSE Ã— 10â´ | Calm MSE Ã— 10â´ | Stress MSE Ã— 10â´ | MAE (%) | Direction (%) |
|---|---|---|---|---|---|
| zero-return | 1.406 | 0.964 | 2.359 | 0.864 | 53.190 |
| GRU | 1.608 Â± 0.054 | 1.079 Â± 0.034 | 2.747 Â± 0.124 | 0.932 Â± 0.020 | 50.839 Â± 0.791 |
| GRU+MLP | 1.672 Â± 0.100 | 1.131 Â± 0.055 | 2.838 Â± 0.199 | 0.960 Â± 0.033 | 49.983 Â± 0.338 |
| GRU+SINDy | 1.664 Â± 0.104 | 1.128 Â± 0.043 | 2.820 Â± 0.239 | 0.946 Â± 0.029 | 51.429 Â± 0.616 |

The zero-return benchmark has the lowest overall test MSE in this run. Short-horizon returns show little serial correlation compared with absolute returns in the exploratory analysis. A model can capture persistent volatility while gaining little accuracy in forecasting signed returns. This is one possible explanation for the errors. [Validation metrics](results/metrics_validation_per_seed.csv) Â· [Test metrics](results/metrics_test_per_seed.csv)

### Two actual SPY forecasts

For the validation-selected SINDy seed (0), take the earliest test date with a correct direction and the earliest with an incorrect direction. Values are log returns in percent. These examples illustrate the direction metric. The full table above measures aggregate performance.

| Target date | Predicted (%) | Actual (%) | Direction |
|---|---|---|---|
| 2022-01-03 | 0.477 | 0.577 | correct direction |
| 2022-01-04 | 0.305 | -0.033 | incorrect direction |

## Latent dynamics

At the threshold of 1% of the largest absolute coefficient, 48 of 60 coefficients are active across 15 distinct monomials. [All coefficients](results/sindy_terms.csv). The one-step error is the squared Euclidean distance to the encoded next window, averaged across eligible windows. Its test mean is 0.002710. [Validation and test errors](results/latent_error.csv)

The encoder and head from the validation-selected SINDy run are held fixed. Each block starts with zero coefficients and refits the transition using the selected prediction, consistency and sparsity objective. Thresholds are relative to each block's own largest coefficient. Jaccard measures overlap of active coefficient positions in these fixed coordinates.

| Block A | Block B | Jaccard |
|---|---|---|
| train 2010-2014 | train 2015-2019 | 0.793 |
| train 2010-2014 | val 2020-2021 | 0.780 |
| train 2015-2019 | val 2020-2021 | 0.644 |

## Limitations and ethical considerations

Four liquid US-listed ETFs and a single chronological holdout limit generalization to individual stocks, other markets and later shocks. Relative coefficient thresholds depend on scale. The learned terms describe patterns in model coordinates and provide no evidence of economic causation. Presenting directional accuracy as expected trading profit could mislead investors because the evaluation excludes trading costs, position sizing and execution.

## Team responsibilities (proposal allocation)

- Shuo Liu â€” ETF data validation, chronological splits, leakage checks and exploratory figures.
- Boyu Song â€” direct GRU and zero-return baselines, validation tuning and reproducible training scripts.
- Zhijie Jiang â€” dense and sparse transitions, consistency loss and sparsity diagnostics.
- Yanming Zhao â€” model comparisons, regime evaluation, plots and report coordination.


The CSV tables in `results/` are the artefact dump of the run recorded in `results/data_sha256.txt` (the three-GRU configuration). Re-running the notebook overwrites them with the current seven-model configuration; `final_report.tex` reports the seven-model numbers.

