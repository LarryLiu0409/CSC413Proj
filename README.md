# Sparse Latent Dynamics for Next-Day ETF Return Forecasting

CSC413 final project. **Zhijie Jiang** (`jian1223`) · **Boyu Song** (`songboy3`) ·
**Shuo Liu** (`liushu70`) · **Yanming Zhao** (`zhaoy439`)

We ask whether giving a recurrent return forecaster an **explicit latent dynamical system** helps.
A gated recurrent unit (GRU) or a Transformer compresses 40 trading days × 16 features into a
four-dimensional latent state `z_t`; a learned one-day transition updates it to `ẑ_{t+1}`; a linear
head maps that to next-day log returns for SPY, QQQ, TLT and GLD. Seven models share the features,
splits, optimiser and stopping rule and differ only in the encoder and the transition:

| model | encoder | transition | question it isolates |
|---|---|---|---|
| `GRU` | GRU, 64 units | none (`ẑ = z`) | baseline: no explicit dynamics |
| `GRU+MLP` | GRU | dense MLP `z + F_φ(z)` | does *any* learned transition help? |
| `GRU+SINDy` | GRU | sparse polynomial `z + Θ(z)Ξ`, 15 terms | does a **sparse, interpretable** transition help? |
| `GRU+Fourier` | GRU | sparse Fourier `z + Θ_F(z)Ξ`, 25 terms | does the **basis** matter? |
| `GRU+ODE` | GRU | continuous-time `z + ∫f_φ`, fixed-step RK4 | does **discreteness** matter? |
| `Transformer` | 2-layer Transformer | none | does the **encoder** matter? |
| `Transformer+SINDy` | 2-layer Transformer | sparse polynomial | encoder × sparse transition |

**Result.** On the 2022–2025 holdout, no learned model beats a zero-return forecast, and no
transition variant beats the plain GRU reliably. §5 explains why this is a property of the target
and not a bug, and §6 reproduces the same pipeline successfully on a target that *is* predictable
(volatility). Full write-up: [`final_report_short.tex`](final_report_short.tex) /
[`final_report_revised.pdf`](final_report_revised.pdf).

## Model architecture

Forward pass, in order: (1) a 40-day × 16-feature window is encoded by a GRU (64 units, zero
initial state) or a two-layer pre-layer-norm Transformer (`d_model = 64`, 4 heads, feed-forward
width 128, dropout 0.1) into four latent coordinates `z_t = tanh(·)`, which keeps the state bounded;
(2) a learned one-day transition updates them to `ẑ_{t+1} = z_t + g(z_t)`; (3) a linear head maps
`ẑ_{t+1}` to the four next-day log returns; (4) during training only, the *next* window is encoded
with the same parameters to provide the dynamics-consistency target `E_θ(X_{t+1})` (dashed branch,
stop-gradient). Inference uses `X_t` alone, so no future information enters a forecast.

![The sparse latent-transition variant in detail](figs/model_architecture_clean.png)

The diagram above is the **sparse variant** (`GRU+SINDy`) in detail: window → GRU encoder → sparse
residual transition `ẑ_{t+1} = z_t + Θ(z_t)Ξ` with `Ξ ∈ ℝ^(15×4)` → forecast head, together with the
training-only branches that make up the objective — dynamics consistency against `E_θ(X_{t+1})`, the
prediction loss, the optional reconstruction `D(z_t) ≈ x_t`, and the sparsity penalty `‖Ξ‖₁`.

![The shared pipeline and the five transitions](figs/fig_arch_shared.png)

The second diagram shows the same pipeline as a **zoo**: all seven models share the encoder → latent
→ head interface and differ only inside two blocks — the encoder (GRU or Transformer) and the
transition (identity, dense MLP `F_φ`, polynomial `Θ(z)`, Fourier `Θ_F(z)`, or an RK4-integrated
vector field `f_φ`). Parameter counts for every variant are in *Model size* below.

## Repository contents

| path | what it is |
|---|---|
| `latent_dynamics_gru_sindy.ipynb` | the whole experiment, end to end (34 cells, 18 code) |
| `final_report_short.tex` / `final_report_revised.pdf` | **the report** for this seven-model experiment (NeurIPS preprint style) |
| `analysis_extras/` | scripts and figures for the extra analyses (paired block bootstrap, dynamics-off, sparsity curve) |
| `scripts/eda.py` | standalone data download + exploratory figures |
| `scripts/report_figures.py` | regenerates the report's data figure |
| `data/` | cached price panel (git-ignored) and summary statistics |
| `figs/`, `results/` | figures and result tables written by the notebook |
| `neurips_2026.tex`, `neurips_2026_revised.tex` | the proposal source and its revised version |
| `neurips_2026.sty` | style file |

**Where the numbers live.** `final_report_short.tex` is the write-up of the seven-model
experiment; the notebook and `results/` are the authoritative record it summarises, and every table
in this README was recomputed from `results/` by the commands in *Reproducing*. The report's own
figures are `figs/model_architecture_clean.png`, `figs/report_fig_acf.png`,
`figs/report_fig_amplitude.png` and `figs/report_fig_vol.png`.

## Reproducing

```bash
python -m pip install -r requirements.txt
jupyter lab latent_dynamics_gru_sindy.ipynb      # then "Run all"
```

- `CFG.quick = True` (notebook §0.2) gives a sub-minute smoke run at 3 epochs; keep it `False` for
  the numbers below.
- One full pass is **49 model fits ≈ 21 min on a Colab T4 GPU** (30–60 min on CPU).
- The first run downloads the panel from Yahoo Finance and caches `data/etf_daily.csv`; the notebook
  records its SHA-256 in `results/data_sha256.txt` because Yahoo occasionally revises history.
- `CFG.target = "vol"` switches to the volatility control of §6; `CFG.horizon = 5` runs the
  five-day-horizon check.
- Everything is written relative to the working directory (`data/`, `figs/`, `results/`).

## Data

Daily adjusted closes and volumes for **SPY, QQQ, TLT, GLD**, 2010-01-04 → 2025-12-31: 4,024
trading dates, 4,023 daily return vectors, no missing closes. The 16 features per day are the log
return, trailing 20-day annualised volatility, 20-day momentum and log relative volume of each ETF,
standardised (and clipped at `|z| ≤ 3.56`) using **training days only**. Each label is the next-day
log return. Samples are assigned to the split of the **day they predict**, and labels that would
straddle a boundary are purged; nothing future enters a feature.

| split | years | model windows | stressed share |
|---|---|---:|---:|
| train | 2010–2019 | 2,456 | 19.7% |
| validation | 2020–2021 | 505 | 35.6% |
| test | 2022–2025 | 1,003 | 31.7% |

"Stressed" = SPY trailing 20-day annualised volatility above 17.4% (the training-period 80th
percentile); 318 stressed and 685 calm test dates. See [`results/summary_stats.txt`](results/summary_stats.txt)
for return moments and calm/stress correlations.

## Model size

| component | params | | model | total |
|---|---:|---|---|---:|
| GRU (16→64, 1 layer) | 15,744 | | `GRU` | 16,104 |
| hidden → latent projection | 260 | | `GRU+MLP` | 16,396 |
| forecast head | 20 | | `GRU+SINDy` | 16,164 |
| reconstruction decoder | 80 | | `GRU+Fourier` | 16,204 |
| | | | `GRU+ODE` | 16,396 |
| Transformer: input proj 1,088 + positions 4,096 + 2 layers 66,944 + LayerNorm 128 + proj 260 + head/decoder 100 | 72,616 | | `Transformer` | 72,616 |
| | | | `Transformer+SINDy` | 72,676 |

## Training

AdamW (lr 1e-3, weight decay 1e-2), batch 64, global gradient-norm clipping 1.0, ≤ 80 epochs with
early stopping after 12 epochs without a strict improvement in validation MSE (best weights
restored), seeds 0/1/2. Objective:
`L = MSE(hat_y, y) + λ_d‖E_θ(X_{t+1}) − ẑ_{t+1}‖² + λ_s‖Ξ‖₁ + λ_r L_rec`, with `λ_r = 1e-4`.
`λ_d ∈ {1e-4, 1e-3, 1e-2}` and, for the sparse transitions, `λ_s ∈ {1e-2, 1e-1, 1e0, 1e1}` are
selected on **validation MSE with seed 0** and then frozen — 44 runs, see
[`results/val_grid_search.csv`](results/val_grid_search.csv). Selected:
`GRU` (0, 0), `GRU+MLP` (1e-2, 0), `GRU+SINDy` (1e-2, 1e-2), `GRU+Fourier` (1e-3, 1e-2),
`GRU+ODE` (1e-4, 0), `Transformer` (0, 0), `Transformer+SINDy` (1e-2, 1e-1).

![Training curve of the selected GRU+SINDy run](figs/results_learning_curves.png)

## Results (test 2022–2025; 1,003 days × 4 ETFs)

Metrics are computed **per seed** and averaged over seeds 0–2 (± is the seed standard deviation).
MSE and MAE are in return units (×10⁻⁴ for MSE, % for MAE); direction counts a zero forecast as
"up", so the zero baseline scores the observed up-rate.

| model | MSE ×10⁻⁴ | calm | stressed | MAE (%) | direction (%) |
|---|---:|---:|---:|---:|---:|
| zero-return (baseline) | **1.406** | **0.964** | **2.359** | **0.864** | **53.19** |
| `GRU` | 1.608 ± 0.054 | 1.079 | 2.747 | 0.932 | 50.84 |
| `GRU+MLP` | 1.672 ± 0.100 | 1.131 | 2.839 | 0.960 | 49.98 |
| `GRU+SINDy` | 1.637 ± 0.084 | 1.090 | 2.816 | 0.933 | 50.52 |
| `GRU+Fourier` | 1.587 ± 0.028 | 1.079 | 2.681 | 0.927 | 51.50 |
| `GRU+ODE` | 1.728 ± 0.107 | 1.171 | 2.928 | 0.976 | 50.42 |
| `Transformer` | 1.417 ± 0.007 | 0.977 | 2.364 | 0.868 | 50.41 |
| `Transformer+SINDy` | 1.412 ± 0.005 | 0.971 | 2.361 | 0.866 | 51.50 |

Source tables: [`results/metrics_test.csv`](results/metrics_test.csv),
[`results/metrics_validation.csv`](results/metrics_validation.csv), per-seed in
[`results/metrics_test_per_seed.csv`](results/metrics_test_per_seed.csv). All 84,252 individual
test forecasts (model × seed × ETF × date) are in
[`results/test_predictions.csv`](results/test_predictions.csv).

**Why every model loses to "predict zero".** For any forecast,
`MSE(ŷ) − MSE(0) = mean(ŷ²) − 2·mean(y·ŷ)`. Computed from the prediction dump (×10⁻⁴):

| model | mean(ŷ²) — the bet | 2·mean(y·ŷ) — recovered | MSE − MSE(0) |
|---|---:|---:|---:|
| `GRU` | 0.270 | 0.068 | +0.202 |
| `GRU+MLP` | 0.330 | 0.064 | +0.266 |
| `GRU+SINDy` | 0.291 | 0.060 | +0.232 |
| `GRU+Fourier` | 0.257 | 0.076 | +0.181 |
| `GRU+ODE` | 0.379 | 0.057 | +0.322 |
| `Transformer` | 0.018 | 0.007 | +0.011 |
| `Transformer+SINDy` | 0.011 | 0.006 | +0.006 |

The forecasts *do* align with outcomes (the second column is positive), but their variance costs
three to seven times more than the alignment earns. The Transformer's small MSE is bought by
betting 15–25× less, not by predicting better.

**Significance** (paired block bootstrap, 20-day blocks, B = 2,000, vs `GRU`): `GRU+MLP` +0.064
[−0.003, +0.130] (p = 0.064); `GRU+SINDy` +0.030 [+0.006, +0.058] (p = 0.015); `GRU+Fourier` −0.021
[−0.047, +0.001] (p = 0.070); `GRU+ODE` +0.120 [+0.056, +0.189] (p < 0.001); `Transformer` −0.191
(p < 0.001); `Transformer+SINDy` −0.196 (p < 0.001). Re-running the pipeline moves `GRU+SINDy`
between 1.611 and 1.637 (both observed), i.e. by about the size of its "significant" gap, so the
reliable statement is that **the transition form has no beneficial effect** — not that a particular
variant is worse.

**Using actual forecasts.** Two SPY examples from the seed-0 `GRU+SINDy` model
([`results/examples.csv`](results/examples.csv)):

| outcome | target date | forecast (%) | observed (%) | \|error\| (pp) | zero-forecast error (pp) |
|---|---|---:|---:|---:|---:|
| success | 2022-01-11 | +0.259 | +0.907 | 0.647 | 0.907 |
| failure | 2022-01-03 | −0.077 | +0.577 | 0.655 | 0.577 |

## Latent-dynamics diagnostics

- **The learned transitions are basically unused.** Replacing the transition by the identity at
  inference changes test MSE by −0.0004 ×10⁻⁴ for `GRU+SINDy` (p = 0.06) and +0.0012 for
  `GRU+Fourier` (p = 0.042). The one-step latent error equals that of the identity map
  (1.9 × 10⁻⁴, [`results/latent_error.csv`](results/latent_error.csv)).
- **The dense and ODE transitions are worse than doing nothing.** They displace the state
  50–1000× further and fit the encoder's own next representation worse than the identity
  (5.6 × 10⁻³ and 1.5 × 10⁻¹ vs 3 × 10⁻⁴); their heads compensate, so removing the transition
  destroys them (MSE 1.81 → 36.5 and 1.88 → 183.9; see
  `analysis_extras/fig_dynamics_off.png`).
- **The ℓ1 penalty never selects under AdamW.** `results/retained_terms_summary.csv` reports
  **0 exactly-zero coefficients out of 60** (polynomial) and **0 of 100** (Fourier) at every `λ_s`
  up to 1e1; the 1 %-of-maximum rule marks 100 %, 100 % and 97 % active, so "retained terms" from
  such a fit are a shrinkage artefact. With a proximal soft-threshold step, 44 of 60 coefficients
  can be zeroed at unchanged error — sparsity is reachable and free, because the transition
  contributes almost nothing.
- **Active-set stability is uninformative here**: Jaccard agreement between frozen-encoder refits is
  0.95–0.98 ([`results/stability.csv`](results/stability.csv)), but the active sets are ≈100 %
  dense, so agreement is trivial.

## Positive control: volatility *is* predictable

Same pipeline, target `log(r² + 1e-8)` standardised on training statistics, benchmarked against
20-day persistence: every model beats the benchmark by **25.5–26.6 %** of MSE (R² = +0.24…+0.26,
IC = 0.23…0.28, R²_train ≈ 0.33 vs R²_test ≈ 0.26, i.e. no train/test gap). The implementation
learns; the negative result is about the return target. The transition variants are again
indistinguishable (0.878 vs 0.880).

## Limitations

Four liquid US-listed ETFs, daily closes, one chronological holdout. Four funds carry roughly two
independent risks (SPY–QQQ correlate at 0.90–0.95 in the tails), which limits statistical power.
Closing prices omit intraday and overnight information, and Yahoo may revise history. The
diagnostics were developed while inspecting this test period, so they are **exploratory**; a
confirmatory claim needs a rolling-origin evaluation or an untouched holdout. Relative coefficient
thresholds depend on scale, and the learned terms describe patterns in model coordinates with no
claim of economic causation. Presenting directional accuracy as expected trading profit would
mislead: the evaluation excludes costs, position sizing and execution. Nothing here is investment
advice.

## Team

| member | contribution |
|---|---|
| **Shuo Liu** | data acquisition and validation, chronological splits and leakage control, exploratory analysis and figures, first report draft |
| **Boyu Song** | direct-GRU and zero-return baselines, validation tuning, reproducible training scripts, README and requirements |
| **Zhijie Jiang** | dense / sparse (polynomial + Fourier) / continuous-time transitions, consistency and sparsity losses, information diagnostics (IC, shrinkage, paired bootstrap), sparsity mechanism, volatility control, architecture figure, final report |
| **Yanming Zhao** | model-comparison coordination, regime-stratified evaluation, per-ETF breakdowns, plots and tables, proposal and report assembly |

## Note on the committed artefacts

`results/` was regenerated by the current seven-model notebook: `metrics_test.csv`,
`metrics_validation.csv`, `metrics_test_per_seed.csv`, `val_grid_search.csv` (44 runs),
`test_predictions.csv` (84,252 forecasts), `training_history.csv`, `examples.csv`,
`retained_terms_summary.csv`, `stability.csv`, `latent_error.csv`, `runs.csv`, `config.json`,
`data_sha256.txt`, together with `figs/results_learning_curves.png`. Three files are leftovers from
the earlier three-model run and are **not** produced by the current code under those names -- they
are rewritten on the next run as `metrics_validation_per_seed.csv` and `sindy_terms_*.csv`:
`metrics_validation_per_seed.csv` and `sindy_terms.csv` (in `results/`), and
`figs/fig5_training_and_mse.png`, `figs/fig6_forecasts_strata_sindy.png`. `results/summary_stats.txt`
is data-only (return moments, splits, calm/stress correlations) and is unaffected by the model set.
The report itself uses `figs/model_architecture_clean.png`, `figs/report_fig_acf.png`,
`figs/report_fig_amplitude.png` and `figs/report_fig_vol.png`; `figs/fig1...fig4` and
`figs/fig_arch_shared.png` support this README, and `analysis_extras/` holds the extra
diagnostics (paired bootstrap, dynamics-off, sparsity curve).
