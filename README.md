# Sparse Latent Dynamics for Financial Forecasting under Market Shifts

CSC413 final project. **Zhijie Jiang** (`jian1223`) · **Boyu Song** (`songboy3`) ·
**Shuo Liu** (`liushu70`) · **Yanming Zhao** (`zhaoy439`)

---

## Introduction: the model we build

We build a **recurrent sequence model with an explicit latent dynamical system** and ask whether that
structure helps it forecast next-day returns.

A gated recurrent unit (GRU) — or, in two of the variants, a Transformer — compresses the last 40
trading days × 16 daily features into a four-number latent state `z_t`. A **learned one-day
transition** then moves that state forward to `ẑ_{t+1}`, and a linear head maps the predicted state to
the four next-day log returns of SPY, QQQ, TLT and GLD.

The transition is where the inductive bias lives, and it is the object under test. In the sparse
variant it is a short, readable formula built from a few terms of a polynomial or Fourier library
(sparse identification of nonlinear dynamics, SINDy); the other variants replace it with nothing, a
dense MLP, or a neural ODE. Seven models share the same features, splits, optimiser and stopping rule
and differ only in the encoder and the transition, each trained with three random seeds.


---

## Model

### Architecture and the forward pass

![Pipeline of the main GRU+SINDy model. Solid arrows are the inference path; the shaded area holds the training-only losses. Blue boxes are learned modules and orange boxes are losses.](figs/model_architecture_clean.png)

The forward pass, step by step:

1. **Input window** `X_t ∈ ℝ^{40×16}`: 40 consecutive trading days × 16 features (four ETFs × four
   features, see *Data*). Every feature is computable at the close of day `t`.
2. **Encoder** `E_θ`, one of two:
   - **GRU** — one 64-unit recurrent layer over the window. Its last hidden state goes through a
     linear layer and a `tanh`, so `|z| ≤ 1` and every library term stays bounded.
   - **Transformer** — each day mapped to 64 dimensions, plus a learned positional embedding, then
     two pre-norm attention layers (4 heads, feed-forward width 128, Gaussian error linear unit
     activation, dropout 0.1); the last day's output is used with the same projection.
3. **Transition** `ẑ_{t+1} = z_t + g(z_t)`, where `g` is one of:
   - **identity** — `g = 0`; this is the direct baseline.
   - **dense MLP** — `g(z) = F_φ(z)`, a small 4 → 32 → 4 network.
   - **sparse polynomial (SINDy)** — `g(z) = Θ(z)Ξ`, where `Θ(·)` is a fixed library producing 15
     candidate terms (a constant, the four coordinates, and their ten quadratic products) and
     `Ξ ∈ ℝ^{15×4}` says how much each term adds to the change of each coordinate. Sparse means most
     of these 60 coefficients are zero.
   - **sparse Fourier** — the same form with the library replaced by `sin(kπz_i)` and `cos(kπz_i)` for
     `k = 1, 2, 3` plus a constant (25 terms).
   - **neural ODE** — a small network gives the velocity of the state, integrated over one day with
     four steps of the fourth-order Runge–Kutta method (RK4).
4. **Forecast head** `h_ψ`: a linear map `ℝ⁴ → ℝ⁴` giving the four next-day log returns.
5. **Training-only branches** (dashed in the figure). The *next* window `X_{t+1}` is encoded with the
   **same** encoder to provide the dynamics-consistency target, and the objective is

   ```
   L = MSE(ŷ_{t+1}, y_{t+1}) + λ_d ‖sg(E_θ(X_{t+1})) − ẑ_{t+1}‖² + λ_s ‖Ξ‖₁ + λ_r L_rec
   ```

   The consistency term asks the predicted state to match the state the encoder actually produces from
   tomorrow's window; without it the transition would just be one more layer. The stop-gradient
   `sg(·)` blocks the gradient through tomorrow's encoding, so the term trains the transition to reach
   that encoding instead of pulling the encoding toward the prediction. The ℓ₁ term applies only to the
   sparse transitions; a small reconstruction term (`λ_r = 10⁻⁴`, a decoder from `z_t` back to the last
   day's features) is used by all models. Inference uses `X_t` alone.

**Table 1: the seven models.** All use lookback 40, latent size 4, batch 64 and a linear head. `λ_d`
and `λ_s` weight the consistency loss and the ℓ₁ penalty and are chosen on validation MSE.

| model | encoder | transition | params | `(λ_d, λ_s)` |
|---|---|---|---:|---|
| `GRU` | GRU (64) | identity | 16,104 | (0, 0) |
| `GRU+MLP` | GRU (64) | dense MLP (32) | 16,396 | (10⁻², 0) |
| `GRU+SINDy` | GRU (64) | polynomial, 15 terms | 16,164 | (10⁻², 10⁻²) |
| `GRU+Fourier` | GRU (64) | Fourier, 25 terms | 16,204 | (10⁻², 10⁻²) |
| `GRU+ODE` | GRU (64) | RK4, 4 sub-steps | 16,396 | (10⁻⁴, 0) |
| `Transformer` | Transformer (2 layers) | identity | 72,616 | (0, 0) |
| `Transformer+SINDy` | Transformer (2 layers) | polynomial, 15 terms | 72,676 | (10⁻², 10⁻²) |

### Parameter count, and where the parameters come from

**The GRU-based models.** One 64-unit GRU layer over 16 input channels has three gates, each with an
input weight (`64·16`), a recurrent weight (`64·64`) and two biases (`64 + 64`), i.e.
`3·(64·16 + 64·64 + 64 + 64) = 15,744` parameters. To these we add the hidden-to-latent projection
`64·4 + 4 = 260`, the forecast head `4·4 + 4 = 20`, and the reconstruction decoder `4·16 + 16 = 80`,
giving **16,104** for the direct model. The transition then adds:

| transition | extra parameters | total |
|---|---:|---:|
| identity | 0 | 16,104 |
| dense MLP (`4 → 32 → 4`) | 292 | 16,396 |
| polynomial `Ξ ∈ ℝ^{15×4}` | 60 | 16,164 |
| Fourier `Ξ ∈ ℝ^{25×4}` | 100 | 16,204 |
| neural ODE (velocity net `4 → 32 → 4`) | 292 | 16,396 |

So the transition — the only thing that differs between these models — is between 0.4 % and 1.8 % of
the parameter count. A larger transition cannot explain a large change in accuracy, and the comparison
is genuinely about structure rather than capacity.

**The Transformer-based models.** 72,616 parameters come from the per-day input projection, the learned
positional embedding, the two pre-norm attention layers (attention and feed-forward blocks, two layer
norms each) and the same projection, head and decoder; adding the 60 polynomial coefficients gives
72,676. The Transformer is therefore about 4.5× larger than the GRU models.

### Two actual test-set examples

Both forecasts are from the sparse model (`GRU+SINDy`, seed 2) on SPY, taken from
`results/examples.csv`; the values are daily log returns in percent, and the forecast is for the
session beginning on the listed date. Both days are calm (not stressed).

| outcome | date | forecast (%) | observed (%) | absolute error (pp) | error of predicting zero (pp) |
|---|---|---:|---:|---:|---:|
| **success** | 2022-01-03 | **+0.397** | +0.577 | **0.180** | 0.577 |
| **failure** | 2022-01-04 | **+0.182** | −0.034 | **0.216** | 0.034 |

Reading them: the forecast is always a small number — a fraction of a percent — which is the correct
order of magnitude for a daily return. On 2022-01-03 SPY rose 0.58 % and the model predicted a rise of
0.40 %, so it beat "predict zero" by a wide margin. On 2022-01-04 SPY was essentially flat (−0.03 %)
while the model predicted a rise of 0.18 %; that bet was wrong, and it lost to predicting zero by
0.18 pp. The two examples illustrate the aggregate result: correct signs happen, the magnitude is always
modest, and the loss is dominated by the size of the bet rather than by the sign. Averaged over the
1,003 test days × 4 assets, this trade-off comes out slightly negative (see *Results*).

---

## Data

### Source

Daily **adjusted** closing prices and volumes downloaded from **Yahoo Finance** with the `yfinance`
package for SPY (US large-cap stocks), QQQ (Nasdaq-100), TLT (long-term US Treasury bonds) and GLD
(gold), from **4 January 2010 to 31 December 2025**. This gives **4,023 daily log returns** with no
missing prices. A SHA-256 checksum of the downloaded panel is stored so the data snapshot can be
identified.

### Summary statistics

Per-ETF daily log-return statistics over the full sample:

| ticker | mean (%) | std (%) | annualised vol (%) | skew | excess kurtosis | min (%) | max (%) | lag-1 ACF | lag-1 ACF of abs. returns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SPY | 0.052 | 1.086 | 17.2 | −0.56 | 12.48 | −11.59 | 9.99 | −0.10 | 0.31 |
| QQQ | 0.068 | 1.302 | 20.7 | −0.39 | 7.47 | −12.76 | 11.34 | −0.09 | 0.26 |
| TLT | 0.011 | 0.951 | 15.1 | −0.03 | 3.46 | −6.90 | 7.25 | −0.04 | 0.23 |
| GLD | 0.032 | 0.998 | 15.8 | −0.52 | 4.77 | −9.19 | 4.79 | −0.02 | 0.08 |

Correlation of daily returns, calm versus stressed days:

| pair | calm | stressed |
|---|---:|---:|
| SPY–QQQ | 0.90 | 0.95 |
| SPY–TLT | −0.22 | −0.38 |
| SPY–GLD | 0.05 | 0.06 |
| TLT–GLD | 0.23 | 0.20 |

Two facts drive the whole project. (i) **The mean is tiny relative to the standard deviation** (0.05 %
vs 1.09 % per day), so under squared error the best constant forecast is essentially "no change".
(ii) **Returns are weakly autocorrelated but absolute returns are strongly autocorrelated** (−0.10 vs
+0.31 at lag 1; the 0.31 stays positive for 30 lags): *magnitude* clusters over time, *direction* does
not. A sequence model can therefore learn how turbulent the market is without being able to predict its
direction — which is exactly the asymmetry this project exploits.

![SPY 20-day realised volatility; the dashed line is the stress threshold at 17.4 %](figs/fig2_spy_vol_stress.png)
![Autocorrelation of SPY returns and of absolute returns, lags 1–30](figs/report_fig_acf.png)

### Transformations (no data augmentation)

**We use no data augmentation.** The only transformations are feature construction, standardisation and
clipping, all of them causal (computable at the close of day `t`):

1. **Target:** `y_{t+1} = log(P_{t+1}/P_t)` for each ETF — a four-dimensional next-day log return.
2. **Four features per ETF, sixteen per day:**

   | feature | definition | what it captures |
   |---|---|---|
   | `ret1` | `r_t = log(P_t/P_{t−1})` | direction |
   | `vol20` | `sd(r_{t−19}, …, r_t)·√252` | current risk level |
   | `mom20` | `Σ_{k=0}^{19} r_{t−k}` | 20-day momentum |
   | `rvol` | `log(V_t / V̄_{t−19:t})` | relative volume |

3. **Standardisation** of each of the 16 channels with training-set mean and standard deviation,
   applied unchanged to validation and test.
4. **Clipping** of standardised values at `|z| ≤ 3.56`, the training 99.5th percentile.

### Train / validation / test split

We train on **2010–2019**, validate on **2020–2021** and test on **2022–2025**. Splitting a time series
is not a formality here, and three decisions matter:

- **A sample belongs to the split of the day it predicts**, not of the day its window starts. Its input
  window may therefore reach back into the previous split — those days are already known at prediction
  time, which is exactly the information a live forecaster has — but a label never crosses a split
  boundary.
- **Windows without a full history are dropped** rather than filled (40 days of features, and the 20-day
  windows inside them, must be complete). After this we have **2,456 training / 505 validation / 1,003
  test samples**.
- **All hyper-parameters and checkpoints are chosen on the validation set.** The test period is used
  only for reporting, and — as noted under *Ethical considerations* — it was inspected repeatedly while
  building the diagnostics, so the test numbers are exploratory.

We also label each forecast day **stressed** if SPY's 20-day realised volatility is above **17.4 %** (the
80th percentile of the training days) and **calm** otherwise. The label is never a model input; it only
groups errors. Stressed days make up 19.7 % of training, 35.6 % of validation and 31.7 % of test days.

---

## Training

### Training curve of the final model

![Training progress of the selected GRU+SINDy run: training objective (left) and validation return MSE used for early stopping (right)](figs/results_learning_curves.png)

The figure shows the selected sparse model (`GRU+SINDy`) during training: the objective falls quickly and
then flattens, while the validation return MSE used for early stopping bottoms out early — the model
reaches its best validation epoch well before the 80-epoch cap and is then restored from that checkpoint.
There is no second improvement later in training, which is consistent with the result that the
transition contributes almost nothing: most of the fitting happens in the encoder and head, and the
auxiliary terms converge without helping the forecast.

### Hyper-parameter tuning

Training settings, identical for all seven models:

| setting | value |
|---|---|
| optimiser | AdamW, learning rate `10⁻³`, weight decay `10⁻²` |
| batch size | 64 |
| epochs / stopping | up to 80, early stopping on validation MSE |
| seeds | 0, 1, 2 (all results are mean ± s.d. over the three seeds) |
| reconstruction weight | `λ_r = 10⁻⁴` |

Only two scalars are searched, and deliberately so, because they are the two knobs that control the extra
terms of the objective:

- **`λ_d`** (dynamics consistency) and **`λ_s`** (ℓ₁ on the sparse coefficients) are selected by
  **validation MSE**, then frozen for the multi-seed runs. The grid is `λ_d ∈ {10⁻⁴, 10⁻³, 10⁻²}` and
  `λ_s ∈ {10⁻², …, 10¹}`; the chosen values are listed per model in Table 1.
- The bounds span "negligible" to "overwhelming" relative to the prediction term, so the search can
  discover — rather than assume — how much the auxiliary losses should count.
- **Architecture choices were not tuned** (64 GRU units, latent size 4, lookback 40, batch 64). Holding
  them fixed is what makes the encoder/transition comparison controlled; it is also a limitation,
  because a different capacity might rank the transitions differently.

For the additional analyses (five-day volatility, walk-forward, ridge and regime-switching baselines) we
use a second selection rule: selecting on validation MSE alone often picks a model that outputs almost a
constant, which scores well only because it stays near zero. We therefore **drop any setting whose
forecast standard deviation is below 1 % of the target's** and pick the best of the rest. Differences
between models are then tested with the Diebold–Mariano statistic on the daily loss difference, using a
heteroskedasticity- and autocorrelation-consistent variance with 5 lags (|DM| > 1.96 is significant at
the 5 % level).

---

## Results

### The measures, and why these ones

All numbers are on the 2022–2025 test set (1,003 days × 4 assets), as mean ± s.d. over three seeds.

| measure | definition | what it answers |
|---|---|---|
| **MSE** (×10⁻⁴) | mean squared error of the next-day return | training-aligned accuracy |
| **`R²`** | `1 − MSE/MSE_baseline`, baseline = always predict a **zero return** | how much better (or worse) than the no-predictability forecast |
| **DA** | share of forecasts with the correct sign, compared with the **up-rate 53.2 %** | does the model beat simply always predicting "up"? |
| **IC** | `corr(ŷ, y)`, the Pearson correlation between forecasts and realised returns | is there information, independent of forecast size? |
| **amplitude** | `E[ŷ²]/E[y²]`, forecast magnitude relative to the target | how big is the bet? |
| **shrinkage `α*`** | factor fitted on validation data that rescales the forecast | `α* = 1` right size, `< 1` too large, `0` no usable information |

The zero-return baseline is the right reference because it is the optimal forecast under no
predictability: the mean return is three orders of magnitude smaller than the standard deviation.
Reporting MSE alone would be uninformative — a model can improve MSE by shrinking its forecast without
learning anything — which is why IC, amplitude and `α*` are reported next to it.

### Quantitative results

**Table 2: test results, 2022–2025.** MSE in `10⁻⁴`; `R²` against the zero-return baseline; `α*` is the
validation-fitted shrinkage and "gain" the improvement after shrinkage.

| model | MSE | val MSE | `R²` | IC | `α*` | gain (%) | amplitude |
|---|---:|---:|---:|---|---:|---:|---:|
| zero-return (baseline) | 1.406 | 2.058 | 0 | – | – | – | 0 |
| `GRU` | 1.608 ± 0.054 | 2.200 | −0.144 | 0.050 ± 0.021 | 0.18 | −0.13 | 0.105 |
| `GRU+MLP` | 1.672 ± 0.100 | 2.340 | −0.189 | 0.048 ± 0.007 | 0.13 | −0.16 | 0.127 |
| `GRU+SINDy` | 1.611 ± 0.068 | 2.196 | −0.146 | 0.045 ± 0.015 | 0.20 | −0.17 | 0.101 |
| `GRU+Fourier` | 1.584 ± 0.041 | 2.199 | −0.127 | 0.044 ± 0.014 | 0.17 | +0.13 | 0.103 |
| `GRU+ODE` | 1.728 ± 0.107 | 2.391 | −0.229 | 0.039 ± 0.012 | 0.12 | −0.47 | 0.117 |
| `Transformer` | 1.417 ± 0.007 | 2.064 | −0.008 | 0.011 ± 0.015 | 0.35 | +0.01 | 0.008 |
| `Transformer+SINDy` | 1.419 ± 0.009 | 2.067 | −0.009 | 0.023 ± 0.022 | 0.40 | +0.10 | 0.008 |

**No model beats the baseline.** All seven models have `R² < 0`. The best (Transformer) is 0.8 % worse than
predicting zero and the worst (`GRU+ODE`) 23 % worse; directional accuracy is 50.0–51.1 %, below the
up-rate of 53.2 %. In both MSE and direction, the models do worse than trivial rules.

**Errors by regime.** Stressed days are about 2.5× harder for every model (GRU: 1.079 → 2.747; baseline:
0.964 → 2.359). The gap comes from the target, not the models — the zero-return baseline shows the same
gap — and the ranking is almost unchanged in both regimes. No model beats the up-rate in either regime
(DA 49.8–51.7 % against 53.9 % calm and 51.6 % stressed), so the sparse transition gives no advantage in
turbulent markets, where it was expected to help most.

**Are the differences real?** We resample the daily squared-error difference against the plain GRU in
20-day blocks (`B = 2,000`), so the intervals respect volatility clustering.

**Table 3: paired 20-day block bootstrap of the test MSE difference against GRU** (`10⁻⁴`; positive means
worse than GRU).

| comparison | ΔMSE | 95 % interval | `p` |
|---|---:|---|---:|
| `GRU+MLP − GRU` | +0.035 | [−0.026, +0.092] | 0.24 |
| `GRU+SINDy − GRU` | +0.002 | [−0.013, +0.014] | 0.76 |
| `GRU+Fourier − GRU` | +0.007 | [−0.020, +0.032] | 0.59 |
| `GRU+ODE − GRU` | +0.028 | [−0.029, +0.083] | 0.30 |
| `Transformer − GRU` | −0.074 | [−0.142, −0.010] | 0.024 |
| `Transformer+SINDy − GRU` | −0.078 | [−0.146, −0.015] | 0.014 |

No transition differs significantly from the plain GRU; for the main sparse model the difference is
**+0.002, interval [−0.013, +0.014], p = 0.76**. Only the two Transformers are significantly better.

**Table 4: is the transition actually used?** (test, seed 0). "Off" replaces the transition with the
identity at inference; Δ is off minus on (in `10⁻⁴`); "flip" is the share of forecasts whose sign changes;
the last two columns are one-step latent errors.

| model | MSE on | MSE off | Δ [95 %] | `p` | flip | latent err. identity | learned |
|---|---:|---:|---|---:|---:|---:|---:|
| `GRU+MLP` | 1.809 | 36.475 | +34.7 [33.9, 35.5] | < 0.001 | 51.9 % | 0.00030 | 0.00556 |
| `GRU+SINDy` | 1.526 | 1.526 | −0.0004 [−0.0007, 0.0002] | 0.061 | 0.5 % | 0.00019 | 0.00019 |
| `GRU+Fourier` | 1.539 | 1.540 | +0.0012 [0.0000, 0.0023] | 0.042 | 2.3 % | 0.00017 | 0.00017 |
| `GRU+ODE` | 1.878 | 183.919 | +182.0 [179.4, 184.8] | < 0.001 | 45.5 % | 0.00029 | 0.15267 |
| `Transformer+SINDy` | 1.405 | 1.406 | +0.0016 [−0.0002, 0.0033] | 0.082 | 8.8 % | 0.00002 | 0.00002 |

**A second target: five-day realised volatility.** To see whether the pipeline can learn from a target that
*does* have signal, we predict the realised volatility of the next five trading days (rv5) from the same
40-day window and compare with persistence (tomorrow's volatility equals the current trailing value). These
runs use the separate selection rule described under *Training*, so they should not be compared row-for-row
with Table 2.

**Table 5: five-day realised volatility, `R²` against persistence (%) and Diebold–Mariano statistic**
(positive DM = better than persistence).

| model | `R²_oos` all | calm | stressed | DM all | calm | stressed |
|---|---:|---:|---:|---:|---:|---:|
| ridge | +26.8 | +31.1 | +16.9 | 6.24 | 6.65 | 1.88 |
| `GRU+SINDy` | +12.7 | +17.8 | +1.2 | 4.59 | 5.20 | 0.95 |
| `GRU+rSINDy` | +3.8 | +18.5 | −29.8 | 2.11 | 5.02 | −1.80 |
| `GRU` | +0.9 | +12.5 | −25.7 | 3.69 | 5.63 | −0.25 |
| `GRU+NODE` | −14.8 | −3.3 | −41.3 | 1.61 | 2.65 | −0.59 |
| `GRU+MLP` | −22.0 | −18.2 | −30.7 | 0.57 | 0.77 | −0.09 |

Volatility is learnable: ridge, `GRU+SINDy` and `GRU` all beat persistence significantly over the full
period, and in stressed markets `GRU+SINDy` is the only neural model that stays above persistence (+1.2 %),
and the most stable across seeds (MSE s.d. 262 against 1,304 for GRU, in `10⁻⁴`). On daily returns, by
contrast, every neural model has negative `R²` in both regimes (−0.4 % to −8.8 %), and only ridge is above
zero, by 0.31 % — too small to count as evidence.

### Qualitative results

- **The sparse transitions are not used.** Their one-step latent error equals the identity's (1.9 × 10⁻⁴
  for `GRU+SINDy`, 1.7 × 10⁻⁴ for `GRU+Fourier`), and switching the transition off at test time changes
  nothing (ΔMSE −0.0004, p = 0.061; sign flips 0.5 %). Table 4.
- **The dense and ODE transitions are worse than doing nothing.** They displace the state far from where the
  encoder lives (latent error 5.6 × 10⁻³ and 1.5 × 10⁻¹, against 3 × 10⁻⁴ for the identity), the head learns
  to compensate, and removing the transition then destroys the forecast (MSE 1.81 → 36.5 and 1.88 → 183.9).
  This is why `GRU+ODE` has the worst test error.
- **The ℓ₁ penalty never selects under AdamW.** No coefficient becomes exactly zero for any `λ_s` from
  `10⁻²` to `10¹`, because a gradient step on `|ξ|` has a fixed size and oscillates around zero. Counting
  "retained terms" from such fits is therefore misleading. With a proximal (soft-threshold) step, at
  `λ_s = 0.03`, **44 of the 60 coefficients are zero and the test error does not change (1.527 vs. 1.526)** —
  sparsity is achievable and free, because the transition barely contributes.
- **Selected terms are only weakly reproducible.** Freezing one encoder and refitting the sparse coefficients
  in two-year blocks gives a mean Jaccard overlap of **0.50 against 0.21 for random choices** on volatility
  (6 terms selected in every block), and **0.42 against 0.28** on returns: more stable than chance, far from
  fixed.
- **No economic value.** A long/short strategy that follows the forecast sign, with 5 basis points per unit
  turnover, gives Sharpe ratios from **−0.43 to 0.33** against **0.79** for buy-and-hold; every bootstrap
  interval contains zero. A distributional head also loses to a classical EWMA volatility model (DM −11 to
  −17), with 90 % intervals covering only 82–87 % of outcomes.

### Did the method perform reasonably? — yes, and here is the evidence

A negative result is only interesting if the alternatives are excluded. The failure of the sparse transition
decomposes into four checks, each of which rules out a different explanation:

1. **Not an implementation failure.** The identical pipeline, unchanged except for the target, predicts
   next-day log squared returns **25.5–26.6 % better than persistence** (e.g. GRU: MSE 0.880 vs 1.191, IC
   0.277 with interval [0.240, 0.314]), and its train/test `R²` gap is small (0.33–0.34 vs. 0.24–0.26). The
   same code, features, splits and seeds can learn when there is signal.
2. **The forecasts are too big, not uninformed.** Because the baseline predicts zero, the excess error splits
   exactly as

   ```
   MSE(ŷ) − MSE(0) = var(ŷ) − 2·cov(ŷ, y) + m_ŷ² − 2 m_ŷ m_y
                      └ size of the bet ┘  └ signal recovered ┘  └ bias ┘
   ```

   and the bias is negligible. The GRU models do carry information (IC 0.039–0.050, bootstrap intervals
   excluding zero) but need `α* = 0.12–0.20`, i.e. their raw forecasts are **5–8× too large**; after shrinkage
   the gains are −0.47 % to +0.13 %, indistinguishable from zero. The Transformer looks closer to the baseline
   only because its forecasts are **13× smaller** (amplitude 0.008 vs 0.10–0.13) and its IC is *lower*
   (0.011). On the amplitude plane, the Transformers sit exactly on the line `MSE/MSE₀ = 1 + amplitude` that
   a forecast with no covariance must follow; the GRUs sit just below it, i.e. they recover a little real
   signal but pay more for variance than that signal is worth.
3. **The dynamical structure is not being exploited.** Removing the transition leaves test MSE unchanged
   (Table 4) and the learned latent increments are indistinguishable from "do nothing" — so the sparse model
   is, in effect, a GRU wearing a dynamics block it does not use. Making it sparser cannot help.
4. **The target, not the model, is the constraint.** At a daily horizon the required edge is large: to beat
   zero, a forecast needs a correlation of roughly `0.5·√amplitude`, which for the GRU's amplitude is about
   0.22, while the realised IC is 0.05 and daily return predictability is known to be weak (out-of-sample `R²`
   is typically negative in this literature). Consistent with that, the shortest route to the baseline is to
   bet less, which is exactly what the Transformer does.

**What we do not claim.** The 95 % interval for `GRU+SINDy` still allows a difference of about 1 % of the
baseline MSE, so a small effect is not excluded; and the analysis is exploratory because the test period was
revisited while building these checks. The honest summary is that at a daily horizon with this information
set, the *form of the transition* is not the binding constraint — the information in the target and the size
of the forecasts matter much more.

---

## Ethical considerations

**A use that could give rise to ethical issues.** The obvious misuse of this work is to present it as evidence
that machine learning can time the market. The system produces confident-looking daily forecasts, and a single
correct forecast (like the success example above) can be cherry-picked to sell a strategy — while the aggregate
evidence says the opposite: none of the seven models beats a zero forecast, and a cost-aware backtest shows no
significant return. Deploying it with real capital would therefore be harmful in a concrete, quantifiable way:
it would bear variance and transaction costs for negative expected excess return, and its user would be exposed
to exactly the volatility it fails to predict. Market forecasts can also be mistaken for investment advice at
all; this work is a method comparison, not a trading strategy, and nothing here should be read as financial
guidance.

**Limitations of the model.** (i) The models are small (16k–73k parameters) and optimise MSE, i.e. they target
the conditional *mean* — the hardest object to estimate for daily returns; a different loss might rank the
transitions differently. (ii) Architecture and feature set were fixed a priori, and no architecture ablation
was run. (iii) Latent coordinates are not identifiable, so coefficients are only interpretable within one
fitted encoder. (iv) The ℓ₁ penalty under AdamW shrinks but does not select, so any "retained terms" count from
such fits is a shrinkage artefact; genuine sparsity needs a proximal step or pruning-and-refit. (v) The
additional analyses use a different selection rule from the main table, and the volatility advantage in
stressed markets is not statistically significant.

**Limitations of the training data.** The panel is four liquid US-listed ETFs, and they are highly correlated
(SPY–QQQ above 0.90, rising to 0.95 in stressed markets), so it behaves more like two independent series than
four — which limits statistical power. Closing prices omit intraday and overnight information, Yahoo may revise
history (hence the stored checksum), and the sample contains one structural break (the 2020 crash) whose
volatility regime differs sharply from both training and test. A five-day return horizon did not help
(`R² ≈ −0.05`). Most importantly, the 2022–2025 test period was inspected many times while building the
diagnostics, so **all test numbers are exploratory**; walk-forward retraining gives the same answer, but a
confirmatory claim would need an untouched hold-out year. Results should not be extrapolated to other asset
classes, frequencies or market microstructure.

---

## Authors and how the work was split

| member | contribution |
|---|---|
| **Zhijie Jiang** | set up the main experiment notebook, ran the model comparisons and statistical checks, drew the architecture diagram, wrote the first draft of the report |
| **Boyu Song** | drew the first version of the architecture diagram, packaged the baseline code and README, made the shortened version with updated figures |
| **Shuo Liu** | revised the proposal after TA feedback, wrote an early report draft with training curves, set up the final code repository |
| **Yanming Zhao** | prepared the ETF data and early plots, set up the calm/stressed evaluation, ran the additional experiments on five-day volatility, walk-forward retraining, stability and the backtest |

All four members helped revise the final write-up.

---

## Code and artefacts

| path | what it is |
|---|---|
| `latent_dynamics_gru_sindy.ipynb` | the notebook that produces Tables 2–4 and the four figures (34 cells) |
| `scripts/train.py` | standalone training/sweep script for the seven models, with standardised targets, degree-configurable SINDy libraries and STLSQ thresholding |
| `scripts/evaluate.py` | regime-stratified evaluation (MSE, `R²`, DA, Diebold–Mariano) from exported predictions |
| `scripts/evaluate_dist.py` | distributional scoring (NLL, CRPS, interval coverage) against an EWMA baseline |
| `scripts/backtest.py` | cost-aware long/short backtest with block-bootstrap Sharpe intervals |
| `scripts/stability.py` | frozen-encoder STLSQ refits and Jaccard stability of the selected terms |
| `scripts/run_notebook.py`, `scripts/run_ext_chain.sh` | headless notebook export and the resumable end-to-end chain |
| `scripts/eda.py`, `scripts/report_figures.py` | data download/exploration and figure generation |
| `results/`, `figs/` | all tables and figures referenced above |
| `data/summary_stats.txt` | the panel statistics reported under *Data* |

```bash
python -m pip install -r requirements.txt
python scripts/eda.py                          # downloads data/etf_daily.csv and the data figures
jupyter lab latent_dynamics_gru_sindy.ipynb    # Tables 2-4 and Figures 1-4
bash scripts/run_ext_chain.sh                  # five-day volatility, walk-forward, stability (Table 5)
```

The notebook fixes its seeds but is not bitwise reproducible on a GPU, so repeated executions move
individual entries by up to `0.03 × 10⁻⁴` — smaller than the seed standard deviations in Table 2 and far
smaller than the gap to the baseline. No conclusion depends on which execution is used.
