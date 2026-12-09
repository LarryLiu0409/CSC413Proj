# Run 2 — current notebook execution (also live in `results/` and `figs/`)

| field | value |
|---|---|
| notebook | `notebook.ipynb` (executed, with stored outputs; identical cells to run 1) |
| data SHA-256 | `5ecf52c6f34fffaada39b5425d06d32d2cdb70c24c779baaa3d73560de82cddf` (run 1 recorded `38a84955343e3399caea7e1539fe6e593db7e0ac320197e7c4ef3747019dcd33`) |
| live artefacts | yes — this run is what `results/` and `figs/` currently contain |
| selection | identical to run 1 (same grid, same validation winners) |

## Test metrics of this run

| model | test MSE ×10⁻⁴ (this run) |
|---|---:|
| GRU | 1.608 ± 0.055 |
| GRU+MLP | 1.672 ± 0.101 |
| GRU+SINDy | 1.596 ± 0.051 |
| GRU+Fourier | 1.595 ± 0.067 |
| GRU+ODE | 1.728 ± 0.107 |
| Transformer | 1.414 ± 0.004 |
| Transformer+SINDy | 1.415 ± 0.008 |
| zero-return | 1.406 ± 0.000 |

## Contents

- `results/` — 17 notebook artefacts of this execution. `test_predictions.csv` is **not**
  duplicated here; the live `results/test_predictions.csv` is this run's file.
- `figs/` — all 8 figures, including `fig7_retained_terms.png`.
- New relative to run 1: `latent_transition_error.csv` (per-model one-step latent error) and the
  per-model `sindy_terms_*.csv` files.

This run is internally consistent: recomputing every model × seed test MSE from
`results/test_predictions.csv` reproduces `results/metrics_test_per_seed.csv` exactly (21/21 rows).
