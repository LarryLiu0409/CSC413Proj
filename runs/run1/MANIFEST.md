# Run 1 — superseded notebook execution

| field | value |
|---|---|
| notebook | `notebook.ipynb` (source; same cells as the current notebook) |
| data SHA-256 | `38a84955343e3399caea7e1539fe6e593db7e0ac320197e7c4ef3747019dcd33` |
| live artefacts | frozen here; the live `results/` and `figs/` now hold run 2 |
| selection | GRU (0,0), MLP (1e-2,0), SINDy (1e-2,1e-2), Fourier (1e-3,1e-2), ODE (1e-4,0), Transformer (0,0), TF+SINDy (1e-2,1e-1) |

## Test metrics of this run

| model | test MSE ×10⁻⁴ (this run) |
|---|---:|
| GRU | 1.608 ± 0.054 |
| GRU+MLP | 1.672 ± 0.100 |
| GRU+SINDy | 1.637 ± 0.084 |
| GRU+Fourier | 1.587 ± 0.028 |
| GRU+ODE | 1.728 ± 0.107 |
| Transformer | 1.417 ± 0.007 |
| Transformer+SINDy | 1.412 ± 0.005 |
| zero-return | 1.406 ± 0.000 |

## Contents

- `results/` — the 14 notebook artefacts of this execution, including `test_predictions.csv`
  (84,252 rows), so every number above can be recomputed.
- `figs/` — the 7 figures this run produced (`fig7_retained_terms.png` did not exist yet).
- `notebook_export/` — per-day predictions (`preds/`), `regime_table_test.*`,
  `regime_metrics_test.csv`, `sindy_terms.csv` (superseded by the per-model files),
  `executed_notebook.ipynb` and the two `*_test` figures produced by `scripts/run_notebook.py`.

**Do not quote `notebook_export/` numbers**: that export came from a separate execution in which
two `GRU+MLP` seeds exploded (test MSE 10.1 and 12.7 ×10⁻⁴, prediction dispersion twice the
target's), so its `regime_table_test` reports 8.07 for that model. It is kept only for the record.
