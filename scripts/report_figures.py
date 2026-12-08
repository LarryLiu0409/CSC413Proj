"""Redraw the data figures of final_report_short.tex at their printed size.

Each figure is drawn at roughly the width it occupies on the page, so the
font sizes below are the sizes readers actually see (about 8-9 pt).
No download: reads the cached panel and the saved extras results.

Usage: python scripts/report_figures.py
Inputs : data/etf_daily.csv            (written by scripts/eda.py)
         analysis_extras/headline_per_seed.csv
         results/test_predictions.csv  (only for the baseline MSE)
Outputs: figs/report_fig_vol.png, figs/report_fig_acf.png,
         figs/report_fig_amplitude.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, FIGS, EXTRAS = ROOT / "data", ROOT / "figs", ROOT / "analysis_extras"

TRAIN = ("2010", "2019")
HALF_WIDTH = 2.7   # inches: 0.49 of the 5.5in NeurIPS text width
plt.rcParams.update({
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300,
})

# ---- same quantities as scripts/eda.py, from the cached panel --------------
panel = pd.read_csv(DATA / "etf_daily.csv", header=[0, 1], index_col=0, parse_dates=True)
close = panel["close"]
r = np.log(close).diff().dropna()
vol20 = r["SPY"].rolling(20).std() * np.sqrt(252)
thr = vol20.loc[TRAIN[0]:TRAIN[1]].quantile(0.8)
stress = vol20 > thr

# ---- volatility with stress threshold (half width) -------------------------
fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.0))
ax.plot(vol20.index, vol20 * 100, lw=0.6, color="#1f77b4")
ax.axhline(thr * 100, ls="--", color="#d62728", lw=1,
           label=f"stress threshold ({thr * 100:.1f}%)")
ax.fill_between(vol20.index, 0, vol20.max() * 100, where=stress,
                color="#d62728", alpha=0.15, lw=0)
ax.set_ylabel("SPY 20-day vol (%, ann.)")
ax.set_ylim(0, vol20.max() * 100 * 1.05)
ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(5))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
ax.legend(frameon=False, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig(FIGS / "report_fig_vol.png")

# ---- ACF of returns vs absolute returns (half width) -----------------------
lags = range(1, 31)
fig, ax = plt.subplots(figsize=(HALF_WIDTH, 2.0))
ax.bar([l - 0.2 for l in lags], [r["SPY"].autocorr(l) for l in lags],
       width=0.4, label=r"returns $r_t$")
ax.bar([l + 0.2 for l in lags], [r["SPY"].abs().autocorr(l) for l in lags],
       width=0.4, label=r"absolute returns $|r_t|$")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("lag (trading days)")
ax.set_ylabel("SPY autocorrelation")
ax.legend(frameon=False, loc="upper right")
fig.tight_layout(pad=0.3)
fig.savefig(FIGS / "report_fig_acf.png")

# ---- amplitude vs relative MSE (same data as the extras run) ---------------
COLORS = {"GRU": "#1f77b4", "GRU+MLP": "#ff7f0e", "GRU+SINDy": "#d62728",
          "GRU+Fourier": "#2ca02c", "GRU+ODE": "#9467bd",
          "Transformer": "#8c564b", "Transformer+SINDy": "#e377c2"}
MARKERS = {"GRU": "o", "GRU+MLP": "s", "GRU+SINDy": "D", "GRU+Fourier": "^",
           "GRU+ODE": "v", "Transformer": "P", "Transformer+SINDy": "X"}

head = pd.read_csv(EXTRAS / "headline_per_seed.csv", index_col="model")
pred = pd.read_csv(ROOT / "results" / "test_predictions.csv").dropna(subset=["actual"])
one_run = pred[(pred.model == pred.model.iloc[0]) & (pred.seed == pred.seed.iloc[0])]
base_mse = float(np.mean(one_run.actual ** 2)) * 1e4      # zero-return baseline, x1e4

fig, ax = plt.subplots(figsize=(3.6, 2.6))
amp = head["amplitude"]
rel = head["test_mse"] / base_mse
xs = np.linspace(0, amp.max() * 1.15, 50)
ax.plot(xs, 1 + xs, "k--", lw=0.8, label="1 + amplitude")
ax.axhline(1.0, color="gray", lw=0.8, ls=":")
for m in head.index:
    ax.scatter(amp[m], rel[m], color=COLORS[m], marker=MARKERS[m], s=34,
               edgecolor="white", linewidth=0.4, label=m, zorder=3)
ax.set_xlabel(r"amplitude $\mathrm{E}[\hat y^2]/\mathrm{E}[y^2]$ (seed-averaged)")
ax.set_ylabel("test MSE / baseline MSE")
ax.legend(frameon=False, loc="upper left", handletextpad=0.3, borderaxespad=0.2)
fig.tight_layout(pad=0.3)
fig.savefig(FIGS / "report_fig_amplitude.png")

print(f"stress threshold {thr:.4f}; baseline MSE {base_mse:.4f}e-4")
print("written:", *(FIGS / n for n in ("report_fig_vol.png", "report_fig_acf.png",
                                       "report_fig_amplitude.png")))
