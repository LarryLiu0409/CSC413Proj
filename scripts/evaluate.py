"""Regime-stratified evaluation of exported predictions (results/preds/*.csv).

Usage: python scripts/evaluate.py [--split test|val] [--preds results/preds]

Writes
  results/regime_metrics_<split>.csv       per model x seed x regime
  results/regime_table_<split>.csv / .tex  mean +- sd over seeds
  figs/eval_regime_r2_<split>.png          out-of-sample R^2 vs zero-return, calm vs stress
  figs/eval_cum_sse_<split>.png            cumulative SSE advantage over zero-return in time
Regime = stress label of the day the forecast is made (proposal Sec. 3).
R2_oos = 1 - MSE_model / MSE_zero-return (> 0 means the model beats predicting 0).
DM = Diebold-Mariano statistic (HAC, lag 5) of the seed-averaged forecast's
squared-error loss vs zero-return; positive = model has lower loss (|DM| > 1.96 ~ 5%).
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["zero-return", "persistence", "ewma", "train-mean", "ridge", "GRU", "GRU+MLP", "GRU+NODE",
         "GRU+SINDy", "GRU+rSINDy"]
COLORS = {"GRU": "#1f77b4", "GRU+MLP": "#ff7f0e", "GRU+SINDy": "#d62728",
          "train-mean": "#7f7f7f", "zero-return": "#000000",
          "persistence": "#2ca02c", "ridge": "#9467bd", "ewma": "#8c564b",
          "GRU+NODE": "#17becf", "GRU+rSINDy": "#e377c2"}
REGIMES = ["all", "calm", "stress"]


def load(pred_dir, split, zero=True):
    runs = {}
    for f in sorted(pred_dir.glob(f"*_seed*_{split}.csv")):
        m = re.match(rf"(.+)_seed(\d+)_{split}\.csv", f.name)
        model = m.group(1).replace("_", "+")
        runs[(model, int(m.group(2)))] = pd.read_csv(f, parse_dates=["src_date", "tgt_date"])
    if not runs:
        raise SystemExit(f"no predictions in {pred_dir} for split {split}")
    base = next(iter(runs.values()))
    tickers = [c[5:] for c in base.columns if c.startswith("true_")]
    true = base[[f"true_{t}" for t in tickers]].to_numpy()
    for df in runs.values():  # all runs must be aligned on the same days
        assert (df.tgt_date.values == base.tgt_date.values).all()
    preds = {k: df[[f"pred_{t}" for t in tickers]].to_numpy() for k, df in runs.items()}
    if zero:
        preds[("zero-return", -1)] = np.zeros_like(true)
    mean_f = pred_dir / "train_mean.csv"
    if mean_f.exists():
        mu = pd.read_csv(mean_f, index_col=0).iloc[:, 0].reindex(tickers).to_numpy()
        preds[("train-mean", -1)] = np.broadcast_to(mu, true.shape).copy()
    return base, tickers, true, preds


def metrics(p, y):
    e = p - y
    return dict(mse=np.mean(e ** 2), mae=np.mean(np.abs(e)),
                da=np.mean((p >= 0) == (y >= 0)))


def dm_stat(loss_a, loss_b, lag=5):
    """Diebold-Mariano with Bartlett HAC variance: positive => b has lower loss than a."""
    d = loss_a - loss_b
    n, dbar = len(d), d.mean()
    dc = d - dbar
    var = dc @ dc / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    return dbar / np.sqrt(var / n) if var > 0 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--preds", default=str(ROOT / "results" / "preds"))
    ap.add_argument("--ref", default="zero-return", help="reference model for R2_oos / DM")
    ap.add_argument("--no-zero", action="store_true", help="omit zero-return (e.g. vol target)")
    ap.add_argument("--tag", default=None, help="suffix for output files (default: split)")
    a = ap.parse_args()
    base, tickers, true, preds = load(Path(a.preds), a.split, zero=not a.no_zero)
    tag = a.tag or a.split
    ref = [p for (m, _), p in preds.items() if m == a.ref][0]
    stress = base.stress.to_numpy().astype(bool)
    masks = {"all": np.ones_like(stress), "calm": ~stress, "stress": stress}
    n = {r: int(m.sum()) for r, m in masks.items()}
    zero_mse = {r: np.mean((ref[m] - true[m]) ** 2) for r, m in masks.items()}

    rows = []
    for (model, seed), p in preds.items():
        for r, m in masks.items():
            d = metrics(p[m], true[m])
            rows.append(dict(model=model, seed=seed, regime=r, n=n[r],
                             r2_oos=1 - d["mse"] / zero_mse[r], **d))
    long = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    long.to_csv(out / f"regime_metrics_{tag}.csv", index=False)

    zero_loss = ((ref - true) ** 2).mean(axis=1)
    models = [m for m in ORDER if m in long.model.unique()]
    dm = {}
    for model in models:
        loss = ((np.mean([p for (mm, _), p in preds.items() if mm == model], axis=0)
                 - true) ** 2).mean(axis=1)
        for r, m in masks.items():
            dm[(model, r)] = 0.0 if model == a.ref else dm_stat(zero_loss[m], loss[m])

    agg = long.groupby(["model", "regime"])[["mse", "mae", "da", "r2_oos"]] \
              .agg(["mean", "std"]).fillna(0.0)
    table = []
    for model in models:
        row = {"model": model, "seeds": int((long.model == model).sum() / len(REGIMES))}
        for r in REGIMES:
            g = agg.loc[(model, r)]
            row[f"{r}_mse_x1e4"] = f"{g[('mse', 'mean')] * 1e4:.3f} ± {g[('mse', 'std')] * 1e4:.3f}"
            row[f"{r}_R2oos_%"] = f"{g[('r2_oos', 'mean')] * 100:+.2f}"
            row[f"{r}_dir_acc_%"] = f"{g[('da', 'mean')] * 100:.1f}"
            row[f"{r}_DM"] = f"{dm[(model, r)]:+.2f}"
        table.append(row)
    table = pd.DataFrame(table).set_index("model")
    table.to_csv(out / f"regime_table_{tag}.csv")

    tex_cols = ([f"{r}_mse_x1e4" for r in REGIMES] + [f"{r}_R2oos_%" for r in REGIMES]
                + ["all_dir_acc_%"])
    tex = table[tex_cols].apply(lambda s: s.str.replace("±", r"$\pm$", regex=False))
    tex.columns = ["MSE all", "MSE calm", "MSE stress",
                   r"$R^2_{oos}$ all", r"$R^2_{oos}$ calm", r"$R^2_{oos}$ stress", "Dir. acc."]
    tex.to_latex(out / f"regime_table_{tag}.tex", escape=False,
                 caption=(f"{a.split.capitalize()} next-day log-return errors by regime "
                          f"(all {n['all']}, calm {n['calm']}, stress {n['stress']} days). "
                          r"MSE $\times10^4$, mean $\pm$ sd over seeds; $R^2_{oos}$ (\%) "
                          r"relative to the " + a.ref + r" forecast; directional accuracy in \%."),
                 label=f"tab:regime_{tag}")
    pd.set_option("display.width", 250)
    print(f"[{a.split}] days: {n}")
    print(table.to_string())

    # ---- figure 1: R2_oos by regime, error bars over seeds ------------------
    learned = [m for m in models if m not in ("zero-return", a.ref)]
    fig, ax = plt.subplots(figsize=(6, 2.8))
    w, xs = 0.8 / len(learned), np.arange(len(REGIMES))
    for k, model in enumerate(learned):
        vals = [agg.loc[(model, r), ("r2_oos", "mean")] * 100 for r in REGIMES]
        sds = [agg.loc[(model, r), ("r2_oos", "std")] * 100 for r in REGIMES]
        ax.bar(xs + (k - (len(learned) - 1) / 2) * w, vals, w, yerr=sds, capsize=2,
               color=COLORS.get(model), label=model)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs, [f"{r}\n(n={n[r]})" for r in REGIMES])
    ax.set_ylabel(r"$R^2_{oos}$ vs " + a.ref + " (%)")
    ax.legend(frameon=False, fontsize=7, ncol=len(learned), loc="lower left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / f"eval_regime_r2_{tag}.png", dpi=200)

    # ---- figure 2: cumulative SSE advantage over zero-return through time ----
    dates = base.src_date
    fig, ax = plt.subplots(figsize=(6, 2.6))
    for model in learned:
        first = True
        for (mm, _), p in preds.items():
            if mm != model:
                continue
            adv = np.cumsum(zero_loss - ((p - true) ** 2).mean(axis=1)) * 1e4
            ax.plot(dates, adv, color=COLORS.get(model), lw=1, alpha=0.8,
                    label=model if first else None)
            first = False
    ymin, ymax = ax.get_ylim()
    ax.fill_between(dates, ymin, ymax, where=stress, color="#d62728", alpha=0.12, lw=0,
                    label="stress")
    ax.set_ylim(ymin, ymax)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel(f"cum. SSE({a.ref}) - SSE(model)\n(x1e4, up = model better)")
    ax.legend(frameon=False, fontsize=7, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / f"eval_cum_sse_{tag}.png", dpi=200)
    print("wrote tables to results/ and figures to figs/")


if __name__ == "__main__":
    main()
