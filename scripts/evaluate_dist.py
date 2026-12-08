"""Evaluation of distributional (mu, sigma) return forecasts by regime.

Metrics (per model, mean over seeds): Gaussian NLL, CRPS (closed form), 90% interval
coverage, and corr(sigma, |r|) which measures whether the predicted volatility tracks
realised moves. DM test on per-day NLL vs the reference (EWMA RiskMetrics by default).

Usage: python scripts/evaluate_dist.py [--preds results/eval_dist_nll] [--ref ewma]
Writes results/dist_table.csv/.tex, figs/dist_nll_regime.png, figs/dist_reliability.png
"""
import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import COLORS, ORDER, REGIMES, dm_stat  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def day_scores(df, tick):
    y = df[[f"true_{t}" for t in tick]].to_numpy()
    mu = df[[f"pred_{t}" for t in tick]].to_numpy()
    sg = df[[f"sig_{t}" for t in tick]].to_numpy()
    e = (y - mu) / sg
    nll = 0.5 * e ** 2 + np.log(sg) + 0.5 * np.log(2 * np.pi)
    crps = sg * (e * (2 * norm.cdf(e) - 1) + 2 * norm.pdf(e) - 1 / np.sqrt(np.pi))
    return y, mu, sg, e, nll, crps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=str(ROOT / "results" / "eval_dist_nll"))
    ap.add_argument("--ref", default="ewma")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    runs = {}
    for f in sorted(Path(a.preds).glob(f"*_seed*_{a.split}.csv")):
        mm = re.match(rf"(.+)_seed(\d+)_{a.split}\.csv", f.name)
        runs[(mm.group(1).replace("_", "+"), int(mm.group(2)))] = pd.read_csv(f)
    base = next(iter(runs.values()))
    tick = [c[5:] for c in base.columns if c.startswith("pred_")]
    stress = base.stress.to_numpy().astype(bool)
    masks = {"all": np.ones_like(stress), "calm": ~stress, "stress": stress}
    S = {k: day_scores(df, tick) for k, df in runs.items()}

    rows = []
    for (model, seed), (y, mu, sg, e, nll, crps) in S.items():
        for r, m in masks.items():
            rows.append(dict(model=model, seed=seed, regime=r, nll=nll[m].mean(),
                             crps_x1e4=crps[m].mean() * 1e4,
                             cov90=np.mean(np.abs(e[m]) <= norm.ppf(0.95)) * 100,
                             corr_sig_absr=np.mean([np.corrcoef(sg[m][:, i], np.abs(y[m][:, i] - mu[m][:, i]))[0, 1]
                                                    if sg[m][:, i].std() > 0 else 0.0
                                                    for i in range(len(tick))])))
    long = pd.DataFrame(rows)
    models = [m for m in ORDER if m in set(long.model)]
    ref_nll = np.mean([S[k][4] for k in S if k[0] == a.ref], 0).mean(1)
    table = []
    for model in models:
        g = long[long.model == model].groupby("regime").mean(numeric_only=True)
        nll_d = np.mean([S[k][4] for k in S if k[0] == model], 0).mean(1)
        row = dict(model=model, seeds=int((long.model == model).sum() / 3))
        for r in REGIMES:
            row[f"{r}_NLL"] = round(g.loc[r, "nll"], 4)
            row[f"{r}_CRPSx1e4"] = round(g.loc[r, "crps_x1e4"], 3)
            row[f"{r}_cov90%"] = round(g.loc[r, "cov90"], 1)
            row[f"{r}_corr(sig,|err|)"] = round(g.loc[r, "corr_sig_absr"], 3)
            row[f"{r}_DM_vs_{a.ref}"] = round(0.0 if model == a.ref else
                                             dm_stat(ref_nll[masks[r]], nll_d[masks[r]]), 2)
        table.append(row)
    table = pd.DataFrame(table).set_index("model")
    out = ROOT / "results"
    long.to_csv(out / "dist_metrics_long.csv", index=False)
    table.to_csv(out / "dist_table.csv")
    cols = [f"{r}_NLL" for r in REGIMES] + [f"{r}_cov90%" for r in REGIMES] + ["stress_corr(sig,|err|)"]
    t = table[cols].copy()
    t.columns = ["NLL all", "NLL calm", "NLL stress", "Cov90 all", "Cov90 calm", "Cov90 stress",
                 r"corr$(\sigma,|e|)$ stress"]
    t.to_latex(out / "dist_table.tex", float_format="%.3f",
               caption=("Distributional next-day return forecasts on the test set by regime. "
                        "Gaussian NLL (lower is better), empirical coverage of the 90\\% interval "
                        "(target 90), and correlation of predicted $\\sigma$ with realised absolute error."),
               label="tab:dist")
    pd.set_option("display.width", 250)
    print(table.to_string())

    fig, ax = plt.subplots(figsize=(6, 2.8))
    w, xs = 0.8 / len(models), np.arange(3)
    for k, model in enumerate(models):
        g = long[long.model == model].groupby("regime")["nll"]
        v = [g.mean()[r] - long[(long.model == a.ref)].groupby("regime")["nll"].mean()[r]
             for r in REGIMES]
        sd = [g.std().fillna(0)[r] for r in REGIMES]
        ax.bar(xs + (k - (len(models) - 1) / 2) * w, v, w, yerr=sd, capsize=2,
               color=COLORS.get(model), label=model)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(xs, [f"{r}\n(n={int(m.sum())})" for r, m in masks.items()])
    ax.set_ylabel(f"NLL - NLL({a.ref})\n(down = better)")
    ax.legend(frameon=False, fontsize=6, ncol=4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "dist_nll_regime.png", dpi=200)

    lv = np.linspace(0.1, 0.9, 9)
    fig, axs = plt.subplots(1, 2, figsize=(7, 3), sharey=True)
    for ax, r in zip(axs, ("calm", "stress")):
        for model in models:
            cov = np.mean([[np.mean(np.abs(S[k][3][masks[r]]) <= norm.ppf(0.5 + q / 2)) for q in lv]
                           for k in S if k[0] == model], 0)
            ax.plot(lv, cov, marker=".", color=COLORS.get(model), label=model, lw=1)
        ax.plot([0, 1], [0, 1], "k:", lw=0.8)
        ax.set_title(r, fontsize=9)
        ax.set_xlabel("nominal interval coverage")
    axs[0].set_ylabel("empirical coverage")
    axs[1].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / "dist_reliability.png", dpi=200)


if __name__ == "__main__":
    main()
