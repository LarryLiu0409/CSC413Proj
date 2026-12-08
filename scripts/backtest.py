"""Illustrative transaction-cost-aware backtest (proposal: optional extension).

Each day t the strategy holds w_{t,i} = sign(pred_{t,i}) / N in each ETF (long if the
model forecasts a positive next-day return, short otherwise), earns sum_i w_i R_{t+1,i}
(simple returns) and pays `cost` per unit of turnover sum_i |w_t - w_{t-1}|.
Benchmark: equal-weight buy-and-hold (w = 1/N, rebalanced daily, no cost).
Sharpe CIs use a moving-block bootstrap (block 20 days) to respect serial dependence.
NOT investment advice: ignores slippage, borrow costs and market impact.

Usage: python scripts/backtest.py --preds results/eval_ret_nondegen --tag ret_nondegen [--cost-bp 5]
Writes results/backtest_<tag>.csv and figs/backtest_<tag>.png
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


def sharpe(x):
    return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else 0.0


def block_boot(x, B=1000, block=20, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    nb = int(np.ceil(n / block))
    out = np.empty(B)
    for b in range(B):
        st = rng.integers(0, n - block + 1, nb)
        idx = (st[:, None] + np.arange(block)).ravel()[:n]
        out[b] = sharpe(x[idx])
    return np.percentile(out, [2.5, 97.5])


def stats(pnl, turn, stress):
    eq = np.cumsum(pnl)
    lo, hi = block_boot(pnl)
    return dict(ann_ret_pct=pnl.mean() * 252 * 100, ann_vol_pct=pnl.std() * np.sqrt(252) * 100,
                sharpe=sharpe(pnl), sharpe_lo=lo, sharpe_hi=hi,
                sharpe_calm=sharpe(pnl[~stress]), sharpe_stress=sharpe(pnl[stress]),
                max_dd_pct=float((eq - np.maximum.accumulate(eq)).min() * 100),
                turnover_per_day=float(turn.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cost-bp", type=float, default=5.0)
    a = ap.parse_args()
    cost = a.cost_bp / 1e4
    rows, curves = [], {}
    base = None
    for f in sorted(Path(a.preds).glob(f"*_seed*_{a.split}.csv")):
        mm = re.match(rf"(.+)_seed(\d+)_{a.split}\.csv", f.name)
        model, seed = mm.group(1).replace("_", "+"), int(mm.group(2))
        if model in ("persistence", "ewma"):    # zero forecast: sign undefined, skip
            continue
        df = pd.read_csv(f, parse_dates=["src_date"])
        tick = [c[5:] for c in df.columns if c.startswith("pred_")]
        R = np.expm1(df[[f"true_{t}" for t in tick]].to_numpy())
        W = np.sign(df[[f"pred_{t}" for t in tick]].to_numpy()) / len(tick)
        turn = np.abs(np.diff(W, axis=0, prepend=0)).sum(1)
        pnl = (W * R).sum(1) - cost * turn
        stress = df.stress.to_numpy().astype(bool)
        rows.append(dict(model=model, seed=seed, **stats(pnl, turn, stress)))
        curves.setdefault(model, []).append(np.cumsum(pnl))
        base = (df, R, stress)
    df, R, stress = base
    bh = R.mean(1)
    rows.append(dict(model="buy&hold (1/N)", seed=0, **stats(bh, np.zeros(len(bh)), stress)))
    long = pd.DataFrame(rows)
    long.to_csv(ROOT / "results" / f"backtest_{a.tag}_long.csv", index=False)
    tab = long.groupby("model", sort=False).mean(numeric_only=True).drop(columns="seed").round(3)
    tab.to_csv(ROOT / "results" / f"backtest_{a.tag}.csv")
    pd.set_option("display.width", 200)
    print(f"cost {a.cost_bp} bp per unit turnover\n", tab.to_string())

    fig, ax = plt.subplots(figsize=(6, 2.8))
    for model, cs in curves.items():
        ax.plot(df.src_date, np.mean(cs, 0) * 100, lw=1, label=model)
    ax.plot(df.src_date, np.cumsum(bh) * 100, "k--", lw=1, label="buy&hold (1/N)")
    ax.fill_between(df.src_date, *ax.get_ylim(), where=stress, color="#d62728", alpha=0.1, lw=0)
    ax.set_ylabel(f"cum. return (%), {a.cost_bp:g} bp cost")
    ax.legend(frameon=False, fontsize=6, ncol=3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / f"backtest_{a.tag}.png", dpi=200)


if __name__ == "__main__":
    main()
