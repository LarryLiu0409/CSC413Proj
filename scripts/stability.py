"""Sparse-term stability in a FIXED latent coordinate system (proposal: dynamics diagnostics).

Jointly learned latent coordinates are not unique, so coefficients from independently
retrained encoders cannot be compared. Instead we train one encoder (the selected
GRU+SINDy config), freeze it, encode every window, and fit a sparse SINDy regression
  z_{t+1} - z_t = Theta(z_t) Xi        (constant + linear + quadratic, 15 terms)
separately in consecutive time blocks with sequentially thresholded least squares
(STLSQ). Stability = Jaccard similarity of the active (term, output) sets across blocks.

Usage: python scripts/stability.py [--target ret|rv5] [--rule nondegen] [--block-years 2]
Writes results/stability_<target>.json and figs/stability_<target>.png
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import train as T  # noqa: E402

ROOT = T.ROOT


def stlsq(Th, dZ, thresh, iters=10, ridge=1e-6):
    """Sequentially thresholded least squares (Brunton et al. 2016), per output column.
    thresh is relative to the largest |coefficient| of that column."""
    p, m = Th.shape[1], dZ.shape[1]
    Xi = np.zeros((p, m))
    for j in range(m):
        act = np.ones(p, bool)
        for _ in range(iters):
            A = Th[:, act]
            w = np.linalg.solve(A.T @ A + ridge * np.eye(act.sum()), A.T @ dZ[:, j])
            full = np.zeros(p)
            full[act] = w
            new = act & (np.abs(full) >= thresh * np.abs(full).max())
            if (new == act).all():
                break
            act = new
        Xi[act, j] = full[act]
    return Xi


def jaccard(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="ret", choices=["ret", "rv5"])
    ap.add_argument("--rule", default="nondegen")
    ap.add_argument("--block-years", type=int, default=2)
    ap.add_argument("--thresh", type=float, default=0.1)
    a = ap.parse_args()

    sel = T.select(a.target, a.rule)["GRU+SINDy"]
    c = T.replace(T.Cfg(**sel["cfg"]), seed=0)
    enc_dir = ROOT / "results" / "stability" / f"{a.target}_{c.name}"
    if not (enc_dir / "model_seed0.pt").exists():
        T.run_one(c, enc_dir)                      # trains and saves the frozen encoder
    D = T.load_data(c.lookback, c.target)
    m = T.Model(D["dx"], 4, c)
    m.load_state_dict(torch.load(enc_dir / "model_seed0.pt"))
    m.eval()
    with torch.no_grad():
        X = torch.from_numpy(D["X"])
        z = torch.cat([m.encode(X[i:i + 2048]) for i in range(0, len(X), 2048)]).numpy()
    src = D["src"]
    # consecutive trading-day pairs only (windows dropped at split edges break the chain)
    pos = np.searchsorted(D["src"].unique(), src)
    ok = np.diff(pos) == 1
    z0, dz, d0 = z[:-1][ok], (z[1:] - z[:-1])[ok], src[:-1][ok]
    lib = T.PolyLibrary(c.latent_dim, 2)
    with torch.no_grad():
        Th = lib(torch.from_numpy(z0.astype(np.float32))).numpy().astype(np.float64)

    years = np.arange(d0.year.min(), d0.year.max() + 1, a.block_years)
    blocks, xis = [], []
    for y in years:
        msk = (d0.year >= y) & (d0.year < y + a.block_years)
        if msk.sum() < 100:
            continue
        xi = stlsq(Th[msk], dz[msk], a.thresh)
        blocks.append(f"{y}-{min(y + a.block_years - 1, d0.year.max())}")
        xis.append(xi)
    act = [np.abs(x) > 0 for x in xis]
    J = np.array([[jaccard(p, q) for q in act] for p in act])
    off = J[~np.eye(len(J), dtype=bool)]
    full = stlsq(Th, dz, a.thresh)
    # reference: Jaccard expected for random supports of the same sizes
    rng = np.random.default_rng(0)
    rand = []
    for p, q in itertools.combinations(act, 2):
        rp = np.zeros(p.size, bool); rp[rng.choice(p.size, p.sum(), replace=False)] = True
        rq = np.zeros(q.size, bool); rq[rng.choice(q.size, q.sum(), replace=False)] = True
        rand.append(jaccard(rp, rq))
    freq = np.mean(act, axis=0)  # how often each (term, output) is active across blocks
    res = dict(encoder=c.name, target=a.target, thresh=a.thresh, blocks=blocks,
               n_active=[int(x.sum()) for x in act], n_coef=int(act[0].size),
               jaccard_mean=float(off.mean()), jaccard_min=float(off.min()),
               jaccard_random_mean=float(np.mean(rand)),
               always_active=[f"dz{j + 1}: {lib.labels[i]}" for i, j in zip(*np.where(freq == 1))],
               full_sample_terms={f"dz{j + 1}": [f"{full[i, j]:+.3g}*{lib.labels[i]}"
                                                 for i in np.argsort(-np.abs(full[:, j]))
                                                 if full[i, j] != 0] for j in range(full.shape[1])},
               jaccard_matrix=J.round(3).tolist())
    out = ROOT / "results" / f"stability_{a.target}.json"
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "jaccard_matrix"}, indent=1))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1.6, 1]))
    labels = [f"{l}→dz{j + 1}" for j in range(c.latent_dim) for l in lib.labels]
    F = np.array([x.T.ravel() != 0 for x in xis]).astype(float)
    axs[0].imshow(F, aspect="auto", cmap="Greys", vmin=0, vmax=1)
    axs[0].set_yticks(range(len(blocks)), blocks, fontsize=7)
    axs[0].set_xticks(range(len(labels)), labels, rotation=90, fontsize=4)
    axs[0].set_title("active library terms per time block (frozen encoder)", fontsize=8)
    im = axs[1].imshow(J, vmin=0, vmax=1, cmap="viridis")
    axs[1].set_xticks(range(len(blocks)), blocks, rotation=90, fontsize=6)
    axs[1].set_yticks(range(len(blocks)), blocks, fontsize=6)
    axs[1].set_title(f"Jaccard of supports (mean {off.mean():.2f}, random {np.mean(rand):.2f})",
                     fontsize=8)
    fig.colorbar(im, ax=axs[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(ROOT / "figs" / f"stability_{a.target}.png", dpi=200)


if __name__ == "__main__":
    main()
