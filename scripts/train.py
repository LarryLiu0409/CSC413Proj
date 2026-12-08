"""Standalone training / sweep script (same data pipeline and models as
latent_dynamics_gru_sindy.ipynb), with the fixes needed for a fair comparison:

  * --std-target   targets are standardised with training-period sigma, so L_pred is O(1)
                   and comparable to the consistency / sparsity terms (the notebook's raw
                   targets make L_pred ~1e-4, which lets L_cons dominate and the encoder collapse)
  * lambda_d / lambda_s / lambda_r are real weights chosen on validation MSE
  * SINDy library degree is configurable (proposal: 2 -> 15 terms) and supports
    sequential thresholding (SINDy STLSQ-style hard pruning with a persistent mask)
  * diagnostics: latent std over time (collapse check), prediction std, active terms

Every run = one config x one seed, written to results/sweep/<name>/ (metrics.json +
per-day predictions in the format scripts/evaluate.py reads). Finished runs are skipped,
so the sweep resumes after interruption. It checks GPU_YIELD_FILE between runs and exits
75 if asked to yield (each run is < 1 min on CPU), per the gpu_cli contract.

Usage:
  python scripts/train.py --sweep grid  --workers 4      # seed-0 grid over all families
  python scripts/train.py --sweep final --workers 4      # best config per family x 3 seeds
  python scripts/train.py --one name=test mode=sindy lambda_d=0.1 ...   (single run)
"""
import argparse
import copy
import itertools
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results" / "sweep"
TICKERS = ["SPY", "QQQ", "TLT", "GLD"]
SPLITS = {"train": ("2010-01-01", "2019-12-31"), "val": ("2020-01-01", "2021-12-31"),
          "test": ("2022-01-01", "2025-12-31")}


@dataclass
class Cfg:
    name: str = "run"
    mode: str = "direct"          # direct | dense | sindy | rsindy | node | ridge | persist | ewma
    target: str = "ret"           # ret: next-day log return | rv5: log realised vol over t+1..t+5
    seed: int = 0
    lookback: int = 40
    latent_dim: int = 4
    gru_hidden: int = 64
    transition_hidden: int = 32
    poly_order: int = 2
    lambda_d: float = 0.0
    lambda_s: float = 0.0
    lambda_r: float = 0.0
    l1_sum: bool = False          # True: sum|Xi| (proposal eq.), False: mean|Xi|
    thresh: float = 0.0           # sequential thresholding, relative to max|Xi| per column
    thresh_every: int = 10
    thresh_warmup: int = 20
    std_target: bool = True
    detach_next: bool = True
    lr: float = 1e-3
    weight_decay: float = 1e-2
    dropout: float = 0.0
    batch_size: int = 64
    epochs: int = 80
    patience: int = 12
    ridge_alpha: float = 10.0
    dist: bool = False            # Gaussian head: outputs (mu, log sigma), trained with NLL
    n_regimes: int = 2            # rsindy: number of regime coefficient matrices Xi_k
    ode_steps: int = 4            # node: RK4 sub-steps over one trading day
    split: str = "fixed"          # fixed (2010-19/20-21/22-25) | wf2022..wf2025 (walk-forward)


def splits_for(scheme):
    """fixed = proposal split; wfY = expanding-window refit: train 2010..Y-2, val Y-1, test Y."""
    if scheme == "fixed":
        return SPLITS
    y = int(scheme[2:])
    return {"train": ("2010-01-01", f"{y - 2}-12-31"), "val": (f"{y - 1}-01-01", f"{y - 1}-12-31"),
            "test": (f"{y}-01-01", f"{y}-12-31")}


def should_yield():
    f = os.environ.get("GPU_YIELD_FILE")
    return bool(f) and os.path.exists(f)


# ----------------------------------------------------------------------------- data
_DATA = None


def load_data(L=40, target="ret", scheme="fixed"):
    """Identical feature / window / split construction to notebook section 2."""
    global _DATA
    if (_DATA is not None and _DATA["L"] == L and _DATA["target"] == target
            and _DATA["scheme"] == scheme):
        return _DATA
    SP = splits_for(scheme)
    panel = pd.read_csv(ROOT / "data" / "etf_daily.csv", header=[0, 1], index_col=0,
                        parse_dates=True)
    close = panel["close"][TICKERS].sort_index().dropna(how="any")
    volume = panel["volume"][TICKERS].reindex(close.index)
    r1 = np.log(close).diff()
    feats = {}
    for c in TICKERS:
        feats[f"{c}_ret1"] = r1[c]
        feats[f"{c}_vol20"] = r1[c].rolling(20).std() * np.sqrt(252)
        feats[f"{c}_mom20"] = r1[c].rolling(20).sum()
        feats[f"{c}_rvol"] = np.log(volume[c] / volume[c].rolling(20).mean())
    fdf = pd.DataFrame(feats).replace([np.inf, -np.inf], np.nan)
    dates = fdf.index
    vol20 = r1["SPY"].rolling(20).std() * np.sqrt(252)
    thr = vol20.loc["2010":"2019"].quantile(0.8)
    stress, labeled = (vol20 > thr).to_numpy(), vol20.notna().to_numpy()

    tr_day = (dates >= SP["train"][0]) & (dates <= SP["train"][1])
    raw = fdf.values.astype(np.float64)
    mu, sd = np.nanmean(raw[tr_day], 0), np.nanstd(raw[tr_day], 0)
    Z = (raw - mu) / np.where(sd > 0, sd, 1.0)
    zc = float(min(np.nanpercentile(np.abs(Z[tr_day]), 99.5), 5.0))
    Z = np.clip(Z, -zc, zc)
    T, DX = Z.shape
    win = np.lib.stride_tricks.sliding_window_view(Z, (L, DX))[:, 0][: T - L]
    t_pos = np.arange(L - 1, T - 1)
    R = r1[TICKERS].values
    # EWMA (RiskMetrics, lambda=0.94) daily vol known at the close of t: classic sigma baseline
    ew = np.sqrt(pd.DataFrame(R ** 2).ewm(alpha=0.06, adjust=False).mean().values)
    if target == "ret":
        y = R[t_pos + 1]
        persist = np.zeros_like(y)
        H = 1
    else:  # log of annualised realised vol over the next 5 days / the past 5 days
        H = 5
        sq = pd.DataFrame(R ** 2)
        past = np.log(np.sqrt(sq.rolling(5).mean().values * 252) + 1e-8)
        fut = np.full_like(past, np.nan)
        fut[:-H] = past[H:]          # fut[t] = vol of t+1..t+5
        y, persist = fut[t_pos], past[t_pos]
    tgt = dates[t_pos + 1]
    split = np.full(len(t_pos), -1)
    last = dates[np.minimum(t_pos + H, T - 1)]   # last day the label depends on
    for k, s in enumerate(("train", "val", "test")):
        lo, hi = SP[s]
        split[(tgt >= lo) & (tgt <= hi) & (last <= hi) & (t_pos + H <= T - 1)] = k
    ok = (np.isfinite(win).all((1, 2)) & np.isfinite(y).all(1) & (split >= 0)
          & labeled[t_pos])
    nxt = np.zeros(len(t_pos), bool)
    nxt[:-1] = ok[1:] & (split[1:] == split[:-1])
    keep = np.flatnonzero(ok)
    X = win[keep].astype(np.float32)
    Xn = np.zeros_like(X)
    hn = nxt[keep]
    Xn[hn] = win[keep[hn] + 1].astype(np.float32)
    Y = y[keep].astype(np.float32)
    S = split[keep]
    idx = {s: np.flatnonzero(S == k) for k, s in enumerate(("train", "val", "test"))}
    ysd = Y[idx["train"]].std(0)
    ymu = Y[idx["train"]].mean(0) if target != "ret" else np.zeros(4, np.float32)
    _DATA = dict(L=L, target=target, scheme=scheme, ewma=ew[t_pos][keep].astype(np.float32), y_mu=ymu, persist=persist[keep].astype(np.float32), X=X, Xn=Xn, has_next=hn, Y=Y, idx=idx, y_sd=ysd, dx=DX,
                 stress=stress[t_pos][keep].astype(int), src=dates[t_pos][keep], tgt=tgt[keep])
    return _DATA


# ----------------------------------------------------------------------------- model
class PolyLibrary(nn.Module):
    def __init__(self, dim, order):
        super().__init__()
        exps = [tuple([0] * dim)]
        for deg in range(1, order + 1):
            for combo in itertools.combinations_with_replacement(range(dim), deg):
                e = [0] * dim
                for i in combo:
                    e[i] += 1
                exps.append(tuple(e))
        self.register_buffer("exponents", torch.tensor(exps, dtype=torch.float32))
        self.labels = ["*".join(f"z{i + 1}" + (f"^{k}" if k > 1 else "")
                                for i, k in enumerate(e) if k) or "1" for e in exps]

    def forward(self, z):
        return torch.prod(z.unsqueeze(1) ** self.exponents.unsqueeze(0), dim=2)


class Model(nn.Module):
    def __init__(self, dx, n_out, c: Cfg):
        super().__init__()
        self.mode = c.mode
        self.gru = nn.GRU(dx, c.gru_hidden, batch_first=True)
        self.drop = nn.Dropout(c.dropout)
        self.to_latent = nn.Linear(c.gru_hidden, c.latent_dim)
        if c.mode == "dense":
            self.F = nn.Sequential(nn.Linear(c.latent_dim, c.transition_hidden), nn.Tanh(),
                                   nn.Linear(c.transition_hidden, c.latent_dim))
            with torch.no_grad():
                self.F[-1].weight.mul_(0.1)
                self.F[-1].bias.zero_()
        elif c.mode == "node":   # neural ODE dz/dt = f(z), RK4 over one day
            self.F = nn.Sequential(nn.Linear(c.latent_dim, c.transition_hidden), nn.Tanh(),
                                   nn.Linear(c.transition_hidden, c.latent_dim))
            with torch.no_grad():
                self.F[-1].weight.mul_(0.1)
                self.F[-1].bias.zero_()
            self.steps = c.ode_steps
        elif c.mode in ("sindy", "rsindy"):
            self.lib = PolyLibrary(c.latent_dim, c.poly_order)
            p = len(self.lib.labels)
            K = c.n_regimes if c.mode == "rsindy" else 1
            self.Xi = nn.Parameter(torch.zeros(K, p, c.latent_dim) if K > 1
                                   else torch.zeros(p, c.latent_dim))
            self.register_buffer("mask", torch.ones(p, c.latent_dim))
            if K > 1:   # causal regime encoder: last observed day's features -> pi_t
                self.regime = nn.Sequential(nn.Linear(dx, 16), nn.Tanh(), nn.Linear(16, K))
        self.head = nn.Linear(c.latent_dim, 2 * n_out if c.dist else n_out)
        self.decoder = nn.Linear(c.latent_dim, dx)

    def encode(self, x):
        h, _ = self.gru(x)
        return torch.tanh(self.to_latent(self.drop(h[:, -1])))

    def regime_weights(self, x):
        return torch.softmax(self.regime(x[:, -1, :]), dim=1)

    def transition(self, z, x=None):
        if self.mode == "dense":
            return z + self.F(z)
        if self.mode == "node":
            h = 1.0 / self.steps
            for _ in range(self.steps):
                k1 = self.F(z)
                k2 = self.F(z + h / 2 * k1)
                k3 = self.F(z + h / 2 * k2)
                k4 = self.F(z + h * k3)
                z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return z
        if self.mode == "sindy":
            return z + self.lib(z) @ (self.Xi * self.mask)
        if self.mode == "rsindy":
            pi = self.regime_weights(x)                       # (B, K)
            xi = self.Xi * self.mask                          # (K, p, m)
            return z + torch.einsum("bp,kpm,bk->bm", self.lib(z), xi, pi)
        return z

    def sparse_penalty(self, l1_sum):
        xi = self.Xi * self.mask
        if xi.dim() == 3:   # shared-support group norm: term j is off only if off in every regime
            g = torch.sqrt(xi.pow(2).sum((0, 2)) + 1e-12)
            return g.sum() if l1_sum else g.mean()
        a = xi.abs()
        return a.sum() if l1_sum else a.mean()

    def forward(self, x):
        z = self.encode(x)
        zh = self.transition(z, x)
        return self.head(zh), z, zh


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def run_one(c: Cfg, out_dir: Path):
    torch.set_num_threads(2)
    D = load_data(c.lookback, c.target, c.split)
    ysd = D["y_sd"] if c.std_target else np.ones(4, np.float32)
    ymu = D["y_mu"]
    Yt = (D["Y"] - ymu) / ysd
    tr, va, te = D["idx"]["train"], D["idx"]["val"], D["idx"]["test"]
    set_seed(c.seed)

    if c.mode in ("persist", "ewma"):  # zero-return for ret, last-5-day vol for rv5
        pred_all = D["persist"].astype(np.float64)
        info, diag = dict(best_epoch=0), {}
    elif c.mode == "ridge":  # linear ridge on the last day's features (no sequence model)
        from numpy.linalg import solve
        F = D["X"][:, -1, :].astype(np.float64)
        A = np.c_[F, np.ones(len(F))]
        reg = c.ridge_alpha * np.eye(A.shape[1])
        reg[-1, -1] = 0
        W = solve(A[tr].T @ A[tr] + reg, A[tr].T @ Yt[tr])
        pred_all = (A @ W) * ysd + ymu
        info = dict(best_epoch=0)
        diag = {}
    else:
        X = torch.from_numpy(D["X"])
        Xn = torch.from_numpy(D["Xn"])
        HN = torch.from_numpy(D["has_next"])
        Y = torch.from_numpy(Yt.astype(np.float32))
        m = Model(D["dx"], 4, c)
        DYN = ("dense", "sindy", "rsindy", "node")

        def split_out(yh):
            if not c.dist:
                return yh, None
            return yh[:, :4], yh[:, 4:].clamp(-4, 3)

        def nll(mu, ls, y):
            return (0.5 * ((y - mu) * torch.exp(-ls)).pow(2) + ls).mean()
        opt = torch.optim.AdamW(m.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        gen = torch.Generator().manual_seed(c.seed)

        def predict(ix, with_sig=False):
            m.eval()
            with torch.no_grad():
                yh, z, zh = m(X[ix])
                mu, ls = split_out(yh)
            out = (mu.numpy() * ysd + ymu, z.numpy(), zh.numpy())
            if with_sig:
                out += ((np.exp(ls.numpy()) * ysd) if c.dist else None,)
            return out

        def val_score():
            if not c.dist:
                return float(np.mean((predict(va)[0] - D["Y"][va]) ** 2))
            mu, _, _, sg = predict(va, True)
            return float(np.mean(0.5 * ((D["Y"][va] - mu) / sg) ** 2 + np.log(sg)))

        best, best_ep, bad, best_state = math.inf, 0, 0, copy.deepcopy(m.state_dict())
        for ep in range(1, c.epochs + 1):
            m.train()
            perm = tr[torch.randperm(len(tr), generator=gen).numpy()]
            for b in range(0, len(perm), c.batch_size):
                ix = perm[b:b + c.batch_size]
                yh, z, zh = m(X[ix])
                mu, ls = split_out(yh)
                loss = nll(mu, ls, Y[ix]) if c.dist else Fn.mse_loss(mu, Y[ix])
                hn = HN[ix]
                if c.mode in DYN and c.lambda_d > 0 and hn.any():
                    if c.detach_next:
                        with torch.no_grad():
                            zn = m.encode(Xn[ix][hn])
                    else:
                        zn = m.encode(Xn[ix][hn])
                    loss = loss + c.lambda_d * (zh[hn] - zn).pow(2).sum(1).mean()
                if c.mode in ("sindy", "rsindy") and c.lambda_s > 0:
                    loss = loss + c.lambda_s * m.sparse_penalty(c.l1_sum)
                if c.lambda_r > 0:
                    loss = loss + c.lambda_r * Fn.mse_loss(m.decoder(z), X[ix][:, -1, :])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
            if (c.mode in ("sindy", "rsindy") and c.thresh > 0 and ep >= c.thresh_warmup
                    and ep % c.thresh_every == 0):
                with torch.no_grad():
                    a = (m.Xi * m.mask).abs()
                    if a.dim() == 3:
                        a = a.pow(2).sum(0).sqrt()
                    m.mask *= (a >= c.thresh * a.max(0, keepdim=True).values).float()
                    # pruning changes the model: restart early stopping from here
                    best, bad = math.inf, 0
            v = val_score()
            if v < best:
                best, best_ep, bad, best_state = v, ep, 0, copy.deepcopy(m.state_dict())
            else:
                bad += 1
                if bad >= c.patience:
                    break
        m.load_state_dict(best_state)
        pred_all = np.zeros_like(D["Y"])
        sig_all = np.zeros_like(D["Y"]) if c.dist else None
        allix = np.r_[va, te]
        pred_all[allix], z_all, zh_all, sg = predict(allix, True)
        if c.dist:
            sig_all[allix] = sg
        _, z_te, zh_te = predict(te)
        _, z_va, _ = predict(va)
        # collapse diagnostics: how much z moves over time vs one-day change
        diag = dict(z_std_val=float(z_va.std(0).mean()),
                    pred_std_val=float(pred_all[va].std(0).mean()),
                    z_std_test=float(z_te.std(0).mean()),
                    dz_std_test=float(np.diff(z_te, axis=0).std(0).mean()),
                    pred_std_test=float(pred_all[te].std(0).mean()))
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(m.state_dict(), out_dir / f"model_seed{c.seed}.pt")
        if c.mode in DYN:   # one-step latent transition error on test (proposal diagnostic)
            hn_te = te[D["has_next"][te]]
            with torch.no_grad():
                zn = m.encode(Xn[hn_te]).numpy()
            _, _, zh_n = predict(hn_te)
            err = float(((zh_n - zn) ** 2).sum(1).mean())
            diag["latent_err_test"] = err
            # relative to the naive "z stays put" transition
            _, z_h, _ = predict(hn_te)
            diag["latent_err_rel_test"] = err / max(float(((z_h - zn) ** 2).sum(1).mean()), 1e-12)
        if c.mode == "rsindy":
            with torch.no_grad():
                pi = m.regime_weights(X[te]).numpy()
            diag["pi_mean_calm"] = pi[D["stress"][te] == 0].mean(0).round(3).tolist()
            diag["pi_mean_stress"] = pi[D["stress"][te] == 1].mean(0).round(3).tolist()
            pi_df = pd.DataFrame(pi, columns=[f"pi{k}" for k in range(pi.shape[1])])
            pi_df.insert(0, "src_date", D["src"][te])
            pi_df.insert(1, "stress", D["stress"][te])
            pi_df.to_csv(out_dir / f"regime_pi_seed{c.seed}.csv", index=False)
        if c.mode in ("sindy", "rsindy"):
            xi = (m.Xi * m.mask).detach().numpy()
            np.save(out_dir / f"xi_seed{c.seed}.npy", xi)
            if xi.ndim == 3:
                xi = np.sqrt((xi ** 2).sum(0))   # per-term magnitude across regimes
            act = np.abs(xi) > 1e-8
            diag.update(active=int(act.sum()), n_coef=int(act.size),
                        terms={f"dz{j + 1}": [f"{xi[i, j]:+.3g}*{m.lib.labels[i]}"
                                              for i in np.argsort(-np.abs(xi[:, j]))
                                              if act[i, j]][:8] for j in range(xi.shape[1])})
        info = dict(best_epoch=best_ep)

    if c.mode == "ewma":   # mu = 0, sigma = RiskMetrics EWMA vol (distributional baseline)
        pred_all = np.zeros_like(D["Y"])
        sig_all = D["ewma"].astype(np.float64)
        info, diag = dict(best_epoch=0), {}
    elif c.dist and c.mode in ("persist", "ridge"):   # homoskedastic: training residual sd
        sig_all = np.broadcast_to(np.std(D["Y"][tr] - pred_all[tr], 0), D["Y"].shape).copy()
    elif not c.dist:
        sig_all = None
    res = dict(cfg=asdict(c), **info, **diag)
    for s, ix in (("val", va), ("test", te)):
        res[f"{s}_mse"] = float(np.mean((pred_all[ix] - D["Y"][ix]) ** 2))
        res[f"{s}_zero_mse"] = float(np.mean(D["Y"][ix] ** 2))
        if sig_all is not None:
            e = (D["Y"][ix] - pred_all[ix]) / sig_all[ix]
            res[f"{s}_nll"] = float(np.mean(0.5 * e ** 2 + np.log(sig_all[ix]) + 0.5 * np.log(2 * np.pi)))
            res[f"{s}_cov90"] = float(np.mean(np.abs(e) <= 1.6449))
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = c.mode if c.name == "run" else c.name
    for s, ix in (("val", va), ("test", te)):
        df = pd.DataFrame({"src_date": D["src"][ix], "tgt_date": D["tgt"][ix],
                           "stress": D["stress"][ix]})
        for j, t in enumerate(TICKERS):
            df[f"pred_{t}"] = pred_all[ix, j]
        for j, t in enumerate(TICKERS):
            df[f"true_{t}"] = D["Y"][ix, j]
        if sig_all is not None:
            for j, t in enumerate(TICKERS):
                df[f"sig_{t}"] = sig_all[ix, j]
        df.to_csv(out_dir / f"{tag}_seed{c.seed}_{s}.csv", index=False)
    tmp = out_dir / f"metrics_seed{c.seed}.json.tmp"
    tmp.write_text(json.dumps(res, indent=1, default=str))
    os.replace(tmp, out_dir / f"metrics_seed{c.seed}.json")
    return res


# ----------------------------------------------------------------------------- sweeps
def exp_of(c):
    """Experiment a config belongs to: ret | rv5 (point forecasts), dist (Gaussian head on
    returns), wf (walk-forward refits of the selected return models)."""
    if c.split != "fixed":
        return "wf"
    return "dist" if c.dist else c.target


def sweep_dir(exp):
    return SWEEP if exp == "ret" else ROOT / "results" / f"sweep_{exp}"


def grid_configs(exp):
    if exp == "dist":
        return dist_grid()
    target = exp
    C = []
    base = Cfg(epochs=80, patience=12, target=target)
    C.append(replace(base, name="persist", mode="persist"))
    C += [replace(base, name=f"ridge_a{a:g}", mode="ridge", ridge_alpha=a)
          for a in (1, 10, 100, 1000)]
    for wd, dr in ((1e-2, 0.0), (1e-1, 0.0), (1e-2, 0.3)):
        C.append(replace(base, name=f"GRU_wd{wd:g}_dr{dr:g}", mode="direct",
                         weight_decay=wd, dropout=dr))
    for ld, lr_ in itertools.product((0.01, 0.1, 1.0), (0.0, 0.1)):
        C.append(replace(base, name=f"MLP_ld{ld:g}_lr{lr_:g}", mode="dense",
                         lambda_d=ld, lambda_r=lr_))
    for ld, ls, lr_, th in itertools.product((0.1, 1.0), (1e-3, 1e-2, 1e-1), (0.0, 0.1),
                                             (0.0, 0.1)):
        C.append(replace(base, name=f"SINDy_ld{ld:g}_ls{ls:g}_lr{lr_:g}_th{th:g}",
                         mode="sindy", lambda_d=ld, lambda_s=ls, lambda_r=lr_, thresh=th))
    C += regime_node_grid(base)
    return C


def regime_node_grid(base, prefix=""):
    """Proposal extensions: regime-conditioned sparse coefficients (K=2, causal regime MLP,
    shared-support group penalty) and a neural-ODE latent transition (RK4)."""
    C = []
    for ld, ls, lr_ in itertools.product((0.1, 1.0), (1e-3, 1e-2, 1e-1), (0.0, 0.1)):
        C.append(replace(base, name=f"{prefix}rSINDy_ld{ld:g}_ls{ls:g}_lr{lr_:g}",
                         mode="rsindy", lambda_d=ld, lambda_s=ls, lambda_r=lr_))
    for ld, lr_ in itertools.product((0.01, 0.1, 1.0), (0.0, 0.1)):
        C.append(replace(base, name=f"{prefix}NODE_ld{ld:g}_lr{lr_:g}", mode="node",
                         lambda_d=ld, lambda_r=lr_))
    return C


def dist_grid():
    """Gaussian (mu, log sigma) head on next-day returns, selected on validation NLL."""
    base = Cfg(epochs=80, patience=12, target="ret", dist=True)
    C = [replace(base, name="persist", mode="persist"),
         replace(base, name="ewma", mode="ewma"),
         replace(base, name="ridge_a1000", mode="ridge", ridge_alpha=1000)]
    for wd, dr in ((1e-2, 0.0), (1e-1, 0.0), (1e-2, 0.3)):
        C.append(replace(base, name=f"GRU_wd{wd:g}_dr{dr:g}", mode="direct",
                         weight_decay=wd, dropout=dr))
    for ld, lr_ in itertools.product((0.1, 1.0), (0.0, 0.1)):
        C.append(replace(base, name=f"MLP_ld{ld:g}_lr{lr_:g}", mode="dense",
                         lambda_d=ld, lambda_r=lr_))
    for ld, ls, lr_ in itertools.product((0.1, 1.0), (1e-3, 1e-2, 1e-1), (0.0, 0.1)):
        C.append(replace(base, name=f"SINDy_ld{ld:g}_ls{ls:g}_lr{lr_:g}_th0",
                         mode="sindy", lambda_d=ld, lambda_s=ls, lambda_r=lr_))
    C += [c for c in regime_node_grid(base) if c.lambda_r == 0.1]
    return C


FAMILIES = {"ridge": "ridge_", "GRU": "GRU_", "GRU+MLP": "MLP_", "GRU+SINDy": "SINDy_",
            "GRU+rSINDy": "rSINDy_", "GRU+NODE": "NODE_"}
NEURAL = ("GRU", "GRU+MLP", "GRU+SINDy", "GRU+rSINDy", "GRU+NODE")
RULES = {"ret": ("mse", "nondegen"), "rv5": ("mse", "nondegen"), "dist": ("nll",)}
# Non-degeneracy rule (validation data only): a neural model must vary its forecast
# over time; its validation prediction std must be at least KAPPA x the validation
# std of the target (the seed-0 grid on returns shows a clear gap: collapsed
# SINDy runs have ratio < 0.004, all others > 0.018). Collapsed encoders (z ~ constant) give ~0 and are excluded.
KAPPA = 0.01


def select(target, rule):
    """Pick one config per family from seed-0 grid runs. rule: 'mse' | 'nondegen' | 'nll'."""
    sd = sweep_dir(target)
    rows = []
    for f in sd.glob("*/metrics_seed0.json"):
        r = json.loads(f.read_text())
        name = r["cfg"]["name"]
        v = pd.read_csv(f.parent / f"{name}_seed0_val.csv")
        pc = [c for c in v.columns if c.startswith("pred_")]
        tc = [c for c in v.columns if c.startswith("true_")]
        rel = float(v[pc].std().mean() / v[tc].std().mean())
        val = r.get("val_nll", np.inf) if rule == "nll" else r["val_mse"]
        rows.append(dict(name=name, val=val, rel_std=rel, cfg=r["cfg"]))
    out = {}
    for fam, prefix in FAMILIES.items():
        cand = [r for r in rows if r["name"].startswith(prefix)]
        if rule == "nondegen" and fam in NEURAL:
            cand = [r for r in cand if r["rel_std"] >= KAPPA]
        if cand:
            out[fam] = min(cand, key=lambda r: r["val"])
    return out


def final_configs(target):
    C = []
    for rule in RULES[target]:
        for fam, r in select(target, rule).items():
            print(f"[{target}/{rule}] {fam}: {r['name']} val {r['val']:.4e} "
                  f"rel_pred_std {r['rel_std']:.3f}", flush=True)
            for s in ((0,) if fam == "ridge" else (0, 1, 2)):
                C.append(replace(Cfg(**r["cfg"]), seed=s))
    uniq = {(c.name, c.seed): c for c in C}
    return list(uniq.values())


def collect(target):
    """Copy selected runs' predictions into results/eval_<target>_<rule>/ for evaluate.py."""
    import shutil
    sd = sweep_dir(target)
    for rule in RULES[target]:
        dst = ROOT / "results" / f"eval_{target}_{rule}"
        dst.mkdir(parents=True, exist_ok=True)
        sel = select(target, rule)
        for fam, r in sel.items():
            for f in (sd / r["name"]).glob("*_seed*_*.csv"):
                shutil.copy(f, dst / f.name.replace(r["name"], fam.replace("+", "_")))
        for base, alias in (("persist", "persistence"), ("ewma", "ewma")):
            for f in (sd / base).glob(f"{base}_seed0_*.csv"):
                shutil.copy(f, dst / f.name.replace(base, alias))
        (dst / "selection.json").write_text(json.dumps(
            {k: dict(name=v["name"], val_mse=v["val"], rel_pred_std=v["rel_std"])
             for k, v in sel.items()}, indent=1))
        print("collected", dst)


WF_YEARS = (2022, 2023, 2024, 2025)


def wf_configs():
    """Rolling-origin refit (proposal extension): the return models chosen by the
    non-degeneracy rule on the fixed split, refit for each test year Y on 2010..Y-2
    (validation Y-1). Hyperparameters are not re-tuned."""
    C = []
    sel = select("ret", "nondegen")
    for fam, r in sel.items():
        for y in WF_YEARS:
            for s in ((0,) if fam == "ridge" else (0, 1, 2)):
                C.append(replace(Cfg(**r["cfg"]), seed=s, split=f"wf{y}",
                                 name=f"{r['name']}__wf{y}"))
    C += [replace(Cfg(), name=f"persist__wf{y}", mode="persist", split=f"wf{y}")
          for y in WF_YEARS]
    return C


def collect_wf():
    """Concatenate the yearly test predictions into results/eval_ret_wf/."""
    sd, dst = sweep_dir("wf"), ROOT / "results" / "eval_ret_wf"
    dst.mkdir(parents=True, exist_ok=True)
    sel = dict(select("ret", "nondegen"), persistence=dict(name="persist"))
    for fam, r in sel.items():
        for s in (0, 1, 2):
            parts = [sd / f"{r['name']}__wf{y}" / f"{r['name']}__wf{y}_seed{s}_test.csv"
                     for y in WF_YEARS]
            if all(p.exists() for p in parts):
                pd.concat([pd.read_csv(p) for p in parts]).to_csv(
                    dst / f"{fam.replace('+', '_')}_seed{s}_test.csv", index=False)
    print("collected", dst)


def _job(c):
    return run_one(c, sweep_dir(exp_of(c)) / c.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", choices=["grid", "final", "collect"])
    ap.add_argument("--target", default="ret", choices=["ret", "rv5", "dist", "wf"],
                    help="experiment: ret / rv5 point forecasts, dist Gaussian head, wf walk-forward")
    ap.add_argument("--one", nargs="*")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.one is not None:
        kw = {}
        for kv in a.one:
            k, v = kv.split("=", 1)
            t = type(getattr(Cfg, k))
            kw[k] = (v.lower() in ("1", "true")) if t is bool else t(v)
        c = Cfg(**kw)
        print(json.dumps(run_one(c, sweep_dir(exp_of(c)) / c.name), indent=1, default=str)[:3000])
        return
    if a.sweep == "collect":
        return collect_wf() if a.target == "wf" else collect(a.target)
    if a.target == "wf":
        cfgs = wf_configs()
    else:
        cfgs = grid_configs(a.target) if a.sweep == "grid" else final_configs(a.target)
    sd = sweep_dir(a.target)
    todo = [c for c in cfgs if not (sd / c.name / f"metrics_seed{c.seed}.json").exists()]
    print(f"{len(cfgs)} runs, {len(todo)} to do, {a.workers} workers", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {}
        it = iter(todo)
        for c in itertools.islice(it, a.workers):
            futs[ex.submit(_job, c)] = c
        while futs:
            done = next(iter(f for f in list(futs) if f.done()), None)
            if done is None:
                import time
                time.sleep(0.5)
                continue
            c = futs.pop(done)
            r = done.result()
            print(f"{c.name:40s} s{c.seed} val {r['val_mse']*1e4:.3f} test {r['test_mse']*1e4:.3f}"
                  f" zstd {r.get('z_std_test', 0):.3f} active {r.get('active', '-')}", flush=True)
            if should_yield():
                print("yield requested: stopping after in-flight runs", flush=True)
                for f in futs:
                    f.result()
                sys.exit(75)
            nxt = next(it, None)
            if nxt is not None:
                futs[ex.submit(_job, nxt)] = nxt


if __name__ == "__main__":
    main()
