# auto-generated extras run (items 0-4)
# ═══════════════════════════════════════════════════════════════════════════
# 0.1  Imports, device, reproducibility helpers
# ═══════════════════════════════════════════════════════════════════════════
import importlib
import importlib.util
import os
import subprocess
import sys


def ensure_packages(pkgs):
    """Import every (module, pip-name) pair, pip-installing the missing ones."""
    missing = [pip_name for imp_name, pip_name in pkgs
               if importlib.util.find_spec(imp_name) is None]
    if missing:
        print("installing:", missing)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()


ensure_packages([("matplotlib", "matplotlib"),
                 ("tqdm", "tqdm")])

import copy
import itertools
import json
import math
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
import matplotlib
import matplotlib.pyplot as plt
try:
    import yfinance as yf
except ImportError:
    yf = None  # only needed if data/etf_daily.csv is missing or force_download=True
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 60)

try:                      # pretty tables in Jupyter / Colab
    from IPython.display import display
except Exception:         # plain python fallback
    display = print

# keep the notebook's inline backend, but stay headless-safe outside Jupyter
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Seed everything that influences a training run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


print(f"torch {torch.__version__} | device: {DEVICE}")
print(f"numpy {np.__version__} | pandas {pd.__version__} | matplotlib {matplotlib.__version__}")
print(f"yfinance: {'available' if yf is not None else 'not installed (CSV cache only)'}")
# ═══════════════════════════════════════════════════════════════════════════
# 0.2  Configuration
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class Config:
    # ---- data (proposal §3) -------------------------------------------------
    tickers: Tuple[str, ...] = ("SPY", "QQQ", "TLT", "GLD")
    start: str = "2010-01-01"
    end: str = "2026-01-01"
    train: Tuple[str, str] = ("2010-01-01", "2019-12-31")
    val: Tuple[str, str] = ("2020-01-01", "2021-12-31")
    test: Tuple[str, str] = ("2022-01-01", "2025-12-31")
    force_download: bool = False     # True -> ignore the local CSV cache
    target: str = "return"           # "return" (proposal) or "vol" (sanity check)
    horizon: int = 1                 # return target spans t+1 .. t+horizon days
    # ---- features -----------------------------------------------------------
    lookback: int = 40               # L
    vol_win: int = 20                # trailing realised-volatility window
    mom_win: int = 20                # trailing momentum window
    rvol_win: int = 20               # relative-volume window
    clip_z: float = 5.0              # hard cap on training-fitted |z| clip
    # ---- encoder: GRU -------------------------------------------------------
    gru_hidden: int = 64
    gru_layers: int = 1
    # ---- encoder: Transformer ----------------------------------------------
    tf_d_model: int = 64
    tf_heads: int = 4
    tf_layers: int = 2
    tf_dropout: float = 0.1
    # ---- latent state and transitions (proposal §4) -------------------------
    latent_dim: int = 4              # m
    head_hidden: int = 0             # 0 -> linear forecast head h_psi
    transition_hidden: int = 32      # width of F_phi (dense MLP)
    poly_order: int = 2              # polynomial library: 15 terms at m = 4
    fourier_K: int = 3               # Fourier library: sin/cos(k*pi*z_i), k = 1..K
    ode_hidden: int = 32             # width of the ODE vector field f_phi
    ode_steps: int = 4               # RK4 sub-steps over one trading day
    detach_next: bool = True         # treat E(X_{t+1}) as a target in L_dyn
    # ---- optimisation (proposal §4) ----------------------------------------
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    epochs: int = 80
    patience: int = 12               # early stopping on validation MSE
    lambda_r: float = 1e-4           # lightweight L_rec (0 disables it)
    # Adam + l1 only SHRINKS coefficients (never exactly zero, see §7); the
    # proximal map turns the penalty into an actual selection mechanism
    prox_l1: bool = False
    # ---- validation-only grid (aligned with the ~1e-4 scale of L_pred) ------
    grid_lambda_d: Tuple[float, ...] = (1e-4, 1e-3, 1e-2)
    # at 1e-2 the l1 term only shrinks coefficients (no exact zeros were produced),
    # so the grid must reach far enough for sparsity to actually bite
    grid_lambda_s: Tuple[float, ...] = (1e-2, 1e-1, 1e0, 1e1)
    # ---- experiment ---------------------------------------------------------
    seeds: Tuple[int, ...] = (0, 1, 2)
    quick: bool = False              # True -> sub-minute smoke run


CFG = Config()

# ---- model registry: encoder x transition ---------------------------------
MODEL_SPECS: Dict[str, Dict[str, str]] = {
    "GRU":               dict(encoder="gru",         transition="direct"),
    "GRU+MLP":           dict(encoder="gru",         transition="dense"),
    "GRU+SINDy":         dict(encoder="gru",         transition="poly"),
    "GRU+Fourier":       dict(encoder="gru",         transition="fourier"),
    "GRU+ODE":           dict(encoder="gru",         transition="ode"),
    "Transformer":       dict(encoder="transformer", transition="direct"),
    "Transformer+SINDy": dict(encoder="transformer", transition="poly"),
}
MODELS = list(MODEL_SPECS)

# which weights are selected on validation MSE for which model
GRID_KEYS: Dict[str, Tuple[str, ...]] = {
    "GRU+MLP": ("lambda_d",),
    "GRU+ODE": ("lambda_d",),
    "GRU+SINDy": ("lambda_d", "lambda_s"),
    "GRU+Fourier": ("lambda_d", "lambda_s"),
    "Transformer+SINDy": ("lambda_d", "lambda_s"),
}

COLORS = {"GRU": "#1f77b4", "GRU+MLP": "#ff7f0e", "GRU+SINDy": "#d62728",
          "GRU+Fourier": "#2ca02c", "GRU+ODE": "#9467bd",
          "Transformer": "#8c564b", "Transformer+SINDy": "#e377c2"}

# ---- prediction target -----------------------------------------------------
assert CFG.target in ("return", "vol"), CFG.target
# name of the reference row: the zero-return benchmark, or for a volatility
# target the "tomorrow looks like the last 20 days" persistence benchmark
BASE_NAME = "zero-return" if CFG.target == "return" else "vol-persistence"
TARGET_DESC = {
    "return": (f"{CFG.horizon}-day forward log return (proposal §3)"
               if CFG.horizon > 1 else
               "next-day log return r_{t+1} (proposal §3)"),
    "vol": "log(r_{t+1}^2 + 1e-8), a volatility proxy (pipeline sanity check)",
}[CFG.target]
# "direction" means above/below the training median for a volatility target
DA_LABEL = "dir.acc (%)" if CFG.target == "return" else "above-median (%)"
# the return target is ~1e-4 in magnitude, the standardised volatility target is ~1
MSE_SCALE = 1e4 if CFG.target == "return" else 1.0
MSE_LABEL = "MSE x1e4" if CFG.target == "return" else "MSE"

if CFG.quick:                        # fast smoke configuration
    CFG.epochs, CFG.patience = 3, 3
    CFG.seeds = (0,)
    CFG.grid_lambda_d = (1e-3,)
    CFG.grid_lambda_s = (1e-3,)

n_poly = math.comb(CFG.latent_dim + CFG.poly_order, CFG.poly_order)
n_fourier = 1 + 2 * CFG.fourier_K * CFG.latent_dim
n_grid = sum(len(CFG.grid_lambda_d)
             * (len(CFG.grid_lambda_s) if "lambda_s" in k else 1)
             for k in GRID_KEYS.values())
n_seed0 = n_grid + (len(MODELS) - len(GRID_KEYS))     # models without a grid
n_runs = n_seed0 + len(MODELS) * (len(CFG.seeds) - 1)

print(f"target: {TARGET_DESC} | horizon = {CFG.horizon} day(s)")
print(f"lookback L={CFG.lookback} | latent m={CFG.latent_dim} | batch={CFG.batch_size}")
print(f"polynomial library: {n_poly} terms (degree <= {CFG.poly_order}) | "
      f"Fourier library: {n_fourier} terms (K={CFG.fourier_K})")
print(f"ODE: f_phi width {CFG.ode_hidden}, {CFG.ode_steps} RK4 sub-steps per day")
print(f"validation grid: lambda_d in {CFG.grid_lambda_d}, lambda_s in {CFG.grid_lambda_s}"
      f" | lambda_r = {CFG.lambda_r}")
print(f"training runs: {n_grid} grid + {n_seed0 - n_grid} single-config + "
      f"{len(MODELS) * (len(CFG.seeds) - 1)} extra seeds = {n_runs}")
print("\nmodel               encoder      transition   lambda_d  lambda_s")
for _m, _s in MODEL_SPECS.items():
    _keys = GRID_KEYS.get(_m, ())
    _ld = "grid" if "lambda_d" in _keys else "0"
    _ls = "grid" if "lambda_s" in _keys else "0"
    print(f"{_m:19s} {_s['encoder']:12s} {_s['transition']:12s} {_ld:>8s} {_ls:>9s}")
# ═══════════════════════════════════════════════════════════════════════════
# 1.1  Download / cache the ETF panel  (port of scripts/eda.py)
# ═══════════════════════════════════════════════════════════════════════════
DATA_DIR = Path("data")
FIG_DIR = Path("figs")
RES_DIR = Path("results")
for _d in (DATA_DIR, FIG_DIR, RES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "etf_daily.csv"
TICKERS = list(CFG.tickers)


def download_etf_panel(tickers, start, end, retries=3):
    """Adjusted close + volume frames from Yahoo Finance (via yfinance)."""
    global yf
    if yf is None:
        ensure_packages([("yfinance", "yfinance")])
        import yfinance as yf
    last_err = None
    raw = None
    for attempt in range(retries):
        try:
            raw = yf.download(tickers, start=start, end=end,
                              auto_adjust=True, progress=False, threads=False)
        except Exception as err:                     # transient network error
            last_err = err
            raw = None
        if raw is not None and len(raw) > 0:
            break
        print(f"  download attempt {attempt + 1}/{retries} returned nothing, retrying ...")
        time.sleep(3)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no rows -- check the network / tickers"
                           + (f" (last error: {last_err})" if last_err else ""))

    if isinstance(raw.columns, pd.MultiIndex):
        # yfinance normally returns (field, ticker); normalise the other order too
        if set(tickers) & set(raw.columns.get_level_values(0)):
            raw = raw.swaplevel(0, 1, axis=1).sort_index(axis=1)
        available = set(raw.columns.get_level_values(1))
        missing = [t for t in tickers if t not in available]
        if missing:
            raise ValueError(f"no downloaded data for {missing}")
        close = raw["Close"][tickers].copy()
        volume = raw["Volume"][tickers].copy()
    else:                                   # single-ticker fallback
        close = raw[["Close"]].rename(columns={"Close": tickers[0]})
        volume = raw[["Volume"]].rename(columns={"Volume": tickers[0]})
    return close.astype(float), volume.astype(float)


def load_or_download(cfg, force=False):
    if CSV_PATH.exists() and not force:
        panel = pd.read_csv(CSV_PATH, header=[0, 1], index_col=0, parse_dates=True)
        close = panel["close"][list(cfg.tickers)]
        volume = panel["volume"][list(cfg.tickers)]
        print(f"loaded cached panel: {CSV_PATH}")
    else:
        close, volume = download_etf_panel(list(cfg.tickers), cfg.start, cfg.end)
        pd.concat({"close": close, "volume": volume}, axis=1).to_csv(CSV_PATH)
        print(f"downloaded panel from Yahoo Finance -> {CSV_PATH}")
    close = close.sort_index().dropna(how="any")
    volume = volume.sort_index().reindex(close.index).dropna(how="any")
    close = close.loc[volume.index]
    return close, volume


t_dl = time.time()
close, volume = load_or_download(CFG, force=CFG.force_download)
print(f"{len(close)} trading days | {close.index[0].date()} .. {close.index[-1].date()}"
      f" | {time.time() - t_dl:.1f}s")
print("missing closes:", close.isna().sum().to_dict())
display(close.tail(3).round(2))
# ═══════════════════════════════════════════════════════════════════════════
# 1.2  Descriptive statistics  (port of scripts/eda.py)
# ═══════════════════════════════════════════════════════════════════════════
SPLITS = {k: (getattr(CFG, k)[0][:4], getattr(CFG, k)[1][:4])
          for k in ("train", "val", "test")}
L_ED = CFG.lookback

RET = np.log(close[TICKERS]).diff().dropna()
missing = close.isna().sum()

# Stress indicator: SPY 20-day realised vol (annualised) above the 80th
# percentile of the TRAIN period.
vol20 = RET["SPY"].rolling(CFG.vol_win).std() * np.sqrt(252)
thr = vol20.loc[SPLITS["train"][0]:SPLITS["train"][1]].quantile(0.8)
stress = vol20 > thr
stress_labeled = vol20.notna()

lines = [f"Data: Yahoo Finance via yfinance, adjusted close, "
         f"{RET.index[0].date()} to {RET.index[-1].date()}",
         f"Trading days with returns: {len(RET)}; missing closes per ticker: "
         f"{missing.to_dict()}",
         f"Stress threshold (SPY 20d vol, train 80th pct): {thr:.3f} annualized", ""]
lines.append("split  years      days  samples(L=40)  stress_days  stress_frac")
for name, (a, b) in SPLITS.items():
    n = len(RET.loc[a:b])
    s = int(stress.loc[a:b].sum())
    lines.append(f"{name:5s}  {a}-{b}  {n:5d}  {n - L_ED + 1:12d}  {s:11d}  {s / n:10.2%}")

desc = pd.DataFrame({
    "mean_daily_%": RET.mean() * 100,
    "std_daily_%": RET.std() * 100,
    "ann_vol_%": RET.std() * np.sqrt(252) * 100,
    "skew": RET.skew(),
    "excess_kurt": RET.kurt(),
    "min_%": RET.min() * 100,
    "max_%": RET.max() * 100,
    "lag1_autocorr": [RET[c].autocorr(1) for c in TICKERS],
    "lag1_autocorr_|r|": [RET[c].abs().autocorr(1) for c in TICKERS],
}).round(3)
lines += ["", "Daily log-return statistics (full sample):", desc.to_string()]

calm_corr = RET[~stress.reindex(RET.index, fill_value=False)].corr().round(2)
stress_corr = RET[stress.reindex(RET.index, fill_value=False)].corr().round(2)
lines += ["", "Correlation, calm days:", calm_corr.to_string(),
          "", "Correlation, stress days:", stress_corr.to_string()]

(DATA_DIR / "summary_stats.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
# ═══════════════════════════════════════════════════════════════════════════
# 2.1  Causal features -> standardisation -> windows -> splits
# ═══════════════════════════════════════════════════════════════════════════
def build_feature_frame(close, volume, cfg):
    """Features observable at the close of day t (no look-ahead)."""
    tk = list(cfg.tickers)
    r1 = np.log(close[tk]).diff()
    out = {}
    for c in tk:
        out[f"{c}_ret1"] = r1[c]
        out[f"{c}_vol20"] = r1[c].rolling(cfg.vol_win).std() * np.sqrt(252)
        out[f"{c}_mom20"] = r1[c].rolling(cfg.mom_win).sum()
        out[f"{c}_rvol"] = np.log(volume[c] / volume[c].rolling(cfg.rvol_win).mean())
    return out, r1


FEATS, R1 = build_feature_frame(close, volume, CFG)
feat_df = pd.DataFrame(FEATS).replace([np.inf, -np.inf], np.nan)
ret_df = R1[TICKERS]
FEAT_NAMES = list(feat_df.columns)
DATES = feat_df.index
DX, N_OUT, T_TOT = len(FEAT_NAMES), len(TICKERS), len(feat_df)
L = CFG.lookback
print(f"{T_TOT} days x {DX} features -> windows ({L}, {DX}); {N_OUT} targets")
print(FEAT_NAMES)

# ---- standardisation + clipping, fitted on TRAINING days only -------------
dates_t_all = DATES
train_day = ((dates_t_all >= pd.Timestamp(CFG.train[0])) &
             (dates_t_all <= pd.Timestamp(CFG.train[1])))
raw = feat_df.values.astype(np.float64)
mu = np.nanmean(raw[train_day], axis=0)
sd = np.nanstd(raw[train_day], axis=0)
sd = np.where(sd > 0, sd, 1.0)
Z = (raw - mu) / sd
z_clip = float(min(np.nanpercentile(np.abs(Z[train_day]), 99.5), CFG.clip_z))
Z = np.clip(Z, -z_clip, z_clip)
print(f"scaling fitted on {int(train_day.sum())} train days | clip |z| <= {z_clip:.2f}")

# ---- sliding windows; window j ends on day t = L-1+j ----------------------
windows_all = np.lib.stride_tricks.sliding_window_view(Z, (L, DX))[:, 0]
H = int(CFG.horizon)                            # target spans t+1 .. t+H
windows_all = windows_all[: T_TOT - L - (H - 1)]        # need day t+H to exist
t_pos = np.arange(L - 1, T_TOT - H)             # index of predicting day t
RET_NEXT = ret_df.values[t_pos + 1].astype(np.float64)     # r_{t+1}, signed
if CFG.target == "return":
    # H-day forward log return: log(P_{t+H}/P_t) = sum of r_{t+1..t+H}
    FWD = ret_df.rolling(H).sum().shift(-H)
    y_all = FWD.values[t_pos].astype(np.float64)
    Y_LABEL = "next-day log return" if H == 1 else f"{H}-day log return"
    Y_UNIT = "%"
elif CFG.target == "vol":
    assert H == 1, "the volatility target is defined for horizon = 1"
    y_all = np.log(RET_NEXT ** 2 + 1e-8)                       # volatility proxy
    Y_LABEL, Y_UNIT = "log(r^2+1e-8)", "log units"
else:
    raise ValueError(f"unknown CFG.target: {CFG.target}")

# reference forecast aligned with y_all: zeros for returns, and for volatility
# the persistence forecast "next-day variance = trailing 20-day realised variance"
PERSIST_VAR = np.column_stack([
    (feat_df[f"{t}_vol20"].values[t_pos] / np.sqrt(252.0)) ** 2 for t in TICKERS])
BASE_ALL = (np.zeros_like(y_all) if CFG.target == "return"
            else np.log(PERSIST_VAR + 1e-8))
dates_t = DATES[t_pos]
dates_tgt = DATES[t_pos + H]        # last day the label touches

# ---- split = split of the day that is predicted --------------------------
split_id = np.full(len(t_pos), -1, dtype=int)
for k, name in enumerate(("train", "val", "test")):
    lo = pd.Timestamp(getattr(CFG, name)[0])
    hi = pd.Timestamp(getattr(CFG, name)[1])
    split_id[(dates_tgt >= lo) & (dates_tgt <= hi)] = k
print("candidate windows by target-end-date split:",
      {n: int((split_id == k).sum()) for k, n in enumerate(("train", "val", "test"))})

# a label must not straddle a split boundary: its first day (t+1) has to belong
# to the same split as its last day (t+H). For horizon = 1 this is a no-op.
split_start = np.full(len(t_pos), -1, dtype=int)
for k, name in enumerate(("train", "val", "test")):
    lo = pd.Timestamp(getattr(CFG, name)[0])
    hi = pd.Timestamp(getattr(CFG, name)[1])
    split_start[(DATES[t_pos + 1] >= lo) & (DATES[t_pos + 1] <= hi)] = k

# ---- a volatility target must be standardised (train statistics only) ----
# log(r^2) lives around -9 with heavy tails, so an un-standardised target would
# leave the linear head unable to reach it and would make MSE unit-dependent.
if CFG.target == "vol":
    _tr = split_id == 0
    Y_MU = float(np.mean(y_all[_tr]))
    Y_SD = float(np.std(y_all[_tr]))
    y_clip = float(min(np.nanpercentile(np.abs((y_all[_tr] - Y_MU) / Y_SD), 99.5),
                       CFG.clip_z))
    y_all = np.clip((y_all - Y_MU) / Y_SD, -y_clip, y_clip)
    BASE_ALL = np.clip((BASE_ALL - Y_MU) / Y_SD, -y_clip, y_clip)
    print(f"volatility target standardised: train mean {Y_MU:.3f}, std {Y_SD:.3f}, "
          f"clip |y| <= {y_clip:.2f}")
else:
    Y_MU, Y_SD = 0.0, 1.0

# ---- keep windows that are fully observed, labelled, inside a split ------
regime = stress.reindex(DATES).fillna(False).to_numpy(dtype=bool)[t_pos]
labeled = stress_labeled.reindex(DATES).fillna(False).to_numpy(dtype=bool)[t_pos]
ok = (np.isfinite(windows_all).all(axis=(1, 2))
      & np.isfinite(y_all).all(axis=1)
      & (split_id >= 0)
      & (split_start == split_id)        # purge labels crossing a split boundary
      & labeled)
print(f"kept {int(ok.sum())} / {len(ok)} windows "
      f"(warm-up + unlabelled dropped: {int((~ok).sum())})")

# ---- consistency target E(X_{t+1}) only within the same split ------------
nxt_ok = np.zeros(len(t_pos), dtype=bool)
nxt_ok[:-1] = ok[1:] & (split_id[1:] == split_id[:-1])

keep = np.flatnonzero(ok)
X_win = windows_all[keep].astype(np.float32)
Y_win = y_all[keep].astype(np.float32)
has_next = nxt_ok[keep]
X_next = np.zeros_like(X_win)
X_next[has_next] = windows_all[keep[has_next] + 1].astype(np.float32)
SPLIT = split_id[keep]
REGIME_STRESS = regime[keep]
BASE_win = BASE_ALL[keep].astype(np.float32)
TGT_DATE = dates_tgt[keep]
SRC_DATE = dates_t[keep]
SPLIT_IDX = {n: np.flatnonzero(SPLIT == k) for k, n in enumerate(("train", "val", "test"))}

print(f"\nX {X_win.shape} | y {Y_win.shape} | X_next {X_next.shape}")
for name in ("train", "val", "test"):
    s = REGIME_STRESS[SPLIT_IDX[name]]
    k = SPLIT_IDX[name]
    print(f"{name:5s} n={len(k):5d} | days t {SRC_DATE[k][0].date()} -> {SRC_DATE[k][-1].date()}"
          f" | targets {TGT_DATE[k][0].date()} -> {TGT_DATE[k][-1].date()}"
          f" | stress={s.mean():6.2%} | n_with_next={int(has_next[k].sum())}")
print("note: the first val/test windows look back into the previous split on purpose "
      "(those days are known at prediction time).")
# ═══════════════════════════════════════════════════════════════════════════
# 2.2  Torch datasets / loaders (index-aligned for regime-stratified metrics)
# ═══════════════════════════════════════════════════════════════════════════
def make_dataset(indices):
    idx = np.asarray(indices, dtype=np.int64)
    return TensorDataset(
        torch.from_numpy(X_win[idx]),
        torch.from_numpy(Y_win[idx]),
        torch.from_numpy(X_next[idx]),
        torch.from_numpy(has_next[idx]),
        torch.from_numpy(idx),
    )


def make_loader(indices, shuffle=False, seed=0, batch_size=None):
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(make_dataset(indices),
                      batch_size=int(batch_size or CFG.batch_size),
                      shuffle=shuffle, drop_last=False,
                      num_workers=0, generator=gen)


VAL_LOADER = make_loader(SPLIT_IDX["val"])
TEST_LOADER = make_loader(SPLIT_IDX["test"])

_xb, _yb, _xnb, _hnb, _ib = next(iter(VAL_LOADER))
print("batch:", tuple(_xb.shape), tuple(_yb.shape), tuple(_xnb.shape),
      "| has_next", _hnb.dtype, "| idx", _ib[:6].tolist())
# ═══════════════════════════════════════════════════════════════════════════
# 3.1  Candidate libraries for the sparse transitions
# ═══════════════════════════════════════════════════════════════════════════
def poly_exponents(dim, order):
    """Integer exponent vectors of every monomial with total degree <= order."""
    exps = [tuple([0] * dim)]                       # constant term
    for deg in range(1, order + 1):
        for combo in itertools.combinations_with_replacement(range(dim), deg):
            e = [0] * dim
            for i in combo:
                e[i] += 1
            exps.append(tuple(e))
    return exps


def term_label(exp):
    parts = [f"z{i + 1}" + (f"^{k}" if k > 1 else "") for i, k in enumerate(exp) if k > 0]
    return "*".join(parts) if parts else "1"


class PolyLibrary(nn.Module):
    """Theta(z) in R^{B x p}: constant + every monomial of degree <= order."""

    def __init__(self, dim, order):
        super().__init__()
        exps = poly_exponents(dim, order)
        self.register_buffer("exponents", torch.tensor(exps, dtype=torch.float32))
        self.labels = [term_label(e) for e in exps]
        self.dim, self.order = dim, order

    @property
    def n_terms(self):
        return int(self.exponents.shape[0])

    def forward(self, z):
        # (B, dim) x (p, dim) -> (B, p); z is tanh-bounded so monomials stay O(1)
        return torch.prod(z.unsqueeze(1) ** self.exponents.unsqueeze(0), dim=2)


class FourierLibrary(nn.Module):
    """Theta_F(z) = [1, sin(k*pi*z_i), cos(k*pi*z_i)] for k = 1..K, i = 1..m.

    A Fourier series is the natural non-polynomial alternative to monomials: it
    is still linear in the coefficients (so the same l1 sparsity penalty
    applies) but represents periodic dependence that low-order monomials miss.
    """

    def __init__(self, dim, K=3):
        super().__init__()
        self.dim, self.K = dim, int(K)
        labels = ["1"]
        for k in range(1, self.K + 1):
            labels += [f"sin({k}pi*z{i + 1})" for i in range(dim)]
            labels += [f"cos({k}pi*z{i + 1})" for i in range(dim)]
        self.labels = labels

    @property
    def n_terms(self):
        return 1 + 2 * self.K * self.dim

    def forward(self, z):
        feats = [torch.ones_like(z[:, :1])]
        for k in range(1, self.K + 1):
            arg = (k * math.pi) * z
            feats += [torch.sin(arg), torch.cos(arg)]
        return torch.cat(feats, dim=1)


# ═══════════════════════════════════════════════════════════════════════════
# 3.2  Encoders (shared latent interface over a common window)
# ═══════════════════════════════════════════════════════════════════════════
class GRUEncoder(nn.Module):
    """One-layer GRU over the lookback window -> m-dimensional latent state."""

    def __init__(self, n_features, latent_dim, hidden=64, layers=1):
        super().__init__()
        self.gru = nn.GRU(n_features, hidden, num_layers=layers, batch_first=True)
        self.proj = nn.Linear(hidden, latent_dim)

    def forward(self, x):                        # x: (B, L, d_x)
        h, _ = self.gru(x)
        return torch.tanh(self.proj(h[:, -1]))


class TransformerEncoder(nn.Module):
    """Pre-LN Transformer encoder; the last token is read out as the state.

    Every position in the window is at or before day t, so plain (non-causal)
    self-attention is causally safe here.
    """

    def __init__(self, n_features, latent_dim, d_model=64, nhead=4, layers=2,
                 dropout=0.1, max_len=64):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=2 * d_model,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, latent_dim)

    def forward(self, x):
        h = self.inp(x) + self.pos[:, : x.shape[1]]
        h = self.encoder(h)
        return torch.tanh(self.proj(self.norm(h[:, -1])))


# ═══════════════════════════════════════════════════════════════════════════
# 3.3  Transitions: none / dense MLP / sparse (poly or Fourier) / ODE
# ═══════════════════════════════════════════════════════════════════════════
class DenseTransition(nn.Module):
    """z -> z + F_phi(z) with a small MLP (proposal's dense baseline)."""

    def __init__(self, latent_dim, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, latent_dim))
        with torch.no_grad():                # start close to the identity map
            self.net[-1].weight.mul_(0.1)
            self.net[-1].bias.zero_()

    def forward(self, z):
        return z + self.net(z)


class SparseTransition(nn.Module):
    """z -> z + Theta(z) Xi, where Theta is a polynomial or Fourier library."""

    def __init__(self, library):
        super().__init__()
        self.library = library
        self.Xi = nn.Parameter(torch.zeros(library.n_terms, library.dim))

    def forward(self, z):
        return z + self.library(z) @ self.Xi


class ODETransition(nn.Module):
    """z_{t+1} = z_t + integral_t^{t+1} f_phi(z) ds, integrated with fixed-step RK4.

    Continuous-time analogue of the discrete transition. No ODE-solver library
    is needed, and ``steps`` controls how far it is from a residual MLP: one
    Euler step (steps=1) is the closest discrete relative.
    """

    def __init__(self, latent_dim, hidden=32, steps=4):
        super().__init__()
        self.steps = int(steps)
        self.field = nn.Sequential(nn.Linear(latent_dim, hidden), nn.Tanh(),
                                   nn.Linear(hidden, latent_dim))
        with torch.no_grad():                # f_phi ~ 0 at initialisation
            self.field[-1].weight.zero_()
            self.field[-1].bias.zero_()

    def forward(self, z0):
        dt = 1.0 / self.steps
        z = z0
        for _ in range(self.steps):
            k1 = self.field(z)
            k2 = self.field(z + 0.5 * dt * k1)
            k3 = self.field(z + 0.5 * dt * k2)
            k4 = self.field(z + dt * k3)
            z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return z


# ═══════════════════════════════════════════════════════════════════════════
# 3.4  Full model: encoder + transition + forecast head
# ═══════════════════════════════════════════════════════════════════════════
class LatentDynamicsModel(nn.Module):
    """Shared GRU/Transformer encoder with a pluggable latent transition."""

    def __init__(self, n_features, n_out, encoder="gru", transition="direct", cfg=CFG):
        super().__init__()
        self.encoder_name, self.transition_name = encoder, transition

        if encoder == "gru":
            self.encoder = GRUEncoder(n_features, cfg.latent_dim,
                                      cfg.gru_hidden, cfg.gru_layers)
        elif encoder == "transformer":
            self.encoder = TransformerEncoder(n_features, cfg.latent_dim,
                                              d_model=cfg.tf_d_model, nhead=cfg.tf_heads,
                                              layers=cfg.tf_layers, dropout=cfg.tf_dropout,
                                              max_len=max(cfg.lookback, 64))
        else:
            raise ValueError(f"unknown encoder: {encoder}")

        if transition == "direct":
            self.transition = nn.Identity()
        elif transition == "dense":
            self.transition = DenseTransition(cfg.latent_dim, cfg.transition_hidden)
        elif transition == "poly":
            self.transition = SparseTransition(PolyLibrary(cfg.latent_dim, cfg.poly_order))
        elif transition == "fourier":
            self.transition = SparseTransition(FourierLibrary(cfg.latent_dim, cfg.fourier_K))
        elif transition == "ode":
            self.transition = ODETransition(cfg.latent_dim, cfg.ode_hidden, cfg.ode_steps)
        else:
            raise ValueError(f"unknown transition: {transition}")

        self.head = (nn.Linear(cfg.latent_dim, n_out) if cfg.head_hidden in (0, None)
                     else nn.Sequential(nn.Linear(cfg.latent_dim, cfg.head_hidden), nn.Tanh(),
                                        nn.Linear(cfg.head_hidden, n_out)))
        self.decoder = nn.Linear(cfg.latent_dim, n_features)   # optional L_rec

    # ---- conveniences shared by the loss and the diagnostics --------------
    @property
    def has_transition(self):
        return self.transition_name != "direct"

    @property
    def is_sparse(self):
        return self.transition_name in ("poly", "fourier")

    @property
    def library(self):
        return self.transition.library if self.is_sparse else None

    @property
    def Xi(self):
        return self.transition.Xi if self.is_sparse else None

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):
        z = self.encode(x)
        z_next = self.transition(z)
        return {"y_hat": self.head(z_next), "z": z, "z_hat": z_next}


# ---- shape / parameter sanity check for every registered model ------------
_probe = next(iter(VAL_LOADER))[0][:8].to(DEVICE)
print(f"{'model':19s} {'encoder':12s} {'transition':10s} y_hat      params")
for _label, _spec in MODEL_SPECS.items():
    _m = LatentDynamicsModel(DX, N_OUT, encoder=_spec["encoder"],
                             transition=_spec["transition"]).to(DEVICE)
    _out = _m(_probe)
    _extra = f" | Xi={tuple(_m.Xi.shape)}" if _m.is_sparse else ""
    print(f"{_label:19s} {_spec['encoder']:12s} {_spec['transition']:10s} "
          f"{str(tuple(_out['y_hat'].shape)):10s} "
          f"{sum(p.numel() for p in _m.parameters()):,}{_extra}")
print("\npolynomial terms:", PolyLibrary(CFG.latent_dim, CFG.poly_order).labels[:6], "...")
print("Fourier terms:   ", FourierLibrary(CFG.latent_dim, CFG.fourier_K).labels[:6], "...")
# ═══════════════════════════════════════════════════════════════════════════
# 4.1  Loss (proposal eq. 3), prediction, training loop
# ═══════════════════════════════════════════════════════════════════════════
def batch_loss(model, batch, lam_d=0.0, lam_s=0.0, lam_r=0.0, detach_next=True):
    """One minibatch of L_pred + lam_d*L_dyn + lam_s*||Xi||_1 + lam_r*L_rec."""
    x, y, x_next, has_next, _ = batch
    out = model(x)
    l_pred = Fn.mse_loss(out["y_hat"], y)
    total, logs = l_pred, {"pred": float(l_pred.detach())}

    if model.has_transition and lam_d > 0:
        ctx = torch.no_grad if detach_next else torch.enable_grad
        with ctx():
            z_next = model.encode(x_next)          # target side, shared encoder
        if bool(has_next.any()):
            l_dyn = (out["z_hat"][has_next] - z_next[has_next]).pow(2).sum(dim=1).mean()
            total = total + lam_d * l_dyn
            logs["dyn"] = float(l_dyn.detach())

    if model.is_sparse and lam_s > 0:
        l_l1 = model.Xi.abs().sum()                # proposal eq. (3): sum |Xi|
        total = total + lam_s * l_l1
        logs["l1"] = float(l_l1.detach())

    if lam_r > 0:
        l_rec = Fn.mse_loss(model.decoder(out["z"]), x[:, -1, :])
        total = total + lam_r * l_rec
        logs["rec"] = float(l_rec.detach())

    return total, logs


@torch.no_grad()
def predict(model, loader):
    """Return (predictions, targets, dataset indices) in original return units."""
    model.eval()
    preds, trues, idxs = [], [], []
    for x, y, _xn, _hn, idx in loader:
        preds.append(model(x.to(DEVICE))["y_hat"].cpu().numpy().astype(np.float64))
        trues.append(y.numpy().astype(np.float64))
        idxs.append(idx.numpy())
    return np.concatenate(preds), np.concatenate(trues), np.concatenate(idxs)


def mse_of(model, loader):
    p, t, _ = predict(model, loader)
    return float(np.mean((p - t) ** 2))


def fit_model(spec, lam_d=0.0, lam_s=0.0, lam_r=None, seed=0, cfg=CFG, verbose=False):
    """Train one (encoder, transition) model; early stopping on validation MSE.

    ``spec`` is one entry of MODEL_SPECS, e.g. dict(encoder="gru", transition="poly").
    """
    lam_r = cfg.lambda_r if lam_r is None else lam_r
    set_seed(seed)
    model = LatentDynamicsModel(DX, N_OUT, encoder=spec["encoder"],
                                transition=spec["transition"], cfg=cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    train_loader = make_loader(SPLIT_IDX["train"], shuffle=True, seed=seed)

    best_val, best_epoch = float("inf"), 0
    best_state = copy.deepcopy(model.state_dict())
    bad, hist = 0, []
    bar = tqdm(range(1, cfg.epochs + 1), leave=False, disable=not verbose,
               desc=f"{spec['encoder']}/{spec['transition']} ld={lam_d:.0e} ls={lam_s:.0e}")
    for epoch in bar:
        model.train()
        tr_loss, nb = 0.0, 0
        for batch in train_loader:
            batch = [b.to(DEVICE) for b in batch]
            opt.zero_grad(set_to_none=True)
            loss, _ = batch_loss(model, batch, lam_d, lam_s, lam_r, cfg.detach_next)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            if cfg.prox_l1 and model.is_sparse:
                # proximal operator of lam_s * ||.||_1: soft-threshold Xi.
                # Without this, Adam+l1 shrinks but never produces exact zeros.
                with torch.no_grad():
                    thr = cfg.lr * lam_s
                    xi = model.Xi.data
                    model.Xi.data = torch.sign(xi) * torch.clamp(xi.abs() - thr,
                                                                min=0.0)
            tr_loss += float(loss.detach())
            nb += 1
        val_mse = mse_of(model, VAL_LOADER)
        hist.append(dict(epoch=epoch, train_loss=tr_loss / max(nb, 1), val_mse=val_mse))
        if verbose:
            bar.set_postfix(train=f"{tr_loss / max(nb, 1):.5f}", val=f"{val_mse:.6f}")
        if val_mse < best_val:
            best_val, best_epoch, bad = val_mse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"  early stop @ epoch {epoch} (best {best_epoch})")
                break
    model.load_state_dict(best_state)
    return model, dict(history=hist, best_epoch=best_epoch, best_val_mse=best_val)


# ═══════════════════════════════════════════════════════════════════════════
# EXTRAS: (1) paired block bootstrap, (2) dynamics off at inference,
#         (3) identity vs learned latent error, (4) sparsity-MSE curve
#         + report-ready figures.  One consistent convention: per-seed metrics.
# ═══════════════════════════════════════════════════════════════════════════
import os
OUT = Path(os.environ.get("EXTRAS_OUT", "/content/extras_out"))
OUT.mkdir(parents=True, exist_ok=True)

# lambdas selected on validation in the h=1 run
LAMBDAS_SEL = {
    "GRU":               dict(lambda_d=0.0,  lambda_s=0.0),
    "GRU+MLP":           dict(lambda_d=1e-2, lambda_s=0.0),
    "GRU+SINDy":         dict(lambda_d=1e-2, lambda_s=1e-2),
    "GRU+Fourier":       dict(lambda_d=1e-2, lambda_s=1e-2),
    "GRU+ODE":           dict(lambda_d=1e-4, lambda_s=0.0),
    "Transformer":       dict(lambda_d=0.0,  lambda_s=0.0),
    "Transformer+SINDy": dict(lambda_d=1e-2, lambda_s=1e-2),
}
TRAIN_LOADER = make_loader(SPLIT_IDX["train"])
VAL_TRUE = Y_win[SPLIT_IDX["val"]].astype(np.float64)
TEST_TRUE = Y_win[SPLIT_IDX["test"]].astype(np.float64)
TEST_BASE = BASE_win[SPLIT_IDX["test"]].astype(np.float64)


def pearson(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    a = a - a.mean(); b = b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def shrink_mse(pred, true, base, alpha):
    return float(np.mean(((base + alpha * (pred - base)) - true) ** 2))


# ---- train every model for every seed, keep predictions ------------------
RUNS = []
t0 = time.time()
for label in MODELS:
    lam = LAMBDAS_SEL[label]
    for seed in CFG.seeds:
        model, info = fit_model(MODEL_SPECS[label], lam["lambda_d"], lam["lambda_s"],
                                CFG.lambda_r, seed)
        pv, tv, iv = predict(model, VAL_LOADER)
        pt, tt, it = predict(model, TEST_LOADER)
        ptr, ttr, _ = predict(model, TRAIN_LOADER)
        RUNS.append(dict(model=label, seed=seed, lam=lam, net=model, info=info,
                         val=pv, test=pt, train=ptr, ttrue=ttr))
        print(f"{label:19s} seed={seed} | val {info['best_val_mse']*1e4:.4f} | "
              f"test {np.mean((pt-tt)**2)*1e4:.4f}")
print(f"trained {len(RUNS)} runs in {(time.time()-t0)/60:.1f} min")


def per_seed(label, which="test"):
    return [r[which] for r in RUNS if r["model"] == label]


def mean_pred(label, which="test"):
    return np.mean(per_seed(label, which), axis=0)


# ═══════════════════════════════════════════════════════════════════════════
# (A) headline table, ONE convention: metric per seed -> mean +- sd
# ═══════════════════════════════════════════════════════════════════════════
base_mse = float(np.mean((TEST_BASE - TEST_TRUE) ** 2))
ALPHAS = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5, 0.75, 1.0, 1.25, 1.5])

rows = []
for label in MODELS:
    mses, icv, gains, astars = [], [], [], []
    for r in [x for x in RUNS if x["model"] == label]:
        mses.append(float(np.mean((r["test"] - TEST_TRUE) ** 2)))
        icv.append(pearson(r["test"], TEST_TRUE))
        pv = r["val"]
        curve = [shrink_mse(pv, VAL_TRUE, BASE_win[SPLIT_IDX["val"]], a) for a in ALPHAS]
        a_star = float(ALPHAS[int(np.argmin(curve))])
        astars.append(a_star)
        gains.append(100.0 * (1 - shrink_mse(r["test"], TEST_TRUE, TEST_BASE, a_star) / base_mse))
    rows.append(dict(model=label,
                     test_mse=np.mean(mses) * 1e4, test_mse_sd=np.std(mses) * 1e4,
                     r2_test=1 - np.mean(mses) / base_mse,
                     ic=np.mean(icv), ic_sd=np.std(icv),
                     alpha_star=np.mean(astars), gain_pct=np.mean(gains),
                     gain_sd=np.std(gains)))
HEAD = pd.DataFrame(rows).set_index("model")
# amplitude = E[yhat^2] / E[y^2], computed per seed like the MSE it explains
# (a seed-averaged forecast is a small ensemble with a smaller amplitude)
HEAD["amplitude"] = [float(np.mean([np.mean(p ** 2) for p in per_seed(m)])
                           / np.mean(TEST_TRUE ** 2))
                     for m in HEAD.index]
print(f"\nbaseline test MSE = {base_mse*1e4:.4f} (x1e4)\n")
print(HEAD.round(4).to_string())
HEAD.to_csv(OUT / "headline_per_seed.csv")

# ═══════════════════════════════════════════════════════════════════════════
# (B) item 1: paired block bootstrap of the squared-error difference vs GRU
# ═══════════════════════════════════════════════════════════════════════════
def block_bootstrap_idx(n, block=20, B=2000, rng=None):
    rng = np.random.default_rng(0) if rng is None else rng
    nb_blocks = int(np.ceil(n / block))
    out = []
    for _ in range(B):
        starts = rng.integers(0, nb_blocks, nb_blocks) * block
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts])
        out.append(idx)
    return out


BOOT_IDX = block_bootstrap_idx(len(TEST_TRUE), block=20, B=2000)

def paired_diff(p1, p2):
    """mean squared error of p1 minus that of p2, with a block-bootstrap CI."""
    sq = (p1 - TEST_TRUE) ** 2 - (p2 - TEST_TRUE) ** 2
    point = float(sq.mean())
    draws = np.array([sq[ii].mean() for ii in BOOT_IDX])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    p_two = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
    return point, float(lo), float(hi), float(min(p_two, 1.0))


GRU_TEST = mean_pred("GRU")
boot_rows = []
for label in MODELS:
    if label == "GRU":
        continue
    point, lo, hi, pv = paired_diff(mean_pred(label), GRU_TEST)
    boot_rows.append(dict(comparison=f"{label} - GRU", d_mse=point * 1e4,
                          lo=lo * 1e4, hi=hi * 1e4, p=pv,
                          significant="yes" if (lo > 0 or hi < 0) else "no"))
BOOT = pd.DataFrame(boot_rows).set_index("comparison")
print(f"\n--- item 1: paired block bootstrap (20-day blocks, B=2000), x1e4 ---")
print(BOOT.round(4).to_string())
BOOT.to_csv(OUT / "paired_bootstrap.csv")

# ═══════════════════════════════════════════════════════════════════════════
# (C) item 2: switch the transition off at inference
# ═══════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def latent_stats(model, loader):
    """mean ||zhat - z||^2 and mean ||z_next - z||^2 (identity reference)."""
    model.eval()
    inc, id_err, learned = [], [], []
    for x, _y, x_next, hn, _i in loader:
        x, x_next, hn = x.to(DEVICE), x_next.to(DEVICE), hn.to(DEVICE)
        out = model(x)
        zn = model.encode(x_next)
        inc.append((out["z_hat"] - out["z"]).pow(2).sum(1)[hn].cpu())
        id_err.append((zn - out["z"]).pow(2).sum(1)[hn].cpu())
        learned.append((zn - out["z_hat"]).pow(2).sum(1)[hn].cpu())
    return (float(torch.cat(inc).mean()), float(torch.cat(id_err).mean()),
            float(torch.cat(learned).mean()))


dyn_rows = []
for label in MODELS:
    if not MODEL_SPECS[label]["transition"] != "direct":
        continue
    r0 = [x for x in RUNS if x["model"] == label][0]
    net = r0["net"]
    p_on = r0["test"]
    inc, id_err, learned_err = latent_stats(net, TEST_LOADER)
    saved = net.transition
    net.transition = torch.nn.Identity()             # dynamics off at inference
    p_off, _t, _i = predict(net, TEST_LOADER)
    net.transition = saved                           # restore
    point, lo, hi, pv = paired_diff(p_off, p_on)
    flip = float(np.mean(np.sign(p_on.ravel()) != np.sign(p_off.ravel())))
    dyn_rows.append(dict(model=label,
                         mse_on=np.mean((p_on - TEST_TRUE) ** 2) * 1e4,
                         mse_off=np.mean((p_off - TEST_TRUE) ** 2) * 1e4,
                         d_mse=point * 1e4, lo=lo * 1e4, hi=hi * 1e4, p=pv,
                         sign_flip_pct=100 * flip,
                         latent_increment=inc, latent_err_identity=id_err,
                         latent_err_learned=learned_err))
DYN = pd.DataFrame(dyn_rows).set_index("model")
print("\n--- item 2: dynamics switched off at inference (seed 0) ---")
print(DYN.round(5).to_string())
DYN.to_csv(OUT / "dynamics_off.csv")

# ═══════════════════════════════════════════════════════════════════════════
# (D) item 4 (extra): sparsity-MSE curve with and without the proximal map
# ═══════════════════════════════════════════════════════════════════════════
def fit_prox(lam_d, lam_s, seed, prox, epochs=80, patience=12):
    set_seed(seed)
    model = LatentDynamicsModel(DX, N_OUT, encoder="gru", transition="poly",
                                cfg=CFG).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr, weight_decay=CFG.weight_decay)
    loader = make_loader(SPLIT_IDX["train"], shuffle=True, seed=seed)
    best, best_state, bad, be = float("inf"), None, 0, 0
    for ep in range(1, epochs + 1):
        model.train()
        for batch in loader:
            batch = [b.to(DEVICE) for b in batch]
            opt.zero_grad(set_to_none=True)
            loss, _ = batch_loss(model, batch, lam_d, lam_s, CFG.lambda_r, True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
            opt.step()
            if prox:
                with torch.no_grad():
                    xi = model.Xi.data
                    model.Xi.data = torch.sign(xi) * torch.clamp(
                        xi.abs() - CFG.lr * lam_s, min=0.0)
        v = mse_of(model, VAL_LOADER)
        if v < best - 1e-12:
            best, be, bad = v, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


sp_rows = []
for lam_s in (1e-2, 3e-2, 1e-1, 3e-1, 1e0, 1e1):
    for prox in (False, True):
        m, vm = fit_prox(1e-2, lam_s, 0, prox)
        Xi = m.Xi.detach().cpu().numpy()
        pt, tt, _ = predict(m, TEST_LOADER)
        sp_rows.append(dict(lambda_s=lam_s, prox=prox, zeros=int((Xi == 0).sum()),
                            entries=int(Xi.size), val_mse=vm * 1e4,
                            test_mse=float(np.mean((pt - tt) ** 2)) * 1e4,
                            ic=pearson(pt, TEST_TRUE)))
SP = pd.DataFrame(sp_rows)
print("\n--- item 4: sparsity vs error (GRU+SINDy, 1-day, seed 0) ---")
print(SP.round(4).to_string(index=False))
SP.to_csv(OUT / "sparsity_curve.csv", index=False)

# ═══════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════
plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 160})

# fig 1: amplitude vs relative MSE (why the MSE ranking looks the way it does)
fig, ax = plt.subplots(figsize=(4.6, 3.2))
amp = HEAD["amplitude"].values
rel = HEAD["test_mse"].values / (base_mse * 1e4)
for m, x, y in zip(HEAD.index, amp, rel):
    ax.scatter(x, y, color=COLORS[m], s=28)
    ax.annotate(m, (x, y), fontsize=6, xytext=(3, 3), textcoords="offset points")
xs = np.linspace(0, max(amp) * 1.15, 50)
ax.plot(xs, 1 + xs, "k--", lw=0.8, label="MSE/base = 1 + amplitude")
ax.axhline(1.0, color="gray", lw=0.8, ls=":")
ax.set_xlabel(r"forecast amplitude  $\mathrm{E}[\hat y^2]/\mathrm{E}[y^2]$")
ax.set_ylabel("test MSE / baseline MSE")
ax.set_title("Extra error is the forecast's own amplitude")
ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "fig1_amplitude_vs_mse.png"); plt.show()

# fig 2: paired block bootstrap of dMSE vs GRU
fig, ax = plt.subplots(figsize=(4.8, 2.8))
y = np.arange(len(BOOT))
ax.errorbar(BOOT["d_mse"], y,
            xerr=[BOOT["d_mse"] - BOOT["lo"], BOOT["hi"] - BOOT["d_mse"]],
            fmt="o", ms=4, lw=1, color="#333333", ecolor="#888888", capsize=2)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(y, BOOT.index, fontsize=6)
ax.set_xlabel("$\\Delta$MSE vs GRU  (x$10^4$; >0 = worse than GRU)")
ax.set_title("Paired block bootstrap, 95% CI (test)")
fig.tight_layout(); fig.savefig(OUT / "fig2_paired_bootstrap.png"); plt.show()

# fig 3: IC with CI
fig, ax = plt.subplots(figsize=(4.8, 2.8))
ordered = HEAD.sort_values("ic")
yy = np.arange(len(ordered))
ax.errorbar(ordered["ic"], yy, xerr=ordered["ic_sd"], fmt="o", ms=4,
            color="#1f77b4", ecolor="#9ecae1", capsize=2)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy, ordered.index, fontsize=6)
ax.set_xlabel("IC (Pearson, test; ± 1 sd over seeds)")
ax.set_title("Information content is small but nonzero for GRU family")
fig.tight_layout(); fig.savefig(OUT / "fig3_ic.png"); plt.show()

# fig 4: dynamics on/off
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8))
ax = axes[0]
yy = np.arange(len(DYN))
ax.errorbar(DYN["d_mse"], yy,
            xerr=[DYN["d_mse"] - DYN["lo"], DYN["hi"] - DYN["d_mse"]],
            fmt="o", ms=4, color="#d62728", ecolor="#f4a3a3", capsize=2)
ax.axvline(0, color="k", lw=0.8)
ax.set_yticks(yy, DYN.index, fontsize=6)
ax.set_xlabel("$\\Delta$MSE  (identity − learned, x$10^4$)")
ax.set_title("Turning the dynamics OFF at inference")
ax = axes[1]
w = 0.38
ax.bar(yy - w / 2, DYN["latent_err_identity"], w, label="identity", color="#bcbd22")
ax.bar(yy + w / 2, DYN["latent_err_learned"], w, label="learned", color="#17becf")
ax.set_yscale("log")
ax.set_xticks(yy, DYN.index, rotation=20, ha="right", fontsize=6)
ax.set_ylabel("one-step latent error")
ax.set_title("Identity vs learned transition")
ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "fig4_dynamics_off.png"); plt.show()

# fig 5: sparsity vs error
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for prox, style, lab in ((False, "o--", "Adam + l1 (shrink only)"),
                         (True, "o-", "proximal soft-threshold")):
    sub = SP[SP.prox == prox]
    ax.plot(sub["zeros"], sub["test_mse"], style, ms=4, lw=1, label=lab)
    for _, rr in sub.iterrows():
        ax.annotate(f"{rr.lambda_s:g}", (rr.zeros, rr.test_mse), fontsize=5,
                    xytext=(2, 2), textcoords="offset points")
ax.axhline(base_mse * 1e4, color="gray", ls=":", lw=0.9, label="zero-return baseline")
ax.set_xlabel("exactly-zero coefficients (of 60)")
ax.set_ylabel("test MSE x$10^4$")
ax.set_title("Sparsity–error trade-off (GRU+SINDy)")
ax.legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(OUT / "fig5_sparsity_curve.png"); plt.show()

np.savez(OUT / "preds.npz", y_test=TEST_TRUE, base_test=TEST_BASE,
         **{f"{m}": mean_pred(m) for m in MODELS})
print("\nsaved:", sorted(p.name for p in OUT.iterdir()))
