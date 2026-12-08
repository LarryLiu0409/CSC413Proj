"""Execute latent_dynamics_gru_sindy.ipynb headlessly and export per-day predictions.

Appends one cell that writes results/preds/<model>_seed<k>_<split>.csv with columns
  src_date, tgt_date, stress, pred_<TICKER>..., true_<TICKER>...
so that scripts/evaluate.py can do regime-stratified evaluation without retraining.

Usage: python scripts/run_notebook.py [--quick] [--set key=value ...]
       (--set overrides fields of the notebook's CFG, e.g. --set poly_order=2)
Runs on CPU (the model has ~17k parameters), so it does not need the GPU scheduler.
"""
import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "latent_dynamics_gru_sindy.ipynb"

EXPORT_CELL = r'''
PRED_DIR = RES_DIR / "preds"
PRED_DIR.mkdir(parents=True, exist_ok=True)
for r in RUNS:
    for which in ("val", "test"):
        p, t, idx = pred_of(r, which)
        df = pd.DataFrame({"src_date": SRC_DATE[idx], "tgt_date": TGT_DATE[idx],
                           "stress": REGIME_STRESS[idx].astype(int)})
        for j, tk in enumerate(TICKERS):
            df[f"pred_{tk}"] = p[:, j]
        for j, tk in enumerate(TICKERS):
            df[f"true_{tk}"] = t[:, j]
        name = r["model"].replace("+", "_")
        df.to_csv(PRED_DIR / f"{name}_seed{r['seed']}_{which}.csv", index=False)
# training-set target mean, for the historical-mean baseline
pd.Series(Y_win[SPLIT_IDX["train"]].mean(axis=0), index=TICKERS).to_csv(PRED_DIR / "train_mean.csv")
print("exported predictions to", PRED_DIR)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--set", nargs="*", default=[], help="CFG overrides key=value")
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()

    nb = nbformat.read(NB, as_version=4)
    overrides = [f"CFG.{kv.split('=', 1)[0]} = {kv.split('=', 1)[1]}" for kv in a.set]
    if a.quick:
        overrides.insert(0, "CFG.quick = True")
    if overrides:  # inject right after the `CFG = Config()` line of the config cell
        for c in nb.cells:
            if c.cell_type == "code" and "CFG = Config()" in c.source:
                c.source = c.source.replace("CFG = Config()",
                                            "CFG = Config()\n" + "\n".join(overrides), 1)
                break
    nb.cells.append(nbformat.v4.new_code_cell(EXPORT_CELL))

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MPLBACKEND"] = "Agg"
    NotebookClient(nb, timeout=a.timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(ROOT)}}).execute()
    out = ROOT / "results" / "executed_notebook.ipynb"
    out.parent.mkdir(exist_ok=True)
    nbformat.write(nb, out)
    print("done; executed copy at", out)


if __name__ == "__main__":
    sys.exit(main())
