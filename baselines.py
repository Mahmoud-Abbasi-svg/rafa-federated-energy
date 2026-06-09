"""
baselines.py  --  FedAvg and FedProx baselines for energy load forecasting.

Federation: 8 ENTSO-E bidding zones as clients.
Model: 2-layer MLP on sliding-window load + calendar features.
Splits: train 2019-2022, val 2023, test 2024.
Metrics: MAE, RMSE per client and global average.

Usage:
    python baselines.py --algo fedavg --rounds 100 --epochs 5
    python baselines.py --algo fedprox --rounds 100 --epochs 5 --mu 0.01
    python baselines.py --algo local   --rounds 100 --epochs 5
"""

import argparse
import copy
import os
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Suppress only noisy third-party warnings (e.g. torch FutureWarnings);
# keep UserWarning and above visible so numerical or data issues surface.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths  (relative to this file so the repo works on any machine)
# ---------------------------------------------------------------------------
DATA_DIR    = Path(__file__).resolve().parent / "data" / "entsoe_clients" / "parquet"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CLIENTS = ["NL", "DE_LU", "FR", "ES", "PT", "BE", "AT", "PL"]

# ---------------------------------------------------------------------------
# Hyperparameters (defaults)
# ---------------------------------------------------------------------------
WINDOW     = 48    # look-back window in hours
HORIZON    = 1     # forecast horizon (1-step ahead)
BATCH_SIZE = 256
HIDDEN     = 128
DROPOUT    = 0.1
SEED       = 42

TRAIN_END  = pd.Timestamp("2022-12-31 23:59", tz="UTC")
VAL_END    = pd.Timestamp("2023-12-31 23:59", tz="UTC")
# test: 2024

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def make_features(df: pd.DataFrame, window: int = WINDOW,
                  mu: float = None, sigma: float = None) -> tuple:
    """
    Build (X, y) arrays from a univariate load series.
    Features per sample:
      - window lagged load values (normalised)
      - hour-of-day sin/cos  (2)
      - day-of-week sin/cos  (2)
      - month sin/cos        (2)
    If mu/sigma are provided (from training split) they are reused;
    otherwise computed from df.
    Returns X [N, window+6], y [N], scaler params (mean, std).
    """
    # fill any residual NaN (forward-fill then back-fill) before building features
    series = df["load_MW"].ffill().bfill().values.astype(np.float32)
    # normalise -- reuse training stats when provided
    if mu is None or sigma is None:
        mu, sigma = float(series.mean()), float(series.std())
    series_norm = (series - mu) / (sigma + 1e-8)

    # calendar features from index
    idx = df.index
    hour    = idx.hour.values
    dow     = idx.dayofweek.values
    month   = idx.month.values

    h_sin   = np.sin(2 * np.pi * hour  / 24).astype(np.float32)
    h_cos   = np.cos(2 * np.pi * hour  / 24).astype(np.float32)
    d_sin   = np.sin(2 * np.pi * dow   / 7 ).astype(np.float32)
    d_cos   = np.cos(2 * np.pi * dow   / 7 ).astype(np.float32)
    m_sin   = np.sin(2 * np.pi * month / 12).astype(np.float32)
    m_cos   = np.cos(2 * np.pi * month / 12).astype(np.float32)

    cal = np.stack([h_sin, h_cos, d_sin, d_cos, m_sin, m_cos], axis=1)  # [T, 6]

    Xs, ys = [], []
    T = len(series_norm)
    for t in range(window, T - HORIZON + 1):
        lag_feats = series_norm[t - window: t]          # [window]
        cal_feats = cal[t]                               # [6]
        x = np.concatenate([lag_feats, cal_feats])       # [window+6]
        y = series_norm[t + HORIZON - 1]
        Xs.append(x)
        ys.append(y)

    X = np.stack(Xs, axis=0)   # [N, window+6]
    y = np.array(ys, dtype=np.float32)
    return X, y, mu, sigma


def split_by_date(df: pd.DataFrame):
    """Return train / val / test DataFrames by date."""
    df = df.copy()
    df.index = df.index.tz_convert("UTC")
    train = df.loc[:TRAIN_END]
    val   = df.loc[TRAIN_END:VAL_END].iloc[1:]
    test  = df.loc[VAL_END:].iloc[1:]
    return train, val, test


def build_loaders(df: pd.DataFrame, window: int = WINDOW):
    """Build DataLoaders for train/val/test splits."""
    if df.empty:
        raise ValueError("Cannot build loaders from an empty DataFrame.")
    if "load_MW" not in df.columns:
        raise ValueError(
            f"DataFrame must contain a 'load_MW' column. "
            f"Found columns: {list(df.columns)}"
        )
    train_df, val_df, test_df = split_by_date(df)

    X_tr, y_tr, mu, sigma = make_features(train_df, window)
    # reuse training scaler so val/test targets are in the same space
    X_va, y_va, _, _       = make_features(val_df,   window, mu, sigma)
    X_te, y_te, _, _       = make_features(test_df,  window, mu, sigma)

    def to_loader(X, y, shuffle=False):
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, drop_last=False)

    return (
        to_loader(X_tr, y_tr, shuffle=True),
        to_loader(X_va, y_va),
        to_loader(X_te, y_te),
        mu, sigma,
        len(X_tr),
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ForecastMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN, dropout: float = DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Local training helpers
# ---------------------------------------------------------------------------

def local_train_fedavg(model, loader, epochs, lr=1e-3, device="cpu"):
    """Standard local SGD (used by FedAvg)."""
    model = model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
    return model


def local_train_fedprox(model, global_model, loader, epochs, lr=1e-3, mu=0.01, device="cpu"):
    """Local SGD with FedProx proximal term mu/2 * ||w - w_global||^2."""
    model = model.to(device).train()
    global_model = global_model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            task_loss = criterion(model(xb), yb)
            # proximal term
            prox = 0.0
            for w, w_g in zip(model.parameters(), global_model.parameters()):
                prox += ((w - w_g.detach()) ** 2).sum()
            loss = task_loss + (mu / 2.0) * prox
            loss.backward()
            opt.step()
    return model


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, loader, mu_scale, sigma_scale, device="cpu"):
    """Return MAE and RMSE in original MW scale."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            p = model(xb).cpu().numpy()
            preds.append(p)
            targets.append(yb.numpy())
    preds   = np.concatenate(preds)   * sigma_scale + mu_scale
    targets = np.concatenate(targets) * sigma_scale + mu_scale
    mae  = np.mean(np.abs(preds - targets))
    rmse = np.sqrt(np.mean((preds - targets) ** 2))
    return float(mae), float(rmse)


# ---------------------------------------------------------------------------
# FedAvg
# ---------------------------------------------------------------------------

def run_fedavg(rounds, epochs, lr=1e-3, device="cpu"):
    print(f"\n{'='*60}")
    print(f"FedAvg  |  rounds={rounds}  epochs={epochs}  lr={lr}")
    print(f"{'='*60}")

    # load data
    client_data = {}
    in_dim = WINDOW + 6
    for name in CLIENTS:
        parquet_path = DATA_DIR / f"{name}_load.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {parquet_path}\n"
                f"Run 'python download_data.py --api_key YOUR_TOKEN' first."
            )
        df = pd.read_parquet(parquet_path)
        loaders = build_loaders(df)
        client_data[name] = loaders   # (train_ldr, val_ldr, test_ldr, mu, sigma, n_train)

    # global model
    global_model = ForecastMLP(in_dim).to(device)

    # data fractions
    total_n = sum(client_data[c][5] for c in CLIENTS)
    p = {c: client_data[c][5] / total_n for c in CLIENTS}

    records = []
    t0 = time.time()

    for r in range(1, rounds + 1):
        local_models = []
        for name in CLIENTS:
            lm = copy.deepcopy(global_model)
            lm = local_train_fedavg(lm, client_data[name][0], epochs, lr, device)
            local_models.append((name, lm))

        # weighted average
        with torch.no_grad():
            new_state = copy.deepcopy(global_model.state_dict())
            for key in new_state:
                new_state[key] = sum(
                    p[name] * lm.state_dict()[key].float()
                    for name, lm in local_models
                )
            global_model.load_state_dict(new_state)

        # evaluate every 10 rounds
        if r % 10 == 0 or r == rounds:
            row = {"round": r, "algo": "fedavg", "elapsed_s": round(time.time() - t0, 1)}
            for name in CLIENTS:
                _, val_ldr, test_ldr, mu_s, sig_s, _ = client_data[name]
                val_mae, val_rmse   = evaluate(global_model, val_ldr,  mu_s, sig_s, device)
                test_mae, test_rmse = evaluate(global_model, test_ldr, mu_s, sig_s, device)
                row[f"{name}_val_mae"]    = round(val_mae,  2)
                row[f"{name}_val_rmse"]   = round(val_rmse, 2)
                row[f"{name}_test_mae"]   = round(test_mae,  2)
                row[f"{name}_test_rmse"]  = round(test_rmse, 2)
            # macro-average across clients
            row["avg_val_mae"]   = round(np.mean([row[f"{c}_val_mae"]   for c in CLIENTS]), 2)
            row["avg_test_mae"]  = round(np.mean([row[f"{c}_test_mae"]  for c in CLIENTS]), 2)
            row["avg_val_rmse"]  = round(np.mean([row[f"{c}_val_rmse"]  for c in CLIENTS]), 2)
            row["avg_test_rmse"] = round(np.mean([row[f"{c}_test_rmse"] for c in CLIENTS]), 2)
            records.append(row)
            print(f"  Round {r:3d} | avg val MAE={row['avg_val_mae']:7.1f} MW | "
                  f"avg test MAE={row['avg_test_mae']:7.1f} MW | {row['elapsed_s']}s")

    return global_model, pd.DataFrame(records)


# ---------------------------------------------------------------------------
# FedProx
# ---------------------------------------------------------------------------

def run_fedprox(rounds, epochs, mu=0.01, lr=1e-3, device="cpu"):
    print(f"\n{'='*60}")
    print(f"FedProx  |  rounds={rounds}  epochs={epochs}  mu={mu}  lr={lr}")
    print(f"{'='*60}")

    client_data = {}
    in_dim = WINDOW + 6
    for name in CLIENTS:
        parquet_path = DATA_DIR / f"{name}_load.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {parquet_path}\n"
                f"Run 'python download_data.py --api_key YOUR_TOKEN' first."
            )
        df = pd.read_parquet(parquet_path)
        loaders = build_loaders(df)
        client_data[name] = loaders

    global_model = ForecastMLP(in_dim).to(device)
    total_n = sum(client_data[c][5] for c in CLIENTS)
    p = {c: client_data[c][5] / total_n for c in CLIENTS}

    records = []
    t0 = time.time()

    for r in range(1, rounds + 1):
        local_models = []
        for name in CLIENTS:
            lm = copy.deepcopy(global_model)
            lm = local_train_fedprox(lm, global_model, client_data[name][0], epochs, lr, mu, device)
            local_models.append((name, lm))

        with torch.no_grad():
            new_state = copy.deepcopy(global_model.state_dict())
            for key in new_state:
                new_state[key] = sum(
                    p[name] * lm.state_dict()[key].float()
                    for name, lm in local_models
                )
            global_model.load_state_dict(new_state)

        if r % 10 == 0 or r == rounds:
            row = {"round": r, "algo": f"fedprox_mu{mu}", "elapsed_s": round(time.time() - t0, 1)}
            for name in CLIENTS:
                _, val_ldr, test_ldr, mu_s, sig_s, _ = client_data[name]
                val_mae, val_rmse   = evaluate(global_model, val_ldr,  mu_s, sig_s, device)
                test_mae, test_rmse = evaluate(global_model, test_ldr, mu_s, sig_s, device)
                row[f"{name}_val_mae"]   = round(val_mae,  2)
                row[f"{name}_val_rmse"]  = round(val_rmse, 2)
                row[f"{name}_test_mae"]  = round(test_mae,  2)
                row[f"{name}_test_rmse"] = round(test_rmse, 2)
            row["avg_val_mae"]   = round(np.mean([row[f"{c}_val_mae"]   for c in CLIENTS]), 2)
            row["avg_test_mae"]  = round(np.mean([row[f"{c}_test_mae"]  for c in CLIENTS]), 2)
            row["avg_val_rmse"]  = round(np.mean([row[f"{c}_val_rmse"]  for c in CLIENTS]), 2)
            row["avg_test_rmse"] = round(np.mean([row[f"{c}_test_rmse"] for c in CLIENTS]), 2)
            records.append(row)
            print(f"  Round {r:3d} | avg val MAE={row['avg_val_mae']:7.1f} MW | "
                  f"avg test MAE={row['avg_test_mae']:7.1f} MW | {row['elapsed_s']}s")

    return global_model, pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Local-only baseline (no federation)
# ---------------------------------------------------------------------------

def run_local(rounds, epochs, lr=1e-3, device="cpu"):
    """Each client trains independently for rounds*epochs epochs."""
    print(f"\n{'='*60}")
    print(f"Local    |  rounds={rounds}  epochs={epochs}  lr={lr}")
    print(f"{'='*60}")

    in_dim = WINDOW + 6
    records = []
    t0 = time.time()

    client_data = {}
    local_models = {}
    for name in CLIENTS:
        parquet_path = DATA_DIR / f"{name}_load.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {parquet_path}\n"
                f"Run 'python download_data.py --api_key YOUR_TOKEN' first."
            )
        df = pd.read_parquet(parquet_path)
        loaders = build_loaders(df)
        client_data[name] = loaders
        local_models[name] = ForecastMLP(in_dim).to(device)

    total_epochs = rounds * epochs
    eval_every = max(1, total_epochs // 10)

    for ep in range(1, total_epochs + 1):
        for name in CLIENTS:
            lm = local_models[name]
            local_models[name] = local_train_fedavg(lm, client_data[name][0], 1, lr, device)

        if ep % eval_every == 0 or ep == total_epochs:
            row = {"round": ep, "algo": "local", "elapsed_s": round(time.time() - t0, 1)}
            for name in CLIENTS:
                _, val_ldr, test_ldr, mu_s, sig_s, _ = client_data[name]
                val_mae, val_rmse   = evaluate(local_models[name], val_ldr,  mu_s, sig_s, device)
                test_mae, test_rmse = evaluate(local_models[name], test_ldr, mu_s, sig_s, device)
                row[f"{name}_val_mae"]   = round(val_mae,  2)
                row[f"{name}_val_rmse"]  = round(val_rmse, 2)
                row[f"{name}_test_mae"]  = round(test_mae,  2)
                row[f"{name}_test_rmse"] = round(test_rmse, 2)
            row["avg_val_mae"]   = round(np.mean([row[f"{c}_val_mae"]   for c in CLIENTS]), 2)
            row["avg_test_mae"]  = round(np.mean([row[f"{c}_test_mae"]  for c in CLIENTS]), 2)
            row["avg_val_rmse"]  = round(np.mean([row[f"{c}_val_rmse"]  for c in CLIENTS]), 2)
            row["avg_test_rmse"] = round(np.mean([row[f"{c}_test_rmse"] for c in CLIENTS]), 2)
            records.append(row)
            print(f"  Epoch  {ep:3d} | avg val MAE={row['avg_val_mae']:7.1f} MW | "
                  f"avg test MAE={row['avg_test_mae']:7.1f} MW | {row['elapsed_s']}s")

    return local_models, pd.DataFrame(records)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FL baselines for ENTSO-E energy forecasting")
    parser.add_argument("--algo",   choices=["fedavg", "fedprox", "local", "all"],
                        default="all", help="Algorithm to run")
    parser.add_argument("--rounds",  type=int,   default=50,   help="FL rounds (or epoch batches for local)")
    parser.add_argument("--epochs",  type=int,   default=5,    help="Local epochs per round")
    parser.add_argument("--lr",      type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--mu",      type=float, default=0.01, help="FedProx proximal coefficient")
    parser.add_argument("--device",  default="cpu",            help="torch device (cpu / cuda)")
    args = parser.parse_args()

    device = args.device
    all_dfs = []

    if args.algo in ("fedavg", "all"):
        _, df = run_fedavg(args.rounds, args.epochs, args.lr, device)
        all_dfs.append(df)
        out = RESULTS_DIR / "fedavg_results.csv"
        df.to_csv(out, index=False)
        print(f"  -> Saved {out}")

    if args.algo in ("fedprox", "all"):
        _, df = run_fedprox(args.rounds, args.epochs, args.mu, args.lr, device)
        all_dfs.append(df)
        out = RESULTS_DIR / f"fedprox_mu{args.mu}_results.csv"
        df.to_csv(out, index=False)
        print(f"  -> Saved {out}")

    if args.algo in ("local", "all"):
        _, df = run_local(args.rounds, args.epochs, args.lr, device)
        all_dfs.append(df)
        out = RESULTS_DIR / "local_results.csv"
        df.to_csv(out, index=False)
        print(f"  -> Saved {out}")

    if all_dfs:
        combined = pd.concat(all_dfs, ignore_index=True)
        out = RESULTS_DIR / "baselines_combined.csv"
        combined.to_csv(out, index=False)
        print(f"\nCombined results saved to {out}")

        # print final summary table
        final = combined.groupby("algo").last()[
            ["avg_val_mae", "avg_test_mae", "avg_val_rmse", "avg_test_rmse"]
        ]
        print("\n--- Final summary (last evaluation) ---")
        print(final.to_string())


if __name__ == "__main__":
    main()
