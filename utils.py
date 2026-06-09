"""
utils.py  --  Shared utilities for the RAFA federated energy forecasting project.

Consolidates duplicated patterns used across baselines.py, rafa.py, and
ablation.py: client data loading, data-fraction computation, per-client
evaluation with macro-averaging, weighted model aggregation, and common
logging helpers.
"""

import copy
import time
from pathlib import Path

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Paths (relative to this file so the repo works on any machine)
# ---------------------------------------------------------------------------
DATA_DIR    = Path(__file__).resolve().parent / "data" / "entsoe_clients" / "parquet"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLIENTS = ["NL", "DE_LU", "FR", "ES", "PT", "BE", "AT", "PL"]

# Hyperparameters (defaults)
WINDOW     = 48    # look-back window in hours
HORIZON    = 1     # forecast horizon (1-step ahead)
BATCH_SIZE = 256
HIDDEN     = 128
DROPOUT    = 0.1
SEED       = 42


# ---------------------------------------------------------------------------
# Client data loading
# ---------------------------------------------------------------------------

def load_client_data(build_loaders_fn, clients=CLIENTS, data_dir=DATA_DIR):
    """
    Load parquet data for all clients and build DataLoaders.

    Parameters
    ----------
    build_loaders_fn : callable
        Function that takes a DataFrame and returns
        (train_ldr, val_ldr, test_ldr, mu, sigma, n_train).
    clients : list[str]
        Client identifiers (bidding zone codes).
    data_dir : Path
        Directory containing ``<name>_load.parquet`` files.

    Returns
    -------
    dict[str, tuple]
        Mapping from client name to the loader tuple.
    """
    import pandas as pd

    client_data = {}
    for name in clients:
        df = pd.read_parquet(data_dir / f"{name}_load.parquet")
        client_data[name] = build_loaders_fn(df)
    return client_data


def compute_data_fractions(client_data, clients=CLIENTS):
    """
    Compute per-client data fractions (proportion of total training samples).

    Parameters
    ----------
    client_data : dict[str, tuple]
        Output of :func:`load_client_data`; element [5] is n_train.
    clients : list[str]
        Client identifiers.

    Returns
    -------
    dict[str, float]
        Fractions summing to 1.
    """
    total_n = sum(client_data[c][5] for c in clients)
    return {c: client_data[c][5] / total_n for c in clients}


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_all_clients(model_or_models, client_data, evaluate_fn,
                         clients=CLIENTS, device="cpu"):
    """
    Evaluate one global model (or a dict of per-client models) on all clients
    and compute macro-averaged metrics.

    Parameters
    ----------
    model_or_models : nn.Module or dict[str, nn.Module]
        A single model evaluated on every client, **or** a dict mapping
        client names to their individual models.
    client_data : dict[str, tuple]
        Output of :func:`load_client_data`.
    evaluate_fn : callable
        ``evaluate(model, loader, mu, sigma, device) -> (mae, rmse)``.
    clients : list[str]
        Client identifiers.
    device : str
        Torch device string.

    Returns
    -------
    dict[str, float]
        Row fragment with ``{name}_val_mae``, ``{name}_test_mae``, …,
        ``avg_val_mae``, ``avg_test_mae``, ``avg_val_rmse``, ``avg_test_rmse``.
    """
    row = {}
    for name in clients:
        _, val_ldr, test_ldr, mu_s, sig_s, _ = client_data[name]
        model = model_or_models[name] if isinstance(model_or_models, dict) else model_or_models
        val_mae, val_rmse   = evaluate_fn(model, val_ldr,  mu_s, sig_s, device)
        test_mae, test_rmse = evaluate_fn(model, test_ldr, mu_s, sig_s, device)
        row[f"{name}_val_mae"]   = round(val_mae,  2)
        row[f"{name}_val_rmse"]  = round(val_rmse, 2)
        row[f"{name}_test_mae"]  = round(test_mae,  2)
        row[f"{name}_test_rmse"] = round(test_rmse, 2)

    row["avg_val_mae"]   = round(np.mean([row[f"{c}_val_mae"]   for c in clients]), 2)
    row["avg_test_mae"]  = round(np.mean([row[f"{c}_test_mae"]  for c in clients]), 2)
    row["avg_val_rmse"]  = round(np.mean([row[f"{c}_val_rmse"]  for c in clients]), 2)
    row["avg_test_rmse"] = round(np.mean([row[f"{c}_test_rmse"] for c in clients]), 2)
    return row


# ---------------------------------------------------------------------------
# Federated aggregation
# ---------------------------------------------------------------------------

def federated_aggregate(global_model, local_models, weights):
    """
    Weighted average of local model parameters into the global model (in-place).

    Parameters
    ----------
    global_model : nn.Module
        Model whose state dict is overwritten with the weighted average.
    local_models : list[tuple[str, nn.Module]] or dict[str, nn.Module]
        Either a list of ``(name, model)`` pairs **or** a dict mapping
        client names to models.
    weights : dict[str, float]
        Per-client aggregation weights (must sum to 1).

    Returns
    -------
    nn.Module
        The same ``global_model`` reference, with updated weights.
    """
    if isinstance(local_models, dict):
        items = list(local_models.items())
    else:
        items = list(local_models)

    with torch.no_grad():
        new_state = copy.deepcopy(global_model.state_dict())
        for key in new_state:
            new_state[key] = sum(
                weights[name] * lm.state_dict()[key].float()
                for name, lm in items
            )
        global_model.load_state_dict(new_state)
    return global_model


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def print_run_header(algo_name, **kwargs):
    """Print a standardised run header."""
    params = "  ".join(f"{k}={v}" for k, v in kwargs.items())
    print(f"\n{'=' * 60}")
    print(f"{algo_name}  |  {params}")
    print(f"{'=' * 60}")


def log_eval_round(label, round_num, row):
    """Print a standardised evaluation-round log line."""
    print(
        f"  {label} {round_num:3d} | "
        f"avg val MAE={row['avg_val_mae']:7.1f} MW | "
        f"avg test MAE={row['avg_test_mae']:7.1f} MW | "
        f"{row['elapsed_s']}s"
    )
