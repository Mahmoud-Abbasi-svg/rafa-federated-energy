"""
ablation.py  --  Ablation study for the RAFA paper

Runs every ablation variant defined below, saves per-variant CSVs, and
writes a consolidated results table to:
    results/ablation_summary.csv

Ablation groups (all other params held at defaults):
  A. Penalty sharpness   beta   ∈ {0.1, 0.5*, 1.0, 2.0}
  B. Projection dim      d      ∈ {64, 128, 256*, 512}
  C. Reference window    W      ∈ {5, 10*, 20, 40}
  D. Personalise epochs  E_p    ∈ {0, 1, 3, 5*, 10}
     (E_p = 0 is "no personalisation" ablation)

  * = default / reference setting

Usage:
    python ablation.py                         # run all groups
    python ablation.py --group A               # single group
    python ablation.py --group A --rounds 50   # fast sweep for debugging
    python ablation.py --dry_run               # print configs, do not train
"""

import argparse
import copy
import sys
import time
from pathlib import Path
from itertools import product

import numpy as np
import pandas as pd

# Shared paths / constants
sys.path.insert(0, str(Path(__file__).parent))
from baselines import CLIENTS, RESULTS_DIR, SEED
from rafa import run_rafa

import torch
import numpy as np
torch.manual_seed(SEED)
np.random.seed(SEED)

# ==================================================================
# Ablation grid definition
# ==================================================================

# Default RAFA hyper-parameters (must match rafa.py defaults)
DEFAULTS = dict(
    rounds            = 100,
    epochs            = 5,
    lr                = 1e-3,
    proj_dim          = 256,
    window            = 10,
    tau_alpha         = 0.05,
    beta              = 0.5,
    persist_q         = 3,
    reset_q           = 5,
    personalise_epochs= 5,
    device            = "cpu",
)

# Each group is a dict: {param_name: [list of values to sweep]}
ABLATION_GROUPS = {
    "A_beta":        {"beta":              [0.1, 0.5, 1.0, 2.0]},
    "B_proj_dim":    {"proj_dim":          [64, 128, 256, 512]},
    "C_window":      {"window":            [5, 10, 20, 40]},
    "D_pers_epochs": {"personalise_epochs":[0, 1, 3, 5, 10]},
}

# Short letter codes for the --group CLI flag
GROUP_ALIASES = {"A": "A_beta", "B": "B_proj_dim", "C": "C_window", "D": "D_pers_epochs"}


# ==================================================================
# Helpers
# ==================================================================

def variant_tag(overrides: dict) -> str:
    """Build a short string tag from the non-default overrides."""
    parts = []
    for k, v in overrides.items():
        short = {
            "beta": "b",
            "proj_dim": "d",
            "window": "W",
            "personalise_epochs": "Ep",
        }.get(k, k)
        parts.append(f"{short}{v}")
    return "_".join(parts)


def run_variant(overrides: dict, base_rounds: int) -> pd.DataFrame:
    """
    Run a single RAFA variant by merging overrides into DEFAULTS.

    Returns the results DataFrame (one row per eval round).
    """
    cfg = {**DEFAULTS, **overrides, "rounds": base_rounds}
    _, _, df, _ = run_rafa(**cfg)
    return df


def extract_final_row(df: pd.DataFrame) -> dict:
    """Return the last row of a results DataFrame as a plain dict."""
    return df.iloc[-1].to_dict()


def print_table(rows: list[dict], group_name: str):
    """Pretty-print a summary table for one ablation group."""
    if not rows:
        return
    sweep_key = list(rows[0]["overrides"].keys())[0]
    print(f"\n{'='*60}")
    print(f"  Ablation group: {group_name}  (sweep: {sweep_key})")
    print(f"{'='*60}")
    header = f"  {'Value':>8}  {'Avg Val MAE':>12}  {'Avg Test MAE':>13}  {'Elapsed':>9}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in rows:
        val   = r["overrides"][sweep_key]
        default_marker = " *" if val == DEFAULTS.get(sweep_key) else "  "
        print(
            f"  {str(val):>8}{default_marker}"
            f"  {r['avg_val_mae']:>10.1f} MW"
            f"  {r['avg_test_mae']:>11.1f} MW"
            f"  {r['elapsed_s']:>7.0f}s"
        )
    print()


# ==================================================================
# Main ablation runner
# ==================================================================

def run_ablation(group_keys: list[str], rounds: int, dry_run: bool):
    """
    Run the requested ablation groups and collect results.

    Parameters
    ----------
    group_keys : list of group names (e.g. ["A_beta", "B_proj_dim"])
    rounds     : number of FL rounds per variant
    dry_run    : if True, only print the configs and exit
    """
    all_summary_rows = []

    for group_key in group_keys:
        group_cfg = ABLATION_GROUPS[group_key]
        sweep_param = list(group_cfg.keys())[0]
        sweep_values = group_cfg[sweep_param]

        print(f"\n{'#'*60}")
        print(f"# Ablation group: {group_key}")
        print(f"#   Sweep: {sweep_param} ∈ {sweep_values}")
        print(f"#   Rounds: {rounds}  (all other params = defaults)")
        print(f"{'#'*60}")

        group_rows = []

        for val in sweep_values:
            overrides = {sweep_param: val}
            tag = variant_tag(overrides)
            cfg = {**DEFAULTS, **overrides, "rounds": rounds}

            print(f"\n--- Variant: {tag}  |  {sweep_param}={val} ---")
            for k, v in cfg.items():
                if k != "device":
                    flag = " ← sweep" if k == sweep_param else ""
                    print(f"    {k:22s} = {v}{flag}")

            if dry_run:
                continue

            t0 = time.time()
            df = run_variant(overrides, rounds)
            elapsed = round(time.time() - t0, 1)

            # Save per-variant CSV
            csv_path = RESULTS_DIR / f"ablation_{group_key}_{tag}.csv"
            df.to_csv(csv_path, index=False)
            print(f"  Saved: {csv_path}")

            final = extract_final_row(df)
            row = {
                "group":          group_key,
                "sweep_param":    sweep_param,
                "sweep_value":    val,
                "is_default":     val == DEFAULTS.get(sweep_param),
                "avg_val_mae":    final["avg_val_mae"],
                "avg_test_mae":   final["avg_test_mae"],
                "avg_val_rmse":   final.get("avg_val_rmse", float("nan")),
                "avg_test_rmse":  final.get("avg_test_rmse", float("nan")),
                "elapsed_s":      elapsed,
                "overrides":      overrides,   # kept for print_table, dropped when saving
            }
            # Per-client test MAE columns
            for name in CLIENTS:
                col = f"{name}_test_mae"
                row[col] = final.get(col, float("nan"))

            group_rows.append(row)
            all_summary_rows.append(row)

        if not dry_run:
            print_table(group_rows, group_key)

    if dry_run:
        print("\n[dry_run] No training performed.")
        return

    if not all_summary_rows:
        return

    # Drop the non-serialisable 'overrides' key before saving
    save_rows = [{k: v for k, v in r.items() if k != "overrides"} for r in all_summary_rows]
    summary_df = pd.DataFrame(save_rows)
    summary_path = RESULTS_DIR / "ablation_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nConsolidated summary saved: {summary_path}")

    # Print final comparison across all groups
    print("\n" + "="*70)
    print("  ABLATION SUMMARY  (final round, avg test MAE)")
    print("="*70)
    for row in all_summary_rows:
        default_flag = " [DEFAULT]" if row["is_default"] else ""
        print(
            f"  {row['group']:15s}  {row['sweep_param']:22s}={str(row['sweep_value']):>6}"
            f"  test MAE={row['avg_test_mae']:7.1f} MW{default_flag}"
        )
    print()


# ==================================================================
# CLI
# ==================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Ablation study for RAFA — sweeps beta, proj_dim, window, personalise_epochs"
    )
    parser.add_argument(
        "--group", type=str, default=None,
        help=(
            "Which ablation group(s) to run. Comma-separated. "
            "Choices: A (beta), B (proj_dim), C (window), D (pers_epochs). "
            "Default: run all groups."
        ),
    )
    parser.add_argument(
        "--rounds", type=int, default=100,
        help="FL rounds per variant (default: 100; use 20 for a quick smoke test).",
    )
    parser.add_argument(
        "--dry_run", action="store_true",
        help="Print all configs without training.",
    )
    args = parser.parse_args()

    # Resolve group selection
    if args.group is None:
        selected_keys = list(ABLATION_GROUPS.keys())
    else:
        selected_keys = []
        for token in args.group.upper().split(","):
            token = token.strip()
            if token in GROUP_ALIASES:
                selected_keys.append(GROUP_ALIASES[token])
            elif token in ABLATION_GROUPS:
                selected_keys.append(token)
            else:
                parser.error(
                    f"Unknown group '{token}'. "
                    f"Valid: {list(GROUP_ALIASES.keys()) + list(ABLATION_GROUPS.keys())}"
                )

    n_variants = sum(len(ABLATION_GROUPS[g][list(ABLATION_GROUPS[g].keys())[0]])
                     for g in selected_keys)
    print(f"\nRAFA Ablation Study")
    print(f"  Groups     : {selected_keys}")
    print(f"  Variants   : {n_variants} total")
    print(f"  Rounds each: {args.rounds}")
    print(f"  Dry run    : {args.dry_run}")
    print(f"  Output dir : {RESULTS_DIR}")

    run_ablation(selected_keys, args.rounds, args.dry_run)


if __name__ == "__main__":
    main()
