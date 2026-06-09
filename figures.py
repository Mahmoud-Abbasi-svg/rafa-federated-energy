# figures.py -- Generate all paper figures from results CSVs
# Output: J:/Spain/NOUS project/Journal paper/figures/
#
# Figures produced:
#   fig1_mahalanobis_distances.png   -- d_k vs round for all clients
#   fig2_reliability_weights.png     -- alpha_k vs round
#   fig3_convergence_curves.png      -- val MAE vs round (all algos)
#   fig4_per_client_bar.png          -- per-client test MAE bar chart
#   fig5_shift_histogram.png         -- histogram of d_k per client (normalised)
#
# Usage:
#   python figures.py                   # generate all from existing CSVs
#   python figures.py --show            # display interactively as well

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # non-interactive backend -- safe for servers
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RES_DIR = Path(__file__).resolve().parent / "results"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLIENTS = ["NL", "DE_LU", "FR", "ES", "PT", "BE", "AT", "PL"]

# Colour palette (accessible, colourblind-friendly)
ALGO_COLORS = {
    "fedavg":          "#1f77b4",
    "fedprox_mu0.01":  "#ff7f0e",
    "local":           "#d62728",
}
RAFA_COLOR = "#2ca02c"
CLIENT_COLORS = plt.cm.tab10(np.linspace(0, 1, 8))

# -----------------------------------------------------------------------
# Helper
# -----------------------------------------------------------------------

def save(fig, name, show=False):
    path = FIG_DIR / name
    fig.savefig(path, dpi=180, bbox_inches="tight")
    print(f"  Saved: {path}")
    if show:
        plt.show()
    plt.close(fig)


# -----------------------------------------------------------------------
# Figure 1: Mahalanobis distances over rounds
# -----------------------------------------------------------------------

def fig1_distances(df_rafa: pd.DataFrame, tau: float, show=False):
    """
    Plot per-client Mahalanobis distance vs FL round.
    df_rafa must contain columns: round, NL_d, DE_LU_d, ... (one per client).
    """
    dist_cols = [c for c in df_rafa.columns if c.endswith("_d") and c != "avg_d"]
    if not dist_cols:
        print("  [fig1] Per-client distance columns not found -- skipping.")
        return

    fig, ax = plt.subplots(figsize=(9, 4.5))

    # Shaded warm-up region
    warmup_end = 10
    ax.axvspan(1, warmup_end, alpha=0.08, color="grey", label="Warm-up (rounds 1–10)")

    for i, col in enumerate(dist_cols):
        client = col.replace("_d", "")
        ax.plot(df_rafa["round"], df_rafa[col], label=client,
                color=CLIENT_COLORS[i], linewidth=1.5, alpha=0.85)

    ax.axhline(tau, color="black", linestyle="--", linewidth=1.0,
               label=r"$\tau = %.1f$" % tau)
    ax.set_xlabel("FL Round", fontsize=12)
    ax.set_ylabel("Mahalanobis Distance", fontsize=12)
    ax.legend(ncol=3, fontsize=9, loc="upper right")
    ax.yaxis.set_minor_locator(mticker.AutoMinorLocator())
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, "fig1_mahalanobis_distances.png", show)


# -----------------------------------------------------------------------
# Figure 2: Reliability weights over rounds
# -----------------------------------------------------------------------

def fig2_weights(df_rafa: pd.DataFrame, show=False):
    weight_cols = [c for c in df_rafa.columns if c.endswith("_alpha")]
    if not weight_cols:
        print("  [fig2] Per-client weight columns not found -- skipping.")
        return

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for i, col in enumerate(weight_cols):
        client = col.replace("_alpha", "")
        ax.plot(df_rafa["round"], df_rafa[col], label=client,
                color=CLIENT_COLORS[i], linewidth=1.5, alpha=0.85)

    ax.set_xlabel("FL Round", fontsize=12)
    ax.set_ylabel("Reliability Weight", fontsize=12)
    ax.legend(ncol=3, fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)
    save(fig, "fig2_reliability_weights.png", show)


# -----------------------------------------------------------------------
# Figure 3: Convergence curves (val MAE vs round)
# -----------------------------------------------------------------------

def fig3_convergence(df_all: pd.DataFrame, show=False):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    for ax, metric, label in [
        (axes[0], "avg_val_mae",  "Validation MAE (MW)"),
        (axes[1], "avg_test_mae", "Test MAE (MW)"),
    ]:
        for algo, grp in df_all.groupby("algo"):
            grp_sorted = grp.sort_values("round")
            color = RAFA_COLOR if "rafa" in str(algo).lower() else ALGO_COLORS.get(algo, "grey")
            lw    = 2.5 if "rafa" in str(algo).lower() else 1.5
            ls    = "-"
            label_name = {
                "fedavg": "FedAvg",
                "fedprox_mu0.01": "FedProx",
                "local": "Local",
            }.get(algo, "RAFA (ours)" if "rafa" in str(algo).lower() else algo)
            ax.plot(grp_sorted["round"], grp_sorted[metric],
                    label=label_name, color=color, linewidth=lw, linestyle=ls)

        ax.set_xlabel("FL Round", fontsize=12)
        ax.set_ylabel(label, fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    save(fig, "fig3_convergence_curves.png", show)


# -----------------------------------------------------------------------
# Figure 4: Per-client test MAE bar chart (final round)
# -----------------------------------------------------------------------

def fig4_per_client(df_all: pd.DataFrame, show=False):
    final = df_all.groupby("algo").last().reset_index()

    # identify algo keys
    algo_order = ["local", "fedavg", "fedprox_mu0.01"]
    rafa_keys  = [a for a in final["algo"] if "rafa" in str(a).lower()]
    algo_order += rafa_keys

    algo_labels = {
        "local": "Local", "fedavg": "FedAvg", "fedprox_mu0.01": "FedProx",
    }
    for k in rafa_keys:
        algo_labels[k] = "RAFA (ours)"

    present = [a for a in algo_order if a in final["algo"].values]
    n_algos = len(present)
    x = np.arange(len(CLIENTS))
    width = 0.8 / n_algos

    fig, ax = plt.subplots(figsize=(13, 5))
    colors_bar = [ALGO_COLORS.get(a, RAFA_COLOR) for a in present]

    for j, algo in enumerate(present):
        row = final[final["algo"] == algo].iloc[0]
        vals = [row.get(f"{c}_test_mae", np.nan) for c in CLIENTS]
        bars = ax.bar(x + (j - n_algos/2 + 0.5) * width, vals, width * 0.9,
                      label=algo_labels[algo], color=colors_bar[j], alpha=0.85)

    ax.set_xlabel("Client (Bidding Zone)", fontsize=12)
    ax.set_ylabel("Test MAE (MW)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(CLIENTS, fontsize=10)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    save(fig, "fig4_per_client_bar.png", show)


# -----------------------------------------------------------------------
# Figure 5: Distribution of distances per client (box plot)
# -----------------------------------------------------------------------

def fig5_distance_dist(df_rafa: pd.DataFrame, tau: float, show=False):
    dist_cols = [c for c in df_rafa.columns if c.endswith("_d") and c != "avg_d"]
    if not dist_cols:
        # fallback: if avg_d is available, skip
        print("  [fig5] No per-client distance columns -- skipping.")
        return

    data = [df_rafa[col].dropna().values for col in dist_cols]
    labels = [c.replace("_d", "") for c in dist_cols]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bp = ax.boxplot(data, labels=labels, patch_artist=True, notch=False)
    for patch, color in zip(bp["boxes"], CLIENT_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(tau, color="black", linestyle="--", linewidth=1.2, label=f"tau = {tau:.1f}")
    ax.set_xlabel("Client", fontsize=12)
    ax.set_ylabel("Mahalanobis Distance", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    save(fig, "fig5_distance_distribution.png", show)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate RAFA paper figures")
    parser.add_argument("--show", action="store_true", help="Show figures interactively")
    args = parser.parse_args()

    combined_csv = RES_DIR / "all_algorithms_combined.csv"
    rafa_csv     = RES_DIR / "rafa_results.csv"

    if not combined_csv.exists():
        print(f"ERROR: {combined_csv} not found. Run the full experiment first:",
              file=sys.stderr)
        print("  python rafa.py --compare --rounds 100 --epochs 5",
              file=sys.stderr)
        sys.exit(1)

    df_all  = pd.read_csv(combined_csv)
    df_rafa = pd.read_csv(rafa_csv) if rafa_csv.exists() else None

    # Prefer full-resolution distances CSV (all rounds) for fig1 & fig5
    dist_all_csv = RES_DIR / "rafa_distances_all_rounds.csv"
    df_dist = None
    if dist_all_csv.exists():
        df_dist = pd.read_csv(dist_all_csv)
        print("  Using full-resolution distances (rafa_distances_all_rounds.csv)")
    elif df_rafa is not None:
        df_dist = df_rafa   # fallback: every-10-round snapshot
        print("  Using every-10-round distances from rafa_results.csv")
    else:
        print("  WARNING: No distance data available — figures 1 & 5 will be skipped.")

    # Infer tau from first rafa row if avg_d is present
    tau = 17.156   # default: chi2(256, 0.95)^0.5

    print(f"Generating figures -> {FIG_DIR}")
    print(f"  Algorithms in combined CSV: {df_all['algo'].unique().tolist()}")
    print(f"  Rounds range: {df_all['round'].min()} -- {df_all['round'].max()}")

    fig3_convergence(df_all, args.show)
    fig4_per_client(df_all, args.show)

    if df_rafa is not None:
        if df_dist is not None:
            fig1_distances(df_dist, tau, args.show)
        fig2_weights(df_rafa, args.show)
        if df_dist is not None:
            fig5_distance_dist(df_dist, tau, args.show)

    print("\nDone. All figures saved to", FIG_DIR)


if __name__ == "__main__":
    main()
