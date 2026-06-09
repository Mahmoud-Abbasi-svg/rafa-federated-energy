"""
rafa.py  --  Regime-Aware Federated Aggregation (RAFA)

Implements Algorithm 1 from the RAFA paper:
  1. Mahalanobis Regime Detector on projected update vectors
  2. Reliability-Weighted Aggregation (exponential soft penalty)
  3. Personalisation Trigger (freeze base, fine-tune head)

Shares data loading and model definitions with baselines.py.

Usage:
    python rafa.py --rounds 100 --epochs 5
    python rafa.py --rounds 100 --epochs 5 --beta 0.5 --proj_dim 256
    python rafa.py --compare          # run FedAvg + FedProx + RAFA and print table
"""

import argparse
import copy
import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import chi2

# Suppress only noisy third-party warnings; keep actionable warnings visible.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Shared imports from baselines.py (same directory)
# ------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).parent))
from baselines import (
    CLIENTS, DATA_DIR, RESULTS_DIR, WINDOW, HIDDEN, DROPOUT,
    BATCH_SIZE, SEED,
    ForecastMLP,
    build_loaders,
    local_train_fedavg, local_train_fedprox,
    evaluate,
    run_fedavg, run_fedprox,
)

torch.manual_seed(SEED)
np.random.seed(SEED)

IN_DIM = WINDOW + 6   # 48 lags + 6 calendar features


# ==================================================================
# RAFA Server
# ==================================================================

class RafaServer:
    """
    Stateful server component of RAFA.

    Responsibilities per round:
      - Receive projected update vectors z_k from all clients
      - Maintain rolling reference distribution (mean + diag covariance)
        estimated from clean (non-shifted) client-round pairs
      - Compute Mahalanobis distance d_k for each client
      - Flag shifted clients (S_k = 1) and track persistence counters
      - Return reliability weights alpha_hat_k
    """

    def __init__(
        self,
        n_clients: int,
        proj_dim: int = 256,
        n_params: int = None,
        window: int = 10,
        tau_alpha: float = 0.05,
        beta: float = 0.5,
        persist_q: int = 3,
        reset_q: int = 5,
        seed: int = SEED,
    ):
        """
        Args:
            n_clients:   K (number of federation clients)
            proj_dim:    d -- dimensionality of the projection space
            n_params:    p -- total model parameters (set after first round)
            window:      W -- reference window in rounds
            tau_alpha:   false-positive rate for chi2 threshold
            beta:        penalty sharpness in exp(-beta * max(0, d - tau))
            persist_q:   Q -- rounds of consecutive shift to trigger personalisation
            reset_q:     Q_reset -- rounds without shift to deactivate personalisation
            seed:        random seed for projection matrix
        """
        self.K         = n_clients
        self.d         = proj_dim
        self.p         = n_params       # set in set_n_params()
        self.W         = window
        self.tau       = None           # set once p is known (chi2 quantile)
        self.tau_alpha = tau_alpha
        self.beta      = beta
        self.Q         = persist_q
        self.Q_reset   = reset_q

        rng = np.random.RandomState(seed)
        # Projection matrix P: [proj_dim x n_params], set in set_n_params()
        self._P_seed   = seed
        self.P         = None

        # Rolling window: list of (client_idx, z_vec) for clean rounds
        self._ref_window: list = []

        # Reference distribution (diagonal approximation)
        self.mu_ref    = None   # [proj_dim]
        self.var_ref   = None   # [proj_dim]   (diagonal of Sigma)

        # Per-client state
        self.consec    = np.zeros(n_clients, dtype=int)   # consecutive shift rounds
        self.no_shift  = np.zeros(n_clients, dtype=int)   # consecutive clean rounds
        self.trigger   = np.zeros(n_clients, dtype=bool)  # personalisation active
        self.S         = np.zeros(n_clients, dtype=bool)  # shift flag this round

        # Warm-up: during the first W rounds, skip detection and fill reference
        self._round    = 0

        # History for analysis / paper plots
        self.history_d      = []   # per-round list of [d_0, ..., d_{K-1}]
        self.history_alpha  = []   # per-round reliability weights
        self.history_S      = []   # per-round shift flags

    def set_n_params(self, n_params: int):
        """Called once we know the model size."""
        self.p = n_params
        rng = np.random.RandomState(self._P_seed)
        # P entries iid N(0, 1/d) -- Johnson-Lindenstrauss-friendly scaling
        self.P = torch.tensor(
            rng.randn(self.d, n_params).astype(np.float32) / np.sqrt(self.d)
        )
        # chi2(d, 1-alpha) threshold (d degrees of freedom)
        self.tau = float(np.sqrt(chi2.ppf(1.0 - self.tau_alpha, df=self.d)))
        print(f"  [RAFA] tau = {self.tau:.3f}  (chi2(d={self.d}), alpha={self.tau_alpha})")

    def project(self, delta: torch.Tensor) -> np.ndarray:
        """
        Project flat update vector delta [p] -> z [d].

        Delta is normalised to unit norm before projection so that z has
        components approximately N(0, 1/d) by the Johnson-Lindenstrauss lemma,
        making the chi^2 calibration valid regardless of learning-rate scale.
        """
        with torch.no_grad():
            d = delta.float()
            norm = d.norm() + 1e-10   # avoid division by zero
            z = (self.P @ (d / norm)).numpy()
        return z

    def _update_reference(self, client_idx: int, z: np.ndarray):
        """Add a clean update to the rolling reference window."""
        self._ref_window.append((client_idx, z.copy()))
        # keep only the last W*K entries
        max_len = self.W * self.K
        if len(self._ref_window) > max_len:
            self._ref_window = self._ref_window[-max_len:]

    def _fit_reference(self):
        """Recompute reference mean + diagonal variance from clean window."""
        if len(self._ref_window) < 2:
            self.mu_ref  = np.zeros(self.d, dtype=np.float32)
            # Initialise to the theoretical variance of a JL-projected unit vector:
            # z_i ~ N(0, 1/d), so var_ref = 1/d (not 1) ensures correct chi2 scaling.
            self.var_ref = np.full(self.d, 1.0 / self.d, dtype=np.float32)
            return
        zs = np.stack([z for _, z in self._ref_window], axis=0)  # [N, d]
        self.mu_ref  = zs.mean(axis=0)
        self.var_ref = zs.var(axis=0) + 1e-8   # diagonal regularisation

    def mahalanobis(self, z: np.ndarray) -> float:
        """Compute Mahalanobis distance of z w.r.t. current reference (diagonal Sigma)."""
        if self.mu_ref is None:
            return 0.0
        diff = z - self.mu_ref
        return float(np.sqrt(np.sum(diff ** 2 / self.var_ref)))

    def process_round(
        self,
        deltas: dict,          # {client_name: flat delta tensor [p]}
        data_fracs: dict,      # {client_name: float}
    ) -> dict:
        """
        Run one server-side RAFA step.

        Returns reliability weights {client_name: float} (sum to 1).
        Also updates self.trigger[k] for personalisation.
        """
        client_names = list(deltas.keys())
        K = len(client_names)

        self._round += 1
        in_warmup = self._round <= self.W

        # 1. Project all updates (normalised to unit norm inside project())
        z_vecs = {name: self.project(deltas[name]) for name in client_names}

        # 2. Refit reference distribution from window (before this round)
        self._fit_reference()

        # 3. Compute Mahalanobis distances and shift flags
        dists = {}
        for i, name in enumerate(client_names):
            d_k = self.mahalanobis(z_vecs[name])
            dists[name] = d_k

            if in_warmup:
                # Warm-up: unconditionally add to reference, skip detection
                s_k = False
            else:
                s_k = bool(d_k > self.tau) if self.tau is not None else False
            self.S[i] = s_k

            if s_k:
                self.consec[i]   += 1
                self.no_shift[i]  = 0
            else:
                self.consec[i]    = 0
                self.no_shift[i] += 1

            # personalisation trigger (only activates after warm-up)
            if not in_warmup:
                if self.consec[i] >= self.Q:
                    self.trigger[i] = True
                if self.no_shift[i] >= self.Q_reset:
                    self.trigger[i] = False

        # 4. Update the rolling reference window with ALL clients every round.
        #    The reference tracks *recent typical update behaviour*, so the detector
        #    only fires on genuine sudden deviations rather than on the natural
        #    evolution of update directions as the global model converges.
        for i, name in enumerate(client_names):
            self._update_reference(i, z_vecs[name])

        # 5. Compute reliability weights: alpha_k = p_k * exp(-beta * max(0, d-tau))
        raw_weights = {}
        for i, name in enumerate(client_names):
            d_k  = dists[name]
            pen  = float(np.exp(-self.beta * max(0.0, d_k - self.tau))) if self.tau else 1.0
            raw_weights[name] = data_fracs[name] * pen

        total = sum(raw_weights.values())
        if total == 0:
            logger.warning(
                "All reliability weights are zero (round %d). "
                "Falling back to uniform data-fraction weighting.",
                self._round,
            )
            alpha = {name: data_fracs[name] for name in client_names}
        else:
            alpha = {name: raw_weights[name] / total for name in client_names}

        # 6. Record history
        self.history_d.append([dists[n] for n in client_names])
        self.history_alpha.append([alpha[n] for n in client_names])
        self.history_S.append([bool(self.S[i]) for i in range(K)])

        return alpha


# ==================================================================
# Local personalisation fine-tuning (head only)
# ==================================================================

def personalise_head(model: ForecastMLP, loader, epochs: int = 5,
                     lr: float = 5e-4, device: str = "cpu") -> ForecastMLP:
    """
    Fine-tune only the final prediction head (last Linear layer) of the MLP.
    Base layers are frozen. Returns the model with updated head.
    This is called client-side; the head is NOT sent to the server.
    """
    model = model.to(device)

    # Freeze all but the last layer
    trainable_params = []
    layers = list(model.net.children())
    for layer in layers[:-1]:
        for p in layer.parameters():
            p.requires_grad = False
    # Unfreeze last layer
    for p in layers[-1].parameters():
        p.requires_grad = True
        trainable_params.append(p)

    opt = torch.optim.Adam(trainable_params, lr=lr)
    criterion = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

    # Unfreeze all params for subsequent federation rounds
    for p in model.parameters():
        p.requires_grad = True

    return model


# ==================================================================
# Main RAFA training loop
# ==================================================================

def run_rafa(
    rounds: int = 100,
    epochs: int = 5,
    lr: float = 1e-3,
    proj_dim: int = 256,
    window: int = 10,
    tau_alpha: float = 0.05,
    beta: float = 0.5,
    persist_q: int = 3,
    reset_q: int = 5,
    personalise_epochs: int = 5,
    device: str = "cpu",
) -> tuple:
    """
    Full RAFA training run.

    Returns: (global_model, per_client_heads, results_df, server)
    """
    tag = f"rafa_d{proj_dim}_b{beta}_W{window}"
    print(f"\n{'='*60}")
    print(f"RAFA  |  rounds={rounds}  epochs={epochs}  proj_dim={proj_dim}")
    print(f"      |  beta={beta}  W={window}  personalise=always-on")
    print(f"{'='*60}")

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    client_data = {}
    for name in CLIENTS:
        parquet_path = DATA_DIR / f"{name}_load.parquet"
        if not parquet_path.exists():
            raise FileNotFoundError(
                f"Data file not found: {parquet_path}\n"
                f"Run 'python download_data.py --api_key YOUR_TOKEN' first."
            )
        df = pd.read_parquet(parquet_path)
        client_data[name] = build_loaders(df)
        # returns: (train_ldr, val_ldr, test_ldr, mu, sigma, n_train)

    total_n   = sum(client_data[c][5] for c in CLIENTS)
    data_frac = {c: client_data[c][5] / total_n for c in CLIENTS}

    # ------------------------------------------------------------------
    # Initialise global model and RAFA server
    # ------------------------------------------------------------------
    global_model = ForecastMLP(IN_DIM).to(device)
    n_params     = sum(p.numel() for p in global_model.parameters())

    server = RafaServer(
        n_clients=len(CLIENTS),
        proj_dim=proj_dim,
        window=window,
        tau_alpha=tau_alpha,
        beta=beta,
        persist_q=persist_q,
        reset_q=reset_q,
    )
    server.set_n_params(n_params)

    records = []
    t0 = time.time()

    for r in range(1, rounds + 1):

        # ----------------------------------------------------------
        # CLIENT SIDE: local training + compute update deltas
        # ----------------------------------------------------------
        base_models = {}   # base (pre-personalisation) -- used for aggregation
        pers_models = {}   # personalised (always-on head fine-tune) -- used for eval
        deltas      = {}

        for i, name in enumerate(CLIENTS):
            lm = copy.deepcopy(global_model)

            # Step 1: standard local training (base model)
            lm = local_train_fedavg(lm, client_data[name][0], epochs, lr, device)
            base_models[name] = lm

            # Step 2: delta for regime detection computed from BASE model
            # (before personalisation -- clean gradient signal)
            flat_local  = torch.cat([p.data.cpu().flatten() for p in lm.parameters()])
            flat_global = torch.cat([p.data.cpu().flatten() for p in global_model.parameters()])
            deltas[name] = flat_local - flat_global

            # Step 3: always-on head personalisation on a copy
            # Head stays local; only base parameters are sent to the server
            pm = personalise_head(
                copy.deepcopy(lm), client_data[name][0], personalise_epochs, lr / 5, device
            )
            pers_models[name] = pm

        # ----------------------------------------------------------
        # SERVER SIDE: RAFA aggregation (uses BASE model deltas)
        # ----------------------------------------------------------
        alpha = server.process_round(deltas, data_frac)

        # Reliability-weighted aggregation of BASE models only
        with torch.no_grad():
            new_state = copy.deepcopy(global_model.state_dict())
            for key in new_state:
                new_state[key] = sum(
                    alpha[name] * base_models[name].state_dict()[key].float()
                    for name in CLIENTS
                )
            global_model.load_state_dict(new_state)

        # ----------------------------------------------------------
        # EVALUATION (every 10 rounds or final)
        # ----------------------------------------------------------
        if r % 10 == 0 or r == rounds:
            row = {
                "round":       r,
                "algo":        tag,
                "elapsed_s":   round(time.time() - t0, 1),
                "n_shifted":   int(np.sum(server.S)),
                "n_triggered": int(np.sum(server.trigger)),
                "avg_d":       round(float(np.mean(server.history_d[-1])), 3),
            }

            # Per-client Mahalanobis distances (aligned with CLIENTS order)
            for i, name in enumerate(CLIENTS):
                row[f"{name}_d"] = round(float(server.history_d[-1][i]), 3)

            for name in CLIENTS:
                _, val_ldr, test_ldr, mu_s, sig_s, _ = client_data[name]

                # Always evaluate with personalised model (always-on head fine-tune)
                eval_model = pers_models[name]

                val_mae,  val_rmse  = evaluate(eval_model, val_ldr,  mu_s, sig_s, device)
                test_mae, test_rmse = evaluate(eval_model, test_ldr, mu_s, sig_s, device)

                row[f"{name}_val_mae"]   = round(val_mae,  2)
                row[f"{name}_val_rmse"]  = round(val_rmse, 2)
                row[f"{name}_test_mae"]  = round(test_mae,  2)
                row[f"{name}_test_rmse"] = round(test_rmse, 2)

            row["avg_val_mae"]   = round(np.mean([row[f"{c}_val_mae"]   for c in CLIENTS]), 2)
            row["avg_test_mae"]  = round(np.mean([row[f"{c}_test_mae"]  for c in CLIENTS]), 2)
            row["avg_val_rmse"]  = round(np.mean([row[f"{c}_val_rmse"]  for c in CLIENTS]), 2)
            row["avg_test_rmse"] = round(np.mean([row[f"{c}_test_rmse"] for c in CLIENTS]), 2)
            records.append(row)

            shifted_names = [CLIENTS[i] for i in range(len(CLIENTS)) if server.S[i]]
            triggered_names = [CLIENTS[i] for i in range(len(CLIENTS)) if server.trigger[i]]
            print(
                f"  Round {r:3d} | avg val MAE={row['avg_val_mae']:7.1f} MW | "
                f"avg test MAE={row['avg_test_mae']:7.1f} MW | "
                f"shifted={shifted_names} triggered={triggered_names} | {row['elapsed_s']}s"
            )

    results_df = pd.DataFrame(records)
    return global_model, pers_models, results_df, server


# ==================================================================
# Comparative run: FedAvg vs FedProx vs RAFA
# ==================================================================

def run_compare(rounds: int, epochs: int, lr: float, device: str):
    """Run all three algorithms and print a final comparison table."""
    all_dfs = []

    _, df_fa = run_fedavg(rounds, epochs, lr, device)
    all_dfs.append(df_fa)
    df_fa.to_csv(RESULTS_DIR / "fedavg_results.csv", index=False)

    _, df_fp = run_fedprox(rounds, epochs, 0.01, lr, device)
    all_dfs.append(df_fp)
    df_fp.to_csv(RESULTS_DIR / "fedprox_mu0.01_results.csv", index=False)

    _, _, df_rafa, _ = run_rafa(rounds, epochs, lr, device=device)
    all_dfs.append(df_rafa)
    df_rafa.to_csv(RESULTS_DIR / "rafa_results.csv", index=False)

    combined = pd.concat(all_dfs, ignore_index=True)
    combined.to_csv(RESULTS_DIR / "all_algorithms_combined.csv", index=False)

    final = combined.groupby("algo").last()[
        ["avg_val_mae", "avg_test_mae", "avg_val_rmse", "avg_test_rmse"]
    ]
    print("\n" + "=" * 70)
    print("FINAL COMPARISON  (last evaluation point)")
    print("=" * 70)
    print(final.to_string())
    print("=" * 70)

    # Per-client test MAE comparison
    per_client_cols = [f"{c}_test_mae" for c in CLIENTS]
    final_per = combined.groupby("algo").last()[per_client_cols]
    print("\nPer-client test MAE (MW):")
    print(final_per.to_string())


# ==================================================================
# CLI
# ==================================================================

def main():
    parser = argparse.ArgumentParser(description="RAFA for ENTSO-E energy forecasting")
    parser.add_argument("--rounds",            type=int,   default=50)
    parser.add_argument("--epochs",            type=int,   default=5)
    parser.add_argument("--lr",                type=float, default=1e-3)
    parser.add_argument("--proj_dim",          type=int,   default=256,
                        help="Projection dimensionality d (paper Eq.7)")
    parser.add_argument("--window",            type=int,   default=10,
                        help="Reference window W (rounds)")
    parser.add_argument("--tau_alpha",         type=float, default=0.05,
                        help="False-positive rate for chi2 threshold")
    parser.add_argument("--beta",              type=float, default=0.5,
                        help="Penalty sharpness beta (paper Eq.10)")
    parser.add_argument("--persist_q",         type=int,   default=3,
                        help="Persistence Q to activate personalisation trigger")
    parser.add_argument("--reset_q",           type=int,   default=5,
                        help="Q_reset rounds to deactivate trigger")
    parser.add_argument("--personalise_epochs",type=int,   default=5,
                        help="Local fine-tuning epochs for triggered clients")
    parser.add_argument("--device",            default="cpu")
    parser.add_argument("--compare",           action="store_true",
                        help="Run FedAvg + FedProx + RAFA and print comparison")
    args = parser.parse_args()

    if args.compare:
        run_compare(args.rounds, args.epochs, args.lr, args.device)
    else:
        _, _, df, server = run_rafa(
            rounds=args.rounds,
            epochs=args.epochs,
            lr=args.lr,
            proj_dim=args.proj_dim,
            window=args.window,
            tau_alpha=args.tau_alpha,
            beta=args.beta,
            persist_q=args.persist_q,
            reset_q=args.reset_q,
            personalise_epochs=args.personalise_epochs,
            device=args.device,
        )
        out = RESULTS_DIR / "rafa_results.csv"
        df.to_csv(out, index=False)
        print(f"\nSaved: {out}")

        # Save full per-round per-client distances (all rounds, not just every 10)
        all_d = np.array(server.history_d)   # [rounds, K]
        dist_rows = []
        for r_idx in range(all_d.shape[0]):
            dist_row = {"round": r_idx + 1}
            for i, name in enumerate(CLIENTS):
                dist_row[f"{name}_d"] = round(float(all_d[r_idx, i]), 3)
            dist_row["avg_d"] = round(float(all_d[r_idx].mean()), 3)
            dist_rows.append(dist_row)
        dist_df = pd.DataFrame(dist_rows)
        dist_out = RESULTS_DIR / "rafa_distances_all_rounds.csv"
        dist_df.to_csv(dist_out, index=False)
        print(f"Saved: {dist_out}")

        # Print shift/trigger summary
        print("\nClient shift history (number of rounds flagged as shifted):")
        for i, name in enumerate(CLIENTS):
            n_shifted = sum(1 for s in server.history_S if s[i])
            n_trig    = int(server.trigger[i])
            print(f"  {name:6s}: shifted {n_shifted}/{args.rounds} rounds  "
                  f"| trigger active at end: {n_trig}")

        print("\nFinal avg distances per client:")
        all_d = np.array(server.history_d)   # [rounds, K]
        for i, name in enumerate(CLIENTS):
            print(f"  {name:6s}: mean d = {all_d[:,i].mean():.3f}  "
                  f"max d = {all_d[:,i].max():.3f}  tau = {server.tau:.3f}")


if __name__ == "__main__":
    main()
