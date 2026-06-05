# RAFA: Regime-Aware Federated Aggregation for Energy Load Forecasting

Official code for the paper:

> **Regime-Aware Federated Aggregation (RAFA) for Privacy-Preserving Energy Load Forecasting across Heterogeneous European Grid Clients**  
> *Open Research Europe (under review)*

---

## Overview

RAFA is a federated learning framework that explicitly detects and adapts to distribution shifts in client model updates — without accessing raw client data. It is designed for settings where client data distributions shift over time (temporal non-stationarity), such as multi-national energy systems following demand crises or seasonal pattern changes.

**Three components work together:**

1. **Mahalanobis Regime Detector** — monitors the geometry of random-projected update vectors against a rolling reference distribution; flags clients whose update behaviour has diverged.
2. **Reliability-Weighted Aggregation** — soft-discounts shifted clients exponentially; reduces to exact FedAvg when no shift is detected.
3. **Always-On Personalised Head** — continuously fine-tunes each client's final prediction layer locally; never transmitted to the server.

**Results on the ENTSO-E 8-client benchmark (2019–2024):**

| Algorithm | Avg Test MAE (MW) | vs FedAvg |
|---|---|---|
| Local | 204.0 | +2.9% |
| FedAvg | 210.2 | — |
| FedProx (μ=0.01) | 222.0 | −5.6% |
| **RAFA (ours)** | **185.4** | **+11.8%** |

---

## Repository Structure

```
rafa-federated-energy/
├── baselines.py          # FedAvg, FedProx, and Local baselines
├── rafa.py               # RAFA algorithm (Algorithm 1 from the paper)
├── ablation.py           # All four ablation studies (β, d, W, Ep)
├── figures.py            # Reproduce all paper figures from result CSVs
├── download_data.py      # Download ENTSO-E data via the entsoe-py API
├── requirements.txt
├── LICENSE
├── data/
│   └── README.md         # Data instructions (run download_data.py first)
└── results/              # Pre-computed result CSVs (all experiments)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the ENTSO-E benchmark data

You need a free API key from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/). Register, then generate a token under *My Account Settings → Web API Security Token*.

```bash
python download_data.py --api_key YOUR_TOKEN
```

This downloads hourly actual load for 8 European bidding zones (2019–2024) and saves them as Parquet files under `data/entsoe_clients/parquet/`.

### 3. Run the main experiment

```bash
# All three baselines (FedAvg, FedProx, Local)
python baselines.py --algo fedavg  --rounds 100 --epochs 5
python baselines.py --algo fedprox --rounds 100 --epochs 5 --mu 0.01
python baselines.py --algo local   --rounds 100 --epochs 5

# RAFA
python rafa.py --rounds 100 --epochs 5

# Or run all algorithms and print the comparison table in one command:
python rafa.py --compare --rounds 100 --epochs 5
```

Results are saved to `results/`.

### 4. Run ablation studies

```bash
python ablation.py             # all four groups
python ablation.py --group A   # penalty sharpness β only
python ablation.py --group B   # projection dimension d only
python ablation.py --group C   # reference window W only
python ablation.py --group D   # personalisation epochs Ep only
```

### 5. Reproduce paper figures

```bash
python figures.py
```

Figures are saved to `figures/`. Pre-computed result CSVs in `results/` are used automatically if you have not re-run the experiments.

---

## Pre-Computed Results

All experiment results (100 rounds, seed 42) are included in `results/` so figures can be reproduced without re-running training (each full run takes ~65 minutes on CPU):

| File | Contents |
|---|---|
| `rafa_results.csv` | RAFA — validation & test MAE/RMSE per round |
| `fedavg_results.csv` | FedAvg — same format |
| `fedprox_mu0.01_results.csv` | FedProx — same format |
| `local_results.csv` | Local training — same format |
| `all_algorithms_combined.csv` | All four algorithms merged |
| `ablation_A_beta_b*.csv` | Ablation A: penalty sharpness β |
| `ablation_B_proj_dim_d*.csv` | Ablation B: projection dimension d |
| `ablation_C_window_W*.csv` | Ablation C: reference window W |
| `ablation_D_pers_epochs_Ep*.csv` | Ablation D: personalisation epochs Ep |
| `ablation_summary.csv` | Consolidated ablation summary |

---

## Benchmark Dataset

| Client | Zone | Mean Load (MW) | W/S Ratio | CV_std |
|---|---|---|---|---|
| NL | Netherlands | 12,819 | 1.18 | 0.020 |
| DE_LU | Germany-Luxembourg | 55,568 | 1.21 | 0.016 |
| FR | France | 52,016 | 1.48 | 0.018 |
| ES | Spain | 28,447 | 1.02 | 0.015 |
| PT | Portugal | 5,722 | 1.07 | 0.017 |
| BE | Belgium | 9,458 | 1.19 | 0.012 |
| AT | Austria | 6,773 | 1.28 | 0.016 |
| PL | Poland | 18,104 | 1.17 | 0.014 |

Data source: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/), hourly actual load, 2019–2024. The six-year span captures the 2022 European energy crisis — a structural regime shift used as a naturalistic stress test for the detector.

---

## RAFA Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `proj_dim` (d) | 256 | Random projection dimension |
| `window` (W) | 10 | Reference window in rounds |
| `tau` | 17.156 | Detection threshold (χ²₂₅₆,₀.₉₅^{0.5}, derived analytically) |
| `beta` (β) | 0.5 | Penalty sharpness |
| `tau_alpha` | 0.05 | Target false-positive rate |
| `personalise_epochs` (Ep) | 5 | Head fine-tuning epochs per round |
| `lr_head` | 2×10⁻⁴ | Head learning rate (η/5) |

The detection threshold requires no tuning — it is derived analytically from the chi-squared distribution.

---

## Reproducing the Paper

All experiments use seed 42, 100 communication rounds, 5 local epochs, Adam (lr=1e-3), batch size 256, and full client participation (cross-silo setting). Training runs on CPU.

```bash
# Full reproduction (≈ 5.5 hours total on a modern CPU)
python baselines.py --algo fedavg  --rounds 100 --epochs 5
python baselines.py --algo fedprox --rounds 100 --epochs 5 --mu 0.01
python baselines.py --algo local   --rounds 100 --epochs 5
python rafa.py --rounds 100 --epochs 5
python ablation.py --rounds 100
python figures.py
```

---

## Citation

If you use this code or benchmark, please cite:

```bibtex
@article{rafa2026,
  title   = {Regime-Aware Federated Aggregation ({RAFA}) for
             Privacy-Preserving Energy Load Forecasting
             across Heterogeneous {European} Grid Clients},
  author  = {[Authors]},
  journal = {Open Research Europe},
  year    = {2026},
  note    = {Under review}
}
```

---

## License

MIT — see [LICENSE](LICENSE).

This project received funding from the EU Horizon NOUS project (Federated Intelligence for Privacy-Preserving Data Spaces), Use Case 2 (Energy).
