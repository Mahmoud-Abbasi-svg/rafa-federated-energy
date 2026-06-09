"""Unit tests for figures.py — figure generation with synthetic data."""

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from figures import (
    CLIENTS,
    ALGO_COLORS,
    RAFA_COLOR,
    RES_DIR,
    FIG_DIR,
    save,
    fig1_distances,
    fig2_weights,
    fig3_convergence,
    fig4_per_client,
    fig5_distance_dist,
)


# ======================================================================
# Constants
# ======================================================================

class TestFigureConstants:
    def test_clients_list(self):
        assert len(CLIENTS) == 8

    def test_algo_colors_keys(self):
        assert "fedavg" in ALGO_COLORS
        assert "fedprox_mu0.01" in ALGO_COLORS
        assert "local" in ALGO_COLORS

    def test_rafa_color_is_string(self):
        assert isinstance(RAFA_COLOR, str)
        assert RAFA_COLOR.startswith("#")

    def test_res_dir_is_path(self):
        assert isinstance(RES_DIR, Path)

    def test_fig_dir_is_path(self):
        assert isinstance(FIG_DIR, Path)


# ======================================================================
# save helper
# ======================================================================

class TestSaveHelper:
    def test_save_creates_file(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        with patch("figures.FIG_DIR", tmp_path):
            save(fig, "test_output.png", show=False)
        assert (tmp_path / "test_output.png").exists()

    def test_save_closes_figure(self, tmp_path):
        fig, ax = plt.subplots()
        ax.plot([1, 2, 3])
        with patch("figures.FIG_DIR", tmp_path):
            save(fig, "test_close.png", show=False)
        # After save, the figure should be closed
        assert fig not in [plt.figure(i) for i in plt.get_fignums()]


# ======================================================================
# Synthetic DataFrames for figure tests
# ======================================================================

@pytest.fixture()
def synthetic_rafa_df():
    """Synthetic RAFA results DataFrame with distance and weight columns."""
    n_rounds = 10
    rounds = list(range(1, n_rounds + 1))
    rng = np.random.RandomState(42)
    data = {"round": rounds}
    for c in CLIENTS:
        data[f"{c}_d"] = rng.uniform(5, 25, size=n_rounds)
        data[f"{c}_alpha"] = rng.uniform(0.1, 0.2, size=n_rounds)
    data["avg_d"] = rng.uniform(10, 20, size=n_rounds)
    return pd.DataFrame(data)


@pytest.fixture()
def synthetic_combined_df():
    """Synthetic combined results DataFrame for convergence / bar figures."""
    records = []
    rng = np.random.RandomState(42)
    for algo in ["fedavg", "fedprox_mu0.01", "local", "rafa_d256_b0.5_W10"]:
        for r in range(10, 110, 10):
            row = {"round": r, "algo": algo}
            row["avg_val_mae"] = 300.0 - r * 1.5 + rng.normal(0, 5)
            row["avg_test_mae"] = 310.0 - r * 1.5 + rng.normal(0, 5)
            for c in CLIENTS:
                row[f"{c}_test_mae"] = 200.0 + rng.normal(0, 30)
            records.append(row)
    return pd.DataFrame(records)


# ======================================================================
# Figure generation (smoke tests — verify no exceptions)
# ======================================================================

class TestFig1Distances:
    def test_generates_without_error(self, synthetic_rafa_df, tmp_path):
        with patch("figures.FIG_DIR", tmp_path):
            fig1_distances(synthetic_rafa_df, tau=17.0, show=False)
        assert (tmp_path / "fig1_mahalanobis_distances.png").exists()

    def test_missing_columns_skips(self, tmp_path):
        """If no *_d columns exist, fig1 should skip gracefully."""
        df = pd.DataFrame({"round": [1, 2], "avg_d": [10, 11]})
        with patch("figures.FIG_DIR", tmp_path):
            fig1_distances(df, tau=17.0, show=False)
        # Should NOT create a file since columns are missing
        assert not (tmp_path / "fig1_mahalanobis_distances.png").exists()


class TestFig2Weights:
    def test_generates_without_error(self, synthetic_rafa_df, tmp_path):
        with patch("figures.FIG_DIR", tmp_path):
            fig2_weights(synthetic_rafa_df, show=False)
        assert (tmp_path / "fig2_reliability_weights.png").exists()

    def test_missing_columns_skips(self, tmp_path):
        df = pd.DataFrame({"round": [1, 2]})
        with patch("figures.FIG_DIR", tmp_path):
            fig2_weights(df, show=False)
        assert not (tmp_path / "fig2_reliability_weights.png").exists()


class TestFig3Convergence:
    def test_generates_without_error(self, synthetic_combined_df, tmp_path):
        with patch("figures.FIG_DIR", tmp_path):
            fig3_convergence(synthetic_combined_df, show=False)
        assert (tmp_path / "fig3_convergence_curves.png").exists()


class TestFig4PerClient:
    def test_generates_without_error(self, synthetic_combined_df, tmp_path):
        with patch("figures.FIG_DIR", tmp_path):
            fig4_per_client(synthetic_combined_df, show=False)
        assert (tmp_path / "fig4_per_client_bar.png").exists()


class TestFig5DistanceDist:
    def test_generates_without_error(self, synthetic_rafa_df, tmp_path):
        with patch("figures.FIG_DIR", tmp_path):
            fig5_distance_dist(synthetic_rafa_df, tau=17.0, show=False)
        assert (tmp_path / "fig5_distance_distribution.png").exists()

    def test_missing_columns_skips(self, tmp_path):
        df = pd.DataFrame({"round": [1, 2], "avg_d": [10, 11]})
        with patch("figures.FIG_DIR", tmp_path):
            fig5_distance_dist(df, tau=17.0, show=False)
        assert not (tmp_path / "fig5_distance_distribution.png").exists()
