"""Unit tests for rafa.py — RafaServer, personalise_head, and helpers."""

import copy

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines import ForecastMLP
from rafa import RafaServer, personalise_head


# ======================================================================
# RafaServer — initialisation
# ======================================================================

class TestRafaServerInit:
    def test_default_creation(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        assert srv.K == 4
        assert srv.d == 32
        assert srv.W == 10
        assert srv.beta == 0.5
        assert srv._round == 0

    def test_set_n_params(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(1000)
        assert srv.p == 1000
        assert srv.P.shape == (32, 1000)
        assert srv.tau is not None
        assert srv.tau > 0

    def test_projection_matrix_scaling(self):
        srv = RafaServer(n_clients=4, proj_dim=64)
        srv.set_n_params(500)
        # Entries should be scaled by 1/sqrt(d)
        expected_std = 1.0 / np.sqrt(64)
        actual_std = srv.P.numpy().std()
        assert abs(actual_std - expected_std) < 0.1

    def test_initial_state_arrays(self):
        srv = RafaServer(n_clients=8, proj_dim=32)
        assert len(srv.consec) == 8
        assert len(srv.no_shift) == 8
        assert len(srv.trigger) == 8
        assert len(srv.S) == 8
        assert np.all(srv.consec == 0)
        assert np.all(srv.trigger == False)

    def test_tau_depends_on_proj_dim(self):
        srv_small = RafaServer(n_clients=4, proj_dim=32)
        srv_small.set_n_params(100)
        srv_large = RafaServer(n_clients=4, proj_dim=256)
        srv_large.set_n_params(100)
        # Higher proj_dim -> higher tau (sqrt of chi2 quantile with more df)
        assert srv_large.tau > srv_small.tau


# ======================================================================
# RafaServer — projection
# ======================================================================

class TestRafaServerProject:
    def test_project_output_shape(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(100)
        delta = torch.randn(100)
        z = srv.project(delta)
        assert z.shape == (32,)

    def test_project_is_deterministic(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(100)
        delta = torch.randn(100)
        z1 = srv.project(delta)
        z2 = srv.project(delta)
        np.testing.assert_array_almost_equal(z1, z2)

    def test_project_normalises_input(self):
        """Scaling delta should produce the same z (unit-norm normalisation)."""
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(100)
        delta = torch.randn(100)
        z1 = srv.project(delta)
        z2 = srv.project(delta * 5.0)
        np.testing.assert_array_almost_equal(z1, z2, decimal=5)


# ======================================================================
# RafaServer — Mahalanobis distance
# ======================================================================

class TestMahalanobis:
    def test_zero_when_no_reference(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(100)
        z = np.zeros(32, dtype=np.float32)
        d = srv.mahalanobis(z)
        assert d == 0.0

    def test_positive_distance(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(100)
        srv.mu_ref = np.zeros(32, dtype=np.float32)
        srv.var_ref = np.ones(32, dtype=np.float32)
        z = np.ones(32, dtype=np.float32)
        d = srv.mahalanobis(z)
        assert d > 0.0

    def test_distance_increases_with_deviation(self):
        srv = RafaServer(n_clients=4, proj_dim=32)
        srv.set_n_params(100)
        srv.mu_ref = np.zeros(32, dtype=np.float32)
        srv.var_ref = np.ones(32, dtype=np.float32)
        z_small = np.full(32, 0.1, dtype=np.float32)
        z_large = np.full(32, 10.0, dtype=np.float32)
        d_small = srv.mahalanobis(z_small)
        d_large = srv.mahalanobis(z_large)
        assert d_large > d_small


# ======================================================================
# RafaServer — process_round
# ======================================================================

class TestProcessRound:
    def _make_server_and_deltas(self, n_clients=4, n_params=100, proj_dim=32):
        srv = RafaServer(n_clients=n_clients, proj_dim=proj_dim)
        srv.set_n_params(n_params)
        names = [f"client_{i}" for i in range(n_clients)]
        deltas = {name: torch.randn(n_params) for name in names}
        fracs = {name: 1.0 / n_clients for name in names}
        return srv, deltas, fracs, names

    def test_returns_weights_summing_to_one(self):
        srv, deltas, fracs, _ = self._make_server_and_deltas()
        alpha = srv.process_round(deltas, fracs)
        assert abs(sum(alpha.values()) - 1.0) < 1e-6

    def test_all_weights_positive(self):
        srv, deltas, fracs, _ = self._make_server_and_deltas()
        alpha = srv.process_round(deltas, fracs)
        for v in alpha.values():
            assert v > 0.0

    def test_round_counter_increments(self):
        srv, deltas, fracs, _ = self._make_server_and_deltas()
        assert srv._round == 0
        srv.process_round(deltas, fracs)
        assert srv._round == 1
        srv.process_round(deltas, fracs)
        assert srv._round == 2

    def test_warmup_no_shift_detection(self):
        """During warm-up (first W rounds), no client should be flagged."""
        srv, deltas, fracs, _ = self._make_server_and_deltas()
        for _ in range(srv.W):
            srv.process_round(deltas, fracs)
        # All rounds were warm-up, so no shift should have been flagged
        assert np.all(srv.consec == 0)

    def test_history_recorded(self):
        srv, deltas, fracs, _ = self._make_server_and_deltas()
        srv.process_round(deltas, fracs)
        assert len(srv.history_d) == 1
        assert len(srv.history_alpha) == 1
        assert len(srv.history_S) == 1

    def test_warmup_then_detection(self):
        """After warm-up, outlier deltas should get lower weight."""
        n_clients, n_params, proj_dim = 4, 200, 32
        srv = RafaServer(n_clients=n_clients, proj_dim=proj_dim, window=3, beta=2.0)
        srv.set_n_params(n_params)
        names = [f"c{i}" for i in range(n_clients)]
        fracs = {n: 0.25 for n in names}

        torch.manual_seed(0)
        # Run warm-up rounds with similar deltas
        for _ in range(3):
            normal_deltas = {n: torch.randn(n_params) * 0.1 for n in names}
            srv.process_round(normal_deltas, fracs)

        # Now inject an outlier
        outlier_deltas = {n: torch.randn(n_params) * 0.1 for n in names}
        outlier_deltas["c0"] = torch.randn(n_params) * 100.0  # massive outlier
        alpha = srv.process_round(outlier_deltas, fracs)

        # The outlier client should get less weight
        non_outlier_weights = [alpha[n] for n in names if n != "c0"]
        assert alpha["c0"] <= max(non_outlier_weights)


# ======================================================================
# personalise_head
# ======================================================================

class TestPersonaliseHead:
    def test_head_params_change(self):
        model = ForecastMLP(in_dim=54, hidden=16, dropout=0.0)
        X = torch.randn(64, 54)
        y = torch.randn(64)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        # Record last-layer params before
        last_layer = list(model.net.children())[-1]
        before_weight = last_layer.weight.clone()

        model = personalise_head(model, loader, epochs=5, lr=1e-2)

        after_weight = list(model.net.children())[-1].weight
        assert not torch.equal(before_weight, after_weight)

    def test_all_params_unfrozen_after(self):
        model = ForecastMLP(in_dim=54, hidden=16, dropout=0.0)
        X = torch.randn(32, 54)
        y = torch.randn(32)
        loader = DataLoader(TensorDataset(X, y), batch_size=32)

        model = personalise_head(model, loader, epochs=1)

        for p in model.parameters():
            assert p.requires_grad is True

    def test_returns_model(self):
        model = ForecastMLP(in_dim=54, hidden=16, dropout=0.0)
        X = torch.randn(32, 54)
        y = torch.randn(32)
        loader = DataLoader(TensorDataset(X, y), batch_size=32)
        result = personalise_head(model, loader, epochs=1)
        assert isinstance(result, ForecastMLP)

    def test_zero_epochs_no_change(self):
        model = ForecastMLP(in_dim=54, hidden=16, dropout=0.0)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        X = torch.randn(32, 54)
        y = torch.randn(32)
        loader = DataLoader(TensorDataset(X, y), batch_size=32)
        model = personalise_head(model, loader, epochs=0)
        after = model.state_dict()
        for k in before:
            assert torch.equal(before[k], after[k])
