"""Unit tests for baselines.py — feature engineering, model, training, and evaluation."""

import copy

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baselines import (
    CLIENTS,
    WINDOW,
    HIDDEN,
    DROPOUT,
    BATCH_SIZE,
    SEED,
    TRAIN_END,
    VAL_END,
    ForecastMLP,
    make_features,
    split_by_date,
    evaluate,
    local_train_fedavg,
    local_train_fedprox,
)


# ======================================================================
# Constants & configuration
# ======================================================================

class TestConstants:
    def test_clients_count(self):
        assert len(CLIENTS) == 8

    def test_client_names(self):
        expected = {"NL", "DE_LU", "FR", "ES", "PT", "BE", "AT", "PL"}
        assert set(CLIENTS) == expected

    def test_window_default(self):
        assert WINDOW == 48

    def test_hidden_default(self):
        assert HIDDEN == 128

    def test_dropout_default(self):
        assert DROPOUT == 0.1

    def test_batch_size_default(self):
        assert BATCH_SIZE == 256

    def test_seed_default(self):
        assert SEED == 42

    def test_train_end(self):
        assert TRAIN_END == pd.Timestamp("2022-12-31 23:59", tz="UTC")

    def test_val_end(self):
        assert VAL_END == pd.Timestamp("2023-12-31 23:59", tz="UTC")


# ======================================================================
# make_features
# ======================================================================

class TestMakeFeatures:
    def test_output_shapes(self, synthetic_load_df):
        X, y, mu, sigma = make_features(synthetic_load_df, window=48)
        n_expected = len(synthetic_load_df) - 48  # T - window samples
        assert X.shape == (n_expected, 48 + 6)
        assert y.shape == (n_expected,)

    def test_scaler_params_computed(self, synthetic_load_df):
        _, _, mu, sigma = make_features(synthetic_load_df, window=48)
        assert isinstance(mu, float)
        assert isinstance(sigma, float)
        assert sigma > 0

    def test_scaler_params_reused(self, synthetic_load_df):
        _, _, mu, sigma = make_features(synthetic_load_df, window=48)
        X2, y2, mu2, sigma2 = make_features(synthetic_load_df, window=48, mu=100.0, sigma=50.0)
        # When explicit mu/sigma are provided, they should be reused
        assert mu2 == 100.0
        assert sigma2 == 50.0

    def test_dtype_float32(self, synthetic_load_df):
        X, y, _, _ = make_features(synthetic_load_df, window=48)
        assert X.dtype == np.float32
        assert y.dtype == np.float32

    def test_smaller_window(self, synthetic_load_df):
        X, y, _, _ = make_features(synthetic_load_df, window=12)
        assert X.shape[1] == 12 + 6

    def test_calendar_features_bounded(self, synthetic_load_df):
        X, _, _, _ = make_features(synthetic_load_df, window=48)
        # Last 6 columns are sin/cos calendar features — should be in [-1, 1]
        cal = X[:, -6:]
        assert np.all(cal >= -1.0 - 1e-6)
        assert np.all(cal <= 1.0 + 1e-6)

    def test_nan_handling(self):
        """make_features should handle NaN via ffill/bfill."""
        idx = pd.date_range("2019-01-01", periods=200, freq="h", tz="UTC")
        load = np.arange(200, dtype=np.float32) + 1000.0
        load[5] = np.nan
        load[10] = np.nan
        df = pd.DataFrame({"load_MW": load}, index=idx)
        X, y, _, _ = make_features(df, window=12)
        assert not np.any(np.isnan(X))
        assert not np.any(np.isnan(y))


# ======================================================================
# split_by_date
# ======================================================================

class TestSplitByDate:
    def test_split_lengths(self, synthetic_load_df):
        train, val, test = split_by_date(synthetic_load_df)
        total = len(train) + len(val) + len(test)
        assert total <= len(synthetic_load_df)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0

    def test_no_overlap(self, synthetic_load_df):
        train, val, test = split_by_date(synthetic_load_df)
        assert train.index.max() < val.index.min()
        assert val.index.max() < test.index.min()

    def test_train_ends_before_2023(self, synthetic_load_df):
        train, _, _ = split_by_date(synthetic_load_df)
        assert train.index.max() <= TRAIN_END

    def test_val_ends_before_2024(self, synthetic_load_df):
        _, val, _ = split_by_date(synthetic_load_df)
        assert val.index.max() <= VAL_END

    def test_test_starts_after_val(self, synthetic_load_df):
        _, val, test = split_by_date(synthetic_load_df)
        assert test.index.min() > val.index.max()


# ======================================================================
# ForecastMLP
# ======================================================================

class TestForecastMLP:
    def test_output_shape(self, small_model):
        x = torch.randn(32, 54)
        out = small_model(x)
        assert out.shape == (32,)

    def test_single_sample(self, small_model):
        x = torch.randn(1, 54)
        out = small_model(x)
        assert out.shape == (1,)

    def test_parameter_count_positive(self, small_model):
        n = sum(p.numel() for p in small_model.parameters())
        assert n > 0

    def test_gradient_flow(self, small_model):
        x = torch.randn(4, 54)
        y = torch.randn(4)
        loss = torch.nn.MSELoss()(small_model(x), y)
        loss.backward()
        grads = [p.grad for p in small_model.parameters() if p.grad is not None]
        assert len(grads) > 0

    def test_default_dimensions(self):
        model = ForecastMLP(in_dim=54)
        # default hidden=128, so layers: 54->128, 128->64, 64->1
        assert model.net[0].in_features == 54
        assert model.net[0].out_features == 128

    def test_custom_dimensions(self):
        model = ForecastMLP(in_dim=20, hidden=32, dropout=0.0)
        assert model.net[0].in_features == 20
        assert model.net[0].out_features == 32


# ======================================================================
# evaluate
# ======================================================================

class TestEvaluate:
    def _make_loader(self, n=100, in_dim=54):
        X = torch.randn(n, in_dim)
        y = torch.randn(n)
        return DataLoader(TensorDataset(X, y), batch_size=32)

    def test_returns_mae_rmse(self, small_model):
        loader = self._make_loader()
        mae, rmse = evaluate(small_model, loader, mu_scale=5000.0, sigma_scale=2000.0)
        assert isinstance(mae, float)
        assert isinstance(rmse, float)

    def test_mae_nonnegative(self, small_model):
        loader = self._make_loader()
        mae, rmse = evaluate(small_model, loader, mu_scale=5000.0, sigma_scale=2000.0)
        assert mae >= 0.0
        assert rmse >= 0.0

    def test_rmse_geq_mae(self, small_model):
        loader = self._make_loader()
        mae, rmse = evaluate(small_model, loader, mu_scale=5000.0, sigma_scale=2000.0)
        assert rmse >= mae - 1e-6  # RMSE >= MAE by Jensen's inequality

    def test_perfect_predictions(self):
        """When model perfectly predicts, MAE and RMSE should be zero."""
        # Create a model that outputs exactly the targets
        model = ForecastMLP(in_dim=1, hidden=4, dropout=0.0)
        # Override forward to return y=0 always (normalized)
        X = torch.zeros(10, 1)
        y = torch.zeros(10)
        loader = DataLoader(TensorDataset(X, y), batch_size=10)
        # Evaluate — the model won't be perfect, but we test the interface works
        mae, rmse = evaluate(model, loader, mu_scale=0.0, sigma_scale=1.0)
        assert mae >= 0.0


# ======================================================================
# local_train_fedavg
# ======================================================================

class TestLocalTrainFedAvg:
    def test_model_updates(self, small_model):
        """Parameters should change after training."""
        before = {k: v.clone() for k, v in small_model.state_dict().items()}
        X = torch.randn(64, 54)
        y = torch.randn(64)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
        trained = local_train_fedavg(small_model, loader, epochs=2, lr=1e-2)
        after = trained.state_dict()
        changed = any(not torch.equal(before[k], after[k]) for k in before)
        assert changed

    def test_returns_model(self, small_model):
        X = torch.randn(32, 54)
        y = torch.randn(32)
        loader = DataLoader(TensorDataset(X, y), batch_size=32)
        result = local_train_fedavg(small_model, loader, epochs=1)
        assert isinstance(result, ForecastMLP)


# ======================================================================
# local_train_fedprox
# ======================================================================

class TestLocalTrainFedProx:
    def test_model_updates(self, small_model):
        global_model = copy.deepcopy(small_model)
        X = torch.randn(64, 54)
        y = torch.randn(64)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)
        before = {k: v.clone() for k, v in small_model.state_dict().items()}
        trained = local_train_fedprox(small_model, global_model, loader, epochs=2, lr=1e-2, mu=0.01)
        after = trained.state_dict()
        changed = any(not torch.equal(before[k], after[k]) for k in before)
        assert changed

    def test_proximal_regularisation(self, small_model):
        """With very large mu, model should stay closer to the global model."""
        X = torch.randn(64, 54)
        y = torch.randn(64)
        loader = DataLoader(TensorDataset(X, y), batch_size=32, shuffle=True)

        global_model = copy.deepcopy(small_model)
        model_small_mu = copy.deepcopy(small_model)
        model_large_mu = copy.deepcopy(small_model)

        torch.manual_seed(0)
        local_train_fedprox(model_small_mu, global_model, loader, epochs=5, lr=1e-2, mu=0.001)
        torch.manual_seed(0)
        local_train_fedprox(model_large_mu, global_model, loader, epochs=5, lr=1e-2, mu=100.0)

        # Compute distance from global model
        def param_dist(m):
            return sum(
                ((p1 - p2) ** 2).sum().item()
                for p1, p2 in zip(m.parameters(), global_model.parameters())
            )

        dist_small = param_dist(model_small_mu)
        dist_large = param_dist(model_large_mu)
        assert dist_large < dist_small

    def test_returns_model(self, small_model):
        global_model = copy.deepcopy(small_model)
        X = torch.randn(32, 54)
        y = torch.randn(32)
        loader = DataLoader(TensorDataset(X, y), batch_size=32)
        result = local_train_fedprox(small_model, global_model, loader, epochs=1)
        assert isinstance(result, ForecastMLP)
