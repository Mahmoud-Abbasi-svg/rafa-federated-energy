"""Shared fixtures for the RAFA test suite."""

import numpy as np
import pandas as pd
import torch

import pytest

# ---------------------------------------------------------------------------
# Synthetic hourly load DataFrame (small, deterministic, no disk I/O)
# ---------------------------------------------------------------------------

HOURS = 24 * 365 * 6  # ~6 years at hourly resolution (2019-2024)


@pytest.fixture()
def synthetic_load_df():
    """Return a small but realistic hourly-load DataFrame spanning 2019-2024."""
    rng = np.random.RandomState(42)
    idx = pd.date_range("2019-01-01", periods=HOURS, freq="h", tz="UTC")
    # base load with seasonal + daily pattern
    hour = idx.hour.values
    month = idx.month.values
    daily = 5000 + 2000 * np.sin(2 * np.pi * hour / 24)
    seasonal = 1000 * np.sin(2 * np.pi * month / 12)
    noise = rng.normal(0, 200, size=HOURS)
    load = (daily + seasonal + noise).astype(np.float32)
    return pd.DataFrame({"load_MW": load}, index=idx)


@pytest.fixture()
def small_model():
    """Return a tiny ForecastMLP for unit-testing (avoids importing baselines at module level)."""
    from baselines import ForecastMLP
    return ForecastMLP(in_dim=54, hidden=16, dropout=0.0)
