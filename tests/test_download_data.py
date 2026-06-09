"""Unit tests for download_data.py — zone mapping, paths, and download logic."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from download_data import ZONES, START, END, OUT_DIR, download_zone


# ======================================================================
# Zone mapping
# ======================================================================

class TestZoneMapping:
    def test_zone_count(self):
        assert len(ZONES) == 8

    def test_zone_keys(self):
        expected = {"NL", "DE_LU", "FR", "ES", "PT", "BE", "AT", "PL"}
        assert set(ZONES.keys()) == expected

    def test_zone_codes_are_strings(self):
        for name, code in ZONES.items():
            assert isinstance(code, str)
            assert len(code) > 0

    def test_zone_codes_start_with_10Y(self):
        for name, code in ZONES.items():
            assert code.startswith("10Y"), f"{name} zone code {code} doesn't start with 10Y"


# ======================================================================
# Date range
# ======================================================================

class TestDateRange:
    def test_start_is_2019(self):
        assert START.year == 2019
        assert START.month == 1
        assert START.day == 1

    def test_end_is_2025(self):
        assert END.year == 2025
        assert END.month == 1
        assert END.day == 1

    def test_start_before_end(self):
        assert START < END

    def test_timezone_aware(self):
        assert START.tzinfo is not None
        assert END.tzinfo is not None


# ======================================================================
# Output directory
# ======================================================================

class TestOutputDir:
    def test_out_dir_is_path(self):
        assert isinstance(OUT_DIR, Path)

    def test_out_dir_structure(self):
        assert OUT_DIR.parts[-3:] == ("data", "entsoe_clients", "parquet")


# ======================================================================
# download_zone (with mocked ENTSO-E client)
# ======================================================================

class TestDownloadZone:
    def test_returns_dataframe(self):
        """download_zone should return a DataFrame with 'load_MW' column."""
        idx = pd.date_range("2019-01-01", periods=100, freq="h", tz="Europe/Brussels")
        mock_series = pd.Series(range(100), index=idx, dtype=float, name="load_MW")

        mock_client = MagicMock()
        mock_client.query_load.return_value = mock_series

        df = download_zone(mock_client, "10YNL----------L", START, END)
        assert isinstance(df, pd.DataFrame)
        assert "load_MW" in df.columns

    def test_index_is_utc(self):
        idx = pd.date_range("2019-01-01", periods=100, freq="h", tz="Europe/Brussels")
        mock_series = pd.Series(range(100), index=idx, dtype=float, name="load_MW")

        mock_client = MagicMock()
        mock_client.query_load.return_value = mock_series

        df = download_zone(mock_client, "10YNL----------L", START, END)
        assert str(df.index.tz) == "UTC"

    def test_hourly_cadence(self):
        idx = pd.date_range("2019-01-01", periods=100, freq="h", tz="Europe/Brussels")
        mock_series = pd.Series(range(100), index=idx, dtype=float, name="load_MW")

        mock_client = MagicMock()
        mock_client.query_load.return_value = mock_series

        df = download_zone(mock_client, "10YNL----------L", START, END)
        # After resampling, frequency should be hourly
        diffs = pd.Series(df.index).diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all()

    def test_query_load_called_correctly(self):
        idx = pd.date_range("2019-01-01", periods=10, freq="h", tz="Europe/Brussels")
        mock_series = pd.Series(range(10), index=idx, dtype=float, name="load_MW")

        mock_client = MagicMock()
        mock_client.query_load.return_value = mock_series

        zone_key = "10YFR-RTE------C"
        download_zone(mock_client, zone_key, START, END)
        mock_client.query_load.assert_called_once_with(
            zone_key, start=START, end=END, process_type="A16"
        )
