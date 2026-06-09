"""Unit tests for ablation.py — grid definitions, helpers, and CLI parsing."""

import pandas as pd
import pytest

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ablation import (
    DEFAULTS,
    ABLATION_GROUPS,
    GROUP_ALIASES,
    variant_tag,
    extract_final_row,
)


# ======================================================================
# Ablation grid definitions
# ======================================================================

class TestAblationGrid:
    def test_defaults_keys(self):
        expected_keys = {
            "rounds", "epochs", "lr", "proj_dim", "window",
            "tau_alpha", "beta", "persist_q", "reset_q",
            "personalise_epochs", "device",
        }
        assert set(DEFAULTS.keys()) == expected_keys

    def test_defaults_values(self):
        assert DEFAULTS["rounds"] == 100
        assert DEFAULTS["epochs"] == 5
        assert DEFAULTS["proj_dim"] == 256
        assert DEFAULTS["beta"] == 0.5
        assert DEFAULTS["window"] == 10
        assert DEFAULTS["personalise_epochs"] == 5

    def test_four_ablation_groups(self):
        assert len(ABLATION_GROUPS) == 4

    def test_group_keys(self):
        expected = {"A_beta", "B_proj_dim", "C_window", "D_pers_epochs"}
        assert set(ABLATION_GROUPS.keys()) == expected

    def test_beta_sweep_values(self):
        assert ABLATION_GROUPS["A_beta"]["beta"] == [0.1, 0.5, 1.0, 2.0]

    def test_proj_dim_sweep_values(self):
        assert ABLATION_GROUPS["B_proj_dim"]["proj_dim"] == [64, 128, 256, 512]

    def test_window_sweep_values(self):
        assert ABLATION_GROUPS["C_window"]["window"] == [5, 10, 20, 40]

    def test_pers_epochs_sweep_values(self):
        assert ABLATION_GROUPS["D_pers_epochs"]["personalise_epochs"] == [0, 1, 3, 5, 10]

    def test_defaults_present_in_sweeps(self):
        """Each sweep should include the default value."""
        assert DEFAULTS["beta"] in ABLATION_GROUPS["A_beta"]["beta"]
        assert DEFAULTS["proj_dim"] in ABLATION_GROUPS["B_proj_dim"]["proj_dim"]
        assert DEFAULTS["window"] in ABLATION_GROUPS["C_window"]["window"]
        assert DEFAULTS["personalise_epochs"] in ABLATION_GROUPS["D_pers_epochs"]["personalise_epochs"]


# ======================================================================
# GROUP_ALIASES
# ======================================================================

class TestGroupAliases:
    def test_alias_count(self):
        assert len(GROUP_ALIASES) == 4

    def test_alias_mapping(self):
        assert GROUP_ALIASES["A"] == "A_beta"
        assert GROUP_ALIASES["B"] == "B_proj_dim"
        assert GROUP_ALIASES["C"] == "C_window"
        assert GROUP_ALIASES["D"] == "D_pers_epochs"

    def test_all_aliases_point_to_valid_groups(self):
        for alias, full_key in GROUP_ALIASES.items():
            assert full_key in ABLATION_GROUPS


# ======================================================================
# variant_tag
# ======================================================================

class TestVariantTag:
    def test_single_override_beta(self):
        assert variant_tag({"beta": 0.5}) == "b0.5"

    def test_single_override_proj_dim(self):
        assert variant_tag({"proj_dim": 256}) == "d256"

    def test_single_override_window(self):
        assert variant_tag({"window": 10}) == "W10"

    def test_single_override_pers_epochs(self):
        assert variant_tag({"personalise_epochs": 5}) == "Ep5"

    def test_unknown_key_uses_raw_name(self):
        assert variant_tag({"some_param": 42}) == "some_param42"

    def test_multiple_overrides(self):
        tag = variant_tag({"beta": 1.0, "proj_dim": 128})
        assert "b1.0" in tag
        assert "d128" in tag

    def test_empty_overrides(self):
        assert variant_tag({}) == ""


# ======================================================================
# extract_final_row
# ======================================================================

class TestExtractFinalRow:
    def test_returns_last_row(self):
        df = pd.DataFrame({
            "round": [10, 20, 30],
            "avg_test_mae": [100.0, 90.0, 85.0],
        })
        result = extract_final_row(df)
        assert result["round"] == 30
        assert result["avg_test_mae"] == 85.0

    def test_returns_dict(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
        result = extract_final_row(df)
        assert isinstance(result, dict)

    def test_single_row(self):
        df = pd.DataFrame({"x": [42]})
        result = extract_final_row(df)
        assert result["x"] == 42
