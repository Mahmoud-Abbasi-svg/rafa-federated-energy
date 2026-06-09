"""
download_data.py  --  Download the ENTSO-E benchmark used in the RAFA paper.

Downloads hourly actual electrical load for 8 European bidding zones
(2019-01-01 to 2024-12-31) from the ENTSO-E Transparency Platform and
saves each zone as a Parquet file under:

    data/entsoe_clients/parquet/<ZONE>_load.parquet

Usage
-----
    python download_data.py --api_key YOUR_TOKEN

    # Or set the environment variable ENTSOE_API_KEY and run without --api_key:
    python download_data.py

Obtaining an API key
--------------------
    1. Register a free account at https://transparency.entsoe.eu/
    2. Go to My Account Settings → Web API Security Token
    3. Generate and copy your token

Requirements
------------
    pip install entsoe-py pandas pyarrow
"""

import argparse
import os
import time
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# ENTSO-E bidding zone codes and human-readable names
# ---------------------------------------------------------------------------
ZONES = {
    "NL":    "10YNL----------L",
    "DE_LU": "10Y1001A1001A82H",
    "FR":    "10YFR-RTE------C",
    "ES":    "10YES-REE------0",
    "PT":    "10YPT-REN------W",
    "BE":    "10YBE----------2",
    "AT":    "10YAT-APG------L",
    "PL":    "10YPL-AREA-----S",
}

START = pd.Timestamp("20190101", tz="Europe/Brussels")
END   = pd.Timestamp("20250101", tz="Europe/Brussels")   # exclusive upper bound

OUT_DIR = Path(__file__).resolve().parent / "data" / "entsoe_clients" / "parquet"


def download_zone(client, zone_key: str, zone_name: str,
                  start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Download hourly actual load for one zone and return a tidy DataFrame."""
    print(f"  Downloading {zone_name} ({zone_key}) ...", end=" ", flush=True)
    raw = client.query_load(
        zone_key,
        start=start,
        end=end,
        process_type="A16",   # Realised / Actual
    )
    if raw is None or (hasattr(raw, "empty") and raw.empty):
        raise ValueError(
            f"ENTSO-E API returned no data for zone '{zone_name}' ({zone_key}). "
            f"Check that the zone code is correct and the date range has data."
        )
    # raw is a Series with a DatetimeTZAware index
    df = raw.rename("load_MW").to_frame()
    df.index.name = "utc_time"
    df.index = df.index.tz_convert("UTC")
    df = df.resample("h").mean()   # ensure hourly cadence (forward-fill done later)
    if df["load_MW"].isna().all():
        raise ValueError(
            f"All values are NaN for zone '{zone_name}' after resampling. "
            f"The downloaded data may be corrupt or empty."
        )
    print(f"  {len(df):,} rows  ({df.index.min().date()} to {df.index.max().date()})")
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Download ENTSO-E hourly load data for the RAFA benchmark."
    )
    parser.add_argument(
        "--api_key",
        default=os.environ.get("ENTSOE_API_KEY", ""),
        help="ENTSO-E API security token. Alternatively set ENTSOE_API_KEY env var.",
    )
    parser.add_argument(
        "--zones",
        nargs="+",
        default=list(ZONES.keys()),
        choices=list(ZONES.keys()),
        help="Which zones to download (default: all 8).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=2.0,
        help="Seconds to wait between zone requests (default 2 s; be polite to the API).",
    )
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit(
            "ERROR: No API key provided.\n"
            "  Pass it via --api_key YOUR_TOKEN or set the ENTSOE_API_KEY environment variable.\n"
            "  Register for free at https://transparency.entsoe.eu/"
        )

    try:
        from entsoe import EntsoePandasClient
    except ImportError:
        raise SystemExit(
            "ERROR: entsoe-py is not installed.\n"
            "  Run: pip install entsoe-py"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entsoe_client = EntsoePandasClient(api_key=args.api_key)

    print(f"\nDownloading {len(args.zones)} zone(s) → {OUT_DIR}\n")

    failed = []
    for name in args.zones:
        zone_key = ZONES[name]
        out_path = OUT_DIR / f"{name}_load.parquet"

        if out_path.exists():
            print(f"  {name}: already exists at {out_path} — skipping. "
                  f"Delete the file to re-download.")
            continue

        try:
            df = download_zone(entsoe_client, zone_key, name, START, END)
            df.to_parquet(out_path, compression="snappy")
            print(f"    Saved → {out_path}")
        except Exception as exc:
            print(f"    FAILED ({name}): {type(exc).__name__}: {exc}")
            failed.append(name)

        time.sleep(args.sleep)

    print("\n" + "=" * 55)
    if failed:
        print(f"ERROR: {len(failed)} zone(s) failed: {failed}")
        print("Re-run the script to retry, or check the ENTSO-E portal.")
        # Print summary before exiting so partial progress is visible
        print("\nSummary of downloaded files:")
        for name in args.zones:
            p = OUT_DIR / f"{name}_load.parquet"
            if p.exists():
                df = pd.read_parquet(p)
                print(f"  {name:6s}: {len(df):,} rows  | "
                      f"missing={df['load_MW'].isna().sum()}  | "
                      f"{df.index.min().date()} to {df.index.max().date()}")
        raise SystemExit(1)
    else:
        print("All zones downloaded successfully.")

    # Quick sanity check
    print("\nSummary of downloaded files:")
    for name in args.zones:
        p = OUT_DIR / f"{name}_load.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            print(f"  {name:6s}: {len(df):,} rows  | "
                  f"missing={df['load_MW'].isna().sum()}  | "
                  f"{df.index.min().date()} to {df.index.max().date()}")


if __name__ == "__main__":
    main()
