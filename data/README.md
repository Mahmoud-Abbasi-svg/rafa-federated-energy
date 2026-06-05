# Data

The ENTSO-E load data used in the paper is **not included** in this repository because it is sourced from a third-party platform.

## How to obtain the data

Run the provided download script:

```bash
python download_data.py --api_key YOUR_TOKEN
```

This will populate `data/entsoe_clients/parquet/` with 16 Parquet files (one load series + one regime stats file per bidding zone).

### Getting an API key

1. Register a free account at <https://transparency.entsoe.eu/>
2. Go to **My Account Settings → Web API Security Token**
3. Generate and copy your token

### What gets downloaded

| File | Contents |
|---|---|
| `NL_load.parquet` | Netherlands — hourly actual load, 2019–2024 |
| `DE_LU_load.parquet` | Germany-Luxembourg — hourly actual load, 2019–2024 |
| `FR_load.parquet` | France — hourly actual load, 2019–2024 |
| `ES_load.parquet` | Spain — hourly actual load, 2019–2024 |
| `PT_load.parquet` | Portugal — hourly actual load, 2019–2024 |
| `BE_load.parquet` | Belgium — hourly actual load, 2019–2024 |
| `AT_load.parquet` | Austria — hourly actual load, 2019–2024 |
| `PL_load.parquet` | Poland — hourly actual load, 2019–2024 |

Each file has two columns: `utc_time` (index, UTC-aware) and `load_MW` (float).

## Data licence

Data sourced from the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) under their [Terms and Conditions](https://transparency.entsoe.eu/content/static_content/Static%20content/web%20api/Guide.html).
Commercial use may require a separate licence agreement with ENTSO-E.
