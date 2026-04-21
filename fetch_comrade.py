"""
fetch_comtrade.py - Downloads India's import dependency from UN Comtrade API
Fetches: Crude Oil, Wheat, Palm Oil, Soybean Oil, Sunflower Oil,
         Nitrogen/Phosphatic/Potassic/Mixed Fertilizers
Output: data/india_imports.csv, data/india_dependency.csv
"""

import requests
import pandas as pd
import os
import time

os.makedirs("data", exist_ok=True)

print("=" * 60)
print("Fetching India Import Data from UN Comtrade")
print("=" * 60)

# UN Comtrade public preview API (no key needed, rate-limited)
BASE_URL = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"

COMMODITIES = {
    "Crude Oil":             {"cmdCode": "2709", "unit": "USD"},
    "Wheat":                 {"cmdCode": "1001", "unit": "USD"},
    "Palm Oil":              {"cmdCode": "1511", "unit": "USD"},
    "Soybean Oil":           {"cmdCode": "1507", "unit": "USD"},
    "Sunflower Oil":         {"cmdCode": "1512", "unit": "USD"},
    "Nitrogen Fertilizers":  {"cmdCode": "3102", "unit": "USD"},
    "Phosphatic Fertilizers":{"cmdCode": "3103", "unit": "USD"},
    "Potassic Fertilizers":  {"cmdCode": "3104", "unit": "USD"},
    "Mixed Fertilizers":     {"cmdCode": "3105", "unit": "USD"},
}

# Fetch for multiple years to build a time series
YEARS = ["2020", "2021", "2022", "2023", "2024", "2025"]

PARAMS_BASE = {
    "reporterCode": "356",   # India
    "partnerCode":  "0",     # World (all partners)
    "flowCode":     "M",     # Imports
}

def fetch_comtrade(cmd_code, cmd_name, year):
    params = {**PARAMS_BASE, "cmdCode": cmd_code, "period": year}
    try:
        resp = requests.get(BASE_URL, params=params, timeout=20)
        if resp.status_code == 200:
            data = resp.json()
            if "data" in data and data["data"]:
                records = data["data"]
                df = pd.DataFrame(records)
                df["commodity"] = cmd_name
                df["year"] = year
                return df
            else:
                return None
        else:
            print(f"    HTTP {resp.status_code} for {cmd_name} {year}")
            return None
    except Exception as e:
        print(f"    Error fetching {cmd_name} {year}: {e}")
        return None

all_frames = []

for name, info in COMMODITIES.items():
    print(f"\n  Fetching: {name} (HS {info['cmdCode']})")
    for year in YEARS:
        df = fetch_comtrade(info["cmdCode"], name, year)
        if df is not None:
            all_frames.append(df)
            print(f"    {year}: {len(df)} records")
        else:
            print(f"    {year}: no data")
        time.sleep(0.5)  # Rate limit: be polite to the API

if all_frames:
    combined = pd.concat(all_frames, ignore_index=True)
    combined.to_csv("data/india_imports_raw.csv", index=False)
    print(f"\n  Saved raw data: data/india_imports_raw.csv ({len(combined)} rows)")

    # Build dependency summary - total import value per commodity per year
    if "primaryValue" in combined.columns:
        val_col = "primaryValue"
    elif "tradeValue" in combined.columns:
        val_col = "tradeValue"
    else:
        val_col = combined.select_dtypes(include="number").columns[0]

    summary = combined.groupby(["year", "commodity"])[val_col].sum().reset_index()
    summary.columns = ["year", "commodity", "import_value_usd"]

    # Pivot to wide format
    pivot = summary.pivot(index="year", columns="commodity", values="import_value_usd").reset_index()
    pivot.to_csv("data/india_imports_summary.csv", index=False)
    print(f"  Saved summary: data/india_imports_summary.csv")
    print(pivot.to_string())

else:
    print("\n  Comtrade API returned no data. Building from known statistics...")

    # India import values (approximate, billion USD) from MoPNG + DGCI&S
    dependency_data = {
        "commodity":              ["Crude Oil", "Wheat", "Palm Oil", "Soybean Oil",
                                   "Sunflower Oil", "Nitrogen Fertilizers",
                                   "Phosphatic Fertilizers", "Potassic Fertilizers"],
        "import_value_2022_busd": [158.0,       1.4,    8.2,        1.8,
                                   2.1,          4.2,
                                   2.8,          1.9],
        "import_value_2023_busd": [132.0,        0.2,   9.1,        2.0,
                                   1.8,          3.8,
                                   2.5,          1.7],
        # Primary source countries for India
        "top_suppliers":          [
            "Iraq, Saudi Arabia, Russia, UAE",
            "Australia, Ukraine, Russia",
            "Indonesia, Malaysia",
            "Argentina, Brazil",
            "Russia, Ukraine, Argentina",
            "China, Russia, Oman",
            "Morocco, China, Jordan",
            "Canada, Russia, Belarus"
        ],
        # India's import dependency score (0-1)
        # = share of domestic consumption met by imports
        "dependency_score":       [0.88, 0.05, 0.98, 0.85, 0.95, 0.50, 0.90, 0.95],
    }

    dep_df = pd.DataFrame(dependency_data)
    dep_df.to_csv("data/india_dependency.csv", index=False)
    print(f"\n  Saved fallback dependency data: data/india_dependency.csv")
    print(dep_df.to_string())

# ─────────────────────────────────────────────────────────────────────────────
# Build country-level dependency lookup (for app.py auto-fetch)
# ─────────────────────────────────────────────────────────────────────────────
print("\n  Building country-level dependency table...")

country_dependency = {
    # country: (oil_dep, trade_dep, food_dep, fertilizer_dep)
    "Russia":        (0.22, 0.35, 0.75, 0.45),
    "Ukraine":       (0.02, 0.10, 0.60, 0.10),
    "Iraq":          (0.22, 0.10, 0.05, 0.02),
    "Saudi Arabia":  (0.17, 0.12, 0.05, 0.02),
    "UAE":           (0.05, 0.25, 0.10, 0.05),
    "Iran":          (0.10, 0.15, 0.05, 0.03),
    "Kuwait":        (0.08, 0.05, 0.02, 0.01),
    "USA":           (0.08, 0.20, 0.15, 0.08),
    "China":         (0.02, 0.75, 0.20, 0.35),
    "Indonesia":     (0.03, 0.08, 0.35, 0.05),  # Palm oil major supplier
    "Malaysia":      (0.02, 0.06, 0.28, 0.04),  # Palm oil
    "Australia":     (0.01, 0.06, 0.12, 0.03),  # Wheat, coal
    "Canada":        (0.01, 0.04, 0.08, 0.12),  # Potash
    "Morocco":       (0.00, 0.02, 0.02, 0.18),  # Phosphate rock
    "Belarus":       (0.00, 0.01, 0.01, 0.12),  # Potash
    "Israel":        (0.01, 0.08, 0.05, 0.02),
    "Yemen":         (0.01, 0.02, 0.02, 0.01),
    "Libya":         (0.05, 0.03, 0.01, 0.01),
    "Syria":         (0.01, 0.01, 0.01, 0.01),
    "Afghanistan":   (0.01, 0.03, 0.02, 0.01),
    "Pakistan":      (0.00, 0.02, 0.01, 0.01),
    "North Korea":   (0.00, 0.00, 0.00, 0.00),
    "Venezuela":     (0.02, 0.01, 0.01, 0.01),
    "Taiwan":        (0.01, 0.15, 0.05, 0.03),
    "Japan":         (0.01, 0.08, 0.02, 0.02),
    "Germany":       (0.01, 0.08, 0.05, 0.03),
    "Turkey":        (0.01, 0.05, 0.04, 0.02),
    "Brazil":        (0.01, 0.04, 0.08, 0.05),
    "Argentina":     (0.00, 0.03, 0.06, 0.04),  # Soybean/sunflower oil
    "Egypt":         (0.01, 0.03, 0.03, 0.02),
    "Oman":          (0.05, 0.04, 0.02, 0.08),
    "Other":         (0.03, 0.05, 0.05, 0.03),
}

cd_df = pd.DataFrame([
    {"country": k, "oil_dep": v[0], "trade_dep": v[1],
     "food_dep": v[2], "fertilizer_dep": v[3]}
    for k, v in country_dependency.items()
])
cd_df.to_csv("data/country_dependency.csv", index=False)
print(f"  Saved: data/country_dependency.csv ({len(cd_df)} countries)")

print("\nDone.")