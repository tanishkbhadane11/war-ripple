"""
feature_engineering.py - Builds ML-ready feature matrix
Sources: training_dataset.csv, fao_food_indices.csv, fertilizer_prices.csv
Output: data/features.csv
"""

import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

GEO_REGION_ENC = {
    "Middle East": 1, "Europe": 2, "Asia": 3, "Americas": 4, "Africa": 5
}

print("=" * 60)
print("WarRipple Global - Feature Engineering (Russia-Ukraine Impact)")
print("=" * 60)

# ── Load base training dataset ────────────────────────────────────────────────
print("\n[1/6] Loading country impact training dataset...")
df = pd.read_csv("data/training_dataset.csv")
print(f"  {len(df)} country impact events loaded")

# ── Conflict encoding ─────────────────────────────────────────────────────────
print("\n[2/6] Conflict severity features...")
if "conflict_type_enc" not in df.columns:
    df["conflict_type_enc"] = df["conflict_type"].map(
        {"war": 3, "sanctions": 2, "tension": 1}
    ).fillna(1)
df["conflict_severity"] = df["intensity"] * df["conflict_type_enc"]

# Geographic region encoding
if "geo_region" in df.columns:
    df["geo_region_enc"] = df["geo_region"].map(GEO_REGION_ENC).fillna(3)
else:
    df["geo_region_enc"] = 3  # default: Asia

print(f"  Severity range: {df['conflict_severity'].min()} to {df['conflict_severity'].max()}")
print(f"  Geo regions: {df['geo_region'].value_counts().to_dict() if 'geo_region' in df.columns else 'N/A'}")

# ── Dependency scores ─────────────────────────────────────────────────────────
print("\n[3/6] Country dependency scores (Russia/Ukraine exposure)...")
df["oil_dependency_index"]    = df["oil_dependency"].clip(0, 1)
df["trade_dependency_score"]  = df["trade_dependency"].clip(0, 1)
df["food_exposure_score"]     = df["food_dependency"].clip(0, 1)
df["fertilizer_exposure"]     = df["fertilizer_dependency"].clip(0, 1) if "fertilizer_dependency" in df.columns else 0.1

# Composite dependency
df["country_dependency_composite"] = (
    df["oil_dependency_index"]   * 0.35 +
    df["trade_dependency_score"] * 0.30 +
    df["food_exposure_score"]    * 0.22 +
    df["fertilizer_exposure"]    * 0.13
)
print(f"  Composite range: {df['country_dependency_composite'].min():.2f} to {df['country_dependency_composite'].max():.2f}")
print(f"  Fertilizer range: {df['fertilizer_exposure'].min():.2f} to {df['fertilizer_exposure'].max():.2f}")

# ── FAO food sub-index features ───────────────────────────────────────────────
print("\n[4/6] FAO food sub-index features...")
try:
    fao = pd.read_csv("data/fao_food_indices.csv")
    fao["date"] = pd.to_datetime(fao["date"])
    fao = fao.sort_values("date")

    for col, out_col in [("Cereals", "cereals_trend"), ("Vegetable Oils", "vegetable_oils_trend"), ("Sugar", "sugar_trend")]:
        if col in fao.columns and len(fao) >= 3:
            trend = fao[col].pct_change(3).iloc[-1] * 100
            df[out_col] = round(trend, 2)
            print(f"  {col} 3m trend: {trend:.1f}%")
        else:
            df[out_col] = 0.0
    print(f"  FAO data: {len(fao)} monthly observations (up to {fao['date'].max().strftime('%b %Y')})")
except FileNotFoundError:
    print("  fao_food_indices.csv not found - using zeros")
    df["cereals_trend"] = 0.0
    df["vegetable_oils_trend"] = 0.0
    df["sugar_trend"] = 0.0

# ── Fertilizer price features ─────────────────────────────────────────────────
print("\n[5/6] Fertilizer price features...")
try:
    fert = pd.read_csv("data/fertilizer_prices.csv", parse_dates=["date"])
    fert = fert.sort_values("date")
    if "Urea_usd_tonne" in fert.columns and len(fert) >= 3:
        urea_trend = fert["Urea_usd_tonne"].pct_change(3).iloc[-1] * 100
        dap_trend  = fert["DAP_usd_tonne"].pct_change(3).iloc[-1] * 100 if "DAP_usd_tonne" in fert.columns else 0
        df["urea_price_trend"] = round(urea_trend, 2)
        df["dap_price_trend"]  = round(dap_trend, 2)
        print(f"  Urea 3m trend: {urea_trend:.1f}%  |  DAP 3m trend: {dap_trend:.1f}%")
        print(f"  Fertilizer data: {len(fert)} monthly obs (up to {fert['date'].max().strftime('%b %Y')})")
    else:
        df["urea_price_trend"] = 0.0
        df["dap_price_trend"]  = 0.0
except FileNotFoundError:
    print("  fertilizer_prices.csv not found - using zeros")
    df["urea_price_trend"] = 0.0
    df["dap_price_trend"]  = 0.0

# ── Target labels ─────────────────────────────────────────────────────────────
print("\n[6/6] Encoding target labels...")
df["target_oil_change"]    = df["oil_change_pct"]
df["target_currency_risk"] = df["currency_risk"].map({"Depreciate": 0, "Stable": 1, "Appreciate": 2})
df["target_market_risk"]   = df["market_risk"].map({"Fall": 0, "Stable": 1, "Rise": 2})
df["target_food_risk"]     = df["food_risk"].map({"Low": 0, "Medium": 1, "High": 2})
df["target_risk_score"]    = df["risk_score"]

# ── Save ──────────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "intensity", "conflict_type_enc", "conflict_severity",
    "geo_region_enc",
    "oil_dependency_index", "trade_dependency_score",
    "food_exposure_score", "fertilizer_exposure",
    "country_dependency_composite",
    "cereals_trend", "vegetable_oils_trend", "sugar_trend",
    "urea_price_trend", "dap_price_trend",
    "target_oil_change", "target_currency_risk", "target_market_risk",
    "target_food_risk", "target_risk_score",
    "event", "country", "conflict_type",
]

feature_df = df[[c for c in FEATURE_COLS if c in df.columns]].copy()
feature_df.to_csv("data/features.csv", index=False)

print(f"\n  Feature matrix: {feature_df.shape[0]} rows × {feature_df.shape[1]} columns")
print(f"  Saved to data/features.csv")
print(f"\n  Feature summary:")
for col in [c for c in FEATURE_COLS if c in feature_df.columns and "target" not in c and c not in ["event","country","conflict_type"]]:
    print(f"    {col:<35} min={feature_df[col].min():.3f}  max={feature_df[col].max():.3f}  std={feature_df[col].std():.3f}")
print("\n" + "=" * 60)
print("Feature engineering complete. Run: python train_all.py")