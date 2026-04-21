"""
fetch_oil_eia.py - Downloads daily Brent + WTI crude oil prices from EIA API
Output: data/oil_prices_daily.csv
"""

import requests
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

EIA_URL = (
    "https://api.eia.gov/v2/petroleum/pri/spt/data/"
    "?frequency=daily"
    "&data[0]=value"
    "&facets[series][]=RBRTE"
    "&facets[series][]=RWTC"
    "&sort[0][column]=period"
    "&sort[0][direction]=desc"
    "&offset=0"
    "&length=5000"
)

# NOTE: EIA API requires a free API key for full access
# Register at: https://www.eia.gov/opendata/register.php
# Then set your key below or as environment variable EIA_API_KEY
import os
EIA_API_KEY = os.environ.get("EIA_API_KEY", "YOUR_EIA_API_KEY_HERE")

print("=" * 60)
print("Fetching EIA Oil Prices (Brent + WTI)")
print("=" * 60)

try:
    url_with_key = EIA_URL + f"&api_key={EIA_API_KEY}"

    if EIA_API_KEY == "YOUR_EIA_API_KEY_HERE":
        raise ValueError("EIA API key not set. Falling back to yfinance.")

    print("  Calling EIA API...")
    resp = requests.get(url_with_key, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    records = data["response"]["data"]
    df = pd.DataFrame(records)
    df = df.rename(columns={"period": "date", "value": "price_usd", "series-description": "series"})
    df["date"] = pd.to_datetime(df["date"])

    # Pivot to wide format: one column per series
    brent = df[df["series-description"].str.contains("Brent", na=False)][["date", "price_usd"]].copy()
    wti   = df[df["series-description"].str.contains("WTI",   na=False)][["date", "price_usd"]].copy()
    brent.columns = ["date", "brent_usd"]
    wti.columns   = ["date", "wti_usd"]

    merged = pd.merge(brent, wti, on="date", how="outer").sort_values("date")
    merged["avg_price"] = merged[["brent_usd","wti_usd"]].mean(axis=1)
    merged["brent_change_pct"] = merged["brent_usd"].pct_change() * 100
    merged["wti_change_pct"]   = merged["wti_usd"].pct_change() * 100

    merged.to_csv("data/oil_prices_daily.csv", index=False)
    print(f"  Saved {len(merged)} rows to data/oil_prices_daily.csv")
    print(merged.tail(5).to_string())

except Exception as e:
    print(f"  EIA API failed: {e}")
    print("  Falling back to yfinance (BZ=F = Brent, CL=F = WTI)...")

    import yfinance as yf

    brent = yf.download("BZ=F", start="2000-01-01", auto_adjust=True, progress=False)
    wti   = yf.download("CL=F", start="2000-01-01", auto_adjust=True, progress=False)

    brent = brent[["Close"]].reset_index()
    brent.columns = ["date", "brent_usd"]
    wti   = wti[["Close"]].reset_index()
    wti.columns   = ["date", "wti_usd"]

    merged = pd.merge(brent, wti, on="date", how="outer").sort_values("date")
    merged["avg_price"]        = merged[["brent_usd","wti_usd"]].mean(axis=1)
    merged["brent_change_pct"] = merged["brent_usd"].pct_change() * 100
    merged["wti_change_pct"]   = merged["wti_usd"].pct_change() * 100

    merged.to_csv("data/oil_prices_daily.csv", index=False)
    print(f"  Saved {len(merged)} rows to data/oil_prices_daily.csv")
    print(merged.tail(5).to_string())

# Also create monthly version for model training
df_daily = pd.read_csv("data/oil_prices_daily.csv", parse_dates=["date"])
df_monthly = df_daily.set_index("date").resample("ME").agg({
    "brent_usd": "last",
    "wti_usd": "last",
    "avg_price": "mean",
    "brent_change_pct": "sum",
    "wti_change_pct": "sum",
}).reset_index()
df_monthly.to_csv("data/oil_prices_monthly.csv", index=False)
print(f"\n  Also saved monthly version: data/oil_prices_monthly.csv ({len(df_monthly)} rows)")
print("\nDone.")