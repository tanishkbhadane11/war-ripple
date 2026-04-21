"""
fetch_economy.py - Downloads INR/USD and NIFTY 50 from Yahoo Finance
Output: data/inr_usd.csv, data/nifty.csv
"""

import yfinance as yf
import pandas as pd
import os

os.makedirs("data", exist_ok=True)

START = "2000-01-01"

print("=" * 60)
print("Fetching Economy Data (INR/USD + NIFTY 50)")
print("=" * 60)

# INR/USD
print("\nFetching INR/USD...")
inr = yf.download("INRUSD=X", start=START, auto_adjust=True, progress=False)
inr = inr[["Close"]].reset_index()
inr.columns = ["date", "inr_per_usd"]
inr["date"] = pd.to_datetime(inr["date"])
inr = inr.sort_values("date")
inr_monthly = inr.set_index("date").resample("ME").last().reset_index()
inr_monthly["inr_change_pct"] = inr_monthly["inr_per_usd"].pct_change() * 100
inr_monthly["inr_direction"] = inr_monthly["inr_change_pct"].apply(
    lambda x: "Depreciate" if x > 0 else ("Appreciate" if x < 0 else "Stable")
)
inr_monthly.to_csv("data/inr_usd.csv", index=False)
print(f"  Saved {len(inr_monthly)} rows to data/inr_usd.csv")

# NIFTY 50
print("\nFetching NIFTY 50...")
nifty = yf.download("^NSEI", start=START, auto_adjust=True, progress=False)
nifty = nifty[["Close"]].reset_index()
nifty.columns = ["date", "nifty_close"]
nifty["date"] = pd.to_datetime(nifty["date"])
nifty = nifty.sort_values("date")
nifty_monthly = nifty.set_index("date").resample("ME").last().reset_index()
nifty_monthly["nifty_change_pct"] = nifty_monthly["nifty_close"].pct_change() * 100
nifty_monthly["nifty_direction"] = nifty_monthly["nifty_change_pct"].apply(
    lambda x: "Rise" if x > 0 else ("Fall" if x < 0 else "Stable")
)
nifty_monthly.to_csv("data/nifty.csv", index=False)
print(f"  Saved {len(nifty_monthly)} rows to data/nifty.csv")

print("\nDone.")