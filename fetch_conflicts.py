"""
fetch_conflicts.py - Builds conflict event training dataset
Output: data/training_dataset.csv
"""

import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)

print("=" * 60)
print("Building Conflict Training Dataset")
print("=" * 60)

events = [
    {"event": "Gulf War",             "country": "Iraq",        "conflict_type": "war",       "intensity": 3, "oil_dependency": 0.90, "trade_dependency": 0.40, "food_dependency": 0.20, "fertilizer_dependency": 0.05, "oil_change_pct": 45.0, "inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Medium", "risk_score": 8},
    {"event": "Afghanistan War",      "country": "Afghanistan", "conflict_type": "war",       "intensity": 3, "oil_dependency": 0.30, "trade_dependency": 0.10, "food_dependency": 0.10, "fertilizer_dependency": 0.02, "oil_change_pct": -10.0,"inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Low",    "risk_score": 5},
    {"event": "Iraq War 2003",        "country": "Iraq",        "conflict_type": "war",       "intensity": 3, "oil_dependency": 0.85, "trade_dependency": 0.30, "food_dependency": 0.15, "fertilizer_dependency": 0.03, "oil_change_pct": 28.0, "inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Medium", "risk_score": 7},
    {"event": "Libya Civil War",      "country": "Libya",       "conflict_type": "war",       "intensity": 2, "oil_dependency": 0.40, "trade_dependency": 0.20, "food_dependency": 0.10, "fertilizer_dependency": 0.02, "oil_change_pct": 22.0, "inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Low",    "risk_score": 5},
    {"event": "Syria Conflict",       "country": "Syria",       "conflict_type": "war",       "intensity": 2, "oil_dependency": 0.20, "trade_dependency": 0.10, "food_dependency": 0.10, "fertilizer_dependency": 0.01, "oil_change_pct": 5.0,  "inr_direction": "Stable",     "nifty_direction": "Stable","food_risk": "Low",   "risk_score": 3},
    {"event": "Crimea Annexation",    "country": "Russia",      "conflict_type": "sanctions", "intensity": 2, "oil_dependency": 0.15, "trade_dependency": 0.30, "food_dependency": 0.40, "fertilizer_dependency": 0.30, "oil_change_pct": -12.0,"inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Medium", "risk_score": 5},
    {"event": "Yemen War",            "country": "Yemen",       "conflict_type": "war",       "intensity": 2, "oil_dependency": 0.60, "trade_dependency": 0.20, "food_dependency": 0.30, "fertilizer_dependency": 0.05, "oil_change_pct": 8.0,  "inr_direction": "Depreciate", "nifty_direction": "Stable","food_risk": "Medium","risk_score": 5},
    {"event": "US-Iran Tensions",     "country": "Iran",        "conflict_type": "sanctions", "intensity": 2, "oil_dependency": 0.70, "trade_dependency": 0.35, "food_dependency": 0.10, "fertilizer_dependency": 0.08, "oil_change_pct": 18.0, "inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Low",    "risk_score": 6},
    {"event": "COVID Supply Shock",   "country": "China",       "conflict_type": "tension",   "intensity": 2, "oil_dependency": 0.10, "trade_dependency": 0.80, "food_dependency": 0.30, "fertilizer_dependency": 0.35, "oil_change_pct": -35.0,"inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "High",   "risk_score": 7},
    {"event": "Russia-Ukraine War",   "country": "Russia",      "conflict_type": "war",       "intensity": 3, "oil_dependency": 0.22, "trade_dependency": 0.40, "food_dependency": 0.80, "fertilizer_dependency": 0.45, "oil_change_pct": 42.0, "inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "High",   "risk_score": 9},
    {"event": "Israel-Hamas War",     "country": "Israel",      "conflict_type": "war",       "intensity": 2, "oil_dependency": 0.50, "trade_dependency": 0.20, "food_dependency": 0.10, "fertilizer_dependency": 0.03, "oil_change_pct": 7.0,  "inr_direction": "Depreciate", "nifty_direction": "Fall", "food_risk": "Medium", "risk_score": 5},
    {"event": "Red Sea Attacks",      "country": "Yemen",       "conflict_type": "tension",   "intensity": 2, "oil_dependency": 0.70, "trade_dependency": 0.60, "food_dependency": 0.40, "fertilizer_dependency": 0.20, "oil_change_pct": 10.0, "inr_direction": "Depreciate", "nifty_direction": "Stable","food_risk": "Medium","risk_score": 6},
    {"event": "Kosovo Tensions",      "country": "Serbia",      "conflict_type": "tension",   "intensity": 1, "oil_dependency": 0.05, "trade_dependency": 0.05, "food_dependency": 0.05, "fertilizer_dependency": 0.01, "oil_change_pct": 0.5,  "inr_direction": "Stable",     "nifty_direction": "Stable","food_risk": "Low",   "risk_score": 1},
    {"event": "Venezuela Crisis",     "country": "Venezuela",   "conflict_type": "sanctions", "intensity": 1, "oil_dependency": 0.05, "trade_dependency": 0.02, "food_dependency": 0.01, "fertilizer_dependency": 0.01, "oil_change_pct": 2.0,  "inr_direction": "Stable",     "nifty_direction": "Stable","food_risk": "Low",   "risk_score": 2},
    {"event": "North Korea Tensions", "country": "North Korea", "conflict_type": "tension",   "intensity": 1, "oil_dependency": 0.01, "trade_dependency": 0.01, "food_dependency": 0.01, "fertilizer_dependency": 0.00, "oil_change_pct": 1.0,  "inr_direction": "Stable",     "nifty_direction": "Stable","food_risk": "Low",   "risk_score": 1},
]

df = pd.DataFrame(events)

# Encode categoricals
df["conflict_type_enc"] = df["conflict_type"].map({"war": 3, "sanctions": 2, "tension": 1})
df["inr_label"]         = df["inr_direction"].map({"Depreciate": 0, "Stable": 1, "Appreciate": 2})
df["nifty_label"]       = df["nifty_direction"].map({"Fall": 0, "Stable": 1, "Rise": 2})
df["food_risk_label"]   = df["food_risk"].map({"Low": 0, "Medium": 1, "High": 2})

df.to_csv("data/training_dataset.csv", index=False)
print(f"  Saved {len(df)} events to data/training_dataset.csv")
print(df[["event", "country", "intensity", "oil_change_pct", "food_risk", "risk_score"]].to_string())
print("\nDone.")