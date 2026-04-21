"""
train_energy.py - XGBoost Regressor for oil/energy price change prediction
Input:  data/features.csv
Output: models/energy_model.joblib
"""

import pandas as pd
import numpy as np
import joblib, os, time
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor

os.makedirs("models", exist_ok=True)
t0 = time.time()

print("=" * 60)
print("Energy Model - XGBoost Regressor (Russia-Ukraine Global)")
print("=" * 60)

df = pd.read_csv("data/features.csv")

FEATURES = [c for c in [
    "intensity", "conflict_type_enc", "conflict_severity",
    "geo_region_enc",
    "oil_dependency_index", "trade_dependency_score",
    "food_exposure_score", "fertilizer_exposure",
    "country_dependency_composite",
    "urea_price_trend", "dap_price_trend",
] if c in df.columns]

X = df[FEATURES]
y = df["target_oil_change"]

print(f"\n  Dataset: {len(X)} samples, {len(FEATURES)} features")

# ── GridSearchCV (LOO compatible) ─────────────────────────────────────────────
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth":    [2, 3, 4],
    "learning_rate":[0.05, 0.1, 0.2],
    "subsample":    [0.7, 0.9],
}
loo = LeaveOneOut()

base = XGBRegressor(random_state=42, verbosity=0)
gs = GridSearchCV(base, param_grid, cv=loo,
                  scoring="neg_mean_absolute_error", n_jobs=-1)
gs.fit(X, y)
best_params = gs.best_params_
print(f"\n  Best params: {best_params}")
print(f"  LOO CV MAE: {-gs.best_score_:.2f}%")

# ── Final model ───────────────────────────────────────────────────────────────
model = XGBRegressor(**best_params, random_state=42, verbosity=0)
model.fit(X, y)
pred = model.predict(X)
train_mae = mean_absolute_error(y, pred)
train_r2  = r2_score(y, pred)
print(f"  Train MAE:  {train_mae:.2f}%")
print(f"  Train R²:   {train_r2:.3f}")

print("\n  Feature importances:")
for feat, score in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]):
    bar = "#" * int(score * 40)
    print(f"    {feat:<35} {bar if bar else '-':10} {score:.3f}")

joblib.dump({"model": model, "features": FEATURES,
             "train_mae": train_mae, "best_params": best_params},
            "models/energy_model.joblib")
print("\n  Saved: models/energy_model.joblib")

# ── Germany sanity test ────────────────────────────────────────────────────────
test_vals = {
    "intensity": 3, "conflict_type_enc": 3, "conflict_severity": 9,
    "geo_region_enc": 2, "oil_dependency_index": 0.65,
    "trade_dependency_score": 0.35, "food_exposure_score": 0.15,
    "fertilizer_exposure": 0.12, "country_dependency_composite": 0.43,
    "urea_price_trend": 0.0, "dap_price_trend": 0.0,
}
test = pd.DataFrame([{f: test_vals.get(f, 0) for f in FEATURES}])
print(f"\n  Germany gas crisis test: {model.predict(test)[0]:+.1f}% (expected: ~+38%)")
print(f"\n  Done in {time.time()-t0:.1f}s")