"""
train_economy.py - Random Forest Classifier for Currency Risk + Market Impact
Input:  data/features.csv
Output: models/economy_model.joblib
"""

import pandas as pd
import joblib, os, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, LeaveOneOut
from sklearn.metrics import classification_report, accuracy_score

os.makedirs("models", exist_ok=True)
t0 = time.time()

print("=" * 60)
print("Economy Model - Random Forest Classifier (Russia-Ukraine Global)")
print("=" * 60)

df = pd.read_csv("data/features.csv")

FEATURES = [c for c in [
    "intensity", "conflict_type_enc", "conflict_severity",
    "geo_region_enc",
    "oil_dependency_index", "trade_dependency_score",
    "food_exposure_score", "fertilizer_exposure",
    "country_dependency_composite",
] if c in df.columns]

X              = df[FEATURES]
y_currency     = df["target_currency_risk"]
y_market       = df["target_market_risk"]

CURRENCY_LABELS = {0: "Depreciate", 1: "Stable", 2: "Appreciate"}
MARKET_LABELS   = {0: "Fall",       1: "Stable", 2: "Rise"}

print(f"\n  Dataset: {len(X)} samples, {len(FEATURES)} features")
print(f"  Currency classes:  {sorted(y_currency.unique().tolist())} -> {[CURRENCY_LABELS[c] for c in sorted(y_currency.unique())]}")
print(f"  Market classes:    {sorted(y_market.unique().tolist())}   -> {[MARKET_LABELS[c]   for c in sorted(y_market.unique())]}")

loo = LeaveOneOut()

param_grid = {
    "n_estimators":      [50, 100, 200],
    "max_depth":         [3, 4, 5, None],
    "min_samples_split": [2, 3],
}

def train_clf(X, y, labels, name):
    print(f"\n  [{name}] GridSearch CV...")
    base = RandomForestClassifier(random_state=42, class_weight="balanced")
    gs = GridSearchCV(base, param_grid, cv=loo, scoring="accuracy", n_jobs=-1)
    gs.fit(X, y)
    print(f"    Best params:   {gs.best_params_}")
    print(f"    LOO CV Acc:    {gs.best_score_:.2%}")
    model = RandomForestClassifier(**gs.best_params_, random_state=42, class_weight="balanced")
    model.fit(X, y)
    pred = model.predict(X)
    print(f"    Train Acc:     {accuracy_score(y, pred):.2%}")
    classes = sorted(y.unique())
    print(classification_report(y, pred, labels=classes,
          target_names=[labels[c] for c in classes], zero_division=0))
    return model

currency_model = train_clf(X, y_currency, CURRENCY_LABELS, "Currency Risk")
market_model   = train_clf(X, y_market,   MARKET_LABELS,   "Market Impact")

joblib.dump({
    "currency_model":  currency_model,
    "market_model":    market_model,
    "features":        FEATURES,
    "currency_labels": CURRENCY_LABELS,
    "market_labels":   MARKET_LABELS,
    # Legacy aliases so app.py can load either key name gracefully
    "inr_model":       currency_model,
    "nifty_model":     market_model,
    "inr_labels":      CURRENCY_LABELS,
    "nifty_labels":    MARKET_LABELS,
}, "models/economy_model.joblib")
print("  Saved: models/economy_model.joblib")
print(f"\n  Done in {time.time()-t0:.1f}s")