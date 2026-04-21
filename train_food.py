"""
train_food.py - Random Forest Classifier for food disruption risk
Input:  data/features.csv
Output: models/food_model.joblib
"""

import pandas as pd
import joblib, os, time
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.metrics import classification_report, accuracy_score

os.makedirs("models", exist_ok=True)
t0 = time.time()

print("=" * 60)
print("Food Security Model - Random Forest Classifier (Russia-Ukraine Global)")
print("=" * 60)

df = pd.read_csv("data/features.csv")

FEATURES = [c for c in [
    "intensity", "conflict_type_enc", "conflict_severity",
    "geo_region_enc",
    "food_exposure_score", "fertilizer_exposure",
    "trade_dependency_score", "country_dependency_composite",
    "cereals_trend", "vegetable_oils_trend",
    "urea_price_trend", "dap_price_trend",
] if c in df.columns]

X = df[FEATURES]
y = df["target_food_risk"]

RISK_LABELS = {0: "Low", 1: "Medium", 2: "High"}
AFFECTED_COMMODITIES = {
    0: [],
    1: ["Wheat", "Sunflower oil"],
    2: ["Wheat", "Sunflower oil", "Fertilizers", "Corn"],
}

print(f"\n  Dataset: {len(X)} samples, {len(FEATURES)} features")
print(f"  Risk distribution: {y.value_counts().sort_index().to_dict()}")

# Filter out zero-variance features
zero_var = [c for c in FEATURES if df[c].std() == 0]
if zero_var:
    print(f"\n  [!] Dropping zero-variance features: {zero_var}")
    FEATURES = [c for c in FEATURES if c not in zero_var]
    X = df[FEATURES]

loo = LeaveOneOut()
param_grid = {
    "n_estimators":      [50, 100, 200],
    "max_depth":         [3, 4, 5, None],
    "min_samples_split": [2, 3],
}

base = RandomForestClassifier(random_state=42, class_weight="balanced")
gs = GridSearchCV(base, param_grid, cv=loo, scoring="accuracy", n_jobs=-1)
gs.fit(X, y)
print(f"\n  Best params:  {gs.best_params_}")
print(f"  LOO CV Acc:   {gs.best_score_:.2%}")

model = RandomForestClassifier(**gs.best_params_, random_state=42, class_weight="balanced")
model.fit(X, y)
pred = model.predict(X)
print(f"  Train Acc:    {accuracy_score(y, pred):.2%}")

classes = sorted(y.unique())
print(classification_report(y, pred, labels=classes,
      target_names=[RISK_LABELS[c] for c in classes], zero_division=0))

print("  Feature importances:")
for feat, score in sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1]):
    bar = "#" * int(score * 40)
    print(f"    {feat:<35} {bar if bar else '-':10} {score:.3f}")

joblib.dump({
    "model": model, "features": FEATURES,
    "risk_labels": RISK_LABELS,
    "affected_commodities": AFFECTED_COMMODITIES,
}, "models/food_model.joblib")
print("\n  Saved: models/food_model.joblib")
print(f"\n  Done in {time.time()-t0:.1f}s")