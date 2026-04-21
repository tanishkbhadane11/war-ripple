"""
validate_russia_ukraine.py - Case study validation against real outcomes
"""

import pandas as pd
import joblib

print("=" * 60)
print("WarRipple India - Case Study Validation")
print("Russia-Ukraine War (February 24, 2022)")
print("=" * 60)

energy_bundle  = joblib.load("models/energy_model.joblib")
economy_bundle = joblib.load("models/economy_model.joblib")
food_bundle    = joblib.load("models/food_model.joblib")

INR_LABELS  = economy_bundle["inr_labels"]
NIFTY_LABELS= economy_bundle["nifty_labels"]
RISK_LABELS = food_bundle["risk_labels"]
COMMODITIES = food_bundle["affected_commodities"]

def make_input(features, vals):
    row = {f: vals.get(f, 0) for f in features}
    return pd.DataFrame([row])

BASE = {
    "intensity": 3, "conflict_type_enc": 3, "conflict_severity": 9,
    "geo_region_enc": 2,
    "oil_dependency_index": 0.22, "trade_dependency_score": 0.40,
    "food_exposure_score": 0.80, "fertilizer_exposure": 0.45,
    "india_dependency_composite": 0.47,
    "urea_price_trend": 0.0, "dap_price_trend": 0.0,
    "cereals_trend": 0.0, "vegetable_oils_trend": 0.0,
}

oil_pred   = energy_bundle["model"].predict(make_input(energy_bundle["features"], BASE))[0]
inr_code   = economy_bundle["inr_model"].predict(make_input(economy_bundle["features"], BASE))[0]
nifty_code = economy_bundle["nifty_model"].predict(make_input(economy_bundle["features"], BASE))[0]
food_code  = food_bundle["model"].predict(make_input(food_bundle["features"], BASE))[0]

inr_label   = INR_LABELS[inr_code]
nifty_label = NIFTY_LABELS[nifty_code]
food_label  = RISK_LABELS[food_code]

risk_score = round(
    (min(abs(oil_pred)/5, 10) * 0.35) +
    ({"Depreciate":8,"Stable":3,"Appreciate":1}[inr_label] * 0.25) +
    ({"Fall":8,"Stable":3,"Rise":1}[nifty_label] * 0.20) +
    ({"High":9,"Medium":5,"Low":2}[food_label] * 0.20), 1
)

print(f"""
PREDICTIONS
-----------
Oil price change : {oil_pred:+.1f}%
INR direction    : {inr_label}
NIFTY direction  : {nifty_label}
Food risk        : {food_label}
Commodities      : {", ".join(COMMODITIES[food_code]) or "None"}
India Risk Score : {risk_score} / 10
""")

results = [
    ("Oil price change", f"{oil_pred:+.1f}%", "+42% (Feb-Mar 2022)",    abs(oil_pred) > 15),
    ("INR direction",    inr_label,            "Depreciate (Rs76->77+)", inr_label == "Depreciate"),
    ("NIFTY direction",  nifty_label,          "Fall (-10% in 3 weeks)", nifty_label == "Fall"),
    ("Food risk",        food_label,           "High (wheat ban)",       food_label == "High"),
]

print("-" * 60)
print("PREDICTED vs ACTUAL")
print("-" * 60)
for metric, pred, actual, correct in results:
    status = "CORRECT" if correct else "INCORRECT"
    print(f"  {metric:<20} {str(pred):<14} {actual:<32} [{status}]")

correct_count = sum(1 for *_,c in results if c)
print(f"\n  Accuracy: {correct_count}/{len(results)} = {correct_count/len(results):.0%}")
print("\nDone. Run: streamlit run app.py")