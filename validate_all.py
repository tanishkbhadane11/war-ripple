"""
validate_all.py - Comprehensive model validation
  Part 1: LOO (Leave-One-Out) report across all 20 training events
  Part 2: Held-out test set - 5 events never seen during training
Run: python validate_all.py
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneOut
from xgboost import XGBRegressor

# ── Load trained models & data ─────────────────────────────────────────────────
energy_bundle  = joblib.load("models/energy_model.joblib")
economy_bundle = joblib.load("models/economy_model.joblib")
food_bundle    = joblib.load("models/food_model.joblib")

INR_LABELS   = economy_bundle["inr_labels"]
NIFTY_LABELS = economy_bundle["nifty_labels"]
RISK_LABELS  = food_bundle["risk_labels"]

feat_df  = pd.read_csv("data/features.csv")
train_df = pd.read_csv("data/training_dataset.csv")

GEO_REGION_ENC = {"Middle East": 1, "Europe": 2, "Asia": 3, "Americas": 4, "Africa": 5}

def make_input(features, vals):
    return pd.DataFrame([{f: vals.get(f, 0) for f in features}])

def row_to_vals(row):
    """Convert a features.csv row to a prediction-ready dict."""
    return {
        "intensity":               row["intensity"],
        "conflict_type_enc":       row["conflict_type_enc"],
        "conflict_severity":       row["conflict_severity"],
        "geo_region_enc":          row.get("geo_region_enc", 3),
        "oil_dependency_index":    row["oil_dependency_index"],
        "trade_dependency_score":  row["trade_dependency_score"],
        "food_exposure_score":     row["food_exposure_score"],
        "fertilizer_exposure":     row["fertilizer_exposure"],
        "india_dependency_composite": row["india_dependency_composite"],
        "urea_price_trend":        row.get("urea_price_trend", 0),
        "dap_price_trend":         row.get("dap_price_trend", 0),
        "cereals_trend":           row.get("cereals_trend", 0),
        "vegetable_oils_trend":    row.get("vegetable_oils_trend", 0),
    }

# ─────────────────────────────────────────────────────────────────────────────
# PART 1: LOO Validation on 20 Training Events
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("PART 1: Leave-One-Out Validation — All 20 Training Events")
print("=" * 70)
print("(Each event predicted by a model trained on the other 19)\n")

E_FEATS  = energy_bundle["features"]
EC_FEATS = economy_bundle["features"]
F_FEATS  = food_bundle["features"]

X_e  = feat_df[E_FEATS]
X_ec = feat_df[EC_FEATS]
X_f  = feat_df[F_FEATS]

y_oil   = feat_df["target_oil_change"]
y_inr   = feat_df["target_inr"]
y_nifty = feat_df["target_nifty"]
y_food  = feat_df["target_food_risk"]

ep = energy_bundle["best_params"]
best_ep = energy_bundle["best_params"]

loo = LeaveOneOut()
loo_results = []

for train_idx, test_idx in loo.split(X_e):
    i = test_idx[0]
    event_name = train_df["event"].iloc[i]

    # Energy (XGBoost)
    m_e = XGBRegressor(**best_ep, random_state=42, verbosity=0)
    m_e.fit(X_e.iloc[train_idx], y_oil.iloc[train_idx])
    pred_oil = m_e.predict(X_e.iloc[[i]])[0]

    # Economy (RF)
    inr_p = {k: v for k, v in economy_bundle["inr_model"].get_params().items()
             if k != "random_state"}
    m_inr = RandomForestClassifier(**inr_p, random_state=42)
    m_inr.fit(X_ec.iloc[train_idx], y_inr.iloc[train_idx])
    pred_inr = m_inr.predict(X_ec.iloc[[i]])[0]

    nifty_p = {k: v for k, v in economy_bundle["nifty_model"].get_params().items()
               if k != "random_state"}
    m_nifty = RandomForestClassifier(**nifty_p, random_state=42)
    m_nifty.fit(X_ec.iloc[train_idx], y_nifty.iloc[train_idx])
    pred_nifty = m_nifty.predict(X_ec.iloc[[i]])[0]

    # Food (RF) - drop zero-var features dynamically for this fold
    f_var = [c for c in F_FEATS if X_f.iloc[train_idx][c].std() > 0]
    food_p = {k: v for k, v in food_bundle["model"].get_params().items()
              if k != "random_state"}
    m_food = RandomForestClassifier(**food_p, random_state=42)
    m_food.fit(X_f.iloc[train_idx][f_var], y_food.iloc[train_idx])
    pred_food = m_food.predict(X_f.iloc[[i]][f_var])[0]

    actual_oil   = y_oil.iloc[i]
    actual_inr   = y_inr.iloc[i]
    actual_nifty = y_nifty.iloc[i]
    actual_food  = y_food.iloc[i]

    oil_ok   = abs(pred_oil - actual_oil) < 15       # within 15% is "direction+magnitude OK"
    oil_dir  = (pred_oil >= 0) == (actual_oil >= 0)  # at least direction correct
    inr_ok   = int(pred_inr)   == int(actual_inr)
    nifty_ok = int(pred_nifty) == int(actual_nifty)
    food_ok  = int(pred_food)  == int(actual_food)

    loo_results.append({
        "event": event_name,
        "pred_oil": pred_oil, "actual_oil": actual_oil,
        "oil_dir_ok": oil_dir, "oil_mag_ok": oil_ok,
        "pred_inr": pred_inr, "actual_inr": actual_inr, "inr_ok": inr_ok,
        "pred_nifty": pred_nifty, "actual_nifty": actual_nifty, "nifty_ok": nifty_ok,
        "pred_food": pred_food, "actual_food": actual_food, "food_ok": food_ok,
    })

# Print LOO table
W = [26, 12, 12, 12, 12, 12, 12, 10]
hdr = f"{'Event':<26} {'Oil Pred':>10} {'Oil Act':>8} {'Dir':>5} " \
      f"{'INR':>10} {'NIFTY':>10} {'Food':>10} {'Score':>6}"
print(hdr)
print("-" * 95)

loo_scores = []
for r in loo_results:
    score = sum([r["oil_dir_ok"], r["inr_ok"], r["nifty_ok"], r["food_ok"]])
    loo_scores.append(score)
    ok  = lambda b: "OK" if b else "--"
    inr_str   = f"{INR_LABELS[r['pred_inr']]:>10}"
    nifty_str = f"{NIFTY_LABELS[r['pred_nifty']]:>10}"
    food_str  = f"{RISK_LABELS[r['pred_food']]:>10}"
    inr_flag   = "OK" if r["inr_ok"]   else "--"
    nifty_flag = "OK" if r["nifty_ok"] else "--"
    food_flag  = "OK" if r["food_ok"]  else "--"
    print(f"  {r['event']:<24} {r['pred_oil']:>+8.1f}%  {r['actual_oil']:>+6.1f}%  "
          f"{ok(r['oil_dir_ok']):<4}  "
          f"{INR_LABELS[r['pred_inr']]:<12}{'[OK]' if r['inr_ok'] else '[--]'}  "
          f"{NIFTY_LABELS[r['pred_nifty']]:<8}{'[OK]' if r['nifty_ok'] else '[--]'}  "
          f"{RISK_LABELS[r['pred_food']]:<8}{'[OK]' if r['food_ok'] else '[--]'}  "
          f"{score}/4")

print("-" * 95)
n = len(loo_results)
dir_acc   = sum(r["oil_dir_ok"] for r in loo_results) / n
inr_acc   = sum(r["inr_ok"]    for r in loo_results) / n
nifty_acc = sum(r["nifty_ok"]  for r in loo_results) / n
food_acc  = sum(r["food_ok"]   for r in loo_results) / n
overall   = np.mean(loo_scores) / 4

print(f"\n  LOO Accuracy Summary ({n} events):")
print(f"    Oil direction:  {dir_acc:.0%}  ({sum(r['oil_dir_ok'] for r in loo_results)}/{n})")
print(f"    INR direction:  {inr_acc:.0%}  ({sum(r['inr_ok'] for r in loo_results)}/{n})")
print(f"    NIFTY direction:{nifty_acc:.0%}  ({sum(r['nifty_ok'] for r in loo_results)}/{n})")
print(f"    Food risk:      {food_acc:.0%}  ({sum(r['food_ok'] for r in loo_results)}/{n})")
print(f"    Overall avg:    {overall:.0%}")

# ─────────────────────────────────────────────────────────────────────────────
# PART 2: Held-Out Test Set (never seen in training)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("PART 2: Held-Out Test Set — 5 Events Not In Training Data")
print("=" * 70)
print("(Tested against the fully-trained models)\n")

# Each entry: (event_name, base_vals, actual_outcomes, notes)
HELD_OUT = [
    (
        "Iran-Israel Direct Strike (Apr 2024)",
        {
            "intensity": 3, "conflict_type_enc": 3, "conflict_severity": 9,
            "geo_region_enc": 1,
            "oil_dependency_index": 0.10, "trade_dependency_score": 0.12,
            "food_exposure_score": 0.05, "fertilizer_exposure": 0.03,
            "india_dependency_composite": 0.10*0.35+0.12*0.30+0.05*0.22+0.03*0.13,
            "urea_price_trend": 0.0, "dap_price_trend": 0.0,
            "cereals_trend": 0.0, "vegetable_oils_trend": 0.0,
        },
        # Actual: Brent +3-4%, INR Depreciate (hit 83.5), NIFTY Fall (-1.5%), Food Low
        {"oil": +3.8, "inr": "Depreciate", "nifty": "Fall", "food": "Low"},
        "Iran fired 300+ drones/missiles at Israel. Brief oil spike, markets fell.",
    ),
    (
        "India-China Galwan Clash (Jun 2020)",
        {
            "intensity": 2, "conflict_type_enc": 1, "conflict_severity": 2,
            "geo_region_enc": 3,
            "oil_dependency_index": 0.02, "trade_dependency_score": 0.75,
            "food_exposure_score": 0.20, "fertilizer_exposure": 0.35,
            "india_dependency_composite": 0.02*0.35+0.75*0.30+0.20*0.22+0.35*0.13,
            "urea_price_trend": 0.0, "dap_price_trend": 0.0,
            "cereals_trend": 0.0, "vegetable_oils_trend": 0.0,
        },
        # Actual: Oil -2% (COVID-depressed), INR Depreciate (Rs 75.7->76), NIFTY Fall (-1.8%), Food Low
        {"oil": -2.0, "inr": "Depreciate", "nifty": "Fall", "food": "Low"},
        "20 Indian soldiers killed. India banned 59 Chinese apps, trade restrictions.",
    ),
    (
        "Pakistan-India Balakot Strike (Feb 2019)",
        {
            "intensity": 2, "conflict_type_enc": 3, "conflict_severity": 6,
            "geo_region_enc": 3,
            "oil_dependency_index": 0.00, "trade_dependency_score": 0.02,
            "food_exposure_score": 0.01, "fertilizer_exposure": 0.01,
            "india_dependency_composite": 0.00*0.35+0.02*0.30+0.01*0.22+0.01*0.13,
            "urea_price_trend": 0.0, "dap_price_trend": 0.0,
            "cereals_trend": 0.0, "vegetable_oils_trend": 0.0,
        },
        # Actual: Oil +1%, INR Stable (Rs 71, minimal move), NIFTY Fall initially then rapid recovery
        {"oil": +1.0, "inr": "Stable", "nifty": "Fall", "food": "Low"},
        "India airstrikes in Pakistan. Minimal economic impact, NIFTY fell 0.7% then recovered.",
    ),
    (
        "Ukraine Grain Deal Collapse (Jul 2023)",
        {
            "intensity": 2, "conflict_type_enc": 1, "conflict_severity": 2,
            "geo_region_enc": 2,
            "oil_dependency_index": 0.02, "trade_dependency_score": 0.10,
            "food_exposure_score": 0.60, "fertilizer_exposure": 0.10,
            "india_dependency_composite": 0.02*0.35+0.10*0.30+0.60*0.22+0.10*0.13,
            "urea_price_trend": 0.0, "dap_price_trend": 0.0,
            "cereals_trend": 2.5, "vegetable_oils_trend": 1.2,
        },
        # Actual: Wheat +8%, Oil +1%, INR Depreciate (Rs 82->83), NIFTY Fall, Food Medium
        {"oil": +1.0, "inr": "Depreciate", "nifty": "Fall", "food": "Medium"},
        "Russia withdrew from Black Sea grain deal. Wheat prices surged +8%.",
    ),
    (
        "Lebanon-Hezbollah Escalation (Sep 2024)",
        {
            "intensity": 2, "conflict_type_enc": 3, "conflict_severity": 6,
            "geo_region_enc": 1,
            "oil_dependency_index": 0.05, "trade_dependency_score": 0.08,
            "food_exposure_score": 0.05, "fertilizer_exposure": 0.02,
            "india_dependency_composite": 0.05*0.35+0.08*0.30+0.05*0.22+0.02*0.13,
            "urea_price_trend": 0.0, "dap_price_trend": 0.0,
            "cereals_trend": 0.0, "vegetable_oils_trend": 0.0,
        },
        # Actual: Oil +2%, INR Depreciate (Rs 83.9->84.1), NIFTY Fall (-0.5%), Food Low
        {"oil": +2.5, "inr": "Depreciate", "nifty": "Fall", "food": "Low"},
        "Israeli pager attacks on Hezbollah, escalation to Lebanon ground invasion.",
    ),
]

INR_ENC   = {"Depreciate": 0, "Stable": 1, "Appreciate": 2}
NIFTY_ENC = {"Fall": 0, "Stable": 1, "Rise": 2}
FOOD_ENC  = {"Low": 0, "Medium": 1, "High": 2}

held_scores = []
for event_name, vals, actual, note in HELD_OUT:
    oil_pred   = energy_bundle["model"].predict(
                     make_input(energy_bundle["features"], vals))[0]
    inr_code   = economy_bundle["inr_model"].predict(
                     make_input(economy_bundle["features"], vals))[0]
    nifty_code = economy_bundle["nifty_model"].predict(
                     make_input(economy_bundle["features"], vals))[0]
    food_code  = food_bundle["model"].predict(
                     make_input(food_bundle["features"], vals))[0]

    pred_inr_lbl   = INR_LABELS[inr_code]
    pred_nifty_lbl = NIFTY_LABELS[nifty_code]
    pred_food_lbl  = RISK_LABELS[food_code]

    oil_dir_ok = (oil_pred >= 0) == (actual["oil"] >= 0)
    inr_ok     = pred_inr_lbl   == actual["inr"]
    nifty_ok   = pred_nifty_lbl == actual["nifty"]
    food_ok    = pred_food_lbl  == actual["food"]
    score      = sum([oil_dir_ok, inr_ok, nifty_ok, food_ok])
    held_scores.append(score)

    def tag(b): return "[OK]" if b else "[--]"

    print(f"  {event_name}")
    print(f"  {note}")
    print(f"  {'':4} {'Metric':<20} {'Predicted':>14} {'Actual':>14} {'Result':>8}")
    print(f"  {'':4} {'-'*60}")
    print(f"  {'':4} {'Oil price change':<20} {oil_pred:>+12.1f}%  {actual['oil']:>+12.1f}%  {tag(oil_dir_ok)}")
    print(f"  {'':4} {'INR direction':<20} {pred_inr_lbl:>14}  {actual['inr']:>14}  {tag(inr_ok)}")
    print(f"  {'':4} {'NIFTY direction':<20} {pred_nifty_lbl:>14}  {actual['nifty']:>14}  {tag(nifty_ok)}")
    print(f"  {'':4} {'Food risk':<20} {pred_food_lbl:>14}  {actual['food']:>14}  {tag(food_ok)}")
    print(f"  {'':4} Score: {score}/4\n")

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("OVERALL VALIDATION SUMMARY")
print("=" * 70)

loo_overall   = sum(loo_scores) / (4 * len(loo_scores))
held_overall  = sum(held_scores) / (4 * len(held_scores))
held_dir_acc  = sum(1 for j, (_, vals, actual, _) in enumerate(HELD_OUT)
                    if (energy_bundle["model"].predict(
                        make_input(energy_bundle["features"], vals))[0] >= 0)
                    == (actual["oil"] >= 0)) / len(HELD_OUT)

print(f"\n  LOO  (20 training events)  overall: {loo_overall:.0%}")
print(f"  Hold-out (5 fresh events)  overall: {held_overall:.0%}")
print(f"\n  LOO  breakdown:")
print(f"    Oil direction:  {dir_acc:.0%}")
print(f"    INR direction:  {inr_acc:.0%}")
print(f"    NIFTY:          {nifty_acc:.0%}")
print(f"    Food risk:      {food_acc:.0%}")
print(f"\n  Hold-out breakdown:")
h_cols = ["oil_dir", "inr", "nifty", "food"]
h_names = ["Oil direction", "INR direction", "NIFTY", "Food risk"]
results_held = []
for _, vals, actual, _ in HELD_OUT:
    oil_pred  = energy_bundle["model"].predict(make_input(energy_bundle["features"], vals))[0]
    inr_code  = economy_bundle["inr_model"].predict(make_input(economy_bundle["features"], vals))[0]
    nc        = economy_bundle["nifty_model"].predict(make_input(economy_bundle["features"], vals))[0]
    fc        = food_bundle["model"].predict(make_input(food_bundle["features"], vals))[0]
    results_held.append([
        (oil_pred >= 0) == (actual["oil"] >= 0),
        INR_LABELS[inr_code] == actual["inr"],
        NIFTY_LABELS[nc] == actual["nifty"],
        RISK_LABELS[fc] == actual["food"],
    ])
for j, name in enumerate(h_names):
    acc = sum(r[j] for r in results_held) / len(results_held)
    cnt = sum(r[j] for r in results_held)
    print(f"    {name:<16}: {acc:.0%}  ({cnt}/{len(results_held)})")

print(f"\n  Combined (25 events): {(sum(loo_scores)+sum(held_scores))/(4*(n+len(HELD_OUT))):.0%}")
print("\nDone.")
