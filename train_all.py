"""
train_all.py - Runs feature engineering + all 3 model training scripts
Run: python train_all.py
"""

import subprocess
import sys
import time

steps = [
    ("Feature engineering",          "feature_engineering.py"),
    ("Energy model (XGBoost)",        "train_energy.py"),
    ("Economy model (Random Forest)", "train_economy.py"),
    ("Food model (Random Forest)",    "train_food.py"),
]

print("=" * 60)
print("WarRipple Global - Full Training Pipeline (Russia-Ukraine)")
print("=" * 60)

total_start = time.time()
for label, script in steps:
    print(f"\n{'-'*60}")
    print(f"  {label}")
    print("-" * 60)
    t = time.time()
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"\nERROR in {script} - stopping.")
        sys.exit(1)
    print(f"  [{label}] finished in {time.time()-t:.1f}s")

print("\n" + "=" * 60)
print("All 3 models trained and saved to models/")
print()
print("  models/energy_model.joblib")
print("  models/economy_model.joblib")
print("  models/food_model.joblib")
print()
print(f"Total time: {time.time()-total_start:.0f}s")
print()
print("Ready to launch:")
print("  streamlit run app.py")
print("=" * 60)