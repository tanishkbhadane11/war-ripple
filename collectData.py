"""
collect_all_data.py - Master runner for all data collection scripts
Run: python collect_all_data.py
"""

import subprocess
import sys
import os

scripts = [
    ("EIA Oil Prices (Brent + WTI daily)",    "fetch_oil_eia.py"),
    ("FAO Food Price Index (all sub-indices)", "fetch_food_fao.py"),
    ("World Bank Fertilizer Prices",           "fetch_fertilizers_wb.py"),
    ("UN Comtrade India Imports",              "fetch_comtrade.py"),
    ("Economy (INR/USD + NIFTY)",              "fetch_economy.py"),
    ("Conflict Training Dataset",              "fetch_conflicts.py"),
]

print("=" * 60)
print("WarRipple India - Full Data Collection Pipeline")
print("=" * 60)

for label, script in scripts:
    if not os.path.exists(script):
        print(f"\n  SKIP: {script} not found")
        continue
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print("─" * 60)
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        print(f"  ERROR in {script}")
    else:
        print(f"  Done: {label}")

print("\n" + "=" * 60)
print("Data collection complete. Files in data/:")
for f in sorted(os.listdir("data")):
    size = os.path.getsize(f"data/{f}")
    print(f"  {f:<45} {size:>8,} bytes")
print("=" * 60)
print("\nNext: python train_all.py")