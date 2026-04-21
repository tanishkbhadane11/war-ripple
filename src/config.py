"""
src/config.py
=============
Centralised configuration for WarRipple Global: Russia-Ukraine Impact.
All dependency matrices, label maps, country profiles, and constants live here.
"""

# ── Russia/Ukraine dependency matrix ──────────────────────────────────────────
# Format: country -> (russian_oil_gas, trade_exposure, ukraine_wheat_food, russian_fertilizer)
# All values are 0-1 normalised scores derived from IEA, FAO, UN Comtrade data.
RUS_UKR_DEPENDENCY: dict[str, tuple[float, float, float, float]] = {
    "Germany":      (0.65, 0.35, 0.15, 0.12),
    "Italy":        (0.45, 0.30, 0.12, 0.10),
    "Netherlands":  (0.55, 0.40, 0.08, 0.09),
    "Finland":      (0.40, 0.20, 0.10, 0.08),
    "Poland":       (0.30, 0.28, 0.25, 0.15),
    "Serbia":       (0.50, 0.15, 0.20, 0.10),
    "UK":           (0.08, 0.18, 0.12, 0.06),
    "Spain":        (0.30, 0.25, 0.10, 0.08),
    "France":       (0.15, 0.22, 0.08, 0.07),
    "Egypt":        (0.10, 0.15, 0.80, 0.20),
    "Lebanon":      (0.05, 0.10, 0.85, 0.30),
    "Turkey":       (0.12, 0.35, 0.60, 0.25),
    "Morocco":      (0.05, 0.10, 0.30, 0.20),
    "India":        (0.22, 0.35, 0.60, 0.45),
    "China":        (0.05, 0.20, 0.20, 0.08),
    "Japan":        (0.15, 0.10, 0.08, 0.05),
    "South Korea":  (0.10, 0.12, 0.10, 0.06),
    "Indonesia":    (0.05, 0.12, 0.45, 0.10),
    "USA":          (0.05, 0.12, 0.08, 0.04),
    "Brazil":       (0.02, 0.10, 0.15, 0.65),
    "Argentina":    (0.02, 0.08, 0.18, 0.60),
}

COUNTRY_LIST: list[str] = sorted(RUS_UKR_DEPENDENCY.keys())

# ── Geographic region encoding for ML models ──────────────────────────────────
GEO_REGION_ENC: dict[str, int] = {
    "Germany": 2, "Italy": 2, "Netherlands": 2, "Finland": 2, "Poland": 2,
    "Serbia": 2, "UK": 2, "Spain": 2, "France": 2,
    "Egypt": 1, "Lebanon": 1, "Turkey": 1, "Morocco": 5,
    "India": 3, "China": 3, "Japan": 3, "South Korea": 3, "Indonesia": 3,
    "USA": 4, "Brazil": 4, "Argentina": 4,
}

# ── Country profile metadata for UI display ───────────────────────────────────
COUNTRY_PROFILES: dict[str, dict] = {
    "Germany":     {"flag": "🇩🇪", "iso": "DEU", "crisis": "Gas crisis — ~65% Russian gas dependency pre-war",       "primary_risk": "Energy"},
    "Egypt":       {"flag": "🇪🇬", "iso": "EGY", "crisis": "Wheat crisis — 80% wheat from Russia/Ukraine",           "primary_risk": "Food"},
    "Lebanon":     {"flag": "🇱🇧", "iso": "LBN", "crisis": "Food collapse — 85% wheat imported from conflict zone",  "primary_risk": "Food"},
    "Turkey":      {"flag": "🇹🇷", "iso": "TUR", "crisis": "Grain blockade — major transit hub for Black Sea grain", "primary_risk": "Food"},
    "Italy":       {"flag": "🇮🇹", "iso": "ITA", "crisis": "Energy crunch — 45% gas from Russia",                   "primary_risk": "Energy"},
    "Netherlands": {"flag": "🇳🇱", "iso": "NLD", "crisis": "Gas hub disruption — TTF pricing shock",                "primary_risk": "Energy"},
    "Finland":     {"flag": "🇫🇮", "iso": "FIN", "crisis": "Energy exposure — rapid EU sanction alignment",         "primary_risk": "Energy"},
    "Poland":      {"flag": "🇵🇱", "iso": "POL", "crisis": "Border crisis + energy pivot costs",                    "primary_risk": "Energy"},
    "Serbia":      {"flag": "🇷🇸", "iso": "SRB", "crisis": "Energy bind — NIS oil dependency on Russia",            "primary_risk": "Energy"},
    "India":       {"flag": "🇮🇳", "iso": "IND", "crisis": "Fertilizer shock + opportunistic oil discount",         "primary_risk": "Fertilizer"},
    "Brazil":      {"flag": "🇧🇷", "iso": "BRA", "crisis": "Fertilizer crunch — 85% potash from Russia/Belarus",    "primary_risk": "Fertilizer"},
    "Argentina":   {"flag": "🇦🇷", "iso": "ARG", "crisis": "Fertilizer shock affecting soy/corn production",        "primary_risk": "Fertilizer"},
    "Indonesia":   {"flag": "🇮🇩", "iso": "IDN", "crisis": "Wheat import disruption — dependent on Black Sea supply","primary_risk": "Food"},
    "Morocco":     {"flag": "🇲🇦", "iso": "MAR", "crisis": "Phosphate competition + wheat exposure",                "primary_risk": "Food"},
    "USA":         {"flag": "🇺🇸", "iso": "USA", "crisis": "Global inflation surge + LNG export windfall",          "primary_risk": "Market"},
    "China":       {"flag": "🇨🇳", "iso": "CHN", "crisis": "Trade opportunity vs. sanction blowback risk",         "primary_risk": "Trade"},
    "Japan":       {"flag": "🇯🇵", "iso": "JPN", "crisis": "LNG supply squeeze + Sakhalin-2 project exposure",     "primary_risk": "Energy"},
    "South Korea": {"flag": "🇰🇷", "iso": "KOR", "crisis": "Energy gap + export demand impact",                    "primary_risk": "Energy"},
    "UK":          {"flag": "🇬🇧", "iso": "GBR", "crisis": "Inflation exposure + cost-of-living crisis",           "primary_risk": "Market"},
    "Spain":       {"flag": "🇪🇸", "iso": "ESP", "crisis": "Energy price shock + food inflation",                  "primary_risk": "Energy"},
    "France":      {"flag": "🇫🇷", "iso": "FRA", "crisis": "Moderate energy exposure, nuclear buffer",             "primary_risk": "Trade"},
}

# ── ML label maps ──────────────────────────────────────────────────────────────
CURRENCY_LABELS: dict[int, str] = {0: "Depreciate", 1: "Stable", 2: "Appreciate"}
MARKET_LABELS:   dict[int, str] = {0: "Fall",       1: "Stable", 2: "Rise"}
RISK_LABELS:     dict[int, str] = {0: "Low",        1: "Medium", 2: "High"}

CONFLICT_PHASE_ENC: dict[str, int] = {
    "Active War":            3,
    "Sanctions Escalation":  2,
    "Continued Tension":     1,
}

# ── Composite dependency weights ───────────────────────────────────────────────
COMPOSITE_WEIGHTS: dict[str, float] = {
    "oil":         0.35,
    "trade":       0.30,
    "food":        0.22,
    "fertilizer":  0.13,
}

# ── Risk thresholds ────────────────────────────────────────────────────────────
RISK_HIGH_THRESHOLD:   float = 7.0
RISK_MEDIUM_THRESHOLD: float = 4.0

# ── Design tokens ──────────────────────────────────────────────────────────────
COLOR_HIGH:   str = "#ff4757"
COLOR_MEDIUM: str = "#ffa502"
COLOR_LOW:    str = "#2ed573"
COLOR_ACCENT: str = "#58a6ff"

MODEL_PATHS: dict[str, str] = {
    "energy":  "models/energy_model.joblib",
    "economy": "models/economy_model.joblib",
    "food":    "models/food_model.joblib",
}
