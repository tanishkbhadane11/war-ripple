"""
src/predict.py
==============
Pure inference functions for WarRipple Global.
No Streamlit dependency — usable in CLI, tests, or API.
"""

import logging
from typing import Any

import joblib
import pandas as pd

from src.config import (
    COMPOSITE_WEIGHTS,
    CONFLICT_PHASE_ENC,
    GEO_REGION_ENC,
    MODEL_PATHS,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    RUS_UKR_DEPENDENCY,
)

logger = logging.getLogger(__name__)


# ── Model loading ──────────────────────────────────────────────────────────────

def load_models(
    energy_path: str = MODEL_PATHS["energy"],
    economy_path: str = MODEL_PATHS["economy"],
    food_path: str = MODEL_PATHS["food"],
) -> tuple[dict, dict, dict]:
    """Load all three trained model bundles from disk.

    Args:
        energy_path:  Path to energy model joblib file.
        economy_path: Path to economy model joblib file.
        food_path:    Path to food model joblib file.

    Returns:
        Tuple of (energy_bundle, economy_bundle, food_bundle) dicts.

    Raises:
        FileNotFoundError: If any model file is missing.
    """
    logger.info("Loading models from disk…")
    energy_bundle  = joblib.load(energy_path)
    economy_bundle = joblib.load(economy_path)
    food_bundle    = joblib.load(food_path)
    logger.info("All 3 models loaded successfully.")
    return energy_bundle, economy_bundle, food_bundle


# ── Dependency helpers ─────────────────────────────────────────────────────────

def get_dependency(country: str) -> tuple[float, float, float, float]:
    """Return (oil, trade, food, fertilizer) dependency scores for a country.

    Falls back to conservative defaults for unknown countries.
    """
    d = RUS_UKR_DEPENDENCY.get(country, (0.05, 0.10, 0.10, 0.05))
    return round(d[0], 2), round(d[1], 2), round(d[2], 2), round(d[3], 2)


def get_geo_enc(country: str) -> int:
    """Return the numeric geographic-region encoding for a country."""
    return GEO_REGION_ENC.get(country, 3)


def compute_composite(
    oil: float, trade: float, food: float, fert: float
) -> float:
    """Compute weighted composite dependency score."""
    w = COMPOSITE_WEIGHTS
    return round(oil * w["oil"] + trade * w["trade"] + food * w["food"] + fert * w["fertilizer"], 4)


# ── Core inference ─────────────────────────────────────────────────────────────

def predict(
    intensity: int,
    conflict_type_enc: int,
    oil_dep: float,
    trade_dep: float,
    food_dep: float,
    fert_dep: float,
    geo_enc: int,
    energy_bundle: dict,
    economy_bundle: dict,
    food_bundle: dict,
) -> dict[str, Any]:
    """Run all three ML models and return a unified risk prediction dict.

    Args:
        intensity:          Conflict intensity (1=Low, 2=Medium, 3=High).
        conflict_type_enc:  Encoded conflict type (1=Tension, 2=Sanctions, 3=War).
        oil_dep:            Russian oil/gas dependency score [0-1].
        trade_dep:          Trade exposure score [0-1].
        food_dep:           Ukrainian wheat/food dependency score [0-1].
        fert_dep:           Russian fertilizer dependency score [0-1].
        geo_enc:            Geographic region encoding.
        energy_bundle:      Loaded energy model bundle dict.
        economy_bundle:     Loaded economy model bundle dict.
        food_bundle:        Loaded food model bundle dict.

    Returns:
        Dict with keys: oil_change, currency_label, market_label, food_label,
        fert_risk, commodities, risk_score, composite, and raw probability arrays.
    """
    severity  = intensity * conflict_type_enc
    composite = compute_composite(oil_dep, trade_dep, food_dep, fert_dep)

    # Feature vector shared across models
    feature_vals: dict[str, float] = {
        "intensity":                    intensity,
        "conflict_type_enc":            conflict_type_enc,
        "conflict_severity":            severity,
        "geo_region_enc":               geo_enc,
        "oil_dependency_index":         oil_dep,
        "trade_dependency_score":       trade_dep,
        "food_exposure_score":          food_dep,
        "fertilizer_exposure":          fert_dep,
        "country_dependency_composite": composite,
        # Legacy alias kept for backward compat with older model files
        "india_dependency_composite":   composite,
        "urea_price_trend":             0.0,
        "dap_price_trend":              0.0,
        "cereals_trend":                0.0,
        "vegetable_oils_trend":         0.0,
    }

    def _make_df(feature_names: list[str]) -> pd.DataFrame:
        return pd.DataFrame([{f: feature_vals.get(f, 0.0) for f in feature_names}])

    # Resolve model + label references (new naming OR legacy)
    currency_model = economy_bundle.get("currency_model", economy_bundle.get("inr_model"))
    market_model   = economy_bundle.get("market_model",   economy_bundle.get("nifty_model"))
    CURRENCY_LABELS = economy_bundle.get("currency_labels", economy_bundle.get("inr_labels",   {0: "Depreciate", 1: "Stable", 2: "Appreciate"}))
    MARKET_LABELS   = economy_bundle.get("market_labels",   economy_bundle.get("nifty_labels",  {0: "Fall",       1: "Stable", 2: "Rise"}))
    RISK_LABELS     = food_bundle["risk_labels"]
    COMMODITIES     = food_bundle["affected_commodities"]

    # Inference
    oil_change      = float(energy_bundle["model"].predict(_make_df(energy_bundle["features"]))[0])
    currency_code   = int(currency_model.predict(_make_df(economy_bundle["features"]))[0])
    market_code     = int(market_model.predict(_make_df(economy_bundle["features"]))[0])
    food_code       = int(food_bundle["model"].predict(_make_df(food_bundle["features"]))[0])

    currency_label  = CURRENCY_LABELS[currency_code]
    market_label    = MARKET_LABELS[market_code]
    food_label      = RISK_LABELS[food_code]

    currency_probs  = currency_model.predict_proba(_make_df(economy_bundle["features"]))[0]
    market_probs    = market_model.predict_proba(_make_df(economy_bundle["features"]))[0]
    food_probs      = food_bundle["model"].predict_proba(_make_df(food_bundle["features"]))[0]

    # Rule-based fertilizer risk
    fert_risk = (
        "High"   if (fert_dep > 0.3 and severity >= 6) else
        "Medium" if (fert_dep > 0.1 or  severity >= 4) else
        "Low"
    )

    # Composite risk score (weighted across all domains)
    risk_score = round(
        (min(abs(oil_change) / 5.0, 10.0) * 0.30) +
        ({"Depreciate": 8, "Stable": 3, "Appreciate": 1}[currency_label] * 0.20) +
        ({"Fall": 8,       "Stable": 3, "Rise": 1}[market_label]         * 0.15) +
        ({"High": 9,       "Medium": 5, "Low": 2}[food_label]            * 0.20) +
        ({"High": 9,       "Medium": 5, "Low": 2}[fert_risk]             * 0.15),
        1,
    )

    logger.debug("predict() → risk_score=%.1f  oil_change=%.1f%%", risk_score, oil_change)

    return {
        "oil_change":       oil_change,
        "currency_label":   currency_label,
        "market_label":     market_label,
        "food_label":       food_label,
        "fert_risk":        fert_risk,
        "commodities":      COMMODITIES[food_code],
        "risk_score":       risk_score,
        "composite":        composite,
        "severity":         severity,
        # Probabilities + class arrays for confidence charts
        "currency_probs":   currency_probs,
        "market_probs":     market_probs,
        "food_probs":       food_probs,
        "currency_classes": currency_model.classes_,
        "market_classes":   market_model.classes_,
        "food_classes":     food_bundle["model"].classes_,
        "CURRENCY_LABELS":  CURRENCY_LABELS,
        "MARKET_LABELS":    MARKET_LABELS,
        "RISK_LABELS":      RISK_LABELS,
    }
