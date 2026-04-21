"""
tests/test_predict.py
=====================
Unit tests for WarRipple Global inference logic.
Run: pytest tests/ -v
"""

import pytest
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import (
    COUNTRY_LIST,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    RUS_UKR_DEPENDENCY,
)
from src.predict import compute_composite, get_dependency, get_geo_enc


# ── config tests ──────────────────────────────────────────────────────────────

class TestConfig:
    def test_country_list_not_empty(self):
        assert len(COUNTRY_LIST) > 0

    def test_country_list_sorted(self):
        assert COUNTRY_LIST == sorted(COUNTRY_LIST)

    def test_all_dependency_values_in_range(self):
        for country, deps in RUS_UKR_DEPENDENCY.items():
            for val in deps:
                assert 0.0 <= val <= 1.0, f"{country} has out-of-range dependency: {val}"

    def test_known_high_energy_country(self):
        """Germany should have the highest oil/gas dependency."""
        germany_oil = RUS_UKR_DEPENDENCY["Germany"][0]
        assert germany_oil >= 0.60, "Germany energy dependency should be high (>=60%)"

    def test_known_high_food_country(self):
        """Lebanon should have the highest food dependency."""
        lebanon_food = RUS_UKR_DEPENDENCY["Lebanon"][2]
        assert lebanon_food >= 0.80, "Lebanon food dependency should be >=80%"

    def test_known_high_fertilizer_country(self):
        """Brazil should have a high fertilizer dependency."""
        brazil_fert = RUS_UKR_DEPENDENCY["Brazil"][3]
        assert brazil_fert >= 0.60, "Brazil fertilizer dependency should be >=60%"

    def test_risk_thresholds_ordered(self):
        assert RISK_MEDIUM_THRESHOLD < RISK_HIGH_THRESHOLD


# ── predict helper tests ───────────────────────────────────────────────────────

class TestGetDependency:
    def test_known_country_germany(self):
        oil, trade, food, fert = get_dependency("Germany")
        assert oil == 0.65
        assert trade == 0.35
        assert food == 0.15
        assert fert == 0.12

    def test_known_country_egypt(self):
        _, _, food, _ = get_dependency("Egypt")
        assert food == 0.80

    def test_unknown_country_fallback(self):
        """Unknown country should return safe non-zero defaults."""
        oil, trade, food, fert = get_dependency("Atlantis")
        assert 0.0 <= oil   <= 1.0
        assert 0.0 <= trade <= 1.0
        assert 0.0 <= food  <= 1.0
        assert 0.0 <= fert  <= 1.0

    def test_all_countries_parseable(self):
        for country in COUNTRY_LIST:
            deps = get_dependency(country)
            assert len(deps) == 4


class TestGetGeoEnc:
    def test_europe_returns_2(self):
        assert get_geo_enc("Germany") == 2
        assert get_geo_enc("Poland")  == 2

    def test_middle_east_returns_1(self):
        assert get_geo_enc("Egypt") == 1

    def test_americas_returns_4(self):
        assert get_geo_enc("USA")    == 4
        assert get_geo_enc("Brazil") == 4

    def test_unknown_country_returns_default(self):
        assert get_geo_enc("Narnia") == 3


class TestComputeComposite:
    def test_all_zero_returns_zero(self):
        assert compute_composite(0.0, 0.0, 0.0, 0.0) == 0.0

    def test_all_one_returns_one(self):
        result = compute_composite(1.0, 1.0, 1.0, 1.0)
        assert abs(result - 1.0) < 1e-6

    def test_weights_sum_to_one(self):
        from src.config import COMPOSITE_WEIGHTS
        total = sum(COMPOSITE_WEIGHTS.values())
        assert abs(total - 1.0) < 1e-6

    def test_germany_composite_reasonable(self):
        oil, trade, food, fert = get_dependency("Germany")
        composite = compute_composite(oil, trade, food, fert)
        assert 0.20 <= composite <= 0.60, f"Germany composite out of expected range: {composite}"

    def test_egypt_food_driven_composite(self):
        oil, trade, food, fert = get_dependency("Egypt")
        composite = compute_composite(oil, trade, food, fert)
        # Egypt's high food dep (0.80) should push composite significantly
        assert composite >= 0.15

    def test_output_is_rounded_to_4dp(self):
        result = compute_composite(0.22, 0.35, 0.60, 0.45)
        assert result == round(result, 4)


# ── End-to-end predict tests (require trained models) ─────────────────────────

@pytest.mark.skipif(
    not os.path.exists("models/energy_model.joblib"),
    reason="Trained models not found — run python train_all.py first",
)
class TestPredictIntegration:
    @pytest.fixture(scope="class")
    def models(self):
        from src.predict import load_models
        return load_models()

    def test_predict_returns_valid_risk_score(self, models):
        from src.predict import predict
        energy_b, economy_b, food_b = models
        oil, trade, food, fert = get_dependency("Germany")
        result = predict(3, 3, oil, trade, food, fert, get_geo_enc("Germany"),
                         energy_b, economy_b, food_b)
        assert 0.0 <= result["risk_score"] <= 10.0

    def test_germany_high_energy_risk(self, models):
        """Germany should show elevated oil_change due to high energy dependency."""
        from src.predict import predict
        energy_b, economy_b, food_b = models
        oil, trade, food, fert = get_dependency("Germany")
        result = predict(3, 3, oil, trade, food, fert, get_geo_enc("Germany"),
                         energy_b, economy_b, food_b)
        assert result["oil_change"] > 15.0, "Germany energy shock should predict >15% oil change"

    def test_egypt_food_risk_high(self, models):
        """Egypt should show High food risk."""
        from src.predict import predict
        energy_b, economy_b, food_b = models
        oil, trade, food, fert = get_dependency("Egypt")
        result = predict(3, 3, oil, trade, food, fert, get_geo_enc("Egypt"),
                         energy_b, economy_b, food_b)
        assert result["food_label"] in ("Medium", "High"), "Egypt food risk should be Medium or High"

    def test_predict_all_countries_no_error(self, models):
        """Smoke test: all 21 countries must produce a valid prediction."""
        from src.predict import predict
        energy_b, economy_b, food_b = models
        for country in COUNTRY_LIST:
            oil, trade, food, fert = get_dependency(country)
            result = predict(2, 2, oil, trade, food, fert, get_geo_enc(country),
                             energy_b, economy_b, food_b)
            assert 0 <= result["risk_score"] <= 10, f"Invalid risk score for {country}"

    def test_result_dict_keys_complete(self, models):
        from src.predict import predict
        energy_b, economy_b, food_b = models
        oil, trade, food, fert = get_dependency("USA")
        result = predict(2, 2, oil, trade, food, fert, get_geo_enc("USA"),
                         energy_b, economy_b, food_b)
        required_keys = [
            "oil_change", "currency_label", "market_label", "food_label",
            "fert_risk", "commodities", "risk_score", "composite",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"
