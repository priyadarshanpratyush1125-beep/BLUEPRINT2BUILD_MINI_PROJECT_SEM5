import json
from pathlib import Path
import unittest
import joblib
import pandas as pd

from costing_engine import (
    CWICR_GREY_STRUCTURE_RATES,
    calculate_cost_range,
    calculate_grey_structure_boq,
    format_inr,
    sqft_to_sqgaj,
    sqm_to_sqft,
    sqm_to_sqgaj,
)
from gemini_extractor import get_default_features

class TestCostingEngine(unittest.TestCase):

    def test_unit_conversions(self):
        """Test square metre, square feet, and square gaj conversions."""
        m2 = 100.0
        sqft = sqm_to_sqft(m2)
        sqgaj = sqft_to_sqgaj(sqft)
        sqgaj_direct = sqm_to_sqgaj(m2)

        # 100 m2 = ~1076.39 sq ft
        self.assertAlmostEqual(sqft, 1076.39, delta=0.1)
        # 1076.39 sq ft / 9 = ~119.60 sq gaj
        self.assertAlmostEqual(sqgaj, 119.60, delta=0.1)
        self.assertAlmostEqual(sqgaj, sqgaj_direct, places=4)

        # 1 Gaj must equal exactly 9 sq ft
        self.assertEqual(sqft_to_sqgaj(9.0), 1.0)
        self.assertEqual(sqft_to_sqgaj(18.0), 2.0)

    def test_indian_currency_formatting(self):
        """Test Indian numbering system formatting without paise."""
        self.assertEqual(format_inr(1762605), "₹17,62,605")
        self.assertEqual(format_inr(500), "₹500")
        self.assertEqual(format_inr(15000), "₹15,000")
        self.assertEqual(format_inr(100000), "₹1,00,000")
        self.assertEqual(format_inr(10000000), "₹1,00,00,000")
        self.assertEqual(format_inr(1762604.85), "₹17,62,605")

    def test_cwicr_mumbai_rate_definitions(self):
        """Ensure all CWICR rates are calibrated to Mumbai rates only."""
        rates = CWICR_GREY_STRUCTURE_RATES
        self.assertIn("rcc_roof_slab", rates)
        self.assertIn("steel_reinforcement_rebar", rates)
        self.assertIn("external_brick_masonry", rates)

        # Steel rebar should be in range ₹55,000 to ₹65,000 / tonne (₹55 - ₹65 / kg)
        self.assertTrue(50000.0 <= rates["steel_reinforcement_rebar"]["cwicr_rate"] <= 70000.0)
        # RCC slab rate per m3 should be in range ₹8,500 to ₹12,000 / m3
        self.assertTrue(8000.0 <= rates["rcc_roof_slab"]["cwicr_rate"] <= 13000.0)
        # External brick masonry per m3 in range ₹10,000 to ₹14,000 / m3
        self.assertTrue(9000.0 <= rates["external_brick_masonry"]["cwicr_rate"] <= 15000.0)

    def test_boq_subtotals_reconciliation(self):
        """Verify that Material + Labour + Machine equals Total Base Direct Cost exactly."""
        features = get_default_features()
        boq = calculate_grey_structure_boq(features)

        base_total = boq["total_base_direct_cost"]
        mat_cost = boq["base_material_cost"]
        lab_cost = boq["base_labor_cost"]
        mac_cost = boq["base_machine_cost"]

        # Sum of parts must equal total base direct cost within 0.10 INR
        self.assertAlmostEqual(base_total, mat_cost + lab_cost + mac_cost, delta=0.10)

        # Sum of individual item totals must match base_total
        item_sum = sum(item["total_cost_inr"] for item in boq["itemised_table"])
        self.assertAlmostEqual(base_total, item_sum, delta=0.10)

        # Base direct cost for standard 100 m2 3BHK house must be in realistic ₹14L to ₹16.5L range
        self.assertTrue(1400000.0 <= base_total <= 1650000.0, f"Base total {base_total} out of expected range")

    def test_cost_range_hierarchy_and_markups(self):
        """Verify Low <= Expected <= High and markup calculations."""
        features = get_default_features()
        boq = calculate_grey_structure_boq(features)
        base_cost = boq["total_base_direct_cost"]
        sqft = boq["floor_area_sqft"]

        rng = calculate_cost_range(base_cost, sqft, overhead_pct=7.5, profit_pct=7.5, contingency_pct=3.0)

        low = rng["low_total"]
        expected = rng["expected_total"]
        high = rng["high_total"]

        # Hierarchy test
        self.assertLess(low, expected)
        self.assertLess(expected, high)

        # Expected cost must equal base + 18% markup
        expected_calc = round(base_cost * 1.18)
        self.assertAlmostEqual(expected, expected_calc, delta=50.0)

        # Realistic budget for 1,076 sq ft must fall in ₹16L - ₹20L range
        self.assertTrue(1500000.0 <= low <= 1750000.0)
        self.assertTrue(1650000.0 <= expected <= 1900000.0)
        self.assertTrue(1800000.0 <= high <= 2100000.0)

        # Rates per sqft must be realistic (₹1,400 to ₹1,950 / sq ft)
        self.assertTrue(1400.0 <= rng["low_sqft"] <= 1650.0)
        self.assertTrue(1550.0 <= rng["exp_sqft"] <= 1800.0)
        self.assertTrue(1700.0 <= rng["high_sqft"] <= 2000.0)

    def test_model_predictions_consistency(self):
        """Verify Linear Regression and Random Forest predict consistently close to ~₹15.2L base."""
        if not (Path("model_linear.pkl").exists() and Path("model_rf.pkl").exists()):
            self.skipTest("Model files not found, run train_models.py first.")

        m_lin = joblib.load("model_linear.pkl")
        m_rf = joblib.load("model_rf.pkl")
        with open("model_features.json", "r", encoding="utf-8") as f:
            features = json.load(f)

        defaults = get_default_features()
        input_row = {col: float(defaults[col]) for col in features}
        X = pd.DataFrame([input_row], columns=features)

        pred_lin = float(m_lin.predict(X)[0])
        pred_rf = float(m_rf.predict(X)[0])
        avg = (pred_lin + pred_rf) / 2.0
        discrepancy_pct = (abs(pred_lin - pred_rf) / avg) * 100.0

        # Both models must be in realistic base cost range (₹14.5L - ₹16.2L)
        self.assertTrue(1450000.0 <= pred_lin <= 1620000.0, f"Linear pred {pred_lin} out of range")
        self.assertTrue(1450000.0 <= pred_rf <= 1620000.0, f"RF pred {pred_rf} out of range")

        # Discrepancy between models must be under 5% (previously was >65%!)
        self.assertLess(discrepancy_pct, 5.0, f"Discrepancy {discrepancy_pct:.2f}% too large")

if __name__ == "__main__":
    unittest.main()
