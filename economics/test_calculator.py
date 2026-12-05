"""Checks the agreed scenario arithmetic and failure handling."""

import copy
from decimal import Decimal
import json
from pathlib import Path
import unittest

from economics.calculator import calculate_all, calculate_scenario


ASSUMPTIONS = Path(__file__).with_name("assumptions.json")


class CalculatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.assumptions = json.loads(ASSUMPTIONS.read_text(encoding="utf-8"), parse_float=Decimal)

    def test_reference_scenarios(self) -> None:
        results = calculate_all(self.assumptions)["scenarios"]
        self.assertEqual(results["base"]["transport_savings_rub"], 487200)
        self.assertEqual(results["base"]["avoided_losses_rub"], 750000)
        self.assertEqual(results["base"]["annual_net_savings_rub"], 1117200)
        self.assertEqual(results["cautious"]["transport_savings_rub"], 87696)
        self.assertEqual(results["cautious"]["avoided_losses_rub"], 200000)
        self.assertEqual(results["cautious"]["annual_net_savings_rub"], 107696)
        self.assertEqual(results["base"]["payback_months"], 6.44)
        self.assertEqual(results["cautious"]["payback_months"], 89.14)
        self.assertEqual(results["base"]["first_year_effect_rub"], 517200)
        self.assertEqual(results["base"]["three_year_effect_rub"], 2751600)
        self.assertEqual(results["cautious"]["first_year_effect_rub"], -692304)
        self.assertEqual(results["cautious"]["three_year_effect_rub"], -476912)
        self.assertTrue(results["base"]["payback_possible"])
        self.assertTrue(results["cautious"]["payback_possible"])

    def test_negative_and_zero_annual_savings_have_no_payback(self) -> None:
        scenario = copy.deepcopy(self.assumptions["scenarios"]["base"])
        scenario.update(distance_after_km=120, prevented_failures_per_year=0)
        negative = calculate_scenario(scenario)
        self.assertLess(negative["annual_net_savings_rub"], 0)
        self.assertFalse(negative["payback_possible"])
        self.assertIsNone(negative["payback_months"])

        scenario.update(distance_after_km=89.3, affected_share=0, annual_support_rub=0)
        zero = calculate_scenario(scenario)
        self.assertEqual(zero["annual_net_savings_rub"], 0)
        self.assertFalse(zero["payback_possible"])
        self.assertIsNone(zero["payback_months"])

    def test_rejects_bad_inputs(self) -> None:
        bad_values = (
            ("flights_per_year", -1),
            ("flights_per_year", 1.5),
            ("cargo_mass_kg", True),
            ("affected_share", 1.1),
            ("variable_cost_share", -0.1),
            ("annual_support_rub", float("inf")),
        )
        for field, value in bad_values:
            with self.subTest(field=field, value=value):
                scenario = copy.deepcopy(self.assumptions["scenarios"]["base"])
                scenario[field] = value
                with self.assertRaises(ValueError):
                    calculate_scenario(scenario)
        missing = copy.deepcopy(self.assumptions["scenarios"]["base"])
        del missing["investment_rub"]
        with self.assertRaises(ValueError):
            calculate_scenario(missing)
        invalid_schema = copy.deepcopy(self.assumptions)
        invalid_schema["schema_version"] = True
        with self.assertRaises(ValueError):
            calculate_all(invalid_schema)


if __name__ == "__main__":
    unittest.main()
