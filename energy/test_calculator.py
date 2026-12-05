"""Tests for the offline illustrative energy model and its source boundary."""

import copy
from decimal import Decimal
import json
from pathlib import Path
import unittest

from energy.calculator import calculate, sensitivity, source_context, spec_number


ASSUMPTIONS = json.loads(Path(__file__).with_name("assumptions.json").read_text(
    encoding="utf-8"), parse_float=Decimal)


class EnergyTests(unittest.TestCase):
    def test_reference_arithmetic_and_conversion(self) -> None:
        result = calculate(ASSUMPTIONS)
        self.assertEqual(result["scenarios"]["without_firma"]["total_energy_wh"], 15583.33)
        self.assertEqual(result["scenarios"]["with_firma"]["total_energy_wh"], 14000)
        self.assertEqual(result["comparison"]["difference_without_minus_with_wh"], 1583.33)
        self.assertEqual(result["comparison"]["difference_without_minus_with_kwh"], 1.58)
        self.assertEqual(result["comparison"]["relative_reduction_percent"], 10.16)
        self.assertEqual(result["available_energy_wh_hypothetical"], 10080)

    def test_identical_scenarios_have_zero_difference(self) -> None:
        document = copy.deepcopy(ASSUMPTIONS)
        document["scenarios"]["with_firma"] = copy.deepcopy(document["scenarios"]["without_firma"])
        result = calculate(document)
        self.assertEqual(result["comparison"]["difference_without_minus_with_wh"], 0)
        self.assertEqual(result["comparison"]["relative_reduction_percent"], 0)

    def test_zero_duration_contributes_no_cruise_energy(self) -> None:
        document = copy.deepcopy(ASSUMPTIONS)
        document["scenarios"]["with_firma"]["cruise_intervals_min"][0]["value"] = 0
        result = calculate(document)
        self.assertEqual(result["scenarios"]["with_firma"]["cruise_energy_wh"], 5000)
        self.assertEqual(result["scenarios"]["with_firma"]["auxiliary_energy_wh"], 208.33)

    def test_negative_nonfinite_and_unmarked_values_rejected(self) -> None:
        for value in (-1, float("nan"), float("inf"), None):
            document = copy.deepcopy(ASSUMPTIONS)
            document["settings"]["cruise_power_w"]["value"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                calculate(document)
        document = copy.deepcopy(ASSUMPTIONS)
        document["settings"]["cruise_power_w"]["status"] = "confirmed"
        with self.assertRaises(ValueError):
            calculate(document)
        with self.assertRaises(ValueError):
            spec_number({"value": 0, "unit": "Wh", "source": "", "status": "synthetic_assumption"}, "Wh")

    def test_adverse_case_is_visible_and_sensitivity_separates_capacity(self) -> None:
        adverse = calculate(ASSUMPTIONS, {"with_firma_extra_energy_wh": Decimal(4000)})
        self.assertLess(adverse["comparison"]["difference_without_minus_with_wh"], 0)
        rows = sensitivity(ASSUMPTIONS)
        self.assertEqual(len(rows), 18)
        capacity = [row for row in rows if row["parameter"] == "nominal_energy_wh"]
        self.assertEqual({row["difference_wh"] for row in capacity}, {1583.33})
        self.assertEqual([row["available_energy_wh_hypothetical"] for row in capacity],
                         [7560, 10080, 15120])
        self.assertTrue(all(row["status"] == "synthetic_assumption" for row in rows))

    def test_source_unknowns_stay_unknown(self) -> None:
        context = source_context()
        self.assertIsNone(context["published_battery_nominal_energy_wh"])
        self.assertIsNone(context["published_cruise_power_w"])
        self.assertTrue(context["wind_dataset"]["gzip_sha256_verified"])
        self.assertEqual(context["wind_dataset"]["rows"], 657600)


if __name__ == "__main__":
    unittest.main()
