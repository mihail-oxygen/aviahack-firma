"""Sensitivity controls, break-even boundaries, and measured-route interface."""

import copy
from decimal import Decimal
import json
from pathlib import Path
import unittest

from economics.calculator import calculate_all, calculate_scenario
from economics.sensitivity import analyze, minimum_failures


ASSUMPTIONS = json.loads(Path(__file__).with_name("assumptions.json").read_text(
    encoding="utf-8"), parse_float=Decimal)


class SensitivityTests(unittest.TestCase):
    def test_control_thresholds_and_boundaries(self) -> None:
        base = dict(ASSUMPTIONS["scenarios"]["base"])
        cautious = dict(ASSUMPTIONS["scenarios"]["cautious"])
        base["prevented_failures_per_year"] = 0
        result = calculate_scenario(base)
        self.assertEqual(result["annual_net_savings_rub"], 367200)
        self.assertEqual(result["payback_months"], 19.61)
        self.assertEqual(minimum_failures(base, first_year=True), 8)
        for failures, expected_positive in ((7, False), (8, True)):
            base["prevented_failures_per_year"] = failures
            self.assertEqual(calculate_scenario(base)["first_year_effect_rub"] >= 0,
                             expected_positive)
        self.assertEqual(minimum_failures(cautious), 5)
        self.assertEqual(minimum_failures(cautious, first_year=True), 45)
        for failures, operating, first_year in ((4, False, False), (5, True, False),
                                                (44, True, False), (45, True, True)):
            cautious["prevented_failures_per_year"] = failures
            result = calculate_scenario(cautious)
            self.assertEqual(result["annual_net_savings_rub"] >= 0, operating)
            self.assertEqual(result["first_year_effect_rub"] >= 0, first_year)

    def test_independent_changes_and_no_mutation(self) -> None:
        original = copy.deepcopy(ASSUMPTIONS)
        report = analyze(ASSUMPTIONS)
        self.assertEqual(ASSUMPTIONS, original)
        self.assertEqual(len(report["rows"]), 72)
        for scenario in ("base", "cautious"):
            expected = calculate_scenario(ASSUMPTIONS["scenarios"][scenario])
            for row in report["rows"]:
                if row["scenario"] == scenario and row["factor"] == "1":
                    self.assertEqual(row["annual_net_savings_rub"],
                                     expected["annual_net_savings_rub"])
        no_failures = next(row for row in report["rows"] if row["scenario"] == "base"
                           and row["parameter"] == "prevented_failures_per_year"
                           and row["factor"] == "0")
        self.assertEqual(no_failures["annual_net_savings_rub"], 367200)

    def test_route_metrics_override_and_validation(self) -> None:
        assumptions = copy.deepcopy(ASSUMPTIONS)
        metrics = {"schema_version": 1, "scenarios": {
            name: {"distance_before_m": 110000, "distance_after_m": 90000}
            for name in assumptions["scenarios"]}}
        result = calculate_all(assumptions, route_metrics=metrics)
        expected = dict(assumptions["scenarios"]["base"])
        expected.update(distance_before_km=Decimal(110), distance_after_km=Decimal(90))
        self.assertEqual(result["scenarios"]["base"], calculate_scenario(expected))
        self.assertEqual(assumptions, ASSUMPTIONS)
        self.assertEqual(analyze(assumptions, route_metrics=metrics)["distance_source"],
                         "external_route_metrics")
        self.assertEqual(calculate_all(assumptions), calculate_all(ASSUMPTIONS))
        for bad in (-1, float("nan"), True):
            invalid = copy.deepcopy(metrics)
            invalid["scenarios"]["base"]["distance_after_m"] = bad
            with self.assertRaises(ValueError):
                calculate_all(assumptions, route_metrics=invalid)
        invalid = copy.deepcopy(metrics)
        del invalid["scenarios"]["cautious"]
        with self.assertRaises(ValueError):
            calculate_all(assumptions, route_metrics=invalid)

    def test_impossible_threshold_and_bad_factors(self) -> None:
        scenario = dict(ASSUMPTIONS["scenarios"]["cautious"])
        scenario["loss_per_failure_rub"] = 0
        self.assertIsNone(minimum_failures(scenario))
        scenario["annual_support_rub"] = 0
        self.assertEqual(minimum_failures(scenario), 0)
        self.assertEqual(minimum_failures(scenario, first_year=True), None)
        for factors in ((), (Decimal("NaN"),), (Decimal(-1),)):
            with self.assertRaises(ValueError):
                analyze(ASSUMPTIONS, factors=factors)


if __name__ == "__main__":
    unittest.main()
