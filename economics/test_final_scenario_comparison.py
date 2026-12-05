"""Checks that evidence boundaries and cost accounting survive regeneration."""

import unittest
from xml.etree import ElementTree

from economics import final_scenario_comparison as comparison


class FinalScenarioComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source, _ = comparison.load_inputs()
        cls.rows = comparison.economic_rows(cls.source)

    def row(self, case, scenario):
        return next(row for row in self.rows
                    if row["case_id"] == case and row["scenario"] == scenario)

    def test_known_costs_use_common_site_once(self):
        s1 = self.row("unknown_actual_probabilities", "S1")
        s2 = self.row("unknown_actual_probabilities", "S2")
        s3 = self.row("unknown_actual_probabilities", "S3")
        self.assertEqual(s1["transport_work_tkm_per_year"], 1014.8)
        self.assertEqual(s2["transport_work_tkm_per_year"], 893)
        self.assertEqual(s1["annual_transport_rub"] - s2["annual_transport_rub"], 487200)
        self.assertEqual(s2["infrastructure_tco_5y_rub"], 12700000)
        self.assertEqual(s2["infrastructure_opex_rub_per_year"], 2300000)
        self.assertEqual(s2["infrastructure_electricity_rub_per_year_in_opex"], 200000)
        self.assertEqual(s2["five_year_known_cost_excluding_failure_rub"], 48420000)
        self.assertEqual(s3["five_year_known_cost_excluding_failure_rub"], 49620000)
        self.assertEqual(s3["difference_vs_S2_5y_rub"], 1200000)
        self.assertEqual(s3["annual_operating_difference_vs_S2_rub"], 120000)

    def test_unknown_outcomes_remain_null(self):
        for scenario in ("S1", "S2", "S3"):
            row = self.row("unknown_actual_probabilities", scenario)
            for field in ("failed_delivery_probability_assumed", "expected_damage_rub_per_year",
                          "helicopter_rub_per_year", "five_year_total_conditional_rub",
                          "cost_per_successful_bas_delivery_rub", "flight_energy_kwh",
                          "flight_electricity_rub_per_year"):
                self.assertIsNone(row[field], field)

    def test_equal_risk_has_no_unearned_product_benefit(self):
        s2 = self.row("equal_risk", "S2")
        s3 = self.row("equal_risk", "S3")
        self.assertEqual(s2["expected_damage_rub_per_year"], 750000)
        self.assertEqual(s2["helicopter_rub_per_year"], 2500000)
        self.assertEqual(s3["five_year_total_conditional_rub"] -
                         s2["five_year_total_conditional_rub"], 1200000)
        self.assertEqual(s3["break_even_prevented_failures_5y_vs_S2"], 10)
        self.assertAlmostEqual(s3["break_even_probability_reduction_pp_vs_S2"], 0.3692)

    def test_sensitivity_and_input_validation(self):
        better = self.row("hypothetical_product_reduction", "S3")
        worse = self.row("hypothetical_product_worse", "S3")
        self.assertEqual(better["difference_vs_S2_5y_rub"], -5300000)
        self.assertEqual(worse["difference_vs_S2_5y_rub"], 10950000)
        with self.assertRaises(ValueError):
            comparison.validate_case({
                "failure_probabilities": {"S1": 0.1, "S2": 1.1, "S3": 0.1},
                "helicopter_dispatch_fraction": 0.5,
                "helicopter_unit_cost_rub": 200000,
            })

    def test_distinct_experiments_not_joined(self):
        rows = comparison.experimental_rows(self.source)
        route = next(row for row in rows if row["experiment"] == "existing_route_94km"
                     and row["metric"] == "flight_time_s")
        grid = next(row for row in rows if row["experiment"] == "paired_scenario_grid"
                    and row["metric"] == "flight_time_s")
        s1 = rows[0]
        self.assertIsNotNone(route["without_firma"])
        self.assertIsNone(grid["without_firma"])
        self.assertEqual(grid["status"], "missing")
        self.assertEqual(s1["status"], "not_evaluated")
        self.assertFalse(self.source["simulation_handoff"]["eligible_for_completed_delivery_comparison"])

    def test_generated_svg_is_valid(self):
        comparison.main()
        for name in ("final_scenario_known_costs.svg", "final_scenario_sensitivity.svg"):
            root = ElementTree.parse(comparison.HERE / name).getroot()
            self.assertTrue(root.tag.endswith("svg"))


if __name__ == "__main__":
    unittest.main()
