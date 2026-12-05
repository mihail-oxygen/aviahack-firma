"""Boundary and consistency checks for the extra-site scenario."""

import copy
import json
import unittest
from pathlib import Path

from economics.additional_infrastructure import calculate, sensitivity, voronoi_diagram, interactive_html


HERE = Path(__file__).parent
DATA = json.loads((HERE / "additional_infrastructure_assumptions.json").read_text(encoding="utf-8"))


class AdditionalInfrastructureTests(unittest.TestCase):
    def test_control_case(self):
        value = calculate(DATA)
        self.assertEqual(value["base_five_year_tco_rub"], 12700000)
        self.assertEqual(value["combined_five_year_tco_rub"], 17700000)
        self.assertEqual(value["added_five_year_cost_rub"], 5000000)
        self.assertEqual(value["expected_incremental_successes_five_years"], 270)
        self.assertEqual(value["break_even_actual_incremental_successes_five_years"], 100)
        self.assertEqual(value["break_even_planned_incremental_successes_per_year_at_availability"], 23)
        self.assertEqual(value["modeled_lost_opportunity_from_unavailability_five_years_rub"], 1500000)
        self.assertEqual(value["modeled_net_incremental_effect_five_years_rub"], 8500000)

    def test_unavailability_and_zero_value(self):
        data = copy.deepcopy(DATA)
        data["additional_civilian_site"]["availability_fraction"] = 0
        result = calculate(data)
        self.assertEqual(result["expected_incremental_successes_five_years"], 0)
        self.assertIsNone(result["break_even_planned_incremental_successes_per_year_at_availability"])
        self.assertEqual(result["modeled_net_incremental_effect_five_years_rub"], -5000000)
        data["additional_civilian_site"]["net_value_per_incremental_success_rub"] = 0
        self.assertIsNone(calculate(data)["break_even_actual_incremental_successes_five_years"])

    def test_invalid_inputs(self):
        for field, value in (("availability_fraction", 1.01), ("equipment_rub", -1),
                             ("annual_maintenance_rub", "NaN"),
                             ("planned_incremental_critical_successes_per_year", 2.5)):
            data = copy.deepcopy(DATA)
            data["additional_civilian_site"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                calculate(data)
        with self.assertRaises(ValueError):
            calculate(DATA, equipment_factor=-1)

    def test_sensitivity_and_publication(self):
        grid = sensitivity(DATA)
        self.assertEqual(len(grid), 9)
        self.assertLess(grid[0]["added_five_year_cost_rub"], grid[-1]["added_five_year_cost_rub"])
        published = json.loads((HERE / "additional_infrastructure_results.json").read_text(encoding="utf-8"))
        self.assertEqual(published["result"], calculate(DATA))
        self.assertEqual(published["sensitivity"], grid)

    def test_diagram_and_interactive_disclaimers(self):
        self.assertIn("Условные координаты", voronoi_diagram())
        page = interactive_html(DATA)
        self.assertIn("Доступ к площадке, зарядка и мощность не подтверждены", page)
        self.assertIn("function update()", page)


if __name__ == "__main__":
    unittest.main()
