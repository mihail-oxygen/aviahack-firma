"""Checks the independent infrastructure scenario calculation."""

import copy
import json
import unittest
from pathlib import Path

from economics.infrastructure import calculate


DATA = json.loads((Path(__file__).parent / "infrastructure_assumptions.json").read_text(encoding="utf-8"))


class InfrastructureTests(unittest.TestCase):
    def test_control_totals(self):
        rows = {row["scenario"]: row for row in calculate(DATA)}
        self.assertEqual(rows["own_site"]["five_year_tco_rub"], 30500000)
        self.assertEqual(rows["airport"]["five_year_tco_rub"], 18500000)
        self.assertEqual(rows["customer_base"]["five_year_tco_rub"], 12700000)
        self.assertEqual(rows["customer_base"]["infrastructure_rub_per_delivery"], 5080)
        self.assertTrue(all(row["status"] == "synthetic_not_a_quote" for row in rows.values()))

    def test_airport_fee_scales_with_delivery_count(self):
        changed = copy.deepcopy(DATA)
        changed["deliveries_per_year"] = 1000
        old = {r["scenario"]: r for r in calculate(DATA)}
        new = {r["scenario"]: r for r in calculate(changed)}
        self.assertEqual(new["airport"]["five_year_tco_rub"] - old["airport"]["five_year_tco_rub"], 2500000)
        self.assertEqual(new["own_site"]["five_year_tco_rub"], old["own_site"]["five_year_tco_rub"])

    def test_rejects_invalid_costs_and_counts(self):
        for field, value in (("site_setup_rub", -1), ("electricity_rub_per_kwh", "NaN"),
                             ("personnel_fte", True)):
            changed = copy.deepcopy(DATA)
            changed["scenarios"]["own_site"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                calculate(changed)
        changed = copy.deepcopy(DATA)
        changed["deliveries_per_year"] = 0
        with self.assertRaises(ValueError):
            calculate(changed)

    def test_source_prices_do_not_enter_scenario_total(self):
        changed = copy.deepcopy(DATA)
        changed["source_price_context_not_used_in_tco"][0]["price_rub_from"] *= 100
        self.assertEqual(calculate(changed), calculate(DATA))

    def test_published_results_match_recalculation(self):
        published = json.loads((Path(__file__).parent / "infrastructure_results.json").read_text(encoding="utf-8"))
        self.assertEqual(published["rows"], calculate(DATA))
        self.assertFalse(published["airfield_access_confirmed"])
        self.assertFalse(published["charger_compatibility_confirmed"])


if __name__ == "__main__":
    unittest.main()
