"""Checks outcome accounting, shared inputs, provenance, and honest unknowns."""

import copy
import csv
import hashlib
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

from risk_analysis.analyze import HERE, OUTCOMES, analyze


DOCUMENT = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))


class RiskAnalysisTests(unittest.TestCase):
    def test_outcome_categories_sum_and_cancellations_are_not_deliveries(self) -> None:
        result, _, rows = analyze(DOCUMENT)
        for arm in ("baseline", "risk_review"):
            self.assertEqual(sum(result["category_counts"][arm].values()), 5)
            self.assertEqual(result["unverified_scenarios_per_arm"][arm], 5)
            self.assertEqual(result["category_counts"][arm]["simulated_delivery_success"], 0)
            self.assertEqual(result["category_counts"][arm]["simulated_critical_outcome"], 0)
        self.assertEqual(result["category_counts"]["risk_review"]["preliminarily_cancelled_research_scenario"], 3)
        self.assertTrue(all(row["successful_deliveries"] is None for row in rows))
        self.assertTrue(all(row["simulated_critical_outcomes"] is None for row in rows))

    def test_comparison_uses_identical_evidence_and_does_not_change_metrics(self) -> None:
        result, _, rows = analyze(DOCUMENT)
        self.assertEqual(len({row["shared_input_sha256"] for row in rows}), 1)
        self.assertIsNone(result["comparison"]["physical_outcome_difference_claim"])
        s1 = [row for row in rows if row["scenario_id"] == "S1"]
        self.assertEqual(s1[0]["mean_endpoint_error_m"], s1[1]["mean_endpoint_error_m"])
        self.assertEqual(s1[0]["maximum_cross_track_m"], s1[1]["maximum_cross_track_m"])
        self.assertEqual(s1[0]["outcome_status"], "not_evaluated")
        self.assertEqual(result["S1_legacy_LTE_metrics"]["runs"], 5)
        self.assertEqual(result["S1_legacy_LTE_metrics"]["mean_endpoint_error_m"], 412.43)

    def test_costs_energy_and_unsupported_failures_remain_separate(self) -> None:
        result, _, rows = analyze(DOCUMENT)
        costs = result["conditional_economic_inputs_not_outcomes"]
        self.assertEqual(costs["additional_loss_per_failed_delivery_rub_assumed"],
                         {"base": 30000, "cautious": 20000})
        self.assertIsNone(costs["aircraft_value_rub"])
        self.assertIsNone(costs["cargo_value_rub"])
        self.assertIsNone(costs["failure_probabilities"])
        self.assertIsNone(costs["expected_loss_rub"])
        self.assertTrue(all(row["aircraft_loss_rub"] is None for row in rows))
        self.assertEqual(result["energy_context_not_this_route"]["status"],
                         "synthetic_assumption_not_flight_prediction")
        self.assertTrue(all(row["outcome_status"] in OUTCOMES for row in rows))

    def test_source_hash_guard_and_synthetic_review_label(self) -> None:
        invalid = copy.deepcopy(DOCUMENT)
        invalid["source_snapshot"]["route"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source hash mismatch"):
            analyze(invalid)
        invalid = copy.deepcopy(DOCUMENT)
        invalid["comparison_design"]["review_policy_status"] = "confirmed"
        with self.assertRaisesRegex(ValueError, "explicitly synthetic"):
            analyze(invalid)

    def test_published_tables_and_charts_are_reproducible(self) -> None:
        result, registry, rows = analyze(DOCUMENT)
        published = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(published, result)
        with (HERE / "results.csv").open(encoding="utf-8", newline="") as source:
            self.assertEqual(len(list(csv.DictReader(source))), len(rows))
        with (HERE / "risk_register.csv").open(encoding="utf-8", newline="") as source:
            self.assertEqual(len(list(csv.DictReader(source))), len(registry))
        for name in ("outcome_status.svg", "lte_endpoint_error.svg"):
            ET.parse(HERE / name)


if __name__ == "__main__":
    unittest.main()
