"""Checks source-preserving second aggregation and explicit data-quality flags."""

import csv
import hashlib
import json
from pathlib import Path
import unittest

from scripts.high_frequency_wind_pipeline import ROOT, aggregate_rows, window_variability


def published_files_available() -> bool:
    manifest_path = ROOT / "data/raw/high_frequency_wind/manifest.json"
    output_path = ROOT / "data/processed/high_frequency_wind_1s.csv"
    if not manifest_path.is_file() or not output_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return all((ROOT / item["local_file"]).is_file() for item in manifest["selected_raw_files"])


def sample(ts: str, speed: str, *, valid: str = "1", direction: str = "90") -> dict[str, str]:
    return {"ts": ts, "valid": valid, "winddir": direction,
            "windspd": speed, "windspd_head": "0.1", "temp": "5"}


class HighFrequencyWindTests(unittest.TestCase):
    def test_seconds_are_observed_aggregates_and_gaps_remain_empty(self) -> None:
        rows, qa = aggregate_rows([
            sample("2025-12-07 12:00:00.100", "1"),
            sample("2025-12-07 12:00:00.200", "3"),
            sample("2025-12-07 12:00:02.100", "5"),
        ], "fixture")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]["wind_speed_mean_ms"], 2)
        self.assertIsNone(rows[1]["wind_speed_mean_ms"])
        self.assertEqual(rows[1]["raw_samples"], 0)
        self.assertEqual(qa["seconds_without_valid_speed"], 1)
        self.assertEqual(qa["sampling_gaps_gt_0_2_s"], 1)
        self.assertEqual(rows[0]["timestamp_utc_assuming_jst"], "2025-12-07T03:00:00+00:00")

    def test_bad_values_and_duplicate_timestamp_reported(self) -> None:
        rows, qa = aggregate_rows([
            sample("2025-12-07 12:00:00.100", "2"),
            sample("2025-12-07 12:00:00.100", "", direction="400"),
            sample("2025-12-07 12:00:00.300", "-1", valid="0"),
            sample("2025-12-07 12:00:01.100", "inf"),
        ], "fixture")
        self.assertEqual(qa["duplicate_timestamps"], 1)
        self.assertEqual(qa["missing_values"]["windspd"], 1)
        self.assertEqual(qa["invalid_values"]["winddir"], 1)
        self.assertEqual(qa["invalid_values"]["windspd"], 2)
        self.assertEqual(qa["invalid_flag_rows"], 1)
        self.assertEqual(rows[0]["valid_speed_samples"], 1)
        self.assertIsNone(rows[1]["wind_speed_mean_ms"])

    def test_windows_do_not_bridge_missing_seconds(self) -> None:
        rows, _ = aggregate_rows([
            sample("2025-12-07 12:00:00.100", "1"),
            sample("2025-12-07 12:00:01.100", "3"),
            sample("2025-12-07 12:00:03.100", "4"),
        ], "fixture")
        self.assertEqual(window_variability(rows, 2)["complete_windows"], 1)
        self.assertEqual(window_variability(rows, 2)["maximum_range_of_1s_mean_ms"], 2)

    @unittest.skipUnless(
        published_files_available(),
        "Optional Zenodo source CSVs and derived output are archived outside the repository",
    )
    def test_published_raw_and_processed_hashes(self) -> None:
        manifest = json.loads((ROOT / "data/raw/high_frequency_wind/manifest.json").read_text(encoding="utf-8"))
        for item in manifest["selected_raw_files"]:
            self.assertEqual(hashlib.sha256((ROOT / item["local_file"]).read_bytes()).hexdigest(),
                             item["sha256"])
        quality = json.loads((ROOT / "data/processed/high_frequency_wind_quality.json").read_text(encoding="utf-8"))
        output = ROOT / "data/processed/high_frequency_wind_1s.csv"
        self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), quality["processed_csv_sha256"])
        with output.open(encoding="utf-8", newline="") as source:
            self.assertEqual(sum(1 for _ in csv.DictReader(source)), quality["aggregate_seconds"])
        self.assertEqual((quality["raw_rows"], quality["aggregate_seconds"]), (31772, 3177))
        self.assertEqual((quality["duplicate_timestamps"], quality["seconds_without_valid_speed"],
                          quality["invalid_flag_rows"]), (0, 0, 0))
        self.assertTrue(all(value == 0 for value in quality["missing_values"].values()))
        self.assertTrue(all(value == 0 for value in quality["invalid_values"].values()))
        self.assertTrue(all(segment["windows"]["400"]["complete_windows"] > 0
                            for segment in quality["segments"]))


if __name__ == "__main__":
    unittest.main()
