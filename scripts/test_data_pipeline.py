"""Offline contract tests. All artifacts stay inside TemporaryDirectory."""

import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import data_pipeline as pipeline


def weather_fixture():
    return {
        "latitude": 61.5,
        "longitude": 129.0,
        "timezone": pipeline.LOCAL_ZONE,
        "utc_offset_seconds": 32400,
        "hourly_units": {"time": "iso8601", **{field: spec[1] for field, spec in pipeline.FIELDS.items()}},
        "hourly": {
            "time": [(datetime(2025, 1, 1) + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(8760)],
            **{field: [1000 if field == "surface_pressure" else 0] * 8760 for field in pipeline.FIELDS},
        },
    }


def osm_fixture():
    return {"elements": [
        {"type": "node", "id": 101, "lat": 61.0, "lon": 129.0, "tags": {"place": "town", "name": "Тест А", "population": "100"}},
        {"type": "way", "id": 202, "center": {"lat": 61.1, "lon": 129.2}, "tags": {"place": "village", "name": "Тест Б", "population": "unknown"}},
    ]}


class PipelineTests(unittest.TestCase):
    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return pipeline.main(list(map(str, args)))

    def test_weather_units_and_complete_year(self):
        data = weather_fixture()
        rows = pipeline.weather_rows(data, "point_1", "a" * 64)
        self.assertEqual(len(rows), 8760)
        self.assertTrue(pipeline.validate_rows("weather", rows)["valid"])
        data["hourly_units"]["wind_speed_10m"] = "km/h"
        with self.assertRaises(pipeline.DataError):
            pipeline.weather_rows(data, "point_1", "a" * 64)

    def test_missing_is_preserved_and_reported(self):
        data = weather_fixture()
        data["hourly"]["temperature_2m"][17] = None
        rows = pipeline.weather_rows(data, "point_1", "a" * 64)
        self.assertEqual(rows[17]["temperature_2m_c"], "")
        report = pipeline.validate_rows("weather", rows)
        self.assertFalse(report["valid"])
        self.assertEqual(report["missing"]["temperature_2m_c"], 1)

    def test_only_era5_snow_depth_is_optional_and_warned(self):
        data = weather_fixture()
        data["hourly"]["snow_depth"] = [None] * 8760
        rows = pipeline.weather_rows(data, "point_1", "a" * 64)
        report = pipeline.validate_rows("weather", rows)
        self.assertTrue(report["valid"])
        self.assertEqual(report["missing"]["snow_depth_m"], 8760)
        self.assertIn("unavailable_for_era5", report["warnings"][0])
        rows[0]["snow_depth_m"] = -1
        self.assertFalse(pipeline.validate_rows("weather", rows)["valid"])

    def test_duplicate_and_invalid_weather_time(self):
        data = weather_fixture()
        data["hourly"]["time"][1] = data["hourly"]["time"][0]
        with self.assertRaises(pipeline.DataError):
            pipeline.weather_rows(data, "point_1", "a" * 64)
        rows = pipeline.weather_rows(weather_fixture(), "point_1", "a" * 64)
        report = pipeline.validate_rows("weather", rows + rows[:1])
        self.assertEqual(report["duplicate_keys"], 1)
        self.assertFalse(report["valid"])
        rows[1]["time_local"] = "2025-1-1T0:00"
        self.assertFalse(pipeline.validate_rows("weather", rows)["valid"])

    def test_osm_coordinates_and_optional_population(self):
        rows = pipeline.settlements_rows(osm_fixture(), "b" * 64)
        self.assertTrue(pipeline.validate_rows("settlements", rows)["valid"])
        self.assertEqual(rows[1]["population"], "")
        self.assertEqual(rows[1]["coordinate_method"], "bbox_center")
        rows[1]["coordinate_method"] = "nominatim_centroid"
        self.assertTrue(pipeline.validate_rows("settlements", rows)["valid"])
        with self.assertRaises(pipeline.DataError):
            pipeline.settlements_rows({**osm_fixture(), "remark": "runtime error: timeout"}, "b" * 64)
        with self.assertRaises(pipeline.DataError):
            pipeline.settlements_rows({"elements": []}, "b" * 64)

    def test_deterministic_requests_and_temporal_constraints(self):
        settlements = pipeline.settlements_rows(osm_fixture(), "b" * 64)
        first = pipeline.request_rows(settlements, 500, 42)
        second = pipeline.request_rows(list(reversed(settlements)), 500, 42)
        self.assertEqual(first, second)
        self.assertNotEqual(first, pipeline.request_rows(settlements, 500, 43))
        self.assertTrue(pipeline.validate_rows("requests", first)["valid"])
        self.assertTrue(all(row["scenario"] == pipeline.SYNTHETIC_SCENARIO for row in first))
        first[0]["due_at"] = first[0]["ready_at"]
        self.assertFalse(pipeline.validate_rows("requests", first)["valid"])

    def test_number_rejects_nonfinite_bool_and_range(self):
        for value in [float("nan"), "inf", True, "", None, -1, 101]:
            with self.subTest(value=value), self.assertRaises(pipeline.DataError):
                pipeline.number(value, "percent", 0, 100)

    def test_input_scope_and_paths(self):
        for bbox in ["1,2,3", "2,1,1,3", "nan,1,2,3", "-91,1,2,3"]:
            with self.subTest(bbox=bbox), self.assertRaises(pipeline.DataError):
                pipeline.parse_bbox(bbox)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(pipeline.DataError):
                pipeline.safe_artifact(Path(temp), "../escape.json")
            path = Path(temp) / "keep.csv"
            path.write_bytes(b"existing")
            with self.assertRaises(pipeline.DataError):
                pipeline.atomic_bytes(path, b"new")
            self.assertEqual(path.read_bytes(), b"existing")

    def test_network_failure_is_not_substituted(self):
        with patch.object(pipeline, "urlopen", side_effect=URLError("offline")):
            with self.assertRaisesRegex(pipeline.DataError, "no substitute"):
                pipeline.download(pipeline.ARCHIVE_URL)
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw"
            with patch.object(pipeline, "download", side_effect=pipeline.DataError("offline")):
                code = self.run_cli("fetch-settlements", "--osm-relation", 1399817, "--output-dir", raw)
            self.assertEqual(code, 1)
            self.assertEqual(json.loads((raw / "manifest.json").read_text(encoding="utf-8"))["status"], "failed")
            self.assertEqual(self.run_cli("normalize-settlements", "--input-dir", raw, "--output", Path(temp) / "out.csv"), 1)
            self.assertFalse((Path(temp) / "out.csv").exists())

    def test_raw_to_csv_to_validation_and_synthetic_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            raw = base / "osm"
            payload = json.dumps(osm_fixture(), ensure_ascii=False).encode("utf-8")
            with patch.object(pipeline, "download", return_value=payload) as download:
                self.assertEqual(self.run_cli("fetch-settlements", "--osm-relation", 1399817, "--output-dir", raw), 0)
                self.assertIn("area(3601399817)", download.call_args.args[1].decode().replace("%28", "(").replace("%29", ")"))
            settlements = base / "settlements.csv"
            self.assertEqual(self.run_cli("normalize-settlements", "--input-dir", raw, "--output", settlements), 0)
            self.assertEqual(self.run_cli("validate", "--kind", "settlements", "--input", settlements), 0)
            requests = base / "requests.csv"
            self.assertEqual(self.run_cli("generate-requests", "--settlements", settlements, "--output", requests, "--count", 10, "--seed", 7), 0)
            self.assertEqual(self.run_cli("validate", "--kind", "requests", "--input", requests, "--settlements", settlements), 0)
            rows = pipeline.read_csv(requests, pipeline.REQUEST_COLUMNS)
            rows[0]["origin_id"] = "unknown"
            invalid = base / "invalid.csv"
            pipeline.write_csv(invalid, pipeline.REQUEST_COLUMNS, rows)
            self.assertEqual(self.run_cli("validate", "--kind", "requests", "--input", invalid, "--settlements", settlements), 1)
            (raw / "settlements.json").write_bytes(b"{}")
            self.assertEqual(self.run_cli("normalize-settlements", "--input-dir", raw, "--output", base / "tampered.csv"), 1)

    def test_weather_download_normalize_and_validate_cli(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            points = base / "points.csv"
            pipeline.write_csv(points, pipeline.POINT_COLUMNS, [{"point_id": "p1", "name": "Тест", "latitude": 61, "longitude": 129}])
            raw = base / "weather"
            with patch.object(pipeline, "download", return_value=json.dumps(weather_fixture()).encode("utf-8")) as download:
                self.assertEqual(self.run_cli("fetch-weather", "--points", points, "--output-dir", raw), 0)
                self.assertIn("models=era5", download.call_args.args[0])
                self.assertIn("wind_speed_unit=ms", download.call_args.args[0])
            output = base / "weather.csv"
            self.assertEqual(self.run_cli("normalize-weather", "--input-dir", raw, "--output", output), 0)
            self.assertEqual(self.run_cli("validate", "--kind", "weather", "--input", output), 0)
            self.assertEqual(len(pipeline.read_csv(output, pipeline.WEATHER_COLUMNS)), 8760)

    def test_schema_width_and_duplicate_point_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            points = Path(temp) / "points.csv"
            points.write_text("point_id,name,latitude,longitude\np1,Тест,61,129,extra\n", encoding="utf-8")
            with self.assertRaises(pipeline.DataError):
                pipeline.parse_points(points)
            points.write_text("point_id,name,latitude,longitude\np1,Тест,61,129\np1,Тест,62,130\n", encoding="utf-8")
            with self.assertRaises(pipeline.DataError):
                pipeline.parse_points(points)


if __name__ == "__main__":
    unittest.main()
