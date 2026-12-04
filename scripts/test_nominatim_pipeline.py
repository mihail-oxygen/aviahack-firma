"""Offline Nominatim fallback and geometry tests."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import data_pipeline as core
import nominatim_pipeline as nominatim


def store(base, stem, result):
    payload = json.dumps([result], ensure_ascii=False).encode("utf-8")
    core.atomic_bytes(base / (stem + ".json"), payload)
    core.write_json(base / (stem + ".provenance.json"), {"url": nominatim.NOMINATIM_URL + "?q=example", "http_status": 200, "sha256": core.sha256(payload), "bytes": len(payload)})


class NominatimTests(unittest.TestCase):
    def run_cli(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return nominatim.main(list(map(str, args)))

    def test_polygon_holes_multipolygon_and_antimeridian(self):
        ring = [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]]
        hole = [[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]
        geometry = {"type": "Polygon", "coordinates": [ring, hole]}
        self.assertTrue(nominatim.inside_geometry(0.5, 0.5, geometry))
        self.assertFalse(nominatim.inside_geometry(2, 2, geometry))
        self.assertFalse(nominatim.inside_geometry(5, 2, geometry))
        self.assertTrue(nominatim.inside_geometry(0.5, 0.5, {"type": "MultiPolygon", "coordinates": [[ring]]}))
        with self.assertRaises(core.DataError):
            nominatim.inside_ring(0, 0, [[179, 0], [-179, 0], [-179, 1], [179, 0]])

    def test_normalize_cached_results_then_reject_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            store(base, "nominatim_district", {"name": "Тестовый улус", "geojson": {"type": "Polygon", "coordinates": [[[120, 60], [130, 60], [130, 65], [120, 65], [120, 60]]]}})
            store(base, "nominatim_p1", {"osm_type": "node", "osm_id": 1, "type": "village", "name": "Тест", "lat": "61.5000", "lon": "129.0000", "address": {"county": "Тестовый улус"}})
            args = ["normalize", "--input-dir", base, "--point-ids", "p1", "--output-settlements", base / "settlements.csv", "--output-points", base / "points.csv", "--output-report", base / "report.json"]
            self.assertEqual(self.run_cli(*args), 0)
            rows = core.read_csv(base / "settlements.csv", core.SETTLEMENT_COLUMNS)
            self.assertEqual(rows[0]["latitude"], "61.5000")
            self.assertEqual(rows[0]["coordinate_method"], "nominatim_centroid")
            self.assertTrue(core.validate_rows("settlements", rows)["valid"])
            (base / "nominatim_p1.json").write_bytes(b"[]")
            with self.assertRaisesRegex(core.DataError, "hash/length"):
                nominatim.cached_result(base, "nominatim_p1")

    def test_fetch_persists_response_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "nominatim_p1.json"
            with patch.object(nominatim.time, "sleep"), patch.object(core, "download", return_value=b"[]"):
                self.assertEqual(self.run_cli("fetch", "--query", "Explicit place", "--output", raw), 0)
            provenance = json.loads(raw.with_suffix(".provenance.json").read_bytes())
            self.assertEqual(provenance["status"], "complete")
            self.assertEqual(provenance["sha256"], core.sha256(b"[]"))
            with self.assertRaisesRegex(core.DataError, "Exactly one"):
                nominatim.cached_result(raw.parent, raw.stem)


if __name__ == "__main__":
    unittest.main()
