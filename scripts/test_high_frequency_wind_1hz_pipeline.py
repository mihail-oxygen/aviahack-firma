"""Offline tests for integrity, missing seconds and leakage-safe splitting."""

import csv
import gzip
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import zlib

from scripts import high_frequency_wind_1hz_pipeline as pipeline
from scripts import high_frequency_wind_1hz_audit


class LongSonicSeriesTests(unittest.TestCase):
    def test_audit_identifies_conflicting_duplicates_and_isolated_spike(self):
        def row(second, speed):
            return {"_time": f"2025-01-01T00:00:{second:02d}Z",
                    "windspd_head": "0", "temp": "1", "winddir": "90",
                    "windspd": str(speed)}
        result = high_frequency_wind_1hz_audit.audit(
            [row(0, 1), row(1, 50), row(1, 2), row(2, 1)])
        self.assertEqual(result["duplicate_group_count"], 1)
        self.assertEqual(result["conflicting_group_count"], 1)
        self.assertEqual(result["conflicting_duplicate_rows"], 1)
        spike = result["retained_speed_ge_30_ms"][0]
        self.assertEqual((spike["previous_speed_ms"], spike["next_speed_ms"]), (1, 1))

    def test_utc_and_split_embargo(self):
        self.assertIsNone(pipeline.parse_time("2025-01-01T00:00:00"))
        self.assertIsNotNone(pipeline.parse_time("2025-01-01T00:00:00Z"))
        with patch.object(pipeline, "EMBARGO_ROWS", 2):
            assigned = [pipeline.split_for_index(i, 100) for i in range(100)]
        self.assertEqual(assigned.count(None), 8)
        self.assertEqual(assigned[68:72], [None] * 4)
        self.assertEqual(assigned[83:87], [None] * 4)

    def test_original_integrity_gaps_and_no_cross_split_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = ["_time,windspd_head,temp,winddir,windspd"]
            from datetime import datetime, timedelta, timezone
            start = datetime(2025, 1, 1, tzinfo=timezone.utc)
            for i in range(100):
                second = i if i < 50 else i + 2
                stamp = (start + timedelta(seconds=second)).isoformat().replace("+00:00", "Z")
                rows.append(f"{stamp},-1,2,90,{i % 5}")
            rows.insert(11, rows[10])  # exact duplicate remains counted, not trained twice
            rows.insert(12, rows[10].rsplit(",", 1)[0] + ",99")
            raw = ("\n".join(rows) + "\n").encode()
            encoder = zlib.compressobj(wbits=-15)
            compressed = encoder.compress(raw) + encoder.flush()
            path = root / "part-000.deflate"
            path.write_bytes(compressed)
            location = {"member_crc32": zlib.crc32(raw),
                        "uncompressed_size_bytes": len(raw)}
            qa = pipeline.first_pass([path], location)
            self.assertEqual(qa["raw_rows"], 102)
            self.assertEqual(qa["unique_timestamp_rows"], 100)
            self.assertEqual(qa["duplicate_timestamps"], 2)
            self.assertEqual(qa["duplicate_timestamps_with_conflicting_values"], 1)
            self.assertEqual(qa["missing_seconds_within_span"], 2)
            with patch.object(pipeline, "OUT", root / "out"), \
                 patch.object(pipeline, "ROOT", root), \
                 patch.object(pipeline, "EMBARGO_ROWS", 2), \
                 patch.object(pipeline, "ROWS_PER_FILE", 20):
                result = pipeline.export([path], location, qa)
            self.assertEqual(sum(result["counts"].values()), 100)
            seen = set()
            segments = {}
            for item in result["files"]:
                with gzip.open(root / item["path"], "rt", encoding="utf-8") as stream:
                    for row in csv.DictReader(stream):
                        self.assertNotIn(row["timestamp_utc"], seen)
                        seen.add(row["timestamp_utc"])
                        segments[row["timestamp_utc"]] = row["segment_id"]
            self.assertEqual(len(seen), 92)
            self.assertNotIn("2025-01-01T00:00:50Z", seen)
            self.assertNotIn("2025-01-01T00:00:51Z", seen)
            self.assertNotEqual(segments["2025-01-01T00:00:49Z"],
                                segments["2025-01-01T00:00:52Z"])
            self.assertLess(result["bounds"]["train"]["last"],
                            result["bounds"]["validation"]["first"])
            self.assertLess(result["bounds"]["validation"]["last"],
                            result["bounds"]["test"]["first"])


if __name__ == "__main__":
    unittest.main()
