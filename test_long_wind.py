import csv
import gzip
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ml_wind.long_model import (
    FEATURE_COUNT,
    HISTORY,
    HORIZONS,
    LongSeriesWindForecast,
    features,
    sensor_vectors,
)
from ml_wind.long_train import evaluate, iter_examples, load_split, write_report


class LongWindForecastTests(unittest.TestCase):
    def test_sensor_vector_conversion_and_feature_shape(self):
        np.testing.assert_allclose(sensor_vectors([3.], [0.]), [[-3., 0.]], atol=1e-12)
        history = np.arange(HISTORY * 2, dtype=float).reshape(HISTORY, 2)
        self.assertEqual(features(history).shape, (36,))

    def test_features_reject_incomplete_or_nonfinite_history(self):
        with self.assertRaises(ValueError):
            features(np.zeros((HISTORY - 1, 2)))
        history = np.zeros((HISTORY, 2))
        history[-1, 0] = np.nan
        with self.assertRaises(ValueError):
            features(history)

    def test_report_saves_loadable_model_and_flat_test_metrics(self):
        test = {
            "ridge": {
                str(horizon): {
                    "examples": 3,
                    "vector_component_mae_mps": 0.1,
                    "vector_component_rmse_mps": 0.2,
                    "speed_mae_mps": 0.15,
                    "direction_circular_mae_deg": 2.0,
                    "direction_examples": 3,
                }
                for horizon in HORIZONS
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            mean = np.zeros(FEATURE_COUNT)
            scale = np.ones(FEATURE_COUNT)
            weights = np.zeros((FEATURE_COUNT + 1, 2 * len(HORIZONS)))
            write_report(directory, {}, mean, scale, weights, test)
            model = LongSeriesWindForecast(directory)
            history = np.arange(HISTORY * 2, dtype=float).reshape(HISTORY, 2)
            np.testing.assert_array_equal(
                model.predict(history),
                np.broadcast_to(history[-1], (len(HORIZONS), 2)),
            )
            with open(Path(directory) / "test_metrics.csv", newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(HORIZONS))
            self.assertEqual({row["horizon_seconds"] for row in rows}, {str(h) for h in HORIZONS})

    def test_windows_stay_inside_segments_and_targets_are_future(self):
        first = np.arange(95 * 2, dtype=np.float32).reshape(95, 2)
        second = np.arange(90 * 2, dtype=np.float32).reshape(90, 2) + 1000
        values = np.concatenate((first, second))
        segments = np.r_[np.zeros(len(first), dtype=np.int32),
                         np.ones(len(second), dtype=np.int32)]
        batches = list(iter_examples(values, segments, batch_size=3))
        self.assertEqual(sum(len(batch[0]) for batch in batches), 7)
        for _, deltas, latest, segment, origins in batches:
            target_vectors = deltas.reshape(len(origins), len(HORIZONS), 2)
            target_vectors += latest[:, None, :]
            for horizon_index, horizon in enumerate(HORIZONS):
                np.testing.assert_array_equal(
                    target_vectors[:, horizon_index],
                    segment[origins + horizon],
                )
            self.assertTrue(np.all(latest[:, 0] < 1000) or np.all(latest[:, 0] >= 1000))

    def test_no_forecast_baseline_predicts_zero_vector(self):
        vectors = np.ones((100, 2), dtype=np.float32)
        segments = np.zeros(100, dtype=np.int32)
        metrics = evaluate(
            vectors,
            segments,
            {"no_forecast": {"kind": "no_forecast", "parameter": None}},
            np.zeros(36),
            np.ones(36),
        )
        self.assertEqual(metrics["no_forecast"]["1"]["examples"], 11)
        self.assertAlmostEqual(metrics["no_forecast"]["1"]["vector_component_mae_mps"], 1.)
        self.assertEqual(metrics["no_forecast"]["1"]["direction_circular_mae_deg"], 180.)
        self.assertEqual(metrics["no_forecast"]["1"]["direction_examples"], 11)
        self.assertEqual(metrics["no_forecast"]["1"]["undefined_prediction_direction_examples"], 11)

    def test_loader_checks_manifest_hash_and_segment_gaps(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "train_000.csv.gz"
            start = datetime(2025, 1, 1, tzinfo=timezone.utc)
            with gzip.open(data, "wt", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "timestamp_utc", "segment_id", "wind_speed_ms",
                    "headwind_sensor_axis_ms", "sonic_temperature_c",
                    "wind_direction_sensor_deg",
                ])
                for index in range(90):
                    timestamp = start + timedelta(seconds=index)
                    writer.writerow([timestamp.isoformat().replace("+00:00", "Z"),
                                     0, 1., 0., 10., 0.])
            manifest = {
                "source": "Koji Ito, Turbulence Dataset, DOI:10.5281/zenodo.17988010",
                "counts": {"train": 90},
                "files": [{
                    "path": "data/processed/high_frequency_wind_1hz/train_000.csv.gz",
                    "size_bytes": data.stat().st_size,
                    "sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                }],
            }
            (root / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            vectors, segments, _ = load_split(root, "train")
            self.assertEqual(vectors.shape, (90, 2))
            self.assertEqual(int(segments[-1]), 0)
            self.assertEqual(sum(len(batch[0]) for batch in iter_examples(vectors, segments)), 1)


if __name__ == "__main__":
    unittest.main()
