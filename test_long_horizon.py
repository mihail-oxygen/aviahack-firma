import tempfile
import unittest

import numpy as np

from ml_wind.long_horizon_experiment import (
    HORIZONS,
    MetricBank,
    build_training_cache,
    iter_windows,
    training_strata,
    window_count,
)
from ml_wind.long_model import sensor_vectors


class LongHorizonExperimentTests(unittest.TestCase):
    def test_windows_match_all_horizons_and_never_cross_segments(self):
        first = np.arange(475 * 2, dtype=np.float32).reshape(475, 2)
        second = np.arange(480 * 2, dtype=np.float32).reshape(480, 2) + 10000
        vectors = np.concatenate((first, second))
        segment_ids = np.r_[
            np.zeros(len(first), dtype=np.int32),
            np.ones(len(second), dtype=np.int32),
        ]
        batches = list(iter_windows(vectors, segment_ids, stride=1, batch_size=7))
        self.assertEqual(sum(len(batch[0]) for batch in batches), 37)
        self.assertEqual(window_count(segment_ids, stride=1), 37)
        self.assertEqual(window_count(segment_ids, stride=10), 5)
        for _, deltas, latest, segment, origins in batches:
            target = deltas.reshape(len(origins), len(HORIZONS), 2) + latest[:, None, :]
            self.assertTrue(np.all(origins + max(HORIZONS) < len(segment)))
            for index, horizon in enumerate(HORIZONS):
                np.testing.assert_array_equal(target[:, index], segment[origins + horizon])

    def test_training_cache_is_deterministic_and_reusable(self):
        vectors = np.arange(520 * 2, dtype=np.float32).reshape(520, 2)
        segments = np.zeros(len(vectors), dtype=np.int32)
        progress = {}
        with tempfile.TemporaryDirectory() as directory:
            first = build_training_cache(vectors, segments, directory, "manifest", progress)
            second = ()
            try:
                self.assertEqual(first[0].shape, (7, 36))
                self.assertEqual(first[1].shape, (7, 2 * len(HORIZONS)))
                self.assertEqual(first[2].shape, (7, 2))
                progress["training_cache"] = {
                    "manifest_sha256": "manifest",
                    "stride_seconds": 10,
                    "horizons_seconds": list(HORIZONS),
                    "examples": 7,
                }
                second = build_training_cache(vectors, segments, directory, "manifest", progress)
                np.testing.assert_array_equal(first[0], second[0])
                np.testing.assert_array_equal(first[1], second[1])
            finally:
                for values in (first, second):
                    for array in values:
                        array._mmap.close()

    def test_train_derived_strata_and_empty_groups_are_reportable(self):
        latest = np.tile(np.array([[0.5, 0.0], [1.0, 0.0], [2.0, 0.0]]), (20, 1))
        deltas = np.tile(np.arange(2 * len(HORIZONS), dtype=np.float32), (len(latest), 1))
        thresholds = training_strata(latest, deltas)
        self.assertEqual(set(thresholds["rapid_change_p90_mps"]), {str(h) for h in HORIZONS})
        bank = MetricBank(thresholds)
        target = np.zeros((len(latest), len(HORIZONS), 2), dtype=np.float64)
        bank.add(target, target.copy(), latest)
        report = bank.report()
        self.assertEqual(report["all"]["1"]["examples"], len(latest))
        self.assertIsNone(report["all"]["1"]["direction_circular_mae_deg"])
        self.assertEqual(report["change_typical"]["1"]["examples"] +
                         report["change_rapid"]["1"]["examples"], len(latest))

    def test_direction_error_uses_circular_degrees(self):
        target = sensor_vectors([1.0], [359.0])
        prediction = sensor_vectors([1.0], [1.0])
        bank = MetricBank()
        bank.add(
            np.broadcast_to(target[:, None, :], (1, len(HORIZONS), 2)),
            np.broadcast_to(prediction[:, None, :], (1, len(HORIZONS), 2)),
            target,
        )
        self.assertAlmostEqual(
            bank.report()["all"]["1"]["direction_circular_mae_deg"], 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
