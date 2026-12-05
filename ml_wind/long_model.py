"""Causal wind-vector forecasting for the published 1 Hz sonic series."""
import json
from pathlib import Path

import numpy as np


HISTORY = 60
HORIZONS = (1, 5, 10, 30)
LAGS = (0, 1, 2, 5, 10, 20, 30, 59)
ROLLING_WINDOWS = (5, 15, 30, 60)
FEATURE_COUNT = 36


def sensor_vectors(speed, direction_deg):
    """Convert meteorological direction to flow in the documented sensor frame."""
    angle = np.deg2rad(np.asarray(direction_deg, dtype=np.float64))
    speed = np.asarray(speed, dtype=np.float64)
    return np.column_stack((-speed * np.cos(angle), -speed * np.sin(angle)))


def features(history):
    values = np.asarray(history, dtype=np.float64)
    if values.shape != (HISTORY, 2) or not np.isfinite(values).all():
        raise ValueError(f"Need {HISTORY} finite consecutive sensor-frame wind vectors")
    return _feature_rows(values, np.array([HISTORY - 1], dtype=np.int64))[0]


def _feature_rows(values, origins, prefix=None, prefix_sq=None):
    values = np.asarray(values, dtype=np.float64)
    origins = np.asarray(origins, dtype=np.int64)
    if prefix is None:
        prefix = np.vstack((np.zeros((1, 2)), np.cumsum(values, axis=0)))
    if prefix_sq is None:
        prefix_sq = np.vstack((np.zeros((1, 2)), np.cumsum(values * values, axis=0)))
    columns = [values[origins - lag] for lag in LAGS]
    means = []
    deviations = []
    for window in ROLLING_WINDOWS:
        end = origins + 1
        begin = end - window
        total = prefix[end] - prefix[begin]
        total_sq = prefix_sq[end] - prefix_sq[begin]
        mean = total / window
        means.append(mean)
        deviations.append(np.sqrt(np.maximum(total_sq / window - mean * mean, 0.)))
    columns.extend(means)
    columns.extend(deviations)
    columns.extend(((values[origins] - values[origins - 5]) / 5.,
                    (values[origins] - values[origins - 59]) / 59.))
    return np.concatenate(columns, axis=1)


class LongSeriesWindForecast:
    def __init__(self, directory):
        self.root = Path(directory)
        self.report = json.loads((self.root / "results.json").read_text(encoding="utf-8"))
        with np.load(self.root / "ridge.npz", allow_pickle=False) as artifact:
            self.feature_mean = artifact["feature_mean"]
            self.feature_scale = artifact["feature_scale"]
            self.weights = artifact["weights"]
            self.horizons = tuple(int(value) for value in artifact["horizons"])
        if self.horizons != HORIZONS or self.weights.shape != (FEATURE_COUNT + 1, 2 * len(HORIZONS)):
            raise ValueError("Forecast artifact has an incompatible feature or horizon schema")

    def predict(self, history):
        values = np.asarray(history, dtype=np.float64)
        row = features(values)
        standardized = (row - self.feature_mean) / self.feature_scale
        design = np.r_[1., standardized]
        delta = design @ self.weights
        return values[-1] + delta.reshape(len(HORIZONS), 2)
