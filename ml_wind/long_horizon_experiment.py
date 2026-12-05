"""Compare five causal wind forecasters on the large 1 Hz dataset."""
import argparse
import csv
import gc
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil

from ml_wind.long_model import FEATURE_COUNT, HISTORY, _feature_rows, features
from ml_wind.long_train import load_split, sha256
from ml_wind.direction_metrics import direction_errors


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/external/high_frequency_wind_1hz"
DEFAULT_OUTPUT = ROOT / "ml_wind/long_horizon_artifacts"
HORIZONS = (1, 5, 10, 30, 60, 120, 240, 400)
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
EMA_ALPHAS = (0.05, 0.1, 0.25, 0.5)
KALMAN_QS = (0.001, 0.01, 0.03, 0.1)
CATBOOST_DEPTHS = (3, 5)
CATBOOST_ITERATIONS = 200
CATBOOST_THREADS = 4
CATBOOST_TRAIN_STRIDE = 10
BATCH_SIZE = 16384


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def window_count(segment_ids, stride=1):
    ids = np.asarray(segment_ids)
    if stride < 1:
        raise ValueError("stride must be positive")
    boundaries = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(ids)]
    count = 0
    for start, end in zip(starts, ends):
        eligible = max(0, int(end - start) - HISTORY - max(HORIZONS) + 1)
        count += (eligible + stride - 1) // stride
    return count


def iter_windows(vectors, segment_ids, stride=1, batch_size=BATCH_SIZE):
    vectors = np.asarray(vectors)
    segment_ids = np.asarray(segment_ids)
    if vectors.ndim != 2 or vectors.shape[1] != 2 or len(vectors) != len(segment_ids):
        raise ValueError("vectors and segment_ids must be aligned N x 2 arrays")
    if stride < 1 or batch_size < 1:
        raise ValueError("stride and batch_size must be positive")
    boundaries = np.flatnonzero(segment_ids[1:] != segment_ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(segment_ids)]
    for start, end in zip(starts, ends):
        segment = vectors[start:end]
        first_origin = HISTORY - 1
        stop_origin = len(segment) - max(HORIZONS)
        if stop_origin <= first_origin:
            continue
        prefix = np.vstack((
            np.zeros((1, 2), dtype=np.float64),
            np.cumsum(segment, axis=0, dtype=np.float64),
        ))
        prefix_sq = np.vstack((
            np.zeros((1, 2), dtype=np.float64),
            np.cumsum(np.square(segment, dtype=np.float64), axis=0),
        ))
        block_origins = batch_size * stride
        for begin in range(first_origin, stop_origin, block_origins):
            origins = np.arange(
                begin, min(begin + block_origins, stop_origin), stride, dtype=np.int64)
            x = _feature_rows(segment, origins, prefix, prefix_sq)
            latest = segment[origins].astype(np.float32, copy=True)
            target = np.stack(
                [segment[origins + horizon] for horizon in HORIZONS], axis=1)
            delta = (target - latest[:, None, :]).reshape(len(origins), -1)
            yield x.astype(np.float32), delta.astype(np.float32), latest, segment, origins


def build_training_cache(vectors, segment_ids, output_dir, manifest_hash, progress):
    count = window_count(segment_ids, CATBOOST_TRAIN_STRIDE)
    paths = {
        "features": Path(output_dir) / "train_sample_features.npy",
        "deltas": Path(output_dir) / "train_sample_deltas.npy",
        "latest": Path(output_dir) / "train_sample_latest.npy",
    }
    cache_meta = {
        "manifest_sha256": manifest_hash,
        "stride_seconds": CATBOOST_TRAIN_STRIDE,
        "horizons_seconds": list(HORIZONS),
        "examples": count,
    }
    if progress.get("training_cache") == cache_meta and all(path.is_file() for path in paths.values()):
        x = np.load(paths["features"], mmap_mode="r")
        y = np.load(paths["deltas"], mmap_mode="r")
        latest = np.load(paths["latest"], mmap_mode="r")
        if x.shape == (count, FEATURE_COUNT) and y.shape == (count, 2 * len(HORIZONS)) and latest.shape == (count, 2):
            print(f"Reusing saved CatBoost/Ridge matched sample: {count:,} windows", flush=True)
            return x, y, latest

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    x_map = np.lib.format.open_memmap(
        paths["features"], mode="w+", dtype=np.float32, shape=(count, FEATURE_COUNT))
    y_map = np.lib.format.open_memmap(
        paths["deltas"], mode="w+", dtype=np.float32, shape=(count, 2 * len(HORIZONS)))
    latest_map = np.lib.format.open_memmap(
        paths["latest"], mode="w+", dtype=np.float32, shape=(count, 2))
    progress.setdefault("stages", {})["training_cache"] = {
        "status": "building",
        "completed_windows": 0,
        "expected_windows": count,
    }
    atomic_json(Path(output_dir) / "progress.json", progress)
    offset = 0
    for x, y, latest, _, _ in iter_windows(
            vectors, segment_ids, stride=CATBOOST_TRAIN_STRIDE):
        end = offset + len(x)
        x_map[offset:end] = x
        y_map[offset:end] = y
        latest_map[offset:end] = latest
        offset = end
        if offset and offset % 1_000_000 < BATCH_SIZE * CATBOOST_TRAIN_STRIDE:
            print(f"Cached {offset:,}/{count:,} training windows", flush=True)
            progress["stages"]["training_cache"]["completed_windows"] = offset
            atomic_json(Path(output_dir) / "progress.json", progress)
    if offset != count:
        raise RuntimeError(f"Training cache has {offset} rows, expected {count}")
    x_map.flush()
    y_map.flush()
    latest_map.flush()
    del x_map, y_map, latest_map
    progress["training_cache"] = cache_meta
    progress["stages"]["training_cache"] = {
        "status": "done",
        "completed_windows": offset,
        "expected_windows": count,
    }
    atomic_json(Path(output_dir) / "progress.json", progress)
    return (
        np.load(paths["features"], mmap_mode="r"),
        np.load(paths["deltas"], mmap_mode="r"),
        np.load(paths["latest"], mmap_mode="r"),
    )


def feature_statistics(batches):
    total = np.zeros(FEATURE_COUNT, dtype=np.float64)
    total_sq = np.zeros(FEATURE_COUNT, dtype=np.float64)
    count = 0
    for x, _, _, _, _ in batches:
        values = np.asarray(x, dtype=np.float64)
        total += values.sum(axis=0)
        total_sq += np.square(values).sum(axis=0)
        count += len(values)
    if not count:
        raise ValueError("No complete history/target windows")
    mean = total / count
    variance = np.maximum(total_sq / count - mean * mean, 0.0)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.0
    return mean, scale, count


def ridge_sufficient_statistics(batches, mean, scale):
    gram = np.zeros((FEATURE_COUNT + 1, FEATURE_COUNT + 1), dtype=np.float64)
    cross = np.zeros((FEATURE_COUNT + 1, 2 * len(HORIZONS)), dtype=np.float64)
    count = 0
    for x, delta, _, _, _ in batches:
        standardized = (np.asarray(x, dtype=np.float64) - mean) / scale
        design = np.empty((len(x), FEATURE_COUNT + 1), dtype=np.float64)
        design[:, 0] = 1.0
        design[:, 1:] = standardized
        gram += design.T @ design
        cross += design.T @ np.asarray(delta, dtype=np.float64)
        count += len(x)
    return gram, cross, count


def solve_ridge(gram, cross, alpha):
    regularizer = np.eye(gram.shape[0], dtype=np.float64) * alpha
    regularizer[0, 0] = 0.0
    return np.linalg.solve(gram + regularizer, cross)


def ema_state(segment, origins, alpha):
    state = segment[origins - (HISTORY - 1)].astype(np.float64, copy=True)
    for offset in range(1, HISTORY):
        observation = segment[origins - (HISTORY - 1) + offset]
        state += alpha * (observation - state)
    return state


def kalman_state(segment, origins, process_noise):
    state = segment[origins - (HISTORY - 1)].astype(np.float64, copy=True)
    variance = np.full_like(state, 4.0)
    for offset in range(1, HISTORY):
        prior = variance + process_noise
        gain = prior / (prior + 0.25)
        observation = segment[origins - (HISTORY - 1) + offset]
        state += gain * (observation - state)
        variance = (1.0 - gain) * prior
    return state


class ScalarMetrics:
    def __init__(self):
        self.count = 0
        self.component_abs = 0.0
        self.component_sq = 0.0
        self.speed_abs = 0.0
        self.direction_abs = 0.0
        self.direction_count = 0
        self.undefined_direction_count = 0

    def add(self, target, prediction):
        if not len(target):
            return
        error = prediction - target
        self.count += len(target)
        self.component_abs += float(np.abs(error).sum())
        self.component_sq += float(np.square(error).sum())
        target_speed = np.linalg.norm(target, axis=1)
        predicted_speed = np.linalg.norm(prediction, axis=1)
        self.speed_abs += float(np.abs(predicted_speed - target_speed).sum())
        direction_error, valid, undefined = direction_errors(target, prediction)
        self.undefined_direction_count += int(undefined.sum())
        if np.any(valid):
            self.direction_abs += float(direction_error[valid].sum())
            self.direction_count += int(valid.sum())

    def report(self):
        if not self.count:
            return {
                "examples": 0,
                "vector_component_mae_mps": None,
                "vector_component_rmse_mps": None,
                "speed_mae_mps": None,
                "direction_circular_mae_deg": None,
                "direction_examples": 0,
                "undefined_prediction_direction_examples": 0,
            }
        return {
            "examples": self.count,
            "vector_component_mae_mps": self.component_abs / (2 * self.count),
            "vector_component_rmse_mps": math.sqrt(self.component_sq / (2 * self.count)),
            "speed_mae_mps": self.speed_abs / self.count,
            "direction_circular_mae_deg": (
                self.direction_abs / self.direction_count if self.direction_count else None),
            "direction_examples": self.direction_count,
            "undefined_prediction_direction_examples": self.undefined_direction_count,
        }


class MetricBank:
    def __init__(self, stratification=None):
        self.metrics = {
            "all": {h: ScalarMetrics() for h in HORIZONS},
        }
        if stratification is not None:
            for name in ("speed_low", "speed_middle", "speed_high",
                         "change_typical", "change_rapid"):
                self.metrics[name] = {h: ScalarMetrics() for h in HORIZONS}
        self.stratification = stratification

    def add(self, target, prediction, latest):
        speed = np.linalg.norm(latest, axis=1)
        cuts = None
        speed_masks = None
        if self.stratification is not None:
            cuts = self.stratification["wind_speed_quantiles_mps"]
            speed_masks = (
                speed <= cuts[0],
                (speed > cuts[0]) & (speed <= cuts[1]),
                speed > cuts[1],
            )
        for index, horizon in enumerate(HORIZONS):
            y = target[:, index]
            p = prediction[:, index]
            self.metrics["all"][horizon].add(y, p)
            if self.stratification is None:
                continue
            for name, mask in zip(("speed_low", "speed_middle", "speed_high"), speed_masks):
                self.metrics[name][horizon].add(y[mask], p[mask])
            change = np.linalg.norm(target[:, index] - latest, axis=1)
            threshold = self.stratification["rapid_change_p90_mps"][str(horizon)]
            change_masks = (change < threshold, change >= threshold)
            for name, mask in zip(("change_typical", "change_rapid"), change_masks):
                self.metrics[name][horizon].add(y[mask], p[mask])

    def report(self):
        return {
            group: {str(h): metrics.report() for h, metrics in horizons.items()}
            for group, horizons in self.metrics.items()
        }


class RSSMonitor:
    def __init__(self, interval=0.1):
        self.process = psutil.Process()
        self.interval = interval
        self.baseline = self.process.memory_info().rss
        self.peak = [self.baseline]
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_event.wait(self.interval):
            self.peak[0] = max(self.peak[0], self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self.peak[0] = max(self.peak[0], self.process.memory_info().rss)


def make_model_prediction(spec, x, delta, latest, segment, origins, mean, scale):
    kind = spec["kind"]
    if kind == "ridge":
        design = np.empty((len(x), FEATURE_COUNT + 1), dtype=np.float64)
        design[:, 0] = 1.0
        design[:, 1:] = (np.asarray(x, dtype=np.float64) - mean) / scale
        predicted_delta = (design @ spec["weights"]).reshape(len(x), len(HORIZONS), 2)
        return predicted_delta + latest[:, None, :]
    if kind == "catboost":
        predicted_delta = np.asarray(spec["model"].predict(x), dtype=np.float64)
        return predicted_delta.reshape(len(x), len(HORIZONS), 2) + latest[:, None, :]
    if kind == "persistence":
        state = latest
    elif kind == "ema":
        state = ema_state(segment, origins, spec["parameter"])
    elif kind == "kalman":
        state = kalman_state(segment, origins, spec["parameter"])
    else:
        raise ValueError(f"Unknown forecast method: {kind}")
    return np.broadcast_to(state[:, None, :], (len(x), len(HORIZONS), 2))


def evaluate(vectors, segment_ids, models, mean_map, stratification=None, stride=1):
    banks = {name: MetricBank(stratification) for name in models}
    for x, delta, latest, segment, origins in iter_windows(vectors, segment_ids, stride=stride):
        target = delta.reshape(len(x), len(HORIZONS), 2) + latest[:, None, :]
        for name, spec in models.items():
            predicted = make_model_prediction(
                spec, x, delta, latest, segment, origins,
                mean_map[name][0], mean_map[name][1])
            banks[name].add(target, predicted, latest)
    return {name: bank.report() for name, bank in banks.items()}


def mean_component_mae(metrics):
    values = [
        metrics["all"][str(h)]["vector_component_mae_mps"]
        for h in HORIZONS
        if metrics["all"][str(h)]["vector_component_mae_mps"] is not None
    ]
    return float(np.mean(values))


def train_cache_ridge(x, y, batch_size=BATCH_SIZE):
    total = np.zeros(FEATURE_COUNT, dtype=np.float64)
    total_sq = np.zeros(FEATURE_COUNT, dtype=np.float64)
    count = len(x)
    for begin in range(0, count, batch_size):
        values = np.asarray(x[begin:begin + batch_size], dtype=np.float64)
        total += values.sum(axis=0)
        total_sq += np.square(values).sum(axis=0)
    mean = total / count
    variance = np.maximum(total_sq / count - mean * mean, 0.0)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.0
    gram = np.zeros((FEATURE_COUNT + 1, FEATURE_COUNT + 1), dtype=np.float64)
    cross = np.zeros((FEATURE_COUNT + 1, 2 * len(HORIZONS)), dtype=np.float64)
    for begin in range(0, count, batch_size):
        values = np.asarray(x[begin:begin + batch_size], dtype=np.float64)
        targets = np.asarray(y[begin:begin + batch_size], dtype=np.float64)
        standardized = (values - mean) / scale
        design = np.empty((len(values), FEATURE_COUNT + 1), dtype=np.float64)
        design[:, 0] = 1.0
        design[:, 1:] = standardized
        gram += design.T @ design
        cross += design.T @ targets
    return mean, scale, gram, cross, count


def train_streaming_ridge(vectors, segment_ids, stride=1):
    mean, scale, count = feature_statistics(
        iter_windows(vectors, segment_ids, stride=stride))
    gram, cross, fit_count = ridge_sufficient_statistics(
        iter_windows(vectors, segment_ids, stride=stride), mean, scale)
    if fit_count != count:
        raise RuntimeError(f"Ridge passes disagree: {count} vs {fit_count} windows")
    return mean, scale, gram, cross, count


def training_strata(latest, deltas):
    speed = np.linalg.norm(np.asarray(latest), axis=1)
    speed_quantiles = np.quantile(speed, [0.25, 0.75]).astype(float).tolist()
    changes = np.linalg.norm(
        np.asarray(deltas).reshape(len(deltas), len(HORIZONS), 2), axis=2)
    p90 = {
        str(horizon): float(np.quantile(changes[:, index], 0.9))
        for index, horizon in enumerate(HORIZONS)
    }
    return {
        "wind_speed_quantiles_mps": speed_quantiles,
        "wind_speed_groups": {
            "speed_low": f"<= {speed_quantiles[0]:.6g} m/s (train q25)",
            "speed_middle": f"> {speed_quantiles[0]:.6g} and <= {speed_quantiles[1]:.6g} m/s",
            "speed_high": f"> {speed_quantiles[1]:.6g} m/s (train q75)",
        },
        "rapid_change_p90_mps": p90,
        "rapid_change_definition": (
            "post-hoc held-out stratum: magnitude of future vector change from current "
            "wind >= train-sample 90th percentile for that horizon; not a model feature"),
    }


def save_ridge_artifacts(output_dir, name, mean, scale, weights, alpha):
    path = Path(output_dir) / f"{name}.npz"
    with path.open("wb") as stream:
        np.savez_compressed(
            stream,
            feature_mean=mean,
            feature_scale=scale,
            weights=weights,
            alpha=np.asarray(alpha),
            horizons=np.asarray(HORIZONS, dtype=np.int32),
            history=np.asarray(HISTORY, dtype=np.int32),
        )
    return path


def flatten_test_csv(path, test_metrics):
    fields = (
        "method", "stratum", "horizon_seconds", "examples",
        "vector_component_mae_mps", "vector_component_rmse_mps",
        "speed_mae_mps", "direction_circular_mae_deg", "direction_examples",
        "undefined_prediction_direction_examples",
    )
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, groups in test_metrics.items():
            for group, horizons in groups.items():
                for horizon in HORIZONS:
                    writer.writerow({
                        "method": method,
                        "stratum": group,
                        "horizon_seconds": horizon,
                        **horizons[str(horizon)],
                    })


def source_quality_summary(data_dir):
    quality_path = Path(data_dir) / "quality.json"
    anomaly_path = Path(data_dir) / "anomaly_audit.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.is_file() else {}
    audit = json.loads(anomaly_path.read_text(encoding="utf-8")) if anomaly_path.is_file() else {}
    return {
        "quality": {
            key: quality.get(key)
            for key in ("raw_rows", "unique_timestamp_rows", "duplicate_timestamps",
                        "duplicate_timestamps_with_conflicting_values", "gaps_over_one_second",
                        "missing_seconds_within_span", "wind_speed_max_ms", "station_coordinates",
                        "sensor_height_m")
        },
        "anomaly_audit": {
            "retained_speed_ge_30_ms_count": len(audit.get("retained_speed_ge_30_ms", [])),
            "speed_spread_ge_1_ms_groups": audit.get("groups_with_speed_spread_ge_1_ms"),
            "note": "The audited source issues were not silently filtered by this experiment.",
        },
    }


def load_or_train_catboost(depth, x, y, output_dir, progress, manifest_hash):
    from catboost import CatBoostRegressor

    model_path = Path(output_dir) / f"catboost_depth_{depth}.cbm"
    state = progress.setdefault("catboost_candidates", {}).get(str(depth), {})
    if state.get("trained") and model_path.is_file():
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        print(f"Reusing saved CatBoost depth={depth} model", flush=True)
        return model, state

    train_dir = Path(output_dir) / f"catboost_depth_{depth}_train"
    train_dir.mkdir(parents=True, exist_ok=True)
    snapshot = train_dir / "snapshot.cbsnapshot"
    progress.setdefault("catboost_candidates", {})[str(depth)] = {
        "trained": False,
        "depth": depth,
        "iterations": CATBOOST_ITERATIONS,
        "threads": CATBOOST_THREADS,
        "training_examples": len(x),
        "snapshot_file": str(snapshot),
        "status": "training; CatBoost snapshot enabled",
    }
    atomic_json(Path(output_dir) / "progress.json", progress)
    model = CatBoostRegressor(
        iterations=CATBOOST_ITERATIONS,
        depth=depth,
        loss_function="MultiRMSE",
        thread_count=CATBOOST_THREADS,
        random_seed=7,
        allow_writing_files=True,
        train_dir=str(train_dir),
        save_snapshot=True,
        snapshot_file=str(snapshot),
        snapshot_interval=120,
        verbose=25,
    )
    start = time.perf_counter()
    with RSSMonitor() as monitor:
        model.fit(x, y)
    elapsed = time.perf_counter() - start
    model.save_model(str(model_path))
    state = {
        "trained": True,
        "depth": depth,
        "iterations": CATBOOST_ITERATIONS,
        "threads": CATBOOST_THREADS,
        "training_examples": len(x),
        "elapsed_seconds": elapsed,
        "baseline_process_rss_bytes": monitor.baseline,
        "peak_process_rss_bytes": monitor.peak[0],
        "peak_rss_increase_bytes": max(0, monitor.peak[0] - monitor.baseline),
        "model_file": model_path.name,
        "model_file_bytes": model_path.stat().st_size,
        "training_sample_manifest_sha256": manifest_hash,
    }
    progress.setdefault("catboost_candidates", {})[str(depth)] = state
    atomic_json(Path(output_dir) / "progress.json", progress)
    return model, state


def benchmark_one(method, output_dir):
    from catboost import CatBoostRegressor
    from ml_wind.long_model import features

    output_dir = Path(output_dir)
    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    selection = json.loads(
        (output_dir / "benchmark_selection.json").read_text(encoding="utf-8"))
    history = np.load(output_dir / "benchmark_history.npy", allow_pickle=False)
    model = None
    model_state = None
    if method in ("ridge_matched", "ridge_full"):
        artifact = np.load(output_dir / f"{method}.npz", allow_pickle=False)
        model_state = {
            "mean": artifact["feature_mean"],
            "scale": artifact["feature_scale"],
            "weights": artifact["weights"],
        }
    elif method == "catboost":
        model = CatBoostRegressor()
        model.load_model(str(output_dir / selection["selected_models"]["catboost"]["file"]))
    elif method not in ("persistence", "ema", "kalman"):
        raise ValueError(f"Unknown benchmark method: {method}")
    loaded_rss = process.memory_info().rss
    current = history[-1]
    if method == "ridge_matched" or method == "ridge_full":
        spec = model_state
        def predict():
            row = features(history)
            design = np.r_[1.0, (row - spec["mean"]) / spec["scale"]]
            return current + (design @ spec["weights"]).reshape(len(HORIZONS), 2)
    elif method == "catboost":
        def predict():
            row = features(history)
            return current + np.asarray(model.predict(row[None, :])).reshape(len(HORIZONS), 2)
    elif method == "persistence":
        def predict():
            return np.broadcast_to(current, (len(HORIZONS), 2))
    elif method == "ema":
        alpha = selection["selected_models"]["ema"]["parameter"]
        def predict():
            state = history[0].copy()
            for observation in history[1:]:
                state += alpha * (observation - state)
            return np.broadcast_to(state, (len(HORIZONS), 2))
    else:
        process_noise = selection["selected_models"]["kalman"]["parameter"]
        def predict():
            state = history[0].copy()
            variance = np.ones(2) * 4.0
            for observation in history[1:]:
                prior = variance + process_noise
                gain = prior / (prior + 0.25)
                state += gain * (observation - state)
                variance = (1.0 - gain) * prior
            return np.broadcast_to(state, (len(HORIZONS), 2))

    for _ in range(50):
        predict()
    elapsed = []
    for _ in range(1000):
        start = time.perf_counter_ns()
        predict()
        elapsed.append(time.perf_counter_ns() - start)
    return {
        "median_inference_us": float(np.median(elapsed) / 1000.0),
        "p95_inference_us": float(np.percentile(elapsed, 95) / 1000.0),
        "runtime_baseline_rss_bytes": baseline_rss,
        "runtime_after_model_load_rss_bytes": loaded_rss,
        "runtime_model_rss_delta_bytes": max(0, loaded_rss - baseline_rss),
        "measurement": (
            "separate process; imports loaded before baseline; each timed call consumes the "
            "60-second history, builds features where applicable, and predicts all eight horizons"
        ),
    }


def run_probe_subprocesses(output_dir, methods):
    output = {}
    for method in methods:
        command = [
            sys.executable, "-B", "-m", "ml_wind.long_horizon_experiment",
            "--probe-method", method, "--output-dir", str(output_dir),
        ]
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, check=True)
        output[method] = json.loads(completed.stdout.strip().splitlines()[-1])
        print(f"Measured inference for {method}", flush=True)
    return output


def run(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT):
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "progress.json"
    manifest_path = data_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_hash = sha256(manifest_path)
    startup_memory = psutil.virtual_memory()
    config = {
        "angular_metric_version": 2,
        "manifest_sha256": manifest_hash,
        "horizons_seconds": list(HORIZONS),
        "history_seconds": HISTORY,
        "catboost_training_stride": CATBOOST_TRAIN_STRIDE,
        "catboost_depths": list(CATBOOST_DEPTHS),
        "catboost_iterations": CATBOOST_ITERATIONS,
    }
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("config") != config:
            raise ValueError("Progress checkpoint belongs to a different dataset or run configuration")
    else:
        progress = {"config": config, "stages": {}}
        atomic_json(progress_path, progress)

    print("Loading and verifying full chronological train split", flush=True)
    train_vectors, train_segments, _ = load_split(data_dir, "train")
    print("Building/reusing deterministic every-10-seconds shared training sample", flush=True)
    train_x, train_y, train_latest = build_training_cache(
        train_vectors, train_segments, output_dir, manifest_hash, progress)
    train_strata = training_strata(train_latest, train_y)
    progress["training_strata"] = train_strata
    atomic_json(progress_path, progress)

    ridge_path = output_dir / "ridge_candidates.npz"
    if progress.get("stages", {}).get("ridge_fit") == "done" and ridge_path.is_file():
        saved = np.load(ridge_path, allow_pickle=False)
        ridge_models = {}
        for name in ("ridge_matched", "ridge_full"):
            ridge_models[name] = {
                "mean": saved[f"{name}_mean"],
                "scale": saved[f"{name}_scale"],
                "weights": {
                    alpha: saved[f"{name}_weights_{alpha:g}"]
                    for alpha in RIDGE_ALPHAS
                },
            }
        ridge_training = json.loads((output_dir / "ridge_training.json").read_text(encoding="utf-8"))
    else:
        ridge_models = {}
        ridge_training = {}
        print("Fitting Ridge on the shared CatBoost sample", flush=True)
        start = time.perf_counter()
        with RSSMonitor() as monitor:
            sample_mean, sample_scale, sample_gram, sample_cross, sample_count = train_cache_ridge(
                train_x, train_y)
            ridge_models["ridge_matched"] = {
                "mean": sample_mean, "scale": sample_scale,
                "weights": {alpha: solve_ridge(sample_gram, sample_cross, alpha)
                            for alpha in RIDGE_ALPHAS},
            }
        ridge_training["ridge_matched"] = {
            "training_examples": sample_count,
            "training_stride_seconds": CATBOOST_TRAIN_STRIDE,
            "elapsed_seconds": time.perf_counter() - start,
            "baseline_process_rss_bytes": monitor.baseline,
            "peak_process_rss_bytes": monitor.peak[0],
            "peak_rss_increase_bytes": max(0, monitor.peak[0] - monitor.baseline),
        }
        print("Fitting full-data Ridge reference from streamed sufficient statistics", flush=True)
        start = time.perf_counter()
        with RSSMonitor() as monitor:
            full_mean, full_scale, full_gram, full_cross, full_count = train_streaming_ridge(
                train_vectors, train_segments, stride=1)
            ridge_models["ridge_full"] = {
                "mean": full_mean, "scale": full_scale,
                "weights": {alpha: solve_ridge(full_gram, full_cross, alpha)
                            for alpha in RIDGE_ALPHAS},
            }
        ridge_training["ridge_full"] = {
            "training_examples": full_count,
            "training_stride_seconds": 1,
            "elapsed_seconds": time.perf_counter() - start,
            "baseline_process_rss_bytes": monitor.baseline,
            "peak_process_rss_bytes": monitor.peak[0],
            "peak_rss_increase_bytes": max(0, monitor.peak[0] - monitor.baseline),
        }
        arrays = {}
        for name, model in ridge_models.items():
            arrays[f"{name}_mean"] = model["mean"]
            arrays[f"{name}_scale"] = model["scale"]
            for alpha, weights in model["weights"].items():
                arrays[f"{name}_weights_{alpha:g}"] = weights
        with ridge_path.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        atomic_json(output_dir / "ridge_training.json", ridge_training)
        progress["stages"]["ridge_fit"] = "done"
        atomic_json(progress_path, progress)
    del train_vectors, train_segments
    gc.collect()

    print("Training/resuming CatBoost MultiRMSE candidates", flush=True)
    catboost_models = {}
    catboost_training = {}
    for depth in CATBOOST_DEPTHS:
        model, state = load_or_train_catboost(
            depth, train_x, train_y, output_dir, progress, manifest_hash)
        catboost_models[f"catboost_depth_{depth}"] = {"kind": "catboost", "model": model}
        catboost_training[str(depth)] = state
    del train_x, train_y, train_latest
    gc.collect()
    progress["stages"]["catboost_training"] = "done"
    atomic_json(progress_path, progress)

    print("Loading and verifying full validation split", flush=True)
    val_vectors, val_segments, _ = load_split(data_dir, "validation")
    validation_cache = output_dir / "validation_metrics.json"
    if progress.get("stages", {}).get("validation") == "done" and validation_cache.is_file():
        validation = json.loads(validation_cache.read_text(encoding="utf-8"))
    else:
        validation_models = {}
        mean_map = {}
        for name, model in ridge_models.items():
            for alpha, weights in model["weights"].items():
                candidate = f"{name}_alpha_{alpha:g}"
                validation_models[candidate] = {
                    "kind": "ridge", "weights": weights,
                }
                mean_map[candidate] = (model["mean"], model["scale"])
        validation_models["persistence"] = {"kind": "persistence"}
        mean_map["persistence"] = (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT))
        for alpha in EMA_ALPHAS:
            name = f"ema_alpha_{alpha:g}"
            validation_models[name] = {"kind": "ema", "parameter": alpha}
            mean_map[name] = (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT))
        for process_noise in KALMAN_QS:
            name = f"kalman_q_{process_noise:g}"
            validation_models[name] = {"kind": "kalman", "parameter": process_noise}
            mean_map[name] = (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT))
        validation_models.update(catboost_models)
        for name in catboost_models:
            mean_map[name] = (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT))
        print("Scoring all candidates on the complete validation split", flush=True)
        validation = evaluate(val_vectors, val_segments, validation_models, mean_map)
        atomic_json(validation_cache, validation)
        progress["stages"]["validation"] = "done"
        atomic_json(progress_path, progress)

    selected = {}
    for name in ("ridge_matched", "ridge_full"):
        alpha = min(
            RIDGE_ALPHAS,
            key=lambda value: mean_component_mae(
                validation[f"{name}_alpha_{value:g}"]),
        )
        selected[name] = {"parameter": alpha}
    selected["ema"] = {"parameter": min(
        EMA_ALPHAS,
        key=lambda value: mean_component_mae(validation[f"ema_alpha_{value:g}"]),
    )}
    selected["kalman"] = {"parameter": min(
        KALMAN_QS,
        key=lambda value: mean_component_mae(validation[f"kalman_q_{value:g}"]),
    )}
    selected_depth = min(
        CATBOOST_DEPTHS,
        key=lambda value: mean_component_mae(validation[f"catboost_depth_{value}"]),
    )
    selected["catboost"] = {
        "parameter": selected_depth,
        "file": f"catboost_depth_{selected_depth}.cbm",
    }
    selected["persistence"] = {"parameter": None}
    selected["ridge_matched"]["file"] = "ridge_matched.npz"
    selected["ridge_full"]["file"] = "ridge_full.npz"
    atomic_json(output_dir / "benchmark_selection.json", {"selected_models": selected})
    print(f"Validation selected: {selected}", flush=True)
    del val_vectors, val_segments
    gc.collect()

    print("Loading and verifying untouched chronological test split", flush=True)
    test_vectors, test_segments, _ = load_split(data_dir, "test")
    # Persist one causal history to measure inference in isolated processes.
    for _, _, _, segment, origins in iter_windows(
            test_vectors, test_segments, stride=1, batch_size=1):
        history = segment[origins[0] - (HISTORY - 1):origins[0] + 1].copy()
        break
    else:
        raise ValueError("Test split contains no complete 400-second forecast window")
    np.save(output_dir / "benchmark_history.npy", history, allow_pickle=False)
    test_models = {
        "ridge_matched": {
            "kind": "ridge",
            "weights": ridge_models["ridge_matched"]["weights"][selected["ridge_matched"]["parameter"]],
        },
        "ridge_full": {
            "kind": "ridge",
            "weights": ridge_models["ridge_full"]["weights"][selected["ridge_full"]["parameter"]],
        },
        "catboost": catboost_models[f"catboost_depth_{selected_depth}"],
        "persistence": {"kind": "persistence"},
        "ema": {"kind": "ema", "parameter": selected["ema"]["parameter"]},
        "kalman": {"kind": "kalman", "parameter": selected["kalman"]["parameter"]},
    }
    mean_map = {
        "ridge_matched": (ridge_models["ridge_matched"]["mean"], ridge_models["ridge_matched"]["scale"]),
        "ridge_full": (ridge_models["ridge_full"]["mean"], ridge_models["ridge_full"]["scale"]),
        "catboost": (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT)),
        "persistence": (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT)),
        "ema": (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT)),
        "kalman": (np.zeros(FEATURE_COUNT), np.ones(FEATURE_COUNT)),
    }
    print("Scoring selected models on identical full test windows and strata", flush=True)
    test = evaluate(
        test_vectors, test_segments, test_models, mean_map,
        stratification=train_strata, stride=1)
    test_cache = output_dir / "test_metrics.json"
    atomic_json(test_cache, test)

    method_files = {
        "ridge_matched": output_dir / "ridge_matched.npz",
        "ridge_full": output_dir / "ridge_full.npz",
        "catboost": output_dir / selected["catboost"]["file"],
    }
    for name, spec in (
            ("ridge_matched", test_models["ridge_matched"]),
            ("ridge_full", test_models["ridge_full"])):
        model = ridge_models[name]
        save_ridge_artifacts(
            output_dir, name, model["mean"], model["scale"],
            spec["weights"], selected[name]["parameter"])
    # The candidate model already exists; preserve the chosen depth in a stable alias.
    catboost_selected_path = output_dir / selected["catboost"]["file"]
    method_files["catboost"] = catboost_selected_path

    print("Measuring inference and per-model RSS in isolated processes", flush=True)
    inference = run_probe_subprocesses(
        output_dir,
        ["persistence", "ema", "kalman", "ridge_matched", "ridge_full", "catboost"])
    model_resources = {
        name: {
            "model_file": str(path.name) if path.is_file() else None,
            "model_file_bytes": path.stat().st_size if path.is_file() else 0,
            **inference[name],
        }
        for name, path in method_files.items()
    }
    model_resources.update({
        name: {
            "model_file": None,
            "model_file_bytes": 0,
            **inference[name],
        }
        for name in ("persistence", "ema", "kalman")
    })
    for name, training in (
            ("ridge_matched", ridge_training["ridge_matched"]),
            ("ridge_full", ridge_training["ridge_full"])):
        model_resources[name].update(training)
    model_resources["catboost"].update(catboost_training[str(selected_depth)])

    report = {
        "angular_metric_version": 2,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": os.cpu_count(),
            "catboost": __import__("catboost").__version__,
            "numpy": np.__version__,
            "ram_total_bytes_at_start": startup_memory.total,
            "ram_available_bytes_at_start": startup_memory.available,
        },
        "source": "Koji Ito, Turbulence Dataset, DOI:10.5281/zenodo.17988010",
        "license": "CC BY 4.0",
        "dataset_commit": "061c08786e950d2dbafaba9276f670399ed208a1",
        "split_manifest_sha256": manifest_hash,
        "split_bounds_utc": manifest["bounds"],
        "split_row_counts": manifest["counts"],
        "source_quality": source_quality_summary(data_dir),
        "history_seconds": HISTORY,
        "horizons_seconds": list(HORIZONS),
        "target": "future sensor-frame wind vector; models predict vector deltas from current vector",
        "vector_convention": "(-speed*cos(direction), -speed*sin(direction)); not geographic U/V",
        "feature_count": FEATURE_COUNT,
        "features": "lags 0/1/2/5/10/20/30/59 s; vector means/stds over 5/15/30/60 s; two vector trends",
        "leakage_controls": [
            "training, validation, and test are the supplied chronological split with a 1600-row embargo",
            "windows are generated within one contiguous segment; none crosses a missing-time gap",
            "only causal 60-second history is used for features",
            "feature normalization is fitted only on each model's training sample",
            "Ridge alpha, CatBoost depth, EMA alpha, and Kalman Q are selected on validation only",
            "the full chronological test is evaluated after selection and is shared by all methods",
        ],
        "comparison_design": {
            "primary_fair_comparison": (
                "Ridge matched and CatBoost use the same deterministic train origins "
                "(one every 10 seconds within each eligible segment); all five requested "
                "methods are scored on the same full test windows"),
            "ridge_full": (
                "additional sample-size reference trained on all eligible train origins; "
                "not part of the matched-training-sample ranking"),
            "catboost": (
                f"CPU MultiRMSE, depths {list(CATBOOST_DEPTHS)}, {CATBOOST_ITERATIONS} iterations, "
                f"{CATBOOST_THREADS} threads; selected by mean validation component MAE"),
            "ridge_alphas": list(RIDGE_ALPHAS),
            "ema_alphas": list(EMA_ALPHAS),
            "kalman_process_noise_candidates": list(KALMAN_QS),
        },
        "training": {
            "ridge_matched": ridge_training["ridge_matched"],
            "ridge_full": ridge_training["ridge_full"],
            "catboost_candidates": catboost_training,
            "selected_ridge_alphas": {
                name: selected[name]["parameter"] for name in ("ridge_matched", "ridge_full")
            },
            "selected_ema_alpha": selected["ema"]["parameter"],
            "selected_kalman_q": selected["kalman"]["parameter"],
            "selected_catboost_depth": selected["catboost"]["parameter"],
        },
        "validation_selection": {
            "metric": "equal mean across eight horizon-specific vector-component MAEs",
            "selected_models": selected,
            "candidate_metrics": validation,
        },
        "test_metrics": test,
        "resources": model_resources,
        "stratification": train_strata,
        "test_winner_by_matched_sample_mae": min(
            ("ridge_matched", "catboost", "persistence", "ema", "kalman"),
            key=lambda name: mean_component_mae(test[name]),
        ),
        "warnings": [
            "source audit reports conflicting duplicate timestamps and extreme speed observations; no additional filtering was applied",
            "test is later in the same source series, not an independent location, sensor, or season",
            "speed/change strata are diagnostic held-out slices; rapid-change labels use target truth only after prediction for analysis",
            "sensor frame cannot be mapped to simulator ENU without verified installation orientation and location",
        ],
    }
    atomic_json(output_dir / "results.json", report)
    flatten_test_csv(output_dir / "test_metrics.csv", test)
    progress["stages"]["test_and_resources"] = "done"
    progress["results_sha256"] = sha256(output_dir / "results.json")
    atomic_json(progress_path, progress)
    print(f"Saved expanded-horizon results and progress under {output_dir}", flush=True)
    return report


def probe_method(method, output_dir):
    result = benchmark_one(method, output_dir)
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--probe-method", choices=(
        "persistence", "ema", "kalman", "ridge_matched", "ridge_full", "catboost"))
    args = parser.parse_args()
    if args.probe_method:
        probe_method(args.probe_method, args.output_dir)
        return
    report = run(args.data_dir, args.output_dir)
    print(json.dumps({
        "training": report["training"],
        "selected": report["validation_selection"]["selected_models"],
        "test_winner": report["test_winner_by_matched_sample_mae"],
        "resource_summary": report["resources"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
