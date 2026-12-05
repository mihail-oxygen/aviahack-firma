"""Train and evaluate a causal Ridge wind-vector forecast on 1 Hz data."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from ml_wind.direction_metrics import direction_errors

from ml_wind.long_model import (
    FEATURE_COUNT,
    HORIZONS,
    HISTORY,
    _feature_rows,
    sensor_vectors,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/external/high_frequency_wind_1hz"
DEFAULT_OUTPUT = ROOT / "ml_wind/long_artifacts"
DATASET_COMMIT = "061c08786e950d2dbafaba9276f670399ed208a1"
SOURCE = "Koji Ito, Turbulence Dataset, DOI:10.5281/zenodo.17988010"
ALPHAS = (0.01, 0.1, 1., 10., 100.)
EMA_ALPHAS = (0.05, 0.1, 0.25, 0.5)
KALMAN_QS = (0.001, 0.01, 0.03, 0.1)
RIDGE_RSS = (FEATURE_COUNT + 1, 2 * len(HORIZONS))
REQUIRED_COLUMNS = (
    "timestamp_utc",
    "segment_id",
    "wind_speed_ms",
    "wind_direction_sensor_deg",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(data_dir, name):
    data_dir = Path(data_dir)
    manifest_path = data_dir / "split_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("source") != SOURCE:
        raise ValueError("Unexpected 1 Hz dataset source")
    expected_count = manifest["counts"][name]
    entries = [item for item in manifest["files"]
               if Path(item["path"]).name.startswith(name + "_")]
    vectors_parts = []
    segment_parts = []
    previous_timestamp = None
    previous_segment = None
    loaded_count = 0
    for item in entries:
        path = data_dir / Path(item["path"]).name
        if not path.is_file() or path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Missing or modified dataset shard: {path}")
        frame = pd.read_csv(
            path,
            compression="gzip",
            usecols=REQUIRED_COLUMNS,
            dtype={
                "segment_id": np.int32,
                "wind_speed_ms": np.float32,
                "wind_direction_sensor_deg": np.float32,
            },
            parse_dates=["timestamp_utc"],
        )
        if frame.empty:
            raise ValueError(f"Empty dataset shard: {path}")
        timestamps = (
            frame["timestamp_utc"]
            .astype("datetime64[ns, UTC]")
            .array.asi8
            // 1_000_000_000
        )
        segment_ids = frame["segment_id"].to_numpy(dtype=np.int32, copy=False)
        speeds = frame["wind_speed_ms"].to_numpy(dtype=np.float32, copy=False)
        directions = frame["wind_direction_sensor_deg"].to_numpy(dtype=np.float32, copy=False)
        if not (np.isfinite(speeds).all() and np.isfinite(directions).all()):
            raise ValueError(f"Non-finite measurements in {path}")
        if np.any(np.diff(segment_ids) < 0):
            raise ValueError(f"Segment IDs are not monotone in {path}")
        gaps = np.diff(timestamps)
        same_segment = segment_ids[1:] == segment_ids[:-1]
        if np.any(same_segment & (gaps != 1)) or np.any(~same_segment & (gaps <= 1)):
            raise ValueError(f"Segment IDs do not faithfully mark gaps in {path}")
        if previous_timestamp is not None:
            gap = int(timestamps[0] - previous_timestamp)
            same = int(segment_ids[0]) == previous_segment
            if (same and gap != 1) or (not same and gap <= 1):
                raise ValueError(f"Invalid segment continuity across shards at {path}")
        previous_timestamp = int(timestamps[-1])
        previous_segment = int(segment_ids[-1])
        vectors_parts.append(sensor_vectors(speeds, directions).astype(np.float32))
        segment_parts.append(segment_ids.copy())
        loaded_count += len(frame)
        print(f"verified {path.name}: {len(frame):,} rows", flush=True)
    if loaded_count != expected_count:
        raise ValueError(f"{name} row count {loaded_count} != manifest {expected_count}")
    return np.concatenate(vectors_parts), np.concatenate(segment_parts), manifest


def iter_examples(vectors, segment_ids, batch_size=16384):
    boundaries = np.flatnonzero(segment_ids[1:] != segment_ids[:-1]) + 1
    starts = np.r_[0, boundaries]
    ends = np.r_[boundaries, len(segment_ids)]
    max_horizon = max(HORIZONS)
    for start, end in zip(starts, ends):
        segment = vectors[start:end]
        if len(segment) < HISTORY + max_horizon:
            continue
        prefix = np.vstack((
            np.zeros((1, 2), dtype=np.float64),
            np.cumsum(segment, axis=0, dtype=np.float64),
        ))
        prefix_sq = np.vstack((
            np.zeros((1, 2), dtype=np.float64),
            np.cumsum(np.square(segment, dtype=np.float64), axis=0),
        ))
        first_origin = HISTORY - 1
        stop_origin = len(segment) - max_horizon
        for begin in range(first_origin, stop_origin, batch_size):
            origins = np.arange(begin, min(begin + batch_size, stop_origin), dtype=np.int64)
            feature_rows = _feature_rows(segment, origins, prefix, prefix_sq)
            target = np.stack([segment[origins + horizon] for horizon in HORIZONS], axis=1)
            latest = segment[origins]
            yield feature_rows, (target - latest[:, None, :]).reshape(len(origins), -1), latest, segment, origins


def training_statistics(vectors, segment_ids):
    total = np.zeros(FEATURE_COUNT, dtype=np.float64)
    total_sq = np.zeros(FEATURE_COUNT, dtype=np.float64)
    count = 0
    for x, _, _, _, _ in iter_examples(vectors, segment_ids):
        total += x.sum(axis=0)
        total_sq += np.square(x).sum(axis=0)
        count += len(x)
    if count == 0:
        raise ValueError("No complete 60-second history/30-second target windows in train")
    mean = total / count
    variance = np.maximum(total_sq / count - mean * mean, 0.)
    scale = np.sqrt(variance)
    scale[scale < 1e-8] = 1.
    return mean, scale, count


def ridge_sufficient_statistics(vectors, segment_ids, mean, scale):
    gram = np.zeros((FEATURE_COUNT + 1, FEATURE_COUNT + 1), dtype=np.float64)
    cross = np.zeros((FEATURE_COUNT + 1, 2 * len(HORIZONS)), dtype=np.float64)
    count = 0
    for x, delta, _, _, _ in iter_examples(vectors, segment_ids):
        standardized = (x - mean) / scale
        design = np.empty((len(x), FEATURE_COUNT + 1), dtype=np.float64)
        design[:, 0] = 1.
        design[:, 1:] = standardized
        gram += design.T @ design
        cross += design.T @ delta
        count += len(x)
    return gram, cross, count


def fit_ridge(gram, cross, alpha):
    regularizer = np.eye(gram.shape[0], dtype=np.float64) * alpha
    regularizer[0, 0] = 0.
    return np.linalg.solve(gram + regularizer, cross)


def ema_state(segment, origins, alpha):
    state = segment[origins - (HISTORY - 1)].astype(np.float64, copy=True)
    for offset in range(1, HISTORY):
        observation = segment[origins - (HISTORY - 1) + offset]
        state += alpha * (observation - state)
    return state


def kalman_state(segment, origins, process_noise):
    state = segment[origins - (HISTORY - 1)].astype(np.float64, copy=True)
    variance = np.full_like(state, 4.)
    for offset in range(1, HISTORY):
        prior = variance + process_noise
        gain = prior / (prior + 0.25)
        observation = segment[origins - (HISTORY - 1) + offset]
        state += gain * (observation - state)
        variance = (1. - gain) * prior
    return state


class MetricAccumulator:
    def __init__(self):
        n = len(HORIZONS)
        self.count = 0
        self.absolute_components = np.zeros(n)
        self.squared_components = np.zeros(n)
        self.absolute_speed = np.zeros(n)
        self.absolute_direction = np.zeros(n)
        self.direction_count = np.zeros(n, dtype=np.int64)
        self.undefined_direction_count = np.zeros(n, dtype=np.int64)

    def add(self, target, prediction):
        error = prediction - target
        target_speed = np.linalg.norm(target, axis=2)
        predicted_speed = np.linalg.norm(prediction, axis=2)
        direction_error, valid_direction, undefined = direction_errors(target, prediction)
        self.absolute_components += np.abs(error).sum(axis=(0, 2))
        self.squared_components += np.square(error).sum(axis=(0, 2))
        self.absolute_speed += np.abs(predicted_speed - target_speed).sum(axis=0)
        self.absolute_direction += (direction_error * valid_direction).sum(axis=0)
        self.direction_count += valid_direction.sum(axis=0)
        self.undefined_direction_count += undefined.sum(axis=0)
        self.count += len(target)

    def report(self):
        result = {}
        for index, horizon in enumerate(HORIZONS):
            denominator = 2 * self.count
            direction_count = int(self.direction_count[index])
            result[str(horizon)] = {
                "examples": self.count,
                "undefined_prediction_direction_examples": int(self.undefined_direction_count[index]),
                "vector_component_mae_mps": float(self.absolute_components[index] / denominator),
                "vector_component_rmse_mps": float(np.sqrt(self.squared_components[index] / denominator)),
                "speed_mae_mps": float(self.absolute_speed[index] / self.count),
                "direction_circular_mae_deg": (
                    float(self.absolute_direction[index] / direction_count)
                    if direction_count else None
                ),
                "direction_examples": direction_count,
            }
        result["mean_vector_component_mae_mps"] = float(
            self.absolute_components.sum() / (2 * self.count * len(HORIZONS)))
        return result


def evaluate(vectors, segment_ids, models, mean, scale):
    metrics = {name: MetricAccumulator() for name in models}
    for x, delta, latest, segment, origins in iter_examples(vectors, segment_ids):
        target = delta.reshape(len(x), len(HORIZONS), 2) + latest[:, None, :]
        for name, spec in models.items():
            if spec["kind"] == "ridge":
                design = np.empty((len(x), FEATURE_COUNT + 1), dtype=np.float64)
                design[:, 0] = 1.
                design[:, 1:] = (x - mean) / scale
                prediction = (design @ spec["weights"]).reshape(len(x), len(HORIZONS), 2)
                prediction += latest[:, None, :]
            else:
                if spec["kind"] == "no_forecast":
                    state = np.zeros_like(latest)
                elif spec["kind"] == "persistence":
                    state = latest
                elif spec["kind"] == "ema":
                    state = ema_state(segment, origins, spec["parameter"])
                elif spec["kind"] == "kalman":
                    state = kalman_state(segment, origins, spec["parameter"])
                else:
                    raise ValueError(f"Unknown forecast method: {spec['kind']}")
                prediction = np.broadcast_to(state[:, None, :], target.shape)
            metrics[name].add(target, prediction)
    return {name: accumulator.report() for name, accumulator in metrics.items()}


def write_report(output_dir, report, mean, scale, weights, test_metrics):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "ridge.npz").open("wb") as stream:
        np.savez_compressed(
            stream,
            feature_mean=mean,
            feature_scale=scale,
            weights=weights,
            horizons=np.asarray(HORIZONS, dtype=np.int32),
            history=np.asarray(HISTORY, dtype=np.int32),
        )
    with (output_dir / "results.json").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2))
    with (output_dir / "test_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = (
            "method",
            "horizon_seconds",
            "examples",
            "vector_component_mae_mps",
            "vector_component_rmse_mps",
            "speed_mae_mps",
            "direction_circular_mae_deg",
            "direction_examples",
        )
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for method, horizons in test_metrics.items():
            for horizon in HORIZONS:
                writer.writerow({
                    "method": method,
                    "horizon_seconds": horizon,
                    **horizons[str(horizon)],
                })


def run(data_dir=DEFAULT_DATA, output_dir=DEFAULT_OUTPUT):
    started = time.perf_counter()
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    manifest_hash = sha256(data_dir / "split_manifest.json")

    print("Loading and verifying chronological training split", flush=True)
    train_vectors, train_segments, _ = load_split(data_dir, "train")
    print("Computing train-only feature scaling", flush=True)
    mean, scale, train_examples = training_statistics(train_vectors, train_segments)
    print(f"Accumulating Ridge sufficient statistics from {train_examples:,} windows", flush=True)
    gram, cross, fit_examples = ridge_sufficient_statistics(
        train_vectors, train_segments, mean, scale)
    if train_examples != fit_examples:
        raise RuntimeError("Training passes produced different window counts")
    del train_vectors, train_segments

    ridge_models = {}
    for alpha in ALPHAS:
        ridge_models[f"ridge_alpha_{alpha:g}"] = {
            "kind": "ridge",
            "parameter": alpha,
            "weights": fit_ridge(gram, cross, alpha),
        }
    print("Scoring Ridge and mathematical baselines on validation", flush=True)
    val_vectors, val_segments, _ = load_split(data_dir, "validation")
    validation_models = dict(ridge_models)
    validation_models["persistence"] = {"kind": "persistence", "parameter": None}
    for alpha in EMA_ALPHAS:
        validation_models[f"ema_alpha_{alpha:g}"] = {
            "kind": "ema", "parameter": alpha,
        }
    for process_noise in KALMAN_QS:
        validation_models[f"kalman_q_{process_noise:g}"] = {
            "kind": "kalman", "parameter": process_noise,
        }
    validation = evaluate(val_vectors, val_segments, validation_models, mean, scale)
    ridge_names = [f"ridge_alpha_{alpha:g}" for alpha in ALPHAS]
    selected_ridge = min(
        ridge_names,
        key=lambda name: validation[name]["mean_vector_component_mae_mps"],
    )
    selected_ema = min(
        (f"ema_alpha_{alpha:g}" for alpha in EMA_ALPHAS),
        key=lambda name: validation[name]["mean_vector_component_mae_mps"],
    )
    selected_kalman = min(
        (f"kalman_q_{q:g}" for q in KALMAN_QS),
        key=lambda name: validation[name]["mean_vector_component_mae_mps"],
    )
    print(f"Validation selected {selected_ridge}, {selected_ema}, {selected_kalman}", flush=True)
    chosen_weights = ridge_models[selected_ridge]["weights"]
    del val_vectors, val_segments

    print("Scoring selected methods once on untouched chronological test", flush=True)
    test_vectors, test_segments, _ = load_split(data_dir, "test")
    test_models = {
        "ridge": {"kind": "ridge", "weights": chosen_weights},
        "no_forecast": {"kind": "no_forecast", "parameter": None},
        "persistence": validation_models["persistence"],
        "ema": validation_models[selected_ema],
        "kalman": validation_models[selected_kalman],
    }
    test = evaluate(test_vectors, test_segments, test_models, mean, scale)
    report = {
        "source": SOURCE,
        "license": "CC BY 4.0",
        "dataset_commit": DATASET_COMMIT,
        "split_manifest_sha256": manifest_hash,
        "chronological_split": manifest["counts"],
        "split_bounds_utc": manifest["bounds"],
        "history_seconds": HISTORY,
        "horizons_seconds": list(HORIZONS),
        "target": "wind-flow vector components in the documented sensor coordinate convention",
        "vector_convention": "(-speed*cos(direction), -speed*sin(direction)); not geographic U/V",
        "feature_count": FEATURE_COUNT,
        "features": "lags 0/1/2/5/10/20/30/59 s; rolling vector means/stds over 5/15/30/60 s; two vector trends",
        "training": {
            "examples": train_examples,
            "all_valid_origins_used": True,
            "feature_scaling": "mean/std computed on train only",
            "ridge_alphas": list(ALPHAS),
            "selected_ridge_alpha": float(ridge_models[selected_ridge]["parameter"]),
        },
        "validation": {
            "examples_per_method": validation[selected_ridge]["1"]["examples"],
            "selected_by": "mean component MAE, equally averaged over 1/5/10/30 second horizons",
            "selected_ridge": selected_ridge,
            "selected_ema": selected_ema,
            "selected_kalman": selected_kalman,
            "candidate_metrics": validation,
        },
        "test": test,
        "test_winner_by_mean_component_mae": min(
            test, key=lambda name: test[name]["mean_vector_component_mae_mps"]),
        "elapsed_training_and_evaluation_seconds": time.perf_counter() - started,
    }
    write_report(output_dir, report, mean, scale, chosen_weights, test)
    print(f"Saved trained model and metrics under {output_dir}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    report = run(args.data_dir, args.output_dir)
    print(json.dumps({
        "train_examples": report["training"]["examples"],
        "validation": report["validation"]["selected_by"],
        "test": report["test"],
        "test_winner": report["test_winner_by_mean_component_mae"],
        "elapsed_seconds": report["elapsed_training_and_evaluation_seconds"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
