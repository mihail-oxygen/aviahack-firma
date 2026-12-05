"""Re-evaluate frozen models: common angular mask, day blocks, absolute speeds.

No training or test-driven parameter selection is performed.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml_wind.forecast import ARTIFACTS, HORIZONS, METHODS, WindForecaster, validation_choice
from ml_wind.long_horizon_experiment import ScalarMetrics, iter_windows, atomic_json
from ml_wind.long_train import load_split, sha256

OUTPUT = Path(__file__).with_name('review_artifacts')
SPEED_BINS = {'lt2': (0., 2.), '2to5': (2., 5.), '5to10': (5., 10.), 'ge10': (10., np.inf)}


def block_interval(sums_a, sums_b, counts, block_days=4, repeats=2000, seed=7):
    """Paired circular moving-block bootstrap of calendar days, weighted by N."""
    rng = np.random.default_rng(seed)
    n = len(counts)
    starts = rng.integers(0, n, size=(repeats, int(np.ceil(n/block_days))))
    indices = ((starts[..., None]+np.arange(block_days)) % n).reshape(repeats, -1)[:, :n]
    denominator = counts[indices].sum(axis=1)
    delta = (sums_a-sums_b)[indices].sum(axis=1)/denominator
    return {'difference_mps': float((sums_a-sums_b).sum()/counts.sum()),
            'ci95_mps': np.quantile(delta, [.025, .975]).tolist(),
            'calendar_block_days': block_days, 'bootstrap_repeats': repeats, 'seed': seed}


def timestamps(data_dir, name, manifest):
    return np.concatenate([pd.read_csv(data_dir/Path(entry['path']).name,
        usecols=['timestamp_utc'])['timestamp_utc'].to_numpy(dtype='datetime64[s]')
        for entry in manifest['files'] if Path(entry['path']).name.startswith(name+'_')])


def run(data_dir, output=OUTPUT):
    data_dir, output = Path(data_dir), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    original = json.loads((ARTIFACTS/'results.json').read_text(encoding='utf-8'))
    if sha256(data_dir/'split_manifest.json') != original['split_manifest_sha256']:
        raise ValueError('Data differs from the frozen training experiment')
    chosen, scores = validation_choice(original)  # fixed BEFORE opening test
    models = {method: WindForecaster(method) for method in METHODS}
    vectors, segments, manifest = load_split(data_dir, 'test')
    stamps = timestamps(data_dir, 'test', manifest)
    first_day = stamps.min().astype('datetime64[D]')
    day_ids = (stamps.astype('datetime64[D]')-first_day).astype(int)
    days = int(day_ids.max()+1)
    banks = {m: {g: {h: ScalarMetrics() for h in HORIZONS}
             for g in ('all', *SPEED_BINS)} for m in METHODS}
    day_sums = {m: np.zeros(days) for m in METHODS}
    counts = np.zeros(days, dtype=np.int64)
    episodes = {}
    for batch, (x, delta, latest, segment, origins) in enumerate(iter_windows(vectors, segments)):
        # iter_windows yields a view of one segment; retain absolute UTC for blocks.
        start = (segment.ctypes.data-vectors.ctypes.data)//vectors.strides[0]
        absolute = start+origins
        targets = delta.reshape(-1, len(HORIZONS), 2)+latest[:, None, :]
        histories = segment[origins[:, None]-np.arange(59, -1, -1)]
        speed = np.linalg.norm(latest, axis=1)
        masks = {'all': np.ones(len(x), dtype=bool), **{
            name: (speed >= low) & (speed < high) for name, (low, high) in SPEED_BINS.items()}}
        counts += np.bincount(day_ids[absolute], minlength=days)
        for method, model in models.items():
            predictions = model.predict_batch(x, latest, histories)
            errors = np.abs(predictions-targets).mean(axis=(1, 2))
            day_sums[method] += np.bincount(day_ids[absolute], weights=errors, minlength=days)
            for name, mask in masks.items():
                for j, horizon in enumerate(HORIZONS):
                    banks[method][name][horizon].add(targets[mask, j], predictions[mask, j])
        # Deterministic diagnostic episodes, selected only by CURRENT speed.
        # No future error or winning method participates in episode selection.
        for name in ('lt2', '2to5', '5to10'):
            eligible = masks[name].copy()
            for existing in episodes.values():
                # Avoid overlapping snapshots of the same weather event.
                eligible &= np.abs((stamps[absolute]-np.datetime64(existing['origin_utc']))/
                                   np.timedelta64(1, 's')) >= 86400
            if name not in episodes and np.any(eligible):
                i = int(np.flatnonzero(eligible)[0])
                origin = int(origins[i])
                path = output/f'episode_{name}.npz'
                np.savez_compressed(path, history=segment[origin-59:origin+1],
                    future=segment[origin+1:origin+401])
                episodes[name] = {'file': path.name, 'origin_utc': str(stamps[absolute[i]]),
                                  'current_speed_mps': float(speed[i]),
                                  'future_max_speed_mps': float(np.linalg.norm(
                                      segment[origin+1:origin+401], axis=1).max())}
        if batch % 25 == 0:
            print(f'Scored {int(counts.sum()):,} common test windows', flush=True)
    metrics = {m: {g: {str(h): bank.report() for h, bank in groups.items()}
                  for g, groups in banks[m].items()} for m in METHODS}
    comparisons = {f'{a}_minus_{b}': {str(block): block_interval(
        day_sums[a], day_sums[b], counts, block_days=block) for block in (1, 4)}
        for a, b in (('catboost', 'ridge'), ('ridge', 'kalman'), ('catboost', 'kalman'))}
    valid_days = counts > 0
    report = {'protocol_version': 2, 'selected_ml_on_validation': chosen,
        'validation_component_mae_mps': scores,
        'manifest_sha256': sha256(data_dir/'split_manifest.json'),
        'angular_metric': 'target speed >0.1 m/s; predicted speed <=0.1 gets 180-degree loss',
        'speed_bins': 'current observed speed: [0,2), [2,5), [5,10), [10,infinity) m/s',
        'metrics': metrics, 'paired_day_bootstrap': comparisons,
        'calendar_days': days, 'nonempty_days': int(valid_days.sum()),
        'daily_component_mae_mps': {m: np.divide(day_sums[m], counts,
            out=np.zeros(days), where=valid_days).tolist() for m in METHODS},
        'daily_examples': counts.tolist(), 'first_day_utc': str(first_day),
        'flight_episodes': episodes,
        'episode_selection': 'first eligible origin per current-speed bin, at least 24h from earlier selections',
        'warnings': ['one station, overlapping windows, bootstrap is conditional on this series',
                     '1/4-day blocks are a sensitivity check, not proof of independence',
                     'absolute-speed bins are diagnostic, not model routing rules',
                     'forecast interpolation is model output, not measured 1 Hz targets']}
    atomic_json(output/'results.json', report)
    with (output/'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        rows = [dict(method=m, group=g, horizon_s=h, **r) for m, groups in metrics.items()
                for g, horizons in groups.items() for h, r in horizons.items()]
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'selection': chosen, 'validation': scores, 'bootstrap': comparisons,
                      'episodes': episodes}, indent=2), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
