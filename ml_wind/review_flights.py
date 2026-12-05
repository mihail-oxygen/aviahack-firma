"""Paired software flights with 1 Hz record replay and frozen causal forecasts."""
import argparse
import csv
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil

from cellular_sim import CellularSimulation
from ml_wind.forecast import ARTIFACTS, WindForecaster, SimulationForecastAdapter
from ml_wind.long_horizon_experiment import atomic_json
from ml_wind.long_train import sha256
from ml_wind.review_experiment import OUTPUT

METHODS = ('autopilot', 'persistence', 'ema', 'kalman', 'ridge', 'catboost')


def route_distance(xy, points):
    segments = np.diff(points[:, :2], axis=0)
    fraction = np.clip(np.sum((xy-points[:-1, :2])*segments, axis=1)/
                       np.sum(segments*segments, axis=1), 0., 1.)
    feet = points[:-1, :2]+fraction[:, None]*segments
    return float(np.linalg.norm(feet-xy, axis=1).min())


def run_flight(method, record, route_name, rotation, gap, *, navigation_method=None, seed=7,
               connected_s=40, online_margin=.1, ridge_weight=.5):
    history, future = record['history'], record['future']
    duration = connected_s+gap+25
    length = 20.*(duration+(400 if connected_s > 40 else 60))
    route = np.array([[0., 0., 500.], [length, 0., 500.]])
    if route_name == 'bend':
        route = np.array([[0., 0., 500.], [length*.5, length*.06, 500.], [length, 0., 500.]])
    angle = np.deg2rad(rotation)
    transform = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    replay = np.vstack((history[-1], future))@transform.T

    def hidden_wind(x, y, z, t):
        # Linear interpolation is solely a physics stepping assumption between
        # measured 1 Hz samples. It is not extra training/observation data.
        if t > len(future):
            raise ValueError('Flight exceeded observed replay')
        index = min(int(t), len(replay)-2)
        value = replay[index]+(t-index)*(replay[index+1]-replay[index])
        return np.r_[value, 0.]

    holder = {}
    def signal(x, y):
        time = holder['sim'].time
        if time < connected_s-15:
            return 1.
        if time < connected_s:
            return (connected_s-time)/15.
        return 0. if time < connected_s+gap else 1.

    predictor = None
    if method != 'autopilot':
        # Identical pre-flight GNSS-derived wind observations, noise and seed.
        noise = np.random.default_rng(seed).normal(0., .3, history.shape)
        if method in ('auto','shadow'):
            from ml_wind.online import OnlineSimulationAdapter
            predictor = OnlineSimulationAdapter(shadow=method=='shadow',margin=online_margin,
                rotation_deg=rotation,history=(history+noise)[:-1],timestamps=np.arange(-59.,0.))
        elif method=='blend':
            from ml_wind.averaging import AveragingWindForecaster
            predictor=SimulationForecastAdapter(AveragingWindForecaster(ridge_weight),rotation,
                (history+noise)[:-1],np.arange(-59.,0.))
        else:
            predictor = SimulationForecastAdapter(WindForecaster(method), rotation,
                (history+noise)[:-1], np.arange(-59., 0.))
    navigation_predictor = None
    if navigation_method is not None:
        noise = np.random.default_rng(seed).normal(0., .3, history.shape)
        navigation_predictor = SimulationForecastAdapter(WindForecaster(navigation_method), rotation,
            (history+noise)[:-1], np.arange(-59., 0.))
    sim = CellularSimulation(route, speed_mps=20., wind=hidden_wind,
        control_mode='autopilot' if method == 'autopilot' else 'persistence',
        wind_predictor=predictor, navigation_predictor=navigation_predictor, signal_quality=signal,
        gnss_available=lambda x,y: not (connected_s <= holder['sim'].time < connected_s+gap),
        measurement_noise_m=.8, wind_measurement_noise_mps=.3, seed=seed)
    holder['sim'] = sim
    # The baseline receives the same pre-flight measurements as the predictors.
    shared = history+np.random.default_rng(seed).normal(0., .3, history.shape)
    filtered = shared[0].copy()
    for measurement in shared[1:]:
        filtered += .25*(measurement-filtered)
    sim.onboard_wind_vector = filtered@transform.T
    sim.onboard_crosswind = float(np.dot(sim.onboard_wind_vector, sim.nav_normal))
    errors, nav, outage_errors = [], [], []
    start = perf_counter()
    cpu_start = __import__('time').process_time()
    rss_peak = psutil.Process().memory_info().rss
    for _ in range(duration):
        sim.step(1.)
        error = route_distance(sim.actual_xy, route)
        errors.append(error)
        rss_peak = max(rss_peak, psutil.Process().memory_info().rss)
        if not sim.gnss_up:
            nav.append(float(np.linalg.norm(sim.estimated_xy-sim.actual_xy)))
            outage_errors.append(error)
    result = dict(method=method, route=route_name, rotation_deg=rotation, outage_s=gap,
        duration_s=duration, samples=len(errors), mae_m=float(np.mean(errors)),
        rmse_m=float(np.sqrt(np.mean(np.square(errors)))), max_deviation_m=float(np.max(errors)),
        final_deviation_m=float(errors[-1]), outage_mae_m=float(np.mean(outage_errors)),
        nav_mae_m=float(np.mean(nav)), nav_rmse_m=float(np.sqrt(np.mean(np.square(nav)))),
        nav_max_m=float(np.max(nav)), nav_final_m=float(nav[-1]),
        compute_s=perf_counter()-start, cpu_s=__import__('time').process_time()-cpu_start,
        prediction_compute_s=sim.prediction_compute_seconds, process_peak_rss_bytes=rss_peak,
        delivered_plans=sum(event['event']=='instruction_delivered' for event in sim.events),
        offline_gnss_samples=len(nav))
    if method in ('auto','shadow'):
        result.update(online_compute_s=predictor.forecaster.online_compute_s,
            mature_pairs=predictor.forecaster.mature_pairs,
            switches=len(predictor.forecaster.switches),
            issued_shadow_forecasts=predictor.forecaster.issued_forecasts,
            uploaded_choices=predictor.uploaded_choices,
            switch_log=predictor.forecaster.switches)
    return result


def main(output=OUTPUT):
    output = Path(output)
    review = json.loads((output/'results.json').read_text(encoding='utf-8'))
    checkpoint = output/'flight_progress.json'
    rows = json.loads(checkpoint.read_text(encoding='utf-8')) if checkpoint.exists() else []
    def key(row):
        return tuple(row[k] for k in ('episode', 'route', 'rotation_deg', 'outage_s', 'method'))
    keys = [key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate flight checkpoint')
    # Absolute-speed groups selected by current speed, before any method runs.
    groups = [name for name in ('lt2', '5to10') if name in review['flight_episodes']]
    cases = list(itertools.product(groups, ('straight', 'bend'), (0, 90), (60, 240), METHODS))
    protocol = {'version': 1, 'cases': [list(case) for case in cases], 'seed': 7,
        'speed_mps': 20., 'wind_noise_mps': .3, 'gnss_noise_m': .8,
        'manifest_sha256': review['manifest_sha256'],
        'episode_sha256': {name: sha256(output/review['flight_episodes'][name]['file']) for name in groups},
        'model_sha256': {name: sha256(ARTIFACTS/name) for name in (
            'results.json', 'ridge_matched.npz', 'catboost_depth_5.cbm')}}
    protocol_path = output/'flight_protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
        raise ValueError('Flight checkpoint/artifacts belong to a different experiment; use a fresh output directory')
    if rows and not protocol_path.exists():
        raise ValueError('Unversioned flight checkpoint; rerun in a fresh output directory')
    atomic_json(protocol_path, protocol)
    if not set(keys).issubset(set(cases)):
        raise ValueError('Flight checkpoint does not match protocol')
    for episode, route, rotation, gap, method in cases:
        if (episode, route, rotation, gap, method) in keys:
            continue
        with np.load(output/review['flight_episodes'][episode]['file'], allow_pickle=False) as record:
            row = run_flight(method, record, route, rotation, gap)
        row['episode'] = episode
        rows.append(row)
        atomic_json(checkpoint, rows)
        print(f'{len(rows)}/{len(cases)} {episode} {route} {rotation}deg {gap}s {method}: '
              f'MAE {row["mae_m"]:.2f}m, nav {row["nav_mae_m"]:.2f}m', flush=True)
    metrics = ('mae_m', 'rmse_m', 'max_deviation_m', 'final_deviation_m', 'outage_mae_m',
               'nav_mae_m', 'nav_rmse_m', 'nav_max_m', 'nav_final_m', 'compute_s', 'cpu_s',
               'prediction_compute_s', 'process_peak_rss_bytes')
    summary = {method: {name: float(np.mean([r[name] for r in rows if r['method']==method]))
                for name in metrics} for method in METHODS}
    report = {'protocol_version': 1, 'flight_count': len(rows), 'summary': summary,
              'rows': rows, 'selection': 'none; flight outcomes do not retune/select models',
              'warnings': ['only two diagnostic episodes from one sensor, not population accuracy',
                'uniform replay over space, arbitrary declared frame rotations 0/90 degrees',
                'linear 1 Hz replay in physics; not extra observed measurements',
                'simultaneous time-based cellular/GNSS loss 60/240 s; gradual cellular fade',
                'airspeed 20 m/s, wind sensor noise .3 m/s, GNSS .8m and INS bias are simulation assumptions',
                'route error is shortest distance to polyline; final deviation is not goal arrival',
                'RSS includes shared imported libraries; no per-model incremental RAM claim',
                'CPU/runtime is not electrical energy; no calibrated real aircraft or sensors']}
    atomic_json(output/'flights.json', report)
    with (output/'flights.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    main(parser.parse_args().output_dir)
