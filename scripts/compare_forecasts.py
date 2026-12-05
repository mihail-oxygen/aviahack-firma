"""Reproducible, paired simulation comparison; no future truth enters a controller."""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archived_wind import ArchivedWind  # noqa: E402
from cellular_sim import CellularSimulation  # noqa: E402

METHODS = ('autopilot', 'persistence', 'ema', 'kalman')
PHASES = (0, 120)
GAP_LENGTHS_M = (1500, 3500)
ROUTES = {
    'straight': np.array([[0., 0., 900.], [9000., 0., 900.]]),
    'dogleg': np.array([[0., 0., 900.], [4500., 700., 900.], [9000., 0., 900.]])
}
OUT = ROOT / 'data/routes'
PROGRESS = OUT / '.forecast_comparison_progress.json'
METRICS = ('mae_m', 'rmse_m', 'mean_cross_track_m',
           'max_abs_cross_track_m', 'endpoint_error_m',
           'nav_mae_m', 'nav_rmse_m', 'nav_max_m', 'nav_final_m',
           'total_compute_s', 'prediction_compute_s', 'peak_python_memory_kib')


def row_key(row):
    return row['route'], row['gap_m'], row['phase_s'], row['method']


def mean_metrics(rows):
    return {key: float(np.mean([float(row[key]) for row in rows])) for key in METRICS}


def write_results(rows):
    keys = [(row['route'], int(row['gap_m']), int(row['phase_s']), row['method'])
            for row in rows]
    expected = {(route, gap, phase, method)
                for route in ROUTES for gap in GAP_LENGTHS_M
                for phase in PHASES for method in METHODS}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Results must contain exactly one row for each of the 32 flight cases')
    rows.sort(key=lambda row: (list(ROUTES).index(row['route']),
                               GAP_LENGTHS_M.index(int(row['gap_m'])),
                               PHASES.index(int(row['phase_s'])),
                               METHODS.index(row['method'])))
    with (OUT/'forecast_comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method in METHODS:
        subset = [row for row in rows if row['method'] == method]
        summary[method] = mean_metrics(subset)
        summary[method].update(
            median_total_compute_s=float(statistics.median(
                float(row['total_compute_s']) for row in subset)),
            median_prediction_compute_s=float(statistics.median(
                float(row['prediction_compute_s']) for row in subset)),
            median_peak_python_memory_kib=float(statistics.median(
                float(row['peak_python_memory_kib']) for row in subset)))
    winner = min(METHODS, key=lambda mode: (summary[mode]['mae_m'],
                                             summary[mode]['rmse_m'],
                                             summary[mode]['endpoint_error_m']))
    grouped = {}
    for row in rows:
        grouped.setdefault((row['route'], int(row['gap_m']),
                            int(row['phase_s'])), []).append(row)
    scenario_summary = []
    for (route, gap, phase), scenario_rows in sorted(grouped.items()):
        scenario_summary.append({
            'route': route,
            'cellular_gap_length_m': gap,
            'wind_phase_s': phase,
            'methods': {method: mean_metrics([row for row in scenario_rows
                                              if row['method'] == method])
                        for method in METHODS}
        })
    report = dict(scenario='two routes with 9 km eastbound extent; two overlapping cellular/GNSS gaps; two wind phases',
                  flight_count=len(rows),
                  methods=list(METHODS), phases_s=list(PHASES),
                  gap_lengths_m=list(GAP_LENGTHS_M), routes=list(ROUTES),
                  selected_by='lowest mean MAE; RMSE and endpoint tie-breakers',
                  selected=winner, summary=summary,
                  scenario_summary=scenario_summary)
    with (OUT/'forecast_comparison.json').open(
            'w', encoding='utf-8', newline='\n') as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def signal(x, y, gap):
    if x < 2500:
        return 1.
    if x < 3000:
        return (3000-x)/500
    if x < 3000+gap:
        return 0.
    if x < 3500+gap:
        return (x-3000-gap)/500
    return 1.


def run(method, phase, gap, route_name):
    actual = ArchivedWind(truth=True)
    forecast = ArchivedWind(truth=False)
    points = ROUTES[route_name]

    def hidden_wind(x, y, z, t):
        # Truth-only smooth spatial amplification, never passed to the predictor.
        center = float(np.clip((x-2200)/1200, 0, 1) *
                       np.clip((7000-x)/1200, 0, 1))
        return actual(x, y, z, t+phase)*(1.+.7*center)

    sim = CellularSimulation(points, wind=hidden_wind, forecast_wind=forecast,
                             signal_quality=lambda x,y: signal(x,y,gap),
                             gnss_available=lambda x,y: not (3100 < x < 2900+gap),
                             control_mode=method,
                             measurement_noise_m=.8, wind_measurement_noise_mps=.6,
                             seed=7)
    errors = []
    nav_errors = []
    tracemalloc.start()
    start = perf_counter()
    try:
        while not sim.finished:
            sim.step(1.)
            errors.append(sim.error)
            if not sim.gnss_up:
                nav_errors.append(float(np.linalg.norm(sim.estimated_xy-sim.actual_xy)))
        runtime = perf_counter()-start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    error = np.asarray(errors)
    if not nav_errors:
        raise RuntimeError('GNSS outage produced no navigation-error samples')
    return dict(method=method, phase_s=phase, gap_m=gap, route=route_name,
                samples=len(error),
                mae_m=float(np.mean(np.abs(error))),
                rmse_m=float(np.sqrt(np.mean(error**2))),
                mean_cross_track_m=float(np.mean(error)),
                max_abs_cross_track_m=float(np.max(np.abs(error))),
                endpoint_error_m=float(np.linalg.norm(sim.position[:2]-points[-1,:2])),
                nav_mae_m=float(np.mean(nav_errors)),
                nav_rmse_m=float(np.sqrt(np.mean(np.square(nav_errors)))),
                nav_max_m=float(np.max(nav_errors)),
                nav_final_m=float(nav_errors[-1]),
                nav_samples=len(nav_errors),
                total_compute_s=runtime, prediction_compute_s=sim.prediction_compute_seconds,
                peak_python_memory_kib=peak/1024,
                delivered_plans=sum(e['event']=='instruction_delivered' for e in sim.events))


def main(max_flights=None):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = [(method, phase, gap, route)
             for route in ROUTES for gap in GAP_LENGTHS_M
             for phase in PHASES for method in METHODS]
    expected_keys = {(route, gap, phase, method)
                     for method, phase, gap, route in cases}
    rows = json.loads(PROGRESS.read_text(encoding='utf-8')) if PROGRESS.exists() else []
    completed = [row_key(row) for row in rows]
    if len(completed) != len(set(completed)) or not set(completed).issubset(expected_keys):
        raise ValueError(f'Invalid or duplicate experiment checkpoint: {PROGRESS}')
    completed_this_run = 0
    for method, phase, gap, route in cases:
        key = (route, gap, phase, method)
        if key in completed:
            continue
        rows.append(run(method, phase, gap, route))
        completed.append(key)
        temp = PROGRESS.with_suffix(PROGRESS.suffix + '.tmp')
        temp.write_text(json.dumps(rows, ensure_ascii=False), encoding='utf-8')
        temp.replace(PROGRESS)
        completed_this_run += 1
        print(f'Completed {len(rows)}/{len(cases)}: {route}, gap={gap} m, '
              f'phase={phase} s, {method}', flush=True)
        if max_flights is not None and completed_this_run >= max_flights and len(rows) < len(cases):
            return
    report = write_results(rows)
    if PROGRESS.exists():
        PROGRESS.unlink()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-flights', type=int,
                        help='Run at most this many new flights, saving resumable progress')
    args = parser.parse_args()
    if args.max_flights is not None and args.max_flights < 1:
        parser.error('--max-flights must be positive')
    main(args.max_flights)
