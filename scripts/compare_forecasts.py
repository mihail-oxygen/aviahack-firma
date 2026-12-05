"""Reproducible, paired simulation comparison; no future truth enters a controller."""
import csv
import json
from pathlib import Path
import sys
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
    return dict(method=method, phase_s=phase, gap_m=gap, route=route_name,
                samples=len(error),
                mae_m=float(np.mean(np.abs(error))),
                rmse_m=float(np.sqrt(np.mean(error**2))),
                mean_cross_track_m=float(np.mean(error)),
                max_abs_cross_track_m=float(np.max(np.abs(error))),
                endpoint_error_m=float(np.linalg.norm(sim.position[:2]-points[-1,:2])),
                nav_mae_m=float(np.mean(nav_errors)) if nav_errors else 0.,
                nav_max_m=float(np.max(nav_errors)) if nav_errors else 0.,
                total_compute_s=runtime, prediction_compute_s=sim.prediction_compute_seconds,
                peak_python_memory_kib=peak/1024,
                delivered_plans=sum(e['event']=='instruction_delivered' for e in sim.events))


def main():
    rows = [run(method, phase, gap, route)
            for route in ROUTES for gap in GAP_LENGTHS_M
            for phase in PHASES for method in METHODS]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'forecast_comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    metrics = ('mae_m', 'rmse_m', 'mean_cross_track_m',
               'max_abs_cross_track_m', 'endpoint_error_m',
               'nav_mae_m', 'nav_max_m', 'total_compute_s',
               'prediction_compute_s', 'peak_python_memory_kib')
    for method in METHODS:
        subset = [row for row in rows if row['method'] == method]
        summary[method] = {key: float(np.mean([row[key] for row in subset])) for key in metrics}
    winner = min(METHODS, key=lambda mode: (summary[mode]['mae_m'],
                                             summary[mode]['rmse_m'],
                                             summary[mode]['endpoint_error_m']))
    report = dict(scenario='two 9 km routes; two overlapping cellular/GNSS gaps; two wind phases',
                  methods=list(METHODS), phases_s=list(PHASES),
                  gap_lengths_m=list(GAP_LENGTHS_M), routes=list(ROUTES),
                  selected_by='lowest mean MAE; RMSE and endpoint tie-breakers',
                  selected=winner, summary=summary)
    (OUT/'forecast_comparison.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
