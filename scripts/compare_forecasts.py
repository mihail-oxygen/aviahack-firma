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
PHASES = (0, 60, 120)
POINTS = np.array([[0., 0., 900.], [12000., 0., 900.]])
OUT = ROOT / 'data/routes'


def signal(x, y):
    if x < 3000:
        return 1.
    if x < 4000:
        return (4000-x)/1000
    if x < 7000:
        return 0.
    if x < 8000:
        return (x-7000)/1000
    return 1.


def run(method, phase):
    actual = ArchivedWind(truth=True)
    forecast = ArchivedWind(truth=False)

    def hidden_wind(x, y, z, t):
        # Truth-only smooth spatial amplification, never passed to the predictor.
        center = float(np.clip((x-2500)/1500, 0, 1) *
                       np.clip((8500-x)/1500, 0, 1))
        return actual(x, y, z, t+phase)*(1.+.7*center)

    sim = CellularSimulation(POINTS, wind=hidden_wind, forecast_wind=forecast,
                             signal_quality=signal, control_mode=method,
                             measurement_noise_m=.8, wind_measurement_noise_mps=.6,
                             seed=7)
    errors = []
    tracemalloc.start()
    start = perf_counter()
    try:
        while not sim.finished:
            sim.step(1.)
            errors.append(sim.error)
        runtime = perf_counter()-start
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    error = np.asarray(errors)
    return dict(method=method, phase_s=phase, samples=len(error),
                mae_m=float(np.mean(np.abs(error))),
                rmse_m=float(np.sqrt(np.mean(error**2))),
                mean_cross_track_m=float(np.mean(error)),
                max_abs_cross_track_m=float(np.max(np.abs(error))),
                endpoint_error_m=float(np.linalg.norm(sim.position[:2]-POINTS[-1,:2])),
                total_compute_s=runtime, prediction_compute_s=sim.prediction_compute_seconds,
                peak_python_memory_kib=peak/1024,
                delivered_plans=sum(e['event']=='instruction_delivered' for e in sim.events))


def main():
    rows = [run(method, phase) for phase in PHASES for method in METHODS]
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/'forecast_comparison.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    metrics = ('mae_m', 'rmse_m', 'mean_cross_track_m',
               'max_abs_cross_track_m', 'endpoint_error_m',
               'total_compute_s', 'prediction_compute_s', 'peak_python_memory_kib')
    for method in METHODS:
        subset = [row for row in rows if row['method'] == method]
        summary[method] = {key: float(np.mean([row[key] for row in subset])) for key in metrics}
    winner = min(METHODS, key=lambda mode: (summary[mode]['mae_m'],
                                             summary[mode]['rmse_m'],
                                             summary[mode]['endpoint_error_m']))
    report = dict(scenario='12 km synthetic eastbound route; three fixed wind phases',
                  methods=list(METHODS), phases_s=list(PHASES),
                  selected_by='lowest mean MAE; RMSE and endpoint tie-breakers',
                  selected=winner, summary=summary)
    (OUT/'forecast_comparison.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
