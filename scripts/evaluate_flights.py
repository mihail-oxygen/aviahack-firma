"""Reproducible simulation-only endpoint accuracy across wind phases."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import DEM, OUTPUT  # noqa: E402
from archived_wind import ArchivedWind  # noqa: E402
from cellular_sim import CellularSimulation  # noqa: E402
from scripts.visualize_terrain import create_interactive_plotter  # noqa: E402


def main():
    scene = create_interactive_plotter(DEM, trajectory_csv=OUTPUT/'route.csv',
                                       off_screen=True, cellular_sim=True)
    try:
        points = scene._cellular_simulation.points.copy()
        quality = scene._cellular_simulation.signal_field
        wind = scene._zone_wind
    finally:
        scene.close()

    length_km = float(np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).sum()/1000)
    rows = []
    for phase in (0, 60, 120, 180, 240):
        sim = CellularSimulation(points, wind=lambda x,y,z,t,phase=phase: wind(x,y,z,t+phase),
                                 forecast_wind=ArchivedWind(), signal_quality=quality,
                                 measurement_noise_m=.8)
        max_abs_error = 0.
        integrated_abs_error = 0.
        while not sim.finished:
            previous_distance = sim.distance
            sim.step(1.)
            ds = sim.distance-previous_distance
            max_abs_error = max(max_abs_error, abs(sim.error))
            integrated_abs_error += abs(sim.error)*ds
        endpoint_error = float(np.linalg.norm(sim.position[:2]-points[-1, :2]))
        rows.append(dict(wind_phase_s=phase, route_km=round(length_km, 3),
                         endpoint_error_m=round(endpoint_error, 2),
                         endpoint_error_m_per_km=round(endpoint_error/length_km, 3),
                         final_cross_track_m=round(sim.error, 2),
                         max_cross_track_m=round(max_abs_error, 2),
                         mean_abs_cross_track_m=round(integrated_abs_error/(length_km*1000), 2),
                         signal_losses=sum(not up for _,up,_ in sim.link_transitions),
                         planned_steps=sim.onboard_commands))
    destination = OUTPUT/'flight_evaluation.csv'
    with destination.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(flights=rows,
                          average_endpoint_error_m_per_km=round(np.mean([r['endpoint_error_m_per_km'] for r in rows]), 3),
                          output=str(destination)), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
