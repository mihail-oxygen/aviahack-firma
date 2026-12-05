"""Compare route correction with a fixed-route, no-wind-correction baseline."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import DEM, OUTPUT  # noqa: E402
from cellular_sim import CellularSimulation  # noqa: E402
from scripts.visualize_terrain import create_interactive_plotter  # noqa: E402


class NoCorrectionFlight(CellularSimulation):
    def _receive_telemetry(self, packet):
        # Same route-following and flight dynamics, but no wind estimate,
        # cellular correction, or offline corrective plan.
        pass


def main():
    with (OUTPUT/'flight_evaluation.csv').open(encoding='utf-8', newline='') as file:
        corrected = {int(row['wind_phase_s']): row for row in csv.DictReader(file)}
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
    for phase in sorted(corrected):
        sim = NoCorrectionFlight(points, wind=lambda x,y,z,t,phase=phase: wind(x,y,z,t+phase),
                                 signal_quality=quality, measurement_noise_m=.8)
        maximum = 0.
        weighted_error = 0.
        while not sim.finished:
            previous_distance = sim.distance
            sim.step(1.)
            ds = sim.distance-previous_distance
            maximum = max(maximum, abs(sim.error))
            weighted_error += abs(sim.error)*ds
        endpoint = float(np.linalg.norm(sim.position[:2]-points[-1, :2]))
        model = corrected[phase]
        rows.append(dict(wind_phase_s=phase, route_km=round(length_km, 3),
                         corrected_endpoint_m=model['endpoint_error_m'],
                         no_correction_endpoint_m=round(endpoint, 2),
                         corrected_m_per_km=model['endpoint_error_m_per_km'],
                         no_correction_m_per_km=round(endpoint/length_km, 3),
                         corrected_max_cross_track_m=model['max_cross_track_m'],
                         no_correction_max_cross_track_m=round(maximum, 2),
                         corrected_mean_abs_cross_track_m=model['mean_abs_cross_track_m'],
                         no_correction_mean_abs_cross_track_m=round(weighted_error/(length_km*1000), 2)))
    output = OUTPUT/'flight_comparison.csv'
    with output.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    print('mean corrected m/km:', np.mean([float(r['corrected_m_per_km']) for r in rows]))
    print('mean no correction m/km:', np.mean([float(r['no_correction_m_per_km']) for r in rows]))
    print('saved:', output)


if __name__ == '__main__':
    main()
