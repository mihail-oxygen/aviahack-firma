"""Stress-test the existing route under controlled core crosswind strengths."""
import csv
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import DEM, OUTPUT  # noqa: E402
from archived_wind import ArchivedWind  # noqa: E402
from cellular_sim import CellularSimulation  # noqa: E402
from scripts.visualize_terrain import create_interactive_plotter  # noqa: E402


def stress_field(base, center, core_speed_mps):
    def wind(x, y, z, t):
        measured = base(x, y, z, t)
        magnitude = float(np.linalg.norm(measured))
        if magnitude < 1e-8:
            measured = base(x, y, z, t+.1)
            magnitude = float(np.linalg.norm(measured))
        direction = measured/magnitude if magnitude > 1e-8 else np.array([1., 0., 0.])
        radius = math.hypot(x-center[0], y-center[1])
        u = float(np.clip((14000-radius)/7000, 0, 1))
        strength = u*u*(3-2*u)
        return direction*((1-strength)*magnitude+strength*core_speed_mps)
    return wind


def main():
    scene = create_interactive_plotter(DEM, trajectory_csv=OUTPUT/'route.csv',
                                       off_screen=True, cellular_sim=True)
    try:
        points = scene._cellular_simulation.points.copy()
        quality = scene._cellular_simulation.signal_field
        center = scene._zone_center.copy()
    finally:
        scene.close()
    base = ArchivedWind(truth=True)
    forecast = ArchivedWind()
    rows = []
    for speed_kmh in (130, 170):
        for core_speed in (15, 20, 25):
            sim = CellularSimulation(points, speed_mps=speed_kmh/3.6,
                                     wind=stress_field(base, center, core_speed),
                                     forecast_wind=forecast, signal_quality=quality,
                                     measurement_noise_m=.8)
            max_error = offline_max = 0.
            while sim.time < 1500 and not sim.finished:
                sim.step(1.)
                max_error = max(max_error, abs(sim.error))
                if not sim.link_up:
                    offline_max = max(offline_max, abs(sim.error))
            losses = sum(not up for _,up,_ in sim.link_transitions)
            rows.append(dict(cruise_kmh=speed_kmh, core_wind_mps=core_speed,
                             exceeds_manufacturer_wind_limit=core_speed>15,
                             signal_losses=losses, link_restored=any(up for _,up,_ in sim.link_transitions),
                             max_cross_track_m=round(max_error, 1),
                             max_offline_cross_track_m=round(offline_max, 1),
                             error_at_1500s_m=round(sim.error, 1),
                             planned_steps_executed=sim.onboard_commands))
            print(rows[-1], flush=True)
    output = OUTPUT/'wind_stress.csv'
    with output.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print('saved:', output)


if __name__ == '__main__':
    main()
