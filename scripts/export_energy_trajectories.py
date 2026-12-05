"""Export two comparable flights for a later energy analysis.

The forecast update rules are unchanged. Arrival is the planned goal point,
not the moment the along-track parameter reaches the planned length.
"""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from archived_wind import ArchivedWind  # noqa: E402
from cellular_sim import CellularSimulation  # noqa: E402
from coverage_field import PointCoverage  # noqa: E402

DT_S = 0.02
GOAL_TOLERANCE_M = 10.
OUT = ROOT / 'data' / 'routes'
COLUMNS = (
    't_s', 'x_m', 'y_m', 'z_m',
    'air_vx_mps', 'air_vy_mps', 'air_vz_mps',
    'ground_vx_mps', 'ground_vy_mps', 'ground_vz_mps',
    'wind_vx_mps', 'wind_vy_mps', 'wind_vz_mps',
    'accel_x_mps2', 'accel_y_mps2', 'accel_z_mps2',
    'track_heading_change_rad', 'lateral_command_mps',
    'gnss_up', 'cellular_up', 'cellular_signal', 'flight_phase',
)


def load_route():
    points = np.loadtxt(OUT / 'route.csv', delimiter=',', skiprows=1)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise SystemExit('data/routes/route.csv does not contain an XYZ route')
    return points


def compared_methods():
    report = json.loads((OUT / 'forecast_comparison.json').read_text(encoding='utf-8'))
    summary = report['summary']
    forecast = min(('persistence', 'ema', 'kalman'), key=lambda name: summary[name]['mae_m'])
    return ('autopilot', forecast), report


def environment(points):
    """Same wind, cellular zone and GNSS zone as cellular_view.attach_cellular_simulation."""
    forecast = ArchivedWind(truth=False)
    archived_actual_wind = ArchivedWind(truth=True)
    distances = np.r_[0., np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).cumsum()]
    zone_center = np.array([np.interp(distances[-1] * .45, distances, points[:, axis]) for axis in range(3)])
    zone_radius = 7000.
    fade_width = 4000.

    signal_quality = PointCoverage()

    def gnss_available(x, y):
        return bool(np.hypot(x - zone_center[0] - 1000., y - zone_center[1]) >= 4500.)

    def actual_wind(x, y, z, t):
        base = archived_actual_wind(x, y, z, t)
        distance = np.hypot(x - zone_center[0], y - zone_center[1])
        u = float(np.clip((zone_radius + fade_width + 3000 - distance) / (fade_width + 3000), 0., 1.))
        strength = u * u * (3 - 2 * u)
        magnitude = np.linalg.norm(base)
        if magnitude < 1e-9:
            return base
        return base * ((1 + .6 * strength) + 2 * strength / magnitude)

    description = dict(
        route_csv='data/routes/route.csv',
        planned_length_m=float(distances[-1]),
        zone_center_xyz_m=[float(v) for v in zone_center],
        cellular_coverage_source='data/terrain/visualizations/coverage_overlay/coverage_on_terrain.geojson',
        cellular_layer_agl_m=100.,
        cellular_interpolation_radius_m=signal_quality.radius,
        gnss_center_offset_east_m=1000.,
        gnss_radius_m=4500.,
        wind='ArchivedWind(truth=True) with the cellular_view spatial amplification; '
             'forecast is ArchivedWind(truth=False)',
        goal_tolerance_m=GOAL_TOLERANCE_M,
        sample_dt_s=DT_S,
    )
    return actual_wind, forecast, signal_quality, gnss_available, description


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def track_angle(velocity):
    return math.atan2(velocity[1], velocity[0])


def simulate(method, points, wind, forecast, signal_quality, gnss_available):
    sim = CellularSimulation(
        points, wind=wind, forecast_wind=forecast, signal_quality=signal_quality,
        gnss_available=gnss_available, control_mode=method,
        measurement_noise_m=.8, wind_measurement_noise_mps=.6, seed=7,
        goal_tolerance_m=GOAL_TOLERANCE_M)
    goal_xy = sim.planned_goal[:2]
    limit_s = sim.planned_length / sim.speed * 3. + sim.terminal_time_limit
    rows = []
    next_report = 500.
    position = sim.position.copy()
    air = sim.air_velocity.copy()
    wind_vector = np.asarray(wind(*position, 0.), dtype=float)
    rows.append((
        0., *position, *air, *(air + wind_vector), *wind_vector, 0., 0., 0.,
        0., sim.command, int(gnss_available(*position[:2])),
        int(signal_quality(*position[:2]) > 0.), signal_quality(*position[:2]), sim.flight_phase,
    ))
    previous_ground = air + wind_vector
    while not sim.finished:
        if sim.time > limit_s:
            sim.goal_missed = True
            break
        sim.step(DT_S)
        position = sim.position.copy()
        air = sim.air_velocity.copy()
        ground = sim.ground_velocity.copy()
        wind_vector = sim.wind_vector.copy()
        accel = (ground - previous_ground) / DT_S
        speed = float(np.hypot(ground[0], ground[1]))
        previous_speed = float(np.hypot(previous_ground[0], previous_ground[1]))
        heading_change = (wrap(track_angle(ground) - track_angle(previous_ground))
                          if speed > 1. and previous_speed > 1. else 0.)
        signal = float(signal_quality(*position[:2]))
        rows.append((
            sim.time, *position, *air, *ground, *wind_vector, *accel,
            heading_change, sim.command,
            int(bool(gnss_available(*position[:2]))), int(signal > 0.), signal, sim.flight_phase,
        ))
        previous_ground = ground
        if sim.time >= next_report:
            print(f'  {method}: t={sim.time:.0f} s, phase={sim.flight_phase}', flush=True)
            next_report += 500.
    horizontal_error = float(np.linalg.norm(sim.actual_xy - goal_xy))
    final_z = float(rows[-1][3])
    error_3d = float(np.linalg.norm([*(sim.actual_xy - goal_xy), final_z - sim.planned_goal[2]]))
    reached = bool(sim.goal_reached and horizontal_error <= GOAL_TOLERANCE_M)
    route_completed_time = sim.route_completed_time
    extra_s = 0. if route_completed_time is None else float(rows[-1][0] - route_completed_time)
    to_goal_s = (0. if sim.terminal_leg_started_time is None
                 else float(rows[-1][0] - sim.terminal_leg_started_time))
    return rows, dict(
        method=method,
        success=reached,
        unsuccessful=not reached,
        goal_reached=bool(sim.goal_reached),
        goal_missed=bool(sim.goal_missed),
        final_horizontal_error_m=horizontal_error,
        final_3d_error_m=error_3d,
        flight_time_s=float(rows[-1][0]),
        route_completed_time_s=None if route_completed_time is None else float(route_completed_time),
        extra_motion_s=extra_s,
        terminal_leg_s=to_goal_s,
        samples=len(rows),
        gnss_transitions=[{'t_s': float(t), 'up': bool(up)} for t, up in sim.gnss_transitions],
        cellular_transitions=[{'t_s': float(t), 'up': bool(up), 'distance_m': float(s)}
                              for t, up, s in sim.link_transitions],
    )


def path_lengths(rows):
    xyz = np.array([[row[1], row[2], row[3]] for row in rows])
    step = np.diff(xyz, axis=0)
    horizontal = np.linalg.norm(step[:, :2], axis=1)
    spatial = np.linalg.norm(step, axis=1)
    return float(spatial.sum()), float(horizontal.sum())


def check(rows, summary, speed):
    data = np.array([row[:20] for row in rows], dtype=float)
    time = data[:, 0]
    dt = np.diff(time)
    if len(rows) < 3:
        raise SystemExit(f'{summary["method"]}: trajectory is too short')
    if not np.allclose(dt, DT_S, atol=1e-9):
        raise SystemExit(f'{summary["method"]}: time step is not {DT_S}')
    if not np.isfinite(data).all():
        raise SystemExit(f'{summary["method"]}: non-finite sample')
    position = data[:, 1:4]
    air = data[:, 4:7]
    ground = data[:, 7:10]
    wind = data[:, 10:13]
    if not np.allclose(ground, air + wind, atol=1e-6):
        raise SystemExit(f'{summary["method"]}: ground velocity is not air velocity plus wind')
    airspeed = np.linalg.norm(air[:, :2], axis=1)
    if not np.allclose(airspeed, speed, atol=1e-6):
        raise SystemExit(f'{summary["method"]}: airspeed left the model value {speed}')
    if np.any(np.abs(air[:, 2]) > 1e-9) or np.any(np.abs(wind[:, 2]) > 1e-9):
        raise SystemExit(f'{summary["method"]}: model produced vertical air or wind velocity')
    command = data[:, 17]
    if np.any(np.abs(command) > 8. + 1e-6):
        raise SystemExit(f'{summary["method"]}: lateral command exceeded 8 m/s')
    displacement = np.diff(position[:, :2], axis=0)
    expected = ground[1:, :2] * DT_S
    mismatch = np.max(np.linalg.norm(displacement - expected, axis=1))
    if mismatch > 1e-4:
        raise SystemExit(f'{summary["method"]}: horizontal step does not match ground velocity ({mismatch} m)')
    accel = data[:, 13:16]
    accel_from_velocity = np.vstack((np.zeros(3), np.diff(ground, axis=0) / DT_S))
    if not np.allclose(accel, accel_from_velocity, atol=1e-6):
        raise SystemExit(f'{summary["method"]}: acceleration column is not the ground-velocity difference')
    phases = [row[21] for row in rows]
    if phases[0] != 'route':
        raise SystemExit(f'{summary["method"]}: flight does not start on the planned route')
    if summary['success'] and summary['final_horizontal_error_m'] > GOAL_TOLERANCE_M:
        raise SystemExit(f'{summary["method"]}: marked successful outside the tolerance')
    summary['max_horizontal_step_mismatch_m'] = mismatch
    summary['max_abs_acceleration_mps2'] = float(np.max(np.linalg.norm(accel, axis=1)))
    summary['max_abs_track_heading_change_rad'] = float(np.max(np.abs(data[:, 16])))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(rows)


def write_description(path, description, flights):
    lines = [
        '# Траектории для анализа энергопотребления',
        '',
        'Энергия здесь не считается. В кинематической модели нет тяги, оборотов и нагрузки двигателей, поэтому таких столбцов нет.',
        '',
        'Оба рейса идут по одному маршруту `data/routes/route.csv`, с одним аппаратом, одним ветром, одним начальным состоянием, одним seed датчиков и одними и теми же зонами GNSS и сотовой связи. Зоны заданы положением, а не часами: момент потери определяется фактической координатой.',
        '',
        f'Базовый контур — `autopilot`: бортовая оценка ветра и поперечной ошибки без прогнозной добавки. Второй контур — `{description["forecast_method"]}`, лучший из трёх прогнозов по MAE в `data/routes/forecast_comparison.json`. Выбор сделан по текущему эксперименту с потерей сотовой связи и GNSS; формулы прогноза не менялись.',
        '',
        'Симуляция не останавливается в момент, когда параметр пути доходит до расчётной длины. Если горизонтальное расстояние до плановой цели больше допуска, после восстановления GNSS тот же контур пытается вести аппарат по прямому участку от последней оценённой координаты к цели. При фактическом промахе рейс отмечается неуспешным; попадание в цель не гарантировано.',
        '',
        '## Параметры',
        '',
        f'- Плановая длина маршрута: {description["planned_length_m"]:.3f} м.',
        '- Воздушная скорость: 140/3,6 м/с. Предел боковой команды: 8 м/с. Ускорение изменения команды: 2 м/с². Предел поворота воздушной скорости: 6 °/с.',
        '- Шум координат: 0,8 м. Шум оценки ветра: 0,6 м/с. Seed: 7. Смещение инерциальной скорости: (0,03, −0,02) м/с.',
        f'- Допуск цели: {description["goal_tolerance_m"]:.1f} м по горизонтали. Это существующий порог включения коррекции `enter_threshold_m`.',
        f'- Шаг записи и интегрирования: {description["sample_dt_s"]:.2f} с.',
        f'- Центр зоны связи, локальные XYZ, м: {description["zone_center_xyz_m"]}.',
        f'- Сотовое покрытие: {description.get("cellular_coverage_source", "исторический круговой сценарий")}; синтетический слой {description.get("cellular_layer_agl_m", 100.):.0f} м AGL. Радиус локальной интерполяции: {description.get("cellular_interpolation_radius_m", 1500.):.0f} м.',
        f'- GNSS отсутствует внутри круга радиусом {description["gnss_radius_m"]:.0f} м, центр смещён на {description["gnss_center_offset_east_m"]:.0f} м к востоку от центра зоны связи.',
        f'- Ветер: {description["wind"]}.',
        '- Вертикальная скорость в модели равна нулю. Высота Z — высота планового маршрута в текущем параметре пути, а не интеграл вертикальной скорости.',
        '- На каждом шаге положение обновляется скоростью конца шага: Δ(x, y) = (ground_vx, ground_vy) · dt.',
        '',
        '## Поля CSV',
        '',
        '| Поле | Смысл |',
        '| --- | --- |',
        '| `t_s` | Время от старта, с |',
        '| `x_m`, `y_m`, `z_m` | Фактические локальные координаты, м. X на восток, Y на север |',
        '| `air_v*_mps` | Компоненты воздушной скорости, м/с |',
        '| `ground_v*_mps` | Компоненты путевой скорости, м/с. Равны сумме воздушной скорости и ветра |',
        '| `wind_v*_mps` | Компоненты ветра среды, м/с |',
        '| `accel_*_mps2` | Приращение путевой скорости за шаг, делённое на dt, м/с². На первом отсчёте нули. Это не тяга |',
        '| `track_heading_change_rad` | Изменение направления путевой скорости за шаг, рад, в диапазоне (−π, π). На первом отсчёте 0 |',
        '| `lateral_command_mps` | Боковая корректирующая команда, м/с |',
        '| `gnss_up` | 1, если в этой точке GNSS доступен |',
        '| `cellular_up` | 1, если качество сотового сигнала больше нуля |',
        '| `cellular_signal` | Качество сотового сигнала от 0 до 1 |',
        '| `flight_phase` | `route` — плановый маршрут; `await_navigation` — плановая длина уже пройдена, GNSS ещё нет; `to_goal` — дополнительный участок к цели |',
        '',
        '## Результаты',
        '',
    ]
    for flight in flights:
        status = 'цель достигнута' if flight['success'] else 'НЕУСПЕШНЫЙ РЕЙС: цель не достигнута'
        lines.extend([
            f'### {flight["method"]}',
            '',
            f'- Итог: {status}.',
            f'- Файл: `{flight["csv"]}`.' if 'csv' in flight else '- Файл записан рядом с этим описанием.',
            f'- Длина фактической траектории, 3D: {flight["path_length_3d_m"]:.3f} м.',
            f'- Длина фактической траектории, горизонталь: {flight["path_length_horizontal_m"]:.3f} м.',
            f'- Полное время полёта: {flight["flight_time_s"]:.2f} с.',
            f'- Время дополнительного движения после расчётной длины маршрута: {flight["extra_motion_s"]:.2f} с.',
            f'- Из него движение по конечному участку к цели: {flight["terminal_leg_s"]:.2f} с.',
            f'- Конечная горизонтальная ошибка: {flight["final_horizontal_error_m"]:.3f} м.',
            f'- Конечная трёхмерная ошибка: {flight["final_3d_error_m"]:.3f} м.',
            '',
        ])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    points = load_route()
    methods, comparison = compared_methods()
    wind, forecast, signal_quality, gnss_available, description = environment(points)
    description['forecast_method'] = methods[1]
    description['comparison_scenario'] = comparison['scenario']
    speed = 140 / 3.6
    flights = []
    initial = None
    for method in methods:
        print(f'simulating {method}', flush=True)
        rows, summary = simulate(method, points, wind, forecast, signal_quality, gnss_available)
        spatial, horizontal = path_lengths(rows)
        summary['path_length_3d_m'] = spatial
        summary['path_length_horizontal_m'] = horizontal
        check(rows, summary, speed)
        if initial is None:
            initial = rows[0]
        elif rows[0][:17] != initial[:17] or rows[0][18:20] != initial[18:20]:
            raise SystemExit('initial samples differ between flights')
        destination = OUT / f'energy_{method}.csv'
        write_csv(destination, rows)
        summary['csv'] = str(destination.relative_to(ROOT)).replace('\\', '/')
        flights.append(summary)
        print(json.dumps({k: summary[k] for k in (
            'method', 'success', 'flight_time_s', 'extra_motion_s',
            'path_length_horizontal_m', 'final_horizontal_error_m')}, ensure_ascii=False), flush=True)
    report = dict(experiment=description, flights=flights, thrust_exported=False,
                  reason_no_thrust='CellularSimulation has constant airspeed and no thrust or motor-load state')
    (OUT / 'energy_trajectories_summary.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    write_description(OUT / 'ENERGY_TRAJECTORIES.md', description, flights)
    print('wrote', OUT / 'ENERGY_TRAJECTORIES.md', flush=True)


if __name__ == '__main__':
    main()
