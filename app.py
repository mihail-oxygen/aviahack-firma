"""One entry point: terrain route calculation, validation and the existing 3D map."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from route_cli import load_dem
from routing import Limits, plan, validate, write_csv

ROOT = Path(__file__).resolve().parent
DEM = ROOT / 'data/terrain/raw/Copernicus_DSM_COG_10_N65_00_E130_00_DEM.tif'
OUTPUT = ROOT / 'data/routes'


def calculate(start, goal, limits, stride=20, algorithm='astar'):
    begin = time.perf_counter()
    source, grid, from_geo, terrain, crs = load_dem(DEM, stride)
    try:
        endpoints = []
        for lat, lon in (start, goal):
            if not all(math.isfinite(v) for v in (lat, lon)):
                raise ValueError('Coordinates must be finite')
            # This project DEM is EPSG:4326; reject outside points before snapping.
            if not (source.bounds.left <= lon < source.bounds.right and
                    source.bounds.bottom < lat <= source.bounds.top):
                raise ValueError('Point is outside the DEM (65-66 N, 130-131 E)')
            x, y = from_geo.transform(lon, lat)
            endpoints.append(grid.nearest(x, y))
        if endpoints[0] == endpoints[1]:
            raise ValueError('Points are in the same grid cell; reduce stride or move a point')
        route = plan(grid, *endpoints, limits, algorithm=algorithm)
        validate(grid, route, limits, terrain, sample_spacing_m=10)
        OUTPUT.mkdir(parents=True, exist_ok=True)
        path = OUTPUT / 'route.csv'
        write_csv(route, path)
        report = dict(algorithm=algorithm, length_m=route.length_m,
                      expanded=route.expanded, waypoints=len(route.points),
                      calculation_seconds=time.perf_counter() - begin,
                      start_requested_latlon=start, goal_requested_latlon=goal,
                      start_actual_xyz=route.points[0], goal_actual_xyz=route.points[-1],
                      local_crs=crs.to_string(), limits=vars(limits),
                      validation='original DEM sampled every <=10 horizontal metres',
                      endpoint_policy='nearest coarse cell centre; free permitted endpoint altitude')
        (OUTPUT / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        return path, report
    finally:
        source.close()


def display(path, preview=False):
    from scripts.visualize_terrain import create_interactive_plotter
    plotter = create_interactive_plotter(DEM, trajectory_csv=path, off_screen=preview,
                                        cellular_sim=True)
    if preview:
        result = OUTPUT / 'route_3d.png'
        plotter.show(screenshot=str(result), auto_close=True)
        print(result)
    else:
        plotter.show(title='Wind and offline correction — Copernicus terrain')


def gui():
    import threading
    import tkinter as tk
    from tkinter import messagebox, ttk
    window = tk.Tk()
    window.title('Маршрут по рельефу — aviahack')
    window.geometry('600x620')
    frame = ttk.Frame(window, padding=20)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='Расчёт маршрута A* и 3D-карта', font=('Segoe UI', 15)).pack(anchor='w')
    ttk.Label(frame, text='Территория: 65–66° N, 130–131° E. Высоты — метры.\nИсторический ветер ERA5; по центру маршрута условная зона без связи.\nПараметры ниже — допущения симуляции.', wraplength=550).pack(anchor='w', pady=10)
    fields = {}
    for key, label, value in [
        ('slat', 'Старт: широта', '65.12'), ('slon', 'Старт: долгота', '130.12'),
        ('glat', 'Финиш: широта', '65.86'), ('glon', 'Финиш: долгота', '130.86'),
        ('min', 'Минимум над поверхностью, м', '100'),
        ('max', 'Максимум над поверхностью, м', '500'),
        ('ceiling', 'Абсолютный потолок, м', '2000'),
        ('gradient', 'Максимальный градиент набора/снижения', '0.15')]:
        row = ttk.Frame(frame)
        row.pack(fill='x', pady=4)
        ttk.Label(row, text=label).pack(side='left')
        entry = ttk.Entry(row, width=15)
        entry.insert(0, value)
        entry.pack(side='right')
        fields[key] = entry
    status = tk.StringVar(value='Выберите координаты и нажмите «Построить».')
    ttk.Label(frame, textvariable=status, wraplength=550).pack(anchor='w', pady=15)
    def build():
        try:
            v = {k: float(e.get().replace(',', '.')) for k, e in fields.items()}
            limits = Limits(v['min'], v['max'], v['ceiling'], 50, 200000,
                            v['gradient'], v['gradient'])
        except ValueError as exc:
            messagebox.showerror('Параметры', str(exc))
            return
        button.configure(state='disabled')
        status.set('Вычисление и проверка по исходному DEM…')
        import queue
        results = queue.Queue()
        def worker():
            try:
                results.put(calculate((v['slat'], v['slon']), (v['glat'], v['glon']), limits))
            except Exception as exc:
                results.put(exc)
        def poll():
            if results.empty():
                window.after(100, poll)
                return
            result = results.get()
            button.configure(state='normal')
            if isinstance(result, Exception):
                status.set('Маршрут не построен: ' + str(result))
                messagebox.showerror('Расчёт маршрута', str(result))
            else:
                path, report = result
                status.set(f"Готово: {report['length_m']/1000:.2f} км, {report['calculation_seconds']:.1f} с. Открыта 3D-карта.")
                subprocess.Popen([sys.executable, '-B', str(Path(__file__)), '--show', str(path)])
        threading.Thread(target=worker, daemon=True).start()
        window.after(100, poll)
    button = ttk.Button(frame, text='Построить и открыть карту', command=build)
    button.pack(fill='x')
    window.mainloop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=float, nargs=2, default=(65.12, 130.12))
    p.add_argument('--goal', type=float, nargs=2, default=(65.86, 130.86))
    p.add_argument('--preview', action='store_true', help='Calculate and render a PNG without an interactive window')
    p.add_argument('--calculate', action='store_true')
    p.add_argument('--show', type=Path)
    args = p.parse_args()
    if args.show:
        display(args.show)
    elif args.preview or args.calculate:
        path, report = calculate(args.start, args.goal, Limits(100, 500, 2000, 50, 200000, .15, .15))
        print(json.dumps(report, indent=2))
        display(path, preview=args.preview)
    else:
        gui()


if __name__ == '__main__':
    main()
