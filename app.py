"""One entry point: terrain route calculation, validation and the existing 3D map."""
from __future__ import annotations

import argparse
import json
import math
import os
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


def display(path, preview=False, profile=None):
    from scripts.visualize_terrain import create_interactive_plotter
    plotter = create_interactive_plotter(DEM, trajectory_csv=path, off_screen=preview,
                                        cellular_sim=True, forecast_profile=profile)
    if preview:
        result = OUTPUT / 'route_3d.png'
        plotter.show(screenshot=str(result), auto_close=True)
        print(result)
    else:
        plotter.show(title='Wind and offline correction — Copernicus terrain')


def gui(profile=None):
    import threading
    import tkinter as tk
    from tkinter import messagebox, ttk
    window = tk.Tk()
    window.title('ФиРМа — планирование полёта')
    window.geometry('720x870')
    window.minsize(660, 840)
    window.configure(bg='#EDF2F6')
    style = ttk.Style(window)
    style.theme_use('clam')
    style.configure('.', font=('Segoe UI', 10))
    style.configure('TFrame', background='#FFFFFF')
    style.configure('TLabel', background='#FFFFFF', foreground='#253C4C')
    style.configure('Section.TLabel', font=('Segoe UI Semibold', 11), foreground='#087EA4')
    style.configure('TEntry', fieldbackground='#F4F7FA', foreground='#203648', padding=6,
                    bordercolor='#D7E2EA', lightcolor='#D7E2EA', darkcolor='#D7E2EA')
    style.configure('Accent.TButton', background='#087EA4', foreground='#FFFFFF',
                    font=('Segoe UI Semibold', 11), padding=12, borderwidth=0)
    style.map('Accent.TButton', background=[('active', '#066A8D'), ('disabled', '#A3B5C1')])
    header = tk.Frame(window, bg='#17364A', padx=28, pady=20)
    header.pack(fill='x')
    tk.Label(header, text='ФиРМа  /  ПЛАНИРОВАНИЕ', bg='#17364A', fg='#A5D7E8',
             font=('Segoe UI Semibold', 10)).pack(anchor='w')
    tk.Label(header, text='Постройте маршрут полёта', bg='#17364A', fg='#FFFFFF',
             font=('Segoe UI Semibold', 22)).pack(anchor='w', pady=(7,5))
    tk.Label(header, text='Рельеф Якутии · 3D-карта · симуляция ветра и навигации',
             bg='#17364A', fg='#C3D7E2', font=('Segoe UI', 10)).pack(anchor='w')
    frame = ttk.Frame(window, padding=(28,18))
    frame.pack(fill='both', expand=True, padx=18, pady=18)
    ttk.Label(frame, text='Участок: 65–66° N, 130–131° E. Высоты указаны в метрах.',
              foreground='#637B8D').pack(anchor='w', pady=(0,8))
    fields = {}
    for key, label, value in [
        ('slat', 'Старт: широта', '65.12'), ('slon', 'Старт: долгота', '130.12'),
        ('glat', 'Финиш: широта', '65.86'), ('glon', 'Финиш: долгота', '130.86'),
        ('min', 'Минимум над поверхностью, м', '100'),
        ('max', 'Максимум над поверхностью, м', '500'),
        ('ceiling', 'Абсолютный потолок, м', '2000'),
        ('gradient', 'Максимальный градиент набора/снижения', '0.15')]:
        if key in ('slat', 'min'):
            ttk.Label(frame, text='01  Точки маршрута' if key == 'slat' else '02  Ограничения полёта',
                      style='Section.TLabel').pack(anchor='w', pady=(12,8))
        row = ttk.Frame(frame)
        row.pack(fill='x', pady=3)
        ttk.Label(row, text=label).pack(side='left')
        entry = ttk.Entry(row, width=15)
        entry.insert(0, value)
        entry.pack(side='right')
        fields[key] = entry
    ttk.Label(frame, text='03  Профиль прогнозирования', style='Section.TLabel').pack(anchor='w', pady=(12,8))
    profile_labels = {'Ridge — основной': 'ridge', 'EMA — альтернативный': 'ema',
                      'Авто Ridge/EMA — эксперимент': 'auto', 'Ridge + фоновая EMA — диагностика': 'shadow',
                      'Усреднение Ridge/EMA — эксперимент': 'blend'}
    selected_profile = profile or os.environ.get('AVIAHACK_FORECAST_PROFILE', 'ridge')
    if selected_profile not in profile_labels.values():
        raise ValueError('AVIAHACK_FORECAST_PROFILE must be ridge, ema, auto, shadow or blend')
    profile_choice = tk.StringVar(value=next(label for label, name in profile_labels.items() if name == selected_profile))
    ttk.Combobox(frame, textvariable=profile_choice, values=list(profile_labels),
                 state='readonly').pack(fill='x')
    status = tk.StringVar(value='Выберите координаты, профиль и нажмите «Построить».')
    ttk.Label(frame, textvariable=status, wraplength=590, foreground='#637B8D').pack(anchor='w', pady=(18,10))
    def build():
        requested_profile = profile_labels[profile_choice.get()]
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
                subprocess.Popen([sys.executable, '-B', str(Path(__file__)), '--show', str(path),
                                  '--profile', requested_profile])
        threading.Thread(target=worker, daemon=True).start()
        window.after(100, poll)
    button = ttk.Button(frame, text='Построить маршрут и открыть 3D-карту', style='Accent.TButton', command=build)
    button.pack(fill='x')
    ttk.Label(frame, text='Параметры аппарата и зоны потери сигналов — допущения симуляции.',
              foreground='#8193A0', font=('Segoe UI', 9), wraplength=590).pack(anchor='w', pady=(10,0))
    window.mainloop()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', type=float, nargs=2, default=(65.12, 130.12))
    p.add_argument('--goal', type=float, nargs=2, default=(65.86, 130.86))
    p.add_argument('--preview', action='store_true', help='Calculate and render a PNG without an interactive window')
    p.add_argument('--calculate', action='store_true')
    p.add_argument('--show', type=Path)
    p.add_argument('--profile', choices=('ridge', 'ema', 'auto', 'shadow', 'blend'), help='Flight forecast profile')
    args = p.parse_args()
    if args.show:
        display(args.show, profile=args.profile)
    elif args.preview or args.calculate:
        path, report = calculate(args.start, args.goal, Limits(100, 500, 2000, 50, 200000, .15, .15))
        print(json.dumps(report, indent=2))
        display(path, preview=args.preview, profile=args.profile)
    else:
        gui(profile=args.profile)


if __name__ == '__main__':
    main()
