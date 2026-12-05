"""Smooth renderer; physics, telemetry, HUD and trail have separate clocks."""
from collections import deque
from time import perf_counter
import math
import os
import numpy as np
import pyvista as pv
from cellular_sim import CellularSimulation
from archived_wind import ArchivedWind
from coverage_field import PointCoverage

COVERAGE_DISPLAY_OFFSET_M = 80.


def coverage_rgba(signal_quality, support):
    signal_quality = np.asarray(signal_quality, dtype=float)
    support = np.asarray(support, dtype=float)
    if signal_quality.ndim != 1 or support.shape != signal_quality.shape:
        raise ValueError('Coverage quality and support must be matching 1D arrays')
    known = np.isfinite(signal_quality)
    quality = np.clip(np.nan_to_num(signal_quality, nan=0., posinf=0., neginf=0.), 0., 1.)
    fade = np.clip(np.nan_to_num(support, nan=0., posinf=0., neginf=0.), 0., 1.)
    connected = known & (quality > .001)
    rgba = np.empty((len(quality), 4), dtype=np.uint8)
    rgba[:, :3] = 255
    alpha = np.where(connected, .4 + .5 * quality, 0.) * fade
    rgba[:, 3] = np.rint(alpha * 255).astype(np.uint8)
    return rgba


def attach_cellular_simulation(plotter, points, forecast_profile=None):
    plotter.render_window.SetMultiSamples(4)
    plotter.window_size = (1440, 1000)
    plotter.set_background('#EDEEF8', top='#FAFAFD')
    forecast = ArchivedWind()
    archived_actual_wind = ArchivedWind(truth=True)
    distances = np.r_[0., np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).cumsum()]
    zone_center = np.array([np.interp(distances[-1]*.45, distances, points[:, axis]) for axis in range(3)])
    zone_radius = 7000.
    fade_width = 4000.
    coverage = PointCoverage()
    signal_quality = coverage
    def gnss_available(x, y):
        return bool(np.hypot(x-zone_center[0]-1000., y-zone_center[1]) >= 4500.)
    def actual_wind(x, y, z, t):
        base = archived_actual_wind(x, y, z, t)
        distance = np.hypot(x-zone_center[0], y-zone_center[1])
        u = float(np.clip((zone_radius+fade_width+3000-distance)/(fade_width+3000), 0., 1.))
        strength = u*u*(3-2*u)
        magnitude = np.linalg.norm(base)
        if magnitude < 1e-9:
            return base
        return base*((1+.6*strength)+2*strength/magnitude)
    from ml_wind.forecast import simulation_profile
    profile_name, profile_options = simulation_profile(forecast_profile)
    sim = CellularSimulation(points, wind=actual_wind, forecast_wind=forecast,
                             signal_quality=signal_quality, gnss_available=gnss_available,
                             measurement_noise_m=.8,
                             wind_measurement_noise_mps=.6, **profile_options,
                             goal_tolerance_m=10.)
    sim.forecast_profile = profile_name
    sim.signal_level = coverage(*sim.position[:2])
    ink, orange, teal = '#252549', '#FF8A00', '#3033BE'
    font_file = 'C:/Windows/Fonts/segoeui.ttf' if os.path.exists('C:/Windows/Fonts/segoeui.ttf') else None
    plotter.add_mesh(pv.lines_from_points(points), color=teal, line_width=5, lighting=False,
                     name='planned_route', pickable=False)
    terrain = plotter.renderer.actors['terrain'].mapper.dataset
    dimensions = terrain.dimensions
    overlay = terrain.extract_subset((0,dimensions[0]-1,0,dimensions[1]-1,0,0), rate=(1,1,1))
    # Raise this display-only layer enough to remain visible at overview scale.
    overlay.points[:,2] += COVERAGE_DISPLAY_OFFSET_M
    quality = [coverage.quality(*p[:2]) for p in overlay.points]
    overlay['Signal quality'] = np.array([np.nan if q is None else q for q in quality])
    # Fade the support boundary so unknown areas remain transparent.
    xy=overlay.points[:,:2]
    nearest=np.empty(len(xy))
    for start in range(0,len(xy),128):
        delta=xy[start:start+128,None,:]-coverage.samples[None,:,:2]
        nearest[start:start+128]=np.sqrt(np.min(np.sum(delta*delta,axis=2),axis=1))
    support=np.clip(1-nearest/coverage.radius,0.,1.)
    support=support*support*(3-2*support)
    overlay['Coverage RGBA'] = coverage_rgba(overlay['Signal quality'], support)
    plotter.add_mesh(overlay, scalars='Coverage RGBA', rgb=True, opacity=.9,
                     lighting=False, show_scalar_bar=False,
                     name='coverage_area', pickable=False)
    plotter._coverage_field = coverage
    plotter._coverage_overlay = overlay
    normals = np.column_stack((-sim.tangents[:, 1], sim.tangents[:, 0], np.zeros(len(points))))
    corridors = [pv.lines_from_points(points+side*sim.enter_threshold*normals) for side in (-1, 1)]
    for i, mesh in enumerate(corridors):
        plotter.add_mesh(mesh, color=teal, opacity=.35, line_width=1, name=f'tolerance_{i}', pickable=False)
    drone = plotter.add_mesh(pv.Sphere(radius=4, theta_resolution=16, phi_resolution=12),
                            color=orange, ambient=.55, name='actual_drone', pickable=False)
    target = plotter.add_mesh(pv.Sphere(radius=2, theta_resolution=12, phi_resolution=8),
                             color=teal, name='reference_position', pickable=False)
    connector = pv.Line(sim.reference, sim.reference+[.001, 0, 0])
    plotter.add_mesh(connector, color='#D24848', line_width=2, name='lateral_error', pickable=False)
    trail = pv.lines_from_points([sim.position, sim.position+[.001, 0, 0]])
    plotter.add_mesh(trail, color=orange, line_width=6, lighting=False, name='actual_trail', pickable=False)
    history = deque([sim.position.copy()], maxlen=1500)
    # Normalized overlay panels keep controls separate from the terrain.
    from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D, vtkCoordinate
    def panel(x0, y0, x1, y1, color, opacity=1.):
        mesh = pv.PolyData([(x0,y0,0), (x1,y0,0), (x1,y1,0), (x0,y1,0)],
                           faces=[4,0,1,2,3])
        mapper = vtkPolyDataMapper2D()
        mapper.SetInputData(mesh)
        coordinate = vtkCoordinate()
        coordinate.SetCoordinateSystemToNormalizedViewport()
        mapper.SetTransformCoordinate(coordinate)
        actor = vtkActor2D()
        actor.SetMapper(mapper)
        actor.GetProperty().SetColor(pv.Color(color).float_rgb)
        actor.GetProperty().SetOpacity(opacity)
        plotter.add_actor(actor, reset_camera=False, pickable=False)
        return actor
    panel(0., 0., .365, 1., '#FFFFFF', .99)
    panel(0., .835, .365, 1., '#3033BE')
    panel(.365, 0., .369, 1., '#FF8A00')
    panel(.39, .025, .975, .145, '#FFFFFF', .94)
    overlay_texts = []
    def label(text, x, y, size=11, color=ink):
        actor = plotter.add_text(text, position=(0,0), font_size=size,
                                 color=color, font='arial', font_file=font_file, render=False)
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.GetPositionCoordinate().SetValue(x,y)
        actor.GetTextProperty().SetVerticalJustificationToTop()
        actor.GetTextProperty().SetLineSpacing(1.25)
        overlay_texts.append((actor, actor.GetTextProperty().GetFontSize()))
        return actor
    label('ФиРМа / ПОЛЁТ', .020, .970, 21, '#FFFFFF')
    label('ЯКУТИЯ  /  РЕЛЬЕФ И СВЯЗЬ', .022, .920, 12, '#FFFFFF')
    label('Copernicus DEM  •  высоты в метрах', .022, .879, 10, '#D7DAFF')
    label('УПРАВЛЕНИЕ ПОЛЁТОМ', .022, .148, 9, teal)
    label('WASD / стрелки — камера   •   F — дрон   •   H — обзор', .405, .044, 9, '#5E627D')
    hud = label('', .022, .830, 9)
    hud_values = label('', .251, .830, 9)
    hud.GetTextProperty().SetLineSpacing(1.0)
    hud_values.GetTextProperty().SetLineSpacing(1.0)
    status_badge = label('', .022, .854, 8, '#FFFFFF')
    terrain_actor = plotter.renderer.actors.get('terrain')
    if terrain_actor is not None:
        label('ВЫСОТА / м', .022, .247, 9, '#5E627D')
        height_bar = plotter.add_scalar_bar(title='', mapper=terrain_actor.mapper,
                               position_x=.022, position_y=.208, width=.315, height=.024,
                               color=ink, fmt='%.0f', n_labels=3, title_font_size=11,
                               label_font_size=10, vertical=False)
        if font_file:
            for prop in (height_bar.GetTitleTextProperty(), height_bar.GetLabelTextProperty()):
                prop.SetFontFamily(4)
                prop.SetFontFile(font_file)
    label('КАРТА И ПОКРЫТИЕ', .022, .370, 9, teal)
    label('Синий — маршрут   •   Оранжевый — траектория', .022, .343, 9, '#5E627D')
    label('Белый туман — есть связь', .022, .317, 9, '#5E627D')
    label('Без тумана — связи нет внутри слоя', .022, .290, 8, '#5E627D')
    label('Вне слоя данных — состояние неизвестно', .022, .265, 8, '#5E627D')
    label('Синтетический слой 100 м AGL  •  V — скрыть', .022, .190, 8, '#5E627D')
    state = dict(playing=False, timer=False, follow=False, wall=perf_counter(), time_scale=1.,
                 busy=False,
                 accumulator=0., hud_time=-1., trail_time=0., camera_ref=sim.reference.copy(),
                 previous=sim.position.copy(), previous_ref=sim.reference.copy(), fps=0.)
    buttons = {}
    plotter.view_isometric()
    plotter.reset_camera()
    plotter.camera.SetWindowCenter(-.36, 0.)
    plotter.camera.zoom(.90)
    overview = tuple(tuple(float(v) for v in part) for part in plotter.camera_position)

    def close_camera():
        p = sim.reference
        plotter.camera_position = (tuple(p+[170, -260, 200]), tuple(p), (0, 0, 1))
        state['camera_ref'] = p.copy()

    def refresh(force_hud=False, render=True, interpolated=False):
        alpha = state['accumulator']/.02 if interpolated else 1.
        position = state['previous']*(1-alpha)+sim.position*alpha
        reference = state['previous_ref']*(1-alpha)+sim.reference*alpha
        drone.position, target.position = position, reference
        # Keep the moving marker legible at both route overview and close zoom.
        camera_distance = np.linalg.norm(np.asarray(plotter.camera.position)-position)
        marker_radius = max(4., camera_distance*math.tan(math.radians(plotter.camera.view_angle)/2)
                            *14/max(plotter.window_size[1], 1))
        drone.scale = (marker_radius/4.,)*3
        target.scale = (max(2., marker_radius*.45)/2.,)*3
        connector.points = np.array([reference, position+[.001, 0, 0]])
        if state['follow']:
            delta = reference-state['camera_ref']
            plotter.camera.position = tuple(np.asarray(plotter.camera.position)+delta)
            plotter.camera.focal_point = tuple(np.asarray(plotter.camera.focal_point)+delta)
            state['camera_ref'] = reference.copy()
        if force_hud or sim.time-state['hud_time'] >= .2:
            state['hud_time'] = sim.time
            saturated = abs(sim.command) >= sim.max_correction-.01
            history_label = f'{len(sim.wind_predictor.samples)}/60' if sim.wind_predictor else '—'
            method_label = profile_name.upper()
            online = getattr(sim.wind_predictor,'forecaster',None)
            if profile_name=='blend':
                w=online.ridge_weight
                method_label=f'R{round(w*100)}/E{round((1-w)*100)}'
            if profile_name in ('auto','shadow'):
                # Show what is actually on board while offline, not an unsent choice.
                choices = (sim.onboard_plan or {}).get('forecast_choices',online.active)
                names=list(dict.fromkeys(choices))
                method_label = ('АВТО '+(names[0].upper() if len(names)==1 else 'R/E')
                                if profile_name=='auto' else 'RIDGE (EMA)')
            online_stats = (f'Оценено прогнозов          {online.mature_pairs}\n'
                            f'Переключений                 {len(online.switches)}\n'
                            if profile_name in ('auto','shadow') else '')
            text = (
                'ПОЛЁТ\n'
                f'Время                         {sim.time:.1f} с\n'
                f'Пройдено                     {sim.distance/1000:.2f} км\n'
                f'Путевая скорость           {np.linalg.norm(sim.ground_velocity)*3.6:.1f} км/ч\n'
                f'Воздушная скорость       {np.linalg.norm(sim.air_velocity)*3.6:.1f} км/ч\n\n'
                'ВЕТЕР\n'
                f'Скорость                      {np.linalg.norm(sim.wind_vector):.1f} м/с\n'
                f'На восток                     {sim.wind_vector[0]:+.1f} м/с\n'
                f'На север                       {sim.wind_vector[1]:+.1f} м/с\n\n'
                'НАВИГАЦИЯ\n'
                f'Ошибка маршрута         {sim.error:+.1f} м\n'
                f'Ошибка координат        {np.linalg.norm(sim.estimated_xy-sim.actual_xy):.1f} м\n'
                f'До цели                         {np.linalg.norm(sim.actual_xy-sim.planned_goal[:2])/1000:.2f} км\n'
                f'Цель достигнута            {"Да" if sim.goal_reached else "Нет"}\n\n'
                'СВЯЗЬ И УПРАВЛЕНИЕ\n'
                f'Сотовый сигнал             {"Нет данных" if coverage.quality(*sim.position[:2]) is None else str(round(sim.signal_level*100))+" %"}\n'
                f'GNSS                             {"Доступен" if sim.gnss_up else "Нет (ИНС)"}\n'
                f'Боковая команда            {sim.command:+.1f} м/с\n'
                f'Пакетов телеметрии       {sim.sent}\n'
                f'Метод                            {method_label}\n'
                f'История ветра                 {history_label}\n'
                f'{online_stats}'
                f'План получен                 {"Да" if sim.instruction_delivered_time is not None else "Нет"}\n'
                f'Шагов плана                   {sim.onboard_commands}')
            # Keep all parameters while reserving space for the fixed legend.
            text=text.replace('\n\n','\n')
            import re
            rows = [re.split(r' {2,}', row, maxsplit=1) for row in text.split('\n')]
            hud.SetInput('\n'.join(row[0] for row in rows))
            hud_values.SetInput('\n'.join(row[1] if len(row) > 1 else '' for row in rows))
            status_badge.SetInput(('ПАУЗА' if not state['playing'] else 'ПОЛЁТ') +
                                  ('  /  ИНС' if not sim.gnss_up else '') +
                                  ('  /  ПРЕДЕЛ КОРРЕКЦИИ' if saturated else ''))
            status_badge.GetTextProperty().SetColor(pv.Color('#FFD49A' if saturated else '#FFFFFF').float_rgb)
        if render:
            plotter.render()

    def advance_frame():
        now = perf_counter()
        elapsed = min(.25, max(0., now-state['wall']))
        state['wall'] = now
        if not state['playing']:
            return
        if elapsed > 0:
            state['fps'] = .9*state['fps']+.1/elapsed
        state['accumulator'] += elapsed*state['time_scale']
        while state['accumulator'] >= .02 and not sim.finished:
            state['previous'], state['previous_ref'] = sim.position.copy(), sim.reference.copy()
            sim.step(.02)
            state['accumulator'] -= .02
        if sim.time-state['trail_time'] >= .1:
            state['trail_time'] = sim.time
            history.append(sim.position.copy())
            trail.copy_from(pv.lines_from_points(list(history)))
        if sim.finished:
            state['playing'] = False
            state['accumulator'] = 0.
            buttons['play'].GetRepresentation().SetState(0)
        refresh(interpolated=not sim.finished)

    def tick(*_):
        # Some Windows VTK backends process new timer events during Render().
        # Ignore nested callbacks instead of recursively drawing another frame.
        if state['busy']:
            return
        state['busy'] = True
        try:
            advance_frame()
        finally:
            state['busy'] = False

    def play(value):
        state['playing'] = bool(value)
        state['wall'] = perf_counter()
        if value and not state['timer']:
            # A single render per frame; PyVista add_timer_event also renders itself.
            plotter.iren.add_observer('TimerEvent', tick)
            plotter.iren.create_timer(33)
            state['timer'] = True

    def restart(value):
        if not value:
            return
        sim.reset()
        sim.signal_level = coverage(*sim.position[:2])
        state.update(wall=perf_counter(), accumulator=0., hud_time=-1., trail_time=0.,
                     previous=sim.position.copy(), previous_ref=sim.reference.copy())
        history.clear()
        history.append(sim.position.copy())
        trail.copy_from(pv.lines_from_points([sim.position, sim.position+[.001, 0, 0]]))
        if state['follow']:
            close_camera()
        buttons['reset'].GetRepresentation().SetState(0)
        refresh(force_hud=True)

    def follow(value):
        state['follow'] = bool(value)
        buttons['follow'].GetRepresentation().SetState(int(bool(value)))
        if value:
            close_camera()
        else:
            plotter.camera_position = overview
        refresh(force_hud=True)

    for key, label, y, callback, initial in [
        ('play', 'Старт / пауза', 104, play, False),
        ('reset', 'Начать заново', 64, restart, False),
        ('follow', 'Следить за дроном', 24, follow, False)]:
        buttons[key] = plotter.add_checkbox_button_widget(callback, value=initial,
            position=(26, y), size=24, color_on=teal, color_off='#D8E3EB',
            background_color='#FFFFFF')
        # Use the same normalized text layout as the information panels.
        actor = plotter.add_text(label, position=(0,0), font_size=11, color=ink, font_file=font_file)
        actor.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        actor.GetPositionCoordinate().SetValue(.050, (y+25)/1000)
        actor.GetTextProperty().SetVerticalJustificationToTop()
        overlay_texts.append((actor, actor.GetTextProperty().GetFontSize()))

    def threshold(value):
        sim.enter_threshold = float(value)
        sim.exit_threshold = min(3., float(value)/3)
        for side, mesh in zip((-1, 1), corridors):
            mesh.points = points+side*float(value)*normals
        refresh(force_hud=True)

    tolerance_slider = plotter.add_slider_widget(threshold, (5, 30), value=10, title='Допуск отклонения / м',
        pointa=(.42, .09), pointb=(.65, .09), interaction_event='always', color=teal)
    def set_time_scale(value):
        state['time_scale'] = float(round(value))
        state['wall'] = perf_counter()
        refresh(force_hud=True)

    speed_slider = plotter.add_slider_widget(set_time_scale, (1, 50), value=1, title='Скорость симуляции / x',
        pointa=(.74, .09), pointb=(.95, .09), interaction_event='always', color=orange,
        fmt='%.0f')
    for slider in (tolerance_slider, speed_slider):
        rep = slider.GetRepresentation()
        rep.SetSliderLength(.018)
        rep.SetSliderWidth(.022)
        rep.SetTubeWidth(.004)
        rep.SetEndCapLength(.004)
        rep.SetEndCapWidth(.014)
        rep.SetTitleHeight(.016)
        rep.GetTitleProperty().SetColor(pv.Color(ink).float_rgb)
        rep.GetLabelProperty().SetColor(pv.Color(ink).float_rgb)
        rep.GetTitleProperty().ShadowOff()
        rep.GetLabelProperty().ShadowOff()
        rep.SetLabelHeight(.017)
        if font_file:
            for prop in (rep.GetTitleProperty(), rep.GetLabelProperty()):
                prop.SetFontFamily(4)
                prop.SetFontFile(font_file)

    def toggle():
        play(not state['playing'])
        buttons['play'].GetRepresentation().SetState(int(state['playing']))
    def move_camera(direction):
        camera = plotter.camera
        forward = np.asarray(camera.focal_point)-np.asarray(camera.position)
        forward[2] = 0
        forward /= max(np.linalg.norm(forward), 1e-9)
        right = np.array([forward[1], -forward[0], 0.])
        vector = {'forward': forward, 'back': -forward,
                  'left': -right, 'right': right}[direction]
        step = 1000. if state['follow'] else 2500.
        delta = vector*step
        camera.position = tuple(np.asarray(camera.position)+delta)
        camera.focal_point = tuple(np.asarray(camera.focal_point)+delta)
        state['follow'] = False
        buttons['follow'].GetRepresentation().SetState(0)
        refresh()

    coverage_state = {'visible': True}
    def toggle_coverage():
        coverage_state['visible'] = not coverage_state['visible']
        for name in ('coverage_area',):
            actor = plotter.renderer.actors.get(name)
            if actor is not None: actor.SetVisibility(coverage_state['visible'])
        plotter.render()
    plotter.add_key_event('v', toggle_coverage)
    plotter.add_key_event('space', toggle)
    # PyVista reserves Up/Down for zoom; the wheel remains the zoom control.
    for key in ('Up', 'Down'):
        plotter.iren._key_press_event_callbacks.pop(key, None)
    for key, direction in [('w','forward'), ('Up','forward'), ('s','back'), ('Down','back'),
                           ('a','left'), ('Left','left'), ('d','right'), ('Right','right')]:
        plotter.add_key_event(key, lambda direction=direction: move_camera(direction))
    plotter.add_key_event('f', lambda: follow(True))
    plotter.add_key_event('h', lambda: follow(False))
    def resize_overlay(*_):
        width, height = plotter.window_size
        scale = max(.5, min(width/1440., height/1000.))
        for actor, original_size in overlay_texts:
            actor.GetTextProperty().SetFontSize(max(9, int(original_size*scale)))
        for key, y in (('play',104), ('reset',64), ('follow',24)):
            rep = buttons[key].GetRepresentation()
            left, bottom = 26*width/1440., y*height/1000.
            rep.PlaceWidget([left,left+24*scale,bottom,bottom+24*scale,0.,0.])
    plotter.iren.add_observer('ConfigureEvent', resize_overlay)
    plotter._resize_overlay = resize_overlay
    plotter._overlay_texts = overlay_texts
    plotter._cellular_simulation = sim
    plotter._zone_wind = actual_wind
    plotter._zone_center = zone_center
    plotter._cellular_tick = tick
    plotter._cellular_refresh = refresh
    plotter._cellular_play = play
    plotter._cellular_clock = state
    plotter._set_time_scale = set_time_scale
    plotter._camera_move = move_camera
    refresh(force_hud=True)
    return plotter
