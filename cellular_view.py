"""Smooth renderer; physics, telemetry, HUD and trail have separate clocks."""
from collections import deque
from time import perf_counter
import math
import os
import numpy as np
import pyvista as pv
from cellular_sim import CellularSimulation
from archived_wind import ArchivedWind


def attach_cellular_simulation(plotter, points):
    plotter.render_window.SetMultiSamples(4)
    plotter.window_size = (960, 600)
    forecast = ArchivedWind()
    archived_actual_wind = ArchivedWind(truth=True)
    distances = np.r_[0., np.linalg.norm(np.diff(points[:, :2], axis=0), axis=1).cumsum()]
    zone_center = np.array([np.interp(distances[-1]*.45, distances, points[:, axis]) for axis in range(3)])
    zone_radius = 7000.
    fade_width = 4000.
    def signal_quality(x, y):
        distance = np.hypot(x-zone_center[0], y-zone_center[1])
        return float(np.clip((distance-zone_radius)/fade_width, 0., 1.))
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
    control_mode = os.environ.get('AVIAHACK_CONTROL_MODE', 'autopilot')
    sim = CellularSimulation(points, wind=actual_wind, forecast_wind=forecast,
                             signal_quality=signal_quality, gnss_available=gnss_available,
                             measurement_noise_m=.8,
                             wind_measurement_noise_mps=.6, control_mode=control_mode,
                             goal_tolerance_m=10.)
    ink, orange, teal = '#213841', '#FF910F', '#007E96'
    plotter.add_mesh(pv.lines_from_points(points), color=teal, line_width=2,
                     name='planned_route', pickable=False)
    zone = pv.Cylinder(center=(zone_center[0],zone_center[1],1300), direction=(0,0,1),
                       radius=zone_radius, height=1800, capping=False, resolution=64)
    plotter.add_mesh(zone, color='#D24848', opacity=.22, name='simulated_signal_gap', pickable=False)
    angles=np.linspace(0,2*np.pi,129)
    for radius, color, width, name in [
        (zone_radius, '#D24848', 5, 'signal_gap_boundary'),
        (zone_radius+fade_width, '#E6A23C', 4, 'weak_signal_boundary')]:
        ring=np.column_stack((zone_center[0]+radius*np.cos(angles),
                              zone_center[1]+radius*np.sin(angles),
                              np.full_like(angles,zone_center[2]+20)))
        plotter.add_mesh(pv.lines_from_points(ring), color=color, line_width=width,
                         name=name, pickable=False)
    gnss_ring = np.column_stack((zone_center[0]+1000.+4500*np.cos(angles),
                                 zone_center[1]+4500*np.sin(angles),
                                 np.full_like(angles,zone_center[2]+30)))
    plotter.add_mesh(pv.lines_from_points(gnss_ring), color='#8A4FB0', line_width=4,
                     name='simulated_gnss_gap_boundary', pickable=False)
    plotter.add_mesh(pv.Disc(inner=zone_radius, outer=zone_radius+fade_width,
                             c_res=128, center=tuple(zone_center+[0,0,10]), normal=(0,0,1)),
                     color='#E6A23C', opacity=.2, name='weak_signal_area', pickable=False)
    plotter.add_mesh(pv.Disc(inner=0, outer=zone_radius, c_res=128,
                             center=tuple(zone_center+[0,0,10]), normal=(0,0,1)),
                     color='#D24848', opacity=.22, name='no_signal_area', pickable=False)
    normals = np.column_stack((-sim.tangents[:, 1], sim.tangents[:, 0], np.zeros(len(points))))
    corridors = [pv.lines_from_points(points+side*sim.enter_threshold*normals) for side in (-1, 1)]
    for i, mesh in enumerate(corridors):
        plotter.add_mesh(mesh, color=teal, opacity=.35, line_width=1, name=f'tolerance_{i}', pickable=False)
    drone = plotter.add_mesh(pv.Sphere(radius=4, theta_resolution=16, phi_resolution=12),
                            color=orange, name='actual_drone', pickable=False)
    target = plotter.add_mesh(pv.Sphere(radius=2, theta_resolution=12, phi_resolution=8),
                             color=teal, name='reference_position', pickable=False)
    connector = pv.Line(sim.reference, sim.reference+[.001, 0, 0])
    plotter.add_mesh(connector, color='#D24848', line_width=2, name='lateral_error', pickable=False)
    trail = pv.lines_from_points([sim.position, sim.position+[.001, 0, 0]])
    plotter.add_mesh(trail, color=orange, line_width=2, name='actual_trail', pickable=False)
    history = deque([sim.position.copy()], maxlen=1500)
    hud = plotter.add_text('', position='upper_left', font_size=10, color=ink,
                           name='cellular_status', render=False)
    state = dict(playing=False, timer=False, follow=False, wall=perf_counter(), time_scale=1.,
                 busy=False,
                 accumulator=0., hud_time=-1., trail_time=0., camera_ref=sim.reference.copy(),
                 previous=sim.position.copy(), previous_ref=sim.reference.copy(), fps=0.)
    buttons = {}
    plotter.view_isometric()
    plotter.reset_camera()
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
            mode = (('ONBOARD TIMED PLAN' if not sim.link_up else
                     'CELLULAR CORRECTION' if sim.active else 'CELLULAR MONITORING')
                    if sim.control_mode == 'legacy' else
                    'ONBOARD AUTOPILOT' if sim.control_mode == 'autopilot' else
                    f'ONBOARD FEEDBACK + {sim.control_mode.upper()} FORECAST')
            saturated = abs(sim.command) >= sim.max_correction-.01
            if not sim.link_up:
                signal_status = 'NO LINK'
            elif sim.signal_level < .8 and sim.control_mode != 'autopilot':
                signal_status = 'WEAK - OFFLINE PLAN READY' if sim.onboard_plan else 'WEAK - PREPARING OFFLINE FLIGHT'
            elif sim.signal_level < .8:
                signal_status = 'WEAK - ONBOARD AUTOPILOT ACTIVE'
            else:
                signal_status = 'STABLE'
            preparation = ('NOT NEEDED: ONBOARD AUTOPILOT' if sim.control_mode == 'autopilot' else
                           'DELIVERED TO DRONE' if sim.instruction_delivered_time is not None else
                           'SENDING' if sim.instruction_sent_time is not None else 'WAITING FOR WEAK SIGNAL')
            prediction = (f'{sim.onboard_plan["predicted_error_60s"]:+.1f} m'
                          if sim.onboard_plan else 'waiting')
            next_turn = 'autopilot controls locally' if sim.control_mode == 'autopilot' else 'waiting for plan'
            if sim.onboard_plan:
                for offset, lateral in sim.onboard_plan['turn_schedule']:
                    turn_time = sim.onboard_plan['issued_at']+offset
                    if turn_time > sim.time:
                        if sim.control_mode == 'legacy':
                            angle = math.degrees(math.asin(min(1., abs(lateral)/sim.speed)))
                            side = 'left' if lateral > 0 else 'right' if lateral < 0 else 'straight'
                            next_turn = f't={turn_time:.0f} s, {side} {angle:.1f} deg'
                        else:
                            next_turn = f't={turn_time:.0f} s, forecast update'
                        break
            text = (
                f'Signal status: {signal_status}\n'
                f'Signal quality: {sim.signal_level*100:.0f} %\n'
                f'GNSS: {"AVAILABLE" if sim.gnss_up else "LOST - INS"}\n'
                f'Navigation estimate error: {np.linalg.norm(sim.estimated_xy-sim.actual_xy):.1f} m\n'
                f'Flight time: {sim.time:.1f} s\n'
                f'Time acceleration: {state["time_scale"]:.0f}x\n'
                f'Route distance: {sim.distance/1000:.2f} km\n'
                f'Ground speed: {np.linalg.norm(sim.ground_velocity)*3.6:.1f} km/h\n'
                f'Airspeed: {np.linalg.norm(sim.air_velocity)*3.6:.1f} km/h\n'
                f'Wind speed: {np.linalg.norm(sim.wind_vector):.1f} m/s\n'
                f'Wind east: {sim.wind_vector[0]:+.1f} m/s\n'
                f'Wind north: {sim.wind_vector[1]:+.1f} m/s\n'
                f'Route error: {sim.error:+.2f} m\n'
                f'Goal distance: {np.linalg.norm(sim.actual_xy-sim.planned_goal[:2]):.1f} m\n'
                f'Goal reached: {"YES" if sim.goal_reached else "NO"}\n'
                f'Correction starts above: {sim.enter_threshold:g} m\n'
                f'Correction ends inside: {sim.exit_threshold:g} m\n'
                f'Last measured error: {sim.measured_error:+.2f} m\n'
                f'Packets sent: {sim.sent}\n'
                f'Network commands received: {sim.received}\n'
                f'Plan steps executed: {sim.onboard_commands}\n'
                f'Current lateral command: {sim.command:+.1f} m/s\n'
                f'Next planned command: {next_turn}\n'
                f'Offline instructions: {preparation}\n'
                f'Predicted error after 60 s: {prediction}\n'
                f'Control mode: {mode}'+(' (LIMIT REACHED)' if saturated else ''))
            hud.SetText(2, text)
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
        ('play', 'Play / pause', 85, play, False),
        ('reset', 'Restart flight', 130, restart, False),
        ('follow', 'Follow drone (off: entire route)', 175, follow, False)]:
        buttons[key] = plotter.add_checkbox_button_widget(callback, value=initial,
            position=(15, y), size=24, color_on=teal, color_off='#A8B9BE')
        plotter.add_text(label, position=(50, y+5), font_size=10, color=ink)

    def threshold(value):
        sim.enter_threshold = float(value)
        sim.exit_threshold = min(3., float(value)/3)
        for side, mesh in zip((-1, 1), corridors):
            mesh.points = points+side*float(value)*normals
        refresh(force_hud=True)

    plotter.add_slider_widget(threshold, (5, 30), value=10, title='Tolerance (m)',
        pointa=(.63, .12), pointb=(.93, .12), interaction_event='always', color=teal)
    def set_time_scale(value):
        state['time_scale'] = float(round(value))
        state['wall'] = perf_counter()
        refresh(force_hud=True)

    plotter.add_slider_widget(set_time_scale, (1, 50), value=1, title='Simulation speed (1-50x)',
        pointa=(.63, .36), pointb=(.93, .36), interaction_event='always', color=orange,
        fmt='%.0f')
    plotter.add_text('Teal: plan   Orange: drone   Amber: signal fading   Red: no cell   Purple: no GNSS\n'
                     'WASD / arrows: move camera   Space: play/pause   F: follow   H: overview\n'
                     'Mouse: rotate / zoom',
                     position='lower_left', font_size=10, color=ink)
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

    plotter.add_key_event('space', toggle)
    # PyVista reserves Up/Down for zoom; the wheel remains the zoom control.
    for key in ('Up', 'Down'):
        plotter.iren._key_press_event_callbacks.pop(key, None)
    for key, direction in [('w','forward'), ('Up','forward'), ('s','back'), ('Down','back'),
                           ('a','left'), ('Left','left'), ('d','right'), ('Right','right')]:
        plotter.add_key_event(key, lambda direction=direction: move_camera(direction))
    plotter.add_key_event('f', lambda: follow(True))
    plotter.add_key_event('h', lambda: follow(False))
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
