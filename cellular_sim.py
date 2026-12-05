"""Kinematic flight with horizontal wind and packet-driven lateral control.

Ground velocity = air velocity + wind. Acceleration is bounded. Parameters
are inputs for simulation, not confirmed aircraft performance figures.
"""
from collections import deque
import math
from time import perf_counter
import numpy as np


class CellularSimulation:
    def __init__(self, points, *, speed_mps=140/3.6, telemetry_period_s=1.,
                 uplink_s=.2, downlink_s=.2, gain=.45, max_correction_mps=8.,
                 wind=None, forecast_wind=None, link_available=None, signal_quality=None,
                 enter_threshold_m=10., exit_threshold_m=3.,
                 lateral_accel_mps2=2., measurement_noise_m=0., seed=7,
                 control_mode='legacy', wind_measurement_noise_mps=0.,
                 gnss_available=None, ins_velocity_bias_mps=(.03, -.02),
                 goal_tolerance_m=None, terminal_time_limit_s=900., wind_predictor=None,
                 navigation_predictor=None):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError('Need at least two finite XYZ points')
        if any(not math.isfinite(v) or v <= 0 for v in
               (speed_mps, telemetry_period_s, gain, max_correction_mps,
                enter_threshold_m, exit_threshold_m, lateral_accel_mps2)):
            raise ValueError('Simulation parameters must be finite and positive')
        if exit_threshold_m >= enter_threshold_m or max_correction_mps >= speed_mps:
            raise ValueError('Require exit < entry threshold and correction < airspeed')
        if any(not math.isfinite(v) or v < 0 for v in (uplink_s, downlink_s, measurement_noise_m)):
            raise ValueError('Delays and sensor noise must be finite and non-negative')
        if control_mode not in ('legacy', 'autopilot', 'persistence', 'ema', 'kalman'):
            raise ValueError('Unknown control mode')
        if navigation_predictor is not None and (wind_predictor is None or control_mode in ('legacy', 'autopilot')):
            raise ValueError('Separate navigation forecast requires a predictive control mode and wind predictor')
        if not math.isfinite(wind_measurement_noise_mps) or wind_measurement_noise_mps < 0:
            raise ValueError('Wind measurement noise must be non-negative')
        if goal_tolerance_m is not None and (not math.isfinite(goal_tolerance_m) or goal_tolerance_m <= 0):
            raise ValueError('Goal tolerance must be positive')
        if not math.isfinite(terminal_time_limit_s) or terminal_time_limit_s <= 0:
            raise ValueError('Terminal time limit must be positive')
        self.goal_tolerance = goal_tolerance_m
        self.terminal_time_limit = terminal_time_limit_s
        self._bind_route(points, planned=True)
        self.speed, self.period = speed_mps, telemetry_period_s
        self.uplink, self.downlink = uplink_s, downlink_s
        self.gain, self.max_correction = gain, max_correction_mps
        self.enter_threshold, self.exit_threshold = enter_threshold_m, exit_threshold_m
        self.acceleration, self.noise, self.seed = lateral_accel_mps2, measurement_noise_m, seed
        self.wind_field = wind
        self.forecast_wind = forecast_wind
        self.wind_predictor = wind_predictor
        self.navigation_predictor = navigation_predictor
        self.control_mode = control_mode
        self.wind_measurement_noise = wind_measurement_noise_mps
        self.gnss_available = gnss_available or (lambda x, y: True)
        self.ins_velocity_bias = np.asarray(ins_velocity_bias_mps, dtype=float)
        if self.ins_velocity_bias.shape != (2,) or not np.isfinite(self.ins_velocity_bias).all():
            raise ValueError('INS velocity bias must be a finite horizontal vector')
        self.link_available = link_available or (lambda x, y: True)
        self.signal_field = signal_quality
        self.reset()

    def reset(self):
        if self.wind_predictor is not None:
            self.wind_predictor.reset()
        if self.navigation_predictor is not None:
            self.navigation_predictor.reset()
        if getattr(self, '_planned_points', None) is not None:
            self._bind_route(self._planned_points, planned=True)
        self.time = self.distance = self.error = self.command = self.applied_correction = 0.
        self.next_telemetry = 0.
        self.sent = self.received = 0
        self.measured_error = self.estimated_crosswind = 0.
        self.estimated_crosswind_slope = 0.
        self.last_wind_sample = None
        self.bias_latest = np.zeros(3)
        self.bias_ema = np.zeros(3)
        self.bias_kalman = np.zeros(3)
        self.bias_variance = np.ones(3)*4.
        self.residual_variance = np.ones(3)*4.
        self.bias_samples = 0
        self.onboard_crosswind = 0.
        self.onboard_error = 0.
        self.active = self.controller_active = self.trim_enabled = False
        self.rng = np.random.default_rng(self.seed)
        self.uplink_queue, self.downlink_queue = deque(), deque()
        self.events = []
        self.wind_vector = np.zeros(3)
        self.link_up = True
        self.signal_level = 1.
        self.weak_signal = False
        self.prediction_started = False
        self.instruction_sent_time = None
        self.last_instruction_sent_time = None
        self.instruction_delivered_time = None
        self.instruction_queue = deque()
        self.onboard_plan = None
        self.onboard_schedule_index = -1
        self.onboard_bias = 0.
        self.last_onboard_sample = -1.
        self.onboard_commands = 0
        self.prediction_compute_seconds = 0.
        self.offline_buffer = []
        self.synchronized_packets = 0
        self.link_transitions = []
        self.air_velocity = np.r_[self.tangent, 0.]*self.speed
        self.ground_velocity = self.air_velocity.copy()
        self.actual_xy = self.points[0, :2].copy()
        self.estimated_xy = self.actual_xy.copy()
        self.estimated_distance = 0.
        self.gnss_up = True
        self.gnss_transitions = []
        self.onboard_wind_vector = np.zeros(2)
        self.route_completed = False
        self.route_completed_time = None
        self.terminal_leg = False
        self.terminal_leg_started_time = None
        self.goal_reached = False
        self.goal_missed = False

    def _bind_route(self, points, *, planned=False):
        self.points = np.asarray(points, dtype=float)
        distances = np.linalg.norm(np.diff(self.points[:, :2], axis=0), axis=1)
        if np.any(distances <= 0):
            raise ValueError('Route segments must have horizontal length')
        self.cumulative = np.r_[0., distances.cumsum()]
        directions = np.diff(self.points[:, :2], axis=0)/distances[:, None]
        tangents = np.vstack((directions[0], directions[:-1]+directions[1:], directions[-1]))
        lengths = np.linalg.norm(tangents, axis=1)
        if np.any(lengths < 1e-8):
            raise ValueError('Route cannot contain a 180 degree reversal')
        self.tangents = tangents/lengths[:, None]
        if planned:
            self._planned_points = self.points.copy()
            self.planned_length = float(self.cumulative[-1])
            self.planned_goal = self.points[-1].copy()

    def _begin_terminal_leg(self):
        """Reuse the current controller on a straight leg from the present position to the planned goal."""
        goal = self.planned_goal
        dist = float(np.linalg.norm(self.actual_xy-goal[:2]))
        if dist <= self.goal_tolerance:
            self.goal_reached = True
            return
        # The controller may start this leg only after GNSS returns; use its
        # measured position, never the environment's hidden true position.
        start_xy = self.actual_xy if self.control_mode == 'legacy' else self.estimated_xy
        start = np.array([start_xy[0], start_xy[1], self.position[2]])
        self._bind_route(np.vstack((start, goal)))
        self.distance = 0.
        self.estimated_distance = self._project_nav_distance(self.estimated_xy)
        estimated_ref = np.array([np.interp(self.estimated_distance, self.cumulative, self.points[:, axis])
                                  for axis in range(2)])
        self.onboard_error = float(np.dot(self.estimated_xy-estimated_ref, self.nav_normal))
        self.terminal_leg = True
        self.terminal_leg_started_time = self.time

    @property
    def flight_phase(self):
        if self.terminal_leg:
            return 'to_goal'
        if self.route_completed:
            return 'await_navigation'
        return 'route'

    @property
    def reference(self):
        return np.array([np.interp(self.distance, self.cumulative, self.points[:, axis]) for axis in range(3)])

    @property
    def tangent(self):
        v = np.array([np.interp(self.distance, self.cumulative, self.tangents[:, axis]) for axis in range(2)])
        return v/np.linalg.norm(v)

    @property
    def normal(self):
        tangent = self.tangent
        return np.array([-tangent[1], tangent[0], 0.])

    @property
    def nav_tangent(self):
        v = np.array([np.interp(self.estimated_distance, self.cumulative, self.tangents[:, axis])
                      for axis in range(2)])
        return v/np.linalg.norm(v)

    @property
    def nav_normal(self):
        tangent = self.nav_tangent
        return np.array([-tangent[1], tangent[0]])

    def _project_nav_distance(self, xy):
        segments = np.diff(self.points[:, :2], axis=0)
        relative = xy-self.points[:-1, :2]
        fraction = np.clip(np.sum(relative*segments, axis=1) /
                           np.sum(segments*segments, axis=1), 0., 1.)
        feet = self.points[:-1, :2]+fraction[:, None]*segments
        index = int(np.argmin(np.sum((feet-xy)**2, axis=1)))
        return float(self.cumulative[index]+fraction[index] *
                     (self.cumulative[index+1]-self.cumulative[index]))

    @property
    def position(self):
        return np.r_[self.actual_xy, self.reference[2]]

    @property
    def finished(self):
        if self.goal_reached or self.goal_missed:
            return True
        if self.goal_tolerance is None:
            return self.distance >= self.planned_length
        return False

    def _receive_telemetry(self, packet):
        for predictor in (self.wind_predictor,self.navigation_predictor):
            if predictor is not None:
                wind=(packet['ground_velocity']-packet['air_velocity'])[:2]
                delivered=getattr(predictor,'observe_delivered',None)
                if delivered is not None:
                    delivered(packet['timestamp'],wind,self.time)
                else:
                    predictor.observe(packet['timestamp'],wind)
        observed = packet['error']
        if not self.controller_active and abs(observed) > self.enter_threshold:
            self.controller_active = True
            self.trim_enabled = True
        elif self.controller_active and abs(observed) <= self.exit_threshold:
            self.controller_active = False
        # Estimate crosswind using delivered velocity measurements, not live wind.
        wind_estimate = float(np.dot(packet['ground_velocity']-packet['air_velocity'], packet['normal']))
        if self.control_mode != 'legacy':
            observed_wind = packet['ground_velocity']-packet['air_velocity']
            meteo = self._meteo(*packet['position'], packet['timestamp'])
            residual = observed_wind-meteo
            self.bias_latest = residual
            if self.bias_samples == 0:
                self.bias_ema = residual.copy()
                self.bias_kalman = residual.copy()
            else:
                self.bias_ema += .25*(residual-self.bias_ema)
                self.residual_variance = .9*self.residual_variance+.1*(residual-self.bias_ema)**2
                prior = self.bias_variance+.03
                gain = prior/(prior+.25)
                self.bias_kalman += gain*(residual-self.bias_kalman)
                self.bias_variance = (1-gain)*prior
            self.bias_samples += 1
        if self.last_wind_sample is not None:
            previous_time, previous_wind = self.last_wind_sample
            sample_dt = packet['timestamp']-previous_time
            if sample_dt > 0:
                slope = float(np.clip((wind_estimate-previous_wind)/sample_dt, -.08, .08))
                self.estimated_crosswind_slope += .25*(slope-self.estimated_crosswind_slope)
        self.last_wind_sample = (packet['timestamp'], wind_estimate)
        self.estimated_crosswind += .5*(wind_estimate-self.estimated_crosswind)
        trim = -self.estimated_crosswind if self.trim_enabled else 0.
        command = trim - (self.gain*observed if self.controller_active else 0.)
        command = float(np.clip(command, -self.max_correction, self.max_correction))
        if self.control_mode == 'legacy':
            self.downlink_queue.append((self.time+self.downlink/max(self.signal_level,.2), observed, command, self.controller_active))
        else:
            self.measured_error = observed

    def _meteo(self, x, y, z, t):
        if self.forecast_wind is None:
            return np.zeros(3)
        value = np.asarray(self.forecast_wind(x, y, z, t), dtype=float)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError('Forecast wind must return a finite ENU vector')
        return value

    def _wind_prediction(self, position, normal, horizon):
        if self.wind_predictor is not None:
            return self.wind_predictor.at(self.time+horizon, normal)
        meteo = self._meteo(*position, self.time+horizon)
        bias = {'persistence': self.bias_latest, 'ema': self.bias_ema,
                'kalman': self.bias_kalman}[self.control_mode]
        variance = (self.bias_variance if self.control_mode == 'kalman'
                    else self.residual_variance)
        # Heuristic forecast uncertainty, not calibrated aircraft accuracy.
        sigma = math.sqrt(float(np.dot(normal[:2]**2, variance[:2])) +
                          1. + .01*horizon)
        return float(np.dot(meteo+bias, normal)), sigma

    def _quality(self, x, y):
        value = (self.signal_field(x,y) if self.signal_field is not None else
                 float(bool(self.link_available(x,y))))
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Signal quality must be in [0,1]')
        return value

    def step(self, dt=.02):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError('Time step must be positive and finite')
        remaining = dt
        while remaining > 1e-9 and not self.finished:
            if (self.goal_tolerance is not None and self.route_completed
                    and not self.terminal_leg and self.gnss_up):
                self._begin_terminal_leg()
                if self.finished:
                    break
            h = min(.02, self.period, remaining)
            self.time += h
            normal = self.normal
            tangent = np.r_[self.tangent, 0.]
            vector = np.zeros(3) if self.wind_field is None else np.asarray(self.wind_field(*self.position, self.time), dtype=float)
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError('Wind function must return a finite ENU vector')
            if abs(vector[2]) > 1e-9:
                raise ValueError('Vertical wind requires a vertical flight model')
            self.wind_vector = vector
            gnss_up = bool(self.gnss_available(*self.position[:2]))
            if gnss_up != self.gnss_up:
                self.gnss_up = gnss_up
                for predictor in (self.wind_predictor, self.navigation_predictor):
                    callback = getattr(predictor, 'set_navigation_available', None)
                    if callback is not None:
                        callback(gnss_up)
                self.gnss_transitions.append((self.time, gnss_up))
                self.events.append(dict(t=self.time, event='gnss_restored' if gnss_up else 'gnss_lost'))
            self.signal_level = self._quality(*self.position[:2])
            link_up = self.signal_level > 0
            weak = 0 < self.signal_level < .8
            if weak and not self.weak_signal:
                self.weak_signal = True
                self.prediction_started = True
                self.events.append(dict(t=self.time, event='signal_weakening', quality=self.signal_level))
            if weak and self.control_mode != 'autopilot' and (self.last_instruction_sent_time is None or
                         self.time-self.last_instruction_sent_time >= 10.):
                prediction_start = perf_counter()
                if self.wind_predictor is not None:
                    self.wind_predictor.prepare()
                if self.navigation_predictor is not None:
                    self.navigation_predictor.prepare()
                # Only archived forecast and delivered telemetry inform the plan.
                schedule = []
                wind_schedule = []
                navigation_schedule = []
                predicted_error = self.measured_error
                predicted_error_60s = predicted_error
                predicted_applied = self.applied_correction
                plan_gain = min(self.gain, .08)
                for seconds in range(0, 421, 5):
                    if self.control_mode == 'legacy':
                        predicted_wind = self.estimated_crosswind + self.estimated_crosswind_slope*min(seconds, 45)
                        sigma = 0.
                    else:
                        base_s = self.estimated_distance if not self.gnss_up else self.distance
                        future_s = min(self.cumulative[-1], base_s+self.speed*seconds)
                        future_position = np.array([np.interp(future_s, self.cumulative, self.points[:, axis])
                                                    for axis in range(3)])
                        nav_normal = np.r_[self.nav_normal, 0.] if not self.gnss_up else normal
                        predicted_wind, sigma = self._wind_prediction(future_position, nav_normal, seconds)
                    wind_schedule.append((seconds, predicted_wind, sigma))
                    if self.navigation_predictor is not None:
                        nav_prior, nav_sigma = self.navigation_predictor.at(
                            self.time+seconds, nav_normal)
                        navigation_schedule.append((seconds, nav_prior, nav_sigma))
                    lateral = float(np.clip(-predicted_wind-plan_gain*predicted_error,
                                            -self.max_correction, self.max_correction))
                    if seconds == 0:
                        lateral = self.command
                    schedule.append((seconds, lateral))
                    predicted_applied += float(np.clip(lateral-predicted_applied,
                                                       -self.acceleration*5, self.acceleration*5))
                    predicted_error += 5*(predicted_wind+predicted_applied)
                    if seconds == 55:
                        predicted_error_60s = predicted_error
                plan = dict(issued_at=self.time, turn_schedule=schedule,
                            wind_schedule=wind_schedule, method=self.control_mode,
                            predicted_error_60s=predicted_error_60s)
                if self.navigation_predictor is not None:
                    plan['navigation_wind_schedule'] = navigation_schedule
                if getattr(self.wind_predictor,'uploaded_choices',None) is not None:
                    plan['forecast_choices'] = list(self.wind_predictor.uploaded_choices)
                self.prediction_compute_seconds += perf_counter()-prediction_start
                self.instruction_sent_time = self.time
                self.last_instruction_sent_time = self.time
                self.instruction_queue.append((self.time+self.downlink/max(self.signal_level,.2), plan))
                self.events.append(dict(t=self.time, event='instruction_sent', quality=self.signal_level))
            if not weak and link_up:
                self.weak_signal = False
            if link_up != self.link_up:
                self.link_up = link_up
                self.link_transitions.append((self.time, link_up, self.distance))
                self.events.append(dict(t=self.time, event='link_restored' if link_up else 'link_lost'))
                if not link_up:
                    self.uplink_queue.clear()
                    self.downlink_queue.clear()
                    self.instruction_queue.clear()
                    if self.onboard_plan is None:
                        self.onboard_plan = dict(issued_at=self.time, turn_schedule=[(0, self.command)],
                                                 predicted_error_60s=self.measured_error)
                    self.onboard_schedule_index = -1
                    self.active = self.controller_active = False
                else:
                    self.synchronized_packets += len(self.offline_buffer)
                    self.offline_buffer.clear()
            if not self.link_up:
                age = max(0., self.time-self.onboard_plan['issued_at'])
                schedule = self.onboard_plan['turn_schedule']
                index = max(i for i, (start, _) in enumerate(schedule) if start <= age)
                if index != self.onboard_schedule_index:
                    self.onboard_schedule_index = index
                    if self.control_mode == 'legacy':
                        self.command = schedule[index][1]
                    self.onboard_commands += 1
                    if self.control_mode == 'legacy':
                        self.events.append(dict(t=self.time, event='onboard_command', scheduled=True,
                                                command_mps=self.command, plan_offset_s=schedule[index][0]))
                    elif 'wind_schedule' in self.onboard_plan:
                        _, wind_prior, sigma = self.onboard_plan['wind_schedule'][index]
                        self.events.append(dict(t=self.time, event='forecast_step',
                                                forecast_crosswind_mps=wind_prior,
                                                uncertainty_mps=sigma, plan_offset_s=schedule[index][0]))
            if self.control_mode != 'legacy':
                target_wind = self.onboard_crosswind
                if (not self.link_up and self.control_mode != 'autopilot' and
                        self.onboard_plan is not None and 'wind_schedule' in self.onboard_plan):
                    entry = self.onboard_plan['wind_schedule'][self.onboard_schedule_index]
                    _, forecast_crosswind, sigma = entry
                    forecast_weight = .5/(1.+sigma*sigma/4.)
                    target_wind += forecast_weight*(forecast_crosswind-target_wind)
                self.command = float(np.clip(-target_wind-.08*self.onboard_error,
                                             -self.max_correction, self.max_correction))
            change = np.clip(self.command-self.applied_correction, -self.acceleration*h, self.acceleration*h)
            self.applied_correction += float(change)
            forward = math.sqrt(max(0., self.speed**2-self.applied_correction**2))
            flight_tangent = (np.r_[self.nav_tangent, 0.] if
                              self.control_mode != 'legacy' and not self.gnss_up else tangent)
            flight_normal = (np.r_[self.nav_normal, 0.] if
                             self.control_mode != 'legacy' and not self.gnss_up else normal)
            desired = flight_tangent*forward+flight_normal*self.applied_correction
            current_angle = math.atan2(self.air_velocity[1], self.air_velocity[0])
            desired_angle = math.atan2(desired[1], desired[0])
            delta_angle = math.atan2(math.sin(desired_angle-current_angle),
                                     math.cos(desired_angle-current_angle))
            max_angle = math.radians(6)*h
            angle = current_angle+float(np.clip(delta_angle, -max_angle, max_angle))
            self.air_velocity = np.array([self.speed*math.cos(angle), self.speed*math.sin(angle), 0.])
            self.ground_velocity = self.air_velocity+vector
            self.actual_xy += self.ground_velocity[:2]*h
            self.distance = min(self.cumulative[-1], self.distance+max(0., float(np.dot(self.ground_velocity, tangent)))*h)
            self.error = float(np.dot(self.actual_xy-self.reference[:2], self.normal[:2]))
            if self.control_mode != 'legacy':
                nav_wind = self.onboard_wind_vector.copy()
                if not self.gnss_up and self.control_mode != 'autopilot' and self.onboard_plan and 'wind_schedule' in self.onboard_plan:
                    age = max(0., self.time-self.onboard_plan['issued_at'])
                    nav_schedule = self.onboard_plan.get('navigation_wind_schedule', self.onboard_plan['wind_schedule'])
                    index = max(i for i,(start,_,_) in enumerate(nav_schedule) if start <= age)
                    _, prior, sigma = nav_schedule[index]
                    weight = .5/(1.+sigma*sigma/4.)
                    cross = float(np.dot(nav_wind, self.nav_normal))
                    nav_wind += weight*(prior-cross)*self.nav_normal
                velocity_estimate = self.air_velocity[:2]+nav_wind
                if not self.gnss_up:
                    velocity_estimate += self.ins_velocity_bias
                self.estimated_xy += velocity_estimate*h
                self.estimated_distance = min(self.cumulative[-1], self.estimated_distance+
                    max(0., float(np.dot(velocity_estimate, self.nav_tangent)))*h)
            if self.time + 1e-9 >= self.next_telemetry:
                if self.control_mode != 'legacy' and self.gnss_up:
                    # A new GNSS fix arrives once per telemetry period, not every physics step.
                    self.estimated_xy = self.actual_xy+self.rng.normal(0, self.noise, 2)
                    self.estimated_distance = self._project_nav_distance(self.estimated_xy)
                if self.control_mode != 'legacy':
                    estimated_ref = np.array([np.interp(self.estimated_distance, self.cumulative,
                                                        self.points[:, axis]) for axis in range(2)])
                    self.onboard_error = float(np.dot(self.estimated_xy-estimated_ref, self.nav_normal))
                noisy_ground = self.ground_velocity.copy()
                if self.wind_measurement_noise:
                    noisy_ground[:2] += self.rng.normal(0, self.wind_measurement_noise, 2)
                packet = dict(error=self.onboard_error if self.control_mode != 'legacy' else
                              self.error+self.rng.normal(0, self.noise),
                              air_velocity=self.air_velocity.copy(), ground_velocity=self.ground_velocity.copy(),
                              normal=(np.r_[self.nav_normal, 0.] if self.control_mode != 'legacy' else normal.copy()),
                              timestamp=self.time,
                              position=(np.r_[self.estimated_xy, self.reference[2]]
                                        if self.control_mode != 'legacy' else self.position.copy()))
                packet['ground_velocity'] = noisy_ground
                if self.control_mode != 'legacy' and self.gnss_up:
                    sample = float(np.dot(packet['ground_velocity']-packet['air_velocity'], packet['normal']))
                    self.onboard_crosswind += .25*(sample-self.onboard_crosswind)
                    self.onboard_error = packet['error']
                    self.onboard_wind_vector += .25*((packet['ground_velocity']-packet['air_velocity'])[:2]
                                                      -self.onboard_wind_vector)
                if self.link_up and self.gnss_up:
                    self.uplink_queue.append((self.time+self.uplink/max(self.signal_level,.2), packet))
                    self.sent += 1
                elif not self.link_up:
                    self.offline_buffer.append(dict(timestamp=self.time,
                                                    estimated_xy=self.estimated_xy.copy()))
                    # Sensors are logged but cannot rewrite the uploaded plan.
                self.next_telemetry += self.period
            while self.uplink_queue and self.uplink_queue[0][0] <= self.time+1e-9:
                _, packet = self.uplink_queue.popleft()
                self._receive_telemetry(packet)
            while self.instruction_queue and self.instruction_queue[0][0] <= self.time+1e-9:
                _, plan = self.instruction_queue.popleft()
                self.onboard_plan = plan
                self.onboard_schedule_index = -1
                self.instruction_delivered_time = self.time
                self.events.append(dict(t=self.time, event='instruction_delivered',
                                        predicted_error_60s=plan['predicted_error_60s']))
            while self.downlink_queue and self.downlink_queue[0][0] <= self.time+1e-9:
                _, observed, command, active = self.downlink_queue.popleft()
                self.measured_error, self.command, self.active = observed, command, active
                self.received += 1
                self.events.append(dict(t=self.time, event='command_delivered', measured_error_m=observed,
                                        command_mps=command, correction_active=active))
            if self.goal_tolerance is not None:
                dist = float(np.linalg.norm(self.actual_xy-self.planned_goal[:2]))
                if not self.terminal_leg and self.distance >= self.planned_length-1e-8:
                    self.route_completed = True
                    if self.route_completed_time is None:
                        self.route_completed_time = self.time
                if self.route_completed and dist <= self.goal_tolerance:
                    self.goal_reached = True
                elif (self.terminal_leg and self.distance >= self.cumulative[-1]-1e-8
                      and dist > self.goal_tolerance
                      and float(np.dot(self.actual_xy-self.planned_goal[:2], self.tangent)) > 0.):
                    self.goal_missed = True
                if (self.terminal_leg and self.terminal_leg_started_time is not None
                        and self.time-self.terminal_leg_started_time > self.terminal_time_limit):
                    self.goal_missed = True
                if (self.route_completed and not self.terminal_leg and not self.goal_reached
                        and not self.gnss_up and self.route_completed_time is not None
                        and self.time-self.route_completed_time > self.terminal_time_limit):
                    self.goal_missed = True
            remaining -= h
            if self.finished:
                break
        return self.position
