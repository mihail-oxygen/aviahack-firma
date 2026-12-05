"""Causal Ridge/EMA shadow evaluation and horizon-specific hysteresis.

Receives delivered observations only. Never accepts positions, route errors,
truth trajectories or future samples. All model choices freeze without GNSS.
"""
from collections import deque
import heapq
from time import perf_counter
import numpy as np
from ml_wind.forecast import HORIZONS, HISTORY, ForecastPlan, WindForecaster, SimulationForecastAdapter


def selected_margin():
    import json
    from pathlib import Path
    path=Path(__file__).with_name('online_artifacts')/'selection.json'
    return float(json.loads(path.read_text(encoding='utf-8'))['margin']) if path.exists() else .1


class OnlineWindForecaster:
    def __init__(self, *, shadow=False, margin=.1, models=None):
        if not 0 <= margin < 1:
            raise ValueError('Margin must be in [0,1)')
        self.method = 'shadow' if shadow else 'auto'
        self.shadow, self.margin = shadow, margin
        self.models = models or {name: WindForecaster(name) for name in ('ridge','ema')}
        self.reset()

    def reset(self):
        self.errors = {name:[deque(maxlen=20) for _ in HORIZONS] for name in self.models}
        self.pending = []
        self.active = ['ridge']*len(HORIZONS)
        self.streak = [0]*len(HORIZONS)
        self.last_switch = [-np.inf]*len(HORIZONS)
        self.switches = []
        self.frozen = False
        self.last_time = self.last_issue = None
        self.observation_count = self.issued_forecasts = self.mature_pairs = 0
        self.online_compute_s = 0.

    def set_navigation_available(self, available):
        self.frozen = not available

    def update(self, timestamp, history, received_at=None):
        if self.frozen or (self.last_time is not None and timestamp <= self.last_time):
            return
        start = perf_counter()
        received_at = timestamp if received_at is None else float(received_at)
        if received_at < timestamp-1e-7:
            raise ValueError('Observation cannot arrive before acquisition')
        if self.last_time is not None and not .95 <= timestamp-self.last_time <= 1.05:
            # Missing targets cannot be scored and stale evidence is discarded.
            self.pending.clear()
            for values in self.errors.values():
                for q in values: q.clear()
            self.active = ['ridge']*len(HORIZONS)
            self.streak = [0]*len(HORIZONS)
            self.last_issue = None
        self.last_time = float(timestamp)
        self.observation_count += 1
        actual = np.asarray(history[-1], dtype=float)
        while self.pending and self.pending[0][0] <= timestamp+1e-7:
            target_time, origin, index, ridge, ema = heapq.heappop(self.pending)
            if abs(target_time-timestamp) > .05:
                continue
            for name, predicted in (('ridge',ridge), ('ema',ema)):
                self.errors[name][index].append(float(np.abs(predicted-actual).mean()))
            self.mature_pairs += 1
            current = self.active[index]
            challenger = 'ema' if current == 'ridge' else 'ridge'
            a, b = self.errors[current][index], self.errors[challenger][index]
            enough = len(a) >= 3
            improvement = float(np.mean(a)-np.mean(b)) if enough else 0.
            better = enough and improvement > max(.02, self.margin*float(np.mean(a)))
            self.streak[index] = self.streak[index]+1 if better else 0
            if (not self.shadow and self.streak[index] >= 3 and
                    received_at-self.last_switch[index] >= 60.):
                self.active[index] = challenger
                self.last_switch[index] = received_at
                self.streak[index] = 0
                self.switches.append(dict(t=received_at,horizon_s=HORIZONS[index],
                    previous=current,selected=challenger,latest_scored_origin=origin,
                    target_timestamp=target_time,observation_timestamp=timestamp))
        if len(history) == HISTORY and (self.last_issue is None or timestamp-self.last_issue >= 10.-.05):
            plans = {name:model.predict(history) for name,model in self.models.items()}
            for index,horizon in enumerate(HORIZONS):
                if timestamp+horizon <= received_at+1e-7:
                    continue # never score a forecast computed after its target
                heapq.heappush(self.pending,(timestamp+horizon,timestamp,index,
                    plans['ridge'].vectors[index].copy(),plans['ema'].vectors[index].copy()))
            self.last_issue = timestamp
            self.issued_forecasts += 1
        self.online_compute_s += perf_counter()-start

    def predict(self, history):
        # Snapshot: later scores/choices cannot modify an uploaded plan.
        plans = {name:model.predict(history) for name,model in self.models.items()}
        names = ['ridge']*len(HORIZONS) if self.shadow else self.active
        return ForecastPlan(np.asarray(history[-1]).copy(),
            np.array([plans[name].vectors[i] for i,name in enumerate(names)]),
            np.array([plans[name].sigma[i] for i,name in enumerate(names)]))


class OnlineSimulationAdapter(SimulationForecastAdapter):
    def __init__(self, *, shadow=False, margin=.1, rotation_deg=0., history=(), timestamps=()):
        self.uploaded_choices = None
        self.choice_history = []
        super().__init__(OnlineWindForecaster(shadow=shadow,margin=margin),
                         rotation_deg,history,timestamps)

    def observe(self, timestamp, map_wind):
        self.observe_delivered(timestamp,map_wind,timestamp)

    def observe_delivered(self, timestamp, map_wind, received_at):
        if self.times and timestamp <= self.times[-1]:
            return
        super().observe(timestamp,map_wind)
        # A queued pre-loss GNSS observation is still valid historical input.
        # It must not update scores or switch models after the availability flag.
        if not self.forecaster.frozen:
            self.forecaster.update(timestamp,np.asarray(self.samples),received_at=received_at)

    def prepare(self):
        super().prepare()
        self.uploaded_choices = list(self.forecaster.active) if self.plan is not None else None
        if self.plan is not None:
            self.choice_history.append(dict(t=self.times[-1],choices=list(self.uploaded_choices)))

    def reset(self):
        super().reset()
        self.forecaster.reset()
        self.uploaded_choices = None
        self.choice_history = []
        # Only the supplied prefix is replayed; typically 59 pre-flight samples.
        for i,stamp in enumerate(self.times):
            self.forecaster.update(stamp,np.asarray(list(self.samples)[:i+1]))

    def set_navigation_available(self, available):
        self.forecaster.set_navigation_available(available)
