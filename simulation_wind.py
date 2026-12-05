"""Synthetic smooth ENU wind field, in metres/second; no weather data implied."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Gust:
    start_s: float
    duration_s: float
    delta_mps: tuple[float, float, float]

    def vector(self, t):
        u = (t-self.start_s)/self.duration_s
        return np.asarray(self.delta_mps)*math.sin(math.pi*u)**2 if 0 < u < 1 else np.zeros(3)


class SimulationWind:
    """wind(x_m,y_m,z_m,t_s) -> east,north,up m/s, reproducible by seed.

    Constant mean + bounded smooth harmonics + finite cosine-shaped gusts.
    The callable can be replaced by a teammate's weather implementation.
    """
    def __init__(self, mean_mps=(3., 1., 0.), *, variable=True, seed=42):
        self.mean = np.asarray(mean_mps, dtype=float)
        if self.mean.shape != (3,) or not np.isfinite(self.mean).all():
            raise ValueError('Wind must be a finite ENU vector')
        self.variable = variable
        self.phases = np.random.default_rng(seed).uniform(0, 2*math.pi, (2, 2))
        self.gusts = []

    def reset(self):
        self.gusts.clear()

    def add_gust(self, start_s, duration_s=12., delta_mps=(4., -2., 0.)):
        if not math.isfinite(duration_s) or duration_s <= 0 or not math.isfinite(start_s):
            raise ValueError('Gust timing must be finite and duration positive')
        if len(delta_mps) != 3 or not all(math.isfinite(v) for v in delta_mps):
            raise ValueError('Gust must be a finite ENU vector')
        self.gusts.append(Gust(start_s, duration_s, tuple(delta_mps)))

    def __call__(self, x_m, y_m, z_m, t_s):
        wind = self.mean.copy()
        if self.variable:
            phase = np.array([t_s/8+x_m/1800, t_s/13+y_m/2200])
            wind[:2] += .7*np.sin(phase+self.phases[0]) + .3*np.sin(.61*phase+self.phases[1])
            wind += Gust(20., 16., (4., -2., 0.)).vector(t_s)
        for gust in self.gusts:
            wind += gust.vector(t_s)
        return wind
