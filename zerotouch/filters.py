"""Adaptive One-Euro filter for low-latency, jitter-free landmark tracking."""

import math
import time
import numpy as np


class OneEuroFilter:
    """1€ Filter: adaptive low-pass filter that reduces jitter at low speeds
    while minimizing lag during fast movements.
    """

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, x: float, t: float | None = None) -> float:
        now = t if t is not None else time.perf_counter()
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = x
            self._t_prev = now
            return x

        dt = max(now - self._t_prev, 1e-6)
        dx = (x - self._x_prev) / dt

        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = now
        return x_hat


class PointFilter2D:
    """2D wrapper around OneEuroFilter for (x, y) coordinates."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.06, d_cutoff: float = 1.0):
        self.fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self.fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x: float, y: float, t: float | None = None) -> tuple[float, float]:
        now = t if t is not None else time.perf_counter()
        return self.fx(x, now), self.fy(y, now)


class HandLandmarkFilter21:
    """Per-landmark One-Euro filter bank for all 21 hand landmarks (T7)."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 0.06, d_cutoff: float = 1.0):
        self.filters = [PointFilter2D(min_cutoff, beta, d_cutoff) for _ in range(21)]

    def reset(self) -> None:
        for flt in self.filters:
            flt.reset()

    def __call__(self, landmarks_px: np.ndarray, t: float) -> np.ndarray:
        out = np.empty((21, 2), dtype=np.float32)
        for i in range(21):
            out[i, 0], out[i, 1] = self.filters[i](float(landmarks_px[i, 0]), float(landmarks_px[i, 1]), t)
        return out
