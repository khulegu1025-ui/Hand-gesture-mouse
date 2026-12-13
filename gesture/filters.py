"""One Euro filter (Casiez et al., CHI 2012): steady when the hand is slow, quick when it is fast.

A plain moving average makes the cursor wobbly at rest *or* laggy in motion. The One Euro
filter raises its cutoff frequency in proportion to the hand's speed, so you get both.
"""
from __future__ import annotations

import math


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuro:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._t: float | None = None
        self._x_hat = 0.0
        self._dx_hat = 0.0

    def __call__(self, x: float, t: float) -> float:
        if self._t is None:
            self._t, self._x_hat, self._dx_hat = t, x, 0.0
            return x
        dt = t - self._t
        if dt <= 0.0:
            return self._x_hat
        dx = (x - self._x_hat) / dt
        a_d = _alpha(self.d_cutoff, dt)
        self._dx_hat += a_d * (dx - self._dx_hat)
        cutoff = self.min_cutoff + self.beta * abs(self._dx_hat)
        self._x_hat += _alpha(cutoff, dt) * (x - self._x_hat)
        self._t = t
        return self._x_hat


class OneEuro2D:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self._fx = OneEuro(min_cutoff, beta, d_cutoff)
        self._fy = OneEuro(min_cutoff, beta, d_cutoff)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def set_params(self, min_cutoff: float, beta: float) -> None:
        for f in (self._fx, self._fy):
            f.min_cutoff, f.beta = min_cutoff, beta

    def __call__(self, xy: tuple[float, float], t: float) -> tuple[float, float]:
        return self._fx(xy[0], t), self._fy(xy[1], t)
