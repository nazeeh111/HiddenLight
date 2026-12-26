"""Matched delay evidence and two causal Bernoulli filters."""

from __future__ import annotations

import numpy as np

from .calibration import Calibration
from .recording import Geometry, Settings


def project(x):
    """Remove additive per-zone and shared per-delay changes on the late gate."""
    row = x - x.mean(axis=-1, keepdims=True)
    return row - row.mean(axis=-2, keepdims=True)


class Bank:
    def __init__(self, geometry: Geometry, settings: Settings, cal: Calibration, remove_common):
        self.grid = geometry.grid()
        self.cal = cal
        self.background = cal.background.copy()
        self.gate = int(np.ceil(cal.wall_bins.max())) + 7
        self.remove_common = remove_common
        x, z = self.grid.T[:, :, None]
        u, v, _ = cal.spots.T
        r = np.sqrt((x - u) ** 2 + (geometry.height_m - v) ** 2 + z * z)
        crossing = z * (geometry.screen_x - u) / np.maximum(x - u, 1e-6)
        visible = (u >= geometry.screen_x) | (crossing < geometry.screen_z)
        time = cal.wall_bins + r / settings.bin_m
        delays = np.arange(self.gate, settings.bins) - time[..., None]
        pulse = np.exp(-0.5 * (delays / 1.3) ** 2)
        basis = pulse * (visible / np.maximum(0.75, r) ** 1.5)[..., None]
        if remove_common:
            basis = project(basis)
        bank = basis.reshape(len(self.grid), -1)
        scale = np.linalg.norm(bank, axis=1)
        if not (scale > 1).any():
            raise ValueError("No visible return in this time gate. Check the survey and window")
        self.templates = np.asarray(bank / np.maximum(scale, 1)[:, None], dtype=np.float32)

    def scores(self, hist):
        x = (hist[:, self.gate :] - self.background[:, self.gate :]).astype(float)
        if self.remove_common:
            x = project(x)
        x /= self.cal.noise[:, self.gate :]
        # Single corrupt bins never carry unbounded evidence.
        v = np.clip(x, -8, 8).astype(np.float32).ravel()
        return np.einsum("ij,j->i", self.templates, v, dtype=np.float32).astype(float)

    def adapt(self, hist, alpha=0.055):
        self.background += alpha * (hist - self.background)


def _diffuse(p):
    # Separable random walk with reflecting boundaries and a stationary mass.
    x = p.reshape(25, 25)
    for axis in (0, 1):
        a = x if axis == 0 else x.T
        b = 0.5 * a
        b[:-1] += 0.25 * a[1:]
        b[1:] += 0.25 * a[:-1]
        b[0] += 0.25 * a[0]
        b[-1] += 0.25 * a[-1]
        x = b if axis == 0 else b.T
    return 0.84 * x.ravel() + 0.16 * p


class Bernoulli:
    """Track-before-detect on an explicit empty atom and a 25 x 25 ground plane.

    The likelihood is a working Gaussian shift model. Its existence weight is
    reported separately from empirical error and spread calibration.
    """

    def __init__(self, grid, particles=False, seed=42):
        self.grid = grid
        self.n = len(grid)
        self.particles = particles
        self.rng = np.random.default_rng(seed)
        self.q = 0.0
        self.p = np.full(self.n, 1 / self.n)

    def _predict(self):
        live, new = 0.9 * self.q, 0.05 * (1 - self.q)
        q = live + new
        if self.particles:
            # Systematic resampling of surviving positions; uniform births.
            at = (np.arange(self.n) + self.rng.random()) / self.n
            idx = np.searchsorted(self.p.cumsum(), at).clip(max=self.n - 1)
            step = self.rng.integers(-1, 2, (2, self.n))
            rr, cc = np.clip(np.array(divmod(idx, 25)) + step, 0, 24)
            idx = rr * 25 + cc
            spawn = self.rng.random(self.n) < new / q
            idx[spawn] = self.rng.integers(self.n, size=spawn.sum())
            p = np.bincount(idx, minlength=self.n) / self.n
        else:
            p = (live * _diffuse(self.p) + new / self.n) / q
        return q, p

    def step(self, scores):
        q0, predicted = self._predict()
        # Working likelihood ratio for a four-standard-deviation signal.
        weights = predicted * np.exp(np.clip(4 * scores - 8, -50, 50))
        bf = weights.sum()
        self.q = float(q0 * bf / (1 - q0 + q0 * bf))
        self.p = weights / bf
        best = int(self.p.argmax())
        # A local mean avoids averaging distant modes into an unsupported location.
        d2 = ((self.grid - self.grid[best]) ** 2).sum(1)
        w = self.p * (d2 <= 0.12**2)
        point = w @ self.grid / w.sum()
        d = np.linalg.norm(self.grid - point, axis=1)
        order = d.argsort()
        radius = float(d[order[np.searchsorted(self.p[order].cumsum(), 0.9)]])
        return point, max(radius, 0.025), float(scores[best])
