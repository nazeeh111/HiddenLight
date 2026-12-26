"""Experimental, causal discrimination between two scattering families.

This research readout accepts only the fixed-rate, intact simulated design.
It has no access to the generating panel dimensions, poses, programmed
illumination, readout label or real-time simulator state. The calibration
is shared by the two alternatives. The empty basis uses pilot controls only.
"""

from __future__ import annotations

import numpy as np

from hiddenlight.model import project

GATE = 22
RANK = 5
NX, NZ = 13, 24


def points(g):
    x, z = np.meshgrid(np.linspace(g.x_min, g.x_max, NX), np.linspace(g.z_min, g.z_max, NZ))
    return np.column_stack((x.ravel(), z.ravel()))


def _fold(delay, strength, size):
    """Bin predicted path delays by candidate and receiving angular zone."""
    n = delay.shape[0]
    d = delay.reshape(n * 16, -1)
    w = strength.reshape(d.shape)
    start = np.floor(d).astype(np.int64)
    part = d - start
    stride = size + 16
    if start.min() < 0 or start.max() + 1 >= stride:
        raise ValueError("path outside the simulated timing clock")
    i = np.arange(len(start))[:, None] * stride + start
    mass = np.bincount(i.ravel(), (w * (1 - part)).ravel(), minlength=len(i) * stride)
    mass += np.bincount((i + 1).ravel(), (w * part).ravel(), minlength=len(i) * stride)
    offsets = np.arange(stride)[:, None] - np.arange(GATE, size)
    # The fitted time origin already includes the peak of the wall response.
    smooth = np.exp(-0.5 * (offsets / 1.24) ** 2)
    return (mass.reshape(-1, stride) @ smooth).reshape(n, 16, -1)


def templates(g, settings, cal):
    """Midpoint rays and a single point scatterer, with an unknown response class.

    The clock offset inferred from the direct peak belongs to the receiving zone.
    Use subpixel directions for integration but return just 2 x 312 templates.
    """
    if settings.start != 12 or settings.bins != 48 or settings.hz != 25:
        raise ValueError("use the registered optical stress profile")
    grid = points(g)
    j = np.repeat(np.arange(16), 4)
    angle = np.deg2rad(g.fov_deg) / 4
    a = (1.5 - j % 4 + np.tile([-0.25, 0.25, -0.25, 0.25], 16)) * angle
    b = (j // 4 - 1.5 + np.tile([-0.25, -0.25, 0.25, 0.25], 16)) * angle
    sx, sy = g.wall_m * np.tan(a), g.wall_m * np.tan(b)
    wall = np.sqrt(sx * sx + sy * sy + g.wall_m**2)
    # Offset relative to the mean delay across a finite angular cell.
    offset = cal.wall_bins - wall.reshape(16, 4).mean(axis=1) / settings.bin_m
    x, z = grid.T[:, :, None]
    dx = x - sx
    if (dx <= 0).any():
        raise ValueError("unsupported optical layout")
    d = np.sqrt(dx * dx + sy * sy + z * z)
    visible = (sx >= g.screen_x) | (z * (g.screen_x - sx) / dx < g.screen_z)
    w = visible * z * np.maximum(0, x * dx + z * z) / (np.hypot(x, z) * d**4)
    w *= (np.cos(a) * np.cos(b)) ** (-2) / wall**3
    p = (wall + d) / (2 * settings.bin_m)
    direct = _fold(2 * p + offset[j], w / wall**3, settings.bins)
    # Keep the receiving dimension before the transmitting dimension.
    cross = _fold(
        (p + offset[j])[:, :, None] + p[:, None, :], w[:, :, None] * w[:, None, :], settings.bins
    )
    shapes = np.stack([direct, cross])
    return shapes / np.maximum(shapes.sum(axis=(2, 3), keepdims=True), 1e-15)


def _rows(x):
    return x - x.mean(axis=-1, keepdims=True)


def background(matrices):
    """Top right singular vectors of short mean residuals from empty pilots."""
    rows = []
    for frames, cal in matrices:
        raw = np.stack([f.hist[:, GATE:] for f in frames]) - cal.background[:, GATE:]
        for i in range(0, len(raw) - 7, 8):
            rows.append(_rows(raw[i : i + 8].mean(axis=0)).ravel())
    x = np.stack(rows)
    _, _, vh = np.linalg.svd(x, full_matrices=False)
    basis = vh[:RANK]
    # Singular-vector signs are arbitrary. Canonicalize the largest coefficient.
    signs = np.sign(basis[np.arange(RANK), np.abs(basis).argmax(axis=1)])
    return (basis * signs[:, None]).round(12)


class Evidence:
    def __init__(self, shapes, cal, basis, split):
        self.basis = basis
        self.cal = cal
        self.scale = cal.noise[:, GATE:]
        if not split:
            shapes = shapes.mean(axis=0, keepdims=True)
        # The projected template and observed data receive the same transformation.
        x = self.remove(shapes) / self.scale
        x = x.reshape(-1, self.scale.size)
        self.templates = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)).astype(
            "f"
        )

    def remove(self, x):
        if self.basis is None:
            return project(x)
        y = _rows(x).reshape(-1, self.basis.shape[1])
        return (y - (y @ self.basis.T) @ self.basis).reshape(x.shape)

    def scores(self, frame):
        if frame.phase != "track" or frame.issue:
            raise ValueError("only intact fixed-rate simulated exposures")
        y = self.remove(frame.hist[:, GATE:] - self.cal.background[:, GATE:])
        z = (y / self.scale).clip(-8, 8).ravel().astype("f")
        return np.einsum("ij,j->i", self.templates, z, dtype=np.float32).astype(float)


def move(p):
    """Reflecting random walk, no spatial jump when switching optical mode."""
    field = p.reshape(-1, NZ, NX)
    for axis, weight in ((1, 0.23), (2, 0.12)):
        x = field.swapaxes(0, axis)
        y = (1 - 2 * weight) * x
        y[1:] += weight * x[:-1]
        y[:-1] += weight * x[1:]
        y[0] += weight * x[0]
        y[-1] += weight * x[-1]
        field = y.swapaxes(0, axis)
    if len(field) == 2:
        field = 0.998 * field + 0.002 * field[::-1]
    return 0.83 * field.reshape(-1) + 0.17 * p


class Filter:
    """An empty atom and one or two conditional optical modes on a common grid."""

    def __init__(self, g, split):
        self.grid = points(g)
        self.n = len(self.grid) * (2 if split else 1)
        self.q = 0.0
        self.p = np.full(self.n, 1 / self.n)

    def step(self, scores):
        if scores.shape != (self.n,):
            raise ValueError("mismatched path model")
        old, new = 0.90 * self.q, 0.05 * (1 - self.q)
        weight = old + new
        prior = (old * move(self.p) + new / self.n) / weight
        mass = prior * np.exp(np.clip(3.5 * scores - 3.5**2 / 2, -50, 50))
        factor = mass.sum()
        self.q = float(weight * factor / (1 - weight + weight * factor))
        self.p = mass / factor
        marginal = self.p.reshape(-1, len(self.grid)).sum(axis=0)
        arg = int(marginal.argmax())
        keep = np.sum((self.grid - self.grid[arg]) ** 2, axis=1) <= 0.12**2
        where = (marginal[keep] @ self.grid[keep]) / marginal[keep].sum()
        distances = np.linalg.norm(self.grid - where, axis=1)
        order = distances.argsort()
        radius = float(distances[order[np.searchsorted(marginal[order].cumsum(), 0.9)]])
        best = int(self.p.argmax())
        return (
            self.q,
            float(scores[best]),
            float(where[0]),
            float(where[1]),
            max(radius, 0.03),
            float(self.p[len(self.grid) :].sum()) if self.n != len(self.grid) else None,
            float(np.linalg.norm(self.grid[best % len(self.grid)] - where)),
        )


class Coherence:
    """Require three spatially compatible candidates in the preceding four slots."""

    def __init__(self):
        self.recent = []

    def decide(self, proposal):
        q, score, x, z, radius, _, offset = proposal
        good = q >= 0.5 and score >= 2 and radius <= 0.18 and offset <= 0.12
        matches = sum(
            a is not None and (a[0] - x) ** 2 + (a[1] - z) ** 2 <= 0.12**2 for a in self.recent
        )
        self.recent = (self.recent + [(x, z) if good else None])[-4:]
        if good and matches >= 3:
            return "tracking", "supported", x, z, radius
        return "insufficient", "confirmation" if good else "weak", None, None, None


class Readout:
    """Fixed-rate research readout. No event, signal strength or class inputs."""

    def __init__(self, settings, geometry, references, basis, split):
        from hiddenlight import calibrate

        if len(references) != 48 or settings.sensor != "simulated":
            raise ValueError("use the 48 registered synthetic references")
        self.cal = calibrate(references[:24], references[24:], settings, geometry)
        self.settings = settings
        self.evidence = Evidence(templates(geometry, settings, self.cal), self.cal, basis, split)
        self.filter = Filter(geometry, split)
        self.guard = Coherence()
        self.last = references[-1]

    def update(self, frame):
        frame.validate(self.settings)
        if (
            frame.seq != self.last.seq + 1
            or frame.t_ns != self.last.t_ns + self.settings.dt_ns
            or frame.issue
            or frame.phase != "track"
        ):
            raise ValueError("only consecutive intact simulated scene samples")
        candidate = self.filter.step(self.evidence.scores(frame))
        self.last = frame
        return self.guard.decide(candidate), candidate
