"""Two-view finite-patch stress test independent of the online pulse bank.

Generate full new exposure streams for every physical action. A synthetic
confounder copies rays in local sensor coordinates (rho=0) or in the room
(rho=1). Neither class nor rho is stored in a recording.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from hiddenlight.recording import Frame, Geometry, Recording, Settings

OFFSETS = (-0.16, 0.0, 0.16)
N_REF = 12
N_SCENE = 8
CONFIG = replace(
    Settings(), sensor="simulated", firmware="finite-patch-v1", unit="simulated_counts", clip=4095
)
SEPARATION_NS = 2_000_000_000


@dataclass(frozen=True)
class World:
    seed: int
    geom: Geometry
    x: float
    z: float
    y: float
    albedo: float
    size: float
    tilt: float
    width: float
    ambient: float
    slope: float
    clutter: float


def world(seed):
    rng = np.random.default_rng(seed)
    g = Geometry(wall_m=round(rng.uniform(0.74, 0.81), 5))
    return World(
        seed,
        g,
        rng.uniform(0.48, 0.98),
        rng.uniform(0.57, 0.98),
        rng.uniform(-0.035, 0.035),
        np.exp(rng.uniform(np.log(6.0), np.log(27.0))),
        rng.uniform(0.035, 0.12),
        rng.uniform(-0.55, 0.55),
        rng.uniform(0.92, 1.5),
        rng.uniform(60, 135),
        rng.uniform(-20, 45),
        rng.uniform(0, 25),
    )


def geometry(g, dx):
    if dx not in OFFSETS:
        raise ValueError("choose one of the registered poses")
    return replace(g, x_min=g.x_min - dx, x_max=g.x_max - dx, screen_x=g.screen_x - dx)


def _bounce(w, displacement, spots, center, b):
    # The emitter/receiver footprints differ slightly. Average nine surface
    # points with foreshortening, return-path occlusion and a longer tail.
    u = np.linspace(-0.5, 0.5, 3) * w.size
    across, up = np.meshgrid(u, u)
    x = w.x + np.cos(w.tilt) * across.reshape(1, -1) - displacement
    z = w.z + np.sin(w.tilt) * across.reshape(1, -1)
    y = w.y + up.reshape(1, -1)
    sx, sy = spots[:, :1], spots[:, 1:2]
    r = np.sqrt((x - sx) ** 2 + (y - sy) ** 2 + z**2)
    s = np.sqrt((x - sx - 0.014) ** 2 + (y - sy + 0.009) ** 2 + z**2)
    # A return crossing the opaque half-plane above the edge is occluded.
    edge = w.geom.screen_x - displacement
    fraction = (edge - sx) / np.maximum(1e-4, x - sx)
    vis = (fraction < 0) | (fraction > 1) | (fraction * z < w.geom.screen_z)
    cos_obj = np.maximum(0, (z * np.cos(w.tilt) - (x - sx) * np.sin(w.tilt)) / r)
    gain = (
        w.albedo
        * vis
        * (cos_obj / 0.70) ** 2
        * (z / r / 0.70) ** 2
        / np.maximum(0.85, r * s) ** 1.7
    )
    peak = center + (r + s) / (2 * CONFIG.bin_m)
    v = b[None, :, :] - peak[:, :, None]
    pulse = 0.8 * np.exp(-0.5 * (v / w.width) ** 2) + 0.2 * np.exp(-0.5 * ((v - 1.35) / 1.6) ** 2)
    return np.mean(gain[:, :, None] * pulse, axis=1)


def acquire(w, offset=None, *, rho=1.0, plain=False, challenge=False, expected=None):
    """Draw a first (offset=None) or independently sampled second acquisition."""
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0,1]")
    dx = offset if offset is not None else 0.0
    geom = geometry(w.geom, dx)
    # No truth in the random stream keys. Matched worlds can be tested bitwise.
    action = 0 if offset is None else 1 + OFFSETS.index(offset)
    fixed = np.random.default_rng([w.seed, 41])
    rng = np.random.default_rng([w.seed, action, 823])
    gain = fixed.uniform(0.8, 1.15, (16, 1))
    delays = fixed.uniform(-1.0, 1.0, (16, 1))
    xy = geom.spots()[:, :2] + fixed.normal(0, 0.004, (16, 2))
    ranges = np.sqrt((xy**2).sum(1) + geom.wall_m**2)
    direct = ranges[:, None] / CONFIG.bin_m + delays + rng.normal(0, 0.08, (16, 1))
    bias = fixed.uniform(-10.0, 10.0, (16, 1))
    multi = fixed.uniform(36, 54, (16, 1)) + rng.uniform(-1.0, 1.0)
    fixed_col = fixed.integers(4)
    raw = []
    for phase, n in (("wall", N_REF), ("empty", N_REF), ("track", N_SCENE)):
        b = np.arange(48)[None, :] + (CONFIG.wall_start if phase == "wall" else CONFIG.start)
        mu = (
            w.ambient
            + bias
            + gain
            * (
                1770 * np.exp(-0.5 * ((b - direct) / 1.12) ** 2)
                + 105 * np.exp(-0.5 * ((b - multi) / 2.3) ** 2)
            )
        )
        if phase == "track":
            # Broad drift plus a delayed column-local interferer.
            stripe = (np.arange(16)[:, None] % 4) == int(fixed_col)
            mu += w.slope + w.clutter * stripe * np.exp(-0.5 * ((b - (41 + 40 * dx)) / 2.0) ** 2)
            if not plain:
                # The two endpoints give a sensor-fixed or a room-fixed echo.
                # Intermediate values are a stress model, not new labelled objects.
                real_offset = dx * rho
                if challenge and action:
                    real_offset += 0.038
                mu += gain * _bounce(w, real_offset, xy, direct, b)
        if phase == "track" and expected is not None:
            expected.append(np.maximum(1, mu).copy())
        h = rng.poisson(np.maximum(1, mu), size=(n, 16, 48)).astype(np.int32)
        ambient = rng.poisson(w.ambient, size=(n, 16)).astype(np.int32)
        mm = np.rint(1000 * ranges + rng.normal(0, 3, (n, 16))).astype(np.int32)
        for i in range(n):
            seq = len(raw)
            raw.append(
                Frame(
                    seq,
                    seq * CONFIG.dt_ns + (SEPARATION_NS if action else 0),
                    phase,
                    h[i],
                    mm[i],
                    ambient[i],
                )
            )
    return Recording(
        f"pair-{w.seed}-{'a' if not action else 'b'}",
        "simulation",
        CONFIG,
        geom,
        tuple(raw),
        origin="Simulated finite patch. Each pose is a new exposure.",
    )


def clean_truth(w):
    return np.array([w.x, w.z])
