"""A second, independent renderer to challenge the point-return approximation.

All lengths are metres. This is an idealized light-transport and readout
experiment. It is not a calibration of any particular sensor. Neither this
module nor its acquisition function imports a tracker or a template bank.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from hiddenlight.recording import Frame, Geometry, Recording, Settings

REF = 24
ENTRY, HOLD, EXIT, END = 16, 52, 128, 152
CHANGE = 76
PANELS = ("empty", "retrace", "diffuse")
CHANNELS = ("linear", "first")
CYCLES = 12000
BINS = 96
C = 299792458


@dataclass(frozen=True)
class Room:
    block: int
    pose: Geometry
    panel_m: tuple
    yaw: float
    height: float
    end: tuple
    start: tuple
    total: int
    challenge: str
    gain: np.ndarray
    bias: np.ndarray
    direct: np.ndarray
    background: np.ndarray
    ambient: np.ndarray
    pulse: np.ndarray


def room(block):
    """Assign independent room, object and acquisition streams to a block."""
    layout, obj = (np.random.default_rng([code, block]) for code in (23121, 99108))
    pose = Geometry(wall_m=round(layout.uniform(0.749, 0.817), 5))
    # Vary both coordinates beyond the original demonstration's stopping point.
    end = (layout.uniform(0.72, 0.95), layout.uniform(0.585, 0.91))
    start = (layout.uniform(0.472, 0.50), layout.uniform(0.84, 0.975))
    yaw = math.atan2(*end) + obj.uniform(-0.36, 0.36)
    size = (obj.uniform(0.072, 0.15), obj.uniform(0.083, 0.19))
    height = obj.uniform(-0.04, 0.04)
    zones = np.arange(16)[:, None]
    bins = np.arange(BINS)[None, :]
    gain = layout.uniform(0.84, 1.16, (16, 1))
    bias = layout.uniform(-0.72, 0.72, (16, 1))
    # Vary the instrument response, include a delayed asymmetric shoulder.
    x = np.arange(-8, 9)
    pulse = np.exp(-0.5 * (x / layout.uniform(0.91, 1.21)) ** 2)
    pulse += layout.uniform(0.06, 0.17) * np.exp(-0.5 * ((x - 1.7) / 1.60) ** 2)
    pulse /= pulse.sum()
    base = layout.uniform(28, 52, (16, 1))
    peak = layout.uniform(35, 51, (16, 1))
    bg = 2 + layout.uniform(41, 79, (16, 1)) * np.exp(-0.5 * ((bins - peak) / 2.9) ** 2)
    bg += (6.5 + 2 * np.sin(zones)) * np.exp(-0.5 * ((bins - 42) / 11) ** 2)
    return Room(
        block,
        pose,
        size,
        yaw,
        height,
        end,
        start,
        (600, 1200)[block % 2],
        ("broad", "local")[(block // 2) % 2],
        gain,
        bias,
        layout.uniform(3850, 4650, (16, 1)),
        bg,
        base,
        pulse,
    )


def position(r, t):
    """The independent target program. Exit is an abrupt removal."""
    if t < ENTRY or t >= EXIT:
        return None
    if t >= HOLD:
        return r.end
    a = (t - ENTRY) / (HOLD - ENTRY)
    f = a * a * (3 - 2 * a)
    x, z = (start + (end - start) * f for start, end in zip(r.start, r.end, strict=True))
    return (x, z + 0.033 * math.sin(math.pi * a))


@lru_cache
def square(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    u, v = np.meshgrid(nodes, nodes)
    return u.ravel(), v.ravel(), np.outer(weights, weights).ravel() / 4


def pulse_bins(delay, mass, zones, pulse):
    """Linear splatting on the global clock, then convolution before windowing."""
    lo = np.floor(delay).astype(np.int64)
    frac = delay - lo
    addr = zones * BINS + lo
    if lo.min() < 0 or lo.max() + 1 >= BINS:
        raise ValueError("time extent of the renderer is too short")
    rows = (
        np.bincount(addr.ravel(), (mass * (1 - frac)).ravel(), minlength=16 * BINS)
        + np.bincount((addr + 1).ravel(), (mass * frac).ravel(), minlength=16 * BINS)
    ).reshape(16, BINS)
    return np.stack([np.convolve(row, pulse, "same") for row in rows])


class Relay:
    """Finite angular pixels on the wall, a finite panel and two optical paths."""

    def __init__(self, r, wall_order=2, panel_order=3):
        self.r = r
        self.panel_order = panel_order
        g = r.pose
        self.order = wall_order
        self.zone = j = np.repeat(np.arange(16), wall_order**2)
        self.source = np.array([-0.005, 0, g.wall_m])
        self.receiver = np.array([0.005, 0, g.wall_m])
        self.bin = C * 250e-12
        _, area, tx, rx = self.tiles()
        d = (tx + rx) / self.bin + r.bias[j, 0]
        # Direct reflection integrates over wall area only once.
        strength = area * g.wall_m**2 / (tx * rx) ** 3
        direct = pulse_bins(d, strength, j, r.pulse)
        self.direct = direct / direct.sum(axis=1, keepdims=True) * r.direct
        self.range_mm = 500 * np.bincount(j, (tx + rx) * strength) / np.bincount(j, strength)

    def tiles(self, panel=None):
        """Apply quadrature to the visible part of each angular cell.

        For a point (x,z) farther from the wall than the screen edge (s,b),
        only wall coordinates u > (zs-bx)/(z-b) are visible. Integrating the
        cut interval avoids the discontinuous error of classifying a whole
        cell from its centre. The screen is assumed tall enough.
        """
        g, j = self.r.pose, self.zone
        a, b, w = square(self.order)
        delta = math.radians(g.fov_deg) / 4
        lo = (1 - j % 4) * delta
        hi = lo + delta
        if panel is not None:
            x, z = panel[:, 0, None], panel[:, 2, None]
            boundary = (z * g.screen_x - g.screen_z * x) / np.maximum(z - g.screen_z, 1e-12)
            cut = np.where(z > g.screen_z, np.arctan(boundary / g.wall_m), -np.pi)
            lo = np.clip(cut, lo, hi)
        width = hi - lo
        ax = lo + width * (np.tile(a, 16) + 1) / 2
        ay = np.broadcast_to((j // 4 - 1.5 + np.tile(b, 16) / 2) * delta, ax.shape)
        wall = np.stack((g.wall_m * np.tan(ax), g.wall_m * np.tan(ay), np.zeros_like(ax)), axis=-1)
        area = np.tile(w, 16) * width * delta * (g.wall_m / np.cos(ax) / np.cos(ay)) ** 2
        tx = np.linalg.norm(wall - self.source, axis=-1)
        rx = np.linalg.norm(wall - self.receiver, axis=-1)
        return wall, area, tx, rx

    def target(self, center):
        r, g = self.r, self.r.pose
        u, v, sample = square(self.panel_order)
        cs, sn = math.cos(r.yaw), math.sin(r.yaw)
        x, z = center
        h, w = r.panel_m
        at = np.stack((x + u * h * cs / 2, r.height + v * w / 2, z - u * h * sn / 2), axis=1)
        normal = np.array([-sn, 0, -cs])
        for detector in (self.source, self.receiver):
            cross = g.wall_m + (at[:, 2] - g.wall_m) * (g.screen_x - detector[0]) / (
                at[:, 0] - detector[0]
            )
            if (at[:, 0] <= g.screen_x).any() or (cross < g.screen_z).any() or (cross > 1.25).any():
                raise ValueError("the direct path to a panel point is open")
        wall, area, tx, rx = self.tiles(at)
        d = at[:, None, :] - wall
        radius = np.linalg.norm(d, axis=2)
        wall_cos = at[:, None, 2] / radius
        object_cos = np.maximum(0, (-d @ normal) / radius)
        leg = wall_cos * object_cos / radius**2
        a, b = leg * area * g.wall_m / tx**3, leg * area * g.wall_m / rx**3
        # An ideal retroreflector returns an incident ray to its original
        # wall point with a fixed efficiency. Integrating the unit conditional
        # direction distribution costs no second panel-to-wall form factor.
        j = self.zone
        repeated = pulse_bins(
            (tx + 2 * radius + rx) / self.bin + r.bias[j, 0],
            sample[:, None] * a * g.wall_m / rx**3,
            j,
            r.pulse,
        )
        # Lambertian alternative: independently integrate all outbound and
        # inbound wall points. Zone is determined solely by the receiving ray.
        distance = (radius + tx)[:, :, None] + (radius + rx)[:, None, :]
        diffuse = pulse_bins(
            distance / self.bin + r.bias[j, 0],
            sample[:, None, None] * a[:, :, None] * b[:, None, :],
            j,
            r.pulse,
        )
        return repeated * r.gain, diffuse * r.gain


def probabilities(incident):
    """First-arrival bin probabilities for independent Poisson arrivals per cycle."""
    rates = incident / CYCLES
    prior = np.cumsum(rates, axis=-1) - rates
    return np.exp(-prior) * (-np.expm1(-rates))


def readout(incident, ambient, channel, rng):
    if channel == "linear":
        counts = rng.poisson(incident)
    elif channel == "first":
        # One categorical draw per independent cycle, including no detection.
        p = probabilities(incident)
        counts = rng.multinomial(CYCLES, np.column_stack([p, 1 - p.sum(axis=1)]))[:, :-1]
    else:
        raise ValueError("unknown readout")
    # An independent off-pulse reference with four equivalent bin periods.
    measured = np.rint(rng.poisson(4 * ambient) / 4).astype(np.int32)
    return (counts - measured).astype(np.int32), measured[:, 0]


def program(r, label):
    if label not in PANELS:
        raise ValueError("choose a target response or empty control")
    for t in range(END):
        xy = position(r, t) if label != "empty" else None
        event = (
            "empty"
            if label == "empty" or t < ENTRY
            else "entry"
            if t < HOLD
            else "stationary"
            if t < EXIT
            else "exit"
        )
        yield [t + REF * 2, xy is not None, *(xy if xy else (None, None)), event]


def change(r, t):
    # A common illumination change plus a moving broad delay, or a two-column
    # disturbance with different angular weights and a fixed delay.
    k = np.arange(BINS)[None, :]
    j = np.arange(16)[:, None]
    level = float(t >= CHANGE)
    lamp = level * (20 + 4 * np.cos(0.7 * j))
    if r.challenge == "broad":
        return lamp, level * 24 * np.exp(-0.5 * ((k - 39 - 0.135 * (t - CHANGE)) / 2.9) ** 2)
    return lamp, level * np.array([0, 24, 11, 0])[j % 4] * np.exp(-0.5 * ((k - 47) / 2.1) ** 2)


def synthesize(block):
    """Generate six acquisitions. Share references within each readout only.

    Normalize integrated incident signal at the stop once per profile.
    Every other position keeps its natural geometric falloff. The simulator
    never varies signal strength in response to the estimate or its errors.
    """
    r = room(block)
    relay = Relay(r)
    baseline = r.background + relay.direct
    stop = relay.target(r.end)
    norm = r.total / np.sum(stop, axis=(1, 2))
    if not np.isfinite(norm).all():
        raise ValueError("no visible target at the hold")
    scene = []
    for t in range(END):
        xy = position(r, t)
        signals = relay.target(xy) if ENTRY <= t < HOLD else stop if xy else (0, 0)
        scene.append((0, *(v * scale for v, scale in zip(signals, norm, strict=True))))
    for k, channel in enumerate(CHANNELS):
        settings = Settings(
            sensor="simulated",
            firmware="transport-" + channel,
            unit="signed synthetic bins",
            clip=32767,
        )

        def draw(phase, seq, t, signal, rng, channel=channel, settings=settings):
            lamp, clutter = change(r, t)
            ambient = r.ambient + lamp
            incident = baseline + ambient + clutter + signal
            counts, measured = readout(incident, ambient, channel, rng)
            start = settings.wall_start if phase == "wall" else settings.start
            mm = np.rint(relay.range_mm + rng.normal(0, 2.7, 16)).astype(np.int32)
            return Frame(
                seq,
                seq * settings.dt_ns,
                phase,
                counts[:, start : start + settings.bins],
                mm,
                measured,
            )

        ref = np.random.default_rng([829012, block, k])
        frames = tuple(draw("wall" if i < REF else "empty", i, -1, 0, ref) for i in range(REF * 2))
        for j, case in enumerate(PANELS):
            rng = np.random.default_rng([49921, block, k, j])
            data = tuple(draw("track", REF * 2 + t, t, s[j], rng) for t, s in enumerate(scene))
            rec = Recording(
                f"transport-{block}-{k}-{j}",
                "simulation",
                settings,
                r.pose,
                frames + data,
                origin="Independent finite-panel renderer. Synthetic readout only.",
            )
            yield channel, case, rec, list(program(r, case))
