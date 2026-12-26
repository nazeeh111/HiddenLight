"""Plan and assess a registered second observation, with an explicit null.

Two calibrated static bursts, never a relabelled first recording. A positive
decision rejects only the modeled sensor-fixed echo, not arbitrary clutter.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .calibration import calibrate, quality
from .model import project
from .recording import Recording

POSES = (-0.16, 0.0, 0.16)
WINDOW = np.arange(10, 35)
POLICY = Path(__file__).with_name("parallax.json")


def shifted(geometry, dx):
    if dx not in POSES:
        raise ValueError("unregistered view")
    return replace(
        geometry,
        screen_x=geometry.screen_x - dx,
        x_min=geometry.x_min - dx,
        x_max=geometry.x_max - dx,
    )


def _dictionary(geometry, settings, grid):
    """Plan on nominal, direct-aligned templates, not second-view observations."""
    x, z = grid.T[:, :, None]
    u, v, _ = geometry.spots().T
    dx = x - u
    r = np.sqrt(dx * dx + (geometry.height_m - v) ** 2 + z * z)
    vis = (u >= geometry.screen_x) | (
        z * (geometry.screen_x - u) / np.maximum(dx, 1e-6) < geometry.screen_z
    )
    center = (r / settings.bin_m + 0.3)[:, :, None]
    # Avoid allocating a stack of full high-resolution renderings.
    distance = np.asarray((WINDOW - center) / 1.4, dtype="f")
    pulse = np.exp(-0.5 * distance * distance)
    gain = (vis * (z / np.maximum(0.4, r)) ** 2 / np.maximum(0.8, r) ** 2).astype("f")
    vectors = project(pulse * gain[:, :, None]).reshape(len(grid), -1)
    norm = np.linalg.norm(vectors, axis=1)
    return vectors / np.maximum(norm, 1e-5)[:, None], norm


def _observation(rec):
    if rec.source != "simulation" or rec.settings.firmware != "finite-patch-v1":
        raise ValueError("the two-view rule is validated only on finite-patch simulations")
    if [f.phase for f in rec.frames] != ["wall"] * 12 + ["empty"] * 12 + ["track"] * 8:
        raise ValueError("expected one full 12/12/8 calibrated burst")
    cal = calibrate(rec.frames[:12], rec.frames[12:24], rec.settings, rec.geometry)
    if any(
        quality(f, rec.settings)
        or np.median(np.abs(f.distance_mm - cal.ranges_mm)) > 42
        or np.median(np.abs(f.hist.argmax(1) - cal.wall_bins)) > 1.75
        for f in rec.frames[24:]
    ):
        raise ValueError("unstable view. Repeat the acquisition")
    v = np.mean([f.hist for f in rec.frames[24:]], axis=0) - cal.background
    bins = cal.wall_bins[:, None] + WINDOW
    j = np.floor(bins).astype(int)
    if j.min() < 0 or j.max() + 1 >= rec.settings.bins:
        raise ValueError("registered time window is unavailable")
    w = bins - j
    row = np.arange(16)[:, None]
    aligned = v[row, j] * (1 - w) + v[row, j + 1] * w
    sigma = np.median(cal.noise[:, 20:]) / np.sqrt(1 + 1 / 12)
    y = project(aligned) / (sigma * np.sqrt(1 / 8 + 1 / 12))
    return y.ravel().astype("f"), cal.id


def _scores(dictionary, y):
    return np.einsum("ij,j->i", dictionary, y).astype(float)


@dataclass
class Plan:
    first: Recording
    initial_calibration: str
    grid: np.ndarray
    primary: np.ndarray
    shapes: np.ndarray
    utilities: dict[float, float]
    offset: float

    def summary(self):
        return dict(
            offset_m=self.offset,
            projection_utility=self.utilities,
            first_peak=float(self.primary.max()),
            first_fit=self.initial_calibration,
            action="Acquire an independently calibrated registered burst. No position confirmed.",
        )


def require_distinct(*visits):
    """Reject copied raw samples even after metadata or integer-width changes.

    This is a simulation-specific check. It cannot authenticate data or detect
    every possible manipulation. Each visit still needs its own calibration.
    """
    seen = set()
    for rec in visits:
        for frame in rec.frames:
            if frame.hist is None:
                raise ValueError("missing exposure in registered burst")
            raw = np.asarray(frame.hist, dtype="<i4").tobytes()
            if raw in seen:
                raise ValueError("reused histogram. Collect a new exposure at both poses")
            seen.add(raw)


def plan(first: Recording):
    """Choose a displacement without access to any follow-up samples."""
    if not first.session.endswith("-a"):
        raise ValueError("start with view A")
    require_distinct(first)
    y, fit = _observation(first)
    g = first.geometry
    grid = g.grid()
    shapes, _ = _dictionary(g, first.settings, grid)
    primary = _scores(shapes, y)
    # Protect nearby explanations instead of optimizing a single noisy winner.
    idx = np.argsort(primary)[-9:]
    utilities = {}
    for dx in (POSES[0], POSES[-1]):
        follow, norm = _dictionary(shifted(g, dx), first.settings, grid[idx] - [dx, 0])
        cosine = np.sum(shapes[idx] * follow, axis=1).clip(0, 1)
        remaining = norm * np.sqrt(np.maximum(0, 1 - cosine**2))
        utilities[dx] = float(remaining.min())
    return Plan(first, fit, grid, primary, shapes, utilities, max(utilities, key=utilities.get))


@dataclass(frozen=True)
class Contrast:
    dx_m: float
    first_id: str
    second_id: str
    score: float
    persistence: float
    candidate: tuple[float, float]
    frames: int = 64


def contrast(p: Plan, second: Recording, dx_m: float | None = None):
    """Profile a separate nonnegative amplitude per view and hypothesis."""
    first = p.first
    dx = p.offset if dx_m is None else dx_m
    if second.session != first.session[:-1] + "b" or second.frames[0].t_ns <= first.frames[-1].t_ns:
        raise ValueError("need a new exposure from the same registered episode")
    second.require(first.settings, shifted(first.geometry, dx))
    require_distinct(first, second)
    y, fit = _observation(second)
    if fit == p.initial_calibration:
        raise ValueError("use an independent second calibration")
    s0 = np.maximum(0, p.primary) ** 2
    fixed = np.maximum(0, _scores(p.shapes, y)) ** 2
    moved = (
        p.shapes if dx == 0 else _dictionary(second.geometry, second.settings, p.grid - [dx, 0])[0]
    )
    real = _scores(moved, y)
    joint = s0 + np.maximum(0, real) ** 2
    i = int(joint.argmax())
    advantage = joint[i] - np.max(s0 + fixed)
    # Demand support in both views as well as a signed profile contrast.
    persistence = float(min(p.primary[i], real[i]))
    score = float(min(persistence, np.sign(advantage) * np.sqrt(abs(advantage))))
    return Contrast(
        float(dx), p.initial_calibration, fit, score, persistence, tuple(map(float, p.grid[i]))
    )


def confirm(p: Plan, second: Recording):
    """One frozen decision per whole episode. This is not a framewise p-value."""
    result = contrast(p, second)
    rule = json.loads(POLICY.read_text())["rules"]["adaptive"]
    calibration = np.asarray(rule["null_maxima"])
    pvalue = float((1 + np.sum(calibration >= result.score)) / (1 + len(calibration)))
    accept = bool(pvalue <= rule["alpha"])
    return dict(
        scope="simulation only, plain or sensor-fixed alternatives",
        state="supported" if accept else "insufficient",
        p_value=pvalue,
        position_m=result.candidate if accept else None,
        score=result.score,
        dx_m=result.dx_m,
        first_fit=result.first_id,
        second_fit=result.second_id,
        warning="A world-fixed echo may be identical. Check presence independently.",
    )
