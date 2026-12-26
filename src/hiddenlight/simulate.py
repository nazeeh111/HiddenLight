"""Independent synthetic scene generator. No call to a tracker or its templates.

A toy count process, not a noise model fitted to ST's normalized measurements.
The wire-shaped samples are saved separately from the latent scene.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .recording import Frame, Geometry, Recording, Settings

CASES = ("stop", "empty", "faults", "ambiguous", "impostor", "carry", "replace", "weak")
DRIFTS = ("quiet", "ramp", "step", "sweep", "local")
REF = 24


@dataclass(frozen=True)
class Label:
    seq: int
    present: bool | None
    x: float | None
    z: float | None
    event: str
    elapsed: int
    drift: str


def _path(t, case, offset):
    if t < 12 or case == "empty":
        return None, "empty"
    stop = np.array([0.84 + offset, 0.69 - offset / 2])
    if case in ("ambiguous", "impostor"):
        return stop, "static_onset"
    if t < 46:
        u = (t - 12) / 34
        return stop + np.array(
            [-0.34 * (1 - u), 0.18 * (1 - u) + 0.025 * np.sin(np.pi * u)]
        ), "entry"
    if t < 150 or case in ("carry", "replace"):
        return stop, "stationary"
    if t < 164:
        u = (t - 150) / 14
        return stop + np.array([0.116 * u, 0.11 * u]), "leaving"
    if t < 193:
        return None, "exit"
    if t < 219:
        u = (t - 193) / 26
        return np.array([0.96 - 0.31 * u, 0.81 + 0.08 * u]) + offset, "return"
    return np.array([0.65 + offset, 0.89 + offset]), "restop"


def simulate(
    case="stop",
    seed=7,
    *,
    room=0,
    obj=0,
    drift="step",
    signal=1.0,
    duration=242,
    reference=REF,
    settings=None,
    drift_scale=1.0,
):
    """Generate signed integer frames and *separate* simulation truth.

    ('ambiguous','impostor') and ('carry','replace') give indistinguishable
    sensor inputs with incompatible semantic labels, for the same seed.
    """
    if case not in CASES or drift not in DRIFTS:
        raise ValueError("unknown scenario or drift")
    if not 1 <= duration <= 9000 or not 1 <= reference <= 100 or not 0 <= signal <= 10:
        raise ValueError("invalid duration, reference or signal")
    settings = settings or replace(
        Settings(), sensor="simulated", firmware="poisson-v1", unit="simulated_counts", clip=4095
    )
    if settings.sensor != "simulated" or settings.bins != 48:
        raise ValueError("simulate only a simulated sensor")
    rng = np.random.default_rng(seed)
    room_rng = np.random.default_rng(7100 + room)
    obj_rng = np.random.default_rng(8900 + obj)
    geom = Geometry(wall_m=round(room_rng.uniform(0.73, 0.83), 4))
    # Manufacture an imperfect survey, zone gains and readout biases once per room.
    wall = geom.spots()[:, :2] + room_rng.normal(0, 0.004, (16, 2))
    radii = np.sqrt((wall**2).sum(axis=1) + geom.wall_m**2)
    bias = room_rng.uniform(-0.8, 0.8, (16, 1))
    intensity = room_rng.uniform(0.85, 1.16, (16, 1))
    base = room_rng.uniform(67, 105, (16, 1))
    multi = room_rng.uniform(31, 52, (16, 1))
    width = obj_rng.uniform(0.94, 1.47)
    albedo = obj_rng.uniform(0.82, 1.25)
    angle = obj_rng.uniform(-0.42, 0.42)
    y = obj_rng.uniform(-0.035, 0.035)
    offset = rng.uniform(-0.035, 0.035)
    if case == "weak":
        signal *= 0.39
    distance = radii[:, None] / settings.bin_m + bias
    zone = np.arange(16)[:, None]
    frames, truth = [], []

    def emit(phase, t, shifted=False):
        idx = len(frames)
        position, event = _path(t, case, offset) if phase == "track" else (None, phase)
        present = position is not None
        if phase != "track":
            present = None
        elif (case == "impostor" and present) or (case == "replace" and t >= 100):
            present = False
            event = "empty_mimic"
        truth.append(
            Label(
                idx,
                present,
                float(position[0]) if present else None,
                float(position[1]) if present else None,
                event,
                t,
                drift,
            )
        )
        start = settings.wall_start if phase == "wall" else settings.start
        b = np.arange(settings.bins)[None, :] + start
        center = distance + (3.8 if shifted else 0)
        raw = base + intensity * (
            1920 * np.exp(-0.5 * ((b - center) / 1.08) ** 2)
            + 145 * np.exp(-0.5 * ((b - multi) / 2.7) ** 2)
        )
        # Slow ambient field, global level changes, travelling delayed clutter or
        # a local perturbation. None references the inference grid.
        change = 0.0
        if t >= 0:
            if drift == "ramp":
                change = min(t / 120, 1) * (28 + 8 * np.cos(zone * 1.3) + 0.12 * b)
            if drift == "step":
                change = (t >= 74) * (38 + 4 * np.sin(0.8 * zone) + 5 * np.cos(b / 5))
                change = change - (t >= 137) * 19
            if drift == "sweep":
                change = 24 * np.exp(-0.5 * ((b - (34 + 0.11 * t)) / 2.6) ** 2) + 5 * np.sin(
                    0.1 * t
                )
            if drift == "local":
                change = (t >= 74) * (zone % 4 == 1) * 34 * np.exp(-0.5 * ((b - 47) / 2.5) ** 2)
        raw = raw + drift_scale * change
        if position is not None:
            x, z = position
            # Toy bistatic perturbation and an asymmetric pulse. The estimator
            # assumes a point return and does not know these gains or biases.
            dx = x - wall[:, 0:1]
            dy = y - wall[:, 1:2]
            r1 = np.sqrt(dx * dx + dy * dy + z * z)
            r2 = np.sqrt((dx + 0.012) ** 2 + (dy - 0.012) ** 2 + (z + 0.004) ** 2)
            crossing = z * (geom.screen_x - wall[:, 0:1]) / dx
            vis = np.where(crossing < geom.screen_z, 1, 0.045)
            peak = center + (r1 + r2) / (2 * settings.bin_m)
            shape = 0.78 * np.exp(-0.5 * ((b - peak) / width) ** 2) + 0.22 * np.exp(
                -0.5 * ((b - peak - 1.3) / 1.55) ** 2
            )
            raw += (
                signal
                * 23
                * albedo
                * vis
                * intensity
                * (1 + angle * dx)
                * shape
                / np.maximum(0.75, r1) ** 1.65
            )
        h = rng.poisson(np.maximum(raw, 0.1)).astype(np.int32)
        ambient = rng.poisson(base.ravel() + max(0, float(np.mean(change)))).astype(np.int32)
        mm = np.rint((radii + (0.14 if shifted else 0)) * 1000 + rng.normal(0, 2.4, 16)).astype(
            np.int32
        )
        issue = None
        if case == "faults" and t in (60, 61, 62, 63, 112, 113):
            h = mm = ambient = None
            issue = "gap"
        elif case == "faults" and 89 <= t <= 94:
            h[:, 22:26] = settings.clip  # infer saturation from values, no oracle flag
        frames.append(Frame(idx, idx * settings.dt_ns, phase, h, mm, ambient, issue))

    for phase in ("wall", "empty"):
        for _ in range(reference):
            emit(phase, -1)
    for t in range(duration):
        if case == "faults" and t == 177:
            # Stop the exercise for a scripted remount at the original survey.
            for phase in ("wall", "empty"):
                for _ in range(reference):
                    emit(phase, -1)
        emit("track", t, shifted=case == "faults" and 132 <= t < 177)
    rec = Recording(
        f"sim-{seed}-{room}-{obj}",
        "simulation",
        settings,
        geom,
        tuple(frames),
        origin="Synthetic count model v1. No physical measurement.",
    )
    return rec, tuple(truth)
