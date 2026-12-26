"""Noncausal interval backprojection, never called from the causal tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import calibrate, quality
from .consensus import KEEP
from .model import Bank, project
from .recording import Recording


@dataclass(frozen=True)
class Reconstruction:
    estimator: str
    first: int
    last: int
    used: tuple[int, ...]
    calibration: str
    grid: np.ndarray
    image: np.ndarray
    peak_score: float
    estimate: tuple[float, float] | None

    def summary(self):
        return dict(
            mode="offline interval",
            estimator=self.estimator,
            first=self.first,
            last=self.last,
            used=len(self.used),
            skipped=self.last - self.first + 1 - len(self.used),
            calibration=self.calibration,
            peak_score=self.peak_score,
            estimate_m=self.estimate,
        )


def column_map(hist, bank):
    """Score every candidate under every one-column erasure before maximizing."""
    raw = hist[:, bank.gate :] - bank.cal.background[:, bank.gate :]
    noise = bank.cal.noise[:, bank.gate :]
    templates = bank.templates.reshape(len(bank.grid), 16, -1)
    weakest = np.full(len(bank.grid), np.inf)
    for keep in KEEP:
        a = project(templates[:, keep, :].astype(float))
        b = project(raw[keep])
        scale = np.sqrt(np.einsum("ijk,ijk,jk->i", a, a, noise[keep] ** 2))
        value = np.einsum("ijk,jk->i", a, b) / np.maximum(scale, 1e-9)
        weakest = np.minimum(weakest, value)
    return weakest


def reconstruct(rec: Recording, first: int, last: int, *, threshold=6.0, estimator="column-min"):
    """Use the full closed interval. Stationarity must be specified independently.

    Standardize the temporal mean against the *finite* reference, rather than
    pretending its error is independent on each reused frame.
    """
    if rec.source == "upstream-processed":
        raise ValueError("A wall and empty reference are required")
    if not (0 <= first < last < len(rec.frames) and 0 < threshold < 1e6):
        raise ValueError("choose a closed interval with at least two frames")
    if any(f.phase != "track" for f in rec.frames[first : last + 1]):
        raise ValueError("choose a single scene interval outside calibration")
    wall, empty = [], []
    previous = None
    for f in rec.frames[:first]:
        if f.phase == "wall":
            if previous != "wall":
                wall, empty = [], []
            wall.append(f)
        elif f.phase == "empty":
            if previous not in ("empty", "wall"):
                raise ValueError("invalid reference history")
            empty.append(f)
        previous = f.phase
    cal = calibrate(wall, empty, rec.settings, rec.geometry)
    bank = Bank(rec.geometry, rec.settings, cal, True)
    usable = []
    for f in rec.frames[empty[-1].seq + 1 : last + 1]:
        if f.issue == "movement":
            raise ValueError("Mount moved. Recalibrate and select a new interval")
        if quality(f, rec.settings):
            continue
        if (
            np.median(np.abs(f.hist.argmax(1) - cal.wall_bins)) > 1.75
            or np.median(np.abs(f.distance_mm.astype(float) - cal.ranges_mm)) > 42
        ):
            raise ValueError("Wall moved within this epoch. Repeat calibration")
        if f.seq >= first:
            usable.append(f)
    n, m = len(usable), len(empty)
    if n < 2:
        raise ValueError("need at least two clean observations")
    scale = np.sqrt((1 + 1 / m) / (1 / n + 1 / m))
    hist = np.mean([f.hist for f in usable], axis=0)
    if estimator == "projected":
        image = bank.scores(hist) * scale
    elif estimator == "column-min":
        image = column_map(hist, bank) * scale
    else:
        raise ValueError("choose projected or column-min")
    best = int(image.argmax())
    peak = float(image[best])
    estimate = tuple(map(float, bank.grid[best])) if peak >= threshold else None
    return Reconstruction(
        estimator,
        first,
        last,
        tuple(f.seq for f in usable),
        cal.id,
        bank.grid.reshape(25, 25, 2),
        image.reshape(25, 25),
        peak,
        estimate,
    )
