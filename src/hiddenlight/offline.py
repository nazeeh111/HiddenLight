"""Noncausal interval backprojection, never called from the causal tracker."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .calibration import calibrate, quality
from .model import Bank
from .recording import Recording


@dataclass(frozen=True)
class Reconstruction:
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
            first=self.first,
            last=self.last,
            used=len(self.used),
            skipped=self.last - self.first + 1 - len(self.used),
            calibration=self.calibration,
            peak_score=self.peak_score,
            estimate_m=self.estimate,
        )


def reconstruct(rec: Recording, first: int, last: int, *, threshold=6.0):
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
    image = bank.scores(np.mean([f.hist for f in usable], axis=0)) * scale
    best = int(image.argmax())
    peak = float(image[best])
    estimate = tuple(map(float, bank.grid[best])) if peak >= threshold else None
    return Reconstruction(
        first,
        last,
        tuple(f.seq for f in usable),
        cal.id,
        bank.grid.reshape(25, 25, 2),
        image.reshape(25, 25),
        peak,
        estimate,
    )
